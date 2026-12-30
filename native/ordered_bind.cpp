#include "aberrations.h"
#include <nanobind/stl/map.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include "image_bind.h"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/tuple.h>

namespace nb = nanobind;

void bind_ordered(nb::module_& m) {
    using namespace om::ordered;
    using namespace nb::literals;
    using Table = om::Array<const double, -1, 5>;
    auto table=[](Table data) {
        om::check_rows(data.shape(0), data);
        std::vector<Face> faces;
        for (std::size_t i=0; i<data.shape(0); ++i)
            faces.push_back({data(i,0),data(i,1),physics::square(data(i,2)),data(i,3),data(i,3)/data(i,4)});
        return faces;
    };
    m.def("ordered_aberrations", [table](const std::vector<Table>& tables, double launch, double pupil,
                                         std::array<double,2> field) {
        std::vector<FieldData> values;
        for (const auto& t : tables) values.push_back(field_data(table(t),launch,pupil,field));
        std::vector<Aberrations> rows;
        for (const auto& value : values) rows.push_back(aberrations(value,values[values.size()/2]));
        return rows;
    });
    m.def("ordered_equations", [](om::Array<const double, -1, -1, 5> data, double launch, double pupil,
                                  std::size_t rays, std::size_t batch, std::size_t workers,
                                  om::Array<const double, -1, 3> targets, om::Array<const double, -1> spans,
                                  std::optional<om::Array<const double, -1>> nominal, std::array<double,2> field) {
        om::check_rows(data.shape(0), data);
        om::check_rows(targets.shape(0), targets);
        om::check_rows(spans.size(), spans);
        if (!targets.shape(0) || data.shape(1) < 3 || data.shape(0) != 1+2*spans.size() ||
            rays < 2 || rays > 100000000)
            throw nb::value_error("Invalid sequential optimization inputs");
        std::vector<Objective> goals;
        std::size_t rows = 0;
        for (std::size_t i=0; i<targets.shape(0); ++i) {
            double kind = targets(i,0);
            if (!(kind >= 0 && kind <= 3 && kind == std::floor(kind) && targets(i,2) > 0))
                throw nb::value_error("Invalid objective");
            goals.push_back({Measure(static_cast<int>(kind)), targets(i,1), targets(i,2)});
            rows += goals.back().rows(rays);
        }
        if (rows > 32000000/(spans.size()+1) || rays > 5000000)
            throw nb::value_error("Reduce rays or variables to bound the sequential Jacobian");
        std::vector<std::vector<Face>> tables(data.shape(0));
        for (std::size_t t=0; t<tables.size(); ++t)
            for (std::size_t i=0; i<data.shape(1); ++i)
                tables[t].push_back({data(t,i,0), data(t,i,1), physics::square(data(t,i,2)),
                                     data(t,i,3), data(t,i,3)/data(t,i,4)});
        om::Owned<double> out(spans.size()+1, rows), measured(nominal ? 0 : goals.size());
        if (nominal) {
            om::check_rows(nominal->size(), *nominal);
            if (nominal->size() < rows) throw nb::value_error("Missing nominal residuals");
            std::copy_n(nominal->data(), rows, out.data());
        }
        {
            nb::gil_scoped_release release;
            equations(tables, launch, pupil, rays, batch, workers, goals, rows,
                      spans.data(), out.data(), nominal ? nullptr : measured.data(), field);
        }
        return nb::make_tuple(out.array(), measured.array());
    });
    m.def("ordered_trace", [table](Table data, double launch, double pupil,
                              double power, double wavelength, std::size_t rays, std::size_t batch,
                              std::size_t workers, std::size_t offset, bool detailed,
                              std::optional<nb::tuple> image, std::array<double,2> field_deg) {
        if (!rays || rays > 100000000 || (detailed && rays > 5000000))
            throw nb::value_error("Invalid sequential ray count");
        auto faces=table(data);
        auto pixels = image ? optomech::make_image(*image) : optomech::Image{};
        om::Owned<double> detail(detailed ? rays : 0, 9);
        Summary s;
        {
            nb::gil_scoped_release release;
            s = trace(faces, launch, pupil, power, wavelength, rays, batch, workers,
                      detailed ? detail.data() : nullptr, image ? &pixels : nullptr, offset, nullptr, nullptr, field_deg);
        }
        const auto [w, x, y, rms, mean_opl] = s.metrics();
        return nb::make_tuple(s.counts[detected], s.counts[clipped], s.counts[missed], s.counts[tir],
                              w, x, y, rms, mean_opl, optomech::finish_image(pixels),
                              detail.array());
    }, "faces"_a.noconvert(), "launch"_a, "pupil"_a, "power"_a, "wavelength"_a, "rays"_a,
       "batch"_a, "workers"_a, "offset"_a, "detailed"_a=false, "image"_a=nb::none(),
       "field_deg"_a=std::array<double,2>{});
}
