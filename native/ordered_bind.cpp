#include "ordered.h"
#include "image_bind.h"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

namespace nb = nanobind;

void bind_ordered(nb::module_& m) {
    using namespace om::ordered;
    using namespace nb::literals;
    m.def("ordered_trace", [](om::Array<const double, -1, 5> data, double launch, double pupil,
                              double power, double wavelength, std::size_t rays, std::size_t batch,
                              std::size_t workers, std::size_t offset, bool detailed,
                              std::optional<nb::tuple> image) {
        om::check_rows(data.shape(0), data);
        if (!rays || rays > 100000000 || (detailed && rays > 5000000))
            throw nb::value_error("Invalid sequential ray count");
        std::vector<Face> faces;
        for (std::size_t i = 0; i < data.shape(0); ++i)
            faces.push_back({data(i,0), data(i,1), physics::square(data(i,2)), data(i,3), data(i,3)/data(i,4)});
        auto pixels = image ? optomech::make_image(*image) : optomech::Image{};
        om::Owned<double> detail(detailed ? rays : 0, 9);
        Summary s;
        {
            nb::gil_scoped_release release;
            s = trace(faces, launch, pupil, power, wavelength, rays, batch, workers,
                      detailed ? detail.data() : nullptr, image ? &pixels : nullptr, offset);
        }
        const double w = s.weight.value();
        const double x = w ? s.sx.value()/w : 0, y = w ? s.sy.value()/w : 0;
        const double rms = w ? std::sqrt(std::max(0., s.sr2.value()/w - x*x - y*y)) : 0;
        return nb::make_tuple(s.counts[detected], s.counts[clipped], s.counts[missed], s.counts[tir],
                              w, x, y, rms, w ? s.sopl.value()/w : 0, optomech::finish_image(pixels),
                              detail.array());
    }, "faces"_a.noconvert(), "launch"_a, "pupil"_a, "power"_a, "wavelength"_a, "rays"_a,
       "batch"_a, "workers"_a, "offset"_a, "detailed"_a=false, "image"_a=nb::none());
}
