#include "geometric.h"
#include "records.h"
#include "spot.h"
#include "owned.h"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace optomech;
using Column = om::Array<const double, -1>;

void bind_geometric(nb::module_& m) {
    m.def("geometric_report", [](const std::string& text, nb::callable part, nb::callable material,
                                  bool hits, std::size_t workers, std::optional<int> ghosts, bool no_field) {
        Records records([&](const std::string& key){return nb::cast<std::string>(part(key));},
                        [&](const std::string& key){return nb::cast<std::string>(material(key));});
        auto scene = build_scene(parse_yaml(text), records);
        nb::gil_scoped_release release;
        return geometric_report(std::move(scene), {hits, no_field, ghosts}, workers);
    });
    m.def("dispersion", [](int formula, const std::vector<double>& c, Column w) {
        check_formula(formula, c.size());
        om::check_rows(w.size(),w);
        om::Owned<double> out(w.size());
        for (std::size_t i=0;i<w.size();++i) out[i]=dispersion(formula,c,w(i));
        return out.array();
    });
    m.def("measure_spot", [](Column x, Column y, om::Array<const double,-1,3> d, Column w, Column opl) {
        om::check_rows(w.size(),x,y,d,w,opl);
        nb::gil_scoped_release release;
        auto s=measure_spot(w.size(),x.data(),y.data(),d.data(),w.data(),opl.data());
        return std::make_tuple(s.power,s.x,s.y,s.rms,s.radius,s.divergence,s.tilt_x,s.tilt_y,s.mean_opl,
                               s.collimated,s.shift,s.focused_radius);
    });
}
