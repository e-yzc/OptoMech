#include "scene.h"
#include "owned.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
namespace {
nb::tuple coordinates(const optomech::Vec& v) {
    return nb::make_tuple(v[0], v[1], v[2]);
}
} // namespace

void bind_scene(nb::module_& m) {
    m.def("lens_vertices", &optomech::lens_vertices);
    m.def("unit_vector", [](const optomech::Vec& axis) {
        return coordinates(optomech::unit(axis));
    });
    m.def("frame_from_axis", [](const optomech::Vec& axis) {
        auto frame = optomech::frame_from_axis(axis);
        return nb::make_tuple(coordinates(frame[0]), coordinates(frame[1]), coordinates(frame[2]));
    });
    m.def("sunflower", [](om::Array<double, -1> u, om::Array<double, -1> v) {
        om::check_rows(u.size(), u, v);
        if (om::overlaps(u, v)) throw nb::value_error("pupil outputs must not overlap");
        nb::gil_scoped_release release;
        for (std::size_t i = 0; i < u.size(); ++i) {
            const auto [x, y] = optomech::sunflower(i, u.size());
            u(i) = x;
            v(i) = y;
        }
    }, nb::arg("u").noconvert(), nb::arg("v").noconvert());
}
