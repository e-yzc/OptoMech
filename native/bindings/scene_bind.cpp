#include "scene/scene.h"
#include "sequential/prescription.h"
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include "mechanics/glass_geometry.h"
#include "wave/phase_geometry.h"
#include "wave/coating.h"
#include "wave/polarization.h"
#include "bindings/owned.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
namespace {
nb::tuple coordinates(const optomech::Vec& v) {
    return nb::make_tuple(v[0], v[1], v[2]);
}
nb::tuple axes(const optomech::Frame& frame) {
    return nb::make_tuple(coordinates(frame[0]), coordinates(frame[1]), coordinates(frame[2]));
}
} // namespace

nb::list prescription_lenses(const optomech::Prescription& p) {
    nb::list lenses;
    for (const auto& l : p.lenses)
        lenses.append(nb::make_tuple(l.name,l.r1,l.r2,l.thickness,l.diameter,l.material,l.gap,
                                     l.front.conic,l.back.conic,l.front.terms,l.back.terms));
    return lenses;
}

void bind_scene(nb::module_& m) {
    using namespace optomech;
    m.def("barrel_report", [](const std::string& json) {
        auto p=prescription(parse_yaml(json));
        if (!p.barrel) throw std::invalid_argument("missing barrel");
        return p.barrel->report(p.lenses);
    });
    m.def("prescription", [](const std::string& json) {
        auto p = prescription(parse_yaml(json));
        nb::object focal=nb::none();
        if (const auto& c=p.focal_constraint)
            focal=nb::make_tuple(c->measure,c->target,c->wavelength,p.lenses[c->lens].name,
                                 c->attr,nb::make_tuple(c->lower,c->upper));
        return nb::make_tuple(p.name, prescription_lenses(p), p.wavelengths, p.pupil, p.variables,
                              p.max_iterations, p.objectives, focal, p.bench());
    });
    using Vectors = om::Array<const double, -1, 3>;
    m.def("prism_faces", [](const glass::Outline& profile, double height) {
        nb::list result;
        for (const auto& face : glass::prism_faces(profile,height))
            result.append(nb::make_tuple(coordinates(face.origin), axes(face.frame), face.size, face.polygon));
        return result;
    });
    m.def("wedge", [](double z, double degrees, double azimuth) {
        auto [frame,slope] = glass::wedge(z,degrees,azimuth);
        return nb::make_tuple(axes(frame), nb::make_tuple(slope[0],slope[1]));
    });
    m.def("place_face", [](Vec pos, Frame frame, Vec origin, Frame rows) {
        auto [o,f] = glass::place_face(pos,frame,origin,rows);
        return nb::make_tuple(coordinates(o), axes(f));
    });
    m.def("turned_frame", [](Frame frame, double degrees) { return axes(glass::turned(frame,degrees)); });
    m.def("phase_ramp", &phase::ramp);
    m.def("acoustic_period_mm", &phase::acoustic_period);
    m.def("littrow_tangent", &phase::littrow_tangent);
    m.def("cone_deflection", &phase::cone_deflection);
    m.def("axicon_slope", &phase::axicon_slope);
    m.def("coating_samples", &coating_samples);
    m.def("coating_shift", &coating_shift);
    m.def("phase_components", &phase_components);
    using Keys = om::Array<const physics::I, -1>;
    m.def("interfering_sources", [](Keys owner, Keys path, om::Array<const double, -1> power, std::size_t count) {
        om::check_rows(path.size(), owner, path, power);
        std::vector<Arrival> arrivals(count);
        for (std::size_t i = 0; i < path.size(); ++i)
            arrivals.at(owner(i)).add(path(i), power(i));
        std::vector<std::size_t> sources;
        for (std::size_t i = 0; i < count; ++i)
            if (arrivals[i].multiple) sources.push_back(i);
        return sources;
    });
    m.def("pbs_shares", [](double et, double er) {
        auto p = pbs_shares(et, er);
        return nb::make_tuple(p[0], p[1], p[2], p[3]);
    });
    m.def("launch_basis", [](Vectors d, const Frame& frame, bool reciprocal) {
        const auto n = d.shape(0);
        om::check_rows(n, d);
        om::Owned<double> x(n,3), y(n,3);
        {
            nb::gil_scoped_release release;
            for (std::size_t i = 0; i < n; ++i) {
                auto basis = launch_basis({d(i,0), d(i,1), d(i,2)}, frame, reciprocal);
                for (int j = 0; j < 3; ++j) {
                    x[3*i+j] = basis.first[j];
                    y[3*i+j] = basis.second[j];
                }
            }
        }
        return nb::make_tuple(x.array(), y.array());
    }, nb::arg("directions"), nb::arg("frame"), nb::arg("reciprocal") = false);
    m.def("detector_jones", [](om::Array<const Complex, -1, 3> f, Vectors d) {
        const auto n = d.shape(0);
        om::check_rows(n, d, f);
        om::Owned<Complex> result(n,2);
        {
            nb::gil_scoped_release release;
            for (std::size_t i = 0; i < n; ++i) {
                auto j = detector_jones({f(i,0), f(i,1), f(i,2)}, {d(i,0), d(i,1), d(i,2)});
                result[2*i] = j[0];
                result[2*i+1] = j[1];
            }
        }
        return result.array();
    });
    m.def("ray_stokes", [](om::Array<const Complex, -1, 2> j) {
        const auto n = j.shape(0);
        om::check_rows(n, j);
        om::Owned<double> result(n,3);
        {
            nb::gil_scoped_release release;
            for (std::size_t i = 0; i < n; ++i) {
                auto s = ray_stokes({j(i,0), j(i,1)});
                for (int k = 0; k < 3; ++k) result[3*i+k] = s[k];
            }
        }
        return result.array();
    });
    m.def("detector_stokes", [](om::Array<const double, -1> power, om::Array<const Complex, -1, 2> j) {
        om::check_rows(power.size(), power, j);
        nb::gil_scoped_release release;
        return detector_stokes(power.size(), power.data(), j.data());
    });
    m.def("polarization_ellipse", [](const Vec& s) {
        const auto e = polarization_ellipse(s);
        return std::make_tuple(e.degree, e.angle_deg, e.ellipticity);
    });
    m.def("lens_vertices", &optomech::lens_vertices);
    m.def("unit_vector", [](const optomech::Vec& axis) {
        return coordinates(optomech::unit(axis));
    });
    m.def("frame_from_axis", [](const optomech::Vec& axis) {
        auto frame = optomech::frame_from_axis(axis);
        return axes(frame);
    });
    m.def("pupil_columns", [](const Vec& origin, const Frame& frame, bool point, double size,
                              std::size_t first, std::size_t stop, std::size_t total,
                              std::optional<om::Array<const double, -1, 2>> preview) {
        if (first > stop || stop > total) throw nb::value_error("invalid pupil range");
        if (preview) om::check_rows(total, *preview);
        om::Owned<double> pos(stop-first,3), dir(stop-first,3);
        {
            nb::gil_scoped_release release;
            pupil_columns(origin, frame, point, size, first, stop, total,
                          preview ? preview->data() : nullptr, pos.data(), dir.data());
        }
        return nb::make_tuple(pos.array(), dir.array());
    });
    m.def("sunflower", [](om::Array<double, -1> u, om::Array<double, -1> v,
                           std::size_t first, std::size_t total) {
        om::check_rows(u.size(), u, v);
        if (om::overlaps(u, v)) throw nb::value_error("pupil outputs must not overlap");
        if (!total) total = u.size();
        if (first > total || u.size() > total - first) throw nb::value_error("invalid pupil range");
        nb::gil_scoped_release release;
        for (std::size_t i = 0; i < u.size(); ++i) {
            const auto [x, y] = optomech::sunflower(first + i, total);
            u(i) = x;
            v(i) = y;
        }
    }, nb::arg("u").noconvert(), nb::arg("v").noconvert(), nb::arg("first") = 0, nb::arg("total") = 0);
}
