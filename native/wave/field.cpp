#include "bindings/owned.h"
#include "wave/field_core.h"
#include "wave/beam_moments.h"
#include <nanobind/stl/array.h>

#include <nanobind/stl/optional.h>
#include <memory>

namespace nb = nanobind;
namespace {
using namespace optomech::field;
using om::Array;
using om::overlaps;
using XY = Array<const double, -1, 2>;
using Jones = Array<const Complex, -1, 2>;

// Return the selected evaluator for numerical regression tests.
bool field_sum(XY q, XY p, Array<const double, -1> opl, Array<const Complex, -1, 2, 2> Q,
               Array<const Complex, -1> c, double k, XY pts, bool grad,
               Array<Complex, -1, -1> E, Array<Complex, -1, -1, 2> dE,
               std::optional<Jones> pol, std::optional<Jones> paired, size_t offset, size_t workers,
               bool resume, bool finish) {
    const size_t n = q.shape(0), m = pts.shape(0), stride = E.shape(1);
    const size_t channels = paired ? 4 : pol ? 2 : 1;
    if (!workers || (paired && !pol))
        throw nb::value_error("Expected positive worker count and a Jones vector for each paired copy");
    if (p.shape(0) != n || opl.shape(0) != n || Q.shape(0) != n || c.shape(0) != n ||
        (pol && pol->shape(0) != n) || (paired && paired->shape(0) != n))
        throw nb::value_error("Beamlet row counts must match");
    if (E.shape(0) != m || offset > stride || stride - offset < channels ||
        dE.shape(0) != (grad ? m : 0) || dE.shape(1) != (grad ? stride : 0))
        throw nb::value_error("Incorrect field output dimensions");
    auto check_input = [&](const auto &a) {
        if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(double) || overlaps(a, E) || overlaps(a, dE))
            throw nb::value_error("Expected aligned field inputs disjoint from outputs");
    };
    check_input(q);
    check_input(p);
    check_input(opl);
    check_input(Q);
    check_input(c);
    check_input(pts);
    if (pol) check_input(*pol);
    if (paired) check_input(*paired);
    if (reinterpret_cast<std::uintptr_t>(E.data()) % alignof(Complex) ||
        reinterpret_cast<std::uintptr_t>(dE.data()) % alignof(Complex) || overlaps(E, dE))
        throw nb::value_error("Expected aligned disjoint field outputs");

    Field field{q.data(), p.data(), opl.data(), Q.data(), c.data(), k, pts.data(),
                pol ? pol->data() : nullptr, paired ? paired->data() : nullptr,
                E.data(), dE.data(), n, stride, offset, resume, finish};
    nb::gil_scoped_release release;
    return evaluate(field, m, workers, grad);
}

// Share one lifetime across the source columns, without copying through
// Python lists or allocating a second ray bundle.
nb::tuple wave_launch(std::size_t n, double wavelength, double diameter, double waist,
                      double first_optic_mm, bool gaussian, std::optional<XY> preview) {
    if (preview) om::check_rows(n, *preview);
    auto data = std::make_unique<Launch>();
    {
        nb::gil_scoped_release release;
        *data = launch(n, wavelength, diameter, waist, first_optic_mm, gaussian,
                       preview ? preview->data() : nullptr);
    }
    nb::capsule owner(data.get(), [](void* p) noexcept { delete static_cast<Launch*>(p); });
    auto& l = *data.release();
    auto column = [&](std::vector<double>& v, std::size_t width=1) {
        const std::size_t shape[]{n, width};
        return nb::ndarray<nb::numpy, double>(v.data(), width == 1 ? 1 : 2, shape, owner);
    };
    return nb::make_tuple(l.angle ? "angle" : "position", column(l.sample, 2), l.spacing,
                          column(l.pos, 3), column(l.dir, 3), column(l.weight), column(l.area),
                          column(l.opl), l.wavelength_mm, l.w, l.curvature, l.flat, l.w0, l.z_waist);
}
} // namespace

void bind_field(nb::module_ &m) {
    using namespace nb::literals;
    using Symmetric=std::array<double,3>;
    auto tensor=[](Symmetric t){return iso::Tensor{t[0],t[1],t[2]};};
    m.attr("ISO_ALIGNED")=iso::aligned;
    m.attr("ISO_ROUND")=iso::round_beam;
    m.attr("ISO_FAR")=iso::iso_far;
    m.attr("ISO_WINDOW")=iso::iso_width;
    m.def("iso_mixing",[=](Symmetric w,Symmetric x,Symmetric u,double phi){
        return iso::mixing(tensor(w),tensor(x),tensor(u),phi);
    });
    m.def("iso_angle",[=](Symmetric w,Symmetric x,Symmetric u){
        return iso::principal(tensor(w),tensor(x),tensor(u));
    });
    m.def("iso_planes",[](iso::Pair w,iso::Pair x,iso::Pair u){
        auto p=iso::caustic_plan(w,x,u);
        return nb::make_tuple(p.z,p.far);
    });
    m.def("iso_beam",[](iso::Pair here,iso::Pair z,iso::Pair a,iso::Pair x,iso::Pair u,double k){
        iso::Summary result;
        iso::finish(result,here,z,a,x,u,k);
        return nb::make_tuple(result.diameter,result.waist,result.shift,result.rayleigh,result.m2);
    });
    m.attr("WAVE_TRUNCATION") = truncation;
    m.def("gaussian_beam", [](double wavelength, double diameter, double waist) {
        const auto [lam, w0, zr, radius, curvature] = gaussian_beam(wavelength, diameter, waist);
        return nb::make_tuple(lam, w0, zr, radius, curvature);
    });
    m.def("sunflower_area", [](std::size_t n) {
        om::Owned<double> a(n);
        for (std::size_t i = 0; i < n; ++i) a[i] = ring_area(i,n);
        return a.array();
    });
    m.def("wave_launch", &wave_launch, "n"_a, "wavelength"_a, "diameter"_a, "waist"_a,
          "first_optic_mm"_a, "gaussian"_a, "preview"_a.none());
    m.def("field_sum", &field_sum, "q"_a.noconvert(), "p"_a.noconvert(), "opl"_a.noconvert(),
          "Q"_a.noconvert(), "c"_a.noconvert(), "k"_a, "pts"_a.noconvert(), "grad"_a,
          "E"_a.noconvert(), "dE"_a.noconvert(), "pol"_a.none().noconvert(),
          "paired"_a.none().noconvert(), "offset"_a, "workers"_a, "resume"_a=false, "finish"_a=true);
}
