// Rasterize a mapped pupil in its original connectivity, never across an obstructed region.
#include "bindings/owned.h"
#include "sequential/ordered_mesh.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <optional>
#include <vector>
#include <nanobind/stl/optional.h>

namespace nb = nanobind;
namespace {
using Grid = om::Array<const double, -1, -1>;
using Mask = om::Array<const uint8_t, -1, -1>;
using Complex = std::complex<double>;
using Field = om::Array<const Complex, -1, -1>;

om::mesh::Mesh mesh(Grid u,Grid v,Mask valid) {
    const auto rows=u.shape(0),cols=u.shape(1);
    om::check_rows(rows,u,v,valid);
    if (rows<2 || cols<2 || cols!=v.shape(1) || cols!=valid.shape(1))
        throw nb::value_error("Invalid pupil mesh dimensions");
    return {u.data(),v.data(),valid.data(),rows,cols};
}

auto jacobian(Grid x, Grid y, Mask valid, double pitch) {
    auto m=mesh(x,y,valid);
    om::Owned<double> result(m.rows, m.cols);
    if (!std::isfinite(pitch) || pitch <= 0)
        throw nb::value_error("Invalid input pupil pitch");
    {
        nb::gil_scoped_release release;
        om::mesh::jacobian(m,pitch,result.data());
    }
    return result.array();
}

auto remap(Grid x, Grid y, Mask valid, Field field, double origin, double pitch, size_t n,
           std::optional<Grid> opl, std::optional<Mask> live, double half_wave) {
    auto m=mesh(x,y,valid);
    om::check_rows(m.rows, field);
    if (m.cols != field.shape(1) || n < 2 || n > 4096 || !std::isfinite(origin) || !std::isfinite(pitch) || pitch <= 0)
        throw nb::value_error("Invalid pupil remap grid");
    if (bool(opl) != bool(live) || (opl && (!(half_wave > 0) || !std::isfinite(half_wave)
            || opl->shape(0) != m.rows || opl->shape(1) != m.cols
            || live->shape(0) != m.rows || live->shape(1) != m.cols)))
        throw nb::value_error("Invalid optical path or illumination grid");
    const auto* path = opl ? opl->data() : nullptr;
    const auto* lit = live ? live->data() : nullptr;
    om::Owned<Complex> output(n, n);
    {
        nb::gil_scoped_release release;
        om::mesh::remap(m,field.data(),origin,pitch,n,output.data(),path,lit,half_wave);
    }
    return output.array();
}
} // namespace

void bind_mesh_map(nb::module_ &m) {
    using namespace nb::literals;
    m.def("mesh_jacobian", &jacobian, "x"_a.noconvert(), "y"_a.noconvert(), "valid"_a.noconvert(), "pitch"_a);
    m.def("mesh_remap", &remap, "x"_a.noconvert(), "y"_a.noconvert(), "valid"_a.noconvert(),
          "field"_a.noconvert(), "origin"_a, "pitch"_a, "samples"_a,
          "opl"_a.noconvert() = nb::none(), "live"_a.noconvert() = nb::none(), "half_wave"_a = 0.);
}
