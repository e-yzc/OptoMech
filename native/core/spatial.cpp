// Nearest neighbours and close pairs for beamlet launch and power.
#include "bindings/owned.h"

#include "wave/beam_spatial.h"

namespace nb = nanobind;
namespace {
using om::Array;
using I = std::int64_t;
using Plane = Array<const double, -1, 2>;
using Points = Array<const double, -1, -1>;
using Indices = Array<const I, -1>;

template<class Index>
void spatial_nearest(Plane pts, I k, Array<Index, -1, -1> out) {
    const I n = pts.shape(0);
    om::check_rows(n, pts, out);
    if (k < 0 || (k && k >= n) || out.shape(1) != size_t(k) || om::overlaps(pts, out))
        throw nb::value_error("Invalid neighbour count or output buffer");
    if (!k) return;
    nb::gil_scoped_release release;
    om::spatial::nearest(pts.data(), n, k, out.data());
}

size_t spatial_sweep(Points pts, Indices order, double radius, Array<I, -1, 2> out) {
    const size_t n = pts.shape(0), dim = pts.shape(1), capacity = out.shape(0);
    om::check_rows(n, pts, order);
    om::check_rows(capacity, out);
    if (!dim || om::overlaps(pts, out) || om::overlaps(order, out))
        throw nb::value_error("Expected points with at least one axis and disjoint pair storage");
    nb::gil_scoped_release release;
    return om::spatial::sweep(pts.data(), n, dim, order.data(), radius, [&](size_t count, I i, I j) {
        if (capacity) {
            if (count >= capacity) throw std::invalid_argument("Pair output buffer is too small");
            out(count, 0) = i;
            out(count, 1) = j;
        }
        return true;
    });
}
} // namespace

void bind_spatial(nb::module_ &m) {
    using namespace nb::literals;
    m.def("spatial_nearest", &spatial_nearest<I>, "pts"_a.noconvert(), "k"_a, "out"_a.noconvert());
    m.def("spatial_nearest", &spatial_nearest<std::int32_t>, "pts"_a.noconvert(), "k"_a, "out"_a.noconvert());
    m.def("spatial_sweep", &spatial_sweep, "pts"_a.noconvert(), "order"_a.noconvert(), "radius"_a,
          "out"_a.noconvert());
}
