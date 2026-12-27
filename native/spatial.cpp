// Nearest neighbours and close pairs for beamlet launch and power.
#include "owned.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace {
using om::Array;
using I = std::int64_t;
using Plane = Array<const double, -1, 2>;
using Points = Array<const double, -1, -1>;
using Indices = Array<const I, -1>;

void spatial_nearest(Plane pts, I k, Array<I, -1, -1> out) {
    const I n = pts.shape(0);
    om::check_rows(n, pts, out);
    if (k < 0 || (k && k >= n) || out.shape(1) != size_t(k) || om::overlaps(pts, out))
        throw nb::value_error("Invalid neighbour count or output buffer");
    if (!k) return;
    nb::gil_scoped_release release;
    double x0 = pts(0, 0), y0 = pts(0, 1), x1 = x0, y1 = y0;
    for (I i = 0; i < n; ++i) {
        if (!std::isfinite(pts(i, 0)) || !std::isfinite(pts(i, 1)))
            throw std::invalid_argument("nearest needs finite points");
        x0 = std::min(x0, pts(i, 0));
        x1 = std::max(x1, pts(i, 0));
        y0 = std::min(y0, pts(i, 1));
        y1 = std::max(y1, pts(i, 1));
    }

    // About two points per cell. Use a single cell on a degenerate axis.
    const double dx = x1 - x0, dy = y1 - y0;
    double side = std::sqrt(dx * dy / (n / 2.0));
    if (!(side > 0)) side = std::max(dx, dy) / (n / 2.0);
    auto extent = [&](double span) -> I {
        if (!(side > 0) || !std::isfinite(side)) return 1;
        return I(std::min(span / side, double(n - 1))) + 1;
    };
    I gx = extent(dx), gy = extent(dy);
    // If the cell area underflows on both axes, fall back to a direct search.
    if (gx > 4 * n / gy) gx = gy = 1;
    const double inf = std::numeric_limits<double>::infinity();
    const double hx = gx > 1 ? dx / gx : inf, hy = gy > 1 ? dy / gy : inf;
    const double h = std::min(hx, hy);
    auto coord = [](double distance, double width, I count) -> I {
        if (count == 1 || !width) return 0;
        return I(std::min(distance / width, double(count - 1)));
    };
    std::vector<I> cell(n), start(gx * gy + 1), members(n);
    for (I i = 0; i < n; ++i) {
        cell[i] = coord(pts(i, 0) - x0, hx, gx) * gy + coord(pts(i, 1) - y0, hy, gy);
        ++start[cell[i] + 1];
    }
    for (I c = 0; c < gx * gy; ++c) start[c + 1] += start[c];
    auto fill = start;
    for (I i = 0; i < n; ++i) members[fill[cell[i]]++] = i;

    // Lexicographic (squared distance, index) order resolves exact ties.
    using Candidate = std::pair<double, I>;
    std::vector<Candidate> best(k);
    for (I i = 0; i < n; ++i) {
        const I cx = cell[i] / gy, cy = cell[i] % gy;
        I found = 0;
        auto visit = [&](I a, I b) {
            const I c = a * gy + b;
            for (I m = start[c]; m < start[c + 1]; ++m) {
                const I j = members[m];
                if (j == i) continue;
                const double x = pts(j, 0) - pts(i, 0), y = pts(j, 1) - pts(i, 1);
                const Candidate candidate{x*x + y*y, j};
                if (found == k && !(candidate < best.back())) continue;
                I at = std::min(found, k - 1);
                while (at && candidate < best[at - 1]) {
                    best[at] = best[at - 1];
                    --at;
                }
                best[at] = candidate;
                if (found < k) ++found;
            }
        };
        const I last = std::max({cx, cy, gx - 1 - cx, gy - 1 - cy});
        for (I ring = 0; ring <= last; ++ring) {
            const I lo = std::max<I>(0, cx - ring), hi = std::min(gx - 1, cx + ring);
            for (I a = lo; a <= hi; ++a) {
                if (a == cx - ring || a == cx + ring) {
                    for (I b = std::max<I>(0, cy - ring); b <= std::min(gy - 1, cy + ring); ++b)
                        visit(a, b);
                } else {
                    if (cy >= ring) visit(a, cy - ring);
                    if (cy + ring < gy) visit(a, cy + ring);
                }
            }
            // The next ring can still contain an equally near point with a lower index.
            const double reach = ring * h;
            if (found == k && best.back().first < reach * reach) break;
        }
        for (I m = 0; m < k; ++m) out(i, m) = best[m].second;
    }
}

size_t spatial_sweep(Points pts, Indices order, double radius, Array<I, -1, 2> out) {
    const size_t n = pts.shape(0), dim = pts.shape(1), capacity = out.shape(0);
    om::check_rows(n, pts, order);
    om::check_rows(capacity, out);
    if (!dim || om::overlaps(pts, out) || om::overlaps(order, out))
        throw nb::value_error("Expected points with at least one axis and disjoint pair storage");
    nb::gil_scoped_release release;
    for (size_t a = 0; a < n; ++a)
        if (size_t(order(a)) >= n) throw std::invalid_argument("Sweep index outside point table");
    size_t count = 0;
    for (size_t a = 0; a < n; ++a) {
        const I i = order(a);
        for (size_t b = a + 1; b < n; ++b) {
            const I j = order(b);
            if (pts(j, 0) - pts(i, 0) > radius) break;
            size_t d = 1;
            while (d < dim && !(std::abs(pts(j, d) - pts(i, d)) > radius)) ++d;
            if (d != dim) continue;
            if (capacity) {
                if (count >= capacity) throw std::invalid_argument("Pair output buffer is too small");
                out(count, 0) = std::min(i, j);
                out(count, 1) = std::max(i, j);
            }
            ++count;
        }
    }
    return count;
}
} // namespace

void bind_spatial(nb::module_ &m) {
    using namespace nb::literals;
    m.def("spatial_nearest", &spatial_nearest, "pts"_a.noconvert(), "k"_a, "out"_a.noconvert());
    m.def("spatial_sweep", &spatial_sweep, "pts"_a.noconvert(), "order"_a.noconvert(), "radius"_a,
          "out"_a.noconvert());
}
