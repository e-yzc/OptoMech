#pragma once
#include "core/physics.h"
#include <utility>
#include <vector>

namespace om::spatial {
using physics::I;
template<class Index>
inline void nearest(const double* xy, I n, I k, Index* indices) {
    if (k < 0 || (k && k >= n) || n > std::numeric_limits<Index>::max()) throw std::invalid_argument("Invalid neighbour count");
    if (!k) return;
    physics::View<const double, 2> pts{xy, {n, 2}};
    physics::View<Index, 2> out{indices, {n, k}};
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
        for (I m = 0; m < k; ++m) out(i, m) = static_cast<Index>(best[m].second);
    }
}

template<class Emit>
size_t sweep(const double* points, size_t n, size_t dim, const I* order, double radius, Emit emit) {
    physics::View<const double, 2> pts{points, {I(n), I(dim)}};
    for (size_t a = 0; a < n; ++a)
        if (size_t(order[a]) >= n) throw std::invalid_argument("Sweep index outside point table");
    size_t count = 0;
    for (size_t a = 0; a < n; ++a) {
        const I i = order[a];
        for (size_t b = a + 1; b < n; ++b) {
            const I j = order[b];
            if (pts(j, 0) - pts(i, 0) > radius) break;
            size_t d = 1;
            while (d < dim && !(std::abs(pts(j, d) - pts(i, d)) > radius)) ++d;
            if (d != dim) continue;
            if (!emit(count, std::min(i,j), std::max(i,j))) return count;
            ++count;
        }
    }
    return count;
}
} // namespace om::spatial
