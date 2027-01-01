#include "transport.h"
#include "transport_check.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace om::transport {
using std::size_t;

void SceneIndex::build(physics::View<const double, 2> sf, physics::View<const double, 2> bf,
                       I minimum, I leaf) {
    using namespace physics;
    require(sf.shape[1] == NF && bf.shape[1] >= NB && leaf > 0, "Invalid spatial index inputs");
    const I n = sf.shape[0], count = n + bf.shape[0];
    auto clear = [&] {
        bounds.clear();
        nodes.clear();
        order.clear();
    };
    if (!count || count < minimum) return clear();

    // Surface spheres cover near-aperture misses too. For bodies, intersect
    // the sphere's box with the world bounds of the oriented box or cylinder.
    struct Object { Vec center, extent; };
    std::vector<Object> objects(count);
    for (I k = 0; k < count; ++k) {
        auto &[center, extent] = objects[k];
        const I j = k - n;
        const double radius = std::sqrt(k < n ? sf(k, BR2) : bf(j, B_BR2));
        if (!std::isfinite(radius)) return clear(); // Fall back to the linear search.
        for (I a = 0; a < 3; ++a) {
            center[a] = k < n ? sf(k, O + a) : bf(j, B_C + a);
            if (!std::isfinite(center[a])) return clear();
            extent[a] = radius;
            if (k >= n) {
                double half = 0;
                for (I d = 0; d < 3; ++d) {
                    const I h = d == 1 && bf(j, B_ROUND) == 1.0 ? 0 : d;
                    half += std::abs(bf(j, B_AX + 3 * d + a)) * bf(j, B_H + h);
                }
                if (half >= 0) extent[a] = std::min(radius, half);
            }
        }
    }

    if (I(order.size()) != count || previous_leaf != leaf) {
        clear();
        previous_leaf = leaf;
        order.resize(count);
        std::iota(order.begin(), order.end(), I(0));
        auto emit = [&](auto &self, I first, I end) -> void {
            const I node = I(nodes.size()) / NXI;
            nodes.insert(nodes.end(), {first, 0, 0});
            if (end - first <= leaf) {
                nodes[node * NXI + X_COUNT] = end - first;
            } else {
                Vec lo = objects[order[first]].center, hi = lo;
                for (I i = first + 1; i < end; ++i)
                    for (I a = 0; a < 3; ++a) {
                        lo[a] = std::min(lo[a], objects[order[i]].center[a]);
                        hi[a] = std::max(hi[a], objects[order[i]].center[a]);
                    }
                I axis = 0;
                for (I a = 1; a < 3; ++a)
                    if (hi[a] - lo[a] > hi[axis] - lo[axis]) axis = a;
                const I mid = first + (end - first) / 2;
                std::nth_element(order.begin() + first, order.begin() + mid, order.begin() + end,
                    [&](I i, I j) {
                        return std::tie(objects[i].center[axis], i) < std::tie(objects[j].center[axis], j);
                    });
                self(self, first, mid);
                self(self, mid, end);
            }
            nodes[node * NXI + X_SKIP] = I(nodes.size()) / NXI;
        };
        emit(emit, 0, count);
    }

    // Reverse depth-first order visits both children before their parent.
    const I size = I(nodes.size()) / NXI;
    bounds.resize(size * NX);
    for (I i = size; i-- > 0;) {
        const I first = nodes[i * NXI + X_FIRST], length = nodes[i * NXI + X_COUNT];
        auto *box = bounds.data() + i * NX;
        if (length) {
            for (I a = 0; a < 3; ++a) {
                double lo = Infinity, hi = -Infinity;
                for (I j = first; j < first + length; ++j) {
                    const auto &[center, extent] = objects[order[j]];
                    lo = std::min(lo, center[a] - extent[a]);
                    hi = std::max(hi, center[a] + extent[a]);
                }
                box[X_LO + a] = lo - (1e-6 + 1e-9 * std::abs(lo));
                box[X_HI + a] = hi + (1e-6 + 1e-9 * std::abs(hi));
            }
        } else {
            const auto *left = box + NX;
            const auto *right = bounds.data() + nodes[(i + 1) * NXI + X_SKIP] * NX;
            for (I a = 0; a < 3; ++a) {
                box[X_LO + a] = std::min(left[X_LO + a], right[X_LO + a]);
                box[X_HI + a] = std::max(left[X_HI + a], right[X_HI + a]);
            }
        }
    }
}

Tables packed_tables(const Packed& p) {
    using namespace physics;
    const I n = I(p.names.size());
    auto rows = [](I count, I stride, size_t size) {
        return stride > 0 && size / stride == size_t(count) && size % stride == 0;
    };
    require(n > 0 && rows(n, NF, p.sf.size()) && rows(n, NI, p.si.size()) &&
            rows(n, p.n_asph, p.sa.size()) && rows(n, p.n_poly, p.sp.size() / 2) && !(p.sp.size() % 2) &&
            p.body_stride >= NB && !(p.bf.size() % p.body_stride) &&
            !(p.ntab.size() % (n * NTAB_COLS)) && rows(8, p.n_spectrum, p.ss.size()) &&
            (p.monitor_direction.empty() || p.monitor_direction.size() == size_t(n)),
            "Invalid packed geometry dimensions");
    const I b = I(p.bf.size() / p.body_stride), nw = I(p.ntab.size() / (n * NTAB_COLS));
    Tables t{{p.sf.data(), {n, NF}}, {p.si.data(), {n, NI}}, {p.sa.data(), {n, p.n_asph}},
             {p.sp.data(), {n, p.n_poly, 2}}, {p.bf.data(), {b, p.body_stride}},
             {p.ntab.data(), {n, nw, NTAB_COLS}}, {p.ss.data(), {8, p.n_spectrum}}};
    if (!p.monitor_direction.empty()) t.monitor_direction = p.monitor_direction.data();
    return t;
}

Result trace(const std::vector<Ray> &rays, const Packed &p, const Params &params,
             const std::vector<bool>* selected_ids) {
    auto t = packed_tables(p);
    SceneIndex index;
    if (params.cull) {
        index.build(t.sf, t.bf);
        const I size = I(index.nodes.size()) / physics::NXI;
        t.xf = {index.bounds.data(), {size, physics::NX}};
        t.xi = {index.nodes.data(), {size, physics::NXI}};
        t.xo = {index.order.data(), {I(index.order.size())}};
    }
    std::vector<State> live;
    live.reserve(rays.size());
    std::vector<Polarization> pol;
    if (params.polarized) pol.reserve(rays.size());
    std::unordered_map<std::string, I> chief;
    std::vector<const std::string *> sources(rays.size());
    for (const auto &r : rays) {
        const I id = r.id == -1 ? I(&r-rays.data()) : r.id;
        require(size_t(id) < rays.size() && (r.copy == 0 || (params.polarized && r.copy == 1)),
                "Invalid polarization launch id or copy");
        if (selected_ids && !selected_ids->at(id)) continue;
        sources[id] = &r.source;
        live.push_back({r.pos, r.dir, r.power, r.medium, r.opl, r.wavelength_nm, id, r.wi,
                        r.copy * copy_seed, -1, chief.emplace(r.source, id).first->second == id,
                        0, 0, std::int32_t(r.copy * copy_seed)});
        if (params.polarized) pol.push_back({r.field, r.copy});
    }
    Result result = propagate(std::move(live), t, params, std::move(pol));
    for (auto *group : {&result.hits, &result.ghost_hits})
        for (auto &h : *group) {
            h.source = *sources[h.id];
            h.detector = p.names[h.surface];
        }
    return result;
}
} // namespace om::transport
