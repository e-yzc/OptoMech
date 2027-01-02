// Conservative broad phase for small groups of neighbouring launches.
// The first ray suggests a face. Each ray still intersects it independently,
// and every competing object overlapping the swept box gets the usual test.
#pragma once

constexpr size_t packet_size = 128;
constexpr I route_limit = 64;

struct PacketBox {
    Vec lo, hi;

    void include(const Vec &p) {
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], p[a]);
            hi[a] = std::max(hi[a], p[a]);
        }
    }

    // The entire packet segment lies inside this world box. If both local
    // transverse coordinates stay strictly inside the cylinder, no ray can
    // meet the circular edge, regardless of the axial limits of its rims.
    bool inside_edge(const Tables &t, I k) const {
        if (t.si(k, I_KIND) != KIND_EDGE || t.si(k, I_SHAPE) == 0) return false;
        double bound[2] = {};
        for (int a = 0; a < 3; ++a) {
            const double origin = t.sf(k, O + a);
            const double reach =
                std::max(std::abs(lo[a] - origin), std::abs(hi[a] - origin)) + 1e-6 + 1e-9 * std::abs(origin);
            for (int j = 0; j < 2; ++j)
                bound[j] += reach * std::abs(t.sf(k, R0 + 3 * a + j));
        }
        return square(bound[0]) + square(bound[1]) < square(t.sf(k, APRAD));
    }

    bool overlaps(const PacketBox &other) const {
        for (int a = 0; a < 3; ++a)
            if (lo[a] > other.hi[a] || hi[a] < other.lo[a]) return false;
        return true;
    }
};

// Load only live lanes. Geometry alone suffices for single-bounce searches.
// The verified route retains these columns through every successive face.
struct alignas(64) PacketGeometry {
    double x[packet_size], y[packet_size], z[packet_size];
    double dx[packet_size], dy[packet_size], dz[packet_size];

    PacketGeometry(const State *input, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            const auto &r = input[i];
            x[i] = r.pos[0];
            y[i] = r.pos[1];
            z[i] = r.pos[2];
            dx[i] = r.dir[0];
            dy[i] = r.dir[1];
            dz[i] = r.dir[2];
        }
    }

    Vec pos(size_t i) const { return {x[i], y[i], z[i]}; }
    Vec dir(size_t i) const { return {dx[i], dy[i], dz[i]}; }
};

struct PacketState : PacketGeometry {
    double power[packet_size], medium[packet_size], opl[packet_size];
    I wi[packet_size];

    PacketState(const State *input, size_t count) : PacketGeometry(input, count) {
        for (size_t i = 0; i < count; ++i) {
            const auto &r = input[i];
            power[i] = r.power;
            medium[i] = r.medium;
            opl[i] = r.opl;
            wi[i] = r.wi;
        }
    }
};

#include "tracing/transport_simd.h"

struct PacketSearch {
    std::vector<PacketBox> boxes;
    bool enabled = false;

    PacketSearch(const Tables &t, const Params &params, size_t count) {
        const auto &sf = t.sf;
        const I n = sf.shape[0];
        if (!params.cull || count < 1024 || n < 6 || t.bf.shape[0]) return;
        boxes.resize(n);
        for (I k = 0; k < n; ++k) {
            const I kind = t.si(k, I_KIND);
            if (kind != KIND_REFRACT && kind != KIND_EDGE && kind != KIND_MIRROR && kind != KIND_DETECTOR) return;
            const double radius = std::sqrt(sf(k, BR2));
            if (!std::isfinite(radius)) return;
            for (int a = 0; a < 3; ++a) {
                // BR2 includes the doubled aperture for clipping. Project that
                // sphere's radial extent and the sag slab onto each world axis.
                double extent = radius;
                if (kind != KIND_EDGE && !t.si(k, I_NASPH) && !t.si(k, I_TOR) && sf(k, K1) == 1 &&
                    sf(k, WY) == 1) {
                    const double sag = sag_reach(k, sf(k, BR2), sf, t.si, t.sa);
                    const I j = R0 + 3 * a;
                    extent = std::min(radius,
                                      radius * std::hypot(sf(k, j), sf(k, j + 1)) + sag * std::abs(sf(k, j + 2)));
                }
                const double center = sf(k, O + a);
                extent += 1e-6 + 1e-9 * (std::abs(center) + radius);
                boxes[k].lo[a] = center - extent;
                boxes[k].hi[a] = center + extent;
            }
        }
        enabled = true;
    }

    // Any ambiguous packet is retraced by the regular scheduler with full
    // clipping, tie handling and diagnostics. Nothing has been committed yet.
    I find(const Tables &t, const PacketGeometry &rays, size_t count, double *distances, I hint, double *scratch) const {
        const I n = t.sf.shape[0];
        View<double, 1> clip{scratch, {n}}, hits{nullptr, {0}};
        if (hint < 0) {
            const auto &[x, y, z] = rays.pos(0);
            const auto &[dx, dy, dz] = rays.dir(0);
            std::tie(std::ignore, hint) =
                nearest_ray(x, y, z, dx, dy, dz, n, 0, epsilon, true, t.sf, t.si, t.sa, t.sp, t.bf, clip, hits);
        }
        if (hint < 0 || hint >= n || t.si(hint, I_KIND) == KIND_EDGE) return -1;
        PacketBox swept{rays.pos(0), rays.pos(0)};
        size_t first = 0;
#ifdef OM_ORDERED_PACKED
        if (simple_quadric(t, hint) && t.si(hint, I_SHAPE) <= 0 && t.sf(hint, STOP_X) == 0) {
            first = count - count % 2;
            if (!intersect_pairs(t, hint, rays, first, distances)) return -1;
        }
#endif
        for (size_t i = first; i < count; ++i) {
            const auto &[x, y, z] = rays.pos(i);
            const auto &[dx, dy, dz] = rays.dir(i);
            auto [d, k] = try_object(hint, Infinity, -1, x, y, z, dx, dy, dz, epsilon, true, t.sf, t.si, t.sa,
                                     t.sp, t.bf, clip, hits);
            if (k != hint || scratch[k] < d) return -1;
            distances[i] = d;
        }
        for (size_t i = 0; i < count; ++i) {
            const auto &[x, y, z] = rays.pos(i);
            const auto &[dx, dy, dz] = rays.dir(i);
            const auto d = distances[i];
            swept.include({x, y, z});
            swept.include({x + d * dx, y + d * dy, z + d * dz});
        }
        auto clear = [&](I k) {
            if (k == hint || !swept.overlaps(boxes[k]) || swept.inside_edge(t, k)) return true;
            size_t start = 0;
#ifdef OM_ORDERED_PACKED
            start = clear_prefix(t, k, rays, count, distances);
#endif
            for (size_t i = start; i < count; ++i) {
                const auto &[x, y, z] = rays.pos(i);
                const auto &[dx, dy, dz] = rays.dir(i);
                scratch[k] = Infinity;
                auto [d, object] = try_object(k, distances[i], hint, x, y, z, dx, dy, dz, epsilon, true, t.sf,
                                              t.si, t.sa, t.sp, t.bf, clip, hits);
                if (object != hint || scratch[k] < d) return false;
            }
            return true;
        };
        // The number of possible competitors is independent of route depth.
        // Prune whole subtrees for large scenes, retaining per-face checks.
        if (t.xi.shape[0] && n > 32) {
            for (I j = 0; j < t.xi.shape[0];) {
                bool overlaps = true;
                for (I a = 0; a < 3; ++a)
                    if (swept.hi[a] < t.xf(j, X_LO + a) || swept.lo[a] > t.xf(j, X_HI + a))
                        overlaps = false;
                if (!overlaps) {
                    j = t.xi(j, X_SKIP);
                    continue;
                }
                const I start = t.xi(j, X_FIRST);
                for (I m = start; m < start + t.xi(j, X_COUNT); ++m)
                    if (!clear(t.xo(m))) return -1;
                ++j;
            }
        } else {
            for (I k = 0; k < n; ++k)
                if (!clear(k)) return -1;
        }
        return hint;
    }
};

// Trace intact packets through a common route without materializing a Step
// per ray at each bounce. The first packet discovers the route. Subsequent
// packets must independently certify every crossing before using it.
struct Deposit {
    size_t bin;
    double power;
};

struct Route {
    I faces[route_limit];
    size_t depth = 0;

    bool trace_packet(const PacketSearch &search, const Tables &t, const State *input, size_t count, Hit *output,
                      DetectorColumns *columns, size_t offset, double *powers, size_t stride, size_t limit,
                      bool discover, double *scratch, const BinnedSink *sink, Deposit *deposits) {
        // Only a common, non-branching sequence reaches this detector. Its
        // path recurrence depends on face indices alone, so advance it once
        // per packet. Different incoming seeds use the general scheduler.
        I path = input[0].path, bias = input[0].path_bias;
        for (size_t i = 0; i < count; ++i)
            if (input[i].order || input[i].path != path || input[i].path_bias != bias) return false;
        PacketState rays(input, count);
        double distances[packet_size];
        for (size_t j = 0; j < limit; ++j) {
            const I k = search.find(t, rays, count, distances, discover ? -1 : faces[j], scratch);
            if (k < 0) return false;
            if (discover) faces[j] = k;
            const bool detector = t.si(k, I_KIND) == KIND_DETECTOR;
            bias = bias * multiplier % modulus;
            // The aperture has been checked for every lane. Without a stop
            // the detector only needs the incident direction and local point.
            if (detector && !t.sf(k, STOP_X) && !t.sf(k, STOPRAD)) {
                const I detected_path = (path * multiplier + k + 1) % modulus;
                for (size_t i = 0; i < count; ++i) {
                    const auto [dx, dy, dz] = rays.dir(i);
                    const auto [u, v, w] = local(k, dx, dy, dz, t.sf);
                    if (w < 0.) return false;
                    const double d = distances[i], power = rays.power[i];
                    const auto [x, y, z] = local_point(k, rays.x[i] + d * dx, rays.y[i] + d * dy,
                                                       rays.z[i] + d * dz, t.sf);
                    const auto id = size_t(input[i].id);
                    const auto nm = input[i].wavelength_nm;
                    powers[j * stride + i] = power;
                    if (sink) {
                        deposits[offset + i] = {sink->locate(k, id, nm, w, x, y), power};
                    } else if (columns || output) {
                        Hit hit{{}, {}, id, x, y, power, rays.opl[i] + rays.medium[i] * d, {u, v, w},
                                nm, detected_path, k, {}, 0, 0, input[i].via,
                                (detected_path - bias + modulus) % modulus};
                        if (columns) columns->store(offset + i, hit);
                        else output[offset + i] = std::move(hit);
                    }
                }
                if (discover) depth = j + 1;
                return true;
            }
            if (detector) return false; // ring stops require full diagnostics
            size_t first = 0;
#ifdef OM_ORDERED_PACKED
            if (t.si(k, I_KIND) == KIND_REFRACT)
                first = respond_pairs<false>(t, k, rays, distances, count, powers + j * stride);
            else if (t.si(k, I_KIND) == KIND_MIRROR)
                first = respond_pairs<true>(t, k, rays, distances, count, powers + j * stride);
#endif
            for (size_t i = first; i < count; ++i) {
                const auto [x, y, z] = rays.pos(i);
                const auto [dx, dy, dz] = rays.dir(i);
                const auto h = interact_ray(k, distances[i], x, y, z, dx, dy, dz, rays.medium[i], rays.power[i],
                                            rays.opl[i], rays.wi[i], path, false, false, 0., 0., 0., 0., 0., 0.,
                                            multiplier, modulus, t.sf, t.si, t.sa, t.ntab, t.ss);
                if (h.wrong || h.tir) return false;
                powers[j * stride + i] = rays.power[i];
                if (h.status != CONTINUES) return false;
                rays.x[i] = h.x;
                rays.y[i] = h.y;
                rays.z[i] = h.z;
                rays.dx[i] = h.dx;
                rays.dy[i] = h.dy;
                rays.dz[i] = h.dz;
                rays.power[i] = h.power;
                rays.medium[i] = h.index;
                rays.opl[i] = h.opl;
            }
            path = (path * multiplier + k + 1) % modulus;
        }
        return false;
    }
};

bool trace_route(const PacketSearch &search, const Tables &t, const Params &params,
                 const std::vector<State> &input, Result &out) {
    if (!search.enabled || params.recording != Recording::None || params.polarized || params.ghost_order ||
        params.wave_history || params.report_tallies || params.solid)
        return false;
    constexpr size_t tile = 32768;
    const size_t stride = std::min(tile, input.size());
    const size_t limit = std::min<I>(route_limit, params.max_bounces);
    Route route;
    const size_t workers = std::min(params.workers, (stride + packet_size - 1) / packet_size);
    std::vector<double> scratch(workers * search.boxes.size());
    // Probe before allocating the detector output. A failed trial has no
    // external effects, so the regular scheduler can restart from input.
    std::vector<double> powers(packet_size * limit);

    if (!route.trace_packet(search, t, input.data(), packet_size, nullptr, nullptr, 0, powers.data(), packet_size,
                            limit, true, scratch.data(), nullptr, nullptr))
        return false;
    powers.resize(stride * route.depth);
    auto *columns = !params.sink && params.allocate_columns ? params.allocate_columns(input.size()) : nullptr;
    auto *sink = dynamic_cast<BinnedSink *>(params.sink);
    std::vector<Deposit> deposits(sink ? input.size() : 0);
    std::vector<Hit> hits(columns || sink ? 0 : input.size());
    std::vector<double> totals(route.depth);
    for (size_t start = 0; start < input.size(); start += stride) {
        const size_t rows = std::min(stride, input.size() - start);
        std::atomic<bool> failed{false};
        std::atomic<size_t> next{0};
        std::atomic<size_t> worker{0};
        parallel_for((rows + packet_size - 1) / packet_size, workers, [&](auto, auto) {
            double *local = scratch.data() + worker.fetch_add(1, std::memory_order_relaxed) * search.boxes.size();
            while (!failed.load(std::memory_order_relaxed)) {
                const auto i = next.fetch_add(packet_size, std::memory_order_relaxed);
                if (i >= rows) break;
                if (!route.trace_packet(search, t, input.data() + start + i, std::min(packet_size, rows - i),
                                        hits.data(), columns, start + i, powers.data() + i, stride, route.depth,
                                        false, local, sink, deposits.data()))
                    failed.store(true, std::memory_order_relaxed);
            }
        });
        if (failed) return false;
        // Preserve launch order within a bounce and bounce order within a
        // surface, including when a route revisits a face.
        for (size_t j = 0; j < route.depth; ++j)
            for (size_t i = 0; i < rows; ++i)
                totals[j] += powers[j * stride + i];
    }
    for (size_t j = 0; j < route.depth; ++j) {
        out.surface_hits[route.faces[j]] += I(input.size());
        out.hit_power[route.faces[j]] += totals[j];
    }
    // No splits, losses or ghosts occurred on this route. Each bounce
    // consumed exactly one live ray per launch. Commit only after the last
    // packet succeeds, before delivering any hit to the caller.
    if (params.budget)
        for (size_t j = 0; j < route.depth; ++j)
            params.budget->record(j, I(input.size()), 0, params.max_rays, params.ghost_budget);
    if (sink) {
        for (const auto &d : deposits) sink->accumulate(d.bin, d.power);
    } else if (params.sink) {
        for (const auto &hit : hits) params.sink->add(hit);
    } else {
        out.wrote_columns = columns != nullptr;
        out.hits = std::move(hits);
    }
    return true;
}
