// Per-bounce work buffers and parallel ray updates for transport.cpp.
#pragma once

// The sparse clipping events can be as numerous as rays times surfaces.
// Materialize only a bounded chunk, then tally it in launch order.
struct Step {
    double distance;
    I object;
    Interaction hit;
    ClipRange clips;
};

template <bool polarized>
void advance(const Tables &t, const Params &params, const State *rays, const Polarization *pol,
             I order_limit, size_t rows,
             Step *steps, unsigned char *clipping, double *scratch, I nhits, const PacketSearch &packets) {
    const I n = t.sf.shape[0], b = t.bf.shape[0];
    const size_t workers = rows < 64 ? 1 : std::min(params.workers, rows);
    std::vector<double> packet_scratch(packets.enabled ? workers * n : 0);
    parallel_for(workers, workers, [&](size_t start, size_t end) {
        const auto &[sf, si, sa, sp, bf, nt, ss, xf, xi, xo, direction] = t;
        for (size_t w = start; w < end; ++w) {
            View<double, 1> clip{scratch + w * (n + nhits), {n}}, hits{scratch + w * (n + nhits) + n, {nhits}};
            // Indexed walks only touch a subset of surfaces. Clear the scratch
            // once per worker, then recycle the written span after each ray.
            const bool indexed = params.cull && xi.shape[0];
            if (indexed)
                for (I c = 0; c < n; ++c) clip(c) = Infinity;
            I hint = -1;
            const size_t end_row = (w + 1) * rows / workers;
            double distances[packet_size];
            size_t first = w * rows / workers, next = first;
            I face = -1;
            for (size_t i = first; i < end_row; ++i) {
                if (packets.enabled && i == next) {
                    first = i;
                    next = std::min(end_row, i + packet_size);
                    const PacketGeometry packet(rays + i, next - i);
                    face = packets.find(t, packet, next - i, distances, hint, packet_scratch.data() + w * n);
                }
                const auto &r = rays[i];
                const auto [x, y, z] = r.pos;
                const auto [dx, dy, dz] = r.dir;
                auto &[distance, k, hit, clips] = steps[i];
                for (I j = 0; j < nhits; ++j) hits(j) = Infinity;
                if (face >= 0) {
                    k = face;
                    distance = distances[i-first];
                    clips = {n, 0};
                    hint = face;
                } else if (indexed) {
                    clips = {n, 0};
                    std::tie(distance, k) = nearest_indexed(x, y, z, dx, dy, dz, n, b, epsilon,
                        sf, si, sa, sp, bf, xf, xi, xo, xi.shape[0], clip, hits, hint, false, &clips);
                    hint = k;
                } else {
                    clips = {0, n};
                    std::tie(distance, k) = nearest_ray(x, y, z, dx, dy, dz, n, b, epsilon,
                        params.cull, sf, si, sa, sp, bf, clip, hits);
                }
                for (I c = clips.first; c < clips.end; ++c) {
                    clipping[i * n + c] = clip(c) < distance;
                    if (indexed) clip(c) = Infinity;
                }
                if (nhits && monitor_tie(k, distance, epsilon, si, hits) >= 0) {
                    k = -3;
                    continue;
                }
                const auto [a, b0, c, d, e, f] = polarized ? pol[i].field : RayField{};
                hit = interact_ray(k, distance, x, y, z, dx, dy, dz, r.medium, r.power, r.opl,
                                   r.wi, r.path, r.order < order_limit, polarized && tracked(a, b0, c, d, e, f),
                                   a, b0, c, d, e, f, multiplier, modulus,
                                   sf, si, sa, nt, ss);
            }
        }
    });
}

struct Segment {
    Vec start, end;
    I ray, surface, body;
    double wl, opl, medium, power;
    std::int8_t status;
    std::int32_t clipped;
    std::int8_t order;

    void append(Segments &out, I bounce) const {
        out.start.push_back(start);
        out.end.push_back(end);
        out.ray.push_back(ray);
        out.surface.push_back(surface);
        out.blocker.push_back(body);
        out.wavelength_nm.push_back(wl);
        out.bounce.push_back(bounce);
        if (order) {
            out.order.push_back(order);
            return;
        }
        out.opl.push_back(opl);
        out.index.push_back(medium);
        out.power.push_back(power);
        out.status.push_back(status);
        out.clipped.push_back(clipped);
    }
};

// Reserve the next bounce together, so the history columns grow only at
// bounce boundaries, even if the number of active rays changes after a split.
void reserve_history(Segments &s, size_t rows) {
    const size_t needed = s.ray.size() + rows;
    if (needed <= s.ray.capacity())
        return;
    const size_t capacity = std::max(needed, 2 * s.ray.capacity());
    auto reserve = [capacity](auto &...columns) { (columns.reserve(capacity), ...); };
    reserve(s.start, s.end, s.ray, s.surface, s.blocker, s.wavelength_nm, s.bounce,
            s.opl, s.index, s.power, s.status, s.clipped);
}

// Power totals are partial sums per bounce. Respect this addition order even
// when rays are split across workers and scratch chunks.
struct Totals {
    std::vector<double> hit, ring, behind, body, clipped, met, passed, through;
    Totals(I n, I b, bool pol) : hit(n), ring(n), behind(n), body(b), clipped(n),
                                   met(pol ? n : 0), passed(pol ? n : 0) {}

    void finish(Result &out) {
        auto add = [](auto &dest, auto &partial) {
            for (size_t i = 0; i < partial.size(); ++i) {
                dest[i] += partial[i];
                partial[i] = 0;
            }
        };
        add(out.hit_power, hit);
        add(out.through_power, through);
        add(out.stopped_power, ring);
        add(out.from_behind_power, behind);
        add(out.body_power, body);
        add(out.clipped_power, clipped);
        add(out.pol_met, met);
        add(out.pol_passed, passed);
    }
};
