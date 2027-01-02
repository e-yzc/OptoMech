// Included in nearest.cpp. Share the broad phase for one bounce, leaving
// splits, beamlet matching and all optical responses to the batch driver.
#pragma once

struct SegmentBox {
    double lo[3], hi[3];

    bool overlaps(const double *lower, const double *upper) const {
        for (int a = 0; a < 3; ++a)
            if (hi[a] < lower[a] || lo[a] > upper[a]) return false;
        return true;
    }
};

struct PacketIndex {
    // Keep per-call scratch bounded. Larger scenes use the ordinary BVH.
    static constexpr size_t capacity = 256;
    SegmentBox objects[capacity];

    bool prepare(View<const double, 2> sf, View<const double, 2> bf) {
        for (I k = 0; k < sf.shape[0] + bf.shape[0]; ++k) {
            IndexObject object;
            if (!object.set(k, sf, bf)) return false;
            for (int a = 0; a < 3; ++a) {
                const double center = object.center[a], half = object.extent[a];
                const double pad = 1e-6 + 1e-9 * (std::abs(center) + half);
                objects[k].lo[a] = center - half - pad;
                objects[k].hi[a] = center + half + pad;
            }
        }
        return true;
    }
};

struct PacketWalk {
    I hint = -1;
    static constexpr size_t limit = 32;
    I candidates[limit];
    size_t count = 0;

    // This walk belongs to one worker, one geometry and one nearest call.
    // Cache every object overlapping the expanded region, including the
    // current hint. The next packet may propose a different object.
    SegmentBox region;
    bool valid = false;

    bool contains(const SegmentBox &box) const {
        for (int a = 0; a < 3; ++a)
            if (box.lo[a] < region.lo[a] || box.hi[a] > region.hi[a]) return false;
        return true;
    }

    bool gather(const SegmentBox &box, const PacketIndex &index, View<const double, 2> xf,
                View<const I, 2> xi, View<const I, 1> xo, I nodes, I active) {
        if (valid && contains(box)) return true;
        valid = false;
        for (int a = 0; a < 3; ++a) {
            // Allow nearby bundles to move a fraction of their width,
            // bounding the slack for long segments and thin pencils.
            const double margin = std::clamp((box.hi[a] - box.lo[a]) * 0.25, 0.25, 2.);
            region.lo[a] = box.lo[a] - margin;
            region.hi[a] = box.hi[a] + margin;
        }
        count = 0;
        for (I j = 0; j < nodes;) {
            if (!region.overlaps(&xf(j, X_LO), &xf(j, X_HI))) {
                j = xi(j, X_SKIP);
                continue;
            }
            const I start = xi(j, X_FIRST);
            for (I m = start; m < start + xi(j, X_COUNT); ++m) {
                const I k = xo(m);
                if (k >= active) continue;
                const auto &object = index.objects[k];
                if (!region.overlaps(object.lo, object.hi)) continue;
                if (count == limit) return false;
                candidates[count++] = k;
            }
            ++j;
        }
        valid = true;
        return true;
    }

    // The previous run suggests an upper bound only. Every lane must hit
    // the proposed object. On failure the ordinary loop overwrites all
    // tentative distances and indices before the driver sees any output.
    bool search(size_t first, size_t end, const Rays &pos, const Rays &dirs, double eps, const PacketIndex &index,
                View<const double, 2> sf, View<const I, 2> si, View<const double, 2> sa,
                View<const double, 3> sp, View<const double, 2> bf, View<const double, 2> xf,
                View<const I, 2> xi, View<const I, 1> xo, I nodes, I active, View<double, 1> clip,
                const Array<double, -1> &best_t, const Array<I, -1> &best_k) {
        SegmentBox swept{{Infinity, Infinity, Infinity}, {-Infinity, -Infinity, -Infinity}};
        auto test = [&](size_t i, I k, double &distance, I &object) {
            ClipRange range{sf.shape[0], 0};
            std::tie(distance, object) = try_object(k, distance, object, pos(i, 0), pos(i, 1), pos(i, 2),
                dirs(i, 0), dirs(i, 1), dirs(i, 2), eps, true, sf, si, sa, sp, bf, clip, {nullptr, {0}}, &range);
            // A possible clip requires the full diagnostic path. Each test
            // touches at most one clip entry, even for a two-root surface.
            return !range.end || clip(k) >= distance;
        };
        for (size_t i = first; i < end; ++i) {
            double distance = Infinity;
            I object = -1;
            if (!test(i, hint, distance, object) || !std::isfinite(distance)) return false;
            best_t(i) = distance;
            best_k(i) = object;
            for (int a = 0; a < 3; ++a) {
                const double p = pos(i, a), q = p + (distance + eps) * dirs(i, a);
                if (!std::isfinite(q)) return false;
                swept.lo[a] = std::min(swept.lo[a], std::min(p, q));
                swept.hi[a] = std::max(swept.hi[a], std::max(p, q));
            }
        }
        for (int a = 0; a < 3; ++a) {
            const double pad = 1e-6 + 1e-9 * std::max(std::abs(swept.lo[a]), std::abs(swept.hi[a]));
            swept.lo[a] -= pad;
            swept.hi[a] += pad;
        }
        if (!gather(swept, index, xf, xi, xo, nodes, active)) return false;
        for (size_t j = 0; j < count; ++j) {
            const I k = candidates[j];
            const auto &object = index.objects[k];
            if (k == hint || !swept.overlaps(object.lo, object.hi)) continue;
            for (size_t i = first; i < end; ++i)
                if (!test(i, k, best_t(i), best_k(i))) return false;
        }
        return true;
    }
};
