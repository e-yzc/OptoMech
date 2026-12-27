// Ray runs, monitor ties and aperture clipping mirror kernels.nearest.
#include "buffers.h"
#include "parallel.h"
#include "intersection.h"

#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nb = nanobind;
namespace {
using om::Array;
using namespace physics;
using Rays = Array<const double, -1, 3>;
using Indices = Array<const I, -1>;
using Scratch = Array<double, -1, -1>;

template <typename... Arrays> void aligned(const Arrays &...arrays) {
    if (((reinterpret_cast<std::uintptr_t>(arrays.data()) % alignof(decltype(*arrays.data())) != 0) || ...))
        throw nb::value_error("Expected aligned nearest buffers");
}

void nearest(Rays pos, Rays dirs, Indices geo, Indices ns, Indices nbodies, double eps, bool cull,
             Array<const double, -1, -1, NF> sf, Array<const I, -1, -1, NI> si, Array<const double, -1, -1, -1> sa,
             Array<const double, -1, -1, -1, 2> sp, Array<const double, -1, -1, -1> bf,
             Array<const double, -1, -1, NX> xf, Array<const I, -1, -1, NXI> xi, Array<const I, -1, -1> xo,
             Indices nodes, Scratch scratch, Array<double, -1> best_t, Array<I, -1> best_k,
             Array<bool, -1, -1> clipped, Scratch hit_scratch, Array<std::int32_t, -1> coincident, Indices gorder,
             size_t workers) {
    const size_t n = pos.shape(0), groups = sf.shape(0), surfaces = sf.shape(1), bodies = bf.shape(1);
    const size_t nhits = hit_scratch.shape(1);
    if (dirs.shape(0) != n || geo.size() != n || best_t.size() != n || best_k.size() != n ||
        (gorder.size() && gorder.size() != n) || clipped.shape(0) != n || clipped.shape(1) != surfaces)
        throw nb::value_error("Expected one row per ray and one clipping column per surface");
    if (ns.size() != groups || nbodies.size() != groups || nodes.size() != groups || si.shape(0) != groups ||
        sa.shape(0) != groups || sp.shape(0) != groups || bf.shape(0) != groups || xf.shape(0) != groups ||
        xi.shape(0) != groups || xo.shape(0) != groups || si.shape(1) != surfaces || sa.shape(1) != surfaces ||
        sp.shape(1) != surfaces || bf.shape(2) < NB || xf.shape(1) != xi.shape(1))
        throw nb::value_error("Mismatched geometry tables");
    if (!workers || scratch.shape(0) < workers || hit_scratch.shape(0) < workers || scratch.shape(1) < surfaces ||
        (nhits &&
         (nhits != surfaces + bodies || coincident.size() < n || nhits > std::numeric_limits<std::int32_t>::max())))
        throw nb::value_error("Invalid nearest scratch or coincidence dimensions");
    aligned(pos, dirs, geo, ns, nbodies, sf, si, sa, sp, bf, xf, xi, xo, nodes, scratch, best_t, best_k, clipped,
            hit_scratch, coincident, gorder);
    auto disjoint = [&](const auto &out, const auto &...others) {
        auto overlaps = [&](const auto &...inputs) { return (om::overlaps(out, inputs) || ...); };
        if (overlaps(pos, dirs, geo, ns, nbodies, sf, si, sa, sp, bf, xf, xi, xo, nodes, gorder, others...))
            throw nb::value_error("Nearest outputs and scratch must be disjoint");
    };
    disjoint(scratch, best_t, best_k, clipped, hit_scratch, coincident);
    disjoint(best_t, best_k, clipped, hit_scratch, coincident);
    disjoint(best_k, clipped, hit_scratch, coincident);
    disjoint(clipped, hit_scratch, coincident);
    disjoint(hit_scratch, coincident);
    disjoint(coincident);

    nb::gil_scoped_release release;
    // Validate packed offsets once before the unchecked inner loops. In surface-only
    // searches the index can still contain body references, skipped by nearest_indexed.
    for (size_t g = 0; g < groups; ++g) {
        if (size_t(ns(g)) > surfaces || size_t(nbodies(g)) > bodies || size_t(nodes(g)) > xi.shape(1))
            throw std::invalid_argument("Geometry count outside packed table");
        for (I k = 0; k < ns(g); ++k) {
            if (size_t(si(g, k, I_NASPH)) > sa.shape(2) || size_t(si(g, k, I_NPOLY)) > sp.shape(2))
                throw std::invalid_argument("Invalid asphere or polygon count");
        }
        for (I j = 0; j < nbodies(g); ++j) {
            const double front = bf(g, j, B_FRONT);
            if (!(front >= 0 && front <= ns(g) && front == std::floor(front)))
                throw std::invalid_argument("Invalid body front surface");
            if (bf.shape(2) > NB) {
                const double planes = bf(g, j, NB);
                if (!(planes >= 0 && planes <= (bf.shape(2) - NB - 1) / 4 && planes == std::floor(planes)))
                    throw std::invalid_argument("Invalid convex body plane count");
            }
        }
        for (I i = 0; i < nodes(g); ++i) {
            const I skip = xi(g, i, X_SKIP);
            const size_t first = xi(g, i, X_FIRST), count = xi(g, i, X_COUNT);
            if (skip <= i || skip > nodes(g) || first > xo.shape(1) || count > xo.shape(1) - first)
                throw std::invalid_argument("Invalid spatial index node");
        }
        if (nodes(g))
            for (size_t m = 0; m < xo.shape(1); ++m)
                if (size_t(xo(g, m)) >= size_t(ns(g)) + bodies)
                    throw std::invalid_argument("Invalid spatial index object");
    }
    for (size_t i = 0; i < n; ++i)
        if (size_t(geo(i)) >= groups)
            throw std::invalid_argument("Ray geometry outside scene table");

    // Fixed runs keep the same hint order independent of how the workers divide the batch.
    const size_t width = n >= 1024 ? 32 : 1;
    std::atomic<size_t> next_worker{0};
    om::parallel_for((n + width - 1) / width, n < 64 ? 1 : workers, [&](size_t begin, size_t end) {
        const size_t worker = next_worker.fetch_add(1, std::memory_order_relaxed);
        auto clip = scene(scratch, worker);
        auto hits = scene(hit_scratch, worker);
        for (size_t run = begin; run < end; ++run) {
            I hint = -1, previous = -1;
            for (size_t i = run * width; i < std::min(n, (run + 1) * width); ++i) {
                const I g = geo(i);
                const bool clipping = gorder.size() && !gorder(i);
                for (size_t k = 0; k < nhits; ++k)
                    hits(k) = Infinity;
                double bt;
                I bk;
                if (cull && nodes(g)) {
                    std::tie(bt, bk) = nearest_indexed(
                        pos(i, 0), pos(i, 1), pos(i, 2), dirs(i, 0), dirs(i, 1), dirs(i, 2), ns(g), nbodies(g), eps,
                        scene(sf, g), scene(si, g), scene(sa, g), scene(sp, g), scene(bf, g), scene(xf, g),
                        scene(xi, g), scene(xo, g), nodes(g), clip, hits, previous == g ? hint : -1, clipping);
                    hint = bk;
                    previous = g;
                } else {
                    std::tie(bt, bk) = nearest_ray(
                        pos(i, 0), pos(i, 1), pos(i, 2), dirs(i, 0), dirs(i, 1), dirs(i, 2), ns(g), nbodies(g), eps,
                        cull, scene(sf, g), scene(si, g), scene(sa, g), scene(sp, g), scene(bf, g), clip, hits);
                }
                if (nhits) {
                    coincident(i) = -1;
                    if (bk >= 0) {
                        const bool monitor = size_t(bk) < surfaces && si(g, bk, I_KIND) == KIND_MONITOR;
                        for (size_t k = 0; k < nhits; ++k) {
                            if (k != size_t(bk) && hits(k) <= bt + eps &&
                                (monitor || (k < surfaces && si(g, k, I_KIND) == KIND_MONITOR))) {
                                coincident(i) = static_cast<std::int32_t>(k);
                                break;
                            }
                        }
                    }
                }
                if (clipping)
                    for (size_t k = 0; k < surfaces; ++k)
                        clipped(i, k) = clip(k) < bt;
                best_t(i) = bt;
                best_k(i) = bk;
            }
        }
    });
}
} // namespace

void bind_nearest(nb::module_ &m) {
    using namespace nb::literals;
    m.def("nearest", &nearest, "pos"_a.noconvert(), "dirs"_a.noconvert(), "geo"_a.noconvert(),
          "n_surfaces"_a.noconvert(), "n_bodies"_a.noconvert(), "eps"_a, "cull"_a, "SF"_a.noconvert(),
          "SI"_a.noconvert(), "SA"_a.noconvert(), "SP"_a.noconvert(), "BF"_a.noconvert(), "XF"_a.noconvert(),
          "XI"_a.noconvert(), "XO"_a.noconvert(), "n_nodes"_a.noconvert(), "scratch"_a.noconvert(),
          "best_t"_a.noconvert(), "best_k"_a.noconvert(), "clipped"_a.noconvert(), "hit_scratch"_a.noconvert(),
          "coincident"_a.noconvert(), "gorder"_a.noconvert(), "workers"_a);
}
