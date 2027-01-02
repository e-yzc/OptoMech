// Ray runs, monitor ties and aperture clipping.
#include "bindings/buffers.h"
#include "core/parallel.h"
#include "core/index_bounds.h"
#include "tracing/intersection.h"
#include "tracing/interaction.h"

#include <nanobind/stl/tuple.h>

#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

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

// The scalar geometry queries use the same packed rows and functions as a batch trace.
using Floats = Array<const double, -1, NF>;
using Integers = Array<const I, -1, NI>;
using Coefficients = Array<const double, -1, -1>;
using Polygon = Array<const double, -1, -1, 2>;

void check_surface(I k, Floats sf, Integers si, Coefficients sa) {
    aligned(sf, si, sa);
    if (size_t(k) >= sf.shape(0) || size_t(k) >= si.shape(0) || size_t(k) >= sa.shape(0) ||
        size_t(si(k, I_NASPH)) > sa.shape(1))
        throw nb::value_error("Invalid surface index or asphere count");
}

template <class A> auto table(A a) {
    using T = std::remove_pointer_t<decltype(a.data())>;
    return View<T, 2>{a.data(), {I(a.shape(0)), I(a.shape(1))}};
}

// Each query takes a surface index, a fixed number of doubles, and the three surface tables.
template <size_t> using Scalar = double;
template <size_t... N, class F> auto query(F fn, std::index_sequence<N...>) {
    return [fn](I k, Scalar<N>... values, Floats sf, Integers si, Coefficients sa) {
        check_surface(k, sf, si, sa);
        return fn(k, values..., table(sf), table(si), table(sa));
    };
}

#include "tracing/nearest_packet.h"

template <bool masked>
void nearest(Rays pos, Rays dirs, Indices geo, Indices ns, Indices nbodies, double eps, bool cull,
             Array<const double, -1, -1, NF> sf, Array<const I, -1, -1, NI> si, Array<const double, -1, -1, -1> sa,
             Array<const double, -1, -1, -1, 2> sp, Array<const double, -1, -1, -1> bf,
             Array<const double, -1, -1, NX> xf, Array<const I, -1, -1, NXI> xi, Array<const I, -1, -1> xo,
             Indices nodes, Scratch scratch, Array<double, -1> best_t, Array<I, -1> best_k,
             std::conditional_t<masked, Array<std::uint64_t, -1>, Array<bool, -1, -1>> clipped,
             Scratch hit_scratch, Array<std::int32_t, -1> coincident, Indices gorder, size_t workers) {
    const size_t n = pos.shape(0), groups = sf.shape(0), surfaces = sf.shape(1), bodies = bf.shape(1);
    const size_t nhits = hit_scratch.shape(1);
    if (dirs.shape(0) != n || geo.size() != n || best_t.size() != n || best_k.size() != n ||
        (gorder.size() && gorder.size() != n) || clipped.shape(0) != n ||
        (masked ? surfaces > 64 : clipped.shape(1) != surfaces))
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
    PacketIndex index;
    const bool share = width > 1 && cull && !nhits && groups == 1 && nodes(0) &&
                       size_t(ns(0)) == surfaces && surfaces + bodies <= PacketIndex::capacity &&
                       index.prepare(scene(sf, 0), scene(bf, 0));
    std::atomic<size_t> next_worker{0};
    om::parallel_for((n + width - 1) / width, n < 64 ? 1 : workers, [&](size_t begin, size_t end) {
        const size_t worker = next_worker.fetch_add(1, std::memory_order_relaxed);
        auto clip = scene(scratch, worker);
        auto hits = scene(hit_scratch, worker);
        PacketWalk walk;
        for (size_t run = begin; run < end; ++run) {
            const size_t first = run * width, stop = std::min(n, first + width);
            if (share && walk.hint >= 0 && stop - first == width &&
                walk.search(first, stop, pos, dirs, eps, index, scene(sf, 0), scene(si, 0),
                            scene(sa, 0), scene(sp, 0), scene(bf, 0), scene(xf, 0), scene(xi, 0),
                            scene(xo, 0), nodes(0), ns(0) + nbodies(0), clip, best_t, best_k)) {
                for (size_t i = first; i < stop; ++i) {
                    if constexpr (masked) clipped(i) = 0;
                    else if (gorder.size() && !gorder(i))
                        std::fill_n(clipped.data() + i * surfaces, surfaces, false);
                }
                walk.hint = best_k(stop - 1);
                continue;
            }
            I hint = -1, previous = -1;
            for (size_t i = first; i < stop; ++i) {
                const I g = geo(i);
                const bool clipping = gorder.size() && !gorder(i);
                for (size_t k = 0; k < nhits; ++k)
                    hits(k) = Infinity;
                double bt;
                I bk;
                ClipRange range{0, I(surfaces)};
                if (cull && nodes(g)) {
                    // Only finite aperture misses can set bits. A tree walk often finds none.
                    range = {I(surfaces), 0};
                    std::tie(bt, bk) = nearest_indexed(
                        pos(i, 0), pos(i, 1), pos(i, 2), dirs(i, 0), dirs(i, 1), dirs(i, 2), ns(g), nbodies(g), eps,
                        scene(sf, g), scene(si, g), scene(sa, g), scene(sp, g), scene(bf, g), scene(xf, g),
                        scene(xi, g), scene(xo, g), nodes(g), clip, hits, previous == g ? hint : -1, clipping,
                        masked ? &range : nullptr);
                    hint = bk;
                    previous = g;
                } else {
                    std::tie(bt, bk) = nearest_ray(
                        pos(i, 0), pos(i, 1), pos(i, 2), dirs(i, 0), dirs(i, 1), dirs(i, 2), ns(g), nbodies(g), eps,
                        cull, scene(sf, g), scene(si, g), scene(sa, g), scene(sp, g), scene(bf, g), clip, hits);
                }
                if (nhits) {
                    coincident(i) = static_cast<std::int32_t>(monitor_tie(bk, bt, eps, scene(si, g), hits));
                }
                if constexpr (masked) {
                    std::uint64_t mask = 0;
                    if (clipping)
                        for (I k = range.first; k < range.end; ++k)
                            if (clip(k) < bt) mask |= std::uint64_t{1} << k;
                    clipped(i) = mask;
                } else if (clipping) {
                    for (size_t k = 0; k < surfaces; ++k)
                        clipped(i, k) = clip(k) < bt;
                }
                best_t(i) = bt;
                best_k(i) = bk;
            }
            walk.hint = hint;
        }
    });
}
} // namespace

void bind_nearest(nb::module_ &m) {
    using namespace nb::literals;
    m.def("_asphere_terms", query(asphere_terms, std::make_index_sequence<1>{}));
    m.def("_normal_world", query(normal_world, std::make_index_sequence<3>{}));
    m.def("_asphere_span", query(asphere_span, std::make_index_sequence<7>{}));
    m.def("_asphere_slope", query(asphere_slope, std::make_index_sequence<8>{}));
    m.def("_asphere_bracket", query(asphere_bracket, std::make_index_sequence<8>{}));
    m.def("_asphere_root", query(asphere_root, std::make_index_sequence<9>{}));
    m.def("_tir", &physics::tir);
    m.def("_surface", [](I k, double x, double y, double z, double dx, double dy, double dz, double eps,
                         Floats sf, Integers si, Coefficients sa, Polygon sp) {
        check_surface(k, sf, si, sa);
        aligned(sp);
        if (size_t(k) >= sp.shape(0) || size_t(si(k, I_NPOLY)) > sp.shape(1))
            throw nb::value_error("Invalid polygon count");
        return surface(k, x, y, z, dx, dy, dz, eps, table(sf), table(si), table(sa),
                       {sp.data(), {I(sp.shape(0)), I(sp.shape(1)), 2}});
    });
    m.def("convex_span", [](double x, double y, double z, double dx, double dy, double dz,
                            Array<const double, -1, 4> planes) {
        aligned(planes);
        return convex_span(x, y, z, dx, dy, dz, {planes.data(), {I(planes.size())}}, 0, I(planes.shape(0)));
    });
    auto bind = [&](const char *name, auto fn) {
        m.def(name, fn, "pos"_a.noconvert(), "dirs"_a.noconvert(), "geo"_a.noconvert(),
              "n_surfaces"_a.noconvert(), "n_bodies"_a.noconvert(), "eps"_a, "cull"_a, "SF"_a.noconvert(),
              "SI"_a.noconvert(), "SA"_a.noconvert(), "SP"_a.noconvert(), "BF"_a.noconvert(), "XF"_a.noconvert(),
              "XI"_a.noconvert(), "XO"_a.noconvert(), "n_nodes"_a.noconvert(), "scratch"_a.noconvert(),
              "best_t"_a.noconvert(), "best_k"_a.noconvert(), "clipped"_a.noconvert(), "hit_scratch"_a.noconvert(),
              "coincident"_a.noconvert(), "gorder"_a.noconvert(), "workers"_a);
    };
    bind("nearest", &nearest<false>);
    bind("nearest_mask", &nearest<true>);
}
