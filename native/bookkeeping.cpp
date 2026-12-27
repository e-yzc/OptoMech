// Per-bounce counts and child proposals. Keep the same traversal and addition
// order as engine/kernels.py so a change of backend cannot change a ray budget.
#include "owned.h"
#include "physics.h"

#include <algorithm>
#include <tuple>
#include <vector>

namespace nb = nanobind;
namespace {
using om::Array;
using om::Owned;
using namespace physics;
using Indices = Array<const I, -1>;
using Codes = Array<const std::int8_t, -1>;
using Reals = Array<const double, -1>;
using Flags = Array<const bool, -1>;
using Counts = Array<I, -1, -1>;
using Weights = Array<double, -1, -1>;

using om::check_rows;

inline void increment(I &value) {
    if (value == std::numeric_limits<I>::max())
        throw std::overflow_error("Ray count cannot be incremented");
    ++value;
}

void accumulate(Weights &weights, const std::vector<double> &partial) {
    for (size_t i = 0; i < partial.size(); ++i)
        weights.data()[i] += partial[i];
}

nb::tuple tally(Indices ent, Indices best_k, Reals power, Codes status, Indices gorder, bool ghosts, Indices role,
                Flags wrong, Flags tir, Counts hits, Counts incorrect, Counts stopped, Counts behind,
                Weights w_stopped, Weights w_hit, Weights w_behind, Counts body_rays, Weights body_power,
                Array<I, -1> escaped, Array<I, -1> tirs) {
    const size_t n = ent.size(), entries = hits.shape(0), surfaces = hits.shape(1), bodies = body_rays.shape(1);
    check_rows(n, ent, best_k, power, status, gorder, wrong, tir);
    check_rows(entries, role, hits, incorrect, stopped, behind, w_stopped, w_hit, w_behind, body_rays, body_power,
               escaped, tirs);
    if (incorrect.shape(1) != surfaces || stopped.shape(1) != surfaces || behind.shape(1) != surfaces ||
        w_stopped.shape(1) != surfaces || w_hit.shape(1) != surfaces || w_behind.shape(1) != surfaces ||
        body_power.shape(1) != bodies)
        throw nb::value_error("Mismatched surface or body totals");

    // Inputs may share storage. Totals must be independent of every other column.
    auto outputs = std::tie(hits, incorrect, stopped, behind, w_stopped, w_hit, w_behind, body_rays, body_power,
                            escaped, tirs);
    auto check = [&](const auto &out) {
        auto overlaps = [&](const auto &...a) { return (om::overlaps(out, a) || ...); };
        if (overlaps(ent, best_k, power, status, gorder, role, wrong, tir) ||
            std::apply([&](const auto &...a) { return (0 + ... + int(om::overlaps(out, a))); }, outputs) > 1)
            throw nb::value_error("Expected disjoint tally outputs");
    };
    std::apply([&](const auto &...a) { (check(a), ...); }, outputs);

    Owned<I> escape(n), seen(n), ghost_seen(n);
    size_t n_escape = 0, n_seen = 0, n_ghost = 0, n_stop = 0;
    const auto *bad = reinterpret_cast<const unsigned char *>(wrong.data());
    const auto *reflected = reinterpret_cast<const unsigned char *>(tir.data());
    {
        nb::gil_scoped_release release;
        // Sum from zero, then add once to the running totals. Adding directly
        // to prior bounces loses small contributions when powers differ greatly.
        std::vector<double> stop(body_power.size()), ring(hits.size()), hit(hits.size()), back(hits.size());
        bool any_hit = false, any_ring = false, any_back = false;
        for (size_t i = 0; i < n; ++i) {
            const bool direct = !ghosts || !gorder(i);
            const auto st = status(i);
            if (st == DETECTED || st == MONITORED) {
                if (direct)
                    seen[n_seen++] = i;
                else
                    ghost_seen[n_ghost++] = i;
            }
            if (!direct)
                continue;
            const size_t e = ent(i);
            const I k = best_k(i);
            if (e >= entries)
                throw std::invalid_argument("Ray entry outside totals");
            if (k < 0) {
                increment(escaped(e));
                if (!role(e))
                    escape[n_escape++] = i;
            } else if (size_t(k) >= surfaces) {
                const size_t body = size_t(k) - surfaces;
                if (body >= bodies)
                    throw std::invalid_argument("Body outside totals");
                increment(body_rays(e, body));
                stop[e * bodies + body] += power(i);
                ++n_stop;
            } else {
                any_hit = true;
                const size_t at = e * surfaces + k;
                if (st == RING) {
                    increment(stopped(e, k));
                    ring[at] += power(i);
                    any_ring = true;
                } else {
                    increment(hits(e, k));
                    hit[at] += power(i);
                    if (st == FROM_BEHIND) {
                        increment(behind(e, k));
                        back[at] += power(i);
                        any_back = true;
                    }
                }
                if (bad[i])
                    increment(incorrect(e, k));
                if (reflected[i])
                    increment(tirs(e));
            }
        }
        if (n_stop)
            accumulate(body_power, stop);
        if (any_ring)
            accumulate(w_stopped, ring);
        if (any_hit)
            accumulate(w_hit, hit);
        if (any_back)
            accumulate(w_behind, back);
    }
    return nb::make_tuple(escape.array(n_escape), seen.array(n_seen), ghost_seen.array(n_ghost), n_stop);
}

nb::tuple offspring(Codes status, bool phased, Indices best_k, Indices last, I surfaces, Indices ent, Reals power,
                    Reals cmin, Reals child_power, Indices child_path, Indices drows,
                    Array<const std::int8_t, -1, NORD_MAX> flag, Array<const double, -1, NORD_MAX> opow,
                    Array<const I, -1, NORD_MAX> opath) {
    const size_t n = status.size();
    check_rows(n, status, best_k, last, ent, power, child_power, child_path);
    check_rows(cmin.size(), cmin);
    check_rows(drows.size(), drows, flag, opow, opath);
    if (surfaces < 0)
        throw nb::value_error("Negative surface count");
    Owned<bool> keep(n);
    Owned<I> new_last(n);
    const size_t m = drows.size(), entries = cmin.size();
    const auto *states = status.data(), *flags = flag.data();
    const I *rows = drows.data(), *entry = ent.data(), *paths = opath.data();
    const double *cutoff = cmin.data(), *weights = opow.data();
    size_t kept = 0, children = 0;
    {
        nb::gil_scoped_release release;
        for (size_t i = 0; i < n; ++i) {
            const auto st = states[i];
            const I k = best_k.data()[i];
            const bool split = st == SPLIT || st == GHOST;
            keep[i] = split || st == CONTINUES || st == MONITORED || (phased && st == DIFFRACTED);
            kept += keep[i];
            children += split;
            new_last[i] = k >= 0 && k < surfaces ? k : last.data()[i];
        }
        for (size_t r = 0; r < m; ++r) {
            if (size_t(rows[r]) >= n)
                throw std::invalid_argument("Diffraction row outside ray batch");
            for (I j = 0; j < NORD_MAX; ++j)
                children += flags[r * NORD_MAX + j] == 1;
        }
    }
    Owned<I> parent(children), slot(children), source(children), path(children);
    Owned<bool> made(children);
    if (children) {
        nb::gil_scoped_release release;
        size_t count = 0;
        auto propose = [&](size_t i, I j, I src, I key, double weight) {
            if (count >= children || i >= n)
                throw std::invalid_argument("Child inputs changed during selection");
            const size_t e = entry[i];
            if (e >= entries)
                throw std::invalid_argument("Ray entry outside cutoff table");
            parent[count] = i;
            slot[count] = j;
            source[count] = src;
            path[count] = key;
            made[count] = weight > cutoff[e] * power.data()[i];
            ++count;
        };
        // Regroup merges these two sorted runs. Retain rejected proposals for
        // neighbour agreement and power diagnostics.
        for (size_t i = 0; i < n; ++i)
            if (states[i] == SPLIT || states[i] == GHOST)
                propose(i, 0, -1, child_path(i), child_power.data()[i]);
        for (size_t r = 0; r < m; ++r)
            for (I j = 0; j < NORD_MAX; ++j)
                if (flags[r * NORD_MAX + j] == 1)
                    propose(rows[r], j, r * NORD_MAX + j, paths[r * NORD_MAX + j], weights[r * NORD_MAX + j]);
        if (count != children)
            throw std::invalid_argument("Child inputs changed during selection");
    }
    return nb::make_tuple(keep.array(), kept, new_last.array(), parent.array(), slot.array(), source.array(),
                          path.array(), made.array());
}
} // namespace

void bind_bookkeeping(nb::module_ &m) {
    using namespace nb::literals;
    m.def("tally", &tally, "ent"_a.noconvert(), "best_k"_a.noconvert(), "power"_a.noconvert(),
          "status"_a.noconvert(), "gorder"_a.noconvert(), "ghosts"_a, "ent_role"_a.noconvert(),
          "wrong"_a.noconvert(), "tir"_a.noconvert(), "n_hits"_a.noconvert(), "n_wrong"_a.noconvert(),
          "n_stopped"_a.noconvert(), "n_behind"_a.noconvert(), "w_stopped"_a.noconvert(), "w_hit"_a.noconvert(),
          "w_behind"_a.noconvert(), "body_rays"_a.noconvert(), "body_power"_a.noconvert(), "escaped"_a.noconvert(),
          "tirs"_a.noconvert());
    m.def("offspring", &offspring, "status"_a.noconvert(), "phased"_a, "best_k"_a.noconvert(), "last"_a.noconvert(),
          "S"_a, "ent"_a.noconvert(), "power"_a.noconvert(), "cmin"_a.noconvert(), "child_power"_a.noconvert(),
          "child_path"_a.noconvert(), "drows"_a.noconvert(), "oflag"_a.noconvert(), "opow"_a.noconvert(),
          "opath"_a.noconvert());
}
