#include "wave/beam_phase.h"
#include "wave/phase_core.h"
// The traversal order and the focus test follow wave/phases.py.
#include "bindings/buffers.h"
#include "core/complex_math.h"
#include "core/parallel.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <exception>
#include <mutex>
#include <vector>

namespace nb = nanobind;
namespace {
using om::Array;
using Int = std::int64_t;
using Complex = std::complex<double>;
using Indices = Array<const Int, -1>;
using Rays = Array<const double, -1, 3>;
using Scalars = Array<const double, -1>;

template <typename Output, typename... Inputs>
void check_buffers(const Output &out, const Inputs &... inputs) {
    if ((om::overlaps(out, inputs) || ...))
        throw nb::value_error("Phase output must be disjoint from inputs");
    auto aligned = [](const auto &a) {
        return reinterpret_cast<std::uintptr_t>(a.data()) % alignof(decltype(*a.data())) == 0;
    };
    if (!aligned(out) || !(aligned(inputs) && ...))
        throw nb::value_error("Expected aligned phase buffers");
}

template<class Index>
void arrival_signs(Array<const bool,-1,-1> found, Array<const Index,-1,-1> nbr,
                   Array<const Complex,-1> c, Indices order, Array<std::int8_t,-1> sign) {
    const size_t n = c.size();
    check_buffers(sign, found, nbr, c, order);
    if (found.shape(0)!=n || nbr.shape(0)!=n || found.shape(1)!=nbr.shape(1) ||
        order.size()!=n || sign.size()!=n)
        throw nb::value_error("Invalid beamlet arrival dimensions");
    nb::gil_scoped_release release;
    for (size_t i=0; i<n; ++i)
        if (size_t(order(i))>=n) throw nb::value_error("Invalid beamlet root order");
    optomech::phase::arrival_signs(n,nbr.shape(1),
        [&](size_t i, size_t slot) { return found(i,slot) ? nbr(i,slot) : -1; }, c, order, sign);
}

void flood_signs(Indices start, Indices nbr, Array<const Complex, -1> c, Indices order,
                 Array<std::int8_t, -1> sign) {
    const size_t n = c.size();
    check_buffers(sign, start, nbr, c, order);
    if (start.size() != n + 1 || order.size() != n || sign.size() != n ||
        start(0) != 0 || start(n) != static_cast<Int>(nbr.size()))
        throw nb::value_error("Invalid beamlet graph dimensions");

    nb::gil_scoped_release release;
    for (size_t i = 0; i < n; ++i)
        if (start(i) > start(i+1) || order(i) < 0 || order(i) >= n)
            throw nb::value_error("Invalid graph offsets or root index");
    for (size_t i = 0; i < nbr.size(); ++i)
        if (nbr(i) < 0 || nbr(i) >= n)
            throw nb::value_error("Invalid beamlet neighbour index");

    optomech::phase::flood_signs(n, start, nbr, c, order, sign);
}

void count_foci(Rays pos, Rays direc, Scalars t, Indices main, Array<const Int, -1, 4> nbr,
                Array<const bool, -1> found, Scalars curv, double eps_p, double eps_d, double feps,
                Array<Int, -1> out, size_t workers) {
    const size_t n = pos.shape(0), m = main.size();
    check_buffers(out, pos, direc, t, main, nbr, found, curv);
    if (!workers) throw nb::value_error("Expected a positive worker count");
    if (direc.shape(0) != n || t.size() != n || curv.size() != n ||
        nbr.shape(0) != m || found.size() != m || out.size() != m)
        throw nb::value_error("Incorrect focus buffer dimensions");

    nb::gil_scoped_release release;
    const auto *present = reinterpret_cast<const unsigned char *>(found.data());
    for (size_t i = 0; i < m; ++i) {
        if (main(i) < 0 || main(i) >= n)
            throw nb::value_error("Invalid main ray index");
        if (!present[i]) continue;  // Missing neighbours use a -1 sentinel.
        if (eps_p == 0 || eps_d == 0)
            throw nb::value_error("Zero launch offset");
        for (int k = 0; k < 4; ++k)
            if (nbr(i,k) < 0 || nbr(i,k) >= n)
                throw nb::value_error("Invalid neighbouring ray index");
    }
    // Each output depends only on its own ray and four read-only neighbours.
    // Keep errors from the transverse-basis calculation inside the worker until join.
    std::exception_ptr failure;
    std::mutex lock;
    om::parallel_for(m, std::min(workers, 1 + m / 2048), [&](size_t begin, size_t end) {
        try {
            for (size_t i = begin; i < end; ++i) {
                out(i) = 0;
                if (!present[i]) continue;
                const Int s = main(i);
                out(i) = optomech::phase::foci(pos, direc, t, s, [&](int k) { return nbr(i,k); },
                                                curv, eps_p, eps_d, feps);
            }
        } catch (...) {
            std::lock_guard<std::mutex> guard(lock);
            failure = std::current_exception();
        }
    });
    if (failure) std::rethrow_exception(failure);
}

// One integer quarter-turn per reflection path, or a sign per focus path.
void phase_rows(Array<const Complex,-1,2,2> maps, Indices reflections,
                Array<const double,-1,2> frames, Indices counts, bool focus,
                bool fixed, double angle, Array<std::int8_t,-1> out) {
    namespace phase = optomech::phase;
    const auto n = out.size();
    check_buffers(out,maps,reflections,frames,counts);
    if (maps.shape(0)!=n || reflections.size()!=n || frames.shape(0)!=n || counts.size()!=n)
        throw nb::value_error("Incorrect phase buffer dimensions");
    nb::gil_scoped_release release;
    for (size_t i=0; i<n; ++i) {
        phase::Matrix m{maps(i,0,0),maps(i,0,1),maps(i,1,0),maps(i,1,1)};
        auto turn = focus && !reflections(i) ? m :
            phase::turned(m,frames(i,0),frames(i,1),reflections(i)%2 != 0);
        out(i) = focus ? (phase::focus_flip(turn,counts(i)*phase::pi+angle) ? -1 : 1)
                       : phase::reflection_turn(m,turn,int(reflections(i)%2),int(counts(i)%4),fixed);
    }
}
} // namespace

void bind_phases(nb::module_ &m) {
    using namespace nb::literals;
    m.attr("FOCUS_MARGIN") = optomech::phase::focus_margin;
    m.attr("INVALID_TURN") = optomech::phase::invalid_turn;
    m.def("phase_rows", &phase_rows, "maps"_a.noconvert(), "reflections"_a.noconvert(),
          "frames"_a.noconvert(), "counts"_a.noconvert(), "focus"_a, "fixed"_a,
          "angle"_a, "out"_a.noconvert());
    m.def("arrival_signs", &arrival_signs<Int>, "found"_a.noconvert(), "nbr"_a.noconvert(),
          "c"_a.noconvert(), "order"_a.noconvert(), "sign"_a.noconvert());
    m.def("arrival_signs", &arrival_signs<std::int32_t>, "found"_a.noconvert(), "nbr"_a.noconvert(),
          "c"_a.noconvert(), "order"_a.noconvert(), "sign"_a.noconvert());
    m.def("flood_signs", &flood_signs, "start"_a.noconvert(), "nbr"_a.noconvert(), "c"_a.noconvert(),
          "order"_a.noconvert(), "sign"_a.noconvert());
    m.attr("PARALLEL_FOCI") = true;
    m.def("count_foci", &count_foci, "pos"_a.noconvert(), "direc"_a.noconvert(), "t"_a.noconvert(),
          "main"_a.noconvert(), "nbr"_a.noconvert(), "found"_a.noconvert(), "curv"_a.noconvert(),
          "eps_p"_a, "eps_d"_a, "feps"_a, "out"_a.noconvert(), "workers"_a = 1);
}
