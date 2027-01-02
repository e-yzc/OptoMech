// Outer ray and diffraction loops. interaction.h implements one ray at one surface.
#include "bindings/buffers.h"
#include "core/parallel.h"
#include "tracing/interaction.h"
#include "tracing/intersection.h"
#include "bindings/owned.h"

#include <array>
#include <atomic>
#include <stdexcept>
#include <cmath>
#include <limits>
#include <tuple>

namespace nb = nanobind;
namespace {
using om::Array;
using physics::I;
using physics::NORD_MAX;
using Index = Array<const I, -1>;
using Scalar = Array<const double, -1>;
using Vector = Array<const double, -1, 3>;
using Field = Array<const double, -1, 6>;
using Flags = Array<const bool, -1>;
using SF = Array<const double, -1, -1, physics::NF>;
using SI = Array<const I, -1, -1, physics::NI>;
using SA = Array<const double, -1, -1, -1>;
using NT = Array<const double, -1, -1, -1, physics::NTAB_COLS>;
using SS = Array<const double, -1, 8, -1>;
using Out = Array<double, -1>;
using Path = Array<I, -1>;
using VecOut = Array<double, -1, 3>;
using FieldOut = Array<double, -1, 6>;
using Status = Array<std::int8_t, -1>;
using Records = Array<double, -1, 5>;
using BoolOut = Array<bool, -1>;
using Lost = Array<std::int16_t, -1>;

// Inputs can share memory. Every output must have its own storage.
struct Buffers {
    struct Range {
        std::uintptr_t lo, hi;
    };
    std::array<Range, 36> ranges;
    size_t used = 0;

    template <typename A> void add(const A &a, size_t n, bool output) {
        const auto lo = reinterpret_cast<std::uintptr_t>(a.data()), hi = lo + a.nbytes();
        if (a.shape(0) != n || lo % alignof(decltype(*a.data())))
            throw nb::value_error("Expected aligned ray buffers of matching length");
        if (!a.size())
            return;
        if (output)
            for (size_t i = 0; i < used; ++i)
                if (lo < ranges[i].hi && ranges[i].lo < hi)
                    throw nb::value_error("Interaction outputs must be disjoint from all other buffers");
        ranges.at(used++) = {lo, hi};
    }

    template <typename... A> void inputs(size_t n, const A &...a) { (add(a, n, false), ...); }

    template <typename... A> void outputs(size_t n, const A &...a) { (add(a, n, true), ...); }
};

void check_tables(Buffers &buffers, const SF &sf, const SI &si, const SA &sa, const NT &nt, const SS *ss) {
    using namespace physics;
    const size_t groups = sf.shape(0), surfaces = sf.shape(1), terms = sa.shape(2);
    buffers.inputs(groups, sf, si, sa, nt);
    if (ss)
        buffers.inputs(groups, *ss);
    if (si.shape(1) != surfaces || sa.shape(1) != surfaces || nt.shape(1) != surfaces)
        throw nb::value_error("Mismatched packed surface tables");
    for (size_t g = 0; g < groups; ++g) {
        for (size_t k = 0; k < surfaces; ++k) {
            const size_t phase = si(g, k, I_NPHASE);
            if (size_t(si(g, k, I_NORD)) > NORD_MAX || size_t(si(g, k, I_NASPH)) > terms || phase > terms ||
                phase > 2 * terms / (phase + 1))
                throw nb::value_error("Invalid packed orders or coefficients");
            if (!ss)
                continue;
            const size_t profile = si(g, k, I_NPROF);
            if (size_t(si(g, k, I_PROF)) > 4 || profile > terms / 2 || (si(g, k, I_PROF) == 4 && !profile))
                throw nb::value_error("Invalid packed filter profile");
            const size_t offset = si(g, k, I_SPEC_OFFSET);
            if (offset > ss->shape(2))
                throw nb::value_error("Invalid packed spectrum offset");
            const size_t samples = ss->shape(2) - offset;
            for (auto col : {I_NSPEC, I_NSPEC + 1, I_NSPEC_P, I_NSPEC_P + 1})
                if (size_t(si(g, k, col)) > samples)
                    throw nb::value_error("Invalid packed spectrum");
            const size_t intervals = si(g, k, I_SP);
            if (intervals < 2)
                continue;
            if (intervals >= samples / 2)
                throw nb::value_error("Insufficient film samples");
            const size_t last = samples - 2 * (intervals + 1);
            for (size_t w = 0; w < nt.shape(2); ++w) {
                const double base = nt(g, k, w, NT_FILM);
                if (!(base >= 0 && base <= last && std::floor(base) == base))
                    throw nb::value_error("Invalid film offset");
            }
        }
    }
}

void check_rays(Buffers &buffers, Vector pos, Vector dirs, Index geo, Scalar t, Index k, Scalar medium,
                Scalar power, Scalar opl, Index wi, Index path, I multiplier, I modulus, const SF &sf, const SI &si,
                const SA &sa, const NT &nt, const SS *ss, size_t workers) {
    const size_t n = pos.shape(0);
    buffers.inputs(n, pos, dirs, geo, t, k, medium, power, opl, wi, path);
    check_tables(buffers, sf, si, sa, nt, ss);
    // Keep both path*multiplier + k + 1 and child keys in signed 64-bit range.
    if (!workers || multiplier <= 0 || modulus <= 0 ||
        modulus > (std::numeric_limits<I>::max() - I(sf.shape(1))) / multiplier)
        throw nb::value_error("Invalid workers or path arithmetic");
}

// Transport a pupil through an ordered surface sequence already identified by
// the scene trace. Keep the native intersection, clipping and coating rules.
nb::tuple trace_mesh(Vector pos, Vector dirs, SF sf, SI si, SA sa,
                     Array<const double, -1, -1, -1, 2> sp, NT nt, SS ss, size_t workers) {
    using namespace physics;
    const size_t n = std::max(pos.shape(0), dirs.shape(0)), faces = sf.shape(1);
    Buffers buffers;
    buffers.inputs(pos.shape(0), pos);
    buffers.inputs(dirs.shape(0), dirs);
    buffers.inputs(1, sp);
    check_tables(buffers, sf, si, sa, nt, &ss);
    if (!workers || !n || !faces || sf.shape(0) != 1 || nt.shape(2) != 1 || sp.shape(1) != faces ||
        (pos.shape(0) != 1 && pos.shape(0) != n) || (dirs.shape(0) != 1 && dirs.shape(0) != n))
        throw nb::value_error("Invalid pupil mesh dimensions");
    for (size_t k = 0; k < faces; ++k) {
        const auto kind = si(0, k, I_KIND);
        if ((kind != KIND_REFRACT && kind != KIND_MIRROR) || size_t(si(0, k, I_NPOLY)) > sp.shape(2))
            throw nb::value_error("Invalid pupil surface or polygon");
    }
    om::Owned<double> points(n, 3), outgoing(n, 3), path(n), transmission(n);
    om::Owned<bool> valid(n);
    {
        nb::gil_scoped_release release;
        const auto floats = scene(sf, 0);
        const auto ints = scene(si, 0);
        const auto terms = scene(sa, 0);
        const auto polygon = scene(sp, 0);
        const auto indices = scene(nt, 0);
        const auto spectra = scene(ss, 0);
        om::parallel_for(n, n < 2048 ? 1 : workers, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                auto p = pos.data() + (pos.shape(0) == 1 ? 0 : 3 * i);
                auto d = dirs.data() + (dirs.shape(0) == 1 ? 0 : 3 * i);
                double x = p[0], y = p[1], z = p[2], dx = d[0], dy = d[1], dz = d[2];
                double medium = 1., power = 1., opl = 0.;
                I k = 0;
                for (; k < I(faces); ++k) {
                    const double t = std::get<0>(surface(k, x, y, z, dx, dy, dz, 1e-9, floats, ints, terms, polygon));
                    if (!std::isfinite(t))
                        break;
                    const auto hit = interact_ray(k, t, x, y, z, dx, dy, dz, medium, power, opl, 0, 0, false, false,
                                                  0, 0, 0, 0, 0, 0, 1, 1, floats, ints, terms, indices, spectra);
                    const auto &[status, hx, hy, hz, ox, oy, oz, index, pw, length, key, child, record, wrong,
                                 tir, lost, field, secondary] = hit;
                    if (status != CONTINUES || wrong || tir)
                        break;
                    std::tie(x, y, z, dx, dy, dz, medium, power, opl) =
                        std::tie(hx, hy, hz, ox, oy, oz, index, pw, length);
                }
                const bool lit = k == I(faces) && std::abs(medium - 1.) < 1e-9 && power > 0.;
                valid[i] = lit;
                transmission[i] = lit ? power : 0.;
                path[i] = lit ? opl : 0.;
                points[3 * i] = x;
                points[3 * i + 1] = y;
                points[3 * i + 2] = z;
                outgoing[3 * i] = dx;
                outgoing[3 * i + 1] = dy;
                outgoing[3 * i + 2] = dz;
            }
        });
    }
    return nb::make_tuple(points.array(), outgoing.array(), path.array(), transmission.array(), valid.array());
}

bool tracked(const double *e) {
    return physics::tracked(e[0], e[1], e[2], e[3], e[4], e[5]);
}

template <bool pol>
void interact_pol(Vector pos, Vector dirs, Index geo, Scalar t, Index k, Scalar medium, Scalar power, Scalar opl,
                  Index wi, Index path, Flags ghost, I multiplier, I modulus, SF sf, SI si, SA sa, NT nt, SS ss,
                  Field field, VecOut new_pos, VecOut new_dir, Out new_n, Out new_power, Out new_opl, Path new_path,
                  Status status, VecOut child_dir, Out child_power, Path child_path, Records rec, BoolOut wrong,
                  BoolOut tir, Lost lost, FieldOut new_field, FieldOut child_field, size_t workers) {
    const size_t n = pos.shape(0);
    Buffers buffers;
    check_rays(buffers, pos, dirs, geo, t, k, medium, power, opl, wi, path, multiplier, modulus, sf, si, sa, nt,
               &ss, workers);
    buffers.inputs(n, ghost);
    if (pol)
        buffers.inputs(n, field);
    buffers.outputs(n, new_pos, new_dir, new_n, new_power, new_opl, new_path, status, child_dir, child_power,
                    child_path, rec, wrong, tir, lost);
    if (pol)
        buffers.outputs(n, new_field, child_field);
    const auto *ghosts = reinterpret_cast<const unsigned char *>(ghost.data());
    nb::gil_scoped_release release;
    // Validate indices while streaming rays, before accessing the corresponding
    // packed table. Report a malformed row on the calling thread after joining.
    std::atomic<bool> invalid{false};
    const auto groups = sf.shape(0), wavelengths = nt.shape(2);
    om::parallel_for(n, n < 2048 ? 1 : workers, [&](size_t begin, size_t end) {
        constexpr double zero[6]{};
        auto *pos_data = pos.data();
        auto *dirs_data = dirs.data();
        auto *geo_data = geo.data();
        auto *t_data = t.data();
        auto *k_data = k.data();
        auto *medium_data = medium.data();
        auto *power_data = power.data();
        auto *opl_data = opl.data();
        auto *wi_data = wi.data();
        auto *path_data = path.data();
        auto *new_pos_data = new_pos.data();
        auto *new_dir_data = new_dir.data();
        auto *new_n_data = new_n.data();
        auto *new_power_data = new_power.data();
        auto *new_opl_data = new_opl.data();
        auto *new_path_data = new_path.data();
        auto *status_data = status.data();
        auto *child_dir_data = child_dir.data();
        auto *child_power_data = child_power.data();
        auto *child_path_data = child_path.data();
        auto *rec_data = rec.data();
        auto *wrong_data = wrong.data();
        auto *tir_data = tir.data();
        auto *lost_data = lost.data();
        auto *new_field_data = pol ? new_field.data() : nullptr;
        auto *child_field_data = pol ? child_field.data() : nullptr;
        for (size_t i = begin; i < end; ++i) {
            const I g = geo_data[i];
            if (size_t(g) >= groups || size_t(wi_data[i]) >= wavelengths ||
                size_t(path_data[i]) >= size_t(modulus)) {
                invalid.store(true, std::memory_order_relaxed);
                return;
            }
            const double *e = pol ? field.data() + 6 * i : zero;
            const auto [st, x, y, z, dx, dy, dz, nm, pw, o, p, secondary, record, bad, reflected, mask, transmitted,
                        child] =
                physics::interact_ray(k_data[i], t_data[i], pos_data[3 * i + 0], pos_data[3 * i + 1],
                                      pos_data[3 * i + 2], dirs_data[3 * i + 0], dirs_data[3 * i + 1],
                                      dirs_data[3 * i + 2], medium_data[i], power_data[i], opl_data[i], wi_data[i],
                                      path_data[i], ghosts[i] != 0, pol && tracked(e), e[0], e[1], e[2], e[3], e[4],
                                      e[5], multiplier, modulus, physics::scene(sf, g), physics::scene(si, g),
                                      physics::scene(sa, g), physics::scene(nt, g), physics::scene(ss, g));
            status_data[i] = st;
            new_pos_data[3 * i + 0] = x;
            new_pos_data[3 * i + 1] = y;
            new_pos_data[3 * i + 2] = z;
            new_dir_data[3 * i + 0] = dx;
            new_dir_data[3 * i + 1] = dy;
            new_dir_data[3 * i + 2] = dz;
            new_n_data[i] = nm;
            new_power_data[i] = pw;
            new_opl_data[i] = o;
            new_path_data[i] = p;
            wrong_data[i] = bad;
            tir_data[i] = reflected;
            lost_data[i] = mask;
            if (pol) {
                const auto &[a0, a1, a2, a3, a4, a5] = transmitted;
                new_field_data[6 * i + 0] = a0;
                new_field_data[6 * i + 1] = a1;
                new_field_data[6 * i + 2] = a2;
                new_field_data[6 * i + 3] = a3;
                new_field_data[6 * i + 4] = a4;
                new_field_data[6 * i + 5] = a5;
            }
            if (st == physics::SPLIT || st == physics::GHOST || st == physics::DIFFRACTED) {
                const auto &[cx, cy, cz, cp, cpath] = secondary;
                child_dir_data[3 * i + 0] = cx;
                child_dir_data[3 * i + 1] = cy;
                child_dir_data[3 * i + 2] = cz;
                child_power_data[i] = cp;
                child_path_data[i] = cpath;
                if (pol) {
                    const auto &[f0, f1, f2, f3, f4, f5] = child;
                    child_field_data[6 * i + 0] = f0;
                    child_field_data[6 * i + 1] = f1;
                    child_field_data[6 * i + 2] = f2;
                    child_field_data[6 * i + 3] = f3;
                    child_field_data[6 * i + 4] = f4;
                    child_field_data[6 * i + 5] = f5;
                }
            } else if (st == physics::DETECTED || st == physics::MONITORED) {
                const auto &[r0, r1, r2, r3, r4] = record;
                rec_data[5 * i + 0] = r0;
                rec_data[5 * i + 1] = r1;
                rec_data[5 * i + 2] = r2;
                rec_data[5 * i + 3] = r3;
                rec_data[5 * i + 4] = r4;
            }
        }
    });
    if (invalid)
        throw std::invalid_argument("Invalid geometry, wavelength or path key");
}

void interact(Vector pos, Vector dirs, Index geo, Scalar t, Index k, Scalar medium, Scalar power, Scalar opl,
              Index wi, Index path, Flags ghost, I multiplier, I modulus, SF sf, SI si, SA sa, NT nt, SS ss,
              VecOut new_pos, VecOut new_dir, Out new_n, Out new_power, Out new_opl, Path new_path, Status status,
              VecOut child_dir, Out child_power, Path child_path, Records rec, BoolOut wrong, BoolOut tir,
              Lost lost, size_t workers) {
    interact_pol<false>(pos, dirs, geo, t, k, medium, power, opl, wi, path, ghost, multiplier, modulus, sf, si, sa,
                        nt, ss, {}, new_pos, new_dir, new_n, new_power, new_opl, new_path, status, child_dir,
                        child_power, child_path, rec, wrong, tir, lost, {}, {}, workers);
}

void orders(Index rows, Vector pos, Vector dirs, Index geo, Scalar t, Index k, Scalar medium, Scalar power,
            Scalar opl, Index wi, Index path, I multiplier, I modulus, SF sf, SI si, SA sa, NT nt, Field field,
            bool pol, Array<std::int8_t, -1, NORD_MAX> flag, Array<double, -1, NORD_MAX, 3> out_dir,
            Array<double, -1, NORD_MAX> out_power, Array<double, -1, NORD_MAX> out_opl,
            Array<I, -1, NORD_MAX> out_path, Array<double, -1, NORD_MAX, 6> out_field, size_t workers) {
    Buffers buffers;
    check_rays(buffers, pos, dirs, geo, t, k, medium, power, opl, wi, path, multiplier, modulus, sf, si, sa, nt,
               nullptr, workers);
    buffers.inputs(rows.size(), rows);
    buffers.inputs(pol ? pos.shape(0) : field.shape(0), field);
    buffers.outputs(rows.size(), flag, out_dir, out_power, out_opl, out_path, out_field);
    for (size_t r = 0; r < rows.size(); ++r)
        if (size_t(rows(r)) >= pos.shape(0) || size_t(k(rows(r))) >= sf.shape(1) ||
            size_t(geo(rows(r))) >= sf.shape(0) || size_t(wi(rows(r))) >= nt.shape(2) ||
            size_t(path(rows(r))) >= size_t(modulus))
            throw nb::value_error("Invalid diffraction ray or surface index");
    nb::gil_scoped_release release;
    om::parallel_for(rows.size(), rows.size() < 512 ? 1 : workers, [&](size_t begin, size_t end) {
        constexpr double zero[6]{};
        for (size_t r = begin; r < end; ++r) {
            const I i = rows(r), g = geo(i), hit = k(i);
            const double dx = dirs(i, 0), dy = dirs(i, 1), dz = dirs(i, 2);
            const double hx = pos(i, 0) + t(i) * dx, hy = pos(i, 1) + t(i) * dy, hz = pos(i, 2) + t(i) * dz;
            const double o = opl(i) + medium(i) * t(i);
            const I p = (path(i) * multiplier + hit + 1) % modulus;
            const double *e = pol ? field.data() + 6 * i : zero;
            for (I j = 0; j < NORD_MAX; ++j) {
                flag(r, j) = 0;
                if (j >= si(g, hit, physics::I_NORD))
                    continue;
                std::tie(flag(r, j), out_dir(r, j, 0), out_dir(r, j, 1), out_dir(r, j, 2), out_power(r, j),
                         out_opl(r, j), out_path(r, j), out_field(r, j, 0), out_field(r, j, 1), out_field(r, j, 2),
                         out_field(r, j, 3), out_field(r, j, 4), out_field(r, j, 5)) =
                    physics::order(hit, j, hx, hy, hz, dx, dy, dz, medium(i), power(i), o, p, wi(i), multiplier,
                                   modulus, pol && tracked(e), e[0], e[1], e[2], e[3], e[4], e[5],
                                   physics::scene(sf, g), physics::scene(si, g), physics::scene(sa, g),
                                   physics::scene(nt, g));
            }
        }
    });
}
} // namespace

void bind_interact(nb::module_ &m) {
    using namespace nb::literals;
    m.def("trace_mesh", &trace_mesh, "pos"_a.noconvert(), "dirs"_a.noconvert(), "sf"_a.noconvert(),
          "si"_a.noconvert(), "sa"_a.noconvert(), "sp"_a.noconvert(), "nt"_a.noconvert(), "ss"_a.noconvert(),
          "workers"_a);
    m.def("interact", &interact, "pos"_a.noconvert(), "dirs"_a.noconvert(), "geo"_a.noconvert(),
          "best_t"_a.noconvert(), "best_k"_a.noconvert(), "n_med"_a.noconvert(), "power"_a.noconvert(),
          "opl"_a.noconvert(), "wi"_a.noconvert(), "path"_a.noconvert(), "ghost"_a.noconvert(), "multiplier"_a,
          "modulus"_a, "SF"_a.noconvert(), "SI"_a.noconvert(), "SA"_a.noconvert(), "NTAB"_a.noconvert(),
          "SS"_a.noconvert(), "new_pos"_a.noconvert(), "new_dir"_a.noconvert(), "new_n"_a.noconvert(),
          "new_power"_a.noconvert(), "new_opl"_a.noconvert(), "new_path"_a.noconvert(), "status"_a.noconvert(),
          "child_dir"_a.noconvert(), "child_power"_a.noconvert(), "child_path"_a.noconvert(), "rec"_a.noconvert(),
          "wrong"_a.noconvert(), "tir"_a.noconvert(), "lost"_a.noconvert(), "workers"_a);
    m.def("interact_pol", &interact_pol<true>, "pos"_a.noconvert(), "dirs"_a.noconvert(), "geo"_a.noconvert(),
          "best_t"_a.noconvert(), "best_k"_a.noconvert(), "n_med"_a.noconvert(), "power"_a.noconvert(),
          "opl"_a.noconvert(), "wi"_a.noconvert(), "path"_a.noconvert(), "ghost"_a.noconvert(), "multiplier"_a,
          "modulus"_a, "SF"_a.noconvert(), "SI"_a.noconvert(), "SA"_a.noconvert(), "NTAB"_a.noconvert(),
          "SS"_a.noconvert(), "efield"_a.noconvert(), "new_pos"_a.noconvert(), "new_dir"_a.noconvert(),
          "new_n"_a.noconvert(), "new_power"_a.noconvert(), "new_opl"_a.noconvert(), "new_path"_a.noconvert(),
          "status"_a.noconvert(), "child_dir"_a.noconvert(), "child_power"_a.noconvert(),
          "child_path"_a.noconvert(), "rec"_a.noconvert(), "wrong"_a.noconvert(), "tir"_a.noconvert(),
          "lost"_a.noconvert(), "new_field"_a.noconvert(), "child_field"_a.noconvert(), "workers"_a);
    m.def("orders", &orders, "rows"_a.noconvert(), "pos"_a.noconvert(), "dirs"_a.noconvert(), "geo"_a.noconvert(),
          "best_t"_a.noconvert(), "best_k"_a.noconvert(), "n_med"_a.noconvert(), "power"_a.noconvert(),
          "opl"_a.noconvert(), "wi"_a.noconvert(), "path"_a.noconvert(), "multiplier"_a, "modulus"_a,
          "SF"_a.noconvert(), "SI"_a.noconvert(), "SA"_a.noconvert(), "NTAB"_a.noconvert(), "efield"_a.noconvert(),
          "pol"_a, "out_flag"_a.noconvert(), "out_dir"_a.noconvert(), "out_power"_a.noconvert(),
          "out_opl"_a.noconvert(), "out_path"_a.noconvert(), "out_field"_a.noconvert(), "workers"_a);
}
