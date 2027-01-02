#pragma once
#include "wave/polarized_response.h"

namespace physics {
inline std::tuple<double, double, double> normal_world(I k, double x, double y, double z, View<const double, 2> sf,
                                                       View<const I, 2> si, View<const double, 2> sa) {
    double lx, ly, lz, c, k1, wy, gx, gy, nx, ny, nz, slope, norm;
    bool _ok;
    // Unit surface normal at a world point, in world coordinates.
    std::tie(lx, ly, lz) = local_point(k, x, y, z, sf);
    std::tie(c, k1) = std::make_tuple(sf(k, C), sf(k, K1));
    wy = sf(k, WY) * ly;
    if (si(k, I_TOR) == 1) {
        std::tie(std::ignore, gx, gy, _ok) = toroid_terms(k, lx, ly, sf, si, sa);
        std::tie(nx, ny, nz) = std::make_tuple(-gx, -gy, 1.0);
    } else {
        if (si(k, I_NASPH) > 0) {
            std::tie(std::ignore, slope) = asphere_terms(k, lx * lx + wy * ly, sf, si, sa);
            std::tie(nx, ny, nz) = std::make_tuple(-2.0 * slope * lx, -2.0 * slope * wy, 1.0);
        } else {
            std::tie(nx, ny, nz) = std::make_tuple(-c * lx, -c * wy, 1.0 - c * k1 * lz);
        }
    }
    norm = std::sqrt(nx * nx + ny * ny + nz * nz);
    return world(k, nx / norm, ny / norm, nz / norm, sf);
}

struct Interaction {
    struct Secondary {
        double dx, dy, dz, power;
        I path;
    };
    struct Record {
        double x, y, dx, dy, dz;
    };
    I status;
    double x, y, z, dx, dy, dz, index, power, opl;
    I path;
    Secondary secondary;
    Record record;
    bool wrong, tir;
    I lost;
    RayField field{}, child_field{};
};

inline Interaction diffract(I k, double hx, double hy, double hz, double dx, double dy, double dz, double n_med,
                            double power, double o, I p, I wi, I multiplier, I modulus, bool pol, double e0,
                            double e1, double e2, double e3, double e4, double e5, View<const double, 2> sf,
                            View<const I, 2> si, View<const double, 2> sa, View<const double, 3> ntab) {
    double z, lx, ly, ux, uy, uz, phi, gx, gy, lam, s, side, fm, ftx, fty, ft2, m, tx, ty, t2, scale, share, wl, wx,
        wy, wz, out_power, out_opl;
    I lost, first, j;
    bool more;
    // A phase surface (a grating, a phase plate) met at (hx, hy, hz): _interact_ray's values for it.
    //
    // The phase phi(x, y) of _phase adds m grad(phi) to the ray's transverse wave vector in the surface (the
    // grating equation, exact: n sin(out) = n sin(in) + m lambda / d for a grating of period d), the normal part
    // following from |k| = 2 pi n / lambda, on the far side (phase) or back on the near side (phase_mirror); and m
    // phi lambda / (2 pi) to its optical path, so the field carries the phase. lambda is the ray's own wavelength
    // for a phase in radians, the design wavelength PH_WL0 for a phase given as an optical path (wavelength
    // independent). Each order passes its efficiency (_efficiency). The ray goes on in the first traced order that
    // propagates, with that order's path key
    // (_order_path); DIFFRACTED where a later one propagates too (`orders` makes those children), EVANESCENT where
    // none does. The last value says which orders were evanescent (bit 1 << j for order j).
    z = 0.0;
    std::tie(lx, ly, std::ignore) = local_point(k, hx, hy, hz, sf);
    std::tie(ux, uy, uz) = local(k, dx, dy, dz, sf);
    std::tie(phi, gx, gy) = surface_phase(k, lx, ly, sf, si, sa);
    lam = sf(k, PH_WL0);
    if (lam == 0.0) {
        lam = ntab(k, wi, NT_WL);
    }
    s = lam / (TwoPi * n_med);
    side = direction_sign(uz) * (si(k, I_KIND) == KIND_PHASE_R ? -1.0 : 1.0);
    lost = 0;
    first = -1;
    more = false;
    std::tie(fm, ftx, fty, ft2) = std::make_tuple(z, z, z, z);
    for (j = 0; j < si(k, I_NORD); j += 1) {
        m = sf(k, PH_M + j);
        std::tie(tx, ty) = std::make_tuple(ux + m * s * gx, uy + m * s * gy);
        t2 = tx * tx + ty * ty;
        if (t2 >= 1.0) {
            lost += 1 << j;
        } else {
            if (first < 0) {
                std::tie(first, fm, ftx, fty, ft2) = std::make_tuple(j, m, tx, ty, t2);
            } else {
                more = true;
            }
        }
    }
    if (first < 0) {
        return {EVANESCENT, hx, hy, hz, dx, dy, dz, n_med, power, o, p, {}, {}, false, false, lost};
    }
    std::tie(scale, share) = std::make_tuple(1.0, 1.0);
    wl = ntab(k, wi, NT_WL);
    if (si(k, I_BLAZE) == 1) {
        scale = blaze_scale(k, ux, uy, uz, s, gx, gy, n_med, wl, wi, sf, si, ntab);
        share = std::get<0>(s_fraction(k, dx, dy, dz, pol, e0, e1, e2, e3, e4, e5, sf));
    } else {
        if (si(k, I_BLAZE) == BRAGG) {
            scale = bragg(k, ux, uy, s, gx, gy, n_med, wl, sf, si);
        }
    }
    std::tie(wx, wy, wz) = world(k, ftx, fty, side * std::sqrt(1.0 - ft2), sf);
    out_power = power * efficiency(k, first, fm, uz, ft2, gx, gy, n_med, wl, wi, scale, share, sf, si, ntab);
    out_opl = o + fm * phi * lam / TwoPi;
    return {more ? DIFFRACTED : CONTINUES,
            hx,
            hy,
            hz,
            wx,
            wy,
            wz,
            n_med,
            out_power,
            out_opl,
            order_path(p, first, multiplier, modulus),
            {},
            {},
            false,
            false,
            lost};
}

inline std::tuple<I, double, double, double, double, double, I, double, double, double, double, double, double>
order(I k, I j, double hx, double hy, double hz, double dx, double dy, double dz, double n_med, double power,
      double o, I p, I wi, I multiplier, I modulus, bool pol, double e0, double e1, double e2, double e3, double e4,
      double e5, View<const double, 2> sf, View<const I, 2> si, View<const double, 2> sa,
      View<const double, 3> ntab) {
    double z, lx, ly, ux, uy, uz, phi, gx, gy, lam, s, side, mi, ax, ay, m, tx, ty, t2, wl, scale, share, eff, wx,
        wy, wz, c_power, f0, f1, f2, f3, f4, f5;
    I first, i;
    bool evanescent;
    // Order j of a phase surface met at (hx, hy, hz) by a ray of direction d (o and p: its optical path and path
    // key there, the surface added), as `orders` writes it: a flag (0: the order the ray goes on in, 1: a child, 2:
    // evanescent), its direction (3), power (for an evanescent order, what it would have carried: on a blazed
    // grating its facet's share at grazing exit, unscaled), optical path, path key and, with `pol`, its field (6; E
    // itself without). The same arithmetic as _diffract.
    z = 0.0;
    std::tie(lx, ly, std::ignore) = local_point(k, hx, hy, hz, sf);
    std::tie(ux, uy, uz) = local(k, dx, dy, dz, sf);
    std::tie(phi, gx, gy) = surface_phase(k, lx, ly, sf, si, sa);
    lam = sf(k, PH_WL0);
    if (lam == 0.0) {
        lam = ntab(k, wi, NT_WL);
    }
    s = lam / (TwoPi * n_med);
    side = direction_sign(uz) * (si(k, I_KIND) == KIND_PHASE_R ? -1.0 : 1.0);
    first = -1;
    for (i = 0; i < si(k, I_NORD); i += 1) {
        mi = sf(k, PH_M + i);
        std::tie(ax, ay) = std::make_tuple(ux + mi * s * gx, uy + mi * s * gy);
        if (ax * ax + ay * ay < 1.0) {
            first = i;
            break;
        }
    }
    m = sf(k, PH_M + j);
    std::tie(tx, ty) = std::make_tuple(ux + m * s * gx, uy + m * s * gy);
    t2 = tx * tx + ty * ty;
    evanescent = t2 >= 1.0;
    if (j == first) {
        return std::make_tuple(0, dx, dy, dz, z, o, p, e0, e1, e2, e3, e4, e5);
    }
    wl = ntab(k, wi, NT_WL);
    std::tie(scale, share) = std::make_tuple(1.0, 1.0);
    if (si(k, I_BLAZE) == 1) {
        share = std::get<0>(s_fraction(k, dx, dy, dz, pol, e0, e1, e2, e3, e4, e5, sf));
        if (!evanescent) {
            scale = blaze_scale(k, ux, uy, uz, s, gx, gy, n_med, wl, wi, sf, si, ntab);
        }
    } else {
        if (si(k, I_BLAZE) == BRAGG) {
            scale = bragg(k, ux, uy, s, gx, gy, n_med, wl, sf, si);
        }
    }
    if (evanescent) {
        eff = ntab(k, wi, eff_col(j));
        if (si(k, I_BLAZE) == 1) {
            eff = blaze(k, m, uz, t2, gx, gy, n_med, wl, wi, sf, si, ntab) * share;
        } else {
            if (si(k, I_BLAZE) == BRAGG) {
                eff = efficiency(k, j, m, uz, t2, gx, gy, n_med, wl, wi, scale, share, sf, si, ntab);
            }
        }
        return std::make_tuple(2, dx, dy, dz, power * eff, o, p, e0, e1, e2, e3, e4, e5);
    }
    std::tie(wx, wy, wz) = world(k, tx, ty, side * std::sqrt(1.0 - t2), sf);
    c_power = power * efficiency(k, j, m, uz, t2, gx, gy, n_med, wl, wi, scale, share, sf, si, ntab);
    std::tie(f0, f1, f2, f3, f4, f5) = std::make_tuple(e0, e1, e2, e3, e4, e5);
    if (pol) {
        std::tie(f0, f1, f2, f3, f4, f5) = pol_order(k, dx, dy, dz, wx, wy, wz, e0, e1, e2, e3, e4, e5, sf, si);
    }
    return std::make_tuple(1, wx, wy, wz, c_power, o + m * phi * lam / TwoPi, order_path(p, j, multiplier, modulus),
                           f0, f1, f2, f3, f4, f5);
}
} // namespace physics
