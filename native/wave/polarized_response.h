#pragma once
#include "tracing/surface_response.h"

namespace physics {
inline RayField pol_reflect(double nx, double ny, double nz, double ar, double ai, double e0, double e1, double e2,
                            double e3, double e4, double e5) {
    double h0, h1, xr, xi, yr, yi, zr, zi;
    // a H(E): the field mirrored in a plane of unit normal n and multiplied by a (complex, of modulus 1): -1 at an
    // ideal mirror, i at a plain splitter.
    std::tie(h0, h1) = e_dot(e0, e1, e2, e3, e4, e5, nx, ny, nz);
    std::tie(h0, h1) = std::make_tuple(2.0 * h0, 2.0 * h1);
    std::tie(xr, xi, yr, yi, zr, zi) =
        std::make_tuple(e0 - h0 * nx, e1 - h1 * nx, e2 - h0 * ny, e3 - h1 * ny, e4 - h0 * nz, e5 - h1 * nz);
    return std::make_tuple(ar * xr - ai * xi, ar * xi + ai * xr, ar * yr - ai * yi, ar * yi + ai * yr,
                           ar * zr - ai * zi, ar * zi + ai * zr);
}

inline RayField pol_turn(double dx, double dy, double dz, double ox, double oy, double oz, double e0, double e1,
                         double e2, double e3, double e4, double e5) {
    double sx, sy, sz, nn, f, px, py, pz, esr, esi, epr, epi;
    // The field turned with its ray from direction d to o (both unit), about d x o: an ideal lens, a phase
    // surface's order. Unchanged where the ray goes on undeviated.
    std::tie(sx, sy, sz) = std::make_tuple(dy * oz - dz * oy, dz * ox - dx * oz, dx * oy - dy * ox);
    nn = sx * sx + sy * sy + sz * sz;
    if (nn < 1e-30) {
        return std::make_tuple(e0, e1, e2, e3, e4, e5);
    }
    f = 1.0 / std::sqrt(nn);
    std::tie(sx, sy, sz) = std::make_tuple(sx * f, sy * f, sz * f);
    std::tie(px, py, pz) = std::make_tuple(dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx);
    std::tie(esr, esi) = e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz);
    std::tie(epr, epi) = e_dot(e0, e1, e2, e3, e4, e5, px, py, pz);
    return e_out(esr, esi, sx, sy, sz, epr, epi, oy * sz - oz * sy, oz * sx - ox * sz, ox * sy - oy * sx);
}

inline std::tuple<double, double, double, double, double, double, double>
s_fraction(I k, double dx, double dy, double dz, bool pol, double e0, double e1, double e2, double e3, double e4,
           double e5, View<const double, 2> sf) {
    double hs, hp, ax, ay, az, c, nn, f, bx, by, bz, esr, esi, epr, epi, share, a, b;
    // A blazed grating's peak efficiency for this ray and the field its orders leave with (6, before they are
    // turned): with `pol`, BL_S |E_s|^2 + BL_P |E_p|^2 (s along the grooves, the grating's local y made square to
    // the ray, p = d x s) and sqrt(BL_S) E_s s + sqrt(BL_P) E_p p scaled to unit length; without, the mean of the
    // two peaks and E.
    std::tie(hs, hp) = std::make_tuple(sf(k, BL_S), sf(k, BL_P));
    if (!pol) {
        return std::make_tuple(0.5 * (hs + hp), e0, e1, e2, e3, e4, e5);
    }
    std::tie(ax, ay, az) = world(k, 0.0, 1.0, 0.0, sf);
    c = ax * dx + ay * dy + az * dz;
    std::tie(ax, ay, az) = std::make_tuple(ax - c * dx, ay - c * dy, az - c * dz);
    nn = ax * ax + ay * ay + az * az;
    if (nn < 1e-24) {
        std::tie(ax, ay, az) = s_axis(dx, dy, dz, dx, dy, dz);
    } else {
        f = 1.0 / std::sqrt(nn);
        std::tie(ax, ay, az) = std::make_tuple(ax * f, ay * f, az * f);
    }
    std::tie(bx, by, bz) = std::make_tuple(dy * az - dz * ay, dz * ax - dx * az, dx * ay - dy * ax);
    std::tie(esr, esi) = e_dot(e0, e1, e2, e3, e4, e5, ax, ay, az);
    std::tie(epr, epi) = e_dot(e0, e1, e2, e3, e4, e5, bx, by, bz);
    share = hs * (esr * esr + esi * esi) + hp * (epr * epr + epi * epi);
    std::tie(a, b) = std::make_tuple(std::sqrt(hs), std::sqrt(hp));
    return std::tuple_cat(std::make_tuple(share),
                          e_out(a * esr, a * esi, ax, ay, az, b * epr, b * epi, bx, by, bz));
}

inline RayField pol_axes(I k, double dx, double dy, double dz, View<const double, 2> sf) {
    double ax, ay, az, c, nn, f;
    // A polarizer's transmission axis or a waveplate's fast axis a (at POL_C, POL_S in the element's local x, y),
    // made square to the ray d and normalised, and b = d x a across it. Where the axis lies along the ray (light
    // grazing the plane), any direction across it.
    std::tie(ax, ay, az) = world(k, sf(k, POL_C), sf(k, POL_S), 0.0, sf);
    c = ax * dx + ay * dy + az * dz;
    std::tie(ax, ay, az) = std::make_tuple(ax - c * dx, ay - c * dy, az - c * dz);
    nn = ax * ax + ay * ay + az * az;
    if (nn < 1e-24) {
        std::tie(ax, ay, az) = s_axis(dx, dy, dz, dx, dy, dz);
    } else {
        f = 1.0 / std::sqrt(nn);
        std::tie(ax, ay, az) = std::make_tuple(ax * f, ay * f, az * f);
    }
    return std::make_tuple(ax, ay, az, dy * az - dz * ay, dz * ax - dx * az, dx * ay - dy * ax);
}

inline std::tuple<double, double, double, double, double, double, double, double, double, double, double, double,
                  double, double>
pol_pbs(I k, double dx, double dy, double dz, double nx, double ny, double nz, double e0, double e1, double e2,
        double e3, double e4, double e5, View<const double, 2> sf) {
    double sx, sy, sz, px, py, pz, esr, esi, epr, epi, ts, tp, rs, rp, es2, ep2, a, b, t0, t1, t2, t3, t4, t5, h,
        r0, r1, r2, r3, r4, r5;
    // A polarizing beamsplitter's plane (unit normal n) met by a ray d: the shares of the power it passes and
    // reflects, Ts |E_s|^2 + Tp |E_p|^2 and Rs |E_s|^2 + Rp |E_p|^2 (s and p of its plane of incidence), the field
    // passed, sqrt(Ts) E_s s + sqrt(Tp) E_p p (6), and the field reflected, i (sqrt(Rs) E_s s + sqrt(Rp) E_p H(p))
    // (6): a plain splitter's phase i on both (the basis of _pol_refract).
    std::tie(sx, sy, sz) = s_axis(dx, dy, dz, nx, ny, nz);
    std::tie(px, py, pz) = std::make_tuple(dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx);
    std::tie(esr, esi) = e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz);
    std::tie(epr, epi) = e_dot(e0, e1, e2, e3, e4, e5, px, py, pz);
    std::tie(ts, tp, rs, rp) = std::make_tuple(sf(k, PBS_TS), sf(k, PBS_TP), sf(k, PBS_RS), sf(k, PBS_RP));
    std::tie(es2, ep2) = std::make_tuple(esr * esr + esi * esi, epr * epr + epi * epi);
    std::tie(a, b) = std::make_tuple(std::sqrt(ts), std::sqrt(tp));
    std::tie(t0, t1, t2, t3, t4, t5) = e_out(a * esr, a * esi, sx, sy, sz, b * epr, b * epi, px, py, pz);
    h = 2.0 * (px * nx + py * ny + pz * nz);
    std::tie(a, b) = std::make_tuple(std::sqrt(rs), std::sqrt(rp));
    std::tie(r0, r1, r2, r3, r4, r5) =
        e_out(a * esr, a * esi, sx, sy, sz, b * epr, b * epi, px - h * nx, py - h * ny, pz - h * nz);
    return std::make_tuple(ts * es2 + tp * ep2, rs * es2 + rp * ep2, t0, t1, t2, t3, t4, t5, -r1, r0, -r3, r2, -r5,
                           r4);
}

inline std::tuple<double, double, double, double, double, double, double, double, double, double, double, double,
                  double, double>
pol_coating(I k, I kind, double dx, double dy, double dz, double nx, double ny, double nz, double rs, double ts,
            double rp, double tp, double e0, double e1, double e2, double e3, double e4, double e5,
            View<const double, 2> sf) {
    double sx, sy, sz, px, py, pz, esr, esi, epr, epi, es2, ep2, a, b, t0, t1, t2, t3, t4, t5, cr, ci, ar, ai, br,
        bi, h, r0, r1, r2, r3, r4, r5;
    // A mirror's, split's or filter's coating that treats s and p light apart (I_SP), met by a ray d on its plane
    // of unit normal n, with power fractions rs, ts (s light) and rp, tp (p light) at this ray's wavelength and
    // angle: the shares of the power it passes and reflects, Ts |E_s|^2 + Tp |E_p|^2 and Rs |E_s|^2 + Rp |E_p|^2,
    // the field passed, sqrt(Ts) E_s s + sqrt(Tp) E_p p (6), and the field reflected, a (sqrt(Rs) E_s s + sqrt(Rp)
    // exp(i delta) E_p H(p)) (6), a the reflection's phase of _interact_ray (-1 at a mirror, POL_C + i POL_S at a
    // split: where s and p are alike these are _pol_reflect's fields) and delta the phase of p against s (SP_C,
    // SP_S). s and p are those of the plane of incidence (_s_axis); at normal incidence, where there is none, the
    // two take _s_axis's direction.
    std::tie(sx, sy, sz) = s_axis(dx, dy, dz, nx, ny, nz);
    std::tie(px, py, pz) = std::make_tuple(dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx);
    std::tie(esr, esi) = e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz);
    std::tie(epr, epi) = e_dot(e0, e1, e2, e3, e4, e5, px, py, pz);
    std::tie(es2, ep2) = std::make_tuple(esr * esr + esi * esi, epr * epr + epi * epi);
    std::tie(a, b) = std::make_tuple(std::sqrt(ts), std::sqrt(tp));
    std::tie(t0, t1, t2, t3, t4, t5) = e_out(a * esr, a * esi, sx, sy, sz, b * epr, b * epi, px, py, pz);
    if (kind == KIND_MIRROR) {
        std::tie(cr, ci) = std::make_tuple(-1.0, 0.0);
    } else {
        std::tie(cr, ci) = std::make_tuple(sf(k, POL_C), sf(k, POL_S));
    }
    std::tie(a, b) = std::make_tuple(std::sqrt(rs), std::sqrt(rp));
    std::tie(ar, ai) = std::make_tuple(a * cr, a * ci);
    std::tie(br, bi) =
        std::make_tuple(b * (cr * sf(k, SP_C) - ci * sf(k, SP_S)), b * (cr * sf(k, SP_S) + ci * sf(k, SP_C)));
    h = 2.0 * (px * nx + py * ny + pz * nz);
    std::tie(r0, r1, r2, r3, r4, r5) =
        e_out(ar * esr - ai * esi, ar * esi + ai * esr, sx, sy, sz, br * epr - bi * epi, br * epi + bi * epr,
              px - h * nx, py - h * ny, pz - h * nz);
    return std::make_tuple(ts * es2 + tp * ep2, rs * es2 + rp * ep2, t0, t1, t2, t3, t4, t5, r0, r1, r2, r3, r4,
                           r5);
}

inline std::tuple<double, double, double, double, double, double, double, double, double, double, double, double,
                  double, double>
pol_refract(double mx, double my, double mz, double dx, double dy, double dz, double ox, double oy, double oz,
            double cosi, double cost, double mu, double coat, bool ghost, double power, double e0, double e1,
            double e2, double e3, double e4, double e5) {
    double z, sx, sy, sz, px, py, pz, esr, esi, epr, epi, r, rs, rp, ts, tp, refl, qx, qy, qz, f0, f1, f2, f3, f4,
        f5, g0, g1, g2, g3, g4, g5, h;
    // A refracting face met below the critical angle, by a ray of direction d, refracted to the unit direction o; m
    // the face's normal against d. Returns the power going on and the power reflected (a ghost's, made or not), the
    // field going on (6) and, with `ghost`, the reflected field (6; zero without). A coated face (coat >= 0, its
    // residual reflectance) passes sqrt(1 - R) of both s and p, without phase, and reflects sqrt(R) of both with
    // the sign of a bare face at normal incidence.
    z = 0.0;
    std::tie(sx, sy, sz) = s_axis(dx, dy, dz, mx, my, mz);
    std::tie(px, py, pz) = std::make_tuple(dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx);
    std::tie(esr, esi) = e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz);
    std::tie(epr, epi) = e_dot(e0, e1, e2, e3, e4, e5, px, py, pz);
    if (coat >= 0.0) {
        r = std::sqrt(coat);
        rs = mu <= 1.0 ? -r : r;
        std::tie(rp, ts, tp, refl) = std::make_tuple(rs, 1.0, 1.0, coat);
    } else {
        std::tie(rs, rp, ts, tp) = fresnel(cosi, cost, mu);
        refl = smaller(rs * rs * (esr * esr + esi * esi) + rp * rp * (epr * epr + epi * epi), 1.0);
    }
    std::tie(qx, qy, qz) = std::make_tuple(oy * sz - oz * sy, oz * sx - ox * sz, ox * sy - oy * sx);
    std::tie(f0, f1, f2, f3, f4, f5) = e_out(ts * esr, ts * esi, sx, sy, sz, tp * epr, tp * epi, qx, qy, qz);
    std::tie(g0, g1, g2, g3, g4, g5) = std::make_tuple(z, z, z, z, z, z);
    if (ghost) {
        h = 2.0 * (px * mx + py * my + pz * mz);
        std::tie(g0, g1, g2, g3, g4, g5) =
            e_out(rs * esr, rs * esi, sx, sy, sz, rp * epr, rp * epi, px - h * mx, py - h * my, pz - h * mz);
    }
    return std::make_tuple(power * (1.0 - refl), power * refl, f0, f1, f2, f3, f4, f5, g0, g1, g2, g3, g4, g5);
}

inline std::tuple<double, double, RayField, RayField>
film_response(I offset, I intervals, double base, double cos, double mu, bool tir, double dx, double dy, double dz,
              double nx, double ny, double nz, double tx, double ty, double tz, double e0, double e1, double e2,
              double e3, double e4, double e5, View<const double, 2> ss) {
    double a, t, rs, ar, ai, rp, br, bi, ts, cr, ci, tp, dr, di, sx, sy, sz, px, py, pz, esr, esi, epr, epi, es2,
        ep2, h, qx, qy, qz;
    I j, i;
    RayField reflected, passed;
    // Two-sided plate stack in flux-normalized tangential convention. H(p) on reflection
    // keeps the tangential sign; the transmitted p follows the refracted direction.
    a = std::acos(smaller(1.0, std::abs(cos))) * 2.0 / (Pi)*intervals;
    j = std::min(I(std::isfinite(a) ? a : 0.), intervals - 1);
    // Splitter normal points out of the coated face. Positive cos approaches it from glass.
    i = offset + I(base) + j + (cos > 0.0 ? intervals + 1 : 0);
    t = a - j;
    // Above critical incidence no transmitted mode propagates. If this cell straddles
    // critical, use its glass-side overcritical endpoint rather than discard interpolated T.
    if (tir && mu * std::sin((Pi)*j / (2.0 * intervals)) < 1.0) {
        t = 1.0;
    }
    std::tie(rs, ar, ai) = film_factor(0, i, t, ss);
    std::tie(rp, br, bi) = film_factor(2, i, t, ss);
    std::tie(ts, cr, ci) = film_factor(4, i, t, ss);
    std::tie(tp, dr, di) = film_factor(6, i, t, ss);
    std::tie(sx, sy, sz) = s_axis(dx, dy, dz, nx, ny, nz);
    std::tie(px, py, pz) = std::make_tuple(dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx);
    std::tie(esr, esi) = e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz);
    std::tie(epr, epi) = e_dot(e0, e1, e2, e3, e4, e5, px, py, pz);
    std::tie(es2, ep2) = std::make_tuple(esr * esr + esi * esi, epr * epr + epi * epi);
    h = 2.0 * (px * nx + py * ny + pz * nz);
    reflected = e_out(ar * esr - ai * esi, ar * esi + ai * esr, sx, sy, sz, br * epr - bi * epi,
                      br * epi + bi * epr, px - h * nx, py - h * ny, pz - h * nz);
    std::tie(qx, qy, qz) = std::make_tuple(ty * sz - tz * sy, tz * sx - tx * sz, tx * sy - ty * sx);
    passed = e_out(cr * esr - ci * esi, cr * esi + ci * esr, sx, sy, sz, dr * epr - di * epi, dr * epi + di * epr,
                   qx, qy, qz);
    return std::make_tuple(ts * es2 + tp * ep2, rs * es2 + rp * ep2, passed, reflected);
}

inline RayField pol_tir(double mx, double my, double mz, double dx, double dy, double dz, double cosi, double mu,
                        double sin2, double e0, double e1, double e2, double e3, double e4, double e5) {
    double sx, sy, sz, px, py, pz, esr, esi, epr, epi, rsr, rsi, rpr, rpi, h;
    // The field after total internal reflection (m the face's normal against the ray d): r_s E_s s + r_p E_p H(p).
    std::tie(sx, sy, sz) = s_axis(dx, dy, dz, mx, my, mz);
    std::tie(px, py, pz) = std::make_tuple(dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx);
    std::tie(esr, esi) = e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz);
    std::tie(epr, epi) = e_dot(e0, e1, e2, e3, e4, e5, px, py, pz);
    std::tie(rsr, rsi, rpr, rpi) = tir(cosi, mu, sin2);
    h = 2.0 * (px * mx + py * my + pz * mz);
    return e_out(rsr * esr - rsi * esi, rsr * esi + rsi * esr, sx, sy, sz, rpr * epr - rpi * epi,
                 rpr * epi + rpi * epr, px - h * mx, py - h * my, pz - h * mz);
}

inline double blaze_scale(I k, double ux, double uy, double uz, double s, double gx, double gy, double n_med,
                          double wl, I wi, View<const double, 2> sf, View<const I, 2> si,
                          View<const double, 3> ntab) {
    double total, m, tx, ty, t2;
    I j;
    // 1 / (the sum of _blaze over the traced orders that propagate) where that sum is above 1, else 1.
    total = 0.0;
    for (j = 0; j < si(k, I_NORD); j += 1) {
        m = sf(k, PH_M + j);
        std::tie(tx, ty) = std::make_tuple(ux + m * s * gx, uy + m * s * gy);
        t2 = tx * tx + ty * ty;
        if (t2 < 1.0) {
            total += blaze(k, m, uz, t2, gx, gy, n_med, wl, wi, sf, si, ntab);
        }
    }
    return total > 1.0 ? 1.0 / total : 1.0;
}

inline double efficiency(I k, I j, double m, double uz, double t2, double gx, double gy, double n_med, double wl,
                         I wi, double scale, double share, View<const double, 2> sf, View<const I, 2> si,
                         View<const double, 3> ntab) {
    // The share of the light order j (of order m) carries: its efficiency from the index table, on an acousto-optic
    // cell scale (_bragg) for its diffracted order and 1 - scale for order 0, or on a blazed grating _blaze x scale
    // (_blaze_scale) x share (the peak, _sp).
    if (si(k, I_BLAZE) == 0) {
        return ntab(k, wi, eff_col(j));
    }
    if (si(k, I_BLAZE) == BRAGG) {
        return m != 0.0 ? scale : 1.0 - scale;
    }
    return blaze(k, m, uz, t2, gx, gy, n_med, wl, wi, sf, si, ntab) * scale * share;
}

inline double filter_profile(I k, double hx, double hy, double hz, View<const double, 2> sf, View<const I, 2> si,
                             View<const double, 2> sa) {
    double lx, ly, r2, w, r, r0, r1, t0;
    I form, n, j;
    // The power transmission of filter k's profile (I_PROF) at the hit point h, r from its axis in its own plane:
    // gaussian exp(-2 r^2 / w^2), super_gaussian exp(-2 (r / w)^order), inverse_gaussian min(1, floor exp(2 r^2 /
    // w^2)) (w at PR_W, order or floor at PR_B), or a table's linear interpolation in r (its end values beyond its
    // ends).
    std::tie(lx, ly, std::ignore) = local_point(k, hx, hy, hz, sf);
    r2 = lx * lx + ly * ly;
    form = si(k, I_PROF);
    w = sf(k, PR_W);
    if (form == 1) {
        return std::exp(-2.0 * r2 / (w * w));
    }
    if (form == 2) {
        return std::exp(-2.0 * std::pow(r2 / (w * w), 0.5 * sf(k, PR_B)));
    }
    if (form == 3) {
        return smaller(1.0, sf(k, PR_B) * std::exp(smaller(2.0 * r2 / (w * w), 700.0)));
    }
    n = si(k, I_NPROF);
    r = std::sqrt(r2);
    if (r <= sa(k, 0)) {
        return sa(k, n);
    }
    for (j = 1; j < n; j += 1) {
        if (r <= sa(k, j)) {
            std::tie(r0, r1) = std::make_tuple(sa(k, j - 1), sa(k, j));
            t0 = sa(k, n + j - 1);
            return t0 + (r - r0) / (r1 - r0) * (sa(k, n + j) - t0);
        }
    }
    return sa(k, 2 * n - 1);
}

inline RayField pol_order(I k, double dx, double dy, double dz, double wx, double wy, double wz, double e0,
                          double e1, double e2, double e3, double e4, double e5, View<const double, 2> sf,
                          View<const I, 2> si) {
    double z, nx, ny, nz, c;
    // The field of a phase surface's order of direction w: weighted along and across the grooves on a blazed
    // grating
    // (_sp), then turned with the ray from its direction (for a reflecting surface, from the mirror image of it,
    // after an ideal reflection).
    z = 0.0;
    if (si(k, I_BLAZE) == 1) {
        std::tie(std::ignore, e0, e1, e2, e3, e4, e5) = s_fraction(k, dx, dy, dz, true, e0, e1, e2, e3, e4, e5, sf);
    }
    if (si(k, I_KIND) == KIND_PHASE_R) {
        std::tie(nx, ny, nz) = std::make_tuple(sf(k, R0 + 2), sf(k, R0 + 5), sf(k, R0 + 8));
        c = 2.0 * (dx * nx + dy * ny + dz * nz);
        std::tie(dx, dy, dz) = std::make_tuple(dx - c * nx, dy - c * ny, dz - c * nz);
        std::tie(e0, e1, e2, e3, e4, e5) = pol_reflect(nx, ny, nz, -1.0, z, e0, e1, e2, e3, e4, e5);
    }
    return pol_turn(dx, dy, dz, wx, wy, wz, e0, e1, e2, e3, e4, e5);
}

inline std::tuple<double, double, double, double, double, double, double>
pol_element(I k, I kind, double dx, double dy, double dz, double lam, double e0, double e1, double e2, double e3,
            double e4, double e5, View<const double, 2> sf) {
    double nz, c, s, ax, ay, az, bx, by, bz, ear, eai, ebr, ebi, leak, share, m, g;
    // A polarizer, a waveplate or a Faraday rotator met by a ray of direction d and vacuum wavelength lam (mm): the
    // share of the power it passes (before its transmittance) and the field going on (6).
    //
    // Polarizer: E' = (a . E) a + sqrt(Tmin / Tmax) (b . E) b, a its transmission axis; it passes |E'|^2.
    // Waveplate: E' = (a . E) a + exp(i G) (b . E) b, a its fast axis, G = 2 pi (order + retardance) design / lam:
    // the slow axis' field is delayed (a longer optical path, phase exp(+i k L)). Faraday rotator: E turned about
    // the ray by rotation_deg times the sign of d along the element's axis, which is the same turn in the lab
    // (about the axis, from local x toward local y) whichever way the light goes: not reciprocal.
    if (kind == KIND_FARADAY) {
        nz = dx * sf(k, R0 + 2) + dy * sf(k, R0 + 5) + dz * sf(k, R0 + 8);
        std::tie(c, s) = std::make_tuple(sf(k, POL_C), sf(k, POL_S) * (nz >= 0.0 ? 1.0 : -1.0));
        // cos E + sin (d x E): E is square to d
        return std::make_tuple(1.0, c * e0 + s * (dy * e4 - dz * e2), c * e1 + s * (dy * e5 - dz * e3),
                               c * e2 + s * (dz * e0 - dx * e4), c * e3 + s * (dz * e1 - dx * e5),
                               c * e4 + s * (dx * e2 - dy * e0), c * e5 + s * (dx * e3 - dy * e1));
    }
    std::tie(ax, ay, az, bx, by, bz) = pol_axes(k, dx, dy, dz, sf);
    std::tie(ear, eai) = e_dot(e0, e1, e2, e3, e4, e5, ax, ay, az);
    std::tie(ebr, ebi) = e_dot(e0, e1, e2, e3, e4, e5, bx, by, bz);
    if (kind == KIND_POLARIZER) {
        leak = sf(k, POL_X);
        share = ear * ear + eai * eai + leak * (ebr * ebr + ebi * ebi);
        m = std::sqrt(leak);
        return std::tuple_cat(std::make_tuple(share), e_out(ear, eai, ax, ay, az, m * ebr, m * ebi, bx, by, bz));
    }
    g = TwoPi * sf(k, POL_X) / lam;
    std::tie(c, s) = std::make_tuple(std::cos(g), std::sin(g));
    return std::tuple_cat(std::make_tuple(1.0),
                          e_out(ear, eai, ax, ay, az, c * ebr - s * ebi, c * ebi + s * ebr, bx, by, bz));
}
} // namespace physics
