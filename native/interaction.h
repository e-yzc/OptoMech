// Surface response, polarization, coatings and diffraction. Preserve the order of the reference arithmetic.
#pragma once
#include "physics.h"

namespace physics {
inline std::tuple<double, double, double> world(I k, double x, double y, double z, View<const double, 2> sf) {
    // `world = v @ R.T`.
    return std::make_tuple(x * sf(k, R0) + y * sf(k, R0 + 1) + z * sf(k, R0 + 2),
                           x * sf(k, R0 + 3) + y * sf(k, R0 + 4) + z * sf(k, R0 + 5),
                           x * sf(k, R0 + 6) + y * sf(k, R0 + 7) + z * sf(k, R0 + 8));
}

inline double direction_sign(double x) {
    // np.sign of a float: 1, -1, or x itself where it is zero or nan.
    if (x > 0.0) {
        return 1.0;
    }
    if (x < 0.0) {
        return -1.0;
    }
    return x;
}

template<typename T>
OM_RAY_INLINE T transmitted_sine_sq(double mu, T cosi) {
    return mu * mu * (1.0 - cosi * cosi);
}

// The unit normal m points into the incident medium. Normalize the result
// at the caller, where polarization and ghost calculations also need it.
template<typename T>
OM_RAY_INLINE std::tuple<T, T, T> transmit(T dx, T dy, T dz, T mx, T my, T mz, double mu, T cosi, T cost) {
    const T g = mu * cosi - cost;
    return {mu * dx + g * mx, mu * dy + g * my, mu * dz + g * mz};
}

template<typename T>
OM_RAY_INLINE T reflectance(T cosi, T cost, double mu, double coat) {
    // The power fraction a refracting surface reflects: a coating's residual reflectance where it has one (coat >=
    // 0, from the index table), else the Fresnel reflectance of unpolarized light, the mean of the s and p
    // reflectances, at incidence cosine cosi, refraction cosine cost and index ratio mu = n1 / n2. Grazing
    // incidence reflects all.
    if (coat >= 0.0) {
        return coat;
    }
    T ds = mu * cosi + cost, dp = cosi + mu * cost;
    const auto grazing = (ds <= 0.) | (dp <= 0.);
    if constexpr (std::is_same_v<T,double>) {
        if (grazing) return 1.;
    } else {
        ds = choose(grazing, 1., ds);
        dp = choose(grazing, 1., dp);
    }
    const T rs = (mu * cosi - cost) / ds, rp = (cosi - mu * cost) / dp;
    const T power = 0.5 * (rs * rs + rp * rp);
    if constexpr (std::is_same_v<T,double>) return power;
    else return choose(grazing, 1., power);
}

inline std::tuple<double, double, double> surface_phase(I k, double x, double y, View<const double, 2> sf,
                                                        View<const I, 2> si, View<const double, 2> sa) {
    I n, idx, i, j;
    double phi, gx, gy, xi, xi1, yj, yj1, a, charge, r2, slope, r;
    // A phase surface's phase (rad) and its gradient (rad / mm) at the local point (x, y): the polynomial
    // sum of sa[k, ...] x^i y^j over i + j <= N (N + 1 = I_NPHASE; for i = 0..N, j = 0..N - i), plus a vortex
    // PH_VORTEX atan2(y, x) and an axicon PH_AXICON sqrt(x^2 + y^2) (the gradient of either is that of a smooth
    // phase away from the centre; at the centre they add nothing).
    n = si(k, I_NPHASE);
    std::tie(phi, gx, gy) = std::make_tuple(0.0, 0.0, 0.0);
    idx = 0;
    std::tie(xi, xi1) = std::make_tuple(1.0, 0.0);
    for (i = 0; i < n; i += 1) {
        std::tie(yj, yj1) = std::make_tuple(1.0, 0.0);
        for (j = 0; j < n - i; j += 1) {
            a = sa(k, idx);
            idx += 1;
            phi += a * xi * yj;
            gx += a * double(i) * xi1 * yj;
            gy += a * double(j) * xi * yj1;
            yj1 = yj;
            yj = yj * y;
        }
        xi1 = xi;
        xi = xi * x;
    }
    charge = sf(k, PH_VORTEX);
    r2 = x * x + y * y;
    if (charge != 0.0 && r2 > 0.0) {
        phi += charge * std::atan2(y, x);
        gx -= charge * y / r2;
        gy += charge * x / r2;
    }
    slope = sf(k, PH_AXICON);
    if (slope != 0.0 && r2 > 0.0) {
        r = std::sqrt(r2);
        phi += slope * r;
        gx += slope * x / r;
        gy += slope * y / r;
    }
    return std::make_tuple(phi, gx, gy);
}

inline std::tuple<double, double> e_dot(double e0, double e1, double e2, double e3, double e4, double e5, double ux,
                                        double uy, double uz) {
    // u . E for a real vector u: its real and imaginary parts.
    return std::make_tuple(e0 * ux + e2 * uy + e4 * uz, e1 * ux + e3 * uy + e5 * uz);
}

inline RayField e_out(double ar, double ai, double sx, double sy, double sz, double br, double bi, double qx,
                      double qy, double qz) {
    double w, f;
    // The field a s + b q (s, q real, unit and square to each other; a, b complex) scaled to unit length by a
    // positive real factor; s where it is zero (light that carries no power: any direction across the ray will do).
    w = ar * ar + ai * ai + br * br + bi * bi;
    if (w > 0.0) {
        f = 1.0 / std::sqrt(w);
    } else {
        std::tie(ar, ai, br, bi, f) = std::make_tuple(1.0, 0.0, 0.0, 0.0, 1.0);
    }
    return std::make_tuple(f * (ar * sx + br * qx), f * (ai * sx + bi * qx), f * (ar * sy + br * qy),
                           f * (ai * sy + bi * qy), f * (ar * sz + br * qz), f * (ai * sz + bi * qz));
}

inline std::tuple<double, double, double> s_axis(double dx, double dy, double dz, double mx, double my, double mz) {
    double sx, sy, sz, nn, f;
    // The s direction of a ray d meeting a face of normal m: d x m, normalised. At normal incidence (where s and p
    // act alike, to within (sin i)^2 < 1e-12) a direction across the ray.
    std::tie(sx, sy, sz) = std::make_tuple(dy * mz - dz * my, dz * mx - dx * mz, dx * my - dy * mx);
    nn = sx * sx + sy * sy + sz * sz;
    if (nn < 1e-12) {
        if (std::abs(dx) < 0.9) {
            std::tie(sx, sy, sz) = std::make_tuple(0.0, dz, -dy);
        } else {
            std::tie(sx, sy, sz) = std::make_tuple(-dz, 0.0, dx);
        }
        nn = sx * sx + sy * sy + sz * sz;
    }
    f = 1.0 / std::sqrt(nn);
    return std::make_tuple(sx * f, sy * f, sz * f);
}

inline std::tuple<double, double, double, double> fresnel(double cosi, double cost, double mu) {
    double ds, dp;
    // The Fresnel amplitudes r_s, r_p, t_s, t_p of a bare face below the critical angle, at incidence cosine cosi,
    // refraction cosine cost and index ratio mu = n1 / n2, in the basis above (r_p = (mu cos t - cos i) / (cos i +
    // mu cos t), so r_s = r_p at normal incidence). r_s^2 and r_p^2 are those of _reflectance. Grazing incidence
    // reflects all.
    std::tie(ds, dp) = std::make_tuple(mu * cosi + cost, cosi + mu * cost);
    if (ds <= 0.0 || dp <= 0.0) {
        return std::make_tuple(-1.0, -1.0, 0.0, 0.0);
    }
    return std::make_tuple((mu * cosi - cost) / ds, (mu * cost - cosi) / dp, 2.0 * mu * cosi / ds,
                           2.0 * mu * cosi / dp);
}

inline I eff_col(I j) {
    // The index-table column of order j's efficiency (eff_column).
    return j < 2 ? NT_EFF1 + j : NT_EFFX + j - 2;
}

inline I order_path(I p, I j, I multiplier, I modulus) {
    // The path key of order j at a phase surface, p the ray's key with the surface added: p itself for the first,
    // then multiplier - 3, - 4, ... in place of a surface (a split's child takes - 1, a ghost - 2).
    if (j == 0) {
        return p;
    }
    return (p * multiplier + multiplier - 2 - j) % modulus;
}

inline std::tuple<double, double, double> film_factor(I j, I i, double t, View<const double, 2> ss) {
    double ar, ai, br, bi, u, power, x, y, norm, f;
    // Power interpolates linearly. Interpolate phase as a complex direction to avoid angle wraps.
    std::tie(ar, ai) = std::make_tuple(ss(j, i), ss(j + 1, i));
    std::tie(br, bi) = std::make_tuple(ss(j, i + 1), ss(j + 1, i + 1));
    u = 1.0 - t;
    power = u * (ar * ar + ai * ai) + t * (br * br + bi * bi);
    std::tie(x, y) = std::make_tuple(u * ar + t * br, u * ai + t * bi);
    norm = x * x + y * y;
    if (norm == 0.0) {
        return std::make_tuple(power, std::sqrt(power), 0.0);
    }
    f = std::sqrt(power / norm);
    return std::make_tuple(power, f * x, f * y);
}

inline double spectral(I k, I j, double lam, double sin2, View<const double, 2> sf, View<const I, 2> si,
                       View<const double, 2> ss) {
    I c, n, r, lo, hi, mid;
    double s, w, a, b, va, vb;
    // A coating's power fraction j (0: reflectance, 1: transmittance) for light of vacuum wavelength lam (mm)
    // meeting it at sin^2(theta) = sin2 (times the index of the medium squared): its curve (pack_spectra) at lam /
    // s, with s = sqrt(1 - sin2 / n_eff^2) / sqrt(1 - sin^2(design angle) / n_eff^2). In a layer of index n the
    // light runs at cos(theta_n) = sqrt(1 - sin2 / n^2), so each layer's phase thickness 2 pi n d cos(theta_n) /
    // lambda, which sets where the curve's edges lie, is that of the design angle at the wavelength lam / s: the
    // curve moves to shorter wavelengths as the light meets it more steeply. Linear between the samples, their end
    // values beyond them. j 2 and 3: the p light's reflectance and transmittance of a coating that treats s and p
    // apart (I_SP).
    c = j < 2 ? SPEC + 2 * j : SPEC_P + 2 * (j - 2);
    s = std::sqrt(larger(1.0 - sin2 * sf(k, c), 0.0)) / sf(k, c + 1);
    w = lam / larger(s, 1e-12);
    n = j < 2 ? si(k, I_NSPEC + j) : si(k, I_NSPEC_P + j - 2);
    r = 2 * j;
    lo = si(k, I_SPEC_OFFSET);
    hi = lo + n - 1;
    if (w <= ss(r, lo)) {
        return ss(r + 1, lo);
    }
    if (w >= ss(r, hi)) {
        return ss(r + 1, hi);
    }
    while (hi - lo > 1) {
        mid = (lo + hi) / 2;
        if (ss(r, mid) <= w) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    std::tie(a, b) = std::make_tuple(ss(r, lo), ss(r, hi));
    std::tie(va, vb) = std::make_tuple(ss(r + 1, lo), ss(r + 1, hi));
    if (b > a) {
        return va + (vb - va) * ((w - a) / (b - a));
    }
    return vb;
}

inline std::tuple<double, double, double, double> tir(double cosi, double mu, double sin2) {
    double g, a, b, den, rsr, rsi;
    // r_s and r_p of total internal reflection (sin2 = (mu sin i)^2 > 1), real and imaginary parts: both of
    // modulus 1. With cos t = i g, g = sqrt(sin2 - 1): r_s = (mu cos i - i g) / (mu cos i + i g), r_p = (i mu g -
    // cos i) / (cos i + i mu g), _fresnel's formulas continued past the critical angle (where r_s = 1, r_p = -1).
    g = std::sqrt(larger(sin2 - 1.0, 0.0));
    std::tie(a, b) = std::make_tuple(mu * cosi, g);
    den = a * a + b * b;
    std::tie(rsr, rsi) = std::make_tuple((a * a - b * b) / den, -2.0 * a * b / den);
    std::tie(a, b) = std::make_tuple(cosi, mu * g);
    den = a * a + b * b;
    return std::make_tuple(rsr, rsi, (b * b - a * a) / den, 2.0 * a * b / den);
}

inline double blaze(I k, double m, double uz, double t2, double gx, double gy, double n_med, double wl, I wi,
                    View<const double, 2> sf, View<const I, 2> si, View<const double, 3> ntab) {
    double g, h, tz, ci, delta, ng, x, v;
    // A blazed grating's share of the light in order m (before its peak and the scaling to a sum of 1): sinc^2(m -
    // delta) with delta the facet's delay over one period, in waves (see the section above). uz: the incident ray's
    // direction cosine along the normal, t2 the order's squared direction cosine in the surface, (gx, gy) the
    // phase gradient (2 pi / period across the grooves), wl the vacuum wavelength in mm.
    g = std::sqrt(gx * gx + gy * gy);
    if (g == 0.0) {
        return m == 0.0 ? 1.0 : 0.0;
    }
    h = sf(k, BL_TAN) * TwoPi / g;
    tz = std::sqrt(larger(1.0 - t2, 0.0));
    ci = std::abs(uz);
    if (si(k, I_KIND) == KIND_PHASE_R) {
        delta = n_med * h * (ci + tz) / wl;
    } else {
        ng = ntab(k, wi, NT_FACET);
        delta = h * (std::sqrt(larger(ng * ng - n_med * n_med * (1.0 - ci * ci), 0.0)) - n_med * tz) / wl;
    }
    x = Pi * (m - delta);
    if (std::abs(x) < 1e-09) {
        return 1.0;
    }
    v = std::sin(x) / x;
    return v * v;
}

inline double bragg(I k, double ux, double uy, double s, double gx, double gy, double n_med, double wl,
                    View<const double, 2> sf, View<const I, 2> si) {
    double m, tx, ty, t2, nc2, nn, a, b, x, v;
    I j;
    // An acousto-optic cell's diffracted share for this ray (see the section above): BR_ETA sinc^2(dk L / 2) for
    // its order m other than 0, 0 where that order does not propagate. (ux, uy): the incident ray's direction
    // cosines in the surface, s the direction cosine per order and unit phase gradient (as in _diffract).
    m = 0.0;
    for (j = 0; j < si(k, I_NORD); j += 1) {
        if (sf(k, PH_M + j) != 0.0) {
            m = sf(k, PH_M + j);
        }
    }
    std::tie(tx, ty) = std::make_tuple(ux + m * s * gx, uy + m * s * gy);
    t2 = tx * tx + ty * ty;
    if (t2 >= 1.0) {
        return 0.0;
    }
    std::tie(nc2, nn) = std::make_tuple(sf(k, BR_N) * sf(k, BR_N), n_med * n_med);
    a = std::sqrt(larger(nc2 - nn * t2, 0.0));
    b = std::sqrt(larger(nc2 - nn * (ux * ux + uy * uy), 0.0));
    x = Pi * (a - b) * sf(k, BR_L) / wl;
    if (std::abs(x) < 1e-09) {
        return sf(k, BR_ETA);
    }
    v = std::sin(x) / x;
    return sf(k, BR_ETA) * v * v;
}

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

#if defined(__GNUC__)
__attribute__((always_inline))
#endif
inline Interaction interact_ray(I k, double t, double px, double py, double pz, double dx, double dy, double dz,
                                double n_med, double power, double opl, I wi, I path, bool ghost, bool pol,
                                double e0, double e1, double e2, double e3, double e4, double e5, I multiplier,
                                I modulus, View<const double, 2> sf, View<const I, 2> si, View<const double, 2> sa,
                                View<const double, 3> ntab, View<const double, 2> ss) {
    I S, p, kind;
    double z, hx, hy, hz, o, lx, ly, nx, ny, nz, cos, ux, uy, uz, f, tx, ty, tz, norm, wx, wy, wz, refl, trans,
        sin2, shade, nt, n1, mu, cosi, sign, g, rx, ry, rz, refl_p, trans_p, f0, f1, f2, f3, f4, f5, g0, g1, g2, g3,
        g4, g5, rdx, rdy, rdz, share, n_before, n_after, n2, sgn, mx, my, mz, n_new, out_power, ox, oy, oz, cost,
        child_power;
    RayField ein, z6, eout, passed, reflected, echild;
    bool wrong, plate, film, tir, forward;
    Interaction out;
    // Ordinary, polarized and ghost rays share the same surface response.
    // Only split and ghost events supply a secondary ray here. Additional
    // diffraction orders are materialized separately by order().
    S = sf.shape[0];
    z = 0.0;
    ein = std::make_tuple(e0, e1, e2, e3, e4, e5);
    z6 = std::make_tuple(z, z, z, z, z, z);
    if (k < 0 || k >= S) {
        return {k < 0 ? ESCAPED : BLOCKED,
                px,
                py,
                pz,
                dx,
                dy,
                dz,
                n_med,
                power,
                opl,
                path,
                {},
                {},
                false,
                false,
                0,
                ein,
                z6};
    }
    std::tie(hx, hy, hz) = std::make_tuple(px + t * dx, py + t * dy, pz + t * dz);
    o = opl + n_med * t;
    p = (path * multiplier + k + 1) % modulus;
    kind = si(k, I_KIND);
    if (sf(k, STOP_X) != 0.0) {
        std::tie(lx, ly, std::ignore) = local_point(k, hx, hy, hz, sf);
        if (std::abs(lx) > sf(k, AP0) || std::abs(ly) > sf(k, AP1)) {
            return {RING, hx, hy, hz, dx, dy, dz, n_med, power, o, p, {}, {}, false, false, 0, ein, z6};
        }
    } else {
        if (sf(k, STOPRAD) != 0.0) {
            std::tie(lx, ly, std::ignore) = local_point(k, hx, hy, hz, sf);
            lx *= sf(k, AP_COS);
            if (std::sqrt(lx * lx + ly * ly) > sf(k, APRAD)) {
                return {RING, hx, hy, hz, dx, dy, dz, n_med, power, o, p, {}, {}, false, false, 0, ein, z6};
            }
        }
    }
    if (kind == KIND_EDGE) {
        return {EDGE_STOP, hx, hy, hz, dx, dy, dz, n_med, power, o, p, {}, {}, false, false, 0, ein, z6};
    }
    std::tie(nx, ny, nz) = normal_world(k, hx, hy, hz, sf, si, sa);
    cos = dx * nx + dy * ny + dz * nz;
    if (kind == KIND_DETECTOR || kind == KIND_MONITOR) {
        std::tie(ux, uy, uz) = local(k, dx, dy, dz, sf);
        if (kind == KIND_DETECTOR && uz < 0.0) {
            return {FROM_BEHIND, hx, hy, hz, dx, dy, dz, n_med, power, o, p, {}, {}, false, false, 0, ein, z6};
        }
        std::tie(lx, ly, std::ignore) = local_point(k, hx, hy, hz, sf);
        return {kind == KIND_DETECTOR ? DETECTED : MONITORED,
                hx,
                hy,
                hz,
                dx,
                dy,
                dz,
                n_med,
                power,
                o,
                p,
                {},
                {lx, ly, ux, uy, uz},
                false,
                false,
                0,
                ein,
                z6};
    }
    if (kind == KIND_IDEAL) {
        std::tie(lx, ly, std::ignore) = local_point(k, hx, hy, hz, sf);
        std::tie(ux, uy, uz) = local(k, dx, dy, dz, sf);
        f = sf(k, FOCAL);
        std::tie(tx, ty) = std::make_tuple(ux / std::abs(uz) - lx / f, uy / std::abs(uz) - ly / f);
        tz = direction_sign(uz);
        norm = std::sqrt(tx * tx + ty * ty + tz * tz);
        std::tie(wx, wy, wz) = world(k, tx / norm, ty / norm, tz / norm, sf);
        o = o - std::copysign(1.0, f) * (std::sqrt(f * f + (lx * lx + ly * ly)) - std::abs(f));
        eout = ein;
        if (pol) {
            eout = pol_turn(dx, dy, dz, wx, wy, wz, e0, e1, e2, e3, e4, e5);
        }
        return {CONTINUES, hx, hy, hz, wx, wy, wz, n_med, power, o, p, {}, {}, false, false, 0, eout, z6};
    }
    if (kind == KIND_ABSORBER) {
        return {ABSORBED, hx, hy, hz, dx, dy, dz, n_med, power, o, p, {}, {}, false, false, 0, ein, z6};
    }
    // Mirrors, splits and filters take their reflectance and transmittance at the ray's wavelength from the table,
    // or where it is a coating's curve that moves with the angle of incidence, from that curve at the ray's angle.
    if (kind == KIND_MIRROR || kind == KIND_SPLIT || kind == KIND_FILTER) {
        std::tie(refl, trans) = std::make_tuple(ntab(k, wi, NT_REFL), ntab(k, wi, NT_TRANS));
        if (si(k, I_NSPEC) > 0 || si(k, I_NSPEC + 1) > 0) {
            sin2 = n_med * n_med * larger(1.0 - cos * cos, 0.0);
            if (si(k, I_NSPEC) > 0) {
                refl = spectral(k, 0, ntab(k, wi, NT_WL), sin2, sf, si, ss);
            }
            if (si(k, I_NSPEC + 1) > 0) {
                trans = spectral(k, 1, ntab(k, wi, NT_WL), sin2, sf, si, ss);
            }
        }
        shade = 1.0;
        if (kind == KIND_FILTER && si(k, I_PROF) > 0) {
            shade = filter_profile(k, hx, hy, hz, sf, si, sa);
            trans = trans * shade;
        }
        // Plate coatings specify the total R and T, so Snell changes direction here without
        // applying another bare-interface loss. The reflected child stays in the incident medium.
        std::tie(tx, ty, tz, nt) = std::make_tuple(dx, dy, dz, n_med);
        wrong = false;
        plate = ntab(k, wi, 0) != ntab(k, wi, 1);
        if (plate) {
            std::tie(n1, nt) = std::make_tuple(ntab(k, wi, 0), ntab(k, wi, 1));
            if (cos < 0.0) {
                std::tie(n1, nt) = std::make_tuple(nt, n1);
            }
            wrong = std::abs(n_med - n1) > 0.0001;
            mu = n1 / nt;
            cosi = std::abs(cos);
            sin2 = mu * mu * larger(0.0, 1.0 - cosi * cosi);
            sign = cos > 0.0 ? -1.0 : 1.0;
            film = si(k, I_SP) >= 2;
            tir = sin2 > 1.0 || (film && sin2 == 1.0);
            if (!tir) {
                g = sign * (mu * cosi - std::sqrt(1.0 - sin2));
                std::tie(tx, ty, tz) = std::make_tuple(mu * dx + g * nx, mu * dy + g * ny, mu * dz + g * nz);
                norm = std::sqrt(tx * tx + ty * ty + tz * tz);
                std::tie(tx, ty, tz) = std::make_tuple(tx / norm, ty / norm, tz / norm);
            }
            if (film) {
                std::tie(trans, refl, passed, reflected) =
                    film_response(si(k, I_SPEC_OFFSET), si(k, I_SP), ntab(k, wi, NT_FILM), cos, mu, tir,
                                  dx, dy, dz, nx, ny, nz, tx, ty, tz, e0, e1, e2, e3, e4, e5, ss);
                std::tie(rx, ry, rz) =
                    std::make_tuple(dx - 2.0 * cos * nx, dy - 2.0 * cos * ny, dz - 2.0 * cos * nz);
                if (tir) {
                    return {CONTINUES, hx, hy, hz, rx,    ry,   rz, n_med,     power * refl,
                            o,         p,  {}, {}, wrong, true, 0,  reflected, z6};
                }
                return {SPLIT, hx,     hy,
                        hz,    tx,     ty,
                        tz,    nt,     power * trans,
                        o,     p,      {rx, ry, rz, power * refl, (p * multiplier + multiplier - 1) % modulus},
                        {},    wrong,  false,
                        0,     passed, reflected};
            }
            if (tir) {
                eout = ein;
                if (pol) {
                    eout = pol_tir(sign * nx, sign * ny, sign * nz, dx, dy, dz, cosi, mu, sin2, e0, e1, e2, e3, e4,
                                   e5);
                }
                return {CONTINUES,
                        hx,
                        hy,
                        hz,
                        dx - 2.0 * cos * nx,
                        dy - 2.0 * cos * ny,
                        dz - 2.0 * cos * nz,
                        n_med,
                        power,
                        o,
                        p,
                        {},
                        {},
                        wrong,
                        true,
                        0,
                        eout,
                        z6};
            }
        }
        if (si(k, I_SP) > 0) {
            std::tie(refl_p, trans_p) = std::make_tuple(ntab(k, wi, NT_REFL_P), ntab(k, wi, NT_TRANS_P));
            if (si(k, I_NSPEC_P) > 0 || si(k, I_NSPEC_P + 1) > 0) {
                sin2 = n_med * n_med * larger(1.0 - cos * cos, 0.0);
                if (si(k, I_NSPEC_P) > 0) {
                    refl_p = spectral(k, 2, ntab(k, wi, NT_WL), sin2, sf, si, ss);
                }
                if (si(k, I_NSPEC_P + 1) > 0) {
                    trans_p = spectral(k, 3, ntab(k, wi, NT_WL), sin2, sf, si, ss);
                }
            }
            if (kind == KIND_FILTER && si(k, I_PROF) > 0) {
                trans_p = trans_p * shade;
            }
            if (pol) {
                std::tie(trans, refl, f0, f1, f2, f3, f4, f5, g0, g1, g2, g3, g4, g5) = pol_coating(
                    k, kind, dx, dy, dz, nx, ny, nz, refl, trans, refl_p, trans_p, e0, e1, e2, e3, e4, e5, sf);
                std::tie(rdx, rdy, rdz) =
                    std::make_tuple(dx - 2.0 * cos * nx, dy - 2.0 * cos * ny, dz - 2.0 * cos * nz);
                if (kind == KIND_MIRROR) {
                    return {CONTINUES,
                            hx,
                            hy,
                            hz,
                            rdx,
                            rdy,
                            rdz,
                            n_med,
                            power * refl,
                            o,
                            p,
                            {},
                            {},
                            wrong,
                            false,
                            0,
                            std::make_tuple(g0, g1, g2, g3, g4, g5),
                            z6};
                }
                if (plate) {
                    std::tie(f0, f1, f2, f3, f4, f5) = pol_turn(dx, dy, dz, tx, ty, tz, f0, f1, f2, f3, f4, f5);
                }
                if (kind == KIND_SPLIT) {
                    return {SPLIT,
                            hx,
                            hy,
                            hz,
                            tx,
                            ty,
                            tz,
                            nt,
                            power * trans,
                            o,
                            p,
                            {rdx, rdy, rdz, power * refl, (p * multiplier + multiplier - 1) % modulus},
                            {},
                            wrong,
                            false,
                            0,
                            std::make_tuple(f0, f1, f2, f3, f4, f5),
                            std::make_tuple(g0, g1, g2, g3, g4, g5)};
                }
                return {CONTINUES,
                        hx,
                        hy,
                        hz,
                        tx,
                        ty,
                        tz,
                        nt,
                        power * trans,
                        o,
                        p,
                        {},
                        {},
                        wrong,
                        false,
                        0,
                        std::make_tuple(f0, f1, f2, f3, f4, f5),
                        z6};
            }
            // a ray of no field (unpolarized light): the mean of s and p
            std::tie(refl, trans) = std::make_tuple(0.5 * (refl + refl_p), 0.5 * (trans + trans_p));
        }
        if (kind == KIND_MIRROR) {
            eout = ein;
            if (pol) {
                eout = pol_reflect(nx, ny, nz, -1.0, z, e0, e1, e2, e3, e4, e5);
            }
            return {CONTINUES,
                    hx,
                    hy,
                    hz,
                    dx - 2.0 * cos * nx,
                    dy - 2.0 * cos * ny,
                    dz - 2.0 * cos * nz,
                    n_med,
                    power * refl,
                    o,
                    p,
                    {},
                    {},
                    wrong,
                    false,
                    0,
                    eout,
                    z6};
        }
        if (plate && pol) {
            ein = pol_turn(dx, dy, dz, tx, ty, tz, e0, e1, e2, e3, e4, e5);
        }
        if (kind == KIND_SPLIT) {
            echild = z6;
            if (pol) {
                echild = pol_reflect(nx, ny, nz, sf(k, POL_C), sf(k, POL_S), e0, e1, e2, e3, e4, e5);
            }
            return {SPLIT,
                    hx,
                    hy,
                    hz,
                    tx,
                    ty,
                    tz,
                    nt,
                    power * trans,
                    o,
                    p,
                    {dx - 2.0 * cos * nx, dy - 2.0 * cos * ny, dz - 2.0 * cos * nz, power * refl,
                     (p * multiplier + multiplier - 1) % modulus},
                    {},
                    wrong,
                    false,
                    0,
                    ein,
                    echild};
        }
        // a filter passes its transmittance on; the rest is absorbed
        return {CONTINUES, hx, hy, hz, tx, ty, tz, nt, power * trans, o, p, {}, {}, wrong, false, 0, ein, z6};
    }
    // Polarization elements: only in a polarized scene (scene.Scene.polarized), whose rays all carry a field.
    // Without one (a ray of no field), they act as on unpolarized light: a polarizer passes Tmax (1 + Tmin / Tmax)
    // / 2, a waveplate everything, a polarizing beamsplitter the unpolarized shares of the index table.
    if (kind == KIND_POLARIZER || kind == KIND_WAVEPLATE || kind == KIND_FARADAY) {
        trans = ntab(k, wi, NT_TRANS);
        eout = ein;
        if (pol) {
            std::tie(share, f0, f1, f2, f3, f4, f5) =
                pol_element(k, kind, dx, dy, dz, ntab(k, wi, NT_WL), e0, e1, e2, e3, e4, e5, sf);
            trans = trans * share;
            eout = std::make_tuple(f0, f1, f2, f3, f4, f5);
        } else {
            if (kind == KIND_POLARIZER) {
                trans = trans * 0.5 * (1.0 + sf(k, POL_X));
            }
        }
        return {CONTINUES, hx, hy, hz, dx, dy, dz, n_med, power * trans, o, p, {}, {}, false, false, 0, eout, z6};
    }
    if (kind == KIND_PBS) {
        std::tie(trans, refl) = std::make_tuple(ntab(k, wi, NT_TRANS), ntab(k, wi, NT_REFL));
        std::tie(eout, echild) = std::make_tuple(ein, z6);
        if (pol) {
            std::tie(trans, refl, f0, f1, f2, f3, f4, f5, g0, g1, g2, g3, g4, g5) =
                pol_pbs(k, dx, dy, dz, nx, ny, nz, e0, e1, e2, e3, e4, e5, sf);
            std::tie(eout, echild) =
                std::make_tuple(std::make_tuple(f0, f1, f2, f3, f4, f5), std::make_tuple(g0, g1, g2, g3, g4, g5));
        }
        return {SPLIT,
                hx,
                hy,
                hz,
                dx,
                dy,
                dz,
                n_med,
                power * trans,
                o,
                p,
                {dx - 2.0 * cos * nx, dy - 2.0 * cos * ny, dz - 2.0 * cos * nz, power * refl,
                 (p * multiplier + multiplier - 1) % modulus},
                {},
                false,
                false,
                0,
                eout,
                echild};
    }
    if (kind == KIND_PHASE || kind == KIND_PHASE_R) {
        out = diffract(k, hx, hy, hz, dx, dy, dz, n_med, power, o, p, wi, multiplier, modulus, pol, e0, e1, e2, e3,
                       e4, e5, sf, si, sa, ntab);
        eout = ein;
        if (pol) {
            eout = pol_order(k, dx, dy, dz, out.dx, out.dy, out.dz, e0, e1, e2, e3, e4, e5, sf, si);
        }
        out.field = eout;
        return out;
    }
    // refract
    std::tie(n_before, n_after) = std::make_tuple(ntab(k, wi, 0), ntab(k, wi, 1));
    forward = cos > 0.0;
    n1 = forward ? n_before : n_after;
    n2 = forward ? n_after : n_before;
    wrong = std::abs(n_med - n1) > 0.0001;
    sgn = forward ? -1.0 : 1.0;
    std::tie(mx, my, mz) = std::make_tuple(sgn * nx, sgn * ny, sgn * nz);
    cosi = std::abs(cos);
    mu = n1 / n2;
    sin2 = transmitted_sine_sq(mu, cosi);
    n_new = n_med;
    tir = sin2 > 1.0;
    out_power = power;
    eout = ein;
    if (tir) {
        std::tie(ox, oy, oz) = std::make_tuple(dx + 2.0 * cosi * mx, dy + 2.0 * cosi * my, dz + 2.0 * cosi * mz);
        if (pol) {
            eout = pol_tir(mx, my, mz, dx, dy, dz, cosi, mu, sin2, e0, e1, e2, e3, e4, e5);
        }
    } else {
        cost = std::sqrt(larger(1.0 - sin2, 0.0));
        std::tie(ox, oy, oz) = transmit(dx, dy, dz, mx, my, mz, mu, cosi, cost);
        n_new = n2;
        echild = z6;
        if (pol) {
            norm = std::sqrt(ox * ox + oy * oy + oz * oz);
            std::tie(out_power, child_power, f0, f1, f2, f3, f4, f5, g0, g1, g2, g3, g4, g5) =
                pol_refract(mx, my, mz, dx, dy, dz, ox / norm, oy / norm, oz / norm, cosi, cost, mu, ntab(k, wi, 2),
                            ghost, power, e0, e1, e2, e3, e4, e5);
            std::tie(eout, echild) =
                std::make_tuple(std::make_tuple(f0, f1, f2, f3, f4, f5), std::make_tuple(g0, g1, g2, g3, g4, g5));
        } else {
            refl = reflectance(cosi, cost, mu, ntab(k, wi, 2));
            out_power = power * (1.0 - refl);
            child_power = power * refl;
        }
        if (ghost && child_power > 0.0) {
            norm = std::sqrt(ox * ox + oy * oy + oz * oz);
            return {GHOST,
                    hx,
                    hy,
                    hz,
                    ox / norm,
                    oy / norm,
                    oz / norm,
                    n_new,
                    out_power,
                    o,
                    p,
                    {dx + 2.0 * cosi * mx, dy + 2.0 * cosi * my, dz + 2.0 * cosi * mz, child_power,
                     (p * multiplier + multiplier - 2) % modulus},
                    {},
                    wrong,
                    tir,
                    0,
                    eout,
                    echild};
        }
    }
    norm = std::sqrt(ox * ox + oy * oy + oz * oz);
    return {CONTINUES, hx, hy, hz, ox / norm, oy / norm, oz / norm, n_new, out_power,
            o,         p,  {}, {}, wrong,     tir,       0,         eout,  z6};
}

} // namespace physics
