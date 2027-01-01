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
} // namespace physics
