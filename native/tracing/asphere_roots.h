#pragma once
#include "tracing/aperture_bounds.h"

namespace physics {
inline std::tuple<double, bool> asphere_f(I k, double px, double py, double pz, double dx, double dy, double dz,
                                          double t, View<const double, 2> sf, View<const I, 2> si,
                                          View<const double, 2> sa) {
    double hx, hy, hz, zt, _gx, _gy, u, z;
    bool ok;
    // z(t) - sag(r(t)) along a ray, and whether r(t) lies where the base conic is defined.
    std::tie(hx, hy, hz) = std::make_tuple(px + t * dx, py + t * dy, pz + t * dz);
    if (si(k, I_TOR) == 1) {
        std::tie(zt, _gx, _gy, ok) = toroid_terms(k, hx, hy, sf, si, sa);
        return std::make_tuple(hz - zt, ok);
    }
    u = hx * hx + sf(k, WY) * hy * hy;
    std::tie(z, std::ignore) = asphere_terms(k, u, sf, si, sa);
    return std::make_tuple(hz - z, 1.0 - sf(k, K1) * sf(k, C) * sf(k, C) * u > 0.0);
}

inline double asphere_bisect(I k, double px, double py, double pz, double dx, double dy, double dz, double lo,
                             double hi, double flo, View<const double, 2> sf, View<const I, 2> si,
                             View<const double, 2> sa) {
    I iteration;
    double mid, fm;
    // The root of z(t) - sag(r(t)) in [lo, hi], whose ends' residuals differ in sign (flo at lo), by bisection.
    for (iteration = 0; iteration < ASPHERE_BISECTIONS; iteration += 1) {
        mid = 0.5 * (lo + hi);
        std::tie(fm, std::ignore) = asphere_f(k, px, py, pz, dx, dy, dz, mid, sf, si, sa);
        if ((fm <= 0.0) == (flo <= 0.0)) {
            std::tie(lo, flo) = std::make_tuple(mid, fm);
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

inline bool asphere_on(I k, double px, double py, double pz, double dx, double dy, double dz, double t,
                       View<const double, 2> sf, View<const I, 2> si, View<const double, 2> sa) {
    double f;
    bool ok;
    // Whether the ray at t lies on the surface to Newton's tolerance, where its sag is defined.
    std::tie(f, ok) = asphere_f(k, px, py, pz, dx, dy, dz, t, sf, si, sa);
    return ok && std::isfinite(t) && std::abs(f) <= NEWTON_TOL * (1.0 + std::abs(pz + t * dz - f));
}

inline double asphere_fine(I k, double px, double py, double pz, double dx, double dy, double dz, double ta,
                           double tb, View<const double, 2> sf, View<const I, 2> si, View<const double, 2> sa) {
    double h, f0, t1, f1;
    bool v0, v1;
    I i;
    // The first sampled sign change of z(t) - sag(r(t)) on (ta, tb) in ASPHERE_SAMPLES steps, bisected; inf if
    // none.
    h = (tb - ta) / double(ASPHERE_SAMPLES);
    std::tie(f0, v0) = asphere_f(k, px, py, pz, dx, dy, dz, ta, sf, si, sa);
    for (i = 1; i < ASPHERE_SAMPLES + 1; i += 1) {
        t1 = ta + double(i) * h;
        std::tie(f1, v1) = asphere_f(k, px, py, pz, dx, dy, dz, t1, sf, si, sa);
        if (v0 && v1 && f0 * f1 <= 0.0) {
            return asphere_bisect(k, px, py, pz, dx, dy, dz, t1 - h, t1, f0, sf, si, sa);
        }
        std::tie(f0, v0) = std::make_tuple(f1, v1);
    }
    return Infinity;
}

inline double asphere_bracket(I k, double px, double py, double pz, double dx, double dy, double dz, double ta,
                              double tb, View<const double, 2> sf, View<const I, 2> si, View<const double, 2> sa) {
    double kc, w, ca, cb, glo, ghi, f0, fb, lg, h, t1, f1, t0, lo, hi, t;
    bool whole, v0, vb, v1;
    I i;
    // The first root of z(t) - sag(r(t)) on the stretch (ta, tb) of the ray's path through the surface's bounding
    // sphere (from _asphere_span); inf where there is none.
    //
    // The stretch is cut into ASPHERE_SAMPLES pieces, taken in order. On a piece where _asphere_slope proves the
    // residual monotone, a sign change of its ends is its only root (bisected) and no sign change means none.
    // Otherwise the piece may hold a pair of crossings (a ray that enters and leaves a bump of the sag) or more:
    // unless the residual's bound on |slope| shows it cannot reach zero between its ends, the piece is sampled
    // ASPHERE_SAMPLES times finer for its first sign change (_asphere_fine). Assumption: two crossings closer than
    // (tb - ta) / ASPHERE_SAMPLES^2 on a piece that is not provably monotone (a ray tangent to the surface within
    // that) may be missed. The bound over the whole stretch is taken first: monotone there, the ends' signs decide,
    // and pieces are bounded on their own only where the whole stretch's bound cannot clear them. Clip to the base
    // conic's real domain before sampling. A large polynomial can make the bounding sphere so large that every
    // sample after the first is beyond the equator, hiding even a single crossing.
    kc = sf(k, K1) * sf(k, C) * sf(k, C);
    if (kc > 0.0) {
        w = si(k, I_TOR) == 1 ? 0.0 : sf(k, WY);
        // Stay just inside the open domain, at the same floor used by _asphere_terms for the square root.
        std::tie(ca, cb) = disc_span(px, w * py, dx, w * dy, std::sqrt((1 - 1e-12) / kc));
        std::tie(ta, tb) = std::make_tuple(larger(ta, ca), smaller(tb, cb));
        if (!(tb > ta)) {
            return Infinity;
        }
    }
    std::tie(glo, ghi) = asphere_slope(k, px, py, pz, dx, dy, dz, ta, tb, sf, si, sa);
    if (glo == 0.0 && ghi == 0.0) {
        return Infinity;
    }
    whole = glo > 0.0 || ghi < 0.0;
    std::tie(f0, v0) = asphere_f(k, px, py, pz, dx, dy, dz, ta, sf, si, sa);
    if (whole) {
        std::tie(fb, vb) = asphere_f(k, px, py, pz, dx, dy, dz, tb, sf, si, sa);
        if (v0 && vb && f0 * fb > 0.0) {
            return Infinity;
        }
    }
    lg = larger(std::abs(glo), std::abs(ghi));
    h = (tb - ta) / double(ASPHERE_SAMPLES);
    for (i = 1; i < ASPHERE_SAMPLES + 1; i += 1) {
        t1 = ta + double(i) * h;
        std::tie(f1, v1) = asphere_f(k, px, py, pz, dx, dy, dz, t1, sf, si, sa);
        if (v0 && v1 && !whole) {
            t0 = t1 - h;
            if (f0 * f1 <= 0.0 || !(std::abs(f0) + std::abs(f1) > lg * h)) {
                std::tie(lo, hi) = asphere_slope(k, px, py, pz, dx, dy, dz, t0, t1, sf, si, sa);
                if (!(lo > 0.0 || hi < 0.0) &&
                    !(std::abs(f0) + std::abs(f1) > larger(std::abs(lo), std::abs(hi)) * h)) {
                    // The piece may hold a pair of crossings (or more): its first sign change, sampled finer.
                    t = asphere_fine(k, px, py, pz, dx, dy, dz, t0, t1, sf, si, sa);
                    if (std::isfinite(t)) {
                        return t;
                    }
                }
            }
        }
        if (v0 && v1 && f0 * f1 <= 0.0) {
            return asphere_bisect(k, px, py, pz, dx, dy, dz, t1 - h, t1, f0, sf, si, sa);
        }
        std::tie(f0, v0) = std::make_tuple(f1, v1);
    }
    return Infinity;
}

inline double asphere_first(I k, double px, double py, double pz, double dx, double dy, double dz, double ta,
                            double tb, double t, View<const double, 2> sf, View<const I, 2> si,
                            View<const double, 2> sa) {
    double te, ca, cb, lo, hi, fa, fb, e;
    bool va, vb;
    // Newton's root t ahead of the ray, unless the ray crosses the surface earlier within the opening's cylinder
    // (_aperture_chord) on the span (ta, tb): then that first crossing. A crossing outside that cylinder is never a
    // hit (and _surface looks past one, _asphere_after). Newton's root is taken at once where _asphere_slope proves
    // the residual monotone on the chord up to t (it is then the only crossing there): an ordinary ray through a
    // lens. Otherwise _asphere_bracket looks for a crossing before it (one within 1e-6 of the stretch before t is t
    // itself).
    te = smaller(t, tb);
    std::tie(ca, cb) = aperture_chord(k, px, py, dx, dy, ta, te, sf, si, 1.0);
    if (!(cb > ca)) {
        return t;
    }
    std::tie(lo, hi) = asphere_slope(k, px, py, pz, dx, dy, dz, ca, cb, sf, si, sa);
    if (lo > 0.0 || hi < 0.0) {
        if (cb >= t) {
            return t;
        }
        std::tie(fa, va) = asphere_f(k, px, py, pz, dx, dy, dz, ca, sf, si, sa);
        std::tie(fb, vb) = asphere_f(k, px, py, pz, dx, dy, dz, cb, sf, si, sa);
        if (va && vb && fa * fb > 0.0) {
            return t;
        }
    }
    e = asphere_bracket(k, px, py, pz, dx, dy, dz, ca, cb, sf, si, sa);
    if (e < t - 1e-06 * (te - ta) && asphere_on(k, px, py, pz, dx, dy, dz, e, sf, si, sa)) {
        return e;
    }
    return t;
}

inline double asphere_after(I k, double px, double py, double pz, double dx, double dy, double dz, double t,
                            double eps, View<const double, 2> sf, View<const I, 2> si, View<const double, 2> sa) {
    double ca, cb, ta, tb, t0, e;
    // The next crossing after the root t (which lies outside the opening) on the ray's span through the bounding
    // sphere, or inf: a ray that meets the sag's continuation outside the opening first and the surface itself
    // later. Only the ray's chord through the cylinder of the aperture radius about the local z axis is searched
    // (the opening lies within it); _asphere_bracket settles one where the residual is provably monotone there from
    // its ends.
    std::tie(ca, cb) = aperture_chord(k, px, py, dx, dy, t, Infinity, sf, si, 1.0);
    if (!(cb > ca)) {
        return Infinity;
    }
    std::tie(ta, tb) = asphere_span(k, px, py, pz, dx, dy, dz, eps, sf, si, sa);
    if (!(tb > ta)) {
        return Infinity;
    }
    // Advance past the rejected root on the scale of the remaining aperture chord, not the bounding sphere.
    std::tie(t0, tb) = std::make_tuple(larger(ta, ca), smaller(tb, cb));
    t0 = larger(t0, t + 1e-06 * (tb - t0));
    if (!(tb > t0)) {
        return Infinity;
    }
    e = asphere_bracket(k, px, py, pz, dx, dy, dz, t0, tb, sf, si, sa);
    if (e > t && asphere_on(k, px, py, pz, dx, dy, dz, e, sf, si, sa)) {
        return e;
    }
    return Infinity;
}

inline double toroid_root(I k, double px, double py, double pz, double dx, double dy, double dz, double eps,
                          View<const double, 2> sf, View<const I, 2> si, View<const double, 2> sa) {
    double ta, tb, c, k1, cy, A, B, Cc, disc, t, sq, q, r, z, gx, gy, f, df, _gx, _gy, hz;
    I j, iteration, attempt;
    bool _ok, ok, converged;
    // The first hit ahead of a ray on a toroidal face (_toroid_terms), as _asphere_root finds an asphere's:
    // Newton's method from the nearer root of the quadric c x^2 + CY y^2 + c K1 z^2 - 2 z = 0 that osculates the
    // face at its vertex (exact for a sphere's profile swept at its own radius), checked to be the first crossing
    // (_asphere_first), and a bracketed search where that does not converge.
    std::tie(ta, tb) = asphere_span(k, px, py, pz, dx, dy, dz, eps, sf, si, sa);
    if (!(tb > ta)) {
        return Infinity;
    }
    std::tie(c, k1, cy) = std::make_tuple(sf(k, C), sf(k, K1), sf(k, CY));
    A = c * dx * dx + cy * dy * dy + c * k1 * dz * dz;
    B = 2.0 * (c * px * dx + cy * py * dy + c * k1 * pz * dz) - 2.0 * dz;
    Cc = c * px * px + cy * py * py + c * k1 * pz * pz - 2.0 * pz;
    disc = B * B - 4.0 * A * Cc;
    t = Infinity;
    if (disc >= 0.0) {
        sq = std::sqrt(disc);
        q = -0.5 * (B + (B >= 0.0 ? sq : -sq));
        for (j = 0; j < 2; j += 1) {
            r = j == 0 ? (std::abs(A) > 0.0 ? q / A : Infinity) : (std::abs(q) > 0.0 ? Cc / q : Infinity);
            if (std::isfinite(r) && r > eps && c * k1 * (pz + r * dz) <= (1 + 1e-06)) {
                t = smaller(t, r);
            }
        }
    }
    if (!std::isfinite(t)) {
        t = std::abs(dz) > 1e-12 ? -pz / dz : 0.0;
    }
    for (iteration = 0; iteration < 12; iteration += 1) {
        std::tie(z, gx, gy, _ok) = toroid_terms(k, px + t * dx, py + t * dy, sf, si, sa);
        f = pz + t * dz - z;
        df = dz - gx * dx - gy * dy;
        t = t - f / (std::abs(df) > 1e-12 ? df : 1.0);
    }
    for (attempt = 0; attempt < 2; attempt += 1) {
        if (attempt == 1) {
            t = asphere_bracket(k, px, py, pz, dx, dy, dz, ta, tb, sf, si, sa);
        }
        std::tie(z, _gx, _gy, ok) = toroid_terms(k, px + t * dx, py + t * dy, sf, si, sa);
        hz = pz + t * dz;
        converged = std::abs(hz - z) <= NEWTON_TOL * (1.0 + std::abs(z)) && ok;
        // As for an asphere, a root at the departure point still needs the forward search.
        if (converged && std::isfinite(t) && t > eps) {
            if (attempt == 0) {
                t = asphere_first(k, px, py, pz, dx, dy, dz, ta, tb, t, sf, si, sa);
            }
            return t;
        }
    }
    return Infinity;
}

inline double asphere_root(I k, double px, double py, double pz, double dx, double dy, double dz, double r1,
                           double r2, double eps, View<const double, 2> sf, View<const I, 2> si,
                           View<const double, 2> sa) {
    double ta, tb, c, k1, w, t, r, hz, hx, hy, z, slope, f, df;
    I j, iteration, attempt;
    bool ok, converged;
    // Newton's method on z(t) - sag(r(t)) from the base conic's hit or the vertex plane,
    // and a bracketed search where that does not converge. Newton's root ahead of the ray is checked to be the
    // first crossing on the span (_asphere_first): a sag that is not monotone can be crossed more than once, and
    // Newton may settle on a later crossing. Rays that cannot meet the surface (_asphere_span) are not solved.
    std::tie(ta, tb) = asphere_span(k, px, py, pz, dx, dy, dz, eps, sf, si, sa);
    if (!(tb > ta)) {
        return Infinity;
    }
    std::tie(c, k1, w) = std::make_tuple(sf(k, C), sf(k, K1), sf(k, WY));
    t = Infinity;
    for (j = 0; j < 2; j += 1) {
        r = j == 0 ? r1 : r2;
        ok = std::isfinite(r) && r > eps;
        hz = pz + (ok ? r : 0.0) * dz;
        if (ok && c * k1 * hz <= (1 + 1e-06)) {
            t = smaller(t, r);
        }
    }
    if (!std::isfinite(t)) {
        t = std::abs(dz) > 1e-12 ? -pz / dz : Infinity;
    }
    if (!std::isfinite(t)) {
        t = 0.0;
    }
    for (iteration = 0; iteration < 12; iteration += 1) {
        std::tie(hx, hy, hz) = std::make_tuple(px + t * dx, py + t * dy, pz + t * dz);
        std::tie(z, slope) = asphere_terms(k, hx * hx + w * hy * hy, sf, si, sa);
        f = hz - z;
        df = dz - slope * 2.0 * (hx * dx + w * hy * dy);
        const double next = t - f / (std::abs(df) > 1e-12 ? df : 1.0);
        // A fixed point will repeat. Still validate the residual and the
        // first crossing below, including the bracket fallback on failure.
        if (next == t) break;
        t = next;
    }
    for (attempt = 0; attempt < 2; attempt += 1) {
        if (attempt == 1) {
            // Newton can also converge at the departure point or behind it. Search the forward span from eps:
            // the departing ray can meet the same face again.
            t = asphere_bracket(k, px, py, pz, dx, dy, dz, ta, tb, sf, si, sa);
        }
        std::tie(hx, hy, hz) = std::make_tuple(px + t * dx, py + t * dy, pz + t * dz);
        std::tie(z, std::ignore) = asphere_terms(k, hx * hx + w * hy * hy, sf, si, sa);
        converged = std::abs(hz - z) <= NEWTON_TOL * (1.0 + std::abs(z)) &&
                    1.0 - k1 * c * c * (hx * hx + w * hy * hy) > 0.0;
        if (converged && std::isfinite(t) && t > eps) {
            if (attempt == 0) {
                t = asphere_first(k, px, py, pz, dx, dy, dz, ta, tb, t, sf, si, sa);
            }
            return t;
        }
    }
    return Infinity;
}
} // namespace physics
