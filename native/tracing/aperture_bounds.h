#pragma once
#include "core/physics.h"

namespace physics {
inline bool touches(double cx, double cy, double cz, double r2, double px, double py, double pz, double dx,
                    double dy, double dz, double tmax) {
    double vx, vy, vz, t, ex, ey, ez;
    // Whether the ray segment from t = 0 to tmax (direction of unit length) comes within the sphere.
    std::tie(vx, vy, vz) = std::make_tuple(cx - px, cy - py, cz - pz);
    t = vx * dx + vy * dy + vz * dz;
    if (t < 0.0) {
        t = 0.0;
    } else {
        if (t > tmax) {
            t = tmax;
        }
    }
    std::tie(ex, ey, ez) = std::make_tuple(vx - t * dx, vy - t * dy, vz - t * dz);
    return ex * ex + ey * ey + ez * ez <= r2;
}

inline bool inside_aperture(I k, double x, double y, double scale, View<const double, 2> sf, View<const I, 2> si,
                            View<const double, 3> sp) {
    I shape, m, e;
    double r2, x1, y1, x2, y2;
    bool out, inside;
    // Whether a local point lies in the opening grown by `scale` (an annulus' hole stays its size).
    shape = si(k, I_SHAPE);
    if (shape == 0) {
        return std::abs(x) <= scale * sf(k, AP0) && std::abs(y) <= scale * sf(k, AP1);
    }
    if (shape == 1) {
        return square((x / (scale * sf(k, AP0)))) + square((y / (scale * sf(k, AP1)))) <= 1.0;
    }
    if (shape == 2 || shape == 3) {
        r2 = x * x + y * y;
        out = r2 <= square((scale * sf(k, AP1)));
        if (shape == 3) {
            return out && r2 >= square(sf(k, AP0));
        }
        return out;
    }
    std::tie(x, y) = std::make_tuple(x / scale, y / scale);
    inside = false;
    m = si(k, I_NPOLY);
    for (e = 0; e < m; e += 1) {
        std::tie(x1, y1) = std::make_tuple(sp(k, e, 0), sp(k, e, 1));
        std::tie(x2, y2) = std::make_tuple(sp(k, (e + 1) % m, 0), sp(k, (e + 1) % m, 1));
        if (y1 == y2) {
            continue;
        }
        if ((y1 > y) != (y2 > y) && x < (x2 - x1) * (y - y1) / (y2 - y1) + x1) {
            inside = !inside;
        }
    }
    return inside;
}

inline std::tuple<double, double, double> body_local(I j, double vx, double vy, double vz,
                                                     View<const double, 2> bf) {
    I a;
    // A world vector in the frame of body j.
    a = B_AX;
    return std::make_tuple(bf(j, a) * vx + bf(j, a + 1) * vy + bf(j, a + 2) * vz,
                           bf(j, a + 3) * vx + bf(j, a + 4) * vy + bf(j, a + 5) * vz,
                           bf(j, a + 6) * vx + bf(j, a + 7) * vy + bf(j, a + 8) * vz);
}

inline std::tuple<double, double> disc_span(double pu, double pv, double du, double dv, double radius) {
    double A, B, Cc, disc, sq, A_;
    bool moving;
    // Interval of t inside an infinite cylinder of this radius about the w axis.
    A = du * du + dv * dv;
    B = 2.0 * (pu * du + pv * dv);
    Cc = pu * pu + pv * pv - radius * radius;
    moving = A > 1e-18;
    disc = B * B - 4.0 * A * Cc;
    sq = std::sqrt(larger(disc, 0.0));
    A_ = moving ? A : 1.0;
    if (moving && disc > 0.0) {
        return std::make_tuple((-B - sq) / (2.0 * A_), (-B + sq) / (2.0 * A_));
    }
    if (!moving && Cc <= 0.0) {
        return std::make_tuple(-Infinity, Infinity);
    }
    return std::make_tuple(Infinity, -Infinity);
}

inline double sag_reach(I k, double r2, View<const double, 2> sf, View<const I, 2> si, View<const double, 2> sa) {
    double c, k1, z, p, cy, kap;
    I i;
    // _sag_bound at distance sqrt(r2) from the axis: an upper bound on |sag| of the hittable surface within it.
    std::tie(c, k1) = std::make_tuple(sf(k, C), sf(k, K1));
    if (c == 0.0) {
        z = 0.0;
    } else {
        if (1.0 - k1 * c * c * r2 > 0.0) {
            z = std::abs(c) * r2 / (1.0 + std::sqrt(1.0 - k1 * c * c * r2));
        } else {
            z = (1 + 1e-06) / (std::abs(c) * k1);
        }
    }
    if (const double a2 = quadratic_sag(k, sf)) z += std::abs(a2) * r2;
    p = r2 * r2;
    for (i = 0; i < si(k, I_NASPH); i += 1) {
        z += std::abs(sa(k, i)) * p;
        p *= r2;
    }
    if (si(k, I_TOR) == 1 && r2 > 0.0) {
        // A toroid adds its sweep's circle at y (_toroid_terms): |kap| y^2 / (1 + s), at most the profile's bound
        // makes |kap| and never more than r (a circle's near half within r of its axis).
        cy = std::abs(sf(k, CY));
        kap = cy * z < 1.0 ? cy / (1.0 - cy * z) : Infinity;
        kap = smaller(kap, 1.0 / std::sqrt(r2));
        z += kap * r2 / (1.0 + std::sqrt(larger(1.0 - kap * kap * r2, 0.0)));
    }
    return z * (1 + 1e-06) + 1e-06;
}

template<class Term>
inline std::tuple<double, double, double, double, bool> profile_range(double ulo, double uhi, double c,
                                                                      double k1, I count, const Term& term,
                                                                      double min_q=1e-12) {
    double kc, qa, qb, ra, rb, za, zb, ga, gb, zlo, zhi, glo, ghi, pa, pb, a;
    I i;
    // Bounds (zlo, zhi, glo, ghi, ok) on the sag and on d(sag)/du of _asphere_terms for u in [ulo, uhi], 0 <= ulo.
    // Each of its terms (the conic's c u / (1 + root), its slope c / (2 root), a_i u^(i + 2), (i + 2) a_i u^(i +
    // 1)) is monotone in u >= 0, so each takes its extremes at the ends and their sums bound the whole; ok is False
    // where the base conic is not defined (or clamped) somewhere on it.
    kc = k1 * c * c;
    std::tie(qa, qb) = std::make_tuple(1.0 - kc * ulo, 1.0 - kc * uhi);
    if (!(smaller(qa, qb) > min_q)) {
        return std::make_tuple(0.0, 0.0, 0.0, 0.0, false);
    }
    std::tie(ra, rb) = std::make_tuple(std::sqrt(qa), std::sqrt(qb));
    std::tie(za, zb) = std::make_tuple(c * ulo / (1.0 + ra), c * uhi / (1.0 + rb));
    std::tie(ga, gb) = std::make_tuple(c / (2.0 * ra), c / (2.0 * rb));
    std::tie(zlo, zhi, glo, ghi) =
        std::make_tuple(smaller(za, zb), larger(za, zb), smaller(ga, gb), larger(ga, gb));
    std::tie(pa, pb) = std::make_tuple(ulo, uhi);
    for (i = 0; i < count; i += 1) {
        a = term(i);
        std::tie(ga, gb) = std::make_tuple(double(i + 2) * a * pa, double(i + 2) * a * pb);
        std::tie(glo, ghi) = std::make_tuple(glo + smaller(ga, gb), ghi + larger(ga, gb));
        std::tie(pa, pb) = std::make_tuple(pa * ulo, pb * uhi);
        std::tie(za, zb) = std::make_tuple(a * pa, a * pb);
        std::tie(zlo, zhi) = std::make_tuple(zlo + smaller(za, zb), zhi + larger(za, zb));
    }
    return std::make_tuple(zlo, zhi, glo, ghi, true);
}

inline std::tuple<double, double, double, double, bool> profile_range(I k, double ulo, double uhi,
                                                                      View<const double, 2> sf, View<const I, 2> si,
                                                                      View<const double, 2> sa) {
    auto [lo,hi,glo,ghi,valid]=profile_range(ulo,uhi,sf(k,C),sf(k,K1),si(k,I_NASPH),[&](I i){return sa(k,i);});
    const double a2=quadratic_sag(k,sf);
    return {lo+smaller(a2*ulo,a2*uhi),hi+larger(a2*ulo,a2*uhi),glo+a2,ghi+a2,valid};
}

inline std::tuple<double, double> aperture_chord(I k, double px, double py, double dx, double dy, double t0,
                                                 double t1, View<const double, 2> sf, View<const I, 2> si, double scale) {
    double ra, a, b, cc, disc, sq;
    // The part (t0, t1) of a stretch of the ray within the cylinder about the local z axis that holds the opening
    // (its aperture or stop radius; a tilted back's ellipse reaches APRAD / AP_COS), or an empty one (t1 <= t0).
    ra = larger(sf(k, APRAD), sf(k, STOPRAD)) * (1 + 1e-09) * scale;
    if (si(k, I_SHAPE) < 0 && sf(k, AP_COS) > 0.0) {
        ra = ra / sf(k, AP_COS);
    }
    a = dx * dx + dy * dy;
    b = px * dx + py * dy;
    cc = px * px + py * py - ra * ra;
    if (a > 0.0) {
        disc = b * b - a * cc;
        if (!(disc > 0.0)) {
            return std::make_tuple(t0, t0);
        }
        sq = std::sqrt(disc);
        return std::make_tuple(larger(t0, (-b - sq) / a), smaller(t1, (-b + sq) / a));
    }
    if (cc > 0.0) {
        return std::make_tuple(t0, t0);
    }
    return std::make_tuple(t0, t1);
}

inline std::tuple<double, double> span(double p, double d, double half) {
    double inv, t1, t2;
    // Interval of t for which |p + t d| <= half.
    if (std::abs(d) > 1e-12) {
        inv = 1.0 / d;
        std::tie(t1, t2) = std::make_tuple((-half - p) * inv, (half - p) * inv);
        return std::make_tuple(smaller(t1, t2), larger(t1, t2));
    }
    if (std::abs(p) <= half) {
        return std::make_tuple(-Infinity, Infinity);
    }
    return std::make_tuple(Infinity, -Infinity);
}

inline std::tuple<double, double> convex_span(double px, double py, double pz, double dx, double dy, double dz,
                                              View<const double, 1> row, I first, I count) {
    double enter, leave, nx, ny, nz, offset, slope, slack;
    I i;
    // The interval inside every half space n · (p + t d) <= offset, with p relative to the body centre.
    std::tie(enter, leave) = std::make_tuple(-Infinity, Infinity);
    for (i = first; i < first + 4 * count; i += 4) {
        std::tie(nx, ny, nz, offset) = std::make_tuple(row(i), row(i + 1), row(i + 2), row(i + 3));
        slope = nx * dx + ny * dy + nz * dz;
        slack = offset - (nx * px + ny * py + nz * pz);
        if (slope > 0.0) {
            leave = smaller(leave, slack / slope);
        } else {
            if (slope < 0.0) {
                enter = larger(enter, slack / slope);
            } else {
                if (slack < 0.0) {
                    return std::make_tuple(Infinity, -Infinity);
                }
            }
        }
        if (leave < enter) {
            return std::make_tuple(Infinity, -Infinity);
        }
    }
    return std::make_tuple(enter, leave);
}

inline std::tuple<double, double> slab(double lo, double hi, double p, double d, double inv, double tn, double tf) {
    double t1, t2;
    // (tn, tf) narrowed to where p + t d lies in [lo, hi] (inv = 1 / d); empty (tn > tf) where it never does.
    if (d == 0.0) {
        if (p < lo || p > hi) {
            return std::make_tuple(1.0, 0.0);
        }
        return std::make_tuple(tn, tf);
    }
    std::tie(t1, t2) = std::make_tuple((lo - p) * inv, (hi - p) * inv);
    if (t1 > t2) {
        std::tie(t1, t2) = std::make_tuple(t2, t1);
    }
    return std::make_tuple(larger(tn, t1), smaller(tf, t2));
}

inline std::tuple<double, double> asphere_span(I k, double px, double py, double pz, double dx, double dy,
                                               double dz, double eps, View<const double, 2> sf, View<const I, 2> si,
                                               View<const double, 2> sa) {
    double b, cc, disc, sq, ta, tb, za, zb, ra2, rb2, bound, margin;
    // The stretch (ta, tb) of the ray beyond eps where it can meet the asphere, or (inf, -inf).
    //
    // A hit or near miss lies within both the bounding sphere and twice the aperture radius. An extrapolated
    // high-order sag can inflate the sphere so much that the bracket steps over the entire optic. On the chord
    // there |sag| <= _sag_reach(r) for the largest r on that stretch (r^2 is convex in t, so it is largest at an
    // end). Where z stays above that bound, or below minus it, along the whole stretch, the ray cannot meet the
    // surface: neither Newton's method nor the bracket is run for it. Exact: it only saves work. (On a cylinder the
    // sag is taken at x^2 <= r^2, so the bound holds there too.)
    b = px * dx + py * dy + pz * dz;
    cc = px * px + py * py + pz * pz - sf(k, BR2);
    disc = b * b - cc;
    if (disc <= 0.0) {
        return std::make_tuple(Infinity, -Infinity);
    }
    sq = std::sqrt(disc);
    std::tie(ta, tb) = std::make_tuple(larger(-b - sq, eps), -b + sq);
    std::tie(ta, tb) = aperture_chord(k, px, py, dx, dy, ta, tb, sf, si, 2.0);
    if (!(tb > ta)) {
        return std::make_tuple(Infinity, -Infinity);
    }
    std::tie(za, zb) = std::make_tuple(pz + ta * dz, pz + tb * dz);
    ra2 = square((px + ta * dx)) + square((py + ta * dy));
    rb2 = square((px + tb * dx)) + square((py + tb * dy));
    bound = sag_reach(k, larger(ra2, rb2), sf, si, sa);
    margin = 10.0 * std::abs(eps) * (1.0 + bound);
    if (smaller(za, zb) > bound + margin || larger(za, zb) < -bound - margin) {
        return std::make_tuple(Infinity, -Infinity);
    }
    return std::make_tuple(ta, tb);
}

inline std::tuple<double, double> asphere_slope(I k, double px, double py, double pz, double dx, double dy,
                                                double dz, double t0, double t1, View<const double, 2> sf,
                                                View<const I, 2> si, View<const double, 2> sa) {
    double x0, y0, x1, y1, xm, ym, xl, zlo, zhi, glo, ghi, cy, den, kap, q, g, lo, hi, w, u0, u1, v0, v1, ulo, ts,
        xs, ys, _zlo, _zhi, vlo, vhi, plo, phi, p1, p2, p3, p4;
    bool ok;
    // Bounds (lo, hi) on d/dt of _asphere_f's z(t) - sag(r(t)) for t in [t0, t1], by interval arithmetic: where
    // they share a sign the residual is strictly monotone there, so it crosses zero at most once. (-inf, inf) where
    // the sag is not defined on all of it. An asphere's slope is dz - sag'(u) du/dt with u = x^2 + WY y^2 (convex
    // in t, du/dt linear); a toroid's dz - gx dx - gy dy, bounded through _toroid_terms' formulas at the extremes
    // of |x|, |y|.
    std::tie(x0, y0) = std::make_tuple(px + t0 * dx, py + t0 * dy);
    std::tie(x1, y1) = std::make_tuple(px + t1 * dx, py + t1 * dy);
    if (si(k, I_TOR) == 1) {
        std::tie(xm, ym) = std::make_tuple(larger(std::abs(x0), std::abs(x1)), larger(std::abs(y0), std::abs(y1)));
        xl = x0 * x1 > 0.0 ? smaller(std::abs(x0), std::abs(x1)) : 0.0;
        std::tie(zlo, zhi, glo, ghi, ok) = profile_range(k, xl * xl, xm * xm, sf, si, sa);
        cy = sf(k, CY);
        den = 1.0 - larger(cy * zlo, cy * zhi);
        if (!ok || !(den > 0.0)) {
            return std::make_tuple(-Infinity, Infinity);
        }
        kap = std::abs(cy) / den;
        q = 1.0 - kap * kap * ym * ym;
        if (!(q > 1e-12)) {
            return std::make_tuple(-Infinity, Infinity);
        }
        g = (2.0 * xm * larger(std::abs(glo), std::abs(ghi)) * std::abs(dx) + kap * ym * std::abs(dy)) /
            std::sqrt(q);
        std::tie(lo, hi) = std::make_tuple(dz - g, dz + g);
    } else {
        w = sf(k, WY);
        std::tie(u0, u1) = std::make_tuple(x0 * x0 + w * y0 * y0, x1 * x1 + w * y1 * y1);
        std::tie(v0, v1) = std::make_tuple(2.0 * (x0 * dx + w * y0 * dy), 2.0 * (x1 * dx + w * y1 * dy));
        ulo = smaller(u0, u1);
        if (v0 * v1 < 0.0) {
            ts = -(px * dx + w * py * dy) / (dx * dx + w * dy * dy);
            std::tie(xs, ys) = std::make_tuple(px + ts * dx, py + ts * dy);
            ulo = smaller(ulo, xs * xs + w * ys * ys);
        }
        std::tie(_zlo, _zhi, glo, ghi, ok) = profile_range(k, larger(ulo, 0.0), larger(u0, u1), sf, si, sa);
        if (!ok) {
            return std::make_tuple(-Infinity, Infinity);
        }
        std::tie(vlo, vhi) = std::make_tuple(smaller(v0, v1), larger(v0, v1));
        if (vlo == 0.0 && vhi == 0.0) {
            std::tie(plo, phi) = std::make_tuple(0.0, 0.0);
        } else {
            std::tie(p1, p2, p3, p4) = std::make_tuple(glo * vlo, glo * vhi, ghi * vlo, ghi * vhi);
            std::tie(plo, phi) =
                std::make_tuple(smaller(smaller(p1, p2), smaller(p3, p4)), larger(larger(p1, p2), larger(p3, p4)));
        }
        std::tie(lo, hi) = std::make_tuple(dz - phi, dz - plo);
    }
    if (!(lo <= hi)) {
        return std::make_tuple(-Infinity, Infinity);
    }
    return std::make_tuple(lo, hi);
}

inline double body_hit(I j, double px, double py, double pz, double dx, double dy, double dz, double eps,
                       View<const double, 2> bf) {
    double rx, ry, rz, enter, leave, start, x, y, z, ux, uy, uz, lo_z, hi_z, lo_r, hi_r, lo_x, hi_x, lo_y, hi_y,
        bore, free_lo, free_hi, end, t_end, tol, stop;
    // Distance at which a hardware body stops the ray, inf where it does not.
    std::tie(rx, ry, rz) = std::make_tuple(px - bf(j, B_C), py - bf(j, B_C + 1), pz - bf(j, B_C + 2));
    if (bf.shape[1] > NB && bf(j, NB) > 0.0) {
        std::tie(enter, leave) = convex_span(rx, ry, rz, dx, dy, dz, bf.row(j), NB + 1, I(bf(j, NB)));
        start = larger(enter, 0.0);
        return leave > start && leave > eps ? larger(start, eps) : Infinity;
    }
    std::tie(x, y, z) = body_local(j, rx, ry, rz, bf);
    std::tie(ux, uy, uz) = body_local(j, dx, dy, dz, bf);
    std::tie(lo_z, hi_z) = span(z, uz, bf(j, B_H + 2));
    if (bf(j, B_ROUND) == 2.0) {  // cylindrical cell, local x along the bore
        std::tie(lo_x, hi_x) = span(x, ux, bf(j, B_H));
        std::tie(lo_r, hi_r) = disc_span(y, z, uy, uz, bf(j, B_H+1));
        std::tie(enter, leave) = std::make_tuple(larger(lo_r, lo_x), smaller(hi_r, hi_x));
    } else if (bf(j, B_ROUND) != 0.0) {
        std::tie(lo_r, hi_r) = disc_span(x, y, ux, uy, bf(j, B_H));
        std::tie(enter, leave) = std::make_tuple(larger(lo_r, lo_z), smaller(hi_r, hi_z));
    } else {
        std::tie(lo_x, hi_x) = span(x, ux, bf(j, B_H));
        std::tie(lo_y, hi_y) = span(y, uy, bf(j, B_H + 1));
        std::tie(enter, leave) =
            std::make_tuple(larger(larger(lo_x, lo_y), lo_z), smaller(smaller(hi_x, hi_y), hi_z));
    }
    start = larger(enter, 0.0);
    if (!(leave > start && leave > eps)) {
        return Infinity;
    }
    bore = bf(j, B_BORE);
    if (bore <= 0.0) {
        return larger(start, eps);
    }
    std::tie(free_lo, free_hi) = disc_span(y, z - bf(j, B_BOREZ), uy, uz, bore);
    end = bf(j, B_BOREEND);
    if (!std::isnan(end)) {
        t_end = (end - x) / (std::abs(ux) > 1e-12 ? ux : 1.0);
        if (ux > 1e-12) {
            free_hi = smaller(free_hi, t_end);
        }
        if (ux < -1e-12) {
            free_lo = larger(free_lo, t_end);
        }
        if (std::abs(ux) <= 1e-12 && x >= end) {
            std::tie(free_lo, free_hi) = std::make_tuple(Infinity, -Infinity);
        }
    }
    tol = 10.0 * eps;
    if (start >= free_lo - tol && start <= free_hi) {
        stop = free_hi < leave - tol ? free_hi : Infinity;
    } else {
        stop = start;
    }
    return larger(stop, eps);
}

inline double edge(I k, double px, double py, double pz, double dx, double dy, double dz, double eps,
                   View<const double, 2> sf, View<const I, 2> si) {
    double lx, ly, lz, ux, uy, uz, best, p, u, q, v, half, other, side, t, ts, z, lo, hi, low, high, delta;
    I j;
    bool on_x, ok;
    // Distance to a lens edge: the cylinder of the lens radius between its rims, or for a rectangular lens
    // (rectangle shape: half sizes AP0, AP1) the four flat sides of its outline between them.
    std::tie(lx, ly, lz) = local_point(k, px, py, pz, sf);
    std::tie(ux, uy, uz) = local(k, dx, dy, dz, sf);
    best = Infinity;
    if (si(k, I_SHAPE) == 0) {
        for (j = 0; j < 4; j += 1) {
            on_x = j < 2;
            std::tie(p, u) = on_x ? std::make_tuple(lx, ux) : std::make_tuple(ly, uy);
            std::tie(q, v) = on_x ? std::make_tuple(ly, uy) : std::make_tuple(lx, ux);
            std::tie(half, other) =
                on_x ? std::make_tuple(sf(k, AP0), sf(k, AP1)) : std::make_tuple(sf(k, AP1), sf(k, AP0));
            side = j % 2 == 0 ? half : -half;
            ok = std::abs(u) > 1e-12;
            t = (side - p) / (ok ? u : 1.0);
            ok = ok && t > eps;
            ts = ok ? t : 0.0;
            z = lz + ts * uz;
            if (ok && std::abs(q + ts * v) <= other && sf(k, EDGE0) <= z && z <= sf(k, EDGE1)) {
                best = smaller(best, t);
            }
        }
        return best;
    }
    std::tie(lo, hi) = disc_span(lx, ly, ux, uy, sf(k, APRAD));
    for (j = 0; j < 2; j += 1) {
        t = j == 0 ? lo : hi;
        ok = std::isfinite(t) && t > eps;
        z = lz + (ok ? t : 0.0) * uz;
        if (!ok) {
            continue;
        }
        std::tie(low, high) = std::make_tuple(sf(k, EDGE0), sf(k, EDGE1));
        if (sf(k, EDGE_X) != 0.0 || sf(k, EDGE_Y) != 0.0) {
            delta = (lx + t * ux) * sf(k, EDGE_X) + (ly + t * uy) * sf(k, EDGE_Y);
            if (low == 0.0) {
                high += delta;
            } else {
                low += delta;
            }
        }
        if (low <= z && z <= high) {
            best = smaller(best, t);
        }
    }
    return best;
}
} // namespace physics
