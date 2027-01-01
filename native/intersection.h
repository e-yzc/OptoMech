// Intersections with apertures, curved surfaces and solid bodies. The two searches use the same tie rules.
#pragma once
#include "physics.h"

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

inline double root_ratio(double numerator, double denominator) {
    return std::abs(denominator)>0. ? numerator/denominator : Infinity;
}

// GCC can otherwise outline this into a tuple-returning call in large
// translation units, blocking SIMD across independent ordered rays.
template<typename T>
OM_RAY_INLINE std::tuple<T, T, T> quadric_roots(T lx, T ly, T lz, T ux, T uy, T uz, double c, double k1, double w) {
    using std::sqrt;
    T A, B, Cc, disc, sq, q, r1, r2;
    // The quadric c (x^2 + w y^2 + k1 z^2) - 2 z = 0: a surface of revolution (w = 1) or a cylinder (w = 0).
    A = c * (ux * ux + w * uy * uy + k1 * uz * uz);
    B = 2.0 * c * (lx * ux + w * ly * uy + k1 * lz * uz) - 2.0 * uz;
    Cc = c * (lx * lx + w * ly * ly + k1 * lz * lz) - 2.0 * lz;
    disc = B * B - 4.0 * A * Cc;
    sq = sqrt(choose(disc < 0., 0., disc));
    q = -0.5 * (B + choose(B >= 0., sq, -sq));
    r1 = root_ratio(q,A);
    r2 = root_ratio(Cc,q);
    return {r1, r2, disc};
}

inline std::tuple<double, double> surface(I k, double px, double py, double pz, double dx, double dy, double dz,
                                          double eps, View<const double, 2> sf, View<const I, 2> si,
                                          View<const double, 2> sa, View<const double, 3> sp) {
    double lx, ly, lz, ux, uy, uz, c, k1, w, disc, r1, r2, a2, t_hit, t_clip, t, ts, hx, hy, hz,
        wx, wy, projected, rr;
    bool tor, later, first, finite, inside, near, valid;
    // Distance to the surface inside its aperture, and to where the ray passes just outside.
    std::tie(lx, ly, lz) = local_point(k, px, py, pz, sf);
    std::tie(ux, uy, uz) = local(k, dx, dy, dz, sf);
    std::tie(c, k1, w) = std::make_tuple(sf(k, C), sf(k, K1), sf(k, WY));
    std::tie(r1, r2, disc) = quadric_roots(lx, ly, lz, ux, uy, uz, c, k1, w);
    a2 = square(larger(sf(k, APRAD), sf(k, STOPRAD)));
    tor = si(k, I_TOR) == 1;
    // A conic has at most two roots, in either order. For an asphere or toroid, visit crossings in order
    // until one lies inside the opening: several can fall in the hole of an annulus.
    later = tor || si(k, I_NASPH) > 0;
    if (tor) {
        r1 = toroid_root(k, lx, ly, lz, ux, uy, uz, eps, sf, si, sa);
    } else {
        if (later) {
            r1 = asphere_root(k, lx, ly, lz, ux, uy, uz, r1, r2, eps, sf, si, sa);
        }
    }
    if (later) {
        disc = 0.0;
    }
    std::tie(t_hit, t_clip) = std::make_tuple(Infinity, Infinity);
    std::tie(t, first) = std::make_tuple(r1, true);
    while (true) {
        finite = std::isfinite(t) && disc >= 0.0 && t > eps;
        ts = finite ? t : 0.0;
        std::tie(hx, hy, hz) = std::make_tuple(lx + ts * ux, ly + ts * uy, lz + ts * uz);
        if (sf(k, STOP_X) != 0.0) {
            std::tie(wx, wy) = std::make_tuple(sf(k, STOP_X), sf(k, STOP_Y));
            inside = std::abs(hx) <= wx && std::abs(hy) <= wy;
            near = std::abs(hx) <= 2.0 * wx && std::abs(hy) <= 2.0 * wy;
        } else {
            if (si(k, I_SHAPE) < 0) {
                projected = hx * sf(k, AP_COS);
                rr = projected * projected + hy * hy;
                std::tie(inside, near) = std::make_tuple(rr <= a2, rr <= 4.0 * a2);
            } else {
                std::tie(inside, near) = std::make_tuple(inside_aperture(k, hx, hy, 1.0, sf, si, sp),
                                                         inside_aperture(k, hx, hy, 2.0, sf, si, sp));
            }
        }
        // A toroid's root is on its sheet already. An asphere's solves its explicit sag, which is single valued
        // where the base conic is defined (a polynomial term may take it past the conic's sheet, c k1 z > 1) and
        // nowhere else. A conic's quadric has two sheets: the one hit is where c k1 z <= 1.
        if (tor) {
            valid = finite;
        } else {
            if (later) {
                valid = finite && 1.0 - k1 * c * c * (hx * hx + w * hy * hy) > 0.0;
            } else {
                valid = finite && c * k1 * hz <= (1 + 1e-06);
            }
        }
        if (valid && inside) {
            t_hit = smaller(t_hit, t);
        }
        if (valid && !inside && near) {
            t_clip = smaller(t_clip, t);
        }
        if (later && valid && !inside) {
            t = asphere_after(k, lx, ly, lz, ux, uy, uz, t, eps, sf, si, sa);
        } else {
            if (!later && first) {
                std::tie(t, first) = std::make_tuple(r2, false);
            } else {
                break;
            }
        }
    }
    return std::make_tuple(t_hit, t_clip);
}

// Half-open span of finite aperture misses written during a tree walk.
struct ClipRange {
    I first, end;
};

inline std::tuple<double, I> try_object(I k, double bt, I bk, double px, double py, double pz, double dx, double dy,
                                        double dz, double eps, bool cull, View<const double, 2> sf,
                                        View<const I, 2> si, View<const double, 2> sa, View<const double, 3> sp,
                                        View<const double, 2> bf, View<double, 1> clip, View<double, 1> hits,
                                        ClipRange *range = nullptr) {
    I S, j, front;
    double th, tc, dz_local, tf;
    // Test object k (a surface below S, else body k - S) and return the nearer of it and (bt, bk). Ties go to the
    // lower index, so surfaces win over bodies (strict comparisons in index order).
    S = sf.shape[0];
    if (k < S) {
        if (cull && !touches(sf(k, O), sf(k, O + 1), sf(k, O + 2), sf(k, BR2), px, py, pz, dx, dy, dz, bt + eps)) {
            return std::make_tuple(bt, bk);
        }
        if (si(k, I_KIND) == KIND_EDGE) {
            th = edge(k, px, py, pz, dx, dy, dz, eps, sf, si);
        } else {
            std::tie(th, tc) = surface(k, px, py, pz, dx, dy, dz, eps, sf, si, sa, sp);
            clip(k) = tc;
            if (range && tc < Infinity) {
                range->first = std::min(range->first, k);
                range->end = std::max(range->end, k + 1);
            }
        }
    } else {
        j = k - S;
        if (cull &&
            !touches(bf(j, B_C), bf(j, B_C + 1), bf(j, B_C + 2), bf(j, B_BR2), px, py, pz, dx, dy, dz, bt + eps)) {
            return std::make_tuple(bt, bk);
        }
        th = body_hit(j, px, py, pz, dx, dy, dz, eps, bf);
        front = I(bf(j, B_FRONT)) - 1;
        if (front >= 0 && th < Infinity) {
            std::tie(std::ignore, std::ignore, dz_local) = local(front, dx, dy, dz, sf);
            if (dz_local < 0.0) {
                std::tie(tf, std::ignore) = surface(front, px, py, pz, dx, dy, dz, eps, sf, si, sa, sp);
                // The shared face reflects or stops the ray. Roundoff in the box-centre transform
                // can give the box side of the same boundary a slightly smaller intersection distance.
                if (std::abs(tf - th) <= eps) {
                    th = Infinity;
                }
            }
        }
    }
    if (hits.shape[0]) {
        hits(k) = th;
    }
    if (th < bt || (th == bt && th < Infinity && k < bk)) {
        return std::make_tuple(th, k);
    }
    return std::make_tuple(bt, bk);
}

inline I monitor_tie(I best, double distance, double eps, View<const I, 2> si, View<double, 1> hits) {
    if (best < 0) return -1;
    auto monitor = [&](I k) { return k < si.shape[0] && si(k, I_KIND) == KIND_MONITOR; };
    for (I k = 0; k < hits.shape[0]; ++k)
        if (k != best && hits(k) <= distance + eps && (monitor(best) || monitor(k))) return k;
    return -1;
}

inline std::tuple<double, I> nearest_ray(double px, double py, double pz, double dx, double dy, double dz,
                                         I n_surfaces, I n_bodies, double eps, bool cull, View<const double, 2> sf,
                                         View<const I, 2> si, View<const double, 2> sa, View<const double, 3> sp,
                                         View<const double, 2> bf, View<double, 1> clip, View<double, 1> hits) {
    I S, k, bk, j;
    double bt;
    // The nearest object one ray meets in its scene: (distance, index), (inf, -1) for none; the index is a surface
    // below S (the padded surface count, sf.shape[0]) or S + the body index. clip[k] (length S) is set to the
    // distance at which the ray passes just outside surface k's aperture (inf where it does not).
    S = sf.shape[0];
    for (k = 0; k < S; k += 1) {
        clip(k) = Infinity;
    }
    std::tie(bt, bk) = std::make_tuple(Infinity, -1);
    for (k = 0; k < n_surfaces; k += 1) {
        std::tie(bt, bk) = try_object(k, bt, bk, px, py, pz, dx, dy, dz, eps, cull, sf, si, sa, sp, bf, clip, hits);
    }
    for (j = 0; j < n_bodies; j += 1) {
        std::tie(bt, bk) =
            try_object(S + j, bt, bk, px, py, pz, dx, dy, dz, eps, cull, sf, si, sa, sp, bf, clip, hits);
    }
    return std::make_tuple(bt, bk);
}

inline std::tuple<double, I>
nearest_indexed(double px, double py, double pz, double dx, double dy, double dz, I n_surfaces, I n_bodies,
                double eps, View<const double, 2> sf, View<const I, 2> si, View<const double, 2> sa,
                View<const double, 3> sp, View<const double, 2> bf, View<const double, 2> xf, View<const I, 2> xi,
                View<const I, 1> xo, I n_nodes, View<double, 1> clip, View<double, 1> hits, I hint, bool clipping,
                ClipRange *range = nullptr) {
    I S, k, bk, i, first, m, o, obj;
    double bt, ix, iy, iz, tn, tf;
    // _nearest_ray (with culling) through the scene's spatial index: the same (distance, index) and clip, bit for
    // bit.
    //
    // A node is skipped only where the ray's segment up to the nearest hit so far misses its box. Every box holds
    // the bounding spheres of its objects (and a body's own box), grown a little (pack_index), so a skipped object
    // is one whose sphere test in _try would fail at that distance anyway, or one the ray meets only beyond it: it
    // can neither be the nearest hit nor be passed just outside before it. Every object not skipped goes through
    // _try as in the plain loop, and _try keeps the nearer of two hits, the lower index on a tie, so the order
    // objects come in does not change the result.
    S = sf.shape[0];
    if (clipping) {
        for (k = 0; k < S; k += 1) {
            clip(k) = Infinity;
        }
    }
    std::tie(bt, bk) = std::make_tuple(Infinity, -1);
    // Adjacent launches often meet the same optic. Test that object first to
    // bound the tree walk, always using this ray's own intersection and aperture.
    if (hint >= 0) {
        std::tie(bt, bk) =
            try_object(hint, bt, bk, px, py, pz, dx, dy, dz, eps, true, sf, si, sa, sp, bf, clip, hits, range);
    }
    ix = dx != 0.0 ? 1.0 / dx : 0.0;
    iy = dy != 0.0 ? 1.0 / dy : 0.0;
    iz = dz != 0.0 ? 1.0 / dz : 0.0;
    i = 0;
    while (i < n_nodes) {
        std::tie(tn, tf) = slab(xf(i, X_LO), xf(i, X_HI), px, dx, ix, 0.0, bt + eps);
        std::tie(tn, tf) = slab(xf(i, X_LO + 1), xf(i, X_HI + 1), py, dy, iy, tn, tf);
        std::tie(tn, tf) = slab(xf(i, X_LO + 2), xf(i, X_HI + 2), pz, dz, iz, tn, tf);
        if (!(tn <= tf)) {
            i = xi(i, X_SKIP);
            continue;
        }
        first = xi(i, X_FIRST);
        for (m = first; m < first + xi(i, X_COUNT); m += 1) {
            o = xo(m);
            if (o >= n_surfaces + n_bodies) {
                continue;
            }
            obj = o < n_surfaces ? o : S + o - n_surfaces;
            if (obj != hint) {
                std::tie(bt, bk) =
                    try_object(obj, bt, bk, px, py, pz, dx, dy, dz, eps, true, sf, si, sa, sp, bf, clip, hits, range);
            }
        }
        i += 1;
    }
    return std::make_tuple(bt, bk);
}
} // namespace physics
