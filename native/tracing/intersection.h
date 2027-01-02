// Intersections with apertures, curved surfaces and solid bodies. The two searches use the same tie rules.
#pragma once
#include "tracing/asphere_roots.h"

namespace physics {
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
