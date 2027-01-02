// Surface response, polarization, coatings and diffraction. Preserve the order of the reference arithmetic.
#pragma once
#include "wave/diffraction_orders.h"

namespace physics {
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
