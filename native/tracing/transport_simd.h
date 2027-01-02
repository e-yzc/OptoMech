// Included inside transport.cpp's private namespace. Load adjacent lanes
// directly from the persistent packet columns.
#pragma once

#ifdef OM_ORDERED_PACKED
using om::ordered::simd::Pack;
static_assert(sizeof(Pack) == 2 * sizeof(double));

struct Pair {
    Pack x, y, z, dx, dy, dz;

    Pair(const PacketGeometry &r, size_t i)
        : x(Pack::load(r.x + i)), y(Pack::load(r.y + i)), z(Pack::load(r.z + i)), dx(Pack::load(r.dx + i)),
          dy(Pack::load(r.dy + i)), dz(Pack::load(r.dz + i)) {}
};

inline bool simple_quadric(const Tables &t, I k) { return !t.si(k, I_TOR) && !t.si(k, I_NASPH); }

// Nearest crossing of the infinite quadric on the vertex sheet. Both the
// proposed face and competing faces use the same root and epsilon rules.
OM_RAY_INLINE Pack first_root(Pack x, Pack y, Pack z, Pack dx, Pack dy, Pack dz, double c, double k1, double w) {
    if (c == 0.) {
        // The quadratic term vanishes. Keep the stable second root.
        const Pack linear = -2. * dz;
        const Pack magnitude = sqrt(linear * linear);
        const Pack q = -0.5 * (linear + choose(linear >= 0., magnitude, -magnitude));
        const Pack d = root_ratio(-2. * z, q);
        return choose(d > epsilon, d, Infinity);
    }
    const auto [a, b, disc] = quadric_roots(x, y, z, dx, dy, dz, c, k1, w);
    const auto candidate = [&](Pack d) {
        const auto finite = (d > epsilon) & (d < Infinity);
        return choose(finite & (c * k1 * (z + choose(finite, d, 0.) * dz) <= 1.000001), d, Infinity);
    };
    const Pack ta = candidate(a), tb = candidate(b);
    return choose(disc >= 0., choose(ta <= tb, ta, tb), Infinity);
}

// An overlapping box often belongs to the face just left. Skip only pairs
// whose two rays cannot cross it before or at the proposed hit. The scalar
// search handles any possible tie, near-aperture clip and remaining tail.
size_t clear_prefix(const Tables &t, I k, const PacketGeometry &rays, size_t count, const double *distances) {
    if (t.si(k, I_KIND) == KIND_EDGE || !simple_quadric(t, k)) return 0;
    const auto sf = t.sf;
    const double c = sf(k, C), k1 = sf(k, K1), w = sf(k, WY);
    size_t i = 0;
    for (; i + 1 < count; i += 2) {
        const Pair r(rays, i);
        const auto [x, y, z] = local_point(k, r.x, r.y, r.z, sf);
        const auto [dx, dy, dz] = local(k, r.dx, r.dy, r.dz, sf);
        const Pack d = first_root(x, y, z, dx, dy, dz, c, k1, w);
        if ((d <= Pack::load(distances + i)).any()) break;
    }
    return i;
}

// Accept only the nearest positive root on the vertex sheet, inside the
// opening. If that root clips or misses, let scalar traversal examine both
// roots and record any clipping events before the eventual crossing.
bool intersect_pairs(const Tables &t, I k, const PacketGeometry &rays, size_t count, double *distances) {
    const auto sf = t.sf;
    const double c = sf(k, C), k1 = sf(k, K1), w = sf(k, WY);
    const double radius2 = square(larger(sf(k, APRAD), sf(k, STOPRAD)));
    for (size_t i = 0; i < count; i += 2) {
        const Pair r(rays, i);
        const Pack vx = sf(k, O) - r.x, vy = sf(k, O + 1) - r.y, vz = sf(k, O + 2) - r.z;
        const Pack projection = vx * r.dx + vy * r.dy + vz * r.dz;
        const Pack along = choose(projection < 0., 0., projection);
        const Pack ex = vx - along * r.dx, ey = vy - along * r.dy, ez = vz - along * r.dz;
        const auto touches_sphere = ex * ex + ey * ey + ez * ez <= sf(k, BR2);
        const auto [x, y, z] = local_point(k, r.x, r.y, r.z, sf);
        const auto [dx, dy, dz] = local(k, r.dx, r.dy, r.dz, sf);
        const Pack d = first_root(x, y, z, dx, dy, dz, c, k1, w);
        if ((!(touches_sphere & (d < Infinity))).any()) return false;
        const Pack hx = x + d * dx, hy = y + d * dy;
        if (t.si(k, I_SHAPE) == 0) {
            if ((!((abs(hx) <= sf(k, AP0)) & (abs(hy) <= sf(k, AP1)))).any()) return false;
        } else {
            const Pack projected = hx * sf(k, AP_COS);
            if ((!(projected * projected + hy * hy <= radius2)).any()) return false;
        }
        d.store(distances + i);
    }
    return true;
}

// Only called on a verified common face in the scalar-light route. Commit
// a pair together. A mixed wavelength, wrong medium, or TIR falls through
// to interact_ray with both incoming states still intact.
template <bool mirror>
size_t respond_pairs(const Tables &t, I k, PacketState &rays, const double *distances, size_t count,
                     double *powers) {
    const auto sf = t.sf;
    if (!simple_quadric(t, k) || sf(k, STOP_X) != 0 || sf(k, STOPRAD) != 0) return 0;
    // Plate interfaces and spectral or polarization-dependent mirrors
    // need the additional coating and medium rules in interact_ray.
    if constexpr (mirror)
        if (t.si(k, I_SP) || t.si(k, I_NSPEC) || t.si(k, I_NSPEC + 1)) return 0;
    const double c = sf(k, C), k1 = sf(k, K1), wy = sf(k, WY);
    size_t i = 0;
    for (; i + 1 < count; i += 2) {
        const I wi = rays.wi[i];
        if (wi != rays.wi[i + 1]) break;
        const Pair r(rays, i);
        const Pack d = Pack::load(distances + i);
        const Pack hx = r.x + d * r.dx, hy = r.y + d * r.dy, hz = r.z + d * r.dz;
        // A plane's unit normal is its frame's third column. Curved faces
        // still evaluate the gradient and normalize independently per ray.
        const auto [nx, ny, nz] = [&] {
            if (c == 0.)
                return std::make_tuple(Pack(sf(k, R0 + 2)), Pack(sf(k, R0 + 5)), Pack(sf(k, R0 + 8)));
            const auto [lx, ly, lz] = local_point(k, hx, hy, hz, sf);
            const Pack ax = -c * lx, ay = -c * (wy * ly), az = 1. - c * k1 * lz;
            const Pack length = sqrt(ax * ax + ay * ay + az * az);
            return world(k, ax / length, ay / length, az / length, sf);
        }();
        const Pack cosine = r.dx * nx + r.dy * ny + r.dz * nz;
        const Pack medium = Pack::load(rays.medium + i);
        const Pack power = Pack::load(rays.power + i);
        if constexpr (mirror) {
            if (t.ntab(k, wi, 0) != t.ntab(k, wi, 1)) break;
            (power * t.ntab(k, wi, NT_REFL)).store(rays.power + i);
            (r.dx - 2. * cosine * nx).store(rays.dx + i);
            (r.dy - 2. * cosine * ny).store(rays.dy + i);
            (r.dz - 2. * cosine * nz).store(rays.dz + i);
        } else {
            const bool forward = (cosine > 0.).any();
            if (forward && (cosine <= 0.).any()) break;
            const double n1 = t.ntab(k, wi, forward ? 0 : 1);
            const double n2 = t.ntab(k, wi, forward ? 1 : 0);
            if ((abs(medium - n1) > 0.0001).any()) break;
            const double mu = n1 / n2, sign = forward ? -1. : 1.;
            const Pack ci = abs(cosine), sin2 = transmitted_sine_sq(mu, ci);
            if ((!(sin2 <= 1.)).any()) break;
            const Pack ct = sqrt(1. - sin2);
            const auto [x, y, z] = transmit(r.dx, r.dy, r.dz, sign * nx, sign * ny, sign * nz, mu, ci, ct);
            const Pack norm = sqrt(x * x + y * y + z * z);

            (power * (1. - reflectance(ci, ct, mu, t.ntab(k, wi, 2)))).store(rays.power + i);
            (x / norm).store(rays.dx + i);
            (y / norm).store(rays.dy + i);
            (z / norm).store(rays.dz + i);
            Pack(n2).store(rays.medium + i);
        }
        power.store(powers + i);
        (Pack::load(rays.opl + i) + medium * d).store(rays.opl + i);
        hx.store(rays.x + i);
        hy.store(rays.y + i);
        hz.store(rays.z + i);
    }
    return i;
}
#endif
