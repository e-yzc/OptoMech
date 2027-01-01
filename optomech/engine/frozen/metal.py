"""Metal kernels of the tracer (Apple GPUs, float32): kernels.py, one thread per ray, compiled with
torch.mps.compile_shader.

One launch per bounce does what kernels.nearest and kernels.interact do on the CPU (the nearest object with
bounding-sphere culling, then what the surface does to the ray) and also the bookkeeping that trace._trace_batch does
on the host there: counts and powers per surface and per hardware body are summed on the device (atomics, summed
first across each SIMD group), and detector hits, ray segments and chief rays stopped by hardware are appended to
buffers on the device, each with a key (bounce, index of the ray in that bounce) that puts them back in the CPU
order at the end. The host side, shared with the CUDA engine, is gpu.bounces: the ray state stays on the device, and
the host reads a handful of numbers once per bounce (how many rays go on, how many were split) to size the next one. Geometry is the packed layout of kernels.pack_geometry,
index_table and stack, so the batches are the ones trace_many builds: each ray carries its batch entry, and
through it its scene.

Each Metal function names its CPU counterpart in kernels.py; a change to the physics is made in both places
(kernels.py, which cuda.py shares, and here), and tests/test_metal.py holds this engine to the CPU one.
"""

from __future__ import annotations

from string import Template

import numpy as np
import torch

from . import gpu
from . import kernels as K
from .gpu import BUDGET_SHIFT, CHIEF, COUNTS, GHOST_MASK, ORDER_SHIFT, RECORD, WEIGHTS  # noqa: F401 - shared with cuda.py

# Power sums go into this many bins per counter (by SIMD group), summed in float64 at the end: float32 atomics
# summing a million rays into one number would lose digits.
NBIN = 16

_SOURCE = Template(r"""
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;

#define MAXS $MAXS
#define NF $NF
#define NI $NI
#define NBODY $NB
#define O $O
#define R0 $R0
#define C_ $C
#define K1 $K1
#define APRAD $APRAD
#define STOPRAD $STOPRAD
#define EDGE0 $EDGE0
#define EDGE1 $EDGE1
#define REFL $REFL
#define TRANS $TRANS
#define FOCAL $FOCAL
#define AP0 $AP0
#define AP1 $AP1
#define BR2 $BR2
#define NTAB_COLS $NTAB_COLS
#define I_KIND $I_KIND
#define I_SHAPE $I_SHAPE
#define I_NASPH $I_NASPH
#define I_NPOLY $I_NPOLY
#define B_C $B_C
#define B_AX $B_AX
#define B_H $B_H
#define B_ROUND $B_ROUND
#define B_BORE $B_BORE
#define B_BOREZ $B_BOREZ
#define B_BOREEND $B_BOREEND
#define B_BR2 $B_BR2
#define K_REFRACT $K_REFRACT
#define K_MIRROR $K_MIRROR
#define K_SPLIT $K_SPLIT
#define K_DETECTOR $K_DETECTOR
#define K_MONITOR $K_MONITOR
#define K_IDEAL $K_IDEAL
#define K_ABSORBER $K_ABSORBER
#define K_EDGE $K_EDGE
#define CONTINUES $CONTINUES
#define ESCAPED $ESCAPED
#define BLOCKED $BLOCKED
#define RING $RING
#define EDGE_STOP $EDGE_STOP
#define DETECTED $DETECTED
#define FROM_BEHIND $FROM_BEHIND
#define MONITORED $MONITORED
#define ABSORBED $ABSORBED
#define SPLIT $SPLIT
#define GHOST $GHOST
#define ORDER_SHIFT $ORDER_SHIFT
#define BUDGET_SHIFT $BUDGET_SHIFT
#define GHOST_MASK $GHOST_MASK
#define SAMPLES $SAMPLES
#define BISECTIONS $BISECTIONS
#define PATH_MULT ${PATH_MULT}L
#define PATH_MOD ${PATH_MOD}L
#define F_CHIEF $F_CHIEF
#define F_RECORD $F_RECORD
#define INF INFINITY
// float32: Newton's tolerance on an asphere, as cuda.py uses at float32 (kernels.py uses 1e-9 at float64)
#define NEWTON_TOL 1e-4f

// The arrays of one scene (kernels.pack_geometry), as offsets into the packed buffers.
struct Geo {
    device const float* sf;
    device const int* si;
    device const float* sa;
    device const float* sp;
    device const float* bf;
    device const float* ntab;
    int NA, NP, W;
};
#define SF(k, c) g.sf[(k) * NF + (c)]
#define SI(k, c) g.si[(k) * NI + (c)]
#define SA(k, i) g.sa[(k) * g.NA + (i)]
#define BF(j, c) g.bf[(j) * NBODY + (c)]

// ------------------------------------------------------------------------------------------------ geometry

// kernels._local: local = v @ R for a direction
inline float3 to_local(thread const Geo& g, int k, float3 v) {
    return float3(v.x * SF(k, R0) + v.y * SF(k, R0 + 3) + v.z * SF(k, R0 + 6),
                  v.x * SF(k, R0 + 1) + v.y * SF(k, R0 + 4) + v.z * SF(k, R0 + 7),
                  v.x * SF(k, R0 + 2) + v.y * SF(k, R0 + 5) + v.z * SF(k, R0 + 8));
}

// kernels._local_point
inline float3 to_local_point(thread const Geo& g, int k, float3 p) {
    return to_local(g, k, p - float3(SF(k, O), SF(k, O + 1), SF(k, O + 2)));
}

// kernels._world: world = v @ R.T
inline float3 to_world(thread const Geo& g, int k, float3 v) {
    return float3(v.x * SF(k, R0) + v.y * SF(k, R0 + 1) + v.z * SF(k, R0 + 2),
                  v.x * SF(k, R0 + 3) + v.y * SF(k, R0 + 4) + v.z * SF(k, R0 + 5),
                  v.x * SF(k, R0 + 6) + v.y * SF(k, R0 + 7) + v.z * SF(k, R0 + 8));
}

// kernels._touches. The sphere is grown by more than float32 rounding, so culling stays exact (it only saves work).
inline bool touches(float3 c, float r2, float3 p, float3 d, float tmax) {
    float3 v = c - p;
    float t = v.x * d.x + v.y * d.y + v.z * d.z;
    if (t < 0.0f) t = 0.0f;
    else if (t > tmax) t = tmax;
    float3 e = v - t * d;
    return e.x * e.x + e.y * e.y + e.z * e.z <= r2 * 1.0001f + 1e-3f;
}

// kernels._inside
bool inside_ap(thread const Geo& g, int k, float x, float y, float scale) {
    int shape = SI(k, I_SHAPE);
    if (shape == 0) return fabs(x) <= scale * SF(k, AP0) && fabs(y) <= scale * SF(k, AP1);
    if (shape == 1) {
        float a = x / (scale * SF(k, AP0)), b = y / (scale * SF(k, AP1));
        return a * a + b * b <= 1.0f;
    }
    if (shape == 2 || shape == 3) {
        float r2 = x * x + y * y;
        float s = scale * SF(k, AP1);
        bool out = r2 <= s * s;
        if (shape == 3) return out && r2 >= SF(k, AP0) * SF(k, AP0);
        return out;
    }
    x = x / scale;
    y = y / scale;
    bool in = false;
    int m = SI(k, I_NPOLY);
    device const float* pts = g.sp + k * g.NP * 2;
    for (int e = 0; e < m; e++) {
        int e2 = (e + 1) % m;
        float x1 = pts[2 * e], y1 = pts[2 * e + 1], x2 = pts[2 * e2], y2 = pts[2 * e2 + 1];
        if (y1 == y2) continue;
        if (((y1 > y) != (y2 > y)) && (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)) in = !in;
    }
    return in;
}

// kernels._asphere_terms: sag and d(sag)/d(r^2) at u = r^2
float2 asphere_terms(thread const Geo& g, int k, float u) {
    float c = SF(k, C_), k1 = SF(k, K1);
    float root = sqrt(max(1.0f - k1 * c * c * u, 1e-12f));
    float z = c * u / (1.0f + root);
    float dz = c / (2.0f * root);
    float p = u;  // u^(i + 1)
    int n = SI(k, I_NASPH);
    for (int i = 0; i < n; i++) {
        float a = SA(k, i);
        dz = dz + (i + 2) * a * p;
        p = p * u;
        z = z + a * p;
    }
    return float2(z, dz);
}

// kernels._asphere_f: z(t) - sag(r(t)) along a ray, and whether r(t) lies where the base conic is defined
inline float asphere_f(thread const Geo& g, int k, float3 p, float3 d, float t, thread bool& valid) {
    float3 h = p + t * d;
    float u = h.x * h.x + h.y * h.y;
    valid = 1.0f - SF(k, K1) * SF(k, C_) * SF(k, C_) * u > 0.0f;
    return h.z - asphere_terms(g, k, u).x;
}

// kernels._sag_reach
float sag_reach(thread const Geo& g, int k, float r2) {
    float c = SF(k, C_), k1 = SF(k, K1);
    float z;
    if (c == 0.0f) z = 0.0f;
    else if (1.0f - k1 * c * c * r2 > 0.0f) z = fabs(c) * r2 / (1.0f + sqrt(1.0f - k1 * c * c * r2));
    else z = (1.0f + 1e-6f) / (fabs(c) * k1);
    float p = r2 * r2;
    int n = SI(k, I_NASPH);
    for (int i = 0; i < n; i++) {
        z += fabs(SA(k, i)) * p;
        p *= r2;
    }
    return z * (1.0f + 1e-6f) + 1e-6f;
}

// kernels._asphere_span: the stretch (ta, tb) of the ray where it can meet the asphere; ta >= tb for none
float2 asphere_span(thread const Geo& g, int k, float3 p, float3 d, float eps) {
    float b = p.x * d.x + p.y * d.y + p.z * d.z;
    float cc = p.x * p.x + p.y * p.y + p.z * p.z - SF(k, BR2);
    float disc = b * b - cc;
    if (disc <= 0.0f) return float2(INF, -INF);
    float sq = sqrt(disc);
    float ta = max(-b - sq, eps), tb = -b + sq;
    if (!(tb > ta)) return float2(INF, -INF);
    float za = p.z + ta * d.z, zb = p.z + tb * d.z;
    float ax = p.x + ta * d.x, ay = p.y + ta * d.y, bx = p.x + tb * d.x, by = p.y + tb * d.y;
    float bound = sag_reach(g, k, max(ax * ax + ay * ay, bx * bx + by * by));
    float margin = 10.0f * eps * (1.0f + bound);
    if (min(za, zb) > bound + margin || max(za, zb) < -bound - margin) return float2(INF, -INF);
    return float2(ta, tb);
}

// kernels._asphere_bracket
float asphere_bracket(thread const Geo& g, int k, float3 p, float3 d, float ta, float tb) {
    float h = (tb - ta) / SAMPLES;
    bool v0, v1, vm;
    float f0 = asphere_f(g, k, p, d, ta, v0);
    for (int i = 1; i <= SAMPLES; i++) {
        float t1 = ta + i * h;
        float f1 = asphere_f(g, k, p, d, t1, v1);
        if (v0 && v1 && f0 * f1 <= 0.0f) {
            float lo = t1 - h, hi = t1, flo = f0;
            for (int j = 0; j < BISECTIONS; j++) {
                float mid = 0.5f * (lo + hi);
                float fm = asphere_f(g, k, p, d, mid, vm);
                if ((fm <= 0.0f) == (flo <= 0.0f)) { lo = mid; flo = fm; }
                else hi = mid;
            }
            return 0.5f * (lo + hi);
        }
        f0 = f1;
        v0 = v1;
    }
    return INF;
}

// kernels._asphere_root
float asphere_root(thread const Geo& g, int k, float3 p, float3 d, float r1, float r2, float eps) {
    float2 span = asphere_span(g, k, p, d, eps);
    if (!(span.y > span.x)) return INF;
    float c = SF(k, C_), k1 = SF(k, K1);
    float t = INF;
    for (int j = 0; j < 2; j++) {
        float r = j == 0 ? r1 : r2;
        bool ok = isfinite(r) && r > eps;
        float hz = p.z + (ok ? r : 0.0f) * d.z;
        if (ok && c * k1 * hz <= 1.0f + 1e-6f) t = min(t, r);
    }
    if (!isfinite(t)) t = fabs(d.z) > 1e-12f ? -p.z / d.z : INF;
    if (!isfinite(t)) t = 0.0f;
    for (int s = 0; s < 12; s++) {
        float3 h = p + t * d;
        float2 zs = asphere_terms(g, k, h.x * h.x + h.y * h.y);
        float f = h.z - zs.x;
        float df = d.z - zs.y * 2.0f * (h.x * d.x + h.y * d.y);
        t = t - f / (fabs(df) > 1e-12f ? df : 1.0f);
    }
    for (int attempt = 0; attempt < 2; attempt++) {
        if (attempt == 1) t = asphere_bracket(g, k, p, d, span.x, span.y);
        float3 h = p + t * d;
        float u = h.x * h.x + h.y * h.y;
        float z = asphere_terms(g, k, u).x;
        bool converged = fabs(h.z - z) <= NEWTON_TOL * (1.0f + fabs(z)) && 1.0f - k1 * c * c * u > 0.0f;
        bool ahead = attempt == 1 || t > eps || fabs(t) <= 10.0f * eps;
        if (converged && isfinite(t) && ahead) return t;
    }
    return INF;
}

// kernels._surface: distance to the surface inside its aperture (x), and to where the ray passes just outside (y)
float2 surface(thread const Geo& g, int k, float3 p, float3 d, float eps) {
    float3 l = to_local_point(g, k, p), u = to_local(g, k, d);
    float c = SF(k, C_), k1 = SF(k, K1);
    float A = c * (u.x * u.x + u.y * u.y + k1 * u.z * u.z);
    float B = 2.0f * c * (l.x * u.x + l.y * u.y + k1 * l.z * u.z) - 2.0f * u.z;
    float Cc = c * (l.x * l.x + l.y * l.y + k1 * l.z * l.z) - 2.0f * l.z;
    float disc = B * B - 4.0f * A * Cc;
    float sq = sqrt(max(disc, 0.0f));
    float q = -0.5f * (B + (B >= 0.0f ? sq : -sq));
    float r1 = fabs(A) > 0.0f ? q / A : INF;
    float r2 = fabs(q) > 0.0f ? Cc / q : INF;
    float ap = max(SF(k, APRAD), SF(k, STOPRAD));
    float a2 = ap * ap;
    int n_roots = 2;
    if (SI(k, I_NASPH) > 0) {
        r1 = asphere_root(g, k, l, u, r1, r2, eps);
        disc = 0.0f;
        n_roots = 1;
    }
    float t_hit = INF, t_clip = INF;
    for (int j = 0; j < n_roots; j++) {
        float t = j == 0 ? r1 : r2;
        bool finite = isfinite(t) && disc >= 0.0f && t > eps;
        float ts = finite ? t : 0.0f;
        float3 h = l + ts * u;
        bool in, near;
        if (SI(k, I_SHAPE) < 0) {
            float rr = h.x * h.x + h.y * h.y;
            in = rr <= a2;
            near = rr <= 4.0f * a2;
        } else {
            in = inside_ap(g, k, h.x, h.y, 1.0f);
            near = inside_ap(g, k, h.x, h.y, 2.0f);
        }
        bool valid = finite && c * k1 * h.z <= 1.0f + 1e-6f;
        if (valid && in) t_hit = min(t_hit, t);
        if (valid && !in && near) t_clip = min(t_clip, t);
    }
    return float2(t_hit, t_clip);
}

// kernels._disc_span: interval of t inside an infinite cylinder of this radius about the w axis
inline float2 disc_span(float pu, float pv, float du, float dv, float radius) {
    float A = du * du + dv * dv;
    float B = 2.0f * (pu * du + pv * dv);
    float Cc = pu * pu + pv * pv - radius * radius;
    bool moving = A > 1e-18f;
    float disc = B * B - 4.0f * A * Cc;
    float sq = sqrt(max(disc, 0.0f));
    float A_ = moving ? A : 1.0f;
    if (moving && disc > 0.0f) return float2((-B - sq) / (2.0f * A_), (-B + sq) / (2.0f * A_));
    if (!moving && Cc <= 0.0f) return float2(-INF, INF);
    return float2(INF, -INF);
}

// kernels._span: interval of t for which |p + t d| <= half
inline float2 span(float p, float d, float half_) {
    if (fabs(d) > 1e-12f) {
        float inv = 1.0f / d;
        float t1 = (-half_ - p) * inv, t2 = (half_ - p) * inv;
        return float2(min(t1, t2), max(t1, t2));
    }
    if (fabs(p) <= half_) return float2(-INF, INF);
    return float2(INF, -INF);
}

// kernels._edge: distance to a lens edge
float edge(thread const Geo& g, int k, float3 p, float3 d, float eps) {
    float3 l = to_local_point(g, k, p), u = to_local(g, k, d);
    float2 s = disc_span(l.x, l.y, u.x, u.y, SF(k, APRAD));
    float best = INF;
    for (int j = 0; j < 2; j++) {
        float t = j == 0 ? s.x : s.y;
        bool ok = isfinite(t) && t > eps;
        float z = l.z + (ok ? t : 0.0f) * u.z;
        if (ok && SF(k, EDGE0) <= z && z <= SF(k, EDGE1)) best = min(best, t);
    }
    return best;
}

// kernels._body_local: a world vector in the frame of body j
inline float3 body_local(thread const Geo& g, int j, float3 v) {
    return float3(BF(j, B_AX) * v.x + BF(j, B_AX + 1) * v.y + BF(j, B_AX + 2) * v.z,
                  BF(j, B_AX + 3) * v.x + BF(j, B_AX + 4) * v.y + BF(j, B_AX + 5) * v.z,
                  BF(j, B_AX + 6) * v.x + BF(j, B_AX + 7) * v.y + BF(j, B_AX + 8) * v.z);
}

// kernels._block: distance at which a hardware body stops the ray
float block(thread const Geo& g, int j, float3 p, float3 d, float eps) {
    float3 r = body_local(g, j, float3(p.x - BF(j, B_C), p.y - BF(j, B_C + 1), p.z - BF(j, B_C + 2)));
    float3 u = body_local(g, j, d);
    float x = r.x, y = r.y, z = r.z, ux = u.x, uy = u.y, uz = u.z;
    float2 sz = span(z, uz, BF(j, B_H + 2));
    float enter, leave;
    if (BF(j, B_ROUND) == 2.0f) {
        float2 sx = span(x, ux, BF(j, B_H));
        float2 sr = disc_span(y, z, uy, uz, BF(j, B_H + 1));
        enter = max(sr.x, sx.x);
        leave = min(sr.y, sx.y);
    } else if (BF(j, B_ROUND) != 0.0f) {
        float2 sr = disc_span(x, y, ux, uy, BF(j, B_H));
        enter = max(sr.x, sz.x);
        leave = min(sr.y, sz.y);
    } else {
        float2 sx = span(x, ux, BF(j, B_H)), sy = span(y, uy, BF(j, B_H + 1));
        enter = max(max(sx.x, sy.x), sz.x);
        leave = min(min(sx.y, sy.y), sz.y);
    }
    float start = max(enter, 0.0f);
    if (!(leave > start && leave > eps)) return INF;
    float bore = BF(j, B_BORE);
    if (bore <= 0.0f) return max(start, eps);
    float2 fr = disc_span(y, z - BF(j, B_BOREZ), uy, uz, bore);
    float free_lo = fr.x, free_hi = fr.y;
    float end = BF(j, B_BOREEND);
    if (!isnan(end)) {
        float t_end = (end - x) / (fabs(ux) > 1e-12f ? ux : 1.0f);
        if (ux > 1e-12f) free_hi = min(free_hi, t_end);
        if (ux < -1e-12f) free_lo = max(free_lo, t_end);
        if (fabs(ux) <= 1e-12f && x >= end) { free_lo = INF; free_hi = -INF; }
    }
    float tol = 10.0f * eps;
    float stop;
    if (start >= free_lo - tol && start <= free_hi) stop = free_hi < leave - tol ? free_hi : INF;
    else stop = start;
    return max(stop, eps);
}

// kernels._normal_world: unit surface normal at a world point
float3 normal_world(thread const Geo& g, int k, float3 h) {
    float3 l = to_local_point(g, k, h);
    float c = SF(k, C_), k1 = SF(k, K1);
    float3 nv;
    if (SI(k, I_NASPH) > 0) {
        float slope = asphere_terms(g, k, l.x * l.x + l.y * l.y).y;
        nv = float3(-2.0f * slope * l.x, -2.0f * slope * l.y, 1.0f);
    } else {
        nv = float3(-c * l.x, -c * l.y, 1.0f - c * k1 * l.z);
    }
    float norm = sqrt(nv.x * nv.x + nv.y * nv.y + nv.z * nv.z);
    return to_world(g, k, nv / norm);
}

// kernels._reflectance: a coating's residual reflectance (coat >= 0), else unpolarized Fresnel reflectance.
inline float reflectance(float cosi, float cost, float mu, float coat) {
    if (coat >= 0.0f) return coat;
    float ds = mu * cosi + cost, dp = cosi + mu * cost;
    if (ds <= 0.0f || dp <= 0.0f) return 1.0f;
    float rs = (mu * cosi - cost) / ds, rp = (cosi - mu * cost) / dp;
    return 0.5f * (rs * rs + rp * rp);
}

// ------------------------------------------------------------------------------------------- bookkeeping

// Adds 1 to counter ci and v to power bin wi (wi < 0: no power) for the lanes where `on`. When every active
// lane of the SIMD group adds to the same counter, one lane adds the group's sum.
inline void tally(device atomic_uint* au, device atomic_float* af, int ci, int wi, float v, bool on) {
    int key = on ? ci : -1;
    int first = simd_broadcast_first(key);
    if (simd_all(key == first)) {
        if (first >= 0) {
            uint n = simd_sum(1u);
            float total = wi >= 0 ? simd_sum(v) : 0.0f;
            if (simd_is_first()) {
                atomic_fetch_add_explicit(au + ci, n, memory_order_relaxed);
                if (wi >= 0) atomic_fetch_add_explicit(af + wi, total, memory_order_relaxed);
            }
        }
    } else if (on) {
        atomic_fetch_add_explicit(au + ci, 1u, memory_order_relaxed);
        if (wi >= 0) atomic_fetch_add_explicit(af + wi, v, memory_order_relaxed);
    }
}

// A slot in an append buffer for the lanes where `on`: one atomic per SIMD group.
inline uint append(device atomic_uint* counter, bool on) {
    uint rank = simd_prefix_exclusive_sum(on ? 1u : 0u);
    uint total = simd_sum(on ? 1u : 0u);
    uint base = 0;
    if (simd_is_first() && total > 0) base = atomic_fetch_add_explicit(counter, total, memory_order_relaxed);
    return simd_broadcast_first(base) + rank;
}

// Parameters (P, the same for every bounce): padded surface and body counts, asphere terms, polygon corners,
// wavelengths, entries, culling, offsets into the packed geometry, power bins. What changes from one bounce to the
// next (ray count, bounce, record capacities) comes as scalars.
#define P_S 2
#define P_B 3
#define P_NA 4
#define P_NP 5
#define P_W 6
#define P_E 7
#define P_CULL 8
#define P_SA 9
#define P_SP 10
#define P_BF 11
#define P_NTAB 12
#define P_NSURF 13
#define P_NBODY 14
#define P_ENTGEO 15
#define P_SI 16
#define P_NBIN 19

// One bounce of every ray: kernels.nearest, then kernels.interact, then the bookkeeping of trace._trace_batch.
// st: (n, 9) position, direction, index of the medium, power, optical path; si: (n, 4) wavelength index, entry,
// ray id, flags; path: (n) path key. The ray's new state is written back in place.
kernel void bounce(
    device float* st [[buffer(0)]], device const int* si [[buffer(1)]], device long* path [[buffer(2)]],
    device const float* gf [[buffer(3)]], device const int* gi [[buffer(4)]],
    device int* out [[buffer(5)]], device float* child [[buffer(6)]], device long* child_path [[buffer(7)]],
    device atomic_uint* au [[buffer(8)]], device atomic_float* af [[buffer(9)]],
    device float* hit_f [[buffer(10)]], device int* hit_i [[buffer(11)]], device long* hit_l [[buffer(12)]],
    device float* seg_f [[buffer(13)]], device int* seg_i [[buffer(14)]], device long* seg_l [[buffer(15)]],
    device int* chief_i [[buffer(16)]], device long* chief_l [[buffer(17)]],
    constant long& n_rays [[buffer(18)]], constant long& bounce [[buffer(19)]], constant long& cap_hits [[buffer(20)]],
    constant long& cap_segs [[buffer(21)]], constant long& cap_chief [[buffer(22)]],
    constant float& eps [[buffer(23)]], constant float& escape_length [[buffer(24)]],
    uint gid [[thread_position_in_grid]])
{
    device const int* P = gi;  // the parameters lead the packed integers
    int n = (int)n_rays;
    if ((int)gid >= n) return;
    int i = (int)gid;
    int S = P[P_S], B = P[P_B], E = P[P_E], nbin = P[P_NBIN];
    device float* s = st + i * 9;
    float3 p = float3(s[0], s[1], s[2]), d = float3(s[3], s[4], s[5]);
    float nm = s[6], pw = s[7], op = s[8];
    int wi = si[i * 4], e = si[i * 4 + 1], rid = si[i * 4 + 2], fl = si[i * 4 + 3];
    int gord = (fl >> ORDER_SHIFT) & GHOST_MASK;  // the ray's ghost order: counts and powers are of order 0 only
    bool can_ghost = ((fl >> BUDGET_SHIFT) & GHOST_MASK) > 0, pri = gord == 0;
    long pth = path[i];
    int sc = gi[P[P_ENTGEO] + e];
    Geo g;
    g.NA = P[P_NA]; g.NP = P[P_NP]; g.W = P[P_W];
    g.sf = gf + sc * S * NF;
    g.si = gi + P[P_SI] + sc * S * NI;
    g.sa = gf + P[P_SA] + sc * S * g.NA;
    g.sp = gf + P[P_SP] + sc * S * g.NP * 2;
    g.bf = gf + P[P_BF] + sc * B * NBODY;
    g.ntab = gf + P[P_NTAB] + sc * S * g.W * NTAB_COLS;
    int ns = gi[P[P_NSURF] + sc], nbd = gi[P[P_NBODY] + sc];
    bool cull = P[P_CULL] != 0;

    // kernels.nearest
    float clip[MAXS];
    for (int k = 0; k < S; k++) clip[k] = INF;
    float bt = INF;
    int bk = -1;
    for (int k = 0; k < ns; k++) {  // kernels._try, surfaces
        if (cull && !touches(float3(SF(k, O), SF(k, O + 1), SF(k, O + 2)), SF(k, BR2), p, d, bt)) continue;
        float th;
        if (SI(k, I_KIND) == K_EDGE) th = edge(g, k, p, d, eps);
        else {
            float2 tt = surface(g, k, p, d, eps);
            th = tt.x;
            clip[k] = tt.y;
        }
        if (th < bt || (th == bt && th < INF && k < bk)) { bt = th; bk = k; }
    }
    for (int j = 0; j < nbd; j++) {  // kernels._try, bodies
        if (cull && !touches(float3(BF(j, B_C), BF(j, B_C + 1), BF(j, B_C + 2)), BF(j, B_BR2), p, d, bt)) continue;
        float th = block(g, j, p, d, eps);
        if (th < bt || (th == bt && th < INF && S + j < bk)) { bt = th; bk = S + j; }
    }

    // kernels.interact
    int status;
    float3 np = p, nd = d, rec_l = float3(0.0f), rec_u = float3(0.0f), end = p, cd = d;
    float nn = nm, npw = pw, no = op, cpw = 0.0f;
    long npath = pth, cpath = 0;
    bool wrong = false, tir = false;
    if (bk < 0) {
        status = ESCAPED;
        end = p + d * escape_length;
    } else if (bk >= S) {
        status = BLOCKED;
        end = p + bt * d;
    } else {
        int k = bk;
        float3 h = p + bt * d;
        np = h;
        end = h;
        no = op + nm * bt;
        npath = (pth * PATH_MULT + k + 1) % PATH_MOD;
        int kind = SI(k, I_KIND);
        float3 lh = to_local_point(g, k, h);
        if (SF(k, STOPRAD) != 0.0f && sqrt(lh.x * lh.x + lh.y * lh.y) > SF(k, APRAD)) {
            status = RING;
        } else if (kind == K_EDGE) {
            status = EDGE_STOP;
        } else {
            float3 nw = normal_world(g, k, h);
            float cs = d.x * nw.x + d.y * nw.y + d.z * nw.z;
            if (kind == K_DETECTOR || kind == K_MONITOR) {
                float3 u = to_local(g, k, d);
                if (kind == K_DETECTOR && u.z < 0.0f) status = FROM_BEHIND;
                else {
                    rec_l = lh;
                    rec_u = u;
                    status = kind == K_DETECTOR ? DETECTED : MONITORED;
                }
            } else if (kind == K_IDEAL) {
                float3 u = to_local(g, k, d);
                float f = SF(k, FOCAL);
                float tx = u.x / fabs(u.z) - lh.x / f, ty = u.y / fabs(u.z) - lh.y / f, tz = sign(u.z);
                float norm = sqrt(tx * tx + ty * ty + tz * tz);
                nd = to_world(g, k, float3(tx / norm, ty / norm, tz / norm));
                no = no - copysign(1.0f, f) * (sqrt(f * f + (lh.x * lh.x + lh.y * lh.y)) - fabs(f));
                status = CONTINUES;
            } else if (kind == K_ABSORBER) {
                status = ABSORBED;
            } else if (kind == K_MIRROR) {
                nd = d - 2.0f * cs * nw;
                npw = pw * SF(k, REFL);
                status = CONTINUES;
            } else if (kind == K_SPLIT) {
                cd = d - 2.0f * cs * nw;
                cpw = pw * SF(k, REFL);
                cpath = (npath * PATH_MULT + PATH_MULT - 1) % PATH_MOD;
                float tr = SF(k, TRANS);
                npw = pw * (isnan(tr) ? 1.0f - SF(k, REFL) : tr);
                status = SPLIT;
            } else {  // refract
                device const float* nt = g.ntab + (k * g.W + wi) * NTAB_COLS;
                float n_before = nt[0], n_after = nt[1];
                bool forward = cs > 0.0f;
                float n1 = forward ? n_before : n_after;
                float n2 = forward ? n_after : n_before;
                wrong = fabs(nm - n1) > 1e-4f;
                float3 m = (forward ? -1.0f : 1.0f) * nw;  // the normal facing the incoming ray
                float cosi = fabs(cs);
                float mu = n1 / n2;
                float sin2 = mu * mu * (1.0f - cosi * cosi);
                float3 o;
                bool ghosted = false;
                if (sin2 > 1.0f) {
                    o = d + 2.0f * cosi * m;
                    tir = true;
                } else {
                    float cost = sqrt(max(1.0f - sin2, 0.0f));  // cosine of the angle of refraction
                    float gg = mu * cosi - cost;
                    o = mu * d + gg * m;
                    nn = n2;
                    float refl = reflectance(cosi, cost, mu, nt[2]);
                    npw = pw * (1.0f - refl);
                    if (can_ghost && refl > 0.0f) {  // the reflected light goes on as a ghost ray
                        cd = d + 2.0f * cosi * m;
                        cpw = pw * refl;
                        cpath = (npath * PATH_MULT + PATH_MULT - 2) % PATH_MOD;
                        ghosted = true;
                    }
                }
                float norm = sqrt(o.x * o.x + o.y * o.y + o.z * o.z);
                nd = o / norm;
                status = ghosted ? GHOST : CONTINUES;
            }
        }
    }
    s[0] = np.x; s[1] = np.y; s[2] = np.z;
    s[3] = nd.x; s[4] = nd.y; s[5] = nd.z;
    s[6] = nn; s[7] = npw; s[8] = no;
    path[i] = npath;
    out[i * 2] = bk;
    out[i * 2 + 1] = status;
    if (status == SPLIT || status == GHOST) {
        child[i * 5] = cd.x; child[i * 5 + 1] = cd.y; child[i * 5 + 2] = cd.z; child[i * 5 + 3] = cpw;
        child[i * 5 + 4] = nm;  // the medium it was reflected in
        child_path[i] = cpath;
    }

    // Counts and powers (trace._trace_batch's tables), by entry and surface or body. Weights are binned by SIMD group.
    uint bin = (gid / 32) % (uint)nbin;
    int ES = E * S;
    int off_body = 5 * ES, off_esc = off_body + E * max(B, 1), off_tir = off_esc + E, off_onward = off_tir + E;
    int off_ctr = off_onward + E;
    int woff_body = 4 * ES;
    #define CNT(f, k) (((f) * E + e) * S + (k))
    #define WT(f, k) ((((f) * E + e) * S + (k)) * nbin + (int)bin)
    for (int k = 0; k < S; k++) {
        bool on = pri && clip[k] < bt;
        if (simd_any(on)) tally(au, af, CNT(1, k), WT(0, k), pw, on);
    }
    bool hit = bk >= 0 && bk < S;
    int kk = hit ? bk : 0;
    tally(au, af, off_esc + e, -1, 0.0f, pri && status == ESCAPED);
    int jb = status == BLOCKED ? bk - S : 0;
    tally(au, af, off_body + e * max(B, 1) + jb, (woff_body + e * max(B, 1) + jb) * nbin + (int)bin, pw,
          pri && status == BLOCKED);
    tally(au, af, CNT(3, kk), WT(1, kk), pw, pri && status == RING);
    tally(au, af, CNT(0, kk), WT(2, kk), pw, pri && hit && status != RING);
    tally(au, af, CNT(4, kk), WT(3, kk), pw, pri && status == FROM_BEHIND);
    tally(au, af, CNT(2, kk), -1, 0.0f, pri && wrong);
    tally(au, af, off_tir + e, -1, 0.0f, pri && tir);
    // Rays that go on to the next bounce, per entry (a split ray counts twice: its cap on the ray count), and in all:
    // the children split off (ghosts too), and the rays of each flag (a ghost child is no chief ray). Running totals:
    // the host takes differences.
    bool split = status == SPLIT || status == GHOST;
    bool goes = status == CONTINUES || status == MONITORED || split;
    bool rec = (fl & F_RECORD) != 0, chief = (fl & F_CHIEF) != 0;
    tally(au, af, off_onward + e, -1, 0.0f, goes);
    tally(au, af, off_onward + e, -1, 0.0f, split);
    tally(au, af, off_ctr + 3, -1, 0.0f, split);
    tally(au, af, off_ctr + 4, -1, 0.0f, goes && rec);
    tally(au, af, off_ctr + 4, -1, 0.0f, split && rec);
    tally(au, af, off_ctr + 5, -1, 0.0f, goes && chief);
    tally(au, af, off_ctr + 5, -1, 0.0f, status == SPLIT && chief);

    // Records, each with its key: (bounce, kind of segment, index of the ray in this bounce) sorts them into the
    // CPU order.
    bool seen = status == DETECTED || status == MONITORED;
    uint slot = append(au + off_ctr, seen);
    if (seen && (long)slot < cap_hits) {
        device float* hf = hit_f + slot * 7;
        hf[0] = rec_l.x; hf[1] = rec_l.y; hf[2] = rec_u.x; hf[3] = rec_u.y; hf[4] = rec_u.z; hf[5] = no; hf[6] = pw;
        hit_i[slot * 5] = e; hit_i[slot * 5 + 1] = bk; hit_i[slot * 5 + 2] = wi; hit_i[slot * 5 + 3] = rid;
        hit_i[slot * 5 + 4] = fl;
        hit_l[slot * 2] = npath; hit_l[slot * 2 + 1] = (bounce << 32) | (long)i;
    }
    bool keep_seg = (fl & F_RECORD) != 0;
    slot = append(au + off_ctr + 1, keep_seg);
    if (keep_seg && (long)slot < cap_segs) {
        int cls = status == BLOCKED ? 0 : (status == ESCAPED ? 1 : 2);
        device float* sf_ = seg_f + slot * 6;
        sf_[0] = p.x; sf_[1] = p.y; sf_[2] = p.z; sf_[3] = end.x; sf_[4] = end.y; sf_[5] = end.z;
        seg_i[slot * 6] = e; seg_i[slot * 6 + 1] = rid;
        seg_i[slot * 6 + 2] = status == BLOCKED ? -2 : (status == ESCAPED ? -1 : bk);
        seg_i[slot * 6 + 3] = status == BLOCKED ? bk - S : -1;
        seg_i[slot * 6 + 4] = wi; seg_i[slot * 6 + 5] = fl;
        seg_l[slot] = ((bounce * 3 + cls) << 32) | (long)i;
    }
    bool chief_stop = status == BLOCKED && (fl & F_CHIEF) != 0;
    slot = append(au + off_ctr + 2, chief_stop);
    if (chief_stop && (long)slot < cap_chief) {
        chief_i[slot * 3] = e; chief_i[slot * 3 + 1] = bk - S; chief_i[slot * 3 + 2] = rid;
        chief_l[slot] = (bounce << 32) | (long)i;
    }
}
""")


def available() -> bool:
    """Whether the Metal kernels can run here: an MPS device and a torch that compiles Metal shaders."""
    try:
        return torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")
    except Exception:  # noqa: BLE001 - any failure to query means no Metal
        return False


_LIBRARIES: dict[int, object] = {}


def source(max_surfaces: int) -> str:
    """The Metal source, with the column layout and codes of kernels.py, for scenes of up to max_surfaces surfaces."""
    from . import wave as wavemod

    names = {n: getattr(K, n) for n in ("NF", "NI", "NB", "O", "R0", "C", "K1", "APRAD", "STOPRAD", "EDGE0", "EDGE1",
                                        "REFL", "TRANS", "FOCAL", "AP0", "AP1", "BR2", "I_KIND", "I_SHAPE", "I_NASPH",
                                        "I_NPOLY", "B_C", "B_AX", "B_H", "B_ROUND", "B_BORE", "B_BOREZ",
                                        "B_BOREEND", "B_BR2", "NTAB_COLS", "CONTINUES", "ESCAPED", "BLOCKED", "RING", "EDGE_STOP",
                                        "DETECTED", "FROM_BEHIND", "MONITORED", "ABSORBED", "SPLIT", "GHOST")}
    names.update({f"K_{kind.upper()}": code for kind, code in K.KIND.items()})
    return _SOURCE.substitute(names, MAXS=max_surfaces, SAMPLES=K.ASPHERE_SAMPLES, BISECTIONS=K.ASPHERE_BISECTIONS,
                              PATH_MULT=wavemod.PATH_MULTIPLIER, PATH_MOD=wavemod.PATH_MODULUS,
                              F_CHIEF=CHIEF, F_RECORD=RECORD, ORDER_SHIFT=ORDER_SHIFT, BUDGET_SHIFT=BUDGET_SHIFT,
                              GHOST_MASK=GHOST_MASK)


def library(n_surfaces: int):
    """The compiled kernels for scenes of up to n_surfaces surfaces (compiled once per size class)."""
    size = max(16, -(-n_surfaces // 16) * 16)
    lib = _LIBRARIES.get(size)
    if lib is None:
        lib = _LIBRARIES[size] = torch.mps.compile_shader(source(size))
    return lib


def bounces(st, si, n_rec: int, n_chief: int, ent_geo, n_surf, n_body, SF, SI, SA, SP, BF, NTAB, E: int,
            max_bounces: int, max_rays: int, escape_length: float, eps: float, cull: bool) -> dict:
    """The bounce loop of trace._trace_batch on an Apple GPU (gpu.bounces, with this module's kernel). Takes the
    launched rays on the device: st (n, 9) float32 position, direction, index of the medium, power and optical path;
    si (n, 4) int32 wavelength index, entry, ray id and flags (CHIEF, RECORD), with the number of rays of each flag;
    and the stacked geometry (numpy). Returns what gpu.bounces returns."""
    dev = torch.device("mps")
    S, B = SF.shape[1], BF.shape[1]
    lib = library(S)
    f32, i32 = np.float32, np.int32
    floats = [SF, SA, SP, BF, NTAB]
    offs = np.cumsum([0] + [a.size for a in floats])
    gf = torch.from_numpy(np.concatenate([a.astype(f32).ravel() for a in floats])).to(dev)
    ints = [np.zeros(20, dtype=i32), SI.astype(i32).ravel(), n_surf.astype(i32), n_body.astype(i32),
            ent_geo.astype(i32)]
    ioffs = np.cumsum([0] + [a.size for a in ints])
    ints[0][2:] = [S, B, SA.shape[2], SP.shape[2], NTAB.shape[2], E, int(cull), offs[1], offs[2], offs[3], offs[4],
                   ioffs[2], ioffs[3], ioffs[4], ioffs[1], 0, 0, NBIN]  # P, the kernel's parameters
    gi = torch.from_numpy(np.concatenate(ints)).to(dev)

    def launch(st, si, path, out, child, child_path, au, af, hits, segs, chief, n, bounce):
        lib.bounce(st, si, path, gf, gi, out, child, child_path, au, af,
                   hits[torch.float32], hits[torch.int32], hits[torch.int64],
                   segs[torch.float32], segs[torch.int32], segs[torch.int64],
                   chief[torch.int32], chief[torch.int64], n, bounce, hits.capacity, segs.capacity, chief.capacity,
                   float(eps), float(escape_length), threads=n)

    return gpu.bounces(launch, dev, torch.float32, torch.int32, torch.float32, NBIN, st, si, n_rec, n_chief, E, S, B,
                       max_bounces, max_rays)
