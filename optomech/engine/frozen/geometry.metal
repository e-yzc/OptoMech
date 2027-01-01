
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

