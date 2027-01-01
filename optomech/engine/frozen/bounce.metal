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
