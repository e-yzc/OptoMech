// SAFETY: the private harness passes live, aligned buffers with valid lengths and exclusive outputs.
// Only slice creation uses unsafe. Indexing and arithmetic in all loops are safe Rust.
use std::slice::{from_raw_parts as input, from_raw_parts_mut as output};

#[no_mangle]
pub unsafe extern "C" fn om_nearest(
    pos: *const f64,
    np: usize,
    dirs: *const f64,
    nd: usize,
    sf: *const f64,
    ns: usize,
    boxes: *const f64,
    nb: usize,
    tree: *const i64,
    nt: usize,
    order: *const i64,
    no: usize,
    inf: f64,
    dist: *mut f64,
    n: usize,
    ids: *mut i64,
    ni: usize,
) -> i32 {
    let (pos, dirs, sf) = (input(pos, np), input(dirs, nd), input(sf, ns));
    let (boxes, tree, order) = (input(boxes, nb), input(tree, nt), input(order, no));
    let (dist, ids) = (output(dist, n), output(ids, ni));
    let mut hint = -1i64;
    for i in 0..n {
        if i % 32 == 0 {
            hint = -1;
        }
        let (mut best, mut id) = (inf, -1);
        let j = 3 * i;
        let mut node = -1i64;
        while node < (nt / 3) as i64 {
            let (mut start, mut size) = (0, 1);
            if node < 0 {
                if hint < 0 {
                    node = 0;
                    continue;
                }
            } else {
                let ix = node as usize;
                let (mut lo, mut hi) = (0.0, best + 1e-9);
                for axis in 0..3 {
                    let l = boxes[6 * ix + axis] - pos[j + axis];
                    let h = boxes[6 * ix + axis + 3] - pos[j + axis];
                    let d = dirs[j + axis];
                    if d == 0.0 {
                        if l > 0.0 || h < 0.0 {
                            hi = -1.0;
                        }
                    } else {
                        let inv = 1.0 / d;
                        let near = (if d > 0.0 { l } else { h }) * inv;
                        let far = (if d > 0.0 { h } else { l }) * inv;
                        if near > lo {
                            lo = near;
                        }
                        if far < hi {
                            hi = far;
                        }
                    }
                }
                if lo > hi {
                    node = tree[3 * ix + 2];
                    continue;
                }
                start = tree[3 * ix] as usize;
                size = tree[3 * ix + 1] as usize;
            }
            for m in start..start + size {
                let obj = if node < 0 { hint } else { order[m] };
                if node >= 0 && obj == hint {
                    continue;
                }
                let s = 64 * obj as usize;
                if dirs[j + 2] == 0.0 {
                    continue;
                }
                let t = (sf[s + 2] - pos[j + 2]) / dirs[j + 2];
                if t > 1e-9 && (t < best || (t == best && obj < id)) {
                    let x = pos[j] - sf[s] + t * dirs[j];
                    let y = pos[j + 1] - sf[s + 1] + t * dirs[j + 1];
                    if x * x + y * y <= sf[s + 14] * sf[s + 14] {
                        best = t;
                        id = obj;
                    }
                }
            }
            node += 1;
        }
        dist[i] = best;
        ids[i] = id;
        hint = id;
    }
    1
}

#[no_mangle]
pub unsafe extern "C" fn om_turn(
    v: *const f64,
    nv: usize,
    a: *const f64,
    na: usize,
    b: *const f64,
    nb: usize,
    count: *const i64,
    n: usize,
    status: *const i64,
    ns: usize,
    hit: *const i64,
    nh: usize,
    tir: *const u8,
    nt: usize,
    si: *const i64,
    nsi: usize,
    total: *mut i64,
    nr: usize,
    dst: *mut f64,
    nd: usize,
) -> i32 {
    let (v, a, b) = (input(v, nv), input(a, na), input(b, nb));
    let (count, status, hit) = (input(count, n), input(status, ns), input(hit, nh));
    let (tir, si) = (input(tir, nt), input(si, nsi));
    let (total, dst) = (output(total, nr), output(dst, nd));
    for i in 0..n {
        let k = hit[i] as usize;
        let j = 3 * i;
        let reflected = tir[i] != 0
            || (k < nsi / 15 && matches!(status[i], 0 | 12) && matches!(si[15 * k], 1 | 10));
        total[i] = count[i] + reflected as i64;
        let (mut x, mut y, mut z) = (v[j], v[j + 1], v[j + 2]);
        let (mut u, mut w, mut r) = (b[j], b[j + 1], b[j + 2]);
        if reflected {
            u -= a[j];
            w -= a[j + 1];
            r -= a[j + 2];
        }
        let mut scale = x * u + y * w + z * r;
        if reflected {
            let mm = u * u + w * w + r * r;
            scale = if mm > 0.0 { 2.0 * scale / mm } else { 0.0 };
        }
        x -= scale * u;
        y -= scale * w;
        z -= scale * r;
        let norm = (x * x + y * y + z * z).sqrt();
        dst[j] = if norm > 0.0 { x / norm } else { v[j] };
        dst[j + 1] = if norm > 0.0 { y / norm } else { v[j + 1] };
        dst[j + 2] = if norm > 0.0 { z / norm } else { v[j + 2] };
    }
    1
}

#[no_mangle]
pub unsafe extern "C" fn om_field(
    pts: *const f64,
    len: usize,
    q: *const f64,
    nq: usize,
    p: *const f64,
    np: usize,
    opl: *const f64,
    n: usize,
    mat: *const f64,
    nm: usize,
    c: *const f64,
    nc: usize,
    k: f64,
    e: *mut f64,
    ne: usize,
    de: *mut f64,
    nd: usize,
) -> i32 {
    let (pts, q, p) = (input(pts, len), input(q, nq), input(p, np));
    let (opl, mat, c) = (input(opl, n), input(mat, nm), input(c, nc));
    let (e, de) = (output(e, ne), output(de, nd));
    for j in 0..len / 2 {
        let (mut er, mut ei, mut xr, mut xi, mut yr, mut yi) = (0., 0., 0., 0., 0., 0.);
        for i in 0..n {
            let (a, m) = (2 * i, 8 * i);
            let x = pts[2 * j] - q[a];
            let y = pts[2 * j + 1] - q[a + 1];
            let gx = mat[m] * x + mat[m + 2] * y;
            let hx = mat[m + 1] * x + mat[m + 3] * y;
            let gy = mat[m + 2] * x + mat[m + 6] * y;
            let hy = mat[m + 3] * x + mat[m + 7] * y;
            let phase = k * ((opl[i] + p[a] * x + p[a + 1] * y) + 0.5 * (gx * x + gy * y));
            let amp = (-k * (0.5 * (hx * x + hy * y))).exp();
            let (sin, cos) = phase.sin_cos();
            let re = amp * cos;
            let im = amp * sin;
            let tr = c[a] * re - c[a + 1] * im;
            let ti = c[a] * im + c[a + 1] * re;
            er += tr;
            ei += ti;
            xr += tr * (gx + p[a]) - ti * hx;
            xi += tr * hx + ti * (gx + p[a]);
            yr += tr * (gy + p[a + 1]) - ti * hy;
            yi += tr * hy + ti * (gy + p[a + 1]);
        }
        e[2 * j] = er;
        e[2 * j + 1] = ei;
        de[4 * j] = -k * xi;
        de[4 * j + 1] = k * xr;
        de[4 * j + 2] = -k * yi;
        de[4 * j + 3] = k * yr;
    }
    1
}
