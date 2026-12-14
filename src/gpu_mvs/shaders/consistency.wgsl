// Geometric consistency for one reference / neighbour pair. A reference pixel is projected
// into the neighbour, the neighbour's depth there is back-projected into the reference, and
// the pixel counts as consistent when it lands within max_px of the start and its depth agrees
// within max_rel. Accumulates the consistent reprojected depths and their count per pixel.
//
// Layout: X_nb = R X_ref + t, with R row-major (rot) and t (t0, t1, t2).

struct Pair {
    width: u32,
    height: u32,
    nb_width: u32,
    nb_height: u32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    nfx: f32,
    nfy: f32,
    ncx: f32,
    ncy: f32,
    max_px: f32,
    max_rel: f32,
    rot: array<f32, 9>,
    t: array<f32, 3>,
    col0: u32,  // first column of this job (a job can cover one block of tiles)
    row0: u32,
};

@group(0) @binding(0) var<storage, read> Q: Pair;
@group(0) @binding(1) var<storage, read> depth_ref: array<f32>;
@group(0) @binding(2) var<storage, read> depth_nb: array<f32>;
@group(0) @binding(3) var<storage, read_write> acc_sum: array<f32>;
@group(0) @binding(4) var<storage, read_write> acc_cnt: array<f32>;

fn rot_apply(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        Q.rot[0] * v.x + Q.rot[1] * v.y + Q.rot[2] * v.z,
        Q.rot[3] * v.x + Q.rot[4] * v.y + Q.rot[5] * v.z,
        Q.rot[6] * v.x + Q.rot[7] * v.y + Q.rot[8] * v.z,
    );
}

// R^T v
fn rot_apply_t(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        Q.rot[0] * v.x + Q.rot[3] * v.y + Q.rot[6] * v.z,
        Q.rot[1] * v.x + Q.rot[4] * v.y + Q.rot[7] * v.z,
        Q.rot[2] * v.x + Q.rot[5] * v.y + Q.rot[8] * v.z,
    );
}

@compute @workgroup_size(16, 16, 1)
fn pair(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + Q.col0;
    let y = gid.y + Q.row0;
    if (x >= Q.width || y >= Q.height) {
        return;
    }
    let p = y * Q.width + x;
    let d = depth_ref[p];
    if (d <= 0.0) {
        return;
    }
    let xr = vec3<f32>((f32(x) + 0.5 - Q.cx) / Q.fx * d, (f32(y) + 0.5 - Q.cy) / Q.fy * d, d);
    let t = vec3<f32>(Q.t[0], Q.t[1], Q.t[2]);
    let xn = rot_apply(xr) + t;
    if (xn.z <= 0.0) {
        return;
    }
    let u = Q.nfx * xn.x / xn.z + Q.ncx;
    let v = Q.nfy * xn.y / xn.z + Q.ncy;
    if (u < 0.0 || v < 0.0 || u >= f32(Q.nb_width) || v >= f32(Q.nb_height)) {
        return;
    }
    let dn = depth_nb[u32(v) * Q.nb_width + u32(u)];
    if (dn <= 0.0) {
        return;
    }
    // Back-project the neighbour point (continuous coordinates u, v) at depth dn.
    let xj = vec3<f32>((u - Q.ncx) / Q.nfx * dn, (v - Q.ncy) / Q.nfy * dn, dn);
    let back = rot_apply_t(xj - t);
    if (back.z <= 0.0) {
        return;
    }
    let ur = Q.fx * back.x / back.z + Q.cx;
    let vr = Q.fy * back.y / back.z + Q.cy;
    let err = distance(vec2<f32>(ur, vr), vec2<f32>(f32(x) + 0.5, f32(y) + 0.5));
    if (err > Q.max_px) {
        return;
    }
    if (abs(back.z - d) / d > Q.max_rel) {
        return;
    }
    acc_sum[p] = acc_sum[p] + back.z;
    acc_cnt[p] = acc_cnt[p] + 1.0;
}
