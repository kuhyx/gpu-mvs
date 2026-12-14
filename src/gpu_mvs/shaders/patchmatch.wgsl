// PatchMatch multi-view stereo. One plane hypothesis (depth z, unit normal n, camera frame)
// per reference pixel. Cost = mean over neighbour views of (1 - NCC) on a square window,
// where each neighbour is sampled through the plane-induced homography H = A + b m^T / c.
//
// Pixel centres are at continuous coordinates (x + 0.5, y + 0.5). Ray of a pixel:
// r = K^-1 p~ = ((x - cx) / fx, (y - cy) / fy, 1); point on the plane: X = z r; plane
// constant c = z (n . r); m = K^-T n, so that m . p~ = n . r.

struct Params {
    width: u32,
    height: u32,
    n_nb: u32,
    radius: u32,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
    dmin: f32,
    dmax: f32,
    parity: u32,
    samples: u32,
    seed: u32,
    row0: u32,  // first row of this job (a job can cover one block of tiles)
    col0: u32,  // first column of this job (sweep: first thread column, see sweep)
    stride: u32,  // window stride: 2 reads every other pixel of the window
};

@group(0) @binding(0) var<storage, read> P: Params;
@group(0) @binding(1) var<storage, read> ref_img: array<f32>;
@group(0) @binding(2) var<storage, read> nb_img: array<f32>;
// Per neighbour: offset into nb_img, width, height, unused.
@group(0) @binding(3) var<storage, read> nb_meta: array<u32>;
// Per neighbour: A (row-major 3x3) then b (3), see patchmatch.py.
@group(0) @binding(4) var<storage, read> nb_mat: array<f32>;
// Sparse depth seeds per pixel (0 = none).
@group(0) @binding(5) var<storage, read> seed: array<f32>;
@group(0) @binding(6) var<storage, read_write> depth: array<f32>;
@group(0) @binding(7) var<storage, read_write> normal: array<f32>;
@group(0) @binding(8) var<storage, read_write> cost: array<f32>;

fn rnd(p: u32, k: u32) -> f32 {
    return rand01((p * 64u + k) ^ P.seed);
}

// Ray through continuous pixel coordinates (qx, qy), with z = 1.
fn ray(qx: f32, qy: f32) -> vec3<f32> {
    return vec3<f32>((qx - P.cx) / P.fx, (qy - P.cy) / P.fy, 1.0);
}

fn facing(n: vec3<f32>, r: vec3<f32>) -> vec3<f32> {
    let v = normalize(n);
    if (dot(v, r) >= 0.0) {
        return -v;
    }
    return v;
}

// Bilinear sample of neighbour image `off` (size w x h) at continuous (u, v).
// Returns -1 when the sample falls outside the image.
fn sample_nb(off: u32, w: u32, h: u32, u: f32, v: f32) -> f32 {
    let fu = u - 0.5;
    let fv = v - 0.5;
    if (fu < 0.0 || fv < 0.0 || fu > f32(w - 1u) || fv > f32(h - 1u)) {
        return -1.0;
    }
    let x0 = floor(fu);
    let y0 = floor(fv);
    let ax = fu - x0;
    let ay = fv - y0;
    let xi = u32(x0);
    let yi = u32(y0);
    let x1 = min(xi + 1u, w - 1u);
    let y1 = min(yi + 1u, h - 1u);
    let top = nb_img[off + yi * w + xi] * (1.0 - ax) + nb_img[off + yi * w + x1] * ax;
    let bot = nb_img[off + y1 * w + xi] * (1.0 - ax) + nb_img[off + y1 * w + x1] * ax;
    return top * (1.0 - ay) + bot * ay;
}

// 1 - NCC of the window around (px, py) against neighbour j; 1 if the window is invalid.
fn window_cost(j: u32, px: u32, py: u32, m: vec3<f32>, c: f32) -> f32 {
    let off = nb_meta[4u * j];
    let w = nb_meta[4u * j + 1u];
    let h = nb_meta[4u * j + 2u];
    let a = 12u * j;
    let r = i32(P.radius);
    let s = i32(P.stride);
    var n = 0.0;
    var sa = 0.0;
    var sb = 0.0;
    var saa = 0.0;
    var sbb = 0.0;
    var sab = 0.0;
    for (var dy: i32 = -r; dy <= r; dy = dy + s) {
        for (var dx: i32 = -r; dx <= r; dx = dx + s) {
            // A window that leaves the reference image is invalid (clamping would repeat edge
            // pixels, which matches too easily).
            let rx = i32(px) + dx;
            let ry = i32(py) + dy;
            if (rx < 0 || ry < 0 || rx >= i32(P.width) || ry >= i32(P.height)) {
                return 1.0;
            }
            let qx = f32(rx) + 0.5;
            let qy = f32(ry) + 0.5;
            let t = (m.x * qx + m.y * qy + m.z) / c;
            let hz = nb_mat[a + 6u] * qx + nb_mat[a + 7u] * qy + nb_mat[a + 8u] + nb_mat[a + 11u] * t;
            if (hz <= 1e-9) {
                return 1.0;
            }
            let hx = nb_mat[a] * qx + nb_mat[a + 1u] * qy + nb_mat[a + 2u] + nb_mat[a + 9u] * t;
            let hy = nb_mat[a + 3u] * qx + nb_mat[a + 4u] * qy + nb_mat[a + 5u] + nb_mat[a + 10u] * t;
            let bv = sample_nb(off, w, h, hx / hz, hy / hz);
            if (bv < 0.0) {
                return 1.0;
            }
            let av = ref_img[u32(ry) * P.width + u32(rx)];
            n = n + 1.0;
            sa = sa + av;
            sb = sb + bv;
            saa = saa + av * av;
            sbb = sbb + bv * bv;
            sab = sab + av * bv;
        }
    }
    let va = saa - sa * sa / n;
    let vb = sbb - sb * sb / n;
    if (va <= 1e-4 * n || vb <= 1e-4 * n) {
        return 1.0;
    }
    let cov = sab - sa * sb / n;
    return 1.0 - cov / sqrt(va * vb);
}

// Cost of the plane (z, n) at pixel (px, py): the mean of the best half of the neighbour costs
// (rounded up). A neighbour that does not see the window, or cannot match it, costs 1, so a
// plane that a few neighbours agree with is kept even when other views are occluded.
fn plane_cost(px: u32, py: u32, z: f32, n: vec3<f32>) -> f32 {
    let c = z * dot(n, ray(f32(px) + 0.5, f32(py) + 0.5));
    if (abs(c) < 1e-12) {
        return 1.0;
    }
    let m = vec3<f32>(n.x / P.fx, n.y / P.fy, n.z - P.cx / P.fx * n.x - P.cy / P.fy * n.y);
    var costs: array<f32, 16>;
    let k = min(P.n_nb, 16u);
    for (var j: u32 = 0u; j < k; j = j + 1u) {
        costs[j] = window_cost(j, px, py, m, c);
    }
    // Insertion sort, ascending.
    for (var i: u32 = 1u; i < k; i = i + 1u) {
        let v = costs[i];
        var j = i;
        while (j > 0u && costs[j - 1u] > v) {
            costs[j] = costs[j - 1u];
            j = j - 1u;
        }
        costs[j] = v;
    }
    // Best half, but at least two neighbours must agree when there are two or more.
    let best = select(k, max(2u, (k + 1u) / 2u), k >= 2u);
    var total = 0.0;
    for (var i: u32 = 0u; i < best; i = i + 1u) {
        total = total + costs[i];
    }
    return total / f32(best);
}

fn consider(px: u32, py: u32, z: f32, n: vec3<f32>,
            best_z: ptr<function, f32>, best_n: ptr<function, vec3<f32>>, best_c: ptr<function, f32>) {
    if (!(z >= P.dmin && z <= P.dmax)) {
        return;
    }
    let c = plane_cost(px, py, z, n);
    if (c < *best_c) {
        *best_c = c;
        *best_z = z;
        *best_n = n;
    }
}

@compute @workgroup_size(16, 16, 1)
fn init_state(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x + P.col0;
    let y = gid.y + P.row0;
    if (x >= P.width || y >= P.height) {
        return;
    }
    let p = y * P.width + x;
    let r = normalize(ray(f32(x) + 0.5, f32(y) + 0.5));
    var z = seed[p];
    if (z <= 0.0) {
        // Uniform in inverse depth, the usual prior for depth ranges.
        let inv = mix(1.0 / P.dmax, 1.0 / P.dmin, rnd(p, 0u));
        z = 1.0 / inv;
    }
    let jit = vec3<f32>(rnd(p, 1u), rnd(p, 2u), rnd(p, 3u)) * 2.0 - 1.0;
    let n = facing(-r + 0.6 * normalize(jit + vec3<f32>(1e-6)), r);
    depth[p] = z;
    normal[3u * p] = n.x;
    normal[3u * p + 1u] = n.y;
    normal[3u * p + 2u] = n.z;
    cost[p] = plane_cost(x, y, z, n);
}

// One checkerboard half-sweep: pixels with (x + y) % 2 == parity. They read only the other
// colour (not written in this dispatch) and their own state, so there are no races.
// Thread column i of row y runs pixel x = 2 i + (y + parity) % 2, so the dispatch is half the
// image wide and no thread idles (with one thread per pixel, half of each warp would wait).
@compute @workgroup_size(16, 16, 1)
fn sweep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let y = gid.y + P.row0;
    let x = 2u * (gid.x + P.col0) + ((y + P.parity) & 1u);
    if (x >= P.width || y >= P.height) {
        return;
    }
    let p = y * P.width + x;
    let rp = ray(f32(x) + 0.5, f32(y) + 0.5);
    var best_z = depth[p];
    var best_n = vec3<f32>(normal[3u * p], normal[3u * p + 1u], normal[3u * p + 2u]);
    var best_c = cost[p];

    // Spatial propagation: plane of a 4-neighbour, moved to this pixel along its own ray.
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        var qx = i32(x);
        var qy = i32(y);
        if (k == 0u) {
            qx = qx - 1;
        } else if (k == 1u) {
            qx = qx + 1;
        } else if (k == 2u) {
            qy = qy - 1;
        } else {
            qy = qy + 1;
        }
        if (qx < 0 || qy < 0 || qx >= i32(P.width) || qy >= i32(P.height)) {
            continue;
        }
        let q = u32(qy) * P.width + u32(qx);
        let zq = depth[q];
        if (zq <= 0.0) {
            continue;
        }
        let nq = vec3<f32>(normal[3u * q], normal[3u * q + 1u], normal[3u * q + 2u]);
        let den = dot(nq, rp);
        if (abs(den) < 1e-9) {
            continue;
        }
        let zp = zq * dot(nq, ray(f32(qx) + 0.5, f32(qy) + 0.5)) / den;
        consider(x, y, zp, nq, &best_z, &best_n, &best_c);
    }

    // Random search: perturbations of the current best with halving steps.
    let span = P.dmax - P.dmin;
    var s = 1.0;
    for (var i: u32 = 0u; i < P.samples; i = i + 1u) {
        let k = 4u + 4u * i;
        let dz = (2.0 * rnd(p, k) - 1.0) * 0.5 * s * span;
        let z = clamp(best_z + dz, P.dmin, P.dmax);
        let jit = vec3<f32>(rnd(p, k + 1u), rnd(p, k + 2u), rnd(p, k + 3u)) * 2.0 - 1.0;
        let n = facing(best_n + 0.5 * s * jit, rp);
        consider(x, y, z, n, &best_z, &best_n, &best_c);
        s = s * 0.5;
    }

    depth[p] = best_z;
    normal[3u * p] = best_n.x;
    normal[3u * p + 1u] = best_n.y;
    normal[3u * p + 2u] = best_n.z;
    cost[p] = best_c;
}
