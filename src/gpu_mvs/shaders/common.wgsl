// Shared helpers: an integer hash and a uniform random number per (key, seed).

fn hash_u32(x: u32) -> u32 {
    var v = x;
    v = v ^ (v >> 16u);
    v = v * 0x7feb352du;
    v = v ^ (v >> 15u);
    v = v * 0x846ca68bu;
    v = v ^ (v >> 16u);
    return v;
}

// Uniform in [0, 1).
fn rand01(key: u32) -> f32 {
    return f32(hash_u32(key)) * (1.0 / 4294967296.0);
}
