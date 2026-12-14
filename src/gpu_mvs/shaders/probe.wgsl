// A one-thread job: the pacer times it to see whether another program is using the GPU.
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn probe() {
    out[0] = out[0] + 1u;
}
