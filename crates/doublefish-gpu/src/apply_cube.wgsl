// Port of src/DoubleFish.Core/Color/Cuda/ApplyCube.cu (kernel `applyCube`): a .cube table on one developed
// frame, CubeLut.SampleTetrahedral and the rounding of CinemaRawDevelopmentSession.WritePlanarFrame.
//
// The CUDA kernel repeats the processor operation for operation in double precision. WGSL has no double
// precision, and doing every operation with whole numbers costs more than the processor road. So the
// kernel is built like build_map.wgsl:
// - the steps that depend on one 16-bit sample alone (scale, divide by DOMAIN_MAX, clamp, multiply by the
//   grid, split into a cell and a weight) are done by the processor, in double precision, once for each
//   of the 65536 codes of each channel, and read here from a table;
// - the interpolation is done with unevaluated sums of two f32 ("double-single", about 2^-46 relative).
//   That is not the processor's double, but it differs from it by far less than one part in 10^9 of a
//   16-bit code, so the rounded code is the processor's unless the value lies within `margin` of the
//   middle between two codes. Those pixel pairs are named in `flags`, and the processor computes them.
//   Measured on an RTX 5080 (Vulkan) with the margin set to zero: 0 of 49.5 million words differ
//   (tests/cube_lut.rs of doublefish-gpu prints the count), so the margin of 2e-6 code is a wide one.
//
// source, output: packed 16-bit R, G, B of the same size, two pixels (three u32) per invocation.

struct Params {
    size: u32,          // grid points per axis
    pixels: u32,
    row_stride: u32,    // invocations per dispatch row
    capacity: u32,      // entries of flags.pairs
    zero: u32,          // always 0; see exact()
    patch_count: u32,
    margin: f32,        // in 16-bit codes
    padding: u32,
}

struct Flags {
    count: atomic<u32>,
    // Four words per entry: the pixel pair, then its three source words.
    pairs: array<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> source: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
// For each channel (red, green, blue) and each 16-bit code: the grid cell, and the weight within it.
@group(0) @binding(3) var<storage, read> cells: array<u32>;
@group(0) @binding(4) var<storage, read> weights: array<vec2<f32>>;
// The table's rows of R, G, B in file order (red changes fastest), each value a double-single.
@group(0) @binding(5) var<storage, read> table: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> flags: Flags;
// The processor's three output words for each flagged pair, in the order of flags.pairs.
@group(0) @binding(7) var<storage, read> patches: array<u32>;

// Returns its argument; see project.wgsl. It pins every intermediate down as one rounded f32, without
// which the exact sums and products below are not exact.
fn exact(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.zero);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = exact(a + b);
    let bb = exact(s - a);
    return vec2<f32>(s, exact(exact(a - exact(s - bb)) + exact(b - bb)));
}

// For |a| >= |b|.
fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = exact(a + b);
    return vec2<f32>(s, exact(b - exact(s - a)));
}

fn two_product(a: f32, b: f32) -> vec2<f32> {
    let p = exact(a * b);
    let ca = exact(4097.0 * a);
    let a_hi = exact(ca - exact(ca - a));
    let a_lo = exact(a - a_hi);
    let cb = exact(4097.0 * b);
    let b_hi = exact(cb - exact(cb - b));
    let b_lo = exact(b - b_hi);
    let e1 = exact(exact(a_hi * b_hi) - p);
    let e2 = exact(e1 + exact(a_hi * b_lo));
    let e3 = exact(e2 + exact(a_lo * b_hi));
    return vec2<f32>(p, exact(e3 + exact(a_lo * b_lo)));
}

fn add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    var s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    s = quick_two_sum(s.x, exact(s.y + t.x));
    return quick_two_sum(s.x, exact(s.y + t.y));
}

fn sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return add(a, vec2<f32>(-b.x, -b.y));
}

fn mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = two_product(a.x, b.x);
    let cross = exact(exact(a.x * b.y) + exact(a.y * b.x));
    return quick_two_sum(p.x, exact(p.y + cross));
}

fn mul_f(a: vec2<f32>, b: f32) -> vec2<f32> {
    let p = two_product(a.x, b);
    return quick_two_sum(p.x, exact(p.y + exact(a.y * b)));
}

fn less(a: vec2<f32>, b: vec2<f32>) -> bool {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

struct Pixel {
    codes: vec3<u32>,
    uncertain: bool,
}

fn apply_pixel(rgb: vec3<u32>) -> Pixel {
    let size = params.size;
    let corner = (cells[131072u + rgb.z] * size + cells[65536u + rgb.y]) * size + cells[rgb.x];
    var first = weights[rgb.x];
    var middle = weights[65536u + rgb.y];
    var last = weights[131072u + rgb.z];
    var first_stride = 1u;
    var middle_stride = size;
    var last_stride = size * size;
    // Sorted so that the largest weight comes first. Where two weights are equal to 48 bits the order may
    // differ from the processor's; the interpolation is continuous there, so the value does not.
    if (less(first, middle)) {
        let w = first; first = middle; middle = w;
        let s = first_stride; first_stride = middle_stride; middle_stride = s;
    }
    if (less(middle, last)) {
        let w = middle; middle = last; last = w;
        let s = middle_stride; middle_stride = last_stride; last_stride = s;
    }
    if (less(first, middle)) {
        let w = first; first = middle; middle = w;
        let s = first_stride; first_stride = middle_stride; middle_stride = s;
    }

    let a = 3u * corner;
    let b = 3u * (corner + first_stride);
    let c = 3u * (corner + first_stride + middle_stride);
    let d = 3u * (corner + first_stride + middle_stride + last_stride);
    let wa = sub(vec2<f32>(1.0, 0.0), first);
    let wb = sub(first, middle);
    let wc = sub(middle, last);
    var codes = vec3<u32>(0u);
    var uncertain = false;
    for (var channel = 0u; channel < 3u; channel++) {
        var value = add(add(add(mul(table[a + channel], wa), mul(table[b + channel], wb)), mul(table[c + channel], wc)),
                        mul(table[d + channel], last));
        if (value.x < 0.0) {
            value = vec2<f32>(0.0, 0.0);
        } else if (value.x > 1.0 || (value.x == 1.0 && value.y > 0.0)) {
            value = vec2<f32>(1.0, 0.0);
        }
        // rint(value * 65535): the floor of the value plus a half, away from the ties (which are flagged).
        let scaled = add(mul_f(value, 65535.0), vec2<f32>(0.5, 0.0));
        let below = floor(scaled.x);
        let fraction = exact(scaled.x - below);
        var whole = i32(below);
        if (fraction == 0.0 && scaled.y < 0.0) {
            whole -= 1;
        }
        let t = exact(fraction + scaled.y);
        if (min(abs(t), abs(exact(1.0 - t))) < params.margin) {
            uncertain = true;
        }
        codes[channel] = u32(clamp(whole, 0, 65535));
    }
    return Pixel(codes, uncertain);
}

fn invocation(id: vec3<u32>) -> u32 {
    return id.y * params.row_stride + id.x;
}

@compute @workgroup_size(256)
fn apply_cube(@builtin(global_invocation_id) id: vec3<u32>) {
    let pair = invocation(id);
    if (id.x >= params.row_stride || 2u * pair >= params.pixels) {
        return;
    }

    let second = 2u * pair + 1u < params.pixels;
    let s0 = source[3u * pair];
    let s1 = source[3u * pair + 1u];
    var s2 = 0u;
    if (second) {
        s2 = source[3u * pair + 2u];
    }
    let p0 = apply_pixel(vec3<u32>(s0 & 0xffffu, s0 >> 16u, s1 & 0xffffu));
    var p1 = Pixel(vec3<u32>(0u), false);
    if (second) {
        p1 = apply_pixel(vec3<u32>(s1 >> 16u, s2 & 0xffffu, s2 >> 16u));
    }
    output[3u * pair] = p0.codes.x | (p0.codes.y << 16u);
    output[3u * pair + 1u] = p0.codes.z | (p1.codes.x << 16u);
    output[3u * pair + 2u] = p1.codes.y | (p1.codes.z << 16u);

    if (p0.uncertain || p1.uncertain) {
        let slot = atomicAdd(&flags.count, 1u);
        if (slot < params.capacity) {
            flags.pairs[4u * slot] = pair;
            flags.pairs[4u * slot + 1u] = s0;
            flags.pairs[4u * slot + 2u] = s1;
            flags.pairs[4u * slot + 3u] = s2;
        }
    }
}

// Writes the words the processor computed for the flagged pairs.
@compute @workgroup_size(256)
fn patch_cube(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = invocation(id);
    if (id.x >= params.row_stride || index >= params.patch_count) {
        return;
    }
    let pair = flags.pairs[4u * index];
    output[3u * pair] = patches[3u * index];
    output[3u * pair + 1u] = patches[3u * index + 1u];
    output[3u * pair + 2u] = patches[3u * index + 2u];
}
