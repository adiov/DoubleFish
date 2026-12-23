// Port of src/DoubleFish.Core/Remap/Cuda/ProjectRgb.cu (kernels `project`, `projectYuv`, `projectPackedRgb24`,
// `projectDpxRgb16` and `projectYuv444p10`; the last sums in double precision, which is done here with
// whole numbers, see `soft_add`).
//
// 16-bit words live in u32 storage arrays, two per element (little-endian, as on the host). One invocation
// writes complete u32 words, so no two invocations touch the same output word.
// The order of every floating-point operation follows the CUDA kernel, which was built with --fmad=false.

struct Params {
    width: u32,
    height: u32,
    in_plane: u32,      // width * height
    out_plane: u32,     // output pixels (all eyes)
    out_elements: u32,  // 3 * out_plane
    row_stride: u32,    // invocations per dispatch row
    packed: u32,        // source is one R, G, B triple per pixel (projectYuv only)
    packing_matrix: u32,
    packing_full_range: u32,
    inv_65535: f32,     // (float)(1.0f / 65535.0f), computed on the host
    zero: u32,          // always 0; see exact()
    packing_shift: u32, // native encoder words use the high ten bits, FFmpeg yuv444p10 uses the low ten
    eye_gains: vec3<f32>,  // R, G, B gains of the right half of each output row (projectYuv only)
    eye_match_width: u32,  // pixels of an output row, or 0 without gains
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> source: array<u32>;
// MapSample, 8 bytes: x = column (i16) | row (i16) << 16; y = phaseX | phaseY << 8 | opacity << 16.
@group(0) @binding(2) var<storage, read> map: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<u32>;
// projectYuv: three rows of four 2^30-scaled 64-bit integers, each as (low, high).
@group(0) @binding(5) var<storage, read> matrix: array<vec2<u32>>;
// projectDpxRgb16: DpxSample, three floats per output pixel (x, y, opacity).
@group(0) @binding(6) var<storage, read> dpx_map: array<f32>;

// Returns its argument. The exclusive-or with a value the compiler cannot know pins the argument down as
// one rounded f32, so the compiler can neither merge the multiplication that produced it with a following
// addition into a fused multiply-add (the CUDA kernels are built with --fmad=false) nor regroup the
// additions around it.
//
// Do not add it mechanically to every sum. Measured on an RTX 5080 (Vulkan): guarding the running sum
// `column_sum + product` in sample_channel makes one word in about 3000 differ from the reference, for a
// reason not yet understood; the running sums are therefore left as they were when they passed on both
// Vulkan and Metal, and only the grouped final additions are guarded.
fn exact(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.zero);
}

// The product a * b as an unevaluated sum (Dekker's algorithm): x + y is the exact product.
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

// The sum a + b as an unevaluated sum (Knuth): x + y is the exact sum.
fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = exact(a + b);
    let bb = exact(s - a);
    return vec2<f32>(s, exact(exact(a - exact(s - bb)) + exact(b - bb)));
}

// a * b + c with one rounding, as CUDA's fmaf and __fmaf_rn. WGSL's fma may round the product first, so
// the result is built from exact pieces (Boldo and Melquiond, "Emulation of a FMA and correctly rounded
// sums: proved algorithms using rounding to odd"): the low parts are added with rounding to odd, which
// makes the last addition round as the exact sum would.
fn fused(a: f32, b: f32, c: f32) -> f32 {
    let u = two_product(a, b);
    let t = two_sum(c, u.x);
    let v = two_sum(t.y, u.y);
    var odd = v.x;
    let bits = bitcast<u32>(odd);
    if (v.y != 0.0 && (bits & 1u) == 0u) {
        // Inexact and even: step to the neighbour on the side of the exact value, which is odd.
        odd = bitcast<f32>(select(bits - 1u, bits + 1u, (v.y > 0.0) == (odd > 0.0)));
    }
    return exact(t.x + odd);
}

// a - q * b, exact when q is a neighbour of a / b.
fn division_residual(a: f32, b: f32, q: f32) -> f32 {
    let p = two_product(q, b);
    return exact(exact(a - p.x) - p.y);
}

// a / b rounded to nearest, as CUDA divides. A GPU may divide by multiplying with a reciprocal, which is
// off by one unit in the last place now and then (measured on an RTX 5080 with Vulkan: about 7 % of the
// quotients by 16383). The device's quotient is therefore moved to the neighbour with the smallest exact
// residual. Zero, subnormal, infinite and NaN quotients are returned as the device gives them.
fn divide(a: f32, b: f32) -> f32 {
    var q = exact(a / b);
    let exponent = (bitcast<u32>(q) >> 23u) & 0xffu;
    if (exponent == 0u || exponent == 255u) {
        return q;
    }
    var r = division_residual(a, b, q);
    for (var step = 0; step < 3; step++) {
        if (r == 0.0) {
            break;
        }
        // The error of q has the sign of r / b; a positive one asks for the next larger quotient.
        let larger = (r > 0.0) == (b > 0.0);
        let bits = bitcast<u32>(q);
        let negative = (bits >> 31u) != 0u;
        let neighbour = bitcast<f32>(select(bits - 1u, bits + 1u, larger != negative));
        let r_neighbour = division_residual(a, b, neighbour);
        if (abs(r_neighbour) < abs(r)) {
            q = neighbour;
            r = r_neighbour;
        } else {
            break;
        }
    }
    return q;
}

fn src16_code(index: u32) -> u32 {
    let word = source[index >> 1u];
    return (word >> ((index & 1u) * 16u)) & 0xffffu;
}

fn src16(index: u32) -> f32 {
    return f32(src16_code(index));
}

// One channel of one output pixel as a 16-bit code. `offset` and `step` select the plane or the packed channel.
fn sample_channel(sample: vec2<u32>, offset: u32, step: u32) -> u32 {
    let opacity_code = sample.y >> 16u;
    let column = bitcast<i32>(sample.x << 16u) >> 16u;
    let row = bitcast<i32>(sample.x) >> 16u;
    let weight_x = (sample.y & 0xffu) * 4u;
    let weight_y = ((sample.y >> 8u) & 0xffu) * 4u;
    let width = i32(params.width);
    let height = i32(params.height);
    let interior = column >= 1 && column <= width - 7 && row >= 1 && row <= height - 3;

    var contributions: array<f32, 4>;
    for (var x = 0; x < 4; x++) {
        var column_sum = 0.0;
        let input_x = min(width - 1, max(0, column - 1 + x));
        for (var y = 0; y < 4; y++) {
            let input_y = min(height - 1, max(0, row - 1 + y));
            let product = exact(src16(offset + u32(input_y * width + input_x) * step) * weights[weight_y + u32(y)]);
            column_sum = column_sum + product;
        }
        contributions[x] = exact(column_sum * weights[weight_x + u32(x)]);
    }

    // The same guarded grouping as the RGB24 kernel (sum_columns). Left bare, Metal regrouped these three
    // additions: one code off in about 0.05 % of words on an Apple M4 Pro, while Vulkan kept the order.
    var value = sum_columns(contributions[0], contributions[1], contributions[2], contributions[3], interior);
    if (opacity_code != 65535u) {
        value = exact(value * exact(f32(opacity_code) * params.inv_65535));
    }
    return u32(min(65535.0, max(0.0, value)) + 0.5);
}

fn project_element(element: u32) -> u32 {
    let pixel = element % params.out_plane;
    let channel = element / params.out_plane;
    let sample = map[pixel];
    if ((sample.y >> 16u) == 0u) {
        return 0u;
    }
    let packed = params.packed != 0u;
    return sample_channel(sample, select(channel * params.in_plane, (channel + 1u) % 3u, packed), select(1u, 3u, packed));
}

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride || first >= params.out_elements) {
        return;
    }
    var value = project_element(first);
    if (first + 1u < params.out_elements) {
        value = value | (project_element(first + 1u) << 16u);
    }
    output[word] = value;
}

// ---- 64-bit integers as (low, high), two's complement ----

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = a.x + b.x;
    let carry = select(0u, 1u, low < a.x);
    return vec2<u32>(low, a.y + b.y + carry);
}

// a * b modulo 2^64 for b below 65536.
fn mul64_u16(a: vec2<u32>, b: u32) -> vec2<u32> {
    let p0 = (a.x & 0xffffu) * b;
    let p1 = (a.x >> 16u) * b;
    let low = p0 + (p1 << 16u);
    let carry = select(0u, 1u, low < p0);
    return vec2<u32>(low, a.y * b + (p1 >> 16u) + carry);
}

fn pack444(value: f32, span: f32, offset: f32) -> u32 {
    let code = i32(fused(value, span, offset) + 0.5);
    return u32(min(1023, max(0, code)));
}

fn matrix_code(plane: u32, rgb: vec3<u32>) -> u32 {
    let base = plane * 4u;
    var sum = mul64_u16(matrix[base], rgb.r);
    sum = add64(sum, mul64_u16(matrix[base + 1u], rgb.g));
    sum = add64(sum, mul64_u16(matrix[base + 2u], rgb.b));
    sum = add64(sum, matrix[base + 3u]);
    // Arithmetic shift right by 30; the result fits 32 bits.
    let code = bitcast<i32>((sum.x >> 30u) | (sum.y << 2u));
    return u32(min(1023, max(0, code))) << 6u;
}

fn yuv_pixel(pixel: u32) -> vec3<u32> {
    let sample = map[pixel];
    var rgb = vec3<u32>(0u);
    if ((sample.y >> 16u) != 0u) {
        for (var channel = 0u; channel < 3u; channel++) {
            var offset = ((channel + 2u) % 3u) * params.in_plane;
            var step = 1u;
            if (params.packed != 0u) {
                offset = channel;
                step = 3u;
            }
            rgb[channel] = sample_channel(sample, offset, step);
        }
    }

    // Not in the CUDA kernel: the match of the two eyes, before the conversion to Y'CbCr.
    if (params.eye_match_width != 0u && (pixel % params.eye_match_width) * 2u >= params.eye_match_width) {
        for (var channel = 0u; channel < 3u; channel++) {
            rgb[channel] = u32(min(65535.0, exact(exact(f32(rgb[channel]) * params.eye_gains[channel]) + 0.5)));
        }
    }

    if (params.packing_matrix != 0u) {
        let r = divide(f32(rgb[0]), 65535.0);
        let g = divide(f32(rgb[1]), 65535.0);
        let b = divide(f32(rgb[2]), 65535.0);
        return write_yuv444(r, g, b) << vec3<u32>(params.packing_shift);
    }

    return vec3<u32>(matrix_code(0u, rgb), matrix_code(1u, rgb), matrix_code(2u, rgb));
}

// `writeYuv444` without its shift: normalised R, G, B to 10-bit Y, Cb, Cr codes.
fn write_yuv444(r: f32, g: f32, b: f32) -> vec3<u32> {
    let bt2020 = params.packing_matrix == 9u;
    let kr = exact(select(0.2126, 0.2627, bt2020));
    let kg = exact(select(0.7152, 0.6780, bt2020));
    let kb = exact(select(0.0722, 0.0593, bt2020));
    let luma = fused(b, kb, fused(r, kr, exact(g * kg)));
    let full = params.packing_full_range != 0u;
    let chroma_span = select(896.0, 1022.0, full);
    let y = pack444(luma, select(876.0, 1023.0, full), select(64.0, 0.0, full));
    let cb = pack444(divide(exact(exact(b - luma) * 0.5), exact(1.0 - kb)), chroma_span, 512.0);
    let cr = pack444(divide(exact(exact(r - luma) * 0.5), exact(1.0 - kr)), chroma_span, 512.0);
    return vec3<u32>(y, cb, cr);
}

fn yuv_element(element: u32) -> u32 {
    return yuv_pixel(element % params.out_plane)[element / params.out_plane];
}

@compute @workgroup_size(256)
fn project_yuv(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride) {
        return;
    }
    // On even-sized planes each pixel pair owns one whole word in each plane.
    if ((params.out_plane & 1u) == 0u) {
        if (first >= params.out_plane) {
            return;
        }
        let a = yuv_pixel(first);
        let b = yuv_pixel(first + 1u);
        let plane_words = params.out_plane / 2u;
        output[word] = a.x | (b.x << 16u);
        output[plane_words + word] = a.y | (b.y << 16u);
        output[2u * plane_words + word] = a.z | (b.z << 16u);
        return;
    }
    // With an odd plane size a word straddles the Y/Cb boundary. Assign whole output words
    // to invocations so the tightly packed layout needs neither padding nor shared writes.
    if (first >= params.out_elements) {
        return;
    }
    var value = yuv_element(first);
    if (first + 1u < params.out_elements) {
        value = value | (yuv_element(first + 1u) << 16u);
    }
    output[word] = value;
}

// ---- projectPackedRgb24 ----

fn rgb24_code(sum: f32, mask: u32) -> u32 {
    var value = sum;
    if (mask != 65535u) {
        value = exact(value * exact(f32(mask) * params.inv_65535));
    }
    let rounded16 = u32(min(65535.0, max(0.0, value)) + 0.5) & 0xffffu;
    return min(255u, (rounded16 + 128u) >> 8u);
}

fn sum_columns(a: f32, b: f32, c: f32, d: f32, interior: bool) -> f32 {
    if (interior) {
        return exact(a + b) + exact(c + d);
    }
    return exact(exact(a + b) + c) + d;
}

// One output pixel as red | green << 8 | blue << 16.
fn rgb24_pixel(pixel: u32) -> u32 {
    let sample = map[pixel];
    let opacity_code = sample.y >> 16u;
    if (opacity_code == 0u) {
        return 0u;
    }

    let column = bitcast<i32>(sample.x << 16u) >> 16u;
    let row = bitcast<i32>(sample.x) >> 16u;
    let weight_x = (sample.y & 0xffu) * 4u;
    let weight_y = ((sample.y >> 8u) & 0xffu) * 4u;
    let width = i32(params.width);
    let height = i32(params.height);
    let interior = column >= 1 && column <= width - 7 && row >= 1 && row <= height - 3;
    var row_offsets: array<i32, 4>;
    for (var y = 0; y < 4; y++) {
        row_offsets[y] = 3 * width * min(height - 1, max(0, row - 1 + y));
    }

    var red: array<f32, 4>;
    var green: array<f32, 4>;
    var blue: array<f32, 4>;
    for (var x = 0; x < 4; x++) {
        let offset = 3 * min(width - 1, max(0, column - 1 + x));
        var r = 0.0;
        var g = 0.0;
        var b = 0.0;
        for (var y = 0; y < 4; y++) {
            let at = u32(row_offsets[y] + offset);
            let weight = weights[weight_y + u32(y)];
            r = r + exact(src16(at) * weight);
            g = g + exact(src16(at + 1u) * weight);
            b = b + exact(src16(at + 2u) * weight);
        }
        red[x] = exact(r * weights[weight_x + u32(x)]);
        green[x] = exact(g * weights[weight_x + u32(x)]);
        blue[x] = exact(b * weights[weight_x + u32(x)]);
    }

    return rgb24_code(sum_columns(red[0], red[1], red[2], red[3], interior), opacity_code) |
           (rgb24_code(sum_columns(green[0], green[1], green[2], green[3], interior), opacity_code) << 8u) |
           (rgb24_code(sum_columns(blue[0], blue[1], blue[2], blue[3], interior), opacity_code) << 16u);
}

// Four output pixels are twelve bytes, three whole words: no two invocations write the same word.
@compute @workgroup_size(256)
fn project_packed_rgb24(@builtin(global_invocation_id) id: vec3<u32>) {
    let quad = id.y * params.row_stride + id.x;
    let first = quad * 4u;
    if (id.x >= params.row_stride || first >= params.out_plane) {
        return;
    }
    var pixels = array<u32, 4>(0u, 0u, 0u, 0u);
    for (var k = 0u; k < 4u; k++) {
        if (first + k < params.out_plane) {
            pixels[k] = rgb24_pixel(first + k);
        }
    }
    output[3u * quad] = pixels[0] | (pixels[1] << 24u);
    output[3u * quad + 1u] = (pixels[1] >> 8u) | (pixels[2] << 16u);
    output[3u * quad + 2u] = (pixels[2] >> 16u) | (pixels[3] << 8u);
}

// ---- projectDpxRgb16 ----

fn dpx_weights(fraction: f32) -> array<f32, 4> {
    let first = exact(1.0 + fraction);
    let middle = exact(1.0 - fraction);
    let last = exact(2.0 - fraction);
    return array<f32, 4>(
        exact(exact(exact(exact(5.0 - first) * first) - 8.0) * first) + 4.0,
        exact(exact(exact(fraction - 2.0) * fraction) * fraction) + 1.0,
        exact(exact(exact(middle - 2.0) * middle) * middle) + 1.0,
        exact(exact(exact(exact(5.0 - last) * last) - 8.0) * last) + 4.0);
}

// One plane of one output pixel. The weight total does not depend on the plane.
fn dpx_element(element: u32) -> u32 {
    let pixel = element % params.out_plane;
    let channel = element / params.out_plane;
    let packed = params.packed != 0u;
    let plane_offset = select(channel * params.in_plane, (channel + 1u) % 3u, packed);
    let sample_stride = select(1u, 3u, packed);
    let opacity = dpx_map[3u * pixel + 2u];
    if (!(opacity > 0.0)) {
        return 0u;
    }

    let x = exact(dpx_map[3u * pixel] - 0.5);
    let y = exact(dpx_map[3u * pixel + 1u] - 0.5);
    let first_x = i32(floor(exact(x - 1.0)));
    let first_y = i32(floor(exact(y - 1.0)));
    var wx = dpx_weights(exact(x - floor(x)));
    var wy = dpx_weights(exact(y - floor(y)));
    let width = i32(params.width);
    let height = i32(params.height);
    var total = 0.0;
    var sum = 0.0;
    for (var row = 0; row < 4; row++) {
        var index = min(height - 1, max(0, first_y + row)) * width + min(width - 1, max(0, first_x));
        for (var column = 0; column < 4; column++) {
            let weight = exact(wy[row] * wx[column]);
            total = total + weight;
            sum = sum + exact(src16(plane_offset + u32(index) * sample_stride) * weight);
            // Left-edge columns advance from the original stencil index, like the CPU sampler.
            if (u32(first_x + column + 1) < u32(width)) {
                index++;
            }
        }
    }
    let quotient = divide(sum, total);
    return u32(exact(min(65535.0, max(0.0, quotient)) * opacity)) & 0xffffu;
}

@compute @workgroup_size(256)
fn project_dpx_rgb16(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride || first >= params.out_elements) {
        return;
    }
    var value = dpx_element(first);
    if (first + 1u < params.out_elements) {
        value = value | (dpx_element(first + 1u) << 16u);
    }
    output[word] = value;
}

// ---- projectYuv444p10 ----
//
// The CUDA kernel adds the sixteen taps of each colour in double precision (`__fma_rn` of a 16-bit sample
// and a single-precision weight onto the running sum) and rounds the sum to single precision. WGSL has no
// double precision, so the doubles are kept as whole numbers: a 53-bit mantissa in two u32 and a binary
// exponent. A sample times a weight has at most 40 significant bits, so the product is exact and the fused
// operation is one addition rounded to 53 bits (ties to even), which `soft_add` does bit for bit. Subnormal
// and non-finite doubles do not occur: a weight is a product of two cubic weights, each zero or at least
// 2^-45 in size.

// A double: mantissa * 2^exponent with 2^52 <= mantissa < 2^53 as (low, high), or the mantissa zero.
struct Soft {
    mantissa: vec2<u32>,
    exponent: i32,
    negative: bool,
}

// a << n for n below 64.
fn shl64(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) {
        return a;
    }
    if (n >= 32u) {
        return vec2<u32>(0u, a.x << (n - 32u));
    }
    return vec2<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}

// a >> n for n below 64; the lowest bit of the result is also set when a set bit was shifted out.
fn shr64_sticky(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) {
        return a;
    }
    var result: vec2<u32>;
    var lost: bool;
    if (n == 32u) {
        result = vec2<u32>(a.y, 0u);
        lost = a.x != 0u;
    } else if (n > 32u) {
        let k = n - 32u;
        result = vec2<u32>(a.y >> k, 0u);
        lost = a.x != 0u || (a.y << (32u - k)) != 0u;
    } else {
        result = vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
        lost = (a.x << (32u - n)) != 0u;
    }
    if (lost) {
        result.x = result.x | 1u;
    }
    return result;
}

fn sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

fn less64(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

fn leading_zeros64(a: vec2<u32>) -> u32 {
    if (a.y != 0u) {
        return countLeadingZeros(a.y);
    }
    return 32u + countLeadingZeros(a.x);
}

// (double)code * (double)weight, which is exact, for a code below 65536.
fn soft_product(code: u32, weight: f32) -> Soft {
    let bits = bitcast<u32>(weight);
    let exponent = (bits >> 23u) & 0xffu;
    var mantissa = bits & 0x7fffffu;
    if (exponent != 0u) {
        mantissa = mantissa | 0x800000u;
    }
    let high = (mantissa >> 16u) * code;
    let product = add64(vec2<u32>((mantissa & 0xffffu) * code, 0u), vec2<u32>(high << 16u, high >> 16u));
    if (product.x == 0u && product.y == 0u) {
        return Soft(vec2<u32>(0u, 0u), 0, false);
    }
    let shift = leading_zeros64(product) - 11u;
    return Soft(shl64(product, shift), i32(max(exponent, 1u)) - 150 - i32(shift), (bits >> 31u) != 0u);
}

// a + b rounded to a double, ties to even.
fn soft_add(first: Soft, second: Soft) -> Soft {
    if (first.mantissa.x == 0u && first.mantissa.y == 0u) {
        return second;
    }
    if (second.mantissa.x == 0u && second.mantissa.y == 0u) {
        return first;
    }
    var a = first;
    var b = second;
    if (a.exponent < b.exponent || (a.exponent == b.exponent && less64(a.mantissa, b.mantissa))) {
        a = second;
        b = first;
    }

    // Three more bits below the mantissa: guard, round and one that stands for everything further down.
    let distance = u32(a.exponent - b.exponent);
    let large = shl64(a.mantissa, 3u);
    var small = vec2<u32>(1u, 0u);
    if (distance < 60u) {
        small = shr64_sticky(shl64(b.mantissa, 3u), distance);
    }

    var sum: vec2<u32>;
    var exponent = a.exponent;
    if (a.negative == b.negative) {
        sum = add64(large, small);
        if (sum.y >= 0x1000000u) {
            // A carry beyond 56 bits.
            sum = shr64_sticky(sum, 1u);
            exponent += 1;
        }
    } else {
        sum = sub64(large, small);
        if (sum.x == 0u && sum.y == 0u) {
            return Soft(vec2<u32>(0u, 0u), 0, false);
        }
        let shift = leading_zeros64(sum) - 8u;
        sum = shl64(sum, shift);
        exponent -= i32(shift);
    }

    let below = sum.x & 7u;
    var mantissa = vec2<u32>((sum.x >> 3u) | (sum.y << 29u), sum.y >> 3u);
    if (below > 4u || (below == 4u && (mantissa.x & 1u) != 0u)) {
        mantissa = add64(mantissa, vec2<u32>(1u, 0u));
        if (mantissa.y == 0x200000u) {
            mantissa = vec2<u32>(0u, 0x100000u);
            exponent += 1;
        }
    }
    return Soft(mantissa, exponent, a.negative);
}

// (float)value, ties to even. The sums of this kernel are zero or lie in the normal single-precision range.
fn soft_to_f32(value: Soft) -> f32 {
    if (value.mantissa.x == 0u && value.mantissa.y == 0u) {
        return 0.0;
    }
    // The top 24 of the 53 bits, and the 29 below them.
    var mantissa = (value.mantissa.y << 3u) | (value.mantissa.x >> 29u);
    let below = value.mantissa.x & 0x1fffffffu;
    var exponent = value.exponent + 29;
    if (below > 0x10000000u || (below == 0x10000000u && (mantissa & 1u) != 0u)) {
        mantissa += 1u;
        if (mantissa == 0x1000000u) {
            mantissa = 0x800000u;
            exponent += 1;
        }
    }
    let field = u32(clamp(exponent + 150, 1, 254));
    return bitcast<f32>(select(0u, 0x80000000u, value.negative) | (field << 23u) | (mantissa & 0x7fffffu));
}

fn inner444(x: f32) -> f32 {
    return fused(x, exact(x * exact(x - 2.0)), 1.0);
}

fn outer444(x: f32) -> f32 {
    return fused(x, fused(x, exact(5.0 - x), -8.0), 4.0);
}

fn weights444(fraction: f32) -> array<f32, 4> {
    return array<f32, 4>(
        outer444(exact(1.0 + fraction)), inner444(fraction), inner444(exact(1.0 - fraction)), outer444(exact(2.0 - fraction)));
}

fn rgb444_channel(sum: Soft, total: f32, opacity: f32) -> f32 {
    let code = u32(min(65535.0, max(0.0, divide(soft_to_f32(sum), total))));
    return exact(divide(f32(code), 65535.0) * opacity);
}

// One output pixel as 10-bit Y, Cb, Cr codes in the low bits.
fn yuv444_pixel(pixel: u32) -> vec3<u32> {
    let sample_x = dpx_map[3u * pixel];
    let sample_y = dpx_map[3u * pixel + 1u];
    let opacity = dpx_map[3u * pixel + 2u];
    let width = i32(params.width);
    let height = i32(params.height);
    if (!(opacity > 0.0) ||
        !(sample_x >= 0.0 && sample_x <= f32(width) && sample_y >= 0.0 && sample_y <= f32(height))) {
        return vec3<u32>(select(64u, 0u, params.packing_full_range != 0u), 512u, 512u);
    }

    let x = exact(sample_x - 0.5);
    let y = exact(sample_y - 0.5);
    let floor_x = floor(x);
    let floor_y = floor(y);
    let first_x = i32(floor_x) - 1;
    let first_y = i32(floor_y) - 1;
    var wx = weights444(exact(x - floor_x));
    var wy = weights444(exact(y - floor_y));
    let packed = params.packed != 0u;
    // Planes in G, B, R order, or one R, G, B triple per pixel.
    let sample_stride = select(1u, 3u, packed);
    let green_offset = select(0u, 1u, packed);
    let blue_offset = select(params.in_plane, 2u, packed);
    let red_offset = select(2u * params.in_plane, 0u, packed);

    var total = 0.0;
    var green = Soft(vec2<u32>(0u, 0u), 0, false);
    var blue = green;
    var red = green;
    // Taps outside the picture are left out.
    for (var tap_y = 0; tap_y < 4; tap_y++) {
        let row = first_y + tap_y;
        if (row < 0 || row >= height) {
            continue;
        }
        for (var tap_x = 0; tap_x < 4; tap_x++) {
            let column = first_x + tap_x;
            if (column < 0 || column >= width) {
                continue;
            }
            let index = u32(row * width + column) * sample_stride;
            let weight = exact(wy[tap_y] * wx[tap_x]);
            total = total + weight;
            green = soft_add(green, soft_product(src16_code(green_offset + index), weight));
            blue = soft_add(blue, soft_product(src16_code(blue_offset + index), weight));
            red = soft_add(red, soft_product(src16_code(red_offset + index), weight));
        }
    }

    return write_yuv444(rgb444_channel(red, total, opacity), rgb444_channel(green, total, opacity),
                        rgb444_channel(blue, total, opacity));
}

fn yuv444_element(element: u32) -> u32 {
    return yuv444_pixel(element % params.out_plane)[element / params.out_plane];
}

@compute @workgroup_size(256)
fn project_yuv444p10(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride) {
        return;
    }
    // On even-sized planes each pixel pair owns one whole word in each plane.
    if ((params.out_plane & 1u) == 0u) {
        if (first >= params.out_plane) {
            return;
        }
        let a = yuv444_pixel(first);
        let b = yuv444_pixel(first + 1u);
        let plane_words = params.out_plane / 2u;
        output[word] = a.x | (b.x << 16u);
        output[plane_words + word] = a.y | (b.y << 16u);
        output[2u * plane_words + word] = a.z | (b.z << 16u);
        return;
    }
    if (first >= params.out_elements) {
        return;
    }
    var value = yuv444_element(first);
    if (first + 1u < params.out_elements) {
        value = value | (yuv444_element(first + 1u) << 16u);
    }
    output[word] = value;
}