// Port of src/DoubleFish.Core/Color/Cuda/DevelopR5C.cu, kernel for kernel.
//
// 16-bit planes live in u32 storage arrays, two samples per word (little-endian, as on the host). Every
// word of an output is written by exactly one invocation: plane kernels handle the two samples of one
// word, the packed R, G, B picture is handled two pixels (three words) at a time. A sample the CUDA kernel
// leaves alone is written back unchanged. Signed planes (cb, cr, components) are sign-extended by hand.
// The order of every floating-point operation follows the CUDA kernel, which was built with --fmad=false:
// see exact().

struct Params {
    matrix0: vec4<f32>,     // camera matrix, row by row (w unused)
    matrix1: vec4<f32>,
    matrix2: vec4<f32>,
    // Image
    width: i32,
    height: i32,
    x: i32,
    y: i32,
    crop_width: i32,
    crop_height: i32,
    bayer_code_count: i32,
    row_stride: u32,        // invocations per dispatch row
    zero: u32,              // always 0; see exact()
    exposure: f32,
    ceiling: i32,
    fused_matrix: i32,
    table_flags: i32,       // 1 = stretch video range, 2 = HDR pre-table
    nominal: i32,
    // Optics
    first_x: f32,
    first_y: f32,
    second_x: f32,
    second_y: f32,
    pitch: f32,
    shading_count: i32,
    shift_count: i32,
    red_gain: i32,
    green_gain: i32,
    blue_gain: i32,
    shade: i32,
    // componentsToBayer
    component_width: i32,
    cells: i32,
    median_bits: i32,
    cfa: i32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> working: array<u32>;
@group(0) @binding(3) var<storage, read_write> green: array<u32>;
@group(0) @binding(4) var<storage, read_write> luma: array<u32>;
@group(0) @binding(5) var<storage, read_write> cb: array<u32>;
@group(0) @binding(6) var<storage, read_write> cr: array<u32>;
@group(0) @binding(7) var<storage, read_write> result: array<u32>;
@group(0) @binding(8) var<storage, read> working_table: array<u32>;
@group(0) @binding(9) var<storage, read> linear_table: array<u32>;
@group(0) @binding(10) var<storage, read> transfer: array<u32>;
@group(0) @binding(11) var<storage, read> forward: array<u32>;
@group(0) @binding(12) var<storage, read> encode: array<u32>;
@group(0) @binding(13) var<storage, read> gain_tables: array<u32>;
@group(0) @binding(14) var<storage, read> profile: array<f32>;
@group(0) @binding(15) var<storage, read> table_nodes: array<u32>;
@group(0) @binding(16) var<storage, read> pre_table: array<u32>;
@group(0) @binding(17) var<storage, read> calibrated_table: array<u32>;
@group(0) @binding(18) var<storage, read> dither: array<u32>;   // bytes, four per word
@group(0) @binding(19) var<storage, read> stab_nodes: array<u32>;
@group(0) @binding(20) var<storage, read> stab_linear: array<u32>;
@group(0) @binding(21) var<storage, read_write> stab_luma: array<f32>;

// Returns its argument. The exclusive-or with a value the compiler cannot know keeps it from merging the
// operation that produced the argument with the next one (a product and a sum into a fused multiply-add):
// the CUDA kernels round every operation on its own.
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

// x - s * s; its sign is exact, and so is its value while it is below 2^24 units of the square.
fn square_residual(x: f32, s: f32) -> f32 {
    let p = two_product(s, s);
    return exact(exact(x - p.x) - p.y);
}

// The square root rounded to nearest, as CUDA's sqrtf. The device's root is first moved to the largest
// value whose square is not above x, then rounded up if x lies beyond the middle to the next value.
fn square_root(x: f32) -> f32 {
    var s = exact(sqrt(x));
    let exponent = (bitcast<u32>(s) >> 23u) & 0xffu;
    if (exponent == 0u || exponent == 255u) {
        return s;
    }
    var r = square_residual(x, s);
    for (var step = 0; step < 2 && r < 0.0; step++) {
        s = bitcast<f32>(bitcast<u32>(s) - 1u);
        r = square_residual(x, s);
    }
    for (var step = 0; step < 2; step++) {
        let above = bitcast<f32>(bitcast<u32>(s) + 1u);
        let r_above = square_residual(x, above);
        if (r_above < 0.0) {
            break;
        }
        s = above;
        r = r_above;
    }
    // (s + u / 2)^2 = s^2 + s u + u^2 / 4, and r is a multiple of u^2: beyond the middle means r > s u.
    let above = bitcast<f32>(bitcast<u32>(s) + 1u);
    let u = exact(above - s);
    if (r > exact(s * u)) {
        s = above;
    }
    return s;
}

fn unsigned_half(word: u32, index: i32) -> i32 {
    return i32((word >> ((u32(index) & 1u) * 16u)) & 0xffffu);
}

fn signed_half(word: u32, index: i32) -> i32 {
    return (bitcast<i32>(word << (16u - (u32(index) & 1u) * 16u))) >> 16u;
}

fn raw_at(index: i32) -> i32 { return unsigned_half(raw[u32(index) >> 1u], index); }
fn bayer(index: i32) -> i32 { return unsigned_half(working[u32(index) >> 1u], index); }
fn green_at(index: i32) -> i32 { return unsigned_half(green[u32(index) >> 1u], index); }
fn luma_at(index: i32) -> i32 { return unsigned_half(luma[u32(index) >> 1u], index); }
fn cb_at(index: i32) -> i32 { return signed_half(cb[u32(index) >> 1u], index); }
fn cr_at(index: i32) -> i32 { return signed_half(cr[u32(index) >> 1u], index); }
fn result_at(index: i32) -> i32 { return unsigned_half(result[u32(index) >> 1u], index); }
fn working_table_at(index: i32) -> i32 { return unsigned_half(working_table[u32(index) >> 1u], index); }
fn linear_table_at(index: i32) -> i32 { return unsigned_half(linear_table[u32(index) >> 1u], index); }
fn transfer_at(index: i32) -> i32 { return unsigned_half(transfer[u32(index) >> 1u], index); }
fn forward_at(index: i32) -> i32 { return unsigned_half(forward[u32(index) >> 1u], index); }
fn encode_at(index: i32) -> i32 { return unsigned_half(encode[u32(index) >> 1u], index); }
fn gain_tables_at(index: i32) -> i32 { return unsigned_half(gain_tables[u32(index) >> 1u], index); }
fn table_nodes_at(index: i32) -> i32 { return unsigned_half(table_nodes[u32(index) >> 1u], index); }
fn pre_table_at(index: i32) -> i32 { return unsigned_half(pre_table[u32(index) >> 1u], index); }
fn calibrated_table_at(index: i32) -> i32 { return unsigned_half(calibrated_table[u32(index) >> 1u], index); }
fn stab_nodes_at(index: i32) -> i32 { return unsigned_half(stab_nodes[u32(index) >> 1u], index); }
fn stab_linear_at(index: i32) -> i32 { return unsigned_half(stab_linear[u32(index) >> 1u], index); }
fn dither_at(index: i32) -> i32 { return i32((dither[u32(index) >> 2u] >> ((u32(index) & 3u) * 8u)) & 0xffu); }

fn low16(value: i32) -> u32 {
    return bitcast<u32>(value) & 0xffffu;
}

fn clip(value: i32, lo: i32, hi: i32) -> i32 {
    return min(hi, max(lo, value));
}

fn plane_length() -> u32 {
    return u32(params.width * params.height);
}

fn picture_length() -> u32 {
    return u32(params.crop_width * params.crop_height);
}

// ---- workingBayer ----

fn working_bayer_pixel(pixel: i32) -> u32 {
    let phase = 2 * ((pixel / params.width) & 1) + (pixel & 1);
    var channel = 1;
    if (phase == 0) {
        channel = 0;
    } else if (phase == 3) {
        channel = 2;
    }
    return u32(working_table_at(channel * params.bayer_code_count + raw_at(pixel)));
}

@compute @workgroup_size(256)
fn working_bayer(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride || first >= plane_length()) {
        return;
    }
    var value = working_bayer_pixel(i32(first));
    if (first + 1u < plane_length()) {
        value = value | (working_bayer_pixel(i32(first + 1u)) << 16u);
    }
    working[word] = value;
}

// ---- workingBayerCalibrated ----

fn working_bayer_calibrated_pixel(pixel: i32) -> u32 {
    let x = pixel % params.width;
    let y = pixel / params.width;
    let channel = (x & 1) + (y & 1);
    var code = raw_at(pixel);
    var codes = params.bayer_code_count;
    var cases = 3;
    if (params.nominal != 0) {
        code = min((code + 2) >> 2u, 4095);
        codes = 4096;
        cases = 7;
    }
    // CUDA's Bayer preparation numbers the reflected-column staging grid
    // one column to the right of the sensor grid.
    let offset = dither_at((code + (x + 1) * (y + 1)) & 4095);
    return u32(calibrated_table_at((cases * channel + offset) * codes + code));
}

@compute @workgroup_size(256)
fn working_bayer_calibrated(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride || first >= plane_length()) {
        return;
    }
    var value = working_bayer_calibrated_pixel(i32(first));
    if (first + 1u < plane_length()) {
        value = value | (working_bayer_calibrated_pixel(i32(first + 1u)) << 16u);
    }
    working[word] = value;
}

// ---- interpolateGreen ----

fn gradient_weight(difference: i32) -> i32 {
    return (256 + abs(difference) * 16) / 512;
}

fn interpolate_green_pixel(i: i32) -> u32 {
    let w = params.width;
    let x = i % w;
    let y = i / w;
    if (x < 2 || x >= w - 2 || y < 2 || y >= params.height - 2) {
        return u32(green_at(i));
    }
    if (((x ^ y) & 1) != 0) {
        return u32(bayer(i));
    }

    let c = 2 * min(bayer(i), 16383);
    let left = bayer(i - 1);
    let right = bayer(i + 1);
    let up = bayer(i - w);
    let down = bayer(i + w);
    let horizontal_curve = c - min(bayer(i - 2), 16383) - min(bayer(i + 2), 16383);
    let vertical_curve = c - min(bayer(i - 2 * w), 16383) - min(bayer(i + 2 * w), 16383);
    let difference = abs(up - down) + abs(vertical_curve) - abs(left - right) - abs(horizontal_curve);
    let horizontal = clip((left + right) / 2 + horizontal_curve / 4, 0, 65535);
    let vertical = clip((up + down) / 2 + vertical_curve / 4, 0, 65535);
    if (difference >= 511) {
        return low16(horizontal);
    }
    if (difference <= -511) {
        return low16(vertical);
    }
    let weight = 16 + select(1, -1, difference < 0) * gradient_weight(difference);
    return low16((weight * horizontal + (32 - weight) * vertical) / 32);
}

@compute @workgroup_size(256)
fn interpolate_green(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride || first >= plane_length()) {
        return;
    }
    var value = interpolate_green_pixel(i32(first));
    if (first + 1u < plane_length()) {
        value = value | (interpolate_green_pixel(i32(first + 1u)) << 16u);
    }
    green[word] = value;
}

// ---- workingYuv ----

fn delta(pixel: i32) -> i32 {
    return bayer(pixel) - green_at(pixel);
}

fn interpolate_color(i: i32, w: i32, axes: i32) -> i32 {
    if (axes == 0) {
        return bayer(i);
    }
    var value: i32;
    if (axes == 1) {
        value = (delta(i - 1) + delta(i + 1)) / 2;
    } else if (axes == 2) {
        value = (delta(i - w) + delta(i + w)) / 2;
    } else {
        value = (delta(i - w - 1) + delta(i - w + 1) + delta(i + w - 1) + delta(i + w + 1)) / 4;
    }
    return clip(green_at(i) + value, 0, 65535);
}

fn select_difference(preferred_in: i32, alternate: i32, base: i32) -> i32 {
    var preferred = preferred_in;
    if (abs(alternate) < abs(preferred)) {
        preferred = alternate;
    }
    if (abs(base) <= abs(preferred)) {
        return base;
    }
    return preferred;
}

// (luma, cb, cr) as 16-bit patterns.
fn working_yuv_pixel(i: i32) -> vec3<u32> {
    let w = params.width;
    let x = i % w;
    let y = i / w;
    if (x < params.x - 1 || x > params.x + params.crop_width ||
        y < params.y - 1 || y > params.y + params.crop_height) {
        return vec3<u32>(u32(luma_at(i)), low16(cb_at(i)), low16(cr_at(i)));
    }

    let camera_phase = ((y & 1) << 1u) | (x & 1);
    let red = interpolate_color(i, w, camera_phase);
    let blue = interpolate_color(i, w, camera_phase ^ 3);
    let upper = i - w;
    let lower = i + w;
    let far_upper = upper - w;
    let far_lower = lower + w;
    let centre = bayer(i);
    let left = bayer(i - 1);
    let right = bayer(i + 1);
    let up = bayer(upper);
    let down = bayer(lower);
    let horizontal_near = left + right;
    let vertical_near = up + down;
    let horizontal_far = bayer(i - 2) + bayer(i + 2);
    let vertical_far = bayer(far_upper) + bayer(far_lower);
    let diagonal_sum = bayer(upper - 1) + bayer(upper + 1) + bayer(lower - 1) + bayer(lower + 1);
    let corner_sum = bayer(far_upper - 2) + bayer(far_upper + 2) + bayer(far_lower - 2) + bayer(far_lower + 2);
    let horizontal_gradient = abs(2 * centre - horizontal_far) + abs(left - right);
    let vertical_gradient = abs(2 * centre - vertical_far) + abs(up - down);
    let difference = vertical_gradient - horizontal_gradient;
    var weight = 16;
    if (abs(difference) < 511) {
        weight = gradient_weight(difference);
    }
    let at_green = ((x ^ y) & 1) != 0;
    var average: i32;
    var dominant: i32;
    if (at_green) {
        average = (centre * 4 + diagonal_sum) / 8;
        dominant = centre;
    } else {
        average = (horizontal_near + vertical_near) / 4;
        dominant = (select(vertical_near, horizontal_near, difference >= 0) + 1) / 2;
    }
    let refined_green = average + (((dominant - average) * weight) >> 4u);
    let luma_code = low16((red * 1224 + refined_green * 2404 + blue * 468) >> 12u);

    let horizontal = (6 * horizontal_near + bayer(far_upper - 1) + bayer(far_upper + 1) +
                      bayer(far_lower - 1) + bayer(far_lower + 1)) >> 4u;
    let vertical = (6 * vertical_near + bayer(upper - 2) + bayer(upper + 2) +
                    bayer(lower - 2) + bayer(lower + 2)) >> 4u;
    let same_color = (6 * (horizontal_far + vertical_far + 6 * centre) + corner_sum) >> 6u;
    let diagonal = diagonal_sum >> 2u;
    var base_green: i32;
    if (at_green) {
        base_green = (diagonal_sum + 4 * centre) >> 3u;
    } else {
        base_green = (horizontal_near + vertical_near) >> 2u;
    }
    var c_red: i32;
    var c_blue: i32;
    var green_for_red: i32;
    var green_for_blue: i32;
    switch (camera_phase ^ 1) {
        case 0 { c_red = horizontal; c_blue = vertical; green_for_red = diagonal; green_for_blue = same_color; }
        case 1 { c_red = same_color; c_blue = diagonal; green_for_red = vertical; green_for_blue = horizontal; }
        case 2 { c_red = diagonal; c_blue = same_color; green_for_red = horizontal; green_for_blue = vertical; }
        default { c_red = vertical; c_blue = horizontal; green_for_red = same_color; green_for_blue = diagonal; }
    }
    if (horizontal_gradient > vertical_gradient) {
        let save = green_for_red;
        green_for_red = green_for_blue;
        green_for_blue = save;
    }
    var red_difference = c_red - green_for_red;
    var blue_difference = c_blue - green_for_blue;
    let base_red = c_red - base_green;
    let base_blue = c_blue - base_green;
    if (abs(base_red) + abs(base_blue) <= abs(red_difference) + abs(blue_difference)) {
        red_difference = select_difference(red_difference, c_red - green_for_blue, base_red);
        blue_difference = select_difference(blue_difference, c_blue - green_for_red, base_blue);
    }
    let cb_code = clip((2048 * blue_difference - 691 * red_difference + base_green) / 4096, -32768, 32767);
    let cr_code = clip((2048 * red_difference - 333 * blue_difference + base_green) / 4096, -32768, 32767);
    return vec3<u32>(luma_code, low16(cb_code), low16(cr_code));
}

@compute @workgroup_size(256)
fn working_yuv(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride || first >= plane_length()) {
        return;
    }
    var value = working_yuv_pixel(i32(first));
    if (first + 1u < plane_length()) {
        value = value | (working_yuv_pixel(i32(first + 1u)) << vec3<u32>(16u));
    }
    luma[word] = value.x;
    cb[word] = value.y;
    cr[word] = value.z;
}

// ---- cameraMatrix ----

fn to_rgb(y: i32, cb_code: i32, cr_code: i32, ceiling: i32) -> vec3<i32> {
    let red = (2 * (2871 * cr_code + 2048 * y - cb_code) + 2048) / 4096;
    let green_code = (4098 * y - 2925 * cr_code - 1412 * cb_code + 2048) / 4096;
    let blue = (4095 * y + 7254 * cb_code + 2048) / 4096;
    return vec3<i32>(clip(red, 0, ceiling), clip(green_code, 0, ceiling), clip(blue, 0, ceiling));
}

// fmaf(b0, c, fmaf(r0, a, g0 * b)) + 512
fn fused_row(r0: f32, g0: f32, b0: f32, a: f32, b: f32, c: f32) -> i32 {
    return i32(fused(b0, c, fused(r0, a, exact(g0 * b))) + 512.0);
}

// first * a + second * b + third * c + 512, summed from the left.
fn plain_row(first: f32, a: f32, second: f32, b: f32, third: f32, c: f32) -> i32 {
    let sum = exact(exact(first * a) + exact(second * b));
    return i32(exact(sum + exact(third * c)) + 512.0);
}

fn camera_matrix_pixel(i: i32) -> vec3<u32> {
    let x = i % params.width;
    let y = i / params.width;
    let old = vec3<u32>(u32(luma_at(i)), low16(cb_at(i)), low16(cr_at(i)));
    if (x < params.x - 1 || x > params.x + params.crop_width || y < params.y || y > params.y + params.crop_height) {
        return old;
    }
    // The processor starts the first active row at the first active pixel: the sample to its left keeps
    // its working chroma for the median (HqFrameDeveloper.DevelopStrips, first strip).
    if (y == params.y && x < params.x) {
        return old;
    }
    let rgb = to_rgb(luma_at(i), cb_at(i), cr_at(i), 16383);
    let r0 = f32(i32(exact(f32(linear_table_at(rgb.x) - 512) * params.exposure)));
    let g0 = f32(i32(exact(f32(linear_table_at(rgb.y) - 512) * params.exposure)));
    let b0 = f32(i32(exact(f32(linear_table_at(rgb.z) - 512) * params.exposure)));
    let m0 = params.matrix0;
    let m1 = params.matrix1;
    let m2 = params.matrix2;
    var r: i32;
    var g: i32;
    var b: i32;
    if (params.fused_matrix != 0) {
        r = clip(fused_row(r0, g0, b0, m0.x, m0.y, m0.z), 0, params.ceiling);
        g = clip(fused_row(r0, g0, b0, m1.x, m1.y, m1.z), 0, params.ceiling);
        b = clip(fused_row(r0, g0, b0, m2.x, m2.y, m2.z), 0, params.ceiling);
    } else {
        r = clip(plain_row(g0, m0.y, r0, m0.x, b0, m0.z), 0, params.ceiling);
        g = clip(plain_row(r0, m1.x, g0, m1.y, b0, m1.z), 0, params.ceiling);
        b = clip(plain_row(r0, m2.x, g0, m2.y, b0, m2.z), 0, params.ceiling);
    }
    return vec3<u32>(low16((1224 * r + 2404 * g + 468 * b) / 4096),
                     low16((-691 * r - 1356 * g + 2048 * b) / 4096),
                     low16((2048 * r - 1714 * g - 333 * b) / 4096));
}

@compute @workgroup_size(256)
fn camera_matrix(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride || first >= plane_length()) {
        return;
    }
    var value = camera_matrix_pixel(i32(first));
    if (first + 1u < plane_length()) {
        value = value | (camera_matrix_pixel(i32(first + 1u)) << vec3<u32>(16u));
    }
    luma[word] = value.x;
    cb[word] = value.y;
    cr[word] = value.z;
}

// ---- finishRgb ----

fn median3(a: i32, b: i32, c: i32) -> i32 {
    return max(min(a, b), min(max(a, b), c));
}

// (lo, mid, hi) of one column of three.
fn sort_column(a: i32, b: i32, c: i32) -> vec3<i32> {
    let lo = min(a, b);
    let hi = max(a, b);
    return vec3<i32>(min(lo, c), max(lo, min(hi, c)), max(hi, c));
}

fn median9_columns(a: vec3<i32>, b: vec3<i32>, c: vec3<i32>) -> i32 {
    return median3(max(max(a.x, b.x), c.x), median3(a.y, b.y, c.y), min(min(a.z, b.z), c.z));
}

fn median9_cb(i: i32, w: i32) -> i32 {
    return median9_columns(sort_column(cb_at(i - 1 - w), cb_at(i - 1), cb_at(i - 1 + w)),
                           sort_column(cb_at(i - w), cb_at(i), cb_at(i + w)),
                           sort_column(cb_at(i + 1 - w), cb_at(i + 1), cb_at(i + 1 + w)));
}

fn median9_cr(i: i32, w: i32) -> i32 {
    return median9_columns(sort_column(cr_at(i - 1 - w), cr_at(i - 1), cr_at(i - 1 + w)),
                           sort_column(cr_at(i - w), cr_at(i), cr_at(i + w)),
                           sort_column(cr_at(i + 1 - w), cr_at(i + 1), cr_at(i + 1 + w)));
}

fn finish_rgb_pixel(pixel: i32) -> vec3<u32> {
    let index = (pixel / params.crop_width + params.y) * params.width + pixel % params.crop_width + params.x;
    let rgb = to_rgb(luma_at(index), median9_cb(index, params.width), median9_cr(index, params.width), 65535);
    return vec3<u32>(u32(transfer_at(rgb.x)), u32(transfer_at(rgb.y)), u32(transfer_at(rgb.z)));
}

// Two packed pixels are three words.
fn store_pair(pair: u32, a: vec3<u32>, b: vec3<u32>) {
    result[3u * pair] = a.x | (a.y << 16u);
    result[3u * pair + 1u] = a.z | (b.x << 16u);
    result[3u * pair + 2u] = b.y | (b.z << 16u);
}

@compute @workgroup_size(256)
fn finish_rgb(@builtin(global_invocation_id) id: vec3<u32>) {
    let pair = id.y * params.row_stride + id.x;
    let first = pair * 2u;
    if (id.x >= params.row_stride || first >= picture_length()) {
        return;
    }
    let a = finish_rgb_pixel(i32(first));
    var b = vec3<u32>(0u);
    if (first + 1u < picture_length()) {
        b = finish_rgb_pixel(i32(first + 1u));
    }
    store_pair(pair, a, b);
}

// ---- Optical corrections ----

// Rows of 24 floats in the profile buffer.
const PROFILE_ROW: i32 = 24;
const SHADING_RADII: i32 = 0;
const SHADING_VALUES: i32 = 1;
const SHIFT_RADII: i32 = 2;
const RED_SHIFTS: i32 = 3;
const BLUE_SHIFTS: i32 = 4;

// RawLensProfile.Profile.InterpolateForWorker; radii and values are offsets into the profile buffer.
fn interpolate_profile(radii: i32, values: i32, count: i32, radius: f32) -> f32 {
    var end = 1;
    while (end < count - 1 && radius >= profile[radii + end]) {
        end++;
    }
    let quotient = divide(exact(radius - profile[radii + end - 1]), exact(profile[radii + end] - profile[radii + end - 1]));
    var fraction = 0.0;
    if (quotient > 0.0) {
        fraction = exact(quotient);
    }
    let first = exact(profile[values + end - 1] * exact(1.0 - fraction));
    let last = exact(profile[values + end] * fraction);
    return exact(first + last);
}

// RawLensProfile.PrepareHqIlluminationRow: one site, absolute coded coordinates.
fn shaded_linear(code: i32, x: i32, y: i32) -> i32 {
    let second = x >= params.width / 2;
    let centre_x = select(params.first_x, params.second_x, second);
    let centre_y = select(params.first_y, params.second_y, second);
    let dy = exact(f32(y) - centre_y);
    let dy_squared = exact(dy * dy);
    let dx = exact(f32(x) - centre_x);
    let sum = exact(exact(dx * dx) + dy_squared);
    let radius_pixels = square_root(sum);
    let scaled = exact(params.pitch * radius_pixels);
    let millimetres = divide(scaled, 21.635);
    let radius = exact(millimetres * 4095.0);
    let attenuation = interpolate_profile(SHADING_RADII * PROFILE_ROW, SHADING_VALUES * PROFILE_ROW,
                                          params.shading_count, radius);
    let shading_gain = divide(1.0, divide(attenuation, 8191.0));
    let linear_code = forward_at(code) - 512;
    let phase = 2 * (y & 1) + (x & 1);
    var white_balance_gain = params.green_gain;
    if (phase == 0) {
        white_balance_gain = params.red_gain;
    } else if (phase == 3) {
        white_balance_gain = params.blue_gain;
    }
    let shaded = exact(f32(linear_code) * shading_gain);
    let balanced = exact(shaded * f32(white_balance_gain));
    let unit = divide(balanced, 1024.0);
    let adjusted = i32(unit + 512.0);
    return clip(adjusted, 0, 16383);
}

fn shade_bayer_pixel(pixel: i32) -> u32 {
    return u32(encode_at(shaded_linear(raw_at(pixel), pixel % params.width, pixel / params.width)));
}

@compute @workgroup_size(256)
fn shade_bayer(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride || first >= plane_length()) {
        return;
    }
    var value = shade_bayer_pixel(i32(first));
    if (first + 1u < plane_length()) {
        value = value | (shade_bayer_pixel(i32(first + 1u)) << 16u);
    }
    working[word] = value;
}

fn linear_bayer_pixel(pixel: i32) -> u32 {
    let x = pixel % params.width;
    let y = pixel / params.width;
    if (params.shade != 0) {
        return low16(shaded_linear(raw_at(pixel), x, y));
    }
    let phase = 2 * (y & 1) + (x & 1);
    var channel = 1;
    if (phase == 0) {
        channel = 0;
    } else if (phase == 3) {
        channel = 2;
    }
    return u32(gain_tables_at(channel * params.bayer_code_count + raw_at(pixel)));
}

// The camera-linear mosaic borrows the luma plane, which is written later (as in the C# caller).
@compute @workgroup_size(256)
fn linear_bayer(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride || first >= plane_length()) {
        return;
    }
    var value = linear_bayer_pixel(i32(first));
    if (first + 1u < plane_length()) {
        value = value | (linear_bayer_pixel(i32(first + 1u)) << 16u);
    }
    luma[word] = value;
}

// RawChromaticAberration.PrepareRow without the reflected column in the source (mosaicOffset 1):
// the interpolated plane value at local column x (sensor column x - 1). channel 0 red, 1 green, 2 blue.
// The source is the camera-linear mosaic in the luma plane.
fn aberration_plane(x: i32, y: i32, channel: i32) -> i32 {
    let width = params.width;
    let height = params.height;
    let row = y * width;
    if (x == 0) {
        return luma_at(row + 1);
    }
    if (y == 0 || y == height - 1) {
        return luma_at(row + x - 1);
    }
    if (x == width - 1) {
        return luma_at(row + width - 2);
    }
    let above = row - width;
    let below = row + width;
    let sensor = x - 1;
    var before = sensor - 1;
    if (x == 1) {
        before = 1;
    }
    let centre = luma_at(row + sensor);
    let upper = luma_at(above + sensor);
    let lower = luma_at(below + sensor);
    let horizontal = (luma_at(row + before) + luma_at(row + sensor + 1)) >> 1u;
    let vertical = (upper + lower) >> 1u;
    let diagonal = (luma_at(above + before) + luma_at(above + sensor + 1) +
                    luma_at(below + before) + luma_at(below + sensor + 1)) >> 2u;
    let phase = ((y & 1) << 1u) | (x & 1);
    var r: i32;
    var g: i32;
    var b: i32;
    switch (phase) {
        case 0 { r = horizontal; g = (centre + diagonal) >> 1u; b = vertical; }
        case 1 { r = centre; g = (horizontal + vertical) >> 1u; b = diagonal; }
        case 2 { r = diagonal; g = (horizontal + vertical) >> 1u; b = centre; }
        default { r = vertical; g = (centre + diagonal) >> 1u; b = horizontal; }
    }
    var chosen = b;
    if (channel == 0) {
        chosen = r;
    } else if (channel == 1) {
        chosen = g;
    }
    return chosen & 0xffff;
}

// RawLensProfile.Bilinear
fn bilinear(upper_left: i32, upper_right: i32, lower_left: i32, lower_right: i32, fx: f32, fy: f32) -> i32 {
    let cross = exact(f32(lower_right - upper_right - lower_left + upper_left) * fx);
    let cross_both = exact(cross * fy);
    let across = exact(f32(upper_right - upper_left) * fx);
    let down = exact(f32(lower_left - upper_left) * fy);
    let sum = exact(cross_both + across);
    let sum_down = exact(sum + down);
    return i32(sum_down + f32(upper_left));
}

struct ShiftedAxis {
    first: i32,
    second: i32,
    fraction: f32,
}

// RawLensProfile.PrepareShiftedAxis
fn shifted_axis(origin: i32, sample: f32, length: i32, sensor_origin: i32) -> ShiftedAxis {
    var target_index = i32(sample);
    var fraction = exact(sample - f32(target_index));
    if (target_index < 0) {
        target_index = 0;
        fraction = 0.0;
    } else if (target_index > length - 2) {
        target_index = length - 2;
        fraction = 1.0;
    }
    let corrected = origin + clip(target_index - origin - sensor_origin, -6, 6);
    return ShiftedAxis(clip(corrected, 0, length - 1), clip(corrected + 1, 0, length - 1), fraction);
}

// RawLensProfile.CorrectChromaticSite and CorrectChromaticSample at local column x, sensor origin -1.
fn corrected_site(x: i32, y: i32, red: bool) -> i32 {
    let width = params.width;
    let height = params.height;
    let channel = select(2, 0, red);
    let second = x >= width / 2;
    let centre_x = select(params.first_x, params.second_x, second);
    let centre_y = select(params.first_y, params.second_y, second);
    let dx = exact(f32(x - 1) - centre_x);
    let dy = exact(f32(y) - centre_y);
    let xx = exact(dx * dx);
    let yy = exact(dy * dy);
    let radius = square_root(exact(xx + yy));
    if (radius == 0.0) {
        return aberration_plane(x, y, channel);
    }

    let pitch = params.pitch;
    let scaled = exact(radius * pitch);
    let millimetres = divide(scaled, 21.635);
    let radius_units = exact(millimetres * 4095.0);
    let shift = interpolate_profile(SHIFT_RADII * PROFILE_ROW, select(BLUE_SHIFTS, RED_SHIFTS, red) * PROFILE_ROW,
                                    params.shift_count, radius_units);
    let shift_pixels = divide(shift, pitch);
    let relative_scale = divide(exact(shift_pixels + radius), radius);
    let scaled_x = exact(relative_scale * dx);
    let scaled_y = exact(relative_scale * dy);
    let sample_x = exact(scaled_x + centre_x);
    let sample_y = exact(scaled_y + centre_y);

    let ax = shifted_axis(x, sample_x, width, -1);
    let ay = shifted_axis(y, sample_y, height, 0);
    let fx = ax.fraction;
    let fy = ay.fraction;
    let shifted = bilinear(aberration_plane(ax.first, ay.first, channel),
                           aberration_plane(ax.second, ay.first, channel),
                           aberration_plane(ax.first, ay.second, channel),
                           aberration_plane(ax.second, ay.second, channel), fx, fy);

    let left = max(0, x - 1);
    let right = min(width - 1, x + 1);
    let above = max(0, y - 1);
    let below = min(height - 1, y + 1);
    let inverse_x = exact(1.0 - fx);
    let inverse_y = exact(1.0 - fy);
    let g_above_left = aberration_plane(left, above, 1);
    let g_above = aberration_plane(x, above, 1);
    let g_above_right = aberration_plane(right, above, 1);
    let g_left = aberration_plane(left, y, 1);
    let g_centre = aberration_plane(x, y, 1);
    let g_right = aberration_plane(right, y, 1);
    let g_below_left = aberration_plane(left, below, 1);
    let g_below = aberration_plane(x, below, 1);
    let g_below_right = aberration_plane(right, below, 1);
    let lower_right = bilinear(g_below_right, g_below, g_right, g_centre, inverse_x, inverse_y);
    let lower_left = bilinear(g_below, g_below_left, g_centre, g_left, inverse_x, inverse_y);
    let upper_right = bilinear(g_right, g_centre, g_above_right, g_above, inverse_x, inverse_y);
    let upper_left = bilinear(g_centre, g_left, g_above, g_above_left, inverse_x, inverse_y);
    let smoothed = bilinear(lower_right, lower_left, upper_right, upper_left,
                            exact(1.0 - inverse_x), exact(1.0 - inverse_y));
    return clip(shifted + g_centre - smoothed, 0, 32767);
}

fn correct_aberration_pixel(pixel: i32) -> u32 {
    let width = params.width;
    let y = pixel / width;
    let x = pixel % width + 1;
    let red_row = (y & 1) == 0;
    var value = luma_at(pixel);
    if (x < width - 1 && ((x & 1) == select(0, 1, red_row))) {
        value = corrected_site(x, y, red_row);
    }
    return u32(encode_at(min(value, 16383)));
}

@compute @workgroup_size(256)
fn correct_aberration(@builtin(global_invocation_id) id: vec3<u32>) {
    let word = id.y * params.row_stride + id.x;
    let first = word * 2u;
    if (id.x >= params.row_stride || first >= plane_length()) {
        return;
    }
    var value = correct_aberration_pixel(i32(first));
    if (first + 1u < plane_length()) {
        value = value | (correct_aberration_pixel(i32(first + 1u)) << 16u);
    }
    working[word] = value;
}

// ---- The installed colour table ----

// RawProfileLut.ExpandVideoRange
fn expand_video_range(code: i32) -> u32 {
    let offset = exact(f32(code) - 4096.0);
    let unit = divide(offset, 56064.0);
    let full = exact(unit * 65535.0);
    return low16(i32(min(max(full, 0.0), 65535.0)));
}

// The tetrahedron of sampleRawTable: node offsets of its four corners and their weights (of 64).
struct Tetrahedron {
    a: i32,
    b: i32,
    c: i32,
    d: i32,
    wa: i32,
    wb: i32,
    wc: i32,
    wd: i32,
}

fn tetrahedron(red: i32, green_code: i32, blue: i32) -> Tetrahedron {
    let corner = ((blue >> 11u) * 33 * 33 + (green_code >> 11u) * 33 + (red >> 11u)) * 3;
    var first_weight = (red >> 5u) & 63;
    var first_stride = 3;
    var middle_weight = (green_code >> 5u) & 63;
    var middle_stride = 33 * 3;
    var final_weight = (blue >> 5u) & 63;
    var final_stride = 33 * 33 * 3;
    var save: i32;
    if (first_weight < middle_weight) {
        save = first_weight; first_weight = middle_weight; middle_weight = save;
        save = first_stride; first_stride = middle_stride; middle_stride = save;
    }
    if (middle_weight < final_weight) {
        save = middle_weight; middle_weight = final_weight; final_weight = save;
        save = middle_stride; middle_stride = final_stride; final_stride = save;
    }
    if (first_weight < middle_weight) {
        save = first_weight; first_weight = middle_weight; middle_weight = save;
        save = first_stride; first_stride = middle_stride; middle_stride = save;
    }

    let b = corner + first_stride;
    let c = b + middle_stride;
    let d = c + final_stride;
    return Tetrahedron(corner, b, c, d, 64 - first_weight, first_weight - middle_weight,
                       middle_weight - final_weight, final_weight);
}

fn apply_table_pixel(pixel: i32) -> vec3<u32> {
    var red = result_at(3 * pixel);
    var green_code = result_at(3 * pixel + 1);
    var blue = result_at(3 * pixel + 2);
    if ((params.table_flags & 2) != 0) {
        red = pre_table_at(red);
        green_code = pre_table_at(green_code);
        blue = pre_table_at(blue);
    }
    let t = tetrahedron(red, green_code, blue);
    var output: array<u32, 3>;
    for (var channel = 0; channel < 3; channel++) {
        let value = (table_nodes_at(t.a + channel) * t.wa + table_nodes_at(t.b + channel) * t.wb +
                     table_nodes_at(t.c + channel) * t.wc + table_nodes_at(t.d + channel) * t.wd) >> 6u;
        if ((params.table_flags & 1) != 0) {
            output[channel] = expand_video_range(value);
        } else {
            output[channel] = low16(value);
        }
    }
    return vec3<u32>(output[0], output[1], output[2]);
}

// In place: an invocation reads only the three words it writes.
@compute @workgroup_size(256)
fn apply_table(@builtin(global_invocation_id) id: vec3<u32>) {
    let pair = id.y * params.row_stride + id.x;
    let first = pair * 2u;
    if (id.x >= params.row_stride || first >= picture_length()) {
        return;
    }
    let a = apply_table_pixel(i32(first));
    var b = vec3<u32>(0u);
    if (first + 1u < picture_length()) {
        b = apply_table_pixel(i32(first + 1u));
    }
    store_pair(pair, a, b);
}

// StabilizationLuma. The weights are fused with the camera matrix (the CUDA arithmetic) or, as on the
// processor, multiplied and summed one by one. Input remains packed RGB16.
@compute @workgroup_size(256)
fn stabilization_luma(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.y * params.row_stride + id.x;
    if (id.x >= params.row_stride || index >= picture_length()) {
        return;
    }
    let pixel = i32(index);
    let t = tetrahedron(result_at(3 * pixel), result_at(3 * pixel + 1), result_at(3 * pixel + 2));
    var mapped: array<i32, 3>;
    for (var channel = 0; channel < 3; channel++) {
        let value = (stab_nodes_at(t.a + channel) * t.wa + stab_nodes_at(t.b + channel) * t.wb +
                     stab_nodes_at(t.c + channel) * t.wc + stab_nodes_at(t.d + channel) * t.wd) >> 6u;
        mapped[channel] = value & 0xffff;
    }
    let green_part = exact(f32(stab_linear_at(mapped[1])) * 0.7152);
    let red = f32(stab_linear_at(mapped[0]));
    let blue = f32(stab_linear_at(mapped[2]));
    var code: i32;
    if (params.fused_matrix != 0) {
        code = i32(fused(blue, 0.0722, fused(red, 0.2126, green_part)));
    } else {
        code = i32(exact(exact(green_part + exact(red * 0.2126)) + exact(blue * 0.0722)));
    }
    stab_luma[index] = min(1.0, divide(f32(code), 16383.0));
}

// ---- componentsToBayer ----

// The signed component planes are in the working plane; the mosaic goes to the raw plane.
fn component_at(index: i32) -> i32 { return signed_half(working[u32(index) >> 1u], index); }

// CRX encoding type 3 reconstructs four Bayer samples from each cell of the signed component planes.
@compute @workgroup_size(256)
fn components_to_bayer(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.y * params.row_stride + id.x;
    if (id.x >= params.row_stride || index >= u32(params.cells)) {
        return;
    }
    let cell = i32(index);
    let cells = params.cells;
    let width = params.component_width;
    let p0 = component_at(cell);
    let p1 = component_at(cells + cell);
    let p2 = component_at(2 * cells + cell);
    let p3 = component_at(3 * cells + cell);
    let luma_code = ((1i << u32(params.median_bits - 1)) + p0) * 1024;
    var green_code = luma_code - 168 * p1 - 585 * p3;
    let magnitude = ((abs(green_code) + 512) >> 9u) & ~1;
    green_code = select(magnitude, -magnitude, green_code < 0);
    let maximum = (1i << u32(params.median_bits)) - 1;

    let red = u32(max(0, min((luma_code + 1510 * p3 + 512) >> 10u, maximum)));
    let green1 = u32(max(0, min((p2 + green_code + 1) >> 1u, maximum)));
    let green2 = u32(max(0, min((green_code - p2 + 1) >> 1u, maximum)));
    let blue = u32(max(0, min((luma_code + 1927 * p1 + 512) >> 10u, maximum)));
    var top = green2 | (blue << 16u);
    var bottom = red | (green1 << 16u);
    if (params.cfa < 2) {
        top = red | (green1 << 16u);
        bottom = green2 | (blue << 16u);
    }
    if ((params.cfa & 1) != 0) {
        top = (top << 16u) | (top >> 16u);
        bottom = (bottom << 16u) | (bottom >> 16u);
    }
    let offset = (cell / width) * width + cell;
    raw[offset] = top;
    raw[offset + width] = bottom;
}
