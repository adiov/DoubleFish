// Port of src/DoubleFish.Core/Color/Cuda/DevelopQuick.cu (kernels `prepareQuick` and `developQuick`).
//
// 16-bit words live in u32 storage arrays, two per element. A `ushort4` of the vertical buffer is one
// vec2<u32>: x = red | green << 16, y = blue | refined << 16. The packed R, G, B picture is written two
// pixels (three words) per invocation, so no two invocations touch the same word.

struct Params {
    matrix0: vec4<f32>,     // camera matrix, row by row (w unused)
    matrix1: vec4<f32>,
    matrix2: vec4<f32>,
    // QuickImage
    source_width: i32,
    source_height: i32,
    crop_x: i32,
    crop_y: i32,
    width: i32,
    height: i32,
    red_site: i32,
    maximum_code: i32,
    linear_ceiling: i32,
    row_stride: u32,        // invocations per dispatch row
    zero: u32,              // always 0; see exact()
    pad0: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> vertical: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> balanced_linear: array<f32>;
@group(0) @binding(4) var<storage, read> transfer: array<u32>;
@group(0) @binding(5) var<storage, read_write> rgb: array<u32>;

const HORIZONTAL_TAP_RADIUS: i32 = 5;

// Returns its argument; keeps the compiler from fusing a product with the following addition (the CUDA
// kernels are built with contraction disabled).
fn exact(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.zero);
}

fn raw_at(line: i32, column: i32) -> i32 {
    let index = u32(line * params.source_width + column);
    return i32((raw[index >> 1u] >> ((index & 1u) * 16u)) & 0xffffu);
}

fn transfer_at(index: i32) -> u32 {
    return (transfer[u32(index) >> 1u] >> ((u32(index) & 1u) * 16u)) & 0xffffu;
}

fn reflect_edge(coordinate: i32, length: i32) -> i32 {
    if (coordinate >= 0 && coordinate < length) {
        return coordinate;
    }
    let period = 2 * (length - 1);
    let phase = abs(coordinate) % period;
    return min(phase, period - phase);
}

fn clamp_code(value: i32, maximum: i32) -> i32 {
    return min(max(value, 0), maximum);
}

// Prepare the four vertical values used by QuickDemosaic for the active picture rows and the horizontal
// taps just outside the crop. Reflect only at coded edges.
@compute @workgroup_size(256)
fn prepare_quick(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.y * params.row_stride + id.x;
    let work_width = params.width + 2 * HORIZONTAL_TAP_RADIUS;
    if (id.x >= params.row_stride || index >= u32(work_width * params.height)) {
        return;
    }
    let pixel = i32(index);

    let row = pixel / work_width;
    let x = params.crop_x + (pixel - row * work_width) - HORIZONTAL_TAP_RADIUS;
    let y = params.crop_y + row;
    let column = reflect_edge(x, params.source_width);
    let far_above = reflect_edge(y - 2, params.source_height);
    let above = reflect_edge(y - 1, params.source_height);
    let center = y;
    let below = reflect_edge(y + 1, params.source_height);
    let far_below = reflect_edge(y + 2, params.source_height);

    let site = (((y & 1) << 1u) | (x & 1)) ^ params.red_site;
    let maximum = params.maximum_code;
    let outer = min(maximum, (raw_at(far_above, column) + 6 * raw_at(center, column) + raw_at(far_below, column)) >> 3u);
    let inner = min(maximum, (raw_at(above, column) + raw_at(below, column)) >> 1u);
    var red = 0;
    var green = 0;
    var blue = 0;
    switch (site) {
        case 0 { red = outer; green = inner; }
        case 1 { green = outer; blue = inner; }
        case 2 { green = outer; red = inner; }
        case 3 { blue = outer; green = inner; }
        default {}
    }

    var refined: i32;
    if (site == 1 || site == 2) {
        refined = min(maximum, raw_at(center, column));
    } else {
        let left = reflect_edge(x - 1, params.source_width);
        let right = reflect_edge(x + 1, params.source_width);
        let far = raw_at(far_above, left) + raw_at(far_above, right) + raw_at(far_below, left) + raw_at(far_below, right);
        let horizontal = raw_at(center, left) + raw_at(center, right);
        let near = raw_at(above, column) + raw_at(below, column);
        let difference = (((horizontal - (far >> 1u)) >> 1u) - far) >> 3u;
        refined = clamp_code((difference + near + (horizontal >> 2u)) >> 1u, maximum);
    }
    let r = bitcast<u32>(red) & 0xffffu;
    let g = bitcast<u32>(green) & 0xffffu;
    let b = bitcast<u32>(blue) & 0xffffu;
    let w = bitcast<u32>(refined) & 0xffffu;
    vertical[index] = vec2<u32>(r | (g << 16u), b | (w << 16u));
}

fn horizontal_color(center: i32, near: i32, far: i32, maximum: i32) -> i32 {
    return min(maximum, (far + 4 * near + 6 * center) >> 3u);
}

fn tap_red(at: i32) -> i32 { return i32(vertical[at].x & 0xffffu); }
fn tap_green(at: i32) -> i32 { return i32(vertical[at].x >> 16u); }
fn tap_blue(at: i32) -> i32 { return i32(vertical[at].y & 0xffffu); }
fn tap_refined(at: i32) -> i32 { return i32(vertical[at].y >> 16u); }

fn horizontal_green(taps: i32, maximum: i32) -> i32 {
    let center = tap_refined(taps);
    let near = tap_refined(taps - 1) + tap_refined(taps + 1);
    let middle = tap_refined(taps - 2) + tap_refined(taps + 2);
    let far = tap_refined(taps - 3) + tap_refined(taps + 3);
    let outer = tap_refined(taps - 4) + tap_refined(taps + 4);
    let edge = tap_refined(taps - 5) + tap_refined(taps + 5);
    let center_and_near = center + near;

    let wide_detail = ((((edge + far) >> 1u) + middle + near) >> 2u) - (outer >> 1u);
    let wide = (((center_and_near >> 1u) + wide_detail + far) >> 2u) - (middle >> 1u) + 2 * center;
    let narrow_detail = (((far + near) >> 1u) - middle + near) >> 2u;
    let narrow = ((((center_and_near - middle) >> 1u) + narrow_detail + center_and_near) >> 2u) + center;
    let doubled_maximum = 2 * maximum + 1;
    return (clamp_code(wide, doubled_maximum) + clamp_code(narrow, doubled_maximum)) >> 2u;
}

// The three balanced tables contain the recipe's white balance and exposure values. Keep the matrix
// addition order and round to integer only after adding black.
fn develop_quick_pixel(pixel: i32) -> vec3<u32> {
    let row = pixel / params.width;
    let taps = pixel + 2 * HORIZONTAL_TAP_RADIUS * row + HORIZONTAL_TAP_RADIUS;
    let maximum = params.maximum_code;
    let red = horizontal_color(tap_red(taps), tap_red(taps - 1) + tap_red(taps + 1),
                               tap_red(taps - 2) + tap_red(taps + 2), maximum);
    let blue = horizontal_color(tap_blue(taps), tap_blue(taps - 1) + tap_blue(taps + 1),
                                tap_blue(taps - 2) + tap_blue(taps + 2), maximum);
    let green_outer = tap_green(taps - 2) + 6 * tap_green(taps) + tap_green(taps + 2);
    let green_inner = tap_green(taps - 1) + tap_green(taps + 1);
    let green = min(maximum, ((green_outer >> 3u) + (green_inner >> 1u)) >> 1u);
    let correction = ((horizontal_green(taps, maximum) - green) * 24) >> 5u;

    let stride = maximum + 1;
    let red_linear = balanced_linear[clamp_code(red + correction, maximum)];
    let green_linear = balanced_linear[stride + clamp_code(green + correction, maximum)];
    let blue_linear = balanced_linear[2 * stride + clamp_code(blue + correction, maximum)];
    var rows = array<vec4<f32>, 3>(params.matrix0, params.matrix1, params.matrix2);
    var codes: array<u32, 3>;
    for (var channel = 0; channel < 3; channel++) {
        let m = rows[channel];
        let sum = exact(exact(green_linear * m.y) + exact(red_linear * m.x));
        let value = exact(sum + exact(blue_linear * m.z)) + 512.0;
        codes[channel] = transfer_at(clamp_code(i32(value), params.linear_ceiling));
    }
    return vec3<u32>(codes[0], codes[1], codes[2]);
}

@compute @workgroup_size(256)
fn develop_quick(@builtin(global_invocation_id) id: vec3<u32>) {
    let pair = id.y * params.row_stride + id.x;
    let first = pair * 2u;
    let count = u32(params.width * params.height);
    if (id.x >= params.row_stride || first >= count) {
        return;
    }
    let a = develop_quick_pixel(i32(first));
    var b = vec3<u32>(0u);
    if (first + 1u < count) {
        b = develop_quick_pixel(i32(first + 1u));
    }
    // Two packed pixels are three words.
    rgb[3u * pair] = a.x | (a.y << 16u);
    rgb[3u * pair + 1u] = a.z | (b.x << 16u);
    rgb[3u * pair + 2u] = b.y | (b.z << 16u);
}
