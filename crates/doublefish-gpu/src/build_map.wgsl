// Port of src/DoubleFish.Core/Remap/Cuda/BuildMap.cu (kernels `buildMap`, `buildDpxMap`, `patchMap` and
// `patchDpxMap`): the remap map of one output frame, built on the device for a projection that changes
// from frame to frame (stabilisation).
//
// The CUDA kernel works in double precision and is, by its own account, not a bit-exact copy of the
// processor (arc cosine, the direction around the lens axis and the arc tangent of the mask angle differ):
// it names every pixel whose result lies within a small margin of a rounding step or a comparison, and the
// processor computes those pixels itself. This kernel keeps that contract. WGSL has no double precision,
// so every value is an unevaluated sum of two f32 ("double-single", about 2^-46 relative), built from exact
// sums and products as in project.wgsl. That is less precise than a double but far more precise than the
// margins: measured on an RTX 5080 (Vulkan) over 134 million pixels, the positions differ from the
// processor's by at most 1.4e-10 source pixels, the field angles by 6.2e-12 degrees and the opacities by
// 5.4e-13 (the test `the_device_positions_are_the_processors_within_a_fraction_of_the_margins` of
// doublefish-core prints them and fails above a hundredth of a margin).
//
// Differences from the CUDA kernel, all inside the margins:
// - the field angle is the arc tangent of (sideways, forward), not the arc cosine of forward / length. The
//   two are the same angle; the processor's arc cosine loses precision next to the lens axis (its argument
//   is rounded next to 1), so pixels within AXIS_MARGIN of the axis are left to the processor.
// - the arc tangent is taken from a table of 1025 angles and a short series around the nearest one.

struct Params {
    size: u32,          // pixels per eye side
    eye_count: u32,
    pixels: u32,        // size * size * eye_count
    row_stride: u32,    // invocations per dispatch row
    capacity: u32,      // entries of flags.pixels
    zero: u32,          // always 0; see exact()
    patch_count: u32,
    padding: u32,
    degrees_per_radian: vec2<f32>,  // 180 / pi as a double-single
    third: vec2<f32>,               // 1 / 3 as a double-single
}

struct Flags {
    count: atomic<u32>,
    pixels: array<u32>,
}

@group(0) @binding(0) var<uniform> params: Params;
// Four tables of `size` double-singles: sin and cos of the longitude of each column, sin and cos of the
// latitude of each row (the processor's own values).
@group(0) @binding(1) var<storage, read> tables: array<vec2<f32>>;
// 48 double-singles per eye; the layout is the enum of BuildMap.cu (RemapEyeMapper.WriteDeviceParameters).
@group(0) @binding(2) var<storage, read> eyes: array<vec2<f32>>;
// cos and sin of k * pi / 1024 for k = 0..1024, each a double-single.
@group(0) @binding(3) var<storage, read> arcs: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> flags: Flags;
// MapSample, 8 bytes: x = column (i16) | row (i16) << 16; y = phaseX | phaseY << 8 | opacity << 16.
@group(0) @binding(5) var<storage, read_write> map: array<vec2<u32>>;
// DpxSample, three floats per output pixel (x, y, opacity).
@group(0) @binding(6) var<storage, read_write> dpx_map: array<f32>;
// The processor's samples for the flagged pixels, in the order of flags.pixels: two or three words each.
@group(0) @binding(7) var<storage, read> patches: array<u32>;
// probe: eight floats per pixel (x, y, opacity and the field angle, each a double-single).
@group(0) @binding(8) var<storage, read_write> probed: array<f32>;

const OUTPUT_TO_LENS = 0u;
const OUTPUT_TO_MASK = 9u;
const HAS_MASK_MATRIX = 18u;
const MASK_MODE = 19u;
const HIDE_NEIGHBOUR_LENS = 20u;
const CENTER_X = 21u;
const CENTER_Y = 22u;
const RADIUS_90 = 23u;
const MAGNIFY_HORIZONTAL = 24u;
const MAGNIFY_VERTICAL = 25u;
const DISTORTION = 26u;
const FOV_DEGREES = 32u;
const FRAME_WIDTH = 33u;
const FRAME_HEIGHT = 34u;
const CENTER_SHIFT_X = 35u;
const CENTER_SHIFT_Y = 36u;
const FEATHER_WIDTH_DEGREES = 37u;
const NEIGHBOUR_FADE_START = 38u;
const NEIGHBOUR_FADE_END = 39u;
const MAX_MODELLED_FIELD_ANGLE = 40u;
const PIXEL_INDEX_OFFSET = 41u;
const PARAMETERS_PER_EYE = 48u;

// Margins inside which the device's value is not trusted (see the head of the file for the measured
// differences). ANGLE (degrees), POSITION (source pixels) and CODE (a 1/256 pixel code or a 1/65535
// opacity code) are those of the CUDA kernel; OPACITY is wider than its 1e-12, which is about what a
// double-single holds of an opacity.
const ANGLE_MARGIN = 1e-9;
const POSITION_MARGIN = 1e-7;
const CODE_MARGIN = 1e-5;
const OPACITY_MARGIN = 1e-10;
// sin of the field angle below which the processor's arc cosine is not reproduced closely enough.
const AXIS_MARGIN = 1e-3;

// Returns its argument; see project.wgsl. It pins every intermediate down as one rounded f32, without
// which the exact sums and products below are not exact.
fn exact(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.zero);
}

// ---- double-single arithmetic: (high, low), high = the f32 nearest to the value ----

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

fn ds(value: f32) -> vec2<f32> {
    return vec2<f32>(value, 0.0);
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

// The device's own division need not be correctly rounded: each quotient digit is corrected by the next.
fn div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let q1 = exact(a.x / b.x);
    var r = sub(a, mul_f(b, q1));
    let q2 = exact(r.x / b.x);
    r = sub(r, mul_f(b, q2));
    let q3 = exact(r.x / b.x);
    let q = quick_two_sum(q1, q2);
    return add(q, ds(q3));
}

// For a >= 0. The device's square root is only the first guess.
fn square_root(a: vec2<f32>) -> vec2<f32> {
    if (!(a.x > 0.0)) {
        return ds(0.0);
    }
    let s0 = exact(sqrt(a.x));
    let half = exact(0.5 / s0);
    var r = sub(a, two_product(s0, s0));
    let s1 = quick_two_sum(s0, exact(r.x * half));
    r = sub(a, mul(s1, s1));
    return add(s1, ds(exact(r.x * half)));
}

fn dot3(first: u32, right: vec2<f32>, up: vec2<f32>, forward: vec2<f32>) -> vec2<f32> {
    return add(add(mul(eyes[first], right), mul(eyes[first + 1u], up)), mul(eyes[first + 2u], forward));
}

// atan2(sideways, forward) in degrees, for sideways >= 0 and a direction that is not the null vector.
fn angle_degrees(sideways: vec2<f32>, forward: vec2<f32>) -> vec2<f32> {
    // The device's arc tangent only chooses the table entry; any neighbour would do.
    let guess = atan2(sideways.x, forward.x);
    let k = u32(clamp(guess * (1024.0 / 3.14159265), 0.0, 1024.0) + 0.5);
    let arc = arcs[k];
    let cosine = arc.xy;
    let sine = arc.zw;
    // The direction turned back by the table angle: a small angle is left.
    let along = add(mul(forward, cosine), mul(sideways, sine));
    let across = sub(mul(sideways, cosine), mul(forward, sine));
    let z = div(across, along);
    let z2 = mul(z, z);
    // atan z = z (1 - z^2 / 3 + z^4 / 5 - z^6 / 7), |z| < 0.002.
    let inner = exact(0.2 - exact(z2.x * (1.0 / 7.0)));
    let series = sub(ds(1.0), mul(z2, sub(params.third, mul_f(z2, inner))));
    let rest = mul(mul(z, series), params.degrees_per_radian);
    // k * 180 / 1024 is exact in an f32.
    return add(ds(f32(k) * 0.17578125), rest);
}

fn clamp_unit(value: vec2<f32>) -> vec2<f32> {
    if (value.x < 0.0) {
        return ds(0.0);
    }
    if (value.x > 1.0 || (value.x == 1.0 && value.y > 0.0)) {
        return ds(1.0);
    }
    return value;
}

struct Position {
    x: vec2<f32>,
    y: vec2<f32>,
    opacity: vec2<f32>,
    angle: vec2<f32>,
    uncertain: bool,
}

fn locate_position(pixel: u32, dpx: bool) -> Position {
    let size = params.size;
    let row_length = size * params.eye_count;
    let row = pixel / row_length;
    let in_row = pixel - row * row_length;
    let eye = in_row / size;
    let column = in_row - eye * size;
    let p = eye * PARAMETERS_PER_EYE;

    let sin_longitude = tables[column];
    let cos_longitude = tables[size + column];
    let sin_latitude = tables[2u * size + row];
    let cos_latitude = tables[3u * size + row];

    let right = mul(cos_latitude, sin_longitude);
    let up = sin_latitude;
    let forward = mul(cos_latitude, cos_longitude);

    let lens_right = dot3(p + OUTPUT_TO_LENS, right, up, forward);
    let lens_up = dot3(p + OUTPUT_TO_LENS + 3u, right, up, forward);
    let lens_forward = dot3(p + OUTPUT_TO_LENS + 6u, right, up, forward);

    var x = ds(0.0);
    var y = ds(0.0);
    var opacity = ds(0.0);
    var angle = ds(0.0);
    var uncertain = false;

    let sideways_squared = add(mul(lens_right, lens_right), mul(lens_up, lens_up));
    let length = square_root(add(sideways_squared, mul(lens_forward, lens_forward)));
    if (length.x > 0.0 && length.x < 3.0e38) {
        let sideways = square_root(sideways_squared);
        // cos and sin of atan2(up, right), as the ratio to the sideways length.
        var cos_around = ds(1.0);
        var sin_around = ds(0.0);
        if (sideways.x > 0.0) {
            cos_around = div(lens_right, sideways);
            sin_around = div(lens_up, sideways);
        }
        if (!(sideways.x > AXIS_MARGIN * length.x)) {
            uncertain = true;
        }

        let field_angle = angle_degrees(sideways, lens_forward);
        angle = field_angle;
        let max_angle = eyes[p + MAX_MODELLED_FIELD_ANGLE];
        let beyond = sub(field_angle, max_angle);
        var clamped = field_angle;
        if (beyond.x > 0.0) {
            clamped = max_angle;
        }
        let t = div(clamped, ds(90.0));
        var sum = ds(0.0);
        for (var index = 5; index >= 0; index--) {
            sum = mul(add(sum, eyes[p + DISTORTION + u32(index)]), t);
        }
        let radius = mul(mul(eyes[p + RADIUS_90], t), add(ds(1.0), div(sum, ds(100.0))));

        x = add(add(eyes[p + CENTER_X], mul(mul(radius, cos_around), eyes[p + MAGNIFY_HORIZONTAL])), eyes[p + CENTER_SHIFT_X]);
        y = add(sub(eyes[p + CENTER_Y], mul(mul(radius, sin_around), eyes[p + MAGNIFY_VERTICAL])), eyes[p + CENTER_SHIFT_Y]);
        let width = eyes[p + FRAME_WIDTH];
        let height = eyes[p + FRAME_HEIGHT];

        if (abs(beyond.x) < ANGLE_MARGIN) {
            uncertain = true;
        }

        if (beyond.x <= 0.0 || uncertain) {
            let past_width = sub(x, width);
            let past_height = sub(y, height);
            if (abs(x.x) < POSITION_MARGIN || abs(y.x) < POSITION_MARGIN ||
                abs(past_width.x) < POSITION_MARGIN || abs(past_height.x) < POSITION_MARGIN) {
                uncertain = true;
            }

            if (x.x >= 0.0 && y.x >= 0.0 && past_width.x <= 0.0 && past_height.x <= 0.0) {
                var mask_angle = field_angle;
                if (eyes[p + HAS_MASK_MATRIX].x != 0.0) {
                    let mask_right = dot3(p + OUTPUT_TO_MASK, right, up, forward);
                    let mask_up = dot3(p + OUTPUT_TO_MASK + 3u, right, up, forward);
                    let mask_forward = dot3(p + OUTPUT_TO_MASK + 6u, right, up, forward);
                    let mask_sideways = square_root(add(mul(mask_right, mask_right), mul(mask_up, mask_up)));
                    if (mask_sideways.x > 0.0 || mask_forward.x != 0.0) {
                        mask_angle = angle_degrees(mask_sideways, mask_forward);
                    } else {
                        uncertain = true;
                    }
                }

                let edge = mul_f(eyes[p + FOV_DEGREES], 0.5);
                let inside = sub(edge, mask_angle);
                let mode = eyes[p + MASK_MODE].x;
                if (mode == 0.0) {
                    opacity = ds(1.0);
                } else if (mode == 1.0) {
                    if (inside.x >= 0.0) {
                        opacity = ds(1.0);
                    }
                    if (abs(inside.x) < ANGLE_MARGIN) {
                        uncertain = true;
                    }
                } else {
                    let fade_start = sub(edge, eyes[p + FEATHER_WIDTH_DEGREES]);
                    let alpha = div(inside, sub(edge, fade_start));
                    opacity = clamp_unit(alpha);
                    if (dpx && abs(alpha.x) < OPACITY_MARGIN) {
                        uncertain = true;
                    }
                }

                if (eyes[p + HIDE_NEIGHBOUR_LENS].x != 0.0) {
                    // The horizontal fade follows the same ray as the picture.
                    var position = mul(t, cos_around);
                    if (position.x < 0.0) {
                        position = -position;
                    }
                    let fade_end = eyes[p + NEIGHBOUR_FADE_END];
                    let alpha = div(sub(fade_end, position), sub(fade_end, eyes[p + NEIGHBOUR_FADE_START]));
                    let neighbour = clamp_unit(alpha);
                    if (dpx && abs(alpha.x) < OPACITY_MARGIN) {
                        uncertain = true;
                    }
                    if (sub(neighbour, opacity).x < 0.0) {
                        opacity = neighbour;
                    }
                }
            }
        }
    }

    let offset = eyes[p + PIXEL_INDEX_OFFSET];
    return Position(sub(x, offset), sub(y, offset), opacity, angle, uncertain);
}

fn flag_position(pixel: u32, uncertain: bool) {
    if (uncertain) {
        let slot = atomicAdd(&flags.count, 1u);
        if (slot < params.capacity) {
            flags.pixels[slot] = pixel;
        }
    }
}

// floor(value) and the distance of value to the nearest whole number. |value| stays below 2^23.
struct Floored {
    whole: i32,
    distance: f32,
}

fn floor_of(value: vec2<f32>) -> Floored {
    let below = floor(value.x);
    let fraction = exact(value.x - below);
    var whole = i32(below);
    if (fraction == 0.0 && value.y < 0.0) {
        whole -= 1;
    }
    let t = exact(fraction + value.y);
    return Floored(whole, min(abs(t), abs(exact(1.0 - t))));
}

fn invocation(id: vec3<u32>) -> u32 {
    return id.y * params.row_stride + id.x;
}

@compute @workgroup_size(256)
fn build_map(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = invocation(id);
    if (id.x >= params.row_stride || pixel >= params.pixels) {
        return;
    }

    let position = locate_position(pixel, false);
    var sample = vec2<u32>(0u, 0u);
    let opacity_code = floor_of(add(mul_f(position.opacity, 65535.0), ds(0.5)));
    var uncertain = position.uncertain || opacity_code.distance < CODE_MARGIN;
    let code = u32(clamp(opacity_code.whole, 0, 65535));
    if (code != 0u || uncertain) {
        let x256 = floor_of(add(mul_f(position.x, 256.0), ds(0.5)));
        let y256 = floor_of(add(mul_f(position.y, 256.0), ds(0.5)));
        uncertain = uncertain || x256.distance < CODE_MARGIN || y256.distance < CODE_MARGIN;
        if (code != 0u) {
            let column = u32(x256.whole >> 8u) & 0xffffu;
            let row = u32(y256.whole >> 8u) & 0xffffu;
            let phase_x = u32(x256.whole) & 0xffu;
            let phase_y = u32(y256.whole) & 0xffu;
            sample = vec2<u32>(column | (row << 16u), phase_x | (phase_y << 8u) | (code << 16u));
        }
    }
    map[pixel] = sample;
    flag_position(pixel, uncertain);
}

// True when a double-single lies within `epsilon` of the middle between its f32 and the next one towards
// it, where rounding to f32 could go either way.
fn close_to_midpoint(value: vec2<f32>, epsilon: f32) -> bool {
    if (value.x == 0.0) {
        return true;
    }
    let bits = bitcast<u32>(value.x);
    let away = (value.y > 0.0) == (value.x > 0.0);
    let adjacent = bitcast<f32>(select(bits - 1u, bits + 1u, away));
    let half_gap = exact(abs(exact(adjacent - value.x)) * 0.5);
    return abs(exact(half_gap - abs(value.y))) <= epsilon;
}

@compute @workgroup_size(256)
fn build_dpx_map(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = invocation(id);
    if (id.x >= params.row_stride || pixel >= params.pixels) {
        return;
    }

    let position = locate_position(pixel, true);
    var sample = vec3<f32>(0.0, 0.0, 0.0);
    var uncertain = position.uncertain;
    if (position.opacity.x > 0.0) {
        let x = add(position.x, ds(0.5));
        let y = add(position.y, ds(0.5));
        sample = vec3<f32>(x.x, y.x, position.opacity.x);
        uncertain = uncertain || close_to_midpoint(x, POSITION_MARGIN) || close_to_midpoint(y, POSITION_MARGIN) ||
            (position.opacity.x < 1.0 && close_to_midpoint(position.opacity, OPACITY_MARGIN));
    }
    dpx_map[3u * pixel] = sample.x;
    dpx_map[3u * pixel + 1u] = sample.y;
    dpx_map[3u * pixel + 2u] = sample.z;
    flag_position(pixel, uncertain);
}

// Writes the samples the processor computed for the flagged pixels.
@compute @workgroup_size(256)
fn patch_map(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = invocation(id);
    if (id.x >= params.row_stride || index >= params.patch_count) {
        return;
    }
    map[flags.pixels[index]] = vec2<u32>(patches[2u * index], patches[2u * index + 1u]);
}

@compute @workgroup_size(256)
fn patch_dpx_map(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = invocation(id);
    if (id.x >= params.row_stride || index >= params.patch_count) {
        return;
    }
    let pixel = flags.pixels[index];
    dpx_map[3u * pixel] = bitcast<f32>(patches[3u * index]);
    dpx_map[3u * pixel + 1u] = bitcast<f32>(patches[3u * index + 1u]);
    dpx_map[3u * pixel + 2u] = bitcast<f32>(patches[3u * index + 2u]);
}

// Not a CUDA kernel: the unrounded position of every pixel, for the test that measures how far the
// device is from the processor.
@compute @workgroup_size(256)
fn probe(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixel = invocation(id);
    if (id.x >= params.row_stride || pixel >= params.pixels) {
        return;
    }
    let position = locate_position(pixel, true);
    let at = 8u * pixel;
    probed[at] = position.x.x;
    probed[at + 1u] = position.x.y;
    probed[at + 2u] = position.y.x;
    probed[at + 3u] = position.y.y;
    probed[at + 4u] = position.opacity.x;
    probed[at + 5u] = position.opacity.y;
    probed[at + 6u] = position.angle.x;
    probed[at + 7u] = position.angle.y;
}
