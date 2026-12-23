//! Scalar transliteration of src/DoubleFish.Core/Color/Cuda/DevelopR5C.cu, kernel for kernel.
//!
//! Every function runs the kernel body for the items the C# caller launches, in the order of the CUDA
//! source: the same integer widths, truncating conversions and the same order of single-precision
//! operations (the CUDA file is built with --fmad=false; `mul_add` stands only where it calls `fmaf`).
//! An index outside a buffer, which is undefined in CUDA, panics here.

/// `Image` of DevelopR5C.cu: the coded mosaic, the active picture inside it and the Bayer table length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Image {
    pub width: i32,
    pub height: i32,
    pub x: i32,
    pub y: i32,
    pub crop_width: i32,
    pub crop_height: i32,
    pub bayer_code_count: i32,
}

impl Image {
    fn plane(&self) -> i32 {
        self.width * self.height
    }
}

/// `Optics` of DevelopR5C.cu: lens centres on the coded sensor, the timed profile's node counts and the
/// fixed-point Bayer gains.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Optics {
    pub first_x: f32,
    pub first_y: f32,
    pub second_x: f32,
    pub second_y: f32,
    pub pitch: f32,
    pub shading_count: i32,
    pub shift_count: i32,
    pub red_gain: i32,
    pub green_gain: i32,
    pub blue_gain: i32,
    pub shade: i32,
}

/// Rows of 24 floats in the profile buffer.
pub const PROFILE_ROW: usize = 24;
const SHADING_RADII: usize = 0;
const SHADING_VALUES: usize = 1;
const SHIFT_RADII: usize = 2;
const RED_SHIFTS: usize = 3;
const BLUE_SHIFTS: usize = 4;
/// Floats in the profile buffer: five rows.
pub const PROFILE_LENGTH: usize = 5 * PROFILE_ROW;

fn clip(value: i32, lo: i32, hi: i32) -> i32 {
    hi.min(lo.max(value))
}

/// Kernel `workingBayer`.
pub fn working_bayer(raw: &[u16], working: &mut [u16], table: &[u16], image: &Image) {
    for pixel in 0..image.plane() {
        let phase = 2 * ((pixel / image.width) & 1) + (pixel & 1);
        let channel = if phase == 0 {
            0
        } else if phase == 3 {
            2
        } else {
            1
        };
        working[pixel as usize] = table[(channel * image.bayer_code_count + raw[pixel as usize] as i32) as usize];
    }
}

/// Kernel `workingBayerCalibrated`.
pub fn working_bayer_calibrated(
    raw: &[u16],
    working: &mut [u16],
    table: &[u16],
    dither: &[u8],
    image: &Image,
    nominal: bool,
) {
    for pixel in 0..image.plane() {
        let x = pixel % image.width;
        let y = pixel / image.width;
        let channel = (x & 1) + (y & 1);
        let code = if nominal { ((raw[pixel as usize] as i32 + 2) >> 2).min(4095) } else { raw[pixel as usize] as i32 };
        let codes = if nominal { 4096 } else { image.bayer_code_count };
        let cases = if nominal { 7 } else { 3 };
        // CUDA's Bayer preparation numbers the reflected-column staging grid
        // one column to the right of the sensor grid.
        let offset = dither[((code + (x + 1) * (y + 1)) & 4095) as usize] as i32;
        working[pixel as usize] = table[((cases * channel + offset) * codes + code) as usize];
    }
}

fn gradient_weight(difference: i32) -> i32 {
    (256 + difference.abs() * 16) / 512
}

/// Kernel `interpolateGreen`.
pub fn interpolate_green(bayer: &[u16], green: &mut [u16], image: &Image) {
    let b = |index: i32| bayer[index as usize] as i32;
    for i in 0..image.plane() {
        let w = image.width;
        let x = i % w;
        let y = i / w;
        if x < 2 || x >= w - 2 || y < 2 || y >= image.height - 2 {
            continue;
        }
        if ((x ^ y) & 1) != 0 {
            green[i as usize] = bayer[i as usize];
            continue;
        }

        let c = 2 * b(i).min(16383);
        let (left, right, up, down) = (b(i - 1), b(i + 1), b(i - w), b(i + w));
        let horizontal_curve = c - b(i - 2).min(16383) - b(i + 2).min(16383);
        let vertical_curve = c - b(i - 2 * w).min(16383) - b(i + 2 * w).min(16383);
        let difference = (up - down).abs() + vertical_curve.abs() - (left - right).abs() - horizontal_curve.abs();
        let horizontal = clip((left + right) / 2 + horizontal_curve / 4, 0, 65535);
        let vertical = clip((up + down) / 2 + vertical_curve / 4, 0, 65535);
        if difference >= 511 {
            green[i as usize] = horizontal as u16;
        } else if difference <= -511 {
            green[i as usize] = vertical as u16;
        } else {
            let weight = 16 + (if difference < 0 { -1 } else { 1 }) * gradient_weight(difference);
            green[i as usize] = ((weight * horizontal + (32 - weight) * vertical) / 32) as u16;
        }
    }
}

fn delta(bayer: &[u16], green: &[u16], pixel: i32) -> i32 {
    bayer[pixel as usize] as i32 - green[pixel as usize] as i32
}

fn interpolate_color(bayer: &[u16], green: &[u16], i: i32, w: i32, axes: i32) -> i32 {
    if axes == 0 {
        return bayer[i as usize] as i32;
    }
    let value = if axes == 1 {
        (delta(bayer, green, i - 1) + delta(bayer, green, i + 1)) / 2
    } else if axes == 2 {
        (delta(bayer, green, i - w) + delta(bayer, green, i + w)) / 2
    } else {
        (delta(bayer, green, i - w - 1)
            + delta(bayer, green, i - w + 1)
            + delta(bayer, green, i + w - 1)
            + delta(bayer, green, i + w + 1))
            / 4
    };
    clip(green[i as usize] as i32 + value, 0, 65535)
}

fn select_difference(mut preferred: i32, alternate: i32, base: i32) -> i32 {
    if alternate.abs() < preferred.abs() {
        preferred = alternate;
    }
    if base.abs() <= preferred.abs() {
        base
    } else {
        preferred
    }
}

/// Kernel `workingYuv`.
pub fn working_yuv(bayer: &[u16], green: &[u16], luma: &mut [u16], cb: &mut [i16], cr: &mut [i16], image: &Image) {
    let b = |index: i32| bayer[index as usize] as i32;
    for i in 0..image.plane() {
        let w = image.width;
        let x = i % w;
        let y = i / w;
        if x < image.x - 1 || x > image.x + image.crop_width || y < image.y - 1 || y > image.y + image.crop_height {
            continue;
        }

        let camera_phase = ((y & 1) << 1) | (x & 1);
        let red = interpolate_color(bayer, green, i, w, camera_phase);
        let blue = interpolate_color(bayer, green, i, w, camera_phase ^ 3);
        let (upper, lower) = (i - w, i + w);
        let (far_upper, far_lower) = (upper - w, lower + w);
        let centre = b(i);
        let (left, right, up, down) = (b(i - 1), b(i + 1), b(upper), b(lower));
        let (horizontal_near, vertical_near) = (left + right, up + down);
        let (horizontal_far, vertical_far) = (b(i - 2) + b(i + 2), b(far_upper) + b(far_lower));
        let diagonal_sum = b(upper - 1) + b(upper + 1) + b(lower - 1) + b(lower + 1);
        let corner_sum = b(far_upper - 2) + b(far_upper + 2) + b(far_lower - 2) + b(far_lower + 2);
        let horizontal_gradient = (2 * centre - horizontal_far).abs() + (left - right).abs();
        let vertical_gradient = (2 * centre - vertical_far).abs() + (up - down).abs();
        let difference = vertical_gradient - horizontal_gradient;
        let weight = if difference.abs() >= 511 { 16 } else { gradient_weight(difference) };
        let at_green = ((x ^ y) & 1) != 0;
        let average = if at_green { (centre * 4 + diagonal_sum) / 8 } else { (horizontal_near + vertical_near) / 4 };
        let dominant =
            if at_green { centre } else { ((if difference >= 0 { horizontal_near } else { vertical_near }) + 1) / 2 };
        let refined_green = average + (((dominant - average) * weight) >> 4);
        luma[i as usize] = ((red * 1224 + refined_green * 2404 + blue * 468) >> 12) as u16;

        let horizontal =
            (6 * horizontal_near + b(far_upper - 1) + b(far_upper + 1) + b(far_lower - 1) + b(far_lower + 1)) >> 4;
        let vertical = (6 * vertical_near + b(upper - 2) + b(upper + 2) + b(lower - 2) + b(lower + 2)) >> 4;
        let same_color = (6 * (horizontal_far + vertical_far + 6 * centre) + corner_sum) >> 6;
        let diagonal = diagonal_sum >> 2;
        let base_green = if at_green { (diagonal_sum + 4 * centre) >> 3 } else { (horizontal_near + vertical_near) >> 2 };
        let (c_red, c_blue, mut green_for_red, mut green_for_blue) = match camera_phase ^ 1 {
            0 => (horizontal, vertical, diagonal, same_color),
            1 => (same_color, diagonal, vertical, horizontal),
            2 => (diagonal, same_color, horizontal, vertical),
            _ => (vertical, horizontal, same_color, diagonal),
        };
        if horizontal_gradient > vertical_gradient {
            std::mem::swap(&mut green_for_red, &mut green_for_blue);
        }
        let mut red_difference = c_red - green_for_red;
        let mut blue_difference = c_blue - green_for_blue;
        let (base_red, base_blue) = (c_red - base_green, c_blue - base_green);
        if base_red.abs() + base_blue.abs() <= red_difference.abs() + blue_difference.abs() {
            red_difference = select_difference(red_difference, c_red - green_for_blue, base_red);
            blue_difference = select_difference(blue_difference, c_blue - green_for_red, base_blue);
        }
        cb[i as usize] =
            clip((2048 * blue_difference - 691 * red_difference + base_green) / 4096, -32768, 32767) as i16;
        cr[i as usize] =
            clip((2048 * red_difference - 333 * blue_difference + base_green) / 4096, -32768, 32767) as i16;
    }
}

struct Rgb {
    r: i32,
    g: i32,
    b: i32,
}

fn to_rgb(y: i32, cb: i32, cr: i32, ceiling: i32) -> Rgb {
    let red = (2 * (2871 * cr + 2048 * y - cb) + 2048) / 4096;
    let green = (4098 * y - 2925 * cr - 1412 * cb + 2048) / 4096;
    let blue = (4095 * y + 7254 * cb + 2048) / 4096;
    Rgb { r: clip(red, 0, ceiling), g: clip(green, 0, ceiling), b: clip(blue, 0, ceiling) }
}

/// Kernel `cameraMatrix`, in place on the luma and chroma planes.
#[allow(clippy::too_many_arguments)]
pub fn camera_matrix(
    luma: &mut [u16],
    cb: &mut [i16],
    cr: &mut [i16],
    linear: &[u16],
    matrix: &[f32; 9],
    exposure: f32,
    ceiling: i32,
    image: &Image,
    fused_matrix: bool,
) {
    for i in 0..image.plane() {
        let x = i % image.width;
        let y = i / image.width;
        if x < image.x - 1 || x > image.x + image.crop_width || y < image.y || y > image.y + image.crop_height {
            continue;
        }
        // The processor starts the first active row at the first active pixel: the sample to its left keeps
        // its working chroma for the median (HqFrameDeveloper.DevelopStrips, first strip).
        if y == image.y && x < image.x {
            continue;
        }
        let i = i as usize;
        let rgb = to_rgb(luma[i] as i32, cb[i] as i32, cr[i] as i32, 16383);
        let r0 = (((linear[rgb.r as usize] as i32 - 512) as f32 * exposure) as i32) as f32;
        let g0 = (((linear[rgb.g as usize] as i32 - 512) as f32 * exposure) as i32) as f32;
        let b0 = (((linear[rgb.b as usize] as i32 - 512) as f32 * exposure) as i32) as f32;
        let (r, g, b);
        if fused_matrix {
            r = clip((b0.mul_add(matrix[2], r0.mul_add(matrix[0], g0 * matrix[1])) + 512.0f32) as i32, 0, ceiling);
            g = clip((b0.mul_add(matrix[5], r0.mul_add(matrix[3], g0 * matrix[4])) + 512.0f32) as i32, 0, ceiling);
            b = clip((b0.mul_add(matrix[8], r0.mul_add(matrix[6], g0 * matrix[7])) + 512.0f32) as i32, 0, ceiling);
        } else {
            r = clip((g0 * matrix[1] + r0 * matrix[0] + b0 * matrix[2] + 512.0f32) as i32, 0, ceiling);
            g = clip((r0 * matrix[3] + g0 * matrix[4] + b0 * matrix[5] + 512.0f32) as i32, 0, ceiling);
            b = clip((r0 * matrix[6] + g0 * matrix[7] + b0 * matrix[8] + 512.0f32) as i32, 0, ceiling);
        }
        luma[i] = ((1224 * r + 2404 * g + 468 * b) / 4096) as u16;
        cb[i] = ((-691 * r - 1356 * g + 2048 * b) / 4096) as i16;
        cr[i] = ((2048 * r - 1714 * g - 333 * b) / 4096) as i16;
    }
}

fn median3(a: i32, b: i32, c: i32) -> i32 {
    a.min(b).max(a.max(b).min(c))
}

struct OrderedColumn {
    lo: i32,
    mid: i32,
    hi: i32,
}

fn sort_column(source: &[i16], i: i32, w: i32) -> OrderedColumn {
    let (a, b, c) = (source[(i - w) as usize] as i32, source[i as usize] as i32, source[(i + w) as usize] as i32);
    let (lo, hi) = (a.min(b), a.max(b));
    OrderedColumn { lo: lo.min(c), mid: lo.max(hi.min(c)), hi: hi.max(c) }
}

fn median9(source: &[i16], i: i32, w: i32) -> i32 {
    let a = sort_column(source, i - 1, w);
    let b = sort_column(source, i, w);
    let c = sort_column(source, i + 1, w);
    median3(a.lo.max(b.lo).max(c.lo), median3(a.mid, b.mid, c.mid), a.hi.min(b.hi).min(c.hi))
}

/// Kernel `finishRgb`: the packed R, G, B picture of the crop.
pub fn finish_rgb(luma: &[u16], cb: &[i16], cr: &[i16], transfer: &[u16], output: &mut [u16], image: &Image) {
    let count = image.crop_width * image.crop_height;
    for pixel in 0..count {
        let index = (pixel / image.crop_width + image.y) * image.width + pixel % image.crop_width + image.x;
        let rgb = to_rgb(
            luma[index as usize] as i32,
            median9(cb, index, image.width),
            median9(cr, index, image.width),
            65535,
        );
        let pixel = pixel as usize;
        output[3 * pixel] = transfer[rgb.r as usize];
        output[3 * pixel + 1] = transfer[rgb.g as usize];
        output[3 * pixel + 2] = transfer[rgb.b as usize];
    }
}

// ---- Optical corrections and the installed colour table -------------------------------------------

// RawLensProfile.Profile.InterpolateForWorker
fn interpolate_profile(radii: &[f32], values: &[f32], count: i32, radius: f32) -> f32 {
    let mut end = 1usize;
    while (end as i32) < count - 1 && radius >= radii[end] {
        end += 1;
    }
    let quotient = (radius - radii[end - 1]) / (radii[end] - radii[end - 1]);
    let fraction = if quotient > 0.0f32 { quotient } else { 0.0f32 };
    let first = values[end - 1] * (1.0f32 - fraction);
    let last = values[end] * fraction;
    first + last
}

// RawLensProfile.PrepareHqIlluminationRow: one site, absolute coded coordinates.
fn shaded_linear(code: i32, x: i32, y: i32, forward: &[u16], profile: &[f32], optics: &Optics, width: i32) -> i32 {
    let second = x >= width / 2;
    let centre_x = if second { optics.second_x } else { optics.first_x };
    let centre_y = if second { optics.second_y } else { optics.first_y };
    let dy = y as f32 - centre_y;
    let dy_squared = dy * dy;
    let dx = x as f32 - centre_x;
    let sum = dx * dx + dy_squared;
    let radius_pixels = sum.sqrt();
    let scaled = optics.pitch * radius_pixels;
    let millimetres = scaled / 21.635f32;
    let radius = millimetres * 4095.0f32;
    let attenuation = interpolate_profile(
        &profile[SHADING_RADII * PROFILE_ROW..],
        &profile[SHADING_VALUES * PROFILE_ROW..],
        optics.shading_count,
        radius,
    );
    let shading_gain = 1.0f32 / (attenuation / 8191.0f32);
    let linear = forward[code as usize] as i32 - 512;
    let phase = 2 * (y & 1) + (x & 1);
    let white_balance_gain = if phase == 0 {
        optics.red_gain
    } else if phase == 3 {
        optics.blue_gain
    } else {
        optics.green_gain
    };
    let shaded = linear as f32 * shading_gain;
    let balanced = shaded * white_balance_gain as f32;
    let unit = balanced / 1024.0f32;
    let adjusted = (unit + 512.0f32) as i32;
    clip(adjusted, 0, 16383)
}

/// Kernel `shadeBayer`: peripheral illumination alone.
pub fn shade_bayer(
    raw: &[u16],
    working: &mut [u16],
    forward: &[u16],
    encode: &[u16],
    profile: &[f32],
    optics: &Optics,
    image: &Image,
) {
    for pixel in 0..image.plane() {
        working[pixel as usize] = encode[shaded_linear(
            raw[pixel as usize] as i32,
            pixel % image.width,
            pixel / image.width,
            forward,
            profile,
            optics,
            image.width,
        ) as usize];
    }
}

/// Kernel `linearBayer`: the camera-linear mosaic the aberration stage reads.
pub fn linear_bayer(
    raw: &[u16],
    linear: &mut [u16],
    forward: &[u16],
    gain_tables: &[u16],
    profile: &[f32],
    optics: &Optics,
    image: &Image,
) {
    for pixel in 0..image.plane() {
        let x = pixel % image.width;
        let y = pixel / image.width;
        if optics.shade != 0 {
            linear[pixel as usize] =
                shaded_linear(raw[pixel as usize] as i32, x, y, forward, profile, optics, image.width) as u16;
            continue;
        }
        let phase = 2 * (y & 1) + (x & 1);
        let channel = if phase == 0 {
            0
        } else if phase == 3 {
            2
        } else {
            1
        };
        linear[pixel as usize] = gain_tables[(channel * image.bayer_code_count + raw[pixel as usize] as i32) as usize];
    }
}

// RawChromaticAberration.PrepareRow without the reflected column in the source (mosaicOffset 1):
// the interpolated plane value at local column x (sensor column x - 1). channel 0 red, 1 green, 2 blue.
fn aberration_plane(source: &[u16], width: i32, height: i32, x: i32, y: i32, channel: i32) -> i32 {
    let row = |column: i32| source[(y * width + column) as usize] as i32;
    if x == 0 {
        return row(1);
    }
    if y == 0 || y == height - 1 {
        return row(x - 1);
    }
    if x == width - 1 {
        return row(width - 2);
    }
    let above = |column: i32| source[((y - 1) * width + column) as usize] as i32;
    let below = |column: i32| source[((y + 1) * width + column) as usize] as i32;
    let sensor = x - 1;
    let before = if x == 1 { 1 } else { sensor - 1 };
    let (centre, upper, lower) = (row(sensor), above(sensor), below(sensor));
    let horizontal = (row(before) + row(sensor + 1)) >> 1;
    let vertical = (upper + lower) >> 1;
    let diagonal = (above(before) + above(sensor + 1) + below(before) + below(sensor + 1)) >> 2;
    let phase = ((y & 1) << 1) | (x & 1);
    let (r, g, b) = match phase {
        0 => (horizontal, (centre + diagonal) >> 1, vertical),
        1 => (centre, (horizontal + vertical) >> 1, diagonal),
        2 => (diagonal, (horizontal + vertical) >> 1, centre),
        _ => (vertical, (centre + diagonal) >> 1, horizontal),
    };
    (if channel == 0 {
        r
    } else if channel == 1 {
        g
    } else {
        b
    }) as u16 as i32
}

// RawLensProfile.Bilinear
fn bilinear(upper_left: i32, upper_right: i32, lower_left: i32, lower_right: i32, fx: f32, fy: f32) -> i32 {
    let cross = (lower_right - upper_right - lower_left + upper_left) as f32 * fx;
    let cross_both = cross * fy;
    let across = (upper_right - upper_left) as f32 * fx;
    let down = (lower_left - upper_left) as f32 * fy;
    let sum = cross_both + across;
    let sum_down = sum + down;
    (sum_down + upper_left as f32) as i32
}

struct ShiftedAxis {
    first: i32,
    second: i32,
    fraction: f32,
}

// RawLensProfile.PrepareShiftedAxis
fn shifted_axis(origin: i32, sample: f32, length: i32, sensor_origin: i32) -> ShiftedAxis {
    let mut target = sample as i32;
    let mut fraction = sample - target as f32;
    if target < 0 {
        target = 0;
        fraction = 0.0;
    } else if target > length - 2 {
        target = length - 2;
        fraction = 1.0;
    }
    let corrected = origin + clip(target - origin - sensor_origin, -6, 6);
    ShiftedAxis { first: clip(corrected, 0, length - 1), second: clip(corrected + 1, 0, length - 1), fraction }
}

// RawLensProfile.CorrectChromaticSite and CorrectChromaticSample at local column x, sensor origin -1.
#[allow(clippy::too_many_arguments)]
fn corrected_site(
    source: &[u16],
    width: i32,
    height: i32,
    x: i32,
    y: i32,
    red: bool,
    profile: &[f32],
    optics: &Optics,
) -> i32 {
    let channel = if red { 0 } else { 2 };
    let second = x >= width / 2;
    let centre_x = if second { optics.second_x } else { optics.first_x };
    let centre_y = if second { optics.second_y } else { optics.first_y };
    let dx = (x - 1) as f32 - centre_x;
    let dy = y as f32 - centre_y;
    let xx = dx * dx;
    let yy = dy * dy;
    let radius = (xx + yy).sqrt();
    if radius == 0.0f32 {
        return aberration_plane(source, width, height, x, y, channel);
    }

    let pitch = optics.pitch;
    let scaled = radius * pitch;
    let millimetres = scaled / 21.635f32;
    let radius_units = millimetres * 4095.0f32;
    let shift = interpolate_profile(
        &profile[SHIFT_RADII * PROFILE_ROW..],
        &profile[(if red { RED_SHIFTS } else { BLUE_SHIFTS }) * PROFILE_ROW..],
        optics.shift_count,
        radius_units,
    );
    let shift_pixels = shift / pitch;
    let relative_scale = (shift_pixels + radius) / radius;
    let scaled_x = relative_scale * dx;
    let scaled_y = relative_scale * dy;
    let sample_x = scaled_x + centre_x;
    let sample_y = scaled_y + centre_y;

    let ax = shifted_axis(x, sample_x, width, -1);
    let ay = shifted_axis(y, sample_y, height, 0);
    let (fx, fy) = (ax.fraction, ay.fraction);
    let plane = |x: i32, y: i32, channel: i32| aberration_plane(source, width, height, x, y, channel);
    let shifted = bilinear(
        plane(ax.first, ay.first, channel),
        plane(ax.second, ay.first, channel),
        plane(ax.first, ay.second, channel),
        plane(ax.second, ay.second, channel),
        fx,
        fy,
    );

    let (left, right) = (0.max(x - 1), (width - 1).min(x + 1));
    let (above, below) = (0.max(y - 1), (height - 1).min(y + 1));
    let (inverse_x, inverse_y) = (1.0f32 - fx, 1.0f32 - fy);
    let g_above_left = plane(left, above, 1);
    let g_above = plane(x, above, 1);
    let g_above_right = plane(right, above, 1);
    let g_left = plane(left, y, 1);
    let g_centre = plane(x, y, 1);
    let g_right = plane(right, y, 1);
    let g_below_left = plane(left, below, 1);
    let g_below = plane(x, below, 1);
    let g_below_right = plane(right, below, 1);
    let lower_right = bilinear(g_below_right, g_below, g_right, g_centre, inverse_x, inverse_y);
    let lower_left = bilinear(g_below, g_below_left, g_centre, g_left, inverse_x, inverse_y);
    let upper_right = bilinear(g_right, g_centre, g_above_right, g_above, inverse_x, inverse_y);
    let upper_left = bilinear(g_centre, g_left, g_above, g_above_left, inverse_x, inverse_y);
    let smoothed = bilinear(lower_right, lower_left, upper_right, upper_left, 1.0f32 - inverse_x, 1.0f32 - inverse_y);
    clip(shifted + g_centre - smoothed, 0, 32767)
}

/// Kernel `correctAberration`: chromatic aberration on the camera-linear mosaic, then the working encode.
pub fn correct_aberration(
    linear: &[u16],
    working: &mut [u16],
    encode: &[u16],
    profile: &[f32],
    optics: &Optics,
    image: &Image,
) {
    let (width, height) = (image.width, image.height);
    for pixel in 0..width * height {
        let y = pixel / width;
        let x = pixel % width + 1;
        let red_row = (y & 1) == 0;
        let mut value = linear[pixel as usize] as i32;
        if x < width - 1 && (if red_row { (x & 1) == 1 } else { (x & 1) == 0 }) {
            value = corrected_site(linear, width, height, x, y, red_row, profile, optics);
        }
        working[pixel as usize] = encode[value.min(16383) as usize];
    }
}

// RawProfileLut.ExpandVideoRange
fn expand_video_range(code: i32) -> u16 {
    let offset = code as f32 - 4096.0f32;
    let unit = offset / 56064.0f32;
    let full = unit * 65535.0f32;
    (full.clamp(0.0f32, 65535.0f32) as i32) as u16
}

fn sample_raw_table(red: i32, green: i32, blue: i32, nodes: &[u16], stretch: bool) -> [u16; 3] {
    let corner = ((blue >> 11) * 33 * 33 + (green >> 11) * 33 + (red >> 11)) * 3;
    let (mut first_weight, mut first_stride) = ((red >> 5) & 63, 3);
    let (mut middle_weight, mut middle_stride) = ((green >> 5) & 63, 33 * 3);
    let (mut final_weight, mut final_stride) = ((blue >> 5) & 63, 33 * 33 * 3);
    if first_weight < middle_weight {
        std::mem::swap(&mut first_weight, &mut middle_weight);
        std::mem::swap(&mut first_stride, &mut middle_stride);
    }
    if middle_weight < final_weight {
        std::mem::swap(&mut middle_weight, &mut final_weight);
        std::mem::swap(&mut middle_stride, &mut final_stride);
    }
    if first_weight < middle_weight {
        std::mem::swap(&mut first_weight, &mut middle_weight);
        std::mem::swap(&mut first_stride, &mut middle_stride);
    }

    let b = corner + first_stride;
    let c = b + middle_stride;
    let d = c + final_stride;
    let wa = 64 - first_weight;
    let wb = first_weight - middle_weight;
    let wc = middle_weight - final_weight;
    let mut output = [0u16; 3];
    for channel in 0..3 {
        let node = |index: i32| nodes[(index + channel) as usize] as i32;
        let value = (node(corner) * wa + node(b) * wb + node(c) * wc + node(d) * final_weight) >> 6;
        output[channel as usize] = if stretch { expand_video_range(value) } else { value as u16 };
    }
    output
}

/// Kernel `applyTable`, in place on the packed picture. flags: 1 = stretch video range, 2 = HDR pre-table.
pub fn apply_table(rgb: &mut [u16], nodes: &[u16], pre_table: &[u16], flags: i32, image: &Image) {
    for pixel in 0..(image.crop_width * image.crop_height) as usize {
        let sample = &mut rgb[3 * pixel..3 * pixel + 3];
        let (mut red, mut green, mut blue) = (sample[0] as i32, sample[1] as i32, sample[2] as i32);
        if (flags & 2) != 0 {
            red = pre_table[red as usize] as i32;
            green = pre_table[green as usize] as i32;
            blue = pre_table[blue as usize] as i32;
        }
        sample.copy_from_slice(&sample_raw_table(red, green, blue, nodes, (flags & 1) != 0));
    }
}

/// Kernel `stabilizationLuma`: analysis luma of a packed RGB16 picture, with the weights `fused` as in
/// the CUDA kernel or with the products rounded as on the processor.
pub fn stabilization_luma(rgb: &[u16], nodes: &[u16], linear: &[u16], luma: &mut [f32], picture_length: usize, fused: bool) {
    for pixel in 0..picture_length {
        let sample = &rgb[3 * pixel..3 * pixel + 3];
        let mapped = sample_raw_table(sample[0] as i32, sample[1] as i32, sample[2] as i32, nodes, false);
        let green = linear[mapped[1] as usize] as f32 * 0.7152f32;
        let (red, blue) = (linear[mapped[0] as usize] as f32, linear[mapped[2] as usize] as f32);
        let code = if fused {
            blue.mul_add(0.0722f32, red.mul_add(0.2126f32, green))
        } else {
            green + red * 0.2126f32 + blue * 0.0722f32
        } as i32;
        luma[pixel] = 1.0f32.min(code as f32 / 16383.0f32);
    }
}

/// Kernel `componentsToBayer`: four Bayer samples from each cell of the four signed component planes.
/// `bayer` holds two 16-bit samples per word, the left one in the low half.
pub fn components_to_bayer(components: &[i16], bayer: &mut [u32], width: i32, cells: i32, median_bits: i32, cfa: i32) {
    for cell in 0..cells {
        let p0 = components[cell as usize] as i32;
        let p1 = components[(cells + cell) as usize] as i32;
        let p2 = components[(2 * cells + cell) as usize] as i32;
        let p3 = components[(3 * cells + cell) as usize] as i32;
        let luma = ((1 << (median_bits - 1)) + p0) * 1024;
        let mut green = luma - 168 * p1 - 585 * p3;
        let magnitude = ((green.abs() + 512) >> 9) & !1;
        green = if green < 0 { -magnitude } else { magnitude };
        let maximum = (1 << median_bits) - 1;

        let red = 0.max(((luma + 1510 * p3 + 512) >> 10).min(maximum)) as u32;
        let green1 = 0.max(((p2 + green + 1) >> 1).min(maximum)) as u32;
        let green2 = 0.max(((green - p2 + 1) >> 1).min(maximum)) as u32;
        let blue = 0.max(((luma + 1927 * p1 + 512) >> 10).min(maximum)) as u32;
        let mut top = if cfa < 2 { red | (green1 << 16) } else { green2 | (blue << 16) };
        let mut bottom = if cfa < 2 { green2 | (blue << 16) } else { red | (green1 << 16) };
        if (cfa & 1) != 0 {
            top = top.rotate_left(16);
            bottom = bottom.rotate_left(16);
        }
        let offset = (cell / width) * width + cell;
        bayer[offset as usize] = top;
        bayer[(offset + width) as usize] = bottom;
    }
}
