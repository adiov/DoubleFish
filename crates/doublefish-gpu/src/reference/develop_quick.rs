//! Scalar transliteration of src/DoubleFish.Core/Color/Cuda/DevelopQuick.cu, kernel for kernel.

/// `QuickImage` of DevelopQuick.cu.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuickImage {
    pub source_width: i32,
    pub source_height: i32,
    pub crop_x: i32,
    pub crop_y: i32,
    pub width: i32,
    pub height: i32,
    pub red_site: i32,
    pub maximum_code: i32,
}

pub const HORIZONTAL_TAP_RADIUS: i32 = 5;

fn reflect_edge(coordinate: i32, length: i32) -> i32 {
    if coordinate >= 0 && coordinate < length {
        return coordinate;
    }
    let period = 2 * (length - 1);
    let phase = coordinate.abs() % period;
    phase.min(period - phase)
}

fn clamp_code(value: i32, maximum: i32) -> i32 {
    value.max(0).min(maximum)
}

/// Kernel `prepareQuick`: the four vertical values (red, green, blue, refined green) of every work pixel,
/// `image.width + 10` per picture row.
pub fn prepare_quick(raw: &[u16], vertical: &mut [[u16; 4]], image: &QuickImage) {
    let work_width = image.width + 2 * HORIZONTAL_TAP_RADIUS;
    for pixel in 0..work_width * image.height {
        let row = pixel / work_width;
        let x = image.crop_x + (pixel - row * work_width) - HORIZONTAL_TAP_RADIUS;
        let y = image.crop_y + row;
        let column = reflect_edge(x, image.source_width);
        let at = |line: i32, column: i32| raw[(line * image.source_width + column) as usize] as i32;
        let far_above = reflect_edge(y - 2, image.source_height);
        let above = reflect_edge(y - 1, image.source_height);
        let center = y;
        let below = reflect_edge(y + 1, image.source_height);
        let far_below = reflect_edge(y + 2, image.source_height);

        let site = (((y & 1) << 1) | (x & 1)) ^ image.red_site;
        let maximum = image.maximum_code;
        let outer = maximum.min((at(far_above, column) + 6 * at(center, column) + at(far_below, column)) >> 3);
        let inner = maximum.min((at(above, column) + at(below, column)) >> 1);
        let (mut red, mut green, mut blue) = (0, 0, 0);
        match site {
            0 => {
                red = outer;
                green = inner;
            }
            1 => {
                green = outer;
                blue = inner;
            }
            2 => {
                green = outer;
                red = inner;
            }
            3 => {
                blue = outer;
                green = inner;
            }
            _ => {}
        }

        let refined = if site == 1 || site == 2 {
            maximum.min(at(center, column))
        } else {
            let left = reflect_edge(x - 1, image.source_width);
            let right = reflect_edge(x + 1, image.source_width);
            let far = at(far_above, left) + at(far_above, right) + at(far_below, left) + at(far_below, right);
            let horizontal = at(center, left) + at(center, right);
            let near = at(above, column) + at(below, column);
            let difference = (((horizontal - (far >> 1)) >> 1) - far) >> 3;
            clamp_code((difference + near + (horizontal >> 2)) >> 1, maximum)
        };
        vertical[pixel as usize] = [red as u16, green as u16, blue as u16, refined as u16];
    }
}

fn horizontal_color(center: i32, near: i32, far: i32, maximum: i32) -> i32 {
    maximum.min((far + 4 * near + 6 * center) >> 3)
}

fn horizontal_green(vertical: &[[u16; 4]], at: usize, maximum: i32) -> i32 {
    let w = |offset: i32| vertical[(at as i32 + offset) as usize][3] as i32;
    let center = w(0);
    let near = w(-1) + w(1);
    let middle = w(-2) + w(2);
    let far = w(-3) + w(3);
    let outer = w(-4) + w(4);
    let edge = w(-5) + w(5);
    let center_and_near = center + near;

    let wide_detail = ((((edge + far) >> 1) + middle + near) >> 2) - (outer >> 1);
    let wide = (((center_and_near >> 1) + wide_detail + far) >> 2) - (middle >> 1) + 2 * center;
    let narrow_detail = (((far + near) >> 1) - middle + near) >> 2;
    let narrow = ((((center_and_near - middle) >> 1) + narrow_detail + center_and_near) >> 2) + center;
    let doubled_maximum = 2 * maximum + 1;
    (clamp_code(wide, doubled_maximum) + clamp_code(narrow, doubled_maximum)) >> 2
}

/// Kernel `developQuick`: the packed R, G, B picture. `balanced_linear` holds three tables of
/// `maximum_code + 1` values; the matrix sum keeps the kernel's order (green, red, blue, black).
pub fn develop_quick(
    vertical: &[[u16; 4]],
    balanced_linear: &[f32],
    matrix: &[f32; 9],
    transfer: &[u16],
    rgb: &mut [u16],
    image: &QuickImage,
    linear_ceiling: i32,
) {
    for pixel in 0..image.width * image.height {
        let row = pixel / image.width;
        let taps = (pixel + 2 * HORIZONTAL_TAP_RADIUS * row + HORIZONTAL_TAP_RADIUS) as usize;
        let tap = |offset: i32, channel: usize| vertical[(taps as i32 + offset) as usize][channel] as i32;
        let maximum = image.maximum_code;
        let red = horizontal_color(tap(0, 0), tap(-1, 0) + tap(1, 0), tap(-2, 0) + tap(2, 0), maximum);
        let blue = horizontal_color(tap(0, 2), tap(-1, 2) + tap(1, 2), tap(-2, 2) + tap(2, 2), maximum);
        let green_outer = tap(-2, 1) + 6 * tap(0, 1) + tap(2, 1);
        let green_inner = tap(-1, 1) + tap(1, 1);
        let green = maximum.min(((green_outer >> 3) + (green_inner >> 1)) >> 1);
        let correction = ((horizontal_green(vertical, taps, maximum) - green) * 24) >> 5;

        let stride = maximum + 1;
        let red_linear = balanced_linear[clamp_code(red + correction, maximum) as usize];
        let green_linear = balanced_linear[(stride + clamp_code(green + correction, maximum)) as usize];
        let blue_linear = balanced_linear[(2 * stride + clamp_code(blue + correction, maximum)) as usize];
        for channel in 0..3 {
            let offset = channel * 3;
            let value = green_linear * matrix[offset + 1]
                + red_linear * matrix[offset]
                + blue_linear * matrix[offset + 2]
                + 512.0f32;
            rgb[pixel as usize * 3 + channel] = transfer[clamp_code(value as i32, linear_ceiling) as usize];
        }
    }
}
