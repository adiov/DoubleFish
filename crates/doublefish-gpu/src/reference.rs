//! Scalar transliterations of the CUDA kernels in src/DoubleFish.Core/Remap/Cuda/ProjectRgb.cu and
//! src/DoubleFish.Core/Color/Cuda/ApplyCube.cu, and in the submodules those of
//! src/DoubleFish.Core/Color/Cuda/DevelopR5C.cu and DevelopQuick.cu.
//!
//! They are the yardstick for the WGSL kernels: the same operations in the same order on the processor.
//! `f32::mul_add` is used only where the CUDA source calls `__fmaf_rn` or `fmaf`.

pub mod develop_quick;
pub mod develop_r5c;

/// `MapSample` of ProjectRgb.cu: 8 bytes, little-endian.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MapSample {
    pub column: i16,
    pub row: i16,
    pub phase_x: u8,
    pub phase_y: u8,
    pub opacity: u16,
}

/// The exact-packing settings of `projectYuv` (`packingMatrix`, `packingFullRange`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packing444 {
    /// H.273 matrix coefficients: 9 selects BT.2020, any other non-zero value BT.709.
    pub matrix_coefficients: u32,
    pub full_range: bool,
}

#[allow(clippy::too_many_arguments)]
fn sample_channel(
    source: &[u16],
    sample: MapSample,
    weights: &[f32],
    width: i32,
    height: i32,
    offset: usize,
    step: usize,
) -> u16 {
    let weight_x = &weights[4 * sample.phase_x as usize..];
    let weight_y = &weights[4 * sample.phase_y as usize..];
    let column = sample.column as i32;
    let row = sample.row as i32;
    let interior = column >= 1 && column <= width - 7 && row >= 1 && row <= height - 3;
    let opacity = sample.opacity as f32 * (1.0f32 / 65535.0f32);

    let mut contributions = [0f32; 4];
    for x in 0..4 {
        let mut column_sum = 0f32;
        let input_x = (column - 1 + x).clamp(0, width - 1);
        for y in 0..4 {
            let input_y = (row - 1 + y).clamp(0, height - 1);
            let index = offset + (input_y * width + input_x) as usize * step;
            column_sum += source[index] as f32 * weight_y[y as usize];
        }
        contributions[x as usize] = column_sum * weight_x[x as usize];
    }

    let mut value = if interior {
        (contributions[0] + contributions[1]) + (contributions[2] + contributions[3])
    } else {
        ((contributions[0] + contributions[1]) + contributions[2]) + contributions[3]
    };
    if sample.opacity != 65535 {
        value *= opacity;
    }
    (value.clamp(0.0, 65535.0) + 0.5) as u16
}

/// Kernel `project`: three source planes to three output planes of 16-bit codes.
pub fn project(source: &[u16], map: &[MapSample], weights: &[f32], width: usize, height: usize) -> Vec<u16> {
    let out_plane = map.len();
    let in_plane = width * height;
    let mut output = vec![0u16; 3 * out_plane];
    for (pixel, &sample) in map.iter().enumerate() {
        if sample.opacity == 0 {
            continue;
        }
        for channel in 0..3 {
            output[channel * out_plane + pixel] =
                sample_channel(source, sample, weights, width as i32, height as i32, channel * in_plane, 1);
        }
    }
    output
}

fn pack444(value: f32, span: f32, offset: f32) -> u16 {
    let code = (value.mul_add(span, offset) + 0.5) as i32;
    code.clamp(0, 1023) as u16
}

/// Kernel `projectYuv`: Y'CbCr 4:4:4, the 10-bit code in the high bits of each 16-bit word. The source is
/// three planes in G, B, R order, or with `packed` one R, G, B triple per pixel.
#[allow(clippy::too_many_arguments)]
pub fn project_yuv(
    source: &[u16],
    map: &[MapSample],
    weights: &[f32],
    matrix: &[i64; 12],
    width: usize,
    height: usize,
    packed: bool,
    packing: Option<Packing444>,
) -> Vec<u16> {
    project_matched_yuv(source, map, weights, matrix, width, height, packed, packing, None)
}

/// The same with the R, G, B gains of the right half of each output row and the width of that row.
#[allow(clippy::too_many_arguments)]
pub fn project_matched_yuv(
    source: &[u16],
    map: &[MapSample],
    weights: &[f32],
    matrix: &[i64; 12],
    width: usize,
    height: usize,
    packed: bool,
    packing: Option<Packing444>,
    eye_match: Option<([f32; 3], usize)>,
) -> Vec<u16> {
    let out_plane = map.len();
    let in_plane = width * height;
    let mut output = vec![0u16; 3 * out_plane];
    for (pixel, &sample) in map.iter().enumerate() {
        let mut rgb = [0i64; 3];
        if sample.opacity != 0 {
            for (channel, code) in rgb.iter_mut().enumerate() {
                let (offset, step) = if packed { (channel, 3) } else { (((channel + 2) % 3) * in_plane, 1) };
                *code = sample_channel(source, sample, weights, width as i32, height as i32, offset, step) as i64;
            }
        }

        if let Some((gains, output_width)) = eye_match.filter(|&(_, output_width)| pixel % output_width >= output_width / 2) {
            debug_assert!(output_width.is_multiple_of(2));
            for (code, gain) in rgb.iter_mut().zip(gains) {
                *code = i64::from((*code as f32 * gain + 0.5) as u16);
            }
        }

        if let Some(packing) = packing {
            let r = rgb[0] as f32 / 65535.0;
            let g = rgb[1] as f32 / 65535.0;
            let b = rgb[2] as f32 / 65535.0;
            let bt2020 = packing.matrix_coefficients == 9;
            let kr = if bt2020 { 0.2627f32 } else { 0.2126 };
            let kg = if bt2020 { 0.6780f32 } else { 0.7152 };
            let kb = if bt2020 { 0.0593f32 } else { 0.0722 };
            let luma = b.mul_add(kb, r.mul_add(kr, g * kg));
            let cb = ((b - luma) * 0.5) / (1.0 - kb);
            let cr = ((r - luma) * 0.5) / (1.0 - kr);
            let full = packing.full_range;
            let chroma_span = if full { 1022.0 } else { 896.0 };
            output[pixel] =
                pack444(luma, if full { 1023.0 } else { 876.0 }, if full { 0.0 } else { 64.0 }) << 6;
            output[pixel + out_plane] = pack444(cb, chroma_span, 512.0) << 6;
            output[pixel + 2 * out_plane] = pack444(cr, chroma_span, 512.0) << 6;
            continue;
        }

        for plane in 0..3 {
            let row = &matrix[4 * plane..4 * plane + 4];
            let code = (row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2] + row[3]) >> 30;
            output[plane * out_plane + pixel] = (code.clamp(0, 1023) as u16) << 6;
        }
    }
    output
}

fn to_rgb24(mut value: f32, mask: u16) -> u8 {
    if mask != 65535 {
        value *= mask as f32 * (1.0f32 / 65535.0f32);
    }
    let rounded16 = (value.clamp(0.0, 65535.0) + 0.5f32) as u16 as u32;
    255u32.min((rounded16 + 128) >> 8) as u8
}

fn sum_columns(a: f32, b: f32, c: f32, d: f32, interior: bool) -> f32 {
    if interior {
        (a + b) + (c + d)
    } else {
        ((a + b) + c) + d
    }
}

/// Kernel `projectPackedRgb24`: packed RGB16 (one R, G, B triple per pixel) to tightly packed RGB24.
pub fn project_packed_rgb24(source: &[u16], map: &[MapSample], weights: &[f32], width: usize, height: usize) -> Vec<u8> {
    let (width, height) = (width as i32, height as i32);
    let mut output = vec![0u8; 3 * map.len()];
    for (pixel, &sample) in map.iter().enumerate() {
        let row_pixel = &mut output[3 * pixel..3 * pixel + 3];
        if sample.opacity == 0 {
            row_pixel.fill(0);
            continue;
        }

        let weight_x = &weights[4 * sample.phase_x as usize..];
        let weight_y = &weights[4 * sample.phase_y as usize..];
        let column = sample.column as i32;
        let row = sample.row as i32;
        let interior = column >= 1 && column <= width - 7 && row >= 1 && row <= height - 3;
        let mut row_offsets = [0i32; 4];
        for y in 0..4 {
            row_offsets[y as usize] = 3 * width * (height - 1).min(0.max(row - 1 + y));
        }

        let (mut red, mut green, mut blue) = ([0f32; 4], [0f32; 4], [0f32; 4]);
        for x in 0..4 {
            let offset = 3 * (width - 1).min(0.max(column - 1 + x as i32));
            let (mut r, mut g, mut b) = (0f32, 0f32, 0f32);
            for y in 0..4 {
                let at = (row_offsets[y] + offset) as usize;
                r += source[at] as f32 * weight_y[y];
                g += source[at + 1] as f32 * weight_y[y];
                b += source[at + 2] as f32 * weight_y[y];
            }
            red[x] = r * weight_x[x];
            green[x] = g * weight_x[x];
            blue[x] = b * weight_x[x];
        }

        row_pixel[0] = to_rgb24(sum_columns(red[0], red[1], red[2], red[3], interior), sample.opacity);
        row_pixel[1] = to_rgb24(sum_columns(green[0], green[1], green[2], green[3], interior), sample.opacity);
        row_pixel[2] = to_rgb24(sum_columns(blue[0], blue[1], blue[2], blue[3], interior), sample.opacity);
    }
    output
}

/// `DpxSample` of ProjectRgb.cu: a source position in pixels and an opacity, 12 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DpxSample {
    pub x: f32,
    pub y: f32,
    pub opacity: f32,
}

fn dpx_weights(fraction: f32) -> [f32; 4] {
    let first = 1.0f32 + fraction;
    let middle = 1.0f32 - fraction;
    let last = 2.0f32 - fraction;
    [
        ((5.0f32 - first) * first - 8.0f32) * first + 4.0f32,
        (fraction - 2.0f32) * fraction * fraction + 1.0f32,
        (middle - 2.0f32) * middle * middle + 1.0f32,
        ((5.0f32 - last) * last - 8.0f32) * last + 4.0f32,
    ]
}

fn dpx_code(value: f32, weight: f32, opacity: f32) -> u16 {
    // The CUDA build converts to 32 unsigned bits (saturating) and stores the low 16.
    (((value / weight).clamp(0.0, 65535.0) * opacity) as u32) as u16
}

/// Kernel `projectDpxRgb16`: three source planes to three output planes through a float-coordinate map.
pub fn project_dpx_rgb16(source: &[u16], map: &[DpxSample], width: usize, height: usize) -> Vec<u16> {
    let pixels = map.len();
    let (width, height) = (width as i32, height as i32);
    let mut output = vec![0u16; 3 * pixels];
    for (pixel, &sample) in map.iter().enumerate() {
        // Written as in the kernel, so that a NaN opacity is transparent too.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(sample.opacity > 0.0f32) {
            continue;
        }

        let x = sample.x - 0.5f32;
        let y = sample.y - 0.5f32;
        let first_x = (x - 1.0f32).floor() as i32;
        let first_y = (y - 1.0f32).floor() as i32;
        let wx = dpx_weights(x - x.floor());
        let wy = dpx_weights(y - y.floor());
        let (mut total, mut first, mut second, mut third) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let plane = (width * height) as usize;
        for (row, &weight_y) in wy.iter().enumerate() {
            let mut index =
                ((height - 1).min(0.max(first_y.wrapping_add(row as i32))) * width + (width - 1).min(0.max(first_x))) as usize;
            for (column, &weight_x) in wx.iter().enumerate() {
                let weight = weight_y * weight_x;
                total += weight;
                first += source[index] as f32 * weight;
                second += source[index + plane] as f32 * weight;
                third += source[index + 2 * plane] as f32 * weight;
                // Left-edge columns advance from the original stencil index, like the CPU sampler.
                index += ((first_x.wrapping_add(column as i32 + 1) as u32) < width as u32) as usize;
            }
        }

        output[pixel] = dpx_code(first, total, sample.opacity);
        output[pixel + pixels] = dpx_code(second, total, sample.opacity);
        output[pixel + 2 * pixels] = dpx_code(third, total, sample.opacity);
    }
    output
}

fn inner444(x: f32) -> f32 {
    x.mul_add(x * (x - 2.0f32), 1.0f32)
}

fn outer444(x: f32) -> f32 {
    x.mul_add(x.mul_add(5.0f32 - x, -8.0f32), 4.0f32)
}

fn weights444(fraction: f32) -> [f32; 4] {
    [outer444(1.0f32 + fraction), inner444(fraction), inner444(1.0f32 - fraction), outer444(2.0f32 - fraction)]
}

fn rgb444_channel(sum: f64, total: f32, opacity: f32) -> f32 {
    let code = (sum as f32 / total).max(0.0f32).min(65535.0f32) as u16;
    code as f32 / 65535.0f32 * opacity
}

/// Kernel `projectYuv444p10`: three source planes (G, B, R) through a float-coordinate map to Y'CbCr 4:4:4
/// planes, the 10-bit code in the low bits. Taps outside the picture are left out; the colours are summed in
/// double precision.
pub fn project_yuv444p10(source: &[u16], map: &[DpxSample], width: usize, height: usize, packing: Packing444) -> Vec<u16> {
    let pixels = map.len();
    let plane = width * height;
    let (width, height) = (width as i32, height as i32);
    let mut output = vec![0u16; 3 * pixels];
    let full = packing.full_range;
    for (pixel, &sample) in map.iter().enumerate() {
        // Written as in the kernel, so that values that are not numbers are black too.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(sample.opacity > 0.0f32)
            || !(sample.x >= 0.0f32 && sample.x <= width as f32 && sample.y >= 0.0f32 && sample.y <= height as f32)
        {
            output[pixel] = if full { 0 } else { 64 };
            output[pixel + pixels] = 512;
            output[pixel + 2 * pixels] = 512;
            continue;
        }

        let (x, y) = (sample.x - 0.5f32, sample.y - 0.5f32);
        let (floor_x, floor_y) = (x.floor(), y.floor());
        let (first_x, first_y) = (floor_x as i32 - 1, floor_y as i32 - 1);
        let (wx, wy) = (weights444(x - floor_x), weights444(y - floor_y));
        let mut total = 0.0f32;
        let (mut green, mut blue, mut red) = (0.0f64, 0.0f64, 0.0f64);
        let (start_x, end_x) = (first_x.max(0), width.min(first_x + 4));
        for row in first_y.max(0)..height.min(first_y + 4) {
            let offset = (row * width) as usize;
            for column in start_x..end_x {
                let index = offset + column as usize;
                let weight = wy[(row - first_y) as usize] * wx[(column - first_x) as usize];
                total += weight;
                // `__fma_rn`: the product of a 16-bit sample and a float is exact in double precision.
                green += source[index] as f64 * weight as f64;
                blue += source[index + plane] as f64 * weight as f64;
                red += source[index + 2 * plane] as f64 * weight as f64;
            }
        }

        let r = rgb444_channel(red, total, sample.opacity);
        let g = rgb444_channel(green, total, sample.opacity);
        let b = rgb444_channel(blue, total, sample.opacity);
        let bt2020 = packing.matrix_coefficients == 9;
        let kr = if bt2020 { 0.2627f32 } else { 0.2126 };
        let kg = if bt2020 { 0.6780f32 } else { 0.7152 };
        let kb = if bt2020 { 0.0593f32 } else { 0.0722 };
        let luma = b.mul_add(kb, r.mul_add(kr, g * kg));
        let cb = ((b - luma) * 0.5) / (1.0 - kb);
        let cr = ((r - luma) * 0.5) / (1.0 - kr);
        let chroma_span = if full { 1022.0 } else { 896.0 };
        output[pixel] = pack444(luma, if full { 1023.0 } else { 876.0 }, if full { 0.0 } else { 64.0 });
        output[pixel + pixels] = pack444(cb, chroma_span, 512.0);
        output[pixel + 2 * pixels] = pack444(cr, chroma_span, 512.0);
    }
    output
}
/// The first steps of `applyCube`, which depend on one sample alone: for each channel (red, green, blue)
/// and each 16-bit code, the grid cell and the weight within it.
pub fn cube_axis(size: usize, domain_max: [f64; 3]) -> (Vec<u32>, Vec<f64>) {
    let last = size as i32 - 1;
    let scale = 1.0 / 65535.0f64;
    let mut cells = Vec::with_capacity(3 * 65536);
    let mut weights = Vec::with_capacity(3 * 65536);
    for maximum in domain_max {
        for code in 0..65536u32 {
            let mut value = code as f64 * scale;
            value /= maximum;
            value = if value < 0.0 { 0.0 } else if value > 1.0 { 1.0 } else { value };
            value *= last as f64;
            let index = (value as i32).min(last - 1);
            cells.push(index as u32);
            weights.push(value - index as f64);
        }
    }
    (cells, weights)
}

/// Kernel `applyCube` for one pixel: packed R, G, B in, R, G, B out.
pub fn apply_cube_pixel(rgb: [u16; 3], table: &[f64], cells: &[u32], weights: &[f64], size: usize) -> [u16; 3] {
    let at = |channel: usize| channel * 65536 + rgb[channel] as usize;
    let corner = (cells[at(2)] as usize * size + cells[at(1)] as usize) * size + cells[at(0)] as usize;
    let (mut first, mut middle, mut last) = (weights[at(0)], weights[at(1)], weights[at(2)]);
    let (mut first_stride, mut middle_stride, mut last_stride) = (1, size, size * size);
    if first < middle {
        std::mem::swap(&mut first, &mut middle);
        std::mem::swap(&mut first_stride, &mut middle_stride);
    }
    if middle < last {
        std::mem::swap(&mut middle, &mut last);
        std::mem::swap(&mut middle_stride, &mut last_stride);
    }
    if first < middle {
        std::mem::swap(&mut first, &mut middle);
        std::mem::swap(&mut first_stride, &mut middle_stride);
    }

    let a = 3 * corner;
    let b = 3 * (corner + first_stride);
    let c = 3 * (corner + first_stride + middle_stride);
    let d = 3 * (corner + first_stride + middle_stride + last_stride);
    let (wa, wb, wc) = (1.0 - first, first - middle, middle - last);
    let mut output = [0u16; 3];
    for channel in 0..3 {
        let mut value =
            ((table[a + channel] * wa + table[b + channel] * wb) + table[c + channel] * wc) + table[d + channel] * last;
        value = if value < 0.0 { 0.0 } else if value > 1.0 { 1.0 } else { value };
        // rint: to the nearest, a tie to the even code.
        output[channel] = (value * 65535.0).round_ties_even() as u16;
    }
    output
}

/// Kernel `applyCube`: a .cube table on a packed 16-bit R, G, B frame.
pub fn apply_cube(source: &[u16], table: &[f64], domain_max: [f64; 3], size: usize) -> Vec<u16> {
    let (cells, weights) = cube_axis(size, domain_max);
    source
        .chunks_exact(3)
        .flat_map(|pixel| apply_cube_pixel([pixel[0], pixel[1], pixel[2]], table, &cells, &weights, size))
        .collect()
}