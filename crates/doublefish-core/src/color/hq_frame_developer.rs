//! Port of src/DoubleFish.Core/Color/HqFrameDeveloper.cs.
//!
//! Full-size, normal-quality developer for calibrated RGGB RAW mosaics.
//!
//! The C# rents the nine working planes of a strip from `ArrayPool` without clearing them. It
//! writes every sample that reaches the picture before reading it (the stages read unwritten
//! samples only for the sharpening detail of the halo ring, which is not composited), so the
//! planes are cleared here for every strip, and the picture does not depend on what they held
//! (`the_picture_does_not_depend_on_the_scratch_contents` below). The C# sharpening detail lives
//! in the storage of the red plane; it has a plane of its own here.
//!
//! The C# also rejects a mosaic that overlaps the RGB buffer; a `&[u16]` and a `&mut [u16]` cannot
//! overlap in Rust.

use rayon::prelude::*;

use super::hq_color_recipe::HqColorRecipe;
use super::hq_noise_reduction;
use super::hq_sharpness;
use super::linear_hq_bayer::LinearHqBayer;
use super::{high_quality_chroma, hq_chroma_median, hq_color_differences, hq_green_interpolation};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::calibration::raw_calibration_tables::RawCalibrationTables;
use crate::calibration::raw_chromatic_aberration;
use crate::calibration::raw_optical_corrections::RawOpticalCorrections;
use crate::CancellationToken;

const GUARD: i32 = 4;
const STRIP_HEIGHT: i32 = 48;
const WORKING_PLANES: i32 = 9;

/// Develops the active crop (X, Y, width, height) of an RGGB mosaic to packed RGB48.
///
/// C# defaults: `white_balance_1024` null (1024, 1024, 1024: red, green, blue), `optical_corrections`
/// null, `sharpness` default (none), `noise_reduction` 0, `bayer_preparation` null,
/// `correct_aberration_before_noise` false.
///
/// The C# class `CudaHqFrameDeveloper` does the same on the graphics processor; with the cargo
/// feature `gpu` that is `device_frame_developers::DeviceHqFrameDeveloper`, and
/// `ffmpeg::cinema_raw_full_development_session` chooses between the two.
#[allow(clippy::too_many_arguments)]
pub(crate) fn develop(
    mosaic: &[u16],
    width: i32,
    height: i32,
    active_crop: (i32, i32, i32, i32),
    calibration: &RawCalibrationTables,
    recipe: &HqColorRecipe,
    output_rgb48: &mut [u16],
    cancellation_token: &CancellationToken,
    white_balance_1024: Option<(i32, i32, i32)>,
    optical_corrections: Option<&RawOpticalCorrections>,
    sharpness: hq_sharpness::Settings,
    noise_reduction: i32,
    bayer_preparation: Option<&LinearHqBayer>,
    correct_aberration_before_noise: bool,
) -> Result<()> {
    develop_with_scratch(
        mosaic,
        width,
        height,
        active_crop,
        calibration,
        recipe,
        output_rgb48,
        cancellation_token,
        white_balance_1024,
        optical_corrections,
        sharpness,
        noise_reduction,
        bayer_preparation,
        correct_aberration_before_noise,
        0,
    )
}

/// [`develop`]; `scratch_fill` is what the working planes hold before each strip.
#[allow(clippy::too_many_arguments)]
fn develop_with_scratch(
    mosaic: &[u16],
    width: i32,
    height: i32,
    active_crop: (i32, i32, i32, i32),
    calibration: &RawCalibrationTables,
    recipe: &HqColorRecipe,
    output_rgb48: &mut [u16],
    cancellation_token: &CancellationToken,
    white_balance_1024: Option<(i32, i32, i32)>,
    optical_corrections: Option<&RawOpticalCorrections>,
    sharpness: hq_sharpness::Settings,
    noise_reduction: i32,
    bayer_preparation: Option<&LinearHqBayer>,
    correct_aberration_before_noise: bool,
    scratch_fill: u16,
) -> Result<()> {
    let (x, y, active_width, active_height) = active_crop;
    let guard = if sharpness.strength > 0 { GUARD + hq_sharpness::HALO } else { GUARD };
    if width <= 0
        || height <= 0
        || i64::from(width) * i64::from(height) != mosaic.len() as i64
        || active_width <= 0
        || active_height <= 0
        || x < guard + 1
        || y < guard
        || i64::from(x) + i64::from(active_width) + i64::from(guard) > i64::from(width)
        || i64::from(y) + i64::from(active_height) + i64::from(guard) > i64::from(height)
        || i64::from(active_width) * i64::from(active_height) * 3 != output_rgb48.len() as i64
    {
        return Err(Error::Argument(
            "The RAW active area and Bayer margins must fit the mosaic and developed RGB buffer.".to_string(),
        ));
    }

    let gains = white_balance_1024.unwrap_or((1024, 1024, 1024));
    if noise_reduction != 0 {
        if i64::from(x) + i64::from(active_width) + i64::from(guard) + 1 > i64::from(width) {
            return Err(Error::Argument(
                "The noise stage requires a reflected Bayer phase margin to the right of the active area.".to_string(),
            ));
        }

        let mut filtered = hq_noise_reduction::develop(
            mosaic,
            width,
            height,
            calibration,
            noise_reduction,
            gains,
            optical_corrections,
            cancellation_token,
            correct_aberration_before_noise,
        )?;
        if !correct_aberration_before_noise {
            if let Some(optics) = optical_corrections.filter(|optics| optics.chromatic_aberration) {
                let mut corrected = vec![0_u16; mosaic.len()];
                raw_chromatic_aberration::copy_and_correct(
                    &filtered.bayer,
                    width,
                    height,
                    &mut corrected,
                    optics,
                    cancellation_token,
                    true,
                )
                .map_err(Error::from)?;
                filtered.bayer = corrected;
            }
        }
        return develop_strips(
            &filtered.bayer,
            width,
            (x + 1, y, active_width, active_height),
            calibration,
            recipe,
            output_rgb48,
            cancellation_token,
            gains,
            None,
            false,
            sharpness,
            guard,
            Some((&filtered.red_difference, &filtered.blue_difference)),
            None,
            scratch_fill,
        );
    }

    let Some(optics) = optical_corrections.filter(|optics| optics.chromatic_aberration) else {
        return develop_strips(
            mosaic,
            width,
            active_crop,
            calibration,
            recipe,
            output_rgb48,
            cancellation_token,
            gains,
            optical_corrections,
            false,
            sharpness,
            guard,
            None,
            bayer_preparation,
            scratch_fill,
        );
    };

    let mut linear = vec![0_u16; mosaic.len()];
    prepare_linear_mosaic(mosaic, width, &mut linear, calibration, optics, gains, cancellation_token)?;
    raw_chromatic_aberration::correct_in_place(&mut linear, width, height, optics, cancellation_token, false)
        .map_err(Error::from)?;
    develop_strips(
        &linear,
        width,
        active_crop,
        calibration,
        recipe,
        output_rgb48,
        cancellation_token,
        gains,
        None,
        true,
        sharpness,
        guard,
        None,
        None,
        scratch_fill,
    )
}

fn prepare_linear_mosaic(
    mosaic: &[u16],
    width: i32,
    linear: &mut [u16],
    calibration: &RawCalibrationTables,
    optics: &RawOpticalCorrections,
    gains: (i32, i32, i32),
    cancellation_token: &CancellationToken,
) -> Result<()> {
    let (red_gain, green_gain, blue_gain) = gains;
    let red = calibration.get_hq_bayer_linear(red_gain).map_err(Error::from)?;
    let green = calibration.get_hq_bayer_linear(green_gain).map_err(Error::from)?;
    let blue = calibration.get_hq_bayer_linear(blue_gain).map_err(Error::from)?;
    let full_width = width as usize;
    throw_if_cancellation_requested(cancellation_token)?;
    linear.par_chunks_mut(full_width).enumerate().try_for_each(|(row, destination)| -> Result<()> {
        throw_if_cancellation_requested(cancellation_token)?;
        let source = &mosaic[row * full_width..(row + 1) * full_width];
        let red_row = (row & 1) == 0;
        if optics.peripheral_illumination {
            return optics
                .profile
                .prepare_hq_illumination_row(
                    source,
                    destination,
                    0,
                    row as i32,
                    width,
                    optics.first_half_centre,
                    optics.second_half_centre,
                    calibration,
                    if red_row { red_gain } else { green_gain },
                    if red_row { green_gain } else { blue_gain },
                )
                .map_err(Error::from);
        }

        let even: &[u16] = if red_row { &red } else { &green };
        let odd: &[u16] = if red_row { &green } else { &blue };
        // The C# runs past the end of a row of odd width (`IndexOutOfRangeException`); the
        // aberration correction that follows refuses such a mosaic here.
        for (column, (target, &code)) in destination.iter_mut().zip(source).enumerate() {
            *target = if (column & 1) == 0 { even[usize::from(code)] } else { odd[usize::from(code)] };
        }
        Ok(())
    })
}

/// The working planes of one strip.
#[derive(Default)]
struct Scratch {
    bayer: Vec<u16>,
    green: Vec<u16>,
    red: Vec<u16>,
    blue: Vec<u16>,
    luma: Vec<u16>,
    cb: Vec<i16>,
    cr: Vec<i16>,
    median_cb: Vec<i16>,
    median_cr: Vec<i16>,
    detail: Vec<i16>,
}

impl Scratch {
    fn reset(&mut self, plane_length: usize, fill: u16, sharpen: bool) {
        for plane in [&mut self.bayer, &mut self.green, &mut self.red, &mut self.blue, &mut self.luma] {
            plane.clear();
            plane.resize(plane_length, fill);
        }
        for plane in [&mut self.cb, &mut self.cr, &mut self.median_cb, &mut self.median_cr] {
            plane.clear();
            plane.resize(plane_length, fill as i16);
        }
        self.detail.clear();
        if sharpen {
            self.detail.resize(plane_length, fill as i16);
        }
    }
}

/// `noise` holds the filtered (red, blue) colour differences of the noise stage; `mosaic` is then
/// its filtered Bayer plane.
#[allow(clippy::too_many_arguments)]
fn develop_strips(
    mosaic: &[u16],
    width: i32,
    active_crop: (i32, i32, i32, i32),
    calibration: &RawCalibrationTables,
    recipe: &HqColorRecipe,
    output_rgb48: &mut [u16],
    cancellation_token: &CancellationToken,
    gains: (i32, i32, i32),
    optical_corrections: Option<&RawOpticalCorrections>,
    is_camera_linear: bool,
    sharpness: hq_sharpness::Settings,
    guard: i32,
    noise: Option<(&[i16], &[i16])>,
    bayer_preparation: Option<&LinearHqBayer>,
    scratch_fill: u16,
) -> Result<()> {
    let (x, y, active_width, active_height) = active_crop;

    // The native HQ chroma stencil expects GRBG. An odd source-column
    // origin and an even source-row origin normalize the camera's RGGB.
    let left = if noise.is_none() { (x - guard - 1) | 1 } else { (x - guard) & !1 };
    let working_width = x + active_width + guard - left;
    let active_x = x - left;
    let sharpen = sharpness.strength > 0;
    let halo = if sharpen { hq_sharpness::HALO } else { 1 };
    let (red_gain, green_gain, blue_gain) = gains;
    let red_working = calibration.get_hq_bayer_working(red_gain).map_err(Error::from)?;
    let green_working = calibration.get_hq_bayer_working(green_gain).map_err(Error::from)?;
    let blue_working = calibration.get_hq_bayer_working(blue_gain).map_err(Error::from)?;
    let encode = calibration.hq_linear_to_working();
    let full_width = width as usize;
    let columns = working_width as usize;
    let strip_samples = STRIP_HEIGHT as usize * active_width as usize * 3;
    throw_if_cancellation_requested(cancellation_token)?;
    // Each strip writes its own rows of the picture from the mosaic only.
    output_rgb48.par_chunks_mut(strip_samples).enumerate().try_for_each_init(Scratch::default, |scratch, (strip, destination)| {
        throw_if_cancellation_requested(cancellation_token)?;
        let first_row = strip as i32 * STRIP_HEIGHT;
        let rows = STRIP_HEIGHT.min(active_height - first_row);
        let first_source_y = y + first_row;
        let top = (first_source_y - guard) & !1;
        let working_height = first_source_y + rows + guard - top;
        let active_y = first_source_y - top;
        let plane_length = working_width.checked_mul(working_height).ok_or(Error::Overflow)?;
        plane_length.checked_mul(WORKING_PLANES).ok_or(Error::Overflow)?;
        scratch.reset(plane_length as usize, scratch_fill, sharpen);
        let Scratch { bayer, green, red, blue, luma, cb, cr, median_cb, median_cr, detail } = scratch;
        for row in 0..working_height as usize {
            let source = (top as usize + row) * full_width + left as usize;
            let target = row * columns;
            let input = &mosaic[source..source + columns];
            let output = &mut bayer[target..target + columns];
            if let Some((red_difference, blue_difference)) = noise {
                output.copy_from_slice(input);
                cb[target..target + columns].copy_from_slice(&blue_difference[source..source + columns]);
                cr[target..target + columns].copy_from_slice(&red_difference[source..source + columns]);
                continue;
            }
            let first_cfa_row = (row & 1) == 0;
            if is_camera_linear {
                for (sample, &code) in output.iter_mut().zip(input) {
                    *sample = encode[usize::from(code).min(encode.len() - 1)];
                }
                continue;
            }

            if let Some(optics) = optical_corrections.filter(|optics| optics.peripheral_illumination) {
                optics
                    .profile
                    .prepare_hq_illumination_row(
                        input,
                        output,
                        left,
                        top + row as i32,
                        width,
                        optics.first_half_centre,
                        optics.second_half_centre,
                        calibration,
                        if first_cfa_row { green_gain } else { blue_gain },
                        if first_cfa_row { red_gain } else { green_gain },
                    )
                    .map_err(Error::from)?;
                for sample in output.iter_mut() {
                    *sample = encode[usize::from(*sample)];
                }
                continue;
            }

            if let Some(bayer_preparation) = bayer_preparation {
                bayer_preparation.prepare_row(input, output, left, top + row as i32);
                continue;
            }

            let even: &[u16] = if first_cfa_row { &green_working } else { &blue_working };
            let odd: &[u16] = if first_cfa_row { &red_working } else { &green_working };
            for (column, (sample, &code)) in output.iter_mut().zip(input).enumerate() {
                *sample = if (column & 1) == 0 { even[usize::from(code)] } else { odd[usize::from(code)] };
            }
        }

        let green_area = (2, 2, working_width - 4, working_height - 4);
        let rgb_area = (3, 3, working_width - 6, working_height - 6);
        hq_green_interpolation::apply(bayer, green, working_width, green_area, 1, noise.is_some())?;
        hq_color_differences::apply(bayer, green, red, blue, working_width, rgb_area, 1)?;
        hq_green_interpolation::refine(bayer, green, working_width, green_area, 1)?;
        let chroma_area = (active_x - halo, active_y - halo, active_width + 2 * halo, rows + 2 * halo);
        let output_area = (active_x, active_y, active_width, rows);
        if noise.is_some() {
            recipe.apply_noise_reduced_matrix(red, green, blue, luma, cb, cr, working_width, chroma_area)?;
        } else {
            high_quality_chroma::apply(bayer, red, green, blue, luma, cb, cr, working_width, chroma_area)?;
            // Baseline conversion starts at the first active pixel. The row above it and the
            // pixel to its left retain working chroma for the median. Sharpening converts the whole halo.
            if strip == 0 && !sharpen {
                recipe.apply_camera_matrix(luma, cb, cr, working_width, (active_x, active_y, active_width + 1, 1))?;
                recipe.apply_camera_matrix(luma, cb, cr, working_width, (active_x - 1, active_y + 1, active_width + 2, rows))?;
            } else {
                recipe.apply_camera_matrix(luma, cb, cr, working_width, chroma_area)?;
            }

            hq_chroma_median::apply(cb, median_cb, working_width, output_area)?;
            hq_chroma_median::apply(cr, median_cr, working_width, output_area)?;
        }
        if sharpen {
            hq_sharpness::apply(
                luma,
                detail,
                working_width,
                working_height,
                chroma_area,
                sharpness.strength,
                sharpness.fineness,
                sharpness.threshold,
                recipe.sharpness_composite().exposure_factor(),
                calibration.hq_sharpening_threshold(),
                recipe.uses_cuda_detail_math(),
            )?;
        }

        let (chroma_blue, chroma_red): (&[i16], &[i16]) = if noise.is_none() { (median_cb, median_cr) } else { (cb, cr) };
        recipe.write_rgb48(luma, chroma_blue, chroma_red, working_width, output_area, destination, detail)
    })
}

/// Deterministic inputs and reference reader shared by the development tests.
#[cfg(test)]
pub(crate) mod oracle_support {
    use std::sync::OnceLock;

    use crate::api::RawGamma;
    use crate::calibration::raw_calibration_tables::RawCalibrationTables;
    use crate::calibration::raw_camera_profile::RawCameraProfile;
    use crate::calibration::raw_lens_profile::RawLensProfile;
    use crate::calibration::raw_optical_corrections::RawOpticalCorrections;
    use crate::color::hq_color_recipe::HqColorRecipe;
    use crate::color::linear_hq_bayer::LinearHqBayer;
    use crate::color::numeric::to_u16;
    use crate::color::quick_demosaic::oracle_support::Lcg;
    use crate::color::raw_color_development::RawWhiteBalanceGains;
    use crate::support::cmath;

    pub(crate) const R5C: u32 = 0x4000_0218;
    pub(crate) const R5: u32 = 0x8000_0421;
    pub(crate) const R5_MARK_II: u32 = 0x8000_0496;
    pub(crate) const R6_V: u32 = 0x8000_0517;
    pub(crate) const R6_MARK_III: u32 = 0x8000_0518;

    /// A ramp with a Bayer pattern, noise and a few outliers, in codes 0..=mask.
    pub(crate) fn mosaic(seed: u32, width: i32, height: i32, mask: i32) -> Vec<u16> {
        let mut lcg = Lcg::new(seed);
        let mut words = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let a = i32::from(lcg.next());
                let b = i32::from(lcg.next());
                let mut value = 300 + 11 * x + 7 * y + 160 * (x & 1) + 90 * (y & 1) + (a & 255);
                if (b & 31) == 0 {
                    value = b;
                }
                words.push((value & mask) as u16);
            }
        }
        words
    }

    /// The profile of a camera model, read from a maker note as the C# tests build it.
    pub(crate) fn camera(model: u32) -> RawCameraProfile {
        if model != R5C {
            let mut linear = [73_u8, 73, 42, 0, 8, 0, 0, 0, 1, 0, 16, 0, 4, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            linear[18..22].copy_from_slice(&model.to_le_bytes());
            return RawCameraProfile::from_maker_note(&linear).expect("a linear profile");
        }

        let mut data = [0_u8; 66];
        data[0] = b'I';
        data[1] = b'I';
        data[2..4].copy_from_slice(&42_u16.to_le_bytes());
        data[4..8].copy_from_slice(&8_u32.to_le_bytes());
        data[8..10].copy_from_slice(&2_u16.to_le_bytes());
        data[10..12].copy_from_slice(&0x0010_u16.to_le_bytes());
        data[12..14].copy_from_slice(&4_u16.to_le_bytes());
        data[14..18].copy_from_slice(&1_u32.to_le_bytes());
        data[18..22].copy_from_slice(&R5C.to_le_bytes());
        data[22..24].copy_from_slice(&0x4034_u16.to_le_bytes());
        data[24..26].copy_from_slice(&3_u16.to_le_bytes());
        data[26..30].copy_from_slice(&14_u32.to_le_bytes());
        data[30..34].copy_from_slice(&38_u32.to_le_bytes());
        let body_trim: [i16; 9] = [2040, -128, 64, 12, 2051, -7, 5, -20, 2046];
        for (index, value) in body_trim.iter().enumerate() {
            data[38 + index * 2..40 + index * 2].copy_from_slice(&value.to_le_bytes());
        }
        RawCameraProfile::from_maker_note(&data).expect("the R5 C profile")
    }

    /// Table kinds: 0 R5 C, 1 R5 C detail, 2 R5 II linear, 3 R5 II calibrated, 4 R6 V calibrated,
    /// 5 R5 calibrated (nominal), 6 R6 III linear, 7 R6 V linear, 8 the made-up camera of CudaRawOpticsTests.
    pub(crate) fn tables(kind: i32) -> &'static RawCalibrationTables {
        let for_camera =
            |model: u32, bits: i32, calibrated: bool| RawCalibrationTables::for_camera(Some(&camera(model)), bits, calibrated).expect("tables");
        match kind {
            0 => for_camera(R5C, 12, false),
            1 => RawCalibrationTables::for_r5c_detail(),
            2 => for_camera(R5_MARK_II, 14, false),
            3 => for_camera(R5_MARK_II, 14, true),
            4 => for_camera(R6_V, 14, true),
            5 => for_camera(R5, 14, true),
            6 => for_camera(R6_MARK_III, 14, false),
            7 => for_camera(R6_V, 14, false),
            _ => {
                static MADE_UP: OnceLock<RawCalibrationTables> = OnceLock::new();
                MADE_UP.get_or_init(made_up_tables)
            }
        }
    }

    pub(crate) fn code_mask(table_kind: i32) -> i32 {
        if matches!(table_kind, 0 | 1 | 8) { 4095 } else { 16383 }
    }

    fn made_up_tables() -> RawCalibrationTables {
        let forward: Vec<u16> = (0..4096_i32).map(|code| 16383.min(448 + code * 4 + code * code / 9000) as u16).collect();
        let inverse: Vec<u16> = (0..16384_i32).map(|code| 16304.min(code) as u16).collect();
        let encode: Vec<u16> = (0..16384_i32)
            .map(|code| to_u16((16304.0 * cmath::pow(f64::from(code) / 16383.0, 0.6)).round_ties_even()))
            .collect();
        let decode: Vec<u16> = (0..16384_i32)
            .map(|code| to_u16((16815.0 * cmath::pow(f64::from(code) / 16383.0, 1.0 / 0.6)).round_ties_even()))
            .collect();
        RawCalibrationTables::new(forward, inverse, encode, decode, vec![0; 1024])
    }

    fn profile() -> RawLensProfile {
        let shading_radii: [u16; 5] = [0, 20, 45, 80, 200];
        let shading: [u16; 5] = [8191, 8000, 7200, 6000, 3000];
        let radii: [u16; 5] = [17, 31, 39, 54, 78];
        let red: [u16; 5] = [0x4185, 0x4500, 0x4ae3, 0x1000, 0x3e15];
        let blue: [u16; 5] = [0x3c0a, 0x1000, 0x33d2, 0x4300, 0x5000];
        let mut packet = vec![0_u8; 0x3da];
        let mut set_word = |offset: usize, value: u16| packet[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
        set_word(0, 0x3061);
        set_word(0x20, 4400);
        set_word(0x80, shading_radii.len() as u16);
        set_word(0x82, radii.len() as u16);
        set_word(0x3d8, 0x40);
        for i in 0..radii.len() {
            let offset = i * 2;
            set_word(0x86 + offset, shading[i]);
            set_word(0x16c + offset, shading_radii[i]);
            set_word(0x252 + offset, red[i]);
            set_word(0x280 + offset, blue[i]);
            set_word(0x2ae + offset, radii[i]);
        }
        RawLensProfile::try_read(&packet).expect("the test profile")
    }

    /// Optics kinds: 0 none, 1 illumination, 2 aberration, 3 both.
    pub(crate) fn optics(kind: i32, width: i32) -> Option<RawOpticalCorrections> {
        (kind != 0).then(|| RawOpticalCorrections {
            profile: profile(),
            first_half_centre: (width as f32 * 0.25 + 1.37, 57.81),
            second_half_centre: (width as f32 * 0.75 - 1.38, 63.19),
            peripheral_illumination: (kind & 1) != 0,
            chromatic_aberration: (kind & 2) != 0,
        })
    }

    /// Table kind, range, red gain, blue gain, black before truncation, nominal.
    pub(crate) const PREPARATIONS: [(i32, i32, i32, i32, bool, bool); 7] = [
        (3, 8000, 2162, 1353, false, false),
        (3, 20478, 2162, 1353, false, false),
        (4, 20478, 1336, 2738, true, false),
        (5, 10239, 1942, 1928, false, true),
        (5, 10239, 1942, 1928, true, true),
        (3, 16000, 0, 1024, true, false),
        (3, 30000, 5000, 300, true, false),
    ];

    /// The preparation `index` of [`PREPARATIONS`], built on the given tables.
    pub(crate) fn preparation(index: usize, tables: &RawCalibrationTables) -> LinearHqBayer {
        let (_, range, red, blue, add_black, nominal) = PREPARATIONS[index];
        LinearHqBayer::new(tables, range, red, blue, add_black, nominal)
    }

    /// Camera, table kind, range index, residual stops, gamma, calibrated HQ, installed output gamma.
    pub(crate) const HQ_RECIPES: [(u32, i32, i32, f32, RawGamma, bool, Option<RawGamma>); 11] = [
        (R5C, 0, 12, 0.5, RawGamma::CanonLog2, false, None),
        (R5C, 1, 24, 0.0, RawGamma::CanonLog3, false, None),
        (R5C, 0, 36, -1.25, RawGamma::Bt709, false, None),
        (R5C, 0, 0, 2.5, RawGamma::WideDr, false, None),
        (R5C, 0, 18, 0.3, RawGamma::Dci, false, None),
        (R5_MARK_II, 3, 28, 0.0, RawGamma::CanonLog2, true, None),
        (R5, 5, 28, 0.7, RawGamma::CanonLog2, true, Some(RawGamma::CanonLog2)),
        (R6_V, 4, 36, 1.0, RawGamma::CanonLog2, true, Some(RawGamma::CanonLog3)),
        (R6_MARK_III, 6, 30, -0.4, RawGamma::CanonLog2, false, Some(RawGamma::Cmt709)),
        (R5C, 0, 12, 0.5, RawGamma::CanonLog2, false, Some(RawGamma::Pq)),
        (R5C, 8, 12, 0.5, RawGamma::CanonLog2, false, None),
    ];

    pub(crate) fn hq_recipe(index: usize) -> HqColorRecipe {
        let (model, table_kind, range_index, residual_stops, gamma, calibrated, installed) = HQ_RECIPES[index];
        HqColorRecipe::new(&camera(model), tables(table_kind), range_index, residual_stops, gamma, calibrated, installed)
            .expect("a recipe")
    }

    /// One file of the oracle, read front to back.
    pub(crate) struct Expected {
        file_name: String,
        bytes: Vec<u8>,
        position: usize,
    }

    impl Expected {
        /// `None` (after printing a note) when the oracle has not been run on this machine.
        pub(crate) fn open(file_name: &str) -> Option<Expected> {
            let path = crate::support::test_support::reference_folder("color-dev/out")?.join(file_name);
            let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("Cannot read {file_name}: {e}"));
            Some(Expected { file_name: file_name.to_owned(), bytes, position: 0 })
        }

        fn expect<const N: usize>(&mut self, actual: impl Iterator<Item = [u8; N]>, what: &str) {
            for (index, word) in actual.enumerate() {
                let expected = &self.bytes[self.position..self.position + N];
                assert_eq!(expected, word, "{}: {what}, word {index} (little-endian bytes)", self.file_name);
                self.position += N;
            }
        }

        pub(crate) fn expect_u8(&mut self, actual: &[u8], what: &str) {
            self.expect(actual.iter().map(|value| [*value]), what);
        }

        pub(crate) fn expect_u16(&mut self, actual: &[u16], what: &str) {
            self.expect(actual.iter().map(|value| value.to_le_bytes()), what);
        }

        pub(crate) fn expect_i16(&mut self, actual: &[i16], what: &str) {
            self.expect(actual.iter().map(|value| value.to_le_bytes()), what);
        }

        pub(crate) fn expect_i32(&mut self, actual: &[i32], what: &str) {
            self.expect(actual.iter().map(|value| value.to_le_bytes()), what);
        }

        /// Compares the bits.
        pub(crate) fn expect_f32(&mut self, actual: &[f32], what: &str) {
            self.expect(actual.iter().map(|value| value.to_le_bytes()), what);
        }

        /// Compares the bits.
        pub(crate) fn expect_f64(&mut self, actual: &[f64], what: &str) {
            self.expect(actual.iter().map(|value| value.to_le_bytes()), what);
        }

        /// The oracle's `WriteGains`: 0 for none, or 1 and the three gains.
        pub(crate) fn expect_gains(&mut self, actual: Option<RawWhiteBalanceGains>, what: &str) {
            match actual {
                None => self.expect_i32(&[0], what),
                Some(gains) => {
                    self.expect_i32(&[1], what);
                    self.expect_f64(&[gains.red, gains.green, gains.blue], what);
                }
            }
        }

        /// Checks that the whole file was compared.
        pub(crate) fn finish(self) {
            assert_eq!(self.bytes.len(), self.position, "{}: not all of the file was compared", self.file_name);
            println!("{}: {} bytes identical", self.file_name, self.position);
        }
    }
}

#[cfg(test)]
mod oracle_tests {
    use super::oracle_support::{code_mask, hq_recipe, mosaic, optics, preparation, tables, Expected};
    use super::*;

    const WIDTH: i32 = 160;
    const HEIGHT: i32 = 128;

    /// One frame of the oracle's `FrameCases`. The recipe and the preparation index the lists of
    /// `oracle_support`.
    #[derive(Clone, Copy)]
    struct FrameCase {
        tables: i32,
        recipe: usize,
        crop: (i32, i32, i32, i32),
        gains: Option<(i32, i32, i32)>,
        optics: i32,
        sharpness: (i32, i32, i32),
        noise: i32,
        preparation: Option<usize>,
        before: bool,
    }

    const fn case(tables: i32, recipe: usize, crop: (i32, i32, i32, i32)) -> FrameCase {
        FrameCase { tables, recipe, crop, gains: None, optics: 0, sharpness: (0, 0, 0), noise: 0, preparation: None, before: false }
    }

    fn frame_cases() -> Vec<FrameCase> {
        vec![
            case(0, 0, (9, 8, 140, 100)),
            FrameCase { gains: Some((1800, 1024, 1600)), ..case(0, 0, (10, 9, 139, 101)) },
            FrameCase { sharpness: (5, 5, 2), ..case(0, 0, (12, 7, 131, 97)) },
            FrameCase { gains: Some((1500, 1024, 1300)), sharpness: (10, 0, 10), ..case(1, 1, (11, 10, 136, 100)) },
            FrameCase { noise: 1, ..case(0, 0, (9, 8, 140, 100)) },
            FrameCase { gains: Some((1800, 1024, 1600)), noise: 2, ..case(1, 1, (10, 9, 138, 99)) },
            FrameCase { sharpness: (7, 10, 1), noise: 3, ..case(0, 0, (12, 10, 130, 96)) },
            FrameCase { optics: 1, ..case(0, 0, (9, 8, 140, 100)) },
            FrameCase { optics: 2, ..case(0, 0, (9, 8, 140, 100)) },
            FrameCase { gains: Some((1700, 1024, 1400)), optics: 3, sharpness: (4, 3, 5), ..case(0, 0, (10, 9, 138, 100)) },
            FrameCase { optics: 3, noise: 2, ..case(0, 0, (9, 8, 140, 100)) },
            FrameCase { optics: 3, noise: 2, before: true, ..case(0, 0, (9, 8, 140, 100)) },
            FrameCase { optics: 2, noise: 1, ..case(0, 0, (10, 8, 139, 100)) },
            FrameCase { preparation: Some(1), ..case(3, 5, (9, 8, 140, 100)) },
            FrameCase { sharpness: (6, 4, 3), preparation: Some(2), ..case(4, 7, (11, 9, 137, 99)) },
            FrameCase { preparation: Some(3), ..case(5, 6, (9, 8, 140, 100)) },
            FrameCase { sharpness: (8, 6, 4), ..case(6, 8, (12, 12, 130, 90)) },
            FrameCase { gains: Some((1700, 1024, 1400)), optics: 3, ..case(8, 10, (9, 8, 140, 100)) },
            case(0, 0, (20, 20, 30, 10)),
            FrameCase { gains: Some((2100, 1024, 1400)), noise: 2, ..case(2, 5, (9, 8, 140, 100)) },
            FrameCase { sharpness: (3, 7, 0), noise: 1, ..case(0, 9, (13, 11, 128, 49)) },
        ]
    }

    fn develop_case(case: &FrameCase, seed: u32, scratch_fill: u16) -> Vec<u16> {
        let calibration = tables(case.tables);
        let bayer = mosaic(seed, WIDTH, HEIGHT, code_mask(case.tables));
        let mut output = vec![0_u16; (case.crop.2 * case.crop.3 * 3) as usize];
        let preparation = case.preparation.map(|index| preparation(index, calibration));
        let optics = optics(case.optics, WIDTH);
        let (strength, fineness, threshold) = case.sharpness;
        develop_with_scratch(
            &bayer,
            WIDTH,
            HEIGHT,
            case.crop,
            calibration,
            &hq_recipe(case.recipe),
            &mut output,
            &CancellationToken::none(),
            case.gains,
            optics.as_ref(),
            hq_sharpness::Settings::new(strength, fineness, threshold),
            case.noise,
            preparation.as_ref(),
            case.before,
            scratch_fill,
        )
        .unwrap();
        output
    }

    #[test]
    fn develop_matches_the_oracle() {
        let Some(mut expected) = Expected::open("frame.bin") else { return };
        for (index, case) in frame_cases().iter().enumerate() {
            let output = develop_case(case, 8000 + index as u32, 0);
            expected.expect_u16(&output, &format!("frame case {index}"));
        }
        expected.finish();
    }

    /// The C# rents its working planes without clearing them.
    #[test]
    fn the_picture_does_not_depend_on_the_scratch_contents() {
        for (index, case) in frame_cases().iter().enumerate() {
            let cleared = develop_case(case, 8000 + index as u32, 0);
            for fill in [0xA5C3, 0xFFFF, 0x3FFF] {
                assert!(cleared == develop_case(case, 8000 + index as u32, fill), "frame case {index}, fill {fill:#x}");
            }
        }
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let calibration = tables(0);
        let recipe = hq_recipe(0);
        let bayer = mosaic(1, WIDTH, HEIGHT, 4095);
        let none = CancellationToken::none();
        let run = |crop: (i32, i32, i32, i32), sharpness: i32, noise: i32, token: &CancellationToken| {
            let mut output = vec![0_u16; (crop.2.max(0) * crop.3.max(0) * 3) as usize];
            develop(
                &bayer,
                WIDTH,
                HEIGHT,
                crop,
                calibration,
                &recipe,
                &mut output,
                token,
                None,
                None,
                hq_sharpness::Settings::new(sharpness, 5, 2),
                noise,
                None,
                false,
            )
        };
        assert!(run((5, 4, 151, 120), 0, 0, &none).is_ok());
        // The left margin, the margins of the sharpening halo, the reflected column of the noise stage.
        assert!(matches!(run((4, 4, 151, 120), 0, 0, &none), Err(Error::Argument(_))));
        assert!(matches!(run((5, 4, 151, 120), 1, 0, &none), Err(Error::Argument(_))));
        assert!(matches!(run((5, 4, 152, 120), 0, 0, &none), Err(Error::Argument(_))));
        assert!(matches!(run((5, 4, 151, 121), 0, 0, &none), Err(Error::Argument(_))));
        assert!(matches!(run((5, 4, 151, 120), 0, 1, &none), Err(Error::Argument(_))));
        assert!(matches!(run((5, 4, 150, 120), 0, 4, &none), Err(Error::ArgumentOutOfRange(_))));
        assert!(run((5, 4, 150, 120), 0, 3, &none).is_ok());

        let source = crate::CancellationTokenSource::new();
        source.cancel();
        assert!(matches!(run((5, 4, 150, 120), 0, 0, &source.token()), Err(Error::Cancelled)));
        assert!(matches!(run((5, 4, 150, 120), 0, 2, &source.token()), Err(Error::Cancelled)));
    }
}
