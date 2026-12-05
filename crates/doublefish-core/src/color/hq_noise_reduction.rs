//! Port of src/DoubleFish.Core/Color/HqNoiseReduction.cs.
//!
//! The full-camera CPU noise stage before HQ white balance and demosaicing.
//!
//! The C# runs its loops over rows, channels and pyramid levels with `Parallel.For`; every
//! iteration writes its own row or plane from values that are complete before the loop starts, so
//! the result does not depend on the threads here either.

use std::sync::OnceLock;

use rayon::prelude::*;

use super::monotone_curve::MonotoneCurve;
use super::{hq_chroma_median, hq_noise_pyramid};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::calibration::raw_calibration_tables::RawCalibrationTables;
use crate::calibration::raw_chromatic_aberration;
use crate::calibration::raw_optical_corrections::RawOpticalCorrections;
use crate::support::dotnet_math;
use crate::CancellationToken;

const LEVELS: usize = 7;
const CHANNELS: usize = 4;

/// The filtered mosaic (GRBG, with the reflected left column) and the two filtered colour
/// differences at full size (`HqNoiseReduction.Planes`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Planes {
    pub(crate) bayer: Vec<u16>,
    pub(crate) red_difference: Vec<i16>,
    pub(crate) blue_difference: Vec<i16>,
}

/// The weights (of 1024) of the unfiltered signal by camera-linear level (in steps of 16), one
/// table of 1024 entries per noise reduction level 1 to 3: the measured tables of the EOS R5 C
/// detail calibration, or the general ones.
pub(crate) fn retention(uses_r5c_detail_calibration: bool) -> &'static [Vec<i32>; 3] {
    static RETENTION: OnceLock<[Vec<i32>; 3]> = OnceLock::new();
    static R5C_RETENTION: OnceLock<[Vec<i32>; 3]> = OnceLock::new();
    if uses_r5c_detail_calibration {
        R5C_RETENTION.get_or_init(create_r5c_retention)
    } else {
        RETENTION.get_or_init(create_retention)
    }
}

/// Filters a padded RGGB mosaic. `gains` are the (red, green, blue) white balance in units of
/// 1/1024. The C# default of `correct_aberration_before_noise` is false.
#[allow(clippy::too_many_arguments)]
pub(crate) fn develop(
    mosaic: &[u16],
    width: i32,
    height: i32,
    calibration: &RawCalibrationTables,
    level: i32,
    gains: (i32, i32, i32),
    optical_corrections: Option<&RawOpticalCorrections>,
    cancellation_token: &CancellationToken,
    correct_aberration_before_noise: bool,
) -> Result<Planes> {
    if width < 64
        || height < 64
        || (width & 1) != 0
        || (height & 1) != 0
        || i64::from(width) * i64::from(height) != mosaic.len() as i64
    {
        return Err(Error::Argument("The noise stage requires a padded, even-sized R5 C Bayer plane.".to_string()));
    }

    if level < 1 {
        return Err(Error::ArgumentOutOfRange(format!(
            "level ('{level}') must be greater than or equal to '1'. (Parameter 'level')"
        )));
    }
    if level > 3 {
        return Err(Error::ArgumentOutOfRange(format!(
            "level ('{level}') must be less than or equal to '3'. (Parameter 'level')"
        )));
    }
    let retention: &[i32] = &retention(calibration.uses_r5c_detail_calibration())[(level - 1) as usize];

    // The sensor buffer is RGGB. Canon processes a GRBG buffer, with the
    // missing left Bayer phase reflected from the second source column,
    // and applies the chosen white balance before the pyramids.
    let (red_gain, green_gain, blue_gain) = gains;
    let red_linear = calibration.get_hq_bayer_linear(red_gain).map_err(Error::from)?;
    let green_linear = calibration.get_hq_bayer_linear(green_gain).map_err(Error::from)?;
    let blue_linear = calibration.get_hq_bayer_linear(blue_gain).map_err(Error::from)?;
    let full_width = width as usize;
    let full_height = height as usize;
    let half_width = full_width / 2;
    let half_height = full_height / 2;
    let mut source = vec![0_u16; mosaic.len()];
    throw_if_cancellation_requested(cancellation_token)?;
    source.par_chunks_mut(full_width).enumerate().try_for_each(|(y, row)| -> Result<()> {
        throw_if_cancellation_requested(cancellation_token)?;
        let input = &mosaic[y * full_width..(y + 1) * full_width];
        let first_cfa_row = (y & 1) == 0;
        if let Some(optics) = optical_corrections.filter(|optics| optics.peripheral_illumination) {
            optics
                .profile
                .prepare_hq_illumination_row(
                    &input[..full_width - 1],
                    &mut row[1..],
                    0,
                    y as i32,
                    width,
                    optics.first_half_centre,
                    optics.second_half_centre,
                    calibration,
                    if first_cfa_row { red_gain } else { green_gain },
                    if first_cfa_row { green_gain } else { blue_gain },
                )
                .map_err(Error::from)?;
            row[0] = row[2];
            return Ok(());
        }

        let even: &[u16] = if first_cfa_row { &green_linear } else { &blue_linear };
        let odd: &[u16] = if first_cfa_row { &red_linear } else { &green_linear };
        row[0] = even[usize::from(input[1])];
        let mut x = 1;
        while x + 1 < full_width {
            row[x] = odd[usize::from(input[x - 1])];
            row[x + 1] = even[usize::from(input[x])];
            x += 2;
        }
        row[full_width - 1] = odd[usize::from(input[full_width - 2])];
        Ok(())
    })?;

    if correct_aberration_before_noise {
        if let Some(optics) = optical_corrections.filter(|optics| optics.chromatic_aberration) {
            raw_chromatic_aberration::correct_in_place(&mut source, width, height, optics, cancellation_token, true)
                .map_err(Error::from)?;
        }
    }
    let source = source;

    // Channel 0 and 2 are the odd columns of the even and the odd rows, 1 and 3 the even columns.
    throw_if_cancellation_requested(cancellation_token)?;
    let mut split: Vec<Vec<i16>> = Vec::with_capacity(CHANNELS);
    for channel in 0..CHANNELS {
        let mut plane = vec![0_i16; half_width * half_height];
        let offset = (channel / 2) * full_width + (1 - channel % 2);
        plane.par_chunks_mut(half_width).enumerate().try_for_each(|(y, row)| -> Result<()> {
            throw_if_cancellation_requested(cancellation_token)?;
            let top = 2 * y * full_width + offset;
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = source[top + 2 * x] as i16;
            }
            Ok(())
        })?;
        split.push(plane);
    }

    throw_if_cancellation_requested(cancellation_token)?;
    let split: Vec<Vec<i16>> = split
        .into_par_iter()
        .map(|plane| -> Result<Vec<i16>> {
            throw_if_cancellation_requested(cancellation_token)?;
            let levels = pyramid(plane, half_width as i32, half_height as i32, 1)?;
            let mut detail: Vec<Vec<i16>> = vec![Vec::new(); LEVELS];
            for band in 1..6 {
                throw_if_cancellation_requested(cancellation_token)?;
                let finer = &levels[band];
                let mut output = vec![0_i16; finer.len()];
                hq_noise_pyramid::expand(&levels[band + 1], &mut output, width >> band, height >> band)?;
                let knee = if band == 1 { 512 } else { 72 };
                let strength = match band {
                    1 => 2 + 2 * level,
                    2 => 4,
                    _ => 0,
                };
                for (sample, &fine) in output.iter_mut().zip(finer) {
                    let estimate = i32::from(*sample);
                    let filtered = shrink(i32::from(fine) - estimate, knee, strength);
                    *sample = if band == 5 { (i32::from(filtered) + estimate) as i16 } else { filtered };
                }
                detail[band] = output;
            }
            add_coarse_details(&mut detail, width, height, 1, false)?;
            Ok(std::mem::take(&mut detail[1]))
        })
        .collect::<Result<_>>()?;

    let mut bayer = vec![0_u16; source.len()];
    throw_if_cancellation_requested(cancellation_token)?;
    bayer.par_chunks_mut(2 * full_width).enumerate().try_for_each(|(y, rows)| -> Result<()> {
        throw_if_cancellation_requested(cancellation_token)?;
        let (top_row, bottom_row) = rows.split_at_mut(full_width);
        let top = 2 * y * full_width;
        let bottom = top + full_width;
        for x in 0..half_width {
            let offset = y * half_width + x;
            top_row[2 * x] = blend_bayer(i32::from(source[top + 2 * x]), split[1][offset], retention);
            top_row[2 * x + 1] = blend_bayer(i32::from(source[top + 2 * x + 1]), split[0][offset], retention);
            bottom_row[2 * x] = blend_bayer(i32::from(source[bottom + 2 * x]), split[3][offset], retention);
            bottom_row[2 * x + 1] = blend_bayer(i32::from(source[bottom + 2 * x + 1]), split[2][offset], retention);
        }
        Ok(())
    })?;
    drop(split);

    // The chroma stage receives four half-phase interpolants of prefiltered Bayer.
    let mut interpolation: Vec<Vec<i16>> = (0..CHANNELS).map(|_| vec![0_i16; source.len()]).collect();
    throw_if_cancellation_requested(cancellation_token)?;
    {
        let [red_plane, green1_plane, green2_plane, blue_plane] = &mut interpolation[..] else {
            unreachable!("four channels")
        };
        red_plane
            .par_chunks_mut(full_width)
            .zip(green1_plane.par_chunks_mut(full_width))
            .zip(green2_plane.par_chunks_mut(full_width))
            .zip(blue_plane.par_chunks_mut(full_width))
            .enumerate()
            .try_for_each(|(y, (((red_row, green1_row), green2_row), blue_row))| -> Result<()> {
                throw_if_cancellation_requested(cancellation_token)?;
                let row = y * full_width;
                let previous = y.saturating_sub(1) * full_width;
                let next = (full_height - 1).min(y + 1) * full_width;
                let sample = |index: usize| i32::from(source[index]);
                for x in 0..full_width {
                    let left = x.saturating_sub(1);
                    let right = (full_width - 1).min(x + 1);
                    let phase = (x & 1) | ((y & 1) << 1);
                    let centre = source[row + x] as i16;
                    let side = ((sample(row + left) + sample(row + right) + 1) >> 1) as i16;
                    let up_down = ((sample(previous + x) + sample(next + x) + 1) >> 1) as i16;
                    let diagonal = ((sample(previous + left) + sample(previous + right) + sample(next + left) + sample(next + right) + 2)
                        >> 2) as i16;
                    let (r, g1, g2, b) = match phase {
                        0 => (side, centre, diagonal, up_down),
                        1 => (centre, side, up_down, diagonal),
                        2 => (diagonal, up_down, side, centre),
                        _ => (up_down, diagonal, centre, side),
                    };
                    red_row[x] = r;
                    green1_row[x] = g1;
                    green2_row[x] = g2;
                    blue_row[x] = b;
                }
                Ok(())
            })?;
    }
    drop(source);

    throw_if_cancellation_requested(cancellation_token)?;
    let mut planes: Vec<Vec<Vec<i16>>> = interpolation
        .into_par_iter()
        .map(|plane| {
            throw_if_cancellation_requested(cancellation_token)?;
            pyramid(plane, width, height, 0)
        })
        .collect::<Result<_>>()?;

    throw_if_cancellation_requested(cancellation_token)?;
    let blue_levels = planes.pop().expect("four channels");
    let green2_levels = planes.pop().expect("four channels");
    let green1_levels = planes.pop().expect("four channels");
    let red_levels = planes.pop().expect("four channels");
    // The 2 x 7 tasks of the C#: every level of red and of blue against the two greens.
    let mut chroma_levels = [red_levels, blue_levels];
    chroma_levels.par_iter_mut().try_for_each(|levels| -> Result<()> {
        levels.par_iter_mut().enumerate().try_for_each(|(band, colour)| -> Result<()> {
            throw_if_cancellation_requested(cancellation_token)?;
            let (columns, rows) = (width >> band, height >> band);
            let gain = if band < 4 { 32 } else { 16 };
            establish_chroma(colour, &green1_levels[band], &green2_levels[band], columns, rows, gain);
            Ok(())
        })
    })?;
    drop(green1_levels);
    drop(green2_levels);

    throw_if_cancellation_requested(cancellation_token)?;
    let chroma_reconstruction = |chroma: &[Vec<i16>]| -> Result<Vec<i16>> {
        let mut detail: Vec<Vec<i16>> = vec![Vec::new(); LEVELS];
        for band in 0..6 {
            throw_if_cancellation_requested(cancellation_token)?;
            let finer = &chroma[band];
            let mut output = vec![0_i16; finer.len()];
            hq_noise_pyramid::expand(&chroma[band + 1], &mut output, width >> band, height >> band)?;
            let knee = if band == 0 { 64 } else { 32 };
            let strength = if band == 0 {
                4
            } else if (band as i32) < level {
                1
            } else {
                0
            };
            for (sample, &fine) in output.iter_mut().zip(finer) {
                let estimate = i32::from(*sample);
                let filtered = shrink(i32::from(fine) - estimate, knee, strength);
                *sample = if band == 5 { (i32::from(filtered) + estimate) as i16 } else { filtered };
            }
            detail[band] = output;
        }
        add_coarse_details(&mut detail, width, height, 0, true)?;
        Ok(std::mem::take(&mut detail[0]))
    };
    let [red_levels, blue_levels] = &chroma_levels;
    let (red, blue) = rayon::join(|| chroma_reconstruction(red_levels), || chroma_reconstruction(blue_levels));
    Ok(Planes { bayer, red_difference: red?, blue_difference: blue? })
}

fn blend_bayer(original: i32, filtered: i16, retention: &[i32]) -> u16 {
    let sensor = 0.max(i32::from(filtered));
    let weight = retention[((sensor >> 4) as usize).min(retention.len() - 1)];
    32767.min((original * weight + sensor * (1024 - weight)) / 1024) as u16
}

// Preserve more of the unfiltered signal in midtones. The blend runs in
// camera-linear units, with stronger filtering in shadows and highlights.
fn create_retention() -> [Vec<i32>; 3] {
    let curve = MonotoneCurve::new(vec![
        (0.0, 0.17),
        (512.0, 0.77),
        (1024.0, 1.36),
        (2048.0, 1.50),
        (4096.0, 0.94),
        (8192.0, 0.58),
        (16384.0, 0.32),
    ]);
    [1.0, 0.60, 0.55].map(|scale: f64| {
        (0..1024)
            .map(|index| (1024.0 * dotnet_math::clamp(curve.evaluate(f64::from(index * 16)) * scale, 0.0, 1.0)) as i32)
            .collect()
    })
}

/// The retention tables of the EOS R5 C detail calibration, for noise reduction levels 1 to 3.
pub(crate) fn create_r5c_retention() -> [Vec<i32>; 3] {
    // The three strengths share the measured piecewise curve, with signed integer interpolation.
    const KNOTS: [(i32, i32); 6] = [(0, 50), (64, 390), (128, 432), (256, 268), (512, 292), (1024, 388)];
    const SCALES: [i32; 3] = [1825, 1100, 1000];
    let mut result = [vec![0_i32; 1024], vec![0_i32; 1024], vec![0_i32; 1024]];
    for band in 0..KNOTS.len() - 1 {
        let (first, low) = KNOTS[band];
        let (end, high) = KNOTS[band + 1];
        for index in first..end {
            let value = low + (index - first) * (high - low) / (end - first);
            for (level, scale) in SCALES.iter().enumerate() {
                result[level][index as usize] = 1024.min(value * scale / 512);
            }
        }
    }
    result
}

// Attenuate weak coefficients and return to unit gain at twice the knee.
fn shrink(response: i32, knee: i32, strength: i32) -> i16 {
    let magnitude = response.abs();
    let output = if magnitude < knee {
        (magnitude * (16 - strength)) >> 4
    } else if magnitude < 2 * knee {
        (((magnitude - knee) * (16 + strength)) >> 4) + ((knee * (16 - strength)) >> 4)
    } else {
        magnitude
    };
    (if response < 0 { -output } else { output }).clamp(-16384, 16383) as i16
}

fn establish_chroma(colour: &mut [i16], green1: &[i16], green2: &[i16], width: i32, height: i32, gain: i32) {
    let mut delta = vec![0_i16; colour.len()];
    for i in 0..colour.len() {
        let channel = i32::from(colour[i]);
        let (g1, g2) = (i32::from(green1[i]), i32::from(green2[i]));
        let green = (g1 + g2) >> 1;
        let mut nearest = if (channel - g2).abs() <= (channel - g1).abs() { g2 } else { g1 };
        if (channel - nearest).abs() > (channel - green).abs() {
            nearest = green;
        }
        delta[i] = (((channel - nearest) * gain + (channel - green) * (32 - gain)) >> 5) as i16;
    }
    median(&delta, colour, width as usize, height as usize);
}

fn median(input: &[i16], output: &mut [i16], width: usize, height: usize) {
    let filtered_columns = ((width - 1) / 3) * 3;
    for y in 0..height {
        let above = y.saturating_sub(1) * width;
        let row = y * width;
        let below = (height - 1).min(y + 1) * width;
        hq_chroma_median::apply_row(
            &input[above..above + width],
            &input[row..row + width],
            &input[below..below + width],
            &mut output[row..row + width],
            0,
            filtered_columns as i32,
        );
        output[row + filtered_columns..row + width].copy_from_slice(&input[row + filtered_columns..row + width]);
    }
}

/// The levels of a plane, each half the size of the one before; the levels below `first` are empty.
fn pyramid(base_plane: Vec<i16>, mut width: i32, mut height: i32, first: usize) -> Result<Vec<Vec<i16>>> {
    let mut levels: Vec<Vec<i16>> = vec![Vec::new(); LEVELS];
    levels[first] = base_plane;
    for level in first..LEVELS - 1 {
        let mut reduced = vec![0_i16; ((width / 2) * (height / 2)) as usize];
        hq_noise_pyramid::reduce(&levels[level], &mut reduced, width, height)?;
        levels[level + 1] = reduced;
        width /= 2;
        height /= 2;
    }
    Ok(levels)
}

fn add_coarse_details(detail: &mut [Vec<i16>], width: i32, height: i32, bottom: usize, clamp: bool) -> Result<()> {
    for level in (bottom..=4).rev() {
        let (finer_levels, coarser_levels) = detail.split_at_mut(level + 1);
        let finer = &mut finer_levels[level];
        let mut expanded = vec![0_i16; finer.len()];
        hq_noise_pyramid::expand(&coarser_levels[0], &mut expanded, width >> level, height >> level)?;
        for (sample, &coarse) in finer.iter_mut().zip(&expanded) {
            let sum = (i32::from(*sample) + i32::from(coarse)) as i16;
            *sample = if clamp { sum.clamp(-16384, 16383) } else { sum };
        }
    }
    Ok(())
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::color::hq_frame_developer::oracle_support::{code_mask, mosaic, optics, tables, Expected};

    fn expect_planes(expected: &mut Expected, planes: &Planes, what: &str) {
        expected.expect_u16(&planes.bayer, &format!("{what}, Bayer"));
        expected.expect_i16(&planes.red_difference, &format!("{what}, red difference"));
        expected.expect_i16(&planes.blue_difference, &format!("{what}, blue difference"));
    }

    #[test]
    fn develop_matches_the_oracle() {
        let Some(mut expected) = Expected::open("noise.bin") else { return };
        for r5c in [false, true] {
            for (level, table) in retention(r5c).iter().enumerate() {
                expected.expect_i32(table, &format!("retention, R5 C {r5c}, level {}", level + 1));
            }
        }
        for table in &create_r5c_retention() {
            expected.expect_i32(table, "create_r5c_retention");
        }

        let none = CancellationToken::none();
        let mut seed = 5000;
        for kind in 0..3 {
            for level in 1..=3 {
                for (width, height) in [(64, 64), (96, 70), (130, 66)] {
                    let gains = if level == 2 { (2000, 1024, 1500) } else { (1024, 1024, 1024) };
                    let bayer = mosaic(seed, width, height, code_mask(kind));
                    seed += 1;
                    let planes = develop(&bayer, width, height, tables(kind), level, gains, None, &none, false).unwrap();
                    expect_planes(&mut expected, &planes, &format!("tables {kind}, level {level}, {width}x{height}"));
                }
            }
        }

        // Illumination, aberration, aberration before the noise stage.
        let corrections = [(1, false), (2, true), (3, true), (3, false), (2, false)];
        for kind in 0..2 {
            for (index, (optics_kind, before)) in corrections.into_iter().enumerate() {
                let bayer = mosaic(seed, 96, 70, 4095);
                seed += 1;
                let optics = optics(optics_kind, 96);
                let planes = develop(
                    &bayer,
                    96,
                    70,
                    tables(kind),
                    1 + index as i32 % 3,
                    (1500, 1024, 1300),
                    optics.as_ref(),
                    &none,
                    before,
                )
                .unwrap();
                expect_planes(&mut expected, &planes, &format!("tables {kind}, optics {optics_kind}, before {before}"));
            }
        }
        expected.finish();
    }

    #[test]
    fn the_result_does_not_depend_on_the_thread_count() {
        let bayer = mosaic(77, 96, 70, 4095);
        let optics = optics(3, 96);
        let run = || develop(&bayer, 96, 70, tables(1), 2, (1500, 1024, 1300), optics.as_ref(), &CancellationToken::none(), true);
        let one_thread = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(run).unwrap();
        assert!(one_thread == run().unwrap());
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let none = CancellationToken::none();
        let bayer = vec![600_u16; 64 * 64];
        let run = |width: i32, height: i32, level: i32, gain: i32, token: &CancellationToken| {
            develop(&bayer, width, height, tables(0), level, (gain, 1024, 1024), None, token, false)
        };
        assert!(run(64, 64, 1, 1024, &none).is_ok());
        assert!(matches!(run(62, 64, 1, 1024, &none), Err(Error::Argument(_))));
        assert!(matches!(run(128, 32, 1, 1024, &none), Err(Error::Argument(_))));
        assert!(matches!(run(64, 64, 0, 1024, &none), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(run(64, 64, 4, 1024, &none), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(run(64, 64, 1, -1, &none), Err(Error::ArgumentOutOfRange(_))));

        let source = crate::CancellationTokenSource::new();
        source.cancel();
        assert!(matches!(run(64, 64, 1, 1024, &source.token()), Err(Error::Cancelled)));
    }
}
