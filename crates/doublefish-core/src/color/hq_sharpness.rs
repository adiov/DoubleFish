//! Port of src/DoubleFish.Core/Color/HqSharpness.cs.
//!
//! Signed luma detail produced by full-quality RAW sharpening.

use super::numeric::{clamp_f32, min_f32};
use super::{Error, Result};
use crate::support::cmath;

pub(crate) const THRESHOLD_SAMPLES: usize = 1024;
pub(crate) const HALO: i32 = 2;

/// The sharpening the user asked for (`HqSharpness.Settings`). The `Default` is the C# `default`:
/// all zero, no sharpening.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Settings {
    pub(crate) strength: i32,
    pub(crate) fineness: i32,
    pub(crate) threshold: i32,
}

impl Settings {
    pub(crate) fn new(strength: i32, fineness: i32, threshold: i32) -> Settings {
        Settings { strength, fineness, threshold }
    }
}

/// Combines the signed detail with camera-linear luma before RGB packing (`HqSharpness.Composite`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Composite {
    lightest: i32,
    light: i32,
    dark: i32,
    darkest: i32,
    light_gain: f32,
    medium_gain: f32,
    dark_gain: f32,
    darkest_gain: f32,
    exposure_factor: f32,
}

impl Composite {
    const BLACK: i32 = 512;

    pub(crate) fn new(residual_stops: f32, range: i32) -> Composite {
        let exposure_factor = cmath::pow(2.0, f64::from(clamp_f32(residual_stops, 0.0, 2.0))) as f32;

        // C# int arithmetic: wraps for a range no transfer table has.
        let darkest = Self::BLACK.wrapping_add(range);
        let dark = Self::BLACK.wrapping_add(3_i32.wrapping_mul(range));
        let light = Self::BLACK.wrapping_add(7_i32.wrapping_mul(range));
        let lightest = if range == 0 { 0 } else { Self::BLACK.wrapping_add(15_i32.wrapping_mul(range)) };
        // The quotient is a float in the C#, widened afterwards.
        let denominator: f64 = f64::from(if range == 0 { 1.0_f32 } else { 190.0_f32 / range as f32 });
        let darkest_gain = min_f32(1.0, (1.0 / denominator) as f32);
        let dark_gain = min_f32(1.0, (2.0 / denominator) as f32);
        let medium_gain = min_f32(1.0, (4.0 / denominator) as f32);
        let light_gain = min_f32(1.0, (8.0 / denominator) as f32);
        Composite { lightest, light, dark, darkest, light_gain, medium_gain, dark_gain, darkest_gain, exposure_factor }
    }

    pub(crate) fn exposure_factor(&self) -> f32 {
        self.exposure_factor
    }

    /// The luma levels (after division by the exposure factor) below which negative detail is
    /// reduced, as (darkest, dark, light, lightest). Not in the C# (private fields there): for
    /// a GPU developer that composites the detail itself.
    pub(crate) fn shadow_levels(&self) -> (i32, i32, i32, i32) {
        (self.darkest, self.dark, self.light, self.lightest)
    }

    /// The gains of negative detail below the levels of [`Self::shadow_levels`], as (darkest,
    /// dark, medium, light): `darkest` below the darkest level, `dark` below the dark one, `medium`
    /// below the light one and `light` below the lightest one. Not in the C# (private fields there).
    pub(crate) fn shadow_gains(&self) -> (f32, f32, f32, f32) {
        (self.darkest_gain, self.dark_gain, self.medium_gain, self.light_gain)
    }

    /// How many codes below black (512) the transfer table keeps above zero.
    ///
    /// # Panics
    /// When the table has fewer than 513 samples (`IndexOutOfRangeException` in the C#).
    pub(crate) fn measure_shadow_range(transfer: &[u16]) -> i32 {
        let mut range = 0;
        while range < Self::BLACK && transfer[(Self::BLACK - range) as usize] != 0 {
            range += 1;
        }
        range
    }

    pub(crate) fn apply(&self, luma: u16, detail: i16) -> i32 {
        if detail == 0 {
            return i32::from(luma);
        }

        let mut adjusted = f32::from(detail) * self.exposure_factor;
        if detail < 0 {
            let normalized = f32::from(luma) / self.exposure_factor;
            if normalized < self.lightest as f32 {
                adjusted *= if normalized < self.darkest as f32 {
                    self.darkest_gain
                } else if normalized < self.dark as f32 {
                    self.dark_gain
                } else if normalized < self.light as f32 {
                    self.medium_gain
                } else {
                    self.light_gain
                };
            }
        }
        (f32::from(luma) + adjusted) as i32
    }
}

/// Writes the signed detail of the `area` (X, Y, width, height) of the luma plane into the same
/// area of `detail`; the rest of `detail` is untouched. The area needs two columns of luma on
/// its left and right; rows above and below the plane count as zero.
///
/// `round_before_exposure` (false in the C# default) selects the rounding order of the GPU kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply(
    luma: &[u16],
    detail: &mut [i16],
    width: i32,
    height: i32,
    area: (i32, i32, i32, i32),
    strength: i32,
    fineness: i32,
    threshold: i32,
    exposure_factor: f32,
    threshold_curve: &[u16],
    round_before_exposure: bool,
) -> Result<()> {
    let length = width.checked_mul(height).ok_or(Error::Overflow)?;
    let (left, top, columns, rows) = area;
    if width < 5
        || height < 1
        || length as usize != luma.len()
        || length as usize != detail.len()
        || left < 2
        || top < 0
        || columns <= 0
        || rows <= 0
        || i64::from(left) + i64::from(columns) + 2 > i64::from(width)
        || i64::from(top) + i64::from(rows) > i64::from(height)
    {
        return Err(Error::Argument(
            "The sharpening area and its source columns must fit the luma and detail planes.".to_string(),
        ));
    }

    if !exposure_factor.is_finite() || exposure_factor <= 0.0 {
        return Err(Error::argument_out_of_range("exposureFactor"));
    }
    if threshold_curve.len() != THRESHOLD_SAMPLES {
        return Err(Error::Argument(
            "The sharpening threshold curve requires 1024 samples. (Parameter 'thresholdCurve')".to_string(),
        ));
    }

    let strength = strength.clamp(0, 10);
    let fineness = fineness.clamp(0, 10);
    let threshold = threshold.clamp(0, 10);
    let scratch_length = length.checked_mul(3).ok_or(Error::Overflow);
    let length = length as usize;
    let width = width as usize;
    let left = left as usize;
    let right = left + columns as usize;
    let top = top as usize;
    let bottom = top + rows as usize;
    if strength == 0 {
        for row in top..bottom {
            detail[row * width + left..row * width + right].fill(0);
        }
        return Ok(());
    }

    // All three native intermediate planes are zero outside the processing area.
    scratch_length?;
    let mut horizontal = vec![0_i16; length];
    let mut vertical = vec![0_i16; length];
    let mut diagonal = vec![0_i16; length];
    // `index + offset` for a row offset; out of range (also below zero) reads as zero.
    let luma_sample = |index: usize, offset: isize| -> i32 {
        index.checked_add_signed(offset).and_then(|index| luma.get(index)).map_or(0, |&value| i32::from(value))
    };
    let stride = width as isize;
    for row in top..bottom {
        let row_start = row * width;
        for index in row_start + left..row_start + right {
            if round_before_exposure {
                // The GPU truncates the integer blur before dividing by exposure.
                let centre = i32::from(luma[index]);
                horizontal[index] = normalize_blur(
                    i32::from(luma[index - 2]),
                    i32::from(luma[index - 1]),
                    centre,
                    i32::from(luma[index + 1]),
                    i32::from(luma[index + 2]),
                    exposure_factor,
                );
                diagonal[index] = clip(
                    ((2 * centre - i32::from(luma[index - 1]) - i32::from(luma[index + 1])) as f32 / exposure_factor) as i32,
                );
                vertical[index] = normalize_blur(
                    luma_sample(index, -2 * stride),
                    luma_sample(index, -stride),
                    centre,
                    luma_sample(index, stride),
                    luma_sample(index, 2 * stride),
                    exposure_factor,
                );
                continue;
            }

            let mut a = f32::from(luma[index - 2]) / exposure_factor;
            let mut b = f32::from(luma[index - 1]) / exposure_factor;
            let c = f32::from(luma[index]) / exposure_factor;
            let mut d = f32::from(luma[index + 1]) / exposure_factor;
            let mut e = f32::from(luma[index + 2]) / exposure_factor;
            horizontal[index] = clip(((b * 4.0 + a + c * 6.0 + d * 4.0 + e) / 16.0) as i32);
            diagonal[index] = clip((-b + c * 2.0 - d) as i32);

            a = luma_sample(index, -2 * stride) as f32 / exposure_factor;
            b = luma_sample(index, -stride) as f32 / exposure_factor;
            d = luma_sample(index, stride) as f32 / exposure_factor;
            e = luma_sample(index, 2 * stride) as f32 / exposure_factor;
            vertical[index] = clip(((b * 4.0 + a + c * 6.0 + d * 4.0 + e) / 16.0) as i32);
        }
    }

    let high_pass_mix = match fineness {
        0 => 32,
        10 => 0,
        _ => 31 - 3 * fineness,
    };
    let positive_gain = if strength <= 5 { strength * 2 } else { 10 + (strength - 5) * 4 };
    let negative_gain = positive_gain / 2;
    let threshold_divisor = f64::from(exposure_factor) * 16.0;
    let plane_sample = |plane: &[i16], index: usize, offset: isize| -> i32 {
        index.checked_add_signed(offset).and_then(|index| plane.get(index)).map_or(0, |&value| i32::from(value))
    };
    for row in top..bottom {
        let row_start = row * width;
        for index in row_start + left..row_start + right {
            let first = i32::from(filter(
                plane_sample(&horizontal, index, -2 * stride),
                plane_sample(&horizontal, index, -stride),
                i32::from(horizontal[index]),
                plane_sample(&horizontal, index, stride),
                plane_sample(&horizontal, index, 2 * stride),
                high_pass_mix,
            ));
            let second = i32::from(filter(
                i32::from(vertical[index - 2]),
                i32::from(vertical[index - 1]),
                i32::from(vertical[index]),
                i32::from(vertical[index + 1]),
                i32::from(vertical[index + 2]),
                high_pass_mix,
            ));
            let third = i32::from(clip(
                -plane_sample(&diagonal, index, -stride) + 2 * i32::from(diagonal[index])
                    - plane_sample(&diagonal, index, stride),
            ));
            let threshold_index = if round_before_exposure {
                ((f32::from(luma[index]) / exposure_factor) as i32) >> 4
            } else {
                (f64::from(luma[index]) / threshold_divisor) as i32
            };
            let noise =
                i32::from(threshold_curve[(THRESHOLD_SAMPLES as i32 - 1).min(threshold_index) as usize]) * threshold;
            let corrected =
                i32::from(clip(remove_noise(first, noise) + remove_noise(second, noise) + remove_noise(third, noise)));
            let magnitude = 800.min(corrected.abs() * 48 / 32);
            detail[index] =
                if corrected < 0 { ((-magnitude * negative_gain) >> 5) as i16 } else { (magnitude * positive_gain / 32) as i16 };
        }
    }

    Ok(())
}

fn normalize_blur(a: i32, b: i32, c: i32, d: i32, e: i32, exposure: f32) -> i16 {
    let blurred = (a + 4 * b + 6 * c + 4 * d + e) / 16;
    clip((blurred as f32 / exposure) as i32)
}

fn filter(a: i32, b: i32, c: i32, d: i32, e: i32, mix: i32) -> i16 {
    let fine = a - 5 * b + 8 * c - 5 * d + e;
    let coarse = -2 * a + 4 * c - 2 * e;
    clip((mix * fine + (32 - mix) * coarse) / 32)
}

fn remove_noise(value: i32, noise: i32) -> i32 {
    if value < 0 { 0.min(value + noise) } else { 0.max(value - noise) }
}

fn clip(value: i32) -> i16 {
    value.clamp(-16384, 16383) as i16
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::color::quick_demosaic::oracle_support::{plane, u16_words, Expected, Lcg, FILL, SIZES};

    const GRID: [i32; 4] = [0, 1, 5, 10];

    fn exposures() -> [f32; 4] {
        [1.0, Composite::new(0.65, 0).exposure_factor(), 4.0, 0.37]
    }

    #[allow(clippy::too_many_arguments)]
    fn sharpen(
        expected: &mut Expected,
        seed: &mut u32,
        size: usize,
        area_kind: usize,
        kind: usize,
        exposure: f32,
        round: bool,
        settings: Settings,
    ) {
        let (width, height) = SIZES[size];
        let area = if area_kind == 0 { (2, 0, width - 4, height) } else { (4, 3, width - 9, height - 7) };
        let curve = u16_words(*seed, THRESHOLD_SAMPLES, 63);
        // Kind 0: 14-bit noise, 1: a ramp with 6 bits of noise, 2: 16-bit noise.
        let luma = plane([0, 3, 1][kind], *seed + 1, width, height);
        *seed += 2;
        let mut detail = vec![FILL as i16; luma.len()];
        apply(
            &luma,
            &mut detail,
            width,
            height,
            area,
            settings.strength,
            settings.fineness,
            settings.threshold,
            exposure,
            &curve,
            round,
        )
        .unwrap();
        expected.expect_i16(
            &detail,
            &format!("{width}x{height} {area:?} luma kind {kind} exposure {exposure} round {round} {settings:?}"),
        );
    }

    #[test]
    fn apply_matches_the_oracle() {
        let Some(mut expected) = Expected::open("sharpness.bin") else { return };
        let mut seed = 8000;
        let exposures = exposures();
        let mut index = 0;
        for round in [false, true] {
            for strength in GRID {
                for fineness in GRID {
                    for threshold in GRID {
                        sharpen(
                            &mut expected,
                            &mut seed,
                            index % 2,
                            (index / 2) % 2,
                            index % 3,
                            exposures[index % 4],
                            round,
                            Settings::new(strength, fineness, threshold),
                        );
                        index += 1;
                    }
                }
            }
        }

        // The fourth is outside the sliders' ranges: the values are clamped.
        for (strength, fineness, threshold) in [(10, 5, 2), (5, 5, 2), (3, 7, 4), (12, -1, 11), (7, 2, 9)] {
            for size in 0..2 {
                for area_kind in 0..2 {
                    for kind in 0..3 {
                        for exposure in exposures {
                            for round in [false, true] {
                                let settings = Settings::new(strength, fineness, threshold);
                                sharpen(&mut expected, &mut seed, size, area_kind, kind, exposure, round, settings);
                            }
                        }
                    }
                }
            }
        }
        expected.finish();
    }

    #[test]
    fn composite_matches_the_oracle() {
        let Some(mut expected) = Expected::open("composite.bin") else { return };
        let mut seed = 9000;
        for stops in [-1.0_f32, 0.0, 0.3, 0.65, 1.0, 1.5, 2.0, 3.0] {
            for range in [0, 1, 19, 64, 190, 400, 512] {
                let what = format!("stops {stops} range {range}");
                let composite = Composite::new(stops, range);
                expected.expect_i32(composite.exposure_factor().to_bits() as i32, &format!("exposure factor, {what}"));
                let (darkest, dark, light, lightest) = composite.shadow_levels();
                for (level, name) in [(darkest, "darkest"), (dark, "dark"), (light, "light"), (lightest, "lightest")] {
                    expected.expect_i32(level, &format!("{name}, {what}"));
                }
                let (darkest, dark, medium, light) = composite.shadow_gains();
                for (gain, name) in [(darkest, "darkest"), (dark, "dark"), (medium, "medium"), (light, "light")] {
                    expected.expect_i32(gain.to_bits() as i32, &format!("{name} gain, {what}"));
                }

                let mut lcg = Lcg::new(seed);
                seed += 1;
                for k in 0..300 {
                    let luma = if k % 2 == 0 { lcg.next() & 0x3FFF } else { lcg.next() };
                    let mut detail = (lcg.next() as i16) >> 5;
                    if k % 37 == 0 {
                        detail = 0;
                    }
                    expected.expect_i32(composite.apply(luma, detail), &format!("apply({luma}, {detail}), {what}"));
                }
            }
        }

        for kept in [0, 1, 100, 511, 512, 600] {
            let transfer: Vec<u16> = (0..65536_i32).map(|i| if i > 512 - kept { (i | 1) as u16 } else { 0 }).collect();
            expected.expect_i32(Composite::measure_shadow_range(&transfer), &format!("shadow range, kept {kept}"));
        }
        expected.finish();
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let luma = [0_u16; 7 * 3];
        let mut detail = [0_i16; 7 * 3];
        let curve = [0_u16; THRESHOLD_SAMPLES];
        let mut run = |width, height, area, exposure, curve: &[u16]| {
            apply(&luma, &mut detail, width, height, area, 5, 5, 2, exposure, curve, false)
        };
        assert!(matches!(run(65536, 65536, (2, 0, 3, 3), 1.0, &curve), Err(Error::Overflow)));
        assert!(matches!(run(3, 7, (2, 0, 1, 3), 1.0, &curve), Err(Error::Argument(_))));
        assert!(matches!(run(7, 3, (1, 0, 3, 3), 1.0, &curve), Err(Error::Argument(_))));
        assert!(matches!(run(7, 3, (2, 0, 4, 3), 1.0, &curve), Err(Error::Argument(_))));
        assert!(matches!(run(7, 3, (2, 1, 3, 3), 1.0, &curve), Err(Error::Argument(_))));
        assert!(matches!(run(7, 3, (2, 0, 3, 3), 0.0, &curve), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(run(7, 3, (2, 0, 3, 3), f32::NAN, &curve), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(run(7, 3, (2, 0, 3, 3), 1.0, &curve[1..]), Err(Error::Argument(_))));
        assert!(run(7, 3, (2, 0, 3, 3), 1.0, &curve).is_ok());
    }
}
