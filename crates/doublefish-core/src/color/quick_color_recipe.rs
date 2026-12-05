//! Port of src/DoubleFish.Core/Color/QuickColorRecipe.cs.
//!
//! Camera calibration and direct Cinema Gamut output for Quick Development.
//!
//! The C# keeps a reference to the calibration's forward table; the recipe owns a copy here, so
//! it does not borrow the calibration. The C# also rejects an output buffer that overlaps the
//! camera RGB; a `&[u16]` and a `&mut [u16]` cannot overlap in Rust.

use rayon::prelude::*;

use super::raw_transfer;
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::RawGamma;
use crate::calibration::raw_calibration_tables::RawCalibrationTables;
use crate::calibration::raw_camera_profile::RawCameraProfile;
use crate::support::{cmath, dotnet_math};
use crate::CancellationToken;

const BLACK: i32 = 512;
const SENSOR_WHITE: i32 = 16383;
const CHANNELS: usize = 3;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct QuickColorRecipe {
    matrix: [f32; 9],
    linearization: Vec<u16>,
    transfer: Vec<u16>,
    exposure: f32,
    linear_ceiling: i32,
}

impl QuickColorRecipe {
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for residual stops outside -12..=12, a range index outside
    /// 0..=36 or a gamma without a Cinema Gamut table.
    pub(crate) fn new(
        camera: &RawCameraProfile,
        calibration: &RawCalibrationTables,
        range_index: i32,
        residual_stops: f32,
        gamma: RawGamma,
    ) -> Result<QuickColorRecipe> {
        if !residual_stops.is_finite() || !(-12.0..=12.0).contains(&residual_stops) {
            return Err(Error::argument_out_of_range("residualStops"));
        }

        Ok(QuickColorRecipe {
            matrix: camera.camera_to_cinema_gamut.map(|value| value as f32),
            linearization: calibration.forward().to_vec(),
            transfer: raw_transfer::create_cinema_gamut_table(range_index, gamma, true)?,
            exposure: cmath::pow(2.0, f64::from(residual_stops)) as f32,
            linear_ceiling: (f64::from(SENSOR_WHITE) * cmath::pow(2.0, dotnet_math::clamp(f64::from(residual_stops), 0.0, 2.0)))
                as i32,
        })
    }

    /// The camera matrix in single precision, row by row (`CameraMatrix`).
    pub(crate) fn camera_matrix(&self) -> &[f32; 9] {
        &self.matrix
    }

    /// The 65536 output codes of the camera-linear samples (`Transfer`).
    pub(crate) fn transfer(&self) -> &[u16] {
        &self.transfer
    }

    pub(crate) fn linear_ceiling(&self) -> i32 {
        self.linear_ceiling
    }

    /// Develops the active crop (`rectangle`: X, Y, width, height) of packed camera RGB from the
    /// Quick demosaicer. Gains (`white_balance`: red, green, blue, divisor) are the original camera
    /// gain ratios with one common integer divisor.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply(
        &self,
        camera_rgb: &[u16],
        source_width: i32,
        source_height: i32,
        rectangle: (i32, i32, i32, i32),
        output_rgb: &mut [u16],
        white_balance: (i32, i32, i32, i32),
        cancellation_token: &CancellationToken,
    ) -> Result<()> {
        let (x, y, width, height) = rectangle;
        if source_width <= 0
            || source_height <= 0
            || i64::from(source_width) * i64::from(source_height) * CHANNELS as i64 != camera_rgb.len() as i64
            || x < 0
            || y < 0
            || width <= 0
            || height <= 0
            || i64::from(x) + i64::from(width) > i64::from(source_width)
            || i64::from(y) + i64::from(height) > i64::from(source_height)
            || i64::from(width) * i64::from(height) * CHANNELS as i64 != output_rgb.len() as i64
        {
            return Err(Error::Argument(
                "The active crop and RGB buffers must match the coded and developed dimensions.".to_string(),
            ));
        }
        let (red_gain, green_gain, blue_gain, divisor) = white_balance;
        if red_gain < 0 || green_gain < 0 || blue_gain < 0 || divisor <= 0 {
            return Err(Error::argument_out_of_range("whiteBalance"));
        }

        let (x, y, width) = (x as usize, y as usize, width as usize);
        let source_width = source_width as usize;
        let matrix = &self.matrix;
        throw_if_cancellation_requested(cancellation_token)?;
        // Every output row is developed from its own source row only.
        output_rgb.par_chunks_mut(width * CHANNELS).enumerate().try_for_each(|(row, output)| {
            throw_if_cancellation_requested(cancellation_token)?;
            let start = ((y + row) * source_width + x) * CHANNELS;
            let input = &camera_rgb[start..start + width * CHANNELS];
            for (input, output) in input.chunks_exact(CHANNELS).zip(output.chunks_exact_mut(CHANNELS)) {
                let red = self.get_linear(input[0], red_gain, divisor);
                let green = self.get_linear(input[1], green_gain, divisor);
                let blue = self.get_linear(input[2], blue_gain, divisor);
                for channel in 0..CHANNELS {
                    let offset = channel * CHANNELS;
                    let code =
                        (green * matrix[offset + 1] + red * matrix[offset] + blue * matrix[offset + 2] + BLACK as f32) as i32;
                    output[channel] = self.transfer[code.clamp(0, self.linear_ceiling) as usize];
                }
            }
            Ok(())
        })
    }

    fn get_linear(&self, code: u16, gain: i32, divisor: i32) -> f32 {
        let linear = &self.linearization;
        let lifted = i32::from(linear[usize::from(code).min(linear.len() - 1)]) - BLACK;
        let balanced = (i64::from(lifted) * i64::from(gain) / i64::from(divisor)).min(i64::from(self.linear_ceiling)) as f32;
        balanced * self.exposure
    }

    /// The balanced, exposed camera-linear value of every sensor code, for red, green and blue
    /// one after the other (three times the length of the calibration's forward table): what the
    /// GPU developer takes in place of the linearization and the gains.
    ///
    /// # Panics
    /// When `destination` is shorter than that, or the divisor is zero.
    pub(crate) fn copy_balanced_linear(&self, destination: &mut [f32], white_balance: (i32, i32, i32, i32)) {
        let (red_gain, green_gain, blue_gain, divisor) = white_balance;
        let stride = self.linearization.len();
        for code in 0..stride {
            destination[code] = self.get_linear(code as u16, red_gain, divisor);
            destination[stride + code] = self.get_linear(code as u16, green_gain, divisor);
            destination[2 * stride + code] = self.get_linear(code as u16, blue_gain, divisor);
        }
    }
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::color::hq_frame_developer::oracle_support::{camera, tables, Expected, R5C, R5_MARK_II, R6_V};
    use crate::color::quick_demosaic::oracle_support::u16_words;

    #[test]
    fn recipes_match_the_oracle() {
        let Some(mut expected) = Expected::open("recipes_quick.bin") else { return };
        let none = CancellationToken::none();
        let mut seed = 7500;
        // Camera, table kind, range index, residual stops, gamma.
        let cases = [
            (R5C, 0, 12, 0.0_f32, RawGamma::CanonLog2),
            (R5C, 0, 12, 0.75, RawGamma::CanonLog3),
            (R5_MARK_II, 2, 30, -0.5, RawGamma::Bt709),
            (R6_V, 7, 36, 2.0, RawGamma::WideDr),
            (R5C, 0, 5, 1.5, RawGamma::Dci),
        ];
        for (index, (model, table_kind, range_index, residual_stops, gamma)) in cases.into_iter().enumerate() {
            let calibration = tables(table_kind);
            let recipe = QuickColorRecipe::new(&camera(model), calibration, range_index, residual_stops, gamma).unwrap();
            expected.expect_f32(recipe.camera_matrix(), &format!("recipe {index}, camera matrix"));
            expected.expect_i32(&[recipe.linear_ceiling()], &format!("recipe {index}, ceiling"));
            expected.expect_u16(recipe.transfer(), &format!("recipe {index}, transfer"));
            for white_balance in [(1900, 1024, 1500, 1024), (3, 2, 5, 2)] {
                let camera_rgb = u16_words(seed, 40 * 30 * 3, 0x7fff);
                seed += 1;
                let mut output = vec![0_u16; 31 * 25 * 3];
                recipe.apply(&camera_rgb, 40, 30, (3, 2, 31, 25), &mut output, white_balance, &none).unwrap();
                expected.expect_u16(&output, &format!("recipe {index}, white balance {white_balance:?}"));
                let mut balanced = vec![0.0_f32; 3 * calibration.forward().len()];
                recipe.copy_balanced_linear(&mut balanced, white_balance);
                expected.expect_f32(&balanced, &format!("recipe {index}, balanced linear {white_balance:?}"));
            }
        }
        expected.finish();
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let none = CancellationToken::none();
        let camera = camera(R5C);
        assert!(matches!(
            QuickColorRecipe::new(&camera, tables(0), 12, -12.5, RawGamma::CanonLog2),
            Err(Error::ArgumentOutOfRange(_))
        ));
        let recipe = QuickColorRecipe::new(&camera, tables(0), 12, 0.0, RawGamma::CanonLog2).unwrap();
        let camera_rgb = vec![500_u16; 8 * 6 * 3];
        let mut output = vec![0_u16; 4 * 3 * 3];
        assert!(recipe.apply(&camera_rgb, 8, 6, (4, 3, 4, 3), &mut output, (1, 1, 1, 1), &none).is_ok());
        assert!(matches!(recipe.apply(&camera_rgb, 8, 6, (5, 3, 4, 3), &mut output, (1, 1, 1, 1), &none), Err(Error::Argument(_))));
        assert!(matches!(recipe.apply(&camera_rgb, 8, 6, (4, 3, 4, 3), &mut output[1..], (1, 1, 1, 1), &none), Err(Error::Argument(_))));
        assert!(matches!(
            recipe.apply(&camera_rgb, 8, 6, (4, 3, 4, 3), &mut output, (1, 1, 1, 0), &none),
            Err(Error::ArgumentOutOfRange(_))
        ));
        assert!(matches!(
            recipe.apply(&camera_rgb, 8, 6, (4, 3, 4, 3), &mut output, (1, -1, 1, 1), &none),
            Err(Error::ArgumentOutOfRange(_))
        ));
        let source = crate::CancellationTokenSource::new();
        source.cancel();
        assert!(matches!(recipe.apply(&camera_rgb, 8, 6, (4, 3, 4, 3), &mut output, (1, 1, 1, 1), &source.token()), Err(Error::Cancelled)));
    }
}
