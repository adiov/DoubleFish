//! Port of src/DoubleFish.Core/Color/HqColorRecipe.cs.
//!
//! The normal-quality colour recipe, with chroma median filtering between its two operations.
//!
//! The C# keeps a reference to the calibration's working-to-linear table; the recipe owns a copy
//! here (16384 codes), so it does not borrow the calibration.

use super::hq_sharpness::Composite;
use super::raw_transfer;
use super::{Error, Result};
use crate::api::RawGamma;
use crate::calibration::raw_calibration_tables::RawCalibrationTables;
use crate::calibration::raw_camera_profile::RawCameraProfile;
use crate::support::dotnet_math::fused_multiply_add_f32 as fused_multiply_add;
use crate::support::{cmath, dotnet_math};

const BLACK: i32 = 512;
const WORKING_WHITE: i32 = 16383;
const COEFFICIENT_SCALE: i32 = 4096;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HqColorRecipe {
    matrix: [f32; 9],
    decode_working: Vec<u16>,
    transfer: Vec<u16>,
    exposure: f32,
    linear_ceiling: i32,
    requires_fused_cuda_matrix: bool,
    uses_cuda_detail_math: bool,
    sharpness_composite: Composite,
}

impl HqColorRecipe {
    /// C# defaults: `use_calibrated_hq` false, `installed_output_gamma` null.
    ///
    /// # Errors
    /// [`Error::ArgumentOutOfRange`] for residual stops outside -12..=12, a range index outside
    /// 0..=36 or a gamma without a Cinema Gamut table.
    pub(crate) fn new(
        camera: &RawCameraProfile,
        calibration: &RawCalibrationTables,
        range_index: i32,
        residual_stops: f32,
        gamma: RawGamma,
        use_calibrated_hq: bool,
        installed_output_gamma: Option<RawGamma>,
    ) -> Result<HqColorRecipe> {
        if !residual_stops.is_finite() || !(-12.0..=12.0).contains(&residual_stops) {
            return Err(Error::argument_out_of_range("residualStops"));
        }

        let matrix = camera.get_high_quality_camera_matrix(use_calibrated_hq).map(|value| value as f32);
        let transfer = raw_transfer::create_cinema_gamut_table(range_index, gamma, true)?;
        // A local output cube is evaluated after the Log 2 working transfer. The
        // target gamma still controls the shadow gain of the signed luma detail.
        let shadow_range = match installed_output_gamma {
            None | Some(RawGamma::CanonLog2) => Composite::measure_shadow_range(&transfer),
            Some(RawGamma::CanonLog3) => raw_transfer::get_shadow_clipping_range(range_index, RawGamma::CanonLog3),
            Some(RawGamma::Cmt709 | RawGamma::Canon709) => raw_transfer::get_shadow_clipping_range(range_index, RawGamma::WideDr),
            _ => 0,
        };
        Ok(HqColorRecipe {
            matrix,
            decode_working: calibration.hq_working_to_linear().to_vec(),
            transfer,
            exposure: cmath::pow(2.0, f64::from(residual_stops)) as f32,
            linear_ceiling: (f64::from(WORKING_WHITE) * cmath::pow(2.0, dotnet_math::clamp(f64::from(residual_stops), 0.0, 2.0)))
                as i32,
            requires_fused_cuda_matrix: use_calibrated_hq && camera.use_fused_hq_cuda_matrix,
            uses_cuda_detail_math: installed_output_gamma.is_some(),
            sharpness_composite: Composite::new(residual_stops, shadow_range),
        })
    }

    /// The camera matrix in single precision, row by row (`CameraMatrix`).
    pub(crate) fn camera_matrix(&self) -> &[f32; 9] {
        &self.matrix
    }

    /// The working code mapped back to a camera-linear value, 16384 codes (`WorkingToLinear`).
    pub(crate) fn working_to_linear(&self) -> &[u16] {
        &self.decode_working
    }

    /// The 65536 output codes of the camera-linear samples (`Transfer`).
    pub(crate) fn transfer(&self) -> &[u16] {
        &self.transfer
    }

    pub(crate) fn exposure_multiplier(&self) -> f32 {
        self.exposure
    }

    pub(crate) fn linear_ceiling(&self) -> i32 {
        self.linear_ceiling
    }

    /// True when the GPU kernel must contract the matrix products as the processor does for this
    /// camera (`RequiresFusedCudaMatrix`).
    pub(crate) fn requires_fused_cuda_matrix(&self) -> bool {
        self.requires_fused_cuda_matrix
    }

    /// True when the processor follows the rounding of the GPU kernels: fused matrix products and
    /// detail rounded before exposure (`UsesCudaDetailMath`).
    pub(crate) fn uses_cuda_detail_math(&self) -> bool {
        self.uses_cuda_detail_math
    }

    pub(crate) fn sharpness_composite(&self) -> &Composite {
        &self.sharpness_composite
    }

    /// Converts the prepared working luma/chroma to camera-linear and applies exposure and the
    /// body matrix in place. `rectangle` is (X, Y, width, height).
    ///
    /// # Panics
    /// When the working-to-linear table has fewer than 16384 codes (`IndexOutOfRangeException` in the C#).
    pub(crate) fn apply_camera_matrix(
        &self,
        y: &mut [u16],
        cb: &mut [i16],
        cr: &mut [i16],
        stride: i32,
        rectangle: (i32, i32, i32, i32),
    ) -> Result<()> {
        validate(y, cb, cr, stride, rectangle)?;
        let (x, top, width, height) = rectangle;
        let linear = &self.decode_working;
        for row in top..top + height {
            for column in x..x + width {
                let index = (row * stride + column) as usize;
                let (r, g, b) = to_rgb(i32::from(y[index]), i32::from(cb[index]), i32::from(cr[index]), WORKING_WHITE);
                (y[index], cb[index], cr[index]) = self.apply_matrix(
                    i32::from(linear[r as usize]),
                    i32::from(linear[g as usize]),
                    i32::from(linear[b as usize]),
                );
            }
        }

        Ok(())
    }

    /// Combines demosaiced linear luma and the noise-filtered colour differences before the
    /// camera matrix. `rectangle` is (X, Y, width, height).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_noise_reduced_matrix(
        &self,
        red: &[u16],
        green: &[u16],
        blue: &[u16],
        y: &mut [u16],
        blue_difference: &mut [i16],
        red_difference: &mut [i16],
        stride: i32,
        rectangle: (i32, i32, i32, i32),
    ) -> Result<()> {
        validate(y, blue_difference, red_difference, stride, rectangle)?;
        if red.len() != y.len() || green.len() != y.len() || blue.len() != y.len() {
            return Err(Error::Argument("The RGB and luma planes must have matching dimensions.".to_string()));
        }

        let (x, top, width, height) = rectangle;
        for row in top..top + height {
            for column in x..x + width {
                let index = (row * stride + column) as usize;
                let luma = (1224 * i32::from(red[index]) + 2404 * i32::from(green[index]) + 468 * i32::from(blue[index]))
                    / COEFFICIENT_SCALE;
                let red_minus_green = i32::from(red_difference[index]);
                let blue_minus_green = i32::from(blue_difference[index]);
                let g = (luma * 256 - red_minus_green * 77 - blue_minus_green * 29) / 256;
                let r = (g + red_minus_green).clamp(0, WORKING_WHITE);
                let b = (g + blue_minus_green).clamp(0, WORKING_WHITE);
                (y[index], blue_difference[index], red_difference[index]) = self.apply_matrix(r, g.clamp(0, WORKING_WHITE), b);
            }
        }

        Ok(())
    }

    /// Returns (Y, Cb, Cr).
    fn apply_matrix(&self, r: i32, g: i32, b: i32) -> (u16, i16, i16) {
        let matrix = &self.matrix;
        let red = ((r - BLACK) as f32 * self.exposure) as i32 as f32;
        let green = ((g - BLACK) as f32 * self.exposure) as i32 as f32;
        let blue = ((b - BLACK) as f32 * self.exposure) as i32 as f32;

        let (r, g, b) = if self.uses_cuda_detail_math {
            (
                self.apply_fused_matrix_row(red, green, blue, 0),
                self.apply_fused_matrix_row(red, green, blue, 3),
                self.apply_fused_matrix_row(red, green, blue, 6),
            )
        } else {
            (
                ((green * matrix[1] + red * matrix[0] + blue * matrix[2] + BLACK as f32) as i32).clamp(0, self.linear_ceiling),
                ((red * matrix[3] + green * matrix[4] + blue * matrix[5] + BLACK as f32) as i32).clamp(0, self.linear_ceiling),
                ((red * matrix[6] + green * matrix[7] + blue * matrix[8] + BLACK as f32) as i32).clamp(0, self.linear_ceiling),
            )
        };
        (
            ((1224 * r + 2404 * g + 468 * b) / COEFFICIENT_SCALE) as u16,
            ((-691 * r - 1356 * g + 2048 * b) / COEFFICIENT_SCALE) as i16,
            ((2048 * r - 1714 * g - 333 * b) / COEFFICIENT_SCALE) as i16,
        )
    }

    fn apply_fused_matrix_row(&self, red: f32, green: f32, blue: f32, row: usize) -> i32 {
        let matrix = &self.matrix;
        let red_green = fused_multiply_add(red, matrix[row], green * matrix[row + 1]);
        let value = fused_multiply_add(blue, matrix[row + 2], red_green);
        ((value + BLACK as f32) as i32).clamp(0, self.linear_ceiling)
    }

    /// Writes packed RGB48 from the developed luma and the median-filtered chroma planes.
    /// `rectangle` is (X, Y, width, height). An empty `sharpness_detail` (the C# default) means no
    /// sharpening.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_rgb48(
        &self,
        y: &[u16],
        cb: &[i16],
        cr: &[i16],
        stride: i32,
        rectangle: (i32, i32, i32, i32),
        output: &mut [u16],
        sharpness_detail: &[i16],
    ) -> Result<()> {
        validate(y, cb, cr, stride, rectangle)?;
        let (x, top, width, height) = rectangle;
        if i64::from(width) * i64::from(height) * 3 != output.len() as i64 {
            return Err(Error::Argument(
                "The developed RGB buffer must match the specified crop. (Parameter 'output')".to_string(),
            ));
        }
        if !sharpness_detail.is_empty() && sharpness_detail.len() != y.len() {
            return Err(Error::Argument(
                "The sharpening detail must match the luma plane. (Parameter 'sharpnessDetail')".to_string(),
            ));
        }

        let transfer = &self.transfer;
        let mut destination = 0;
        for row in top..top + height {
            for column in x..x + width {
                let index = (row * stride + column) as usize;
                let luminance = if sharpness_detail.is_empty() {
                    i32::from(y[index])
                } else {
                    self.sharpness_composite.apply(y[index], sharpness_detail[index])
                };
                let (r, g, b) = to_rgb(luminance, i32::from(cb[index]), i32::from(cr[index]), i32::from(u16::MAX));
                output[destination] = transfer[r as usize];
                output[destination + 1] = transfer[g as usize];
                output[destination + 2] = transfer[b as usize];
                destination += 3;
            }
        }

        Ok(())
    }
}

/// Returns (red, green, blue).
fn to_rgb(y: i32, cb: i32, cr: i32, ceiling: i32) -> (i32, i32, i32) {
    let red = (2 * (2871 * cr + 2048 * y - cb) + 2048) / COEFFICIENT_SCALE;
    let green = (4098 * y - 2925 * cr - 1412 * cb + 2048) / COEFFICIENT_SCALE;
    let blue = (4095 * y + 7254 * cb + 2048) / COEFFICIENT_SCALE;
    (red.clamp(0, ceiling), green.clamp(0, ceiling), blue.clamp(0, ceiling))
}

fn validate(y: &[u16], cb: &[i16], cr: &[i16], stride: i32, rectangle: (i32, i32, i32, i32)) -> Result<()> {
    let (x, top, width, height) = rectangle;
    if stride <= 0
        || y.len() % stride as usize != 0
        || cb.len() != y.len()
        || cr.len() != y.len()
        || x < 0
        || top < 0
        || width <= 0
        || height <= 0
        || i64::from(x) + i64::from(width) > i64::from(stride)
        || i64::from(top) + i64::from(height) > (y.len() / stride as usize) as i64
    {
        return Err(Error::Argument("The luma, chroma and active crop dimensions must match.".to_string()));
    }

    Ok(())
}

#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::color::hq_frame_developer::oracle_support::{camera, hq_recipe, tables, Expected, HQ_RECIPES, R5C};
    use crate::color::quick_demosaic::oracle_support::{i16_words, u16_words};

    #[test]
    fn recipes_match_the_oracle() {
        let Some(mut expected) = Expected::open("recipes_hq.bin") else { return };
        const STRIDE: i32 = 37;
        const ROWS: i32 = 23;
        const LENGTH: usize = (STRIDE * ROWS) as usize;
        let mut seed = 7000_u32;
        let mut next_seed = || {
            seed += 1;
            seed - 1
        };
        for index in 0..HQ_RECIPES.len() {
            let recipe = hq_recipe(index);
            let what = |part: &str| format!("recipe {index}, {part}");
            expected.expect_f32(recipe.camera_matrix(), &what("camera matrix"));
            expected.expect_f32(&[recipe.exposure_multiplier()], &what("exposure"));
            expected.expect_i32(
                &[
                    recipe.linear_ceiling(),
                    i32::from(recipe.requires_fused_cuda_matrix()),
                    i32::from(recipe.uses_cuda_detail_math()),
                ],
                &what("ceiling and flags"),
            );
            expected.expect_f32(&[recipe.sharpness_composite().exposure_factor()], &what("exposure factor"));
            let lumas = u16_words(next_seed(), 256, 65535);
            let details = i16_words(next_seed(), 256, 4);
            let composites: Vec<i32> =
                lumas.iter().zip(&details).map(|(&luma, &detail)| recipe.sharpness_composite().apply(luma, detail)).collect();
            expected.expect_i32(&composites, &what("sharpness composite"));
            expected.expect_u16(recipe.transfer(), &what("transfer"));
            expected.expect_i32(&[recipe.working_to_linear().len() as i32], &what("working to linear length"));
            expected.expect_u16(recipe.working_to_linear(), &what("working to linear"));

            let mut y = u16_words(next_seed(), LENGTH, 16383);
            let mut cb = i16_words(next_seed(), LENGTH, 2);
            let mut cr = i16_words(next_seed(), LENGTH, 2);
            recipe.apply_camera_matrix(&mut y, &mut cb, &mut cr, STRIDE, (3, 2, 30, 19)).unwrap();
            expected.expect_u16(&y, &what("camera matrix Y"));
            expected.expect_i16(&cb, &what("camera matrix Cb"));
            expected.expect_i16(&cr, &what("camera matrix Cr"));

            let red = u16_words(next_seed(), LENGTH, 16383);
            let green = u16_words(next_seed(), LENGTH, 16383);
            let blue = u16_words(next_seed(), LENGTH, 16383);
            let mut y = u16_words(next_seed(), LENGTH, 65535);
            let mut blue_difference = i16_words(next_seed(), LENGTH, 3);
            let mut red_difference = i16_words(next_seed(), LENGTH, 3);
            recipe
                .apply_noise_reduced_matrix(&red, &green, &blue, &mut y, &mut blue_difference, &mut red_difference, STRIDE, (0, 0, STRIDE, ROWS))
                .unwrap();
            expected.expect_u16(&y, &what("noise-reduced Y"));
            expected.expect_i16(&blue_difference, &what("noise-reduced Cb"));
            expected.expect_i16(&red_difference, &what("noise-reduced Cr"));

            let y = u16_words(next_seed(), LENGTH, 65535);
            let cb = i16_words(next_seed(), LENGTH, 1);
            let cr = i16_words(next_seed(), LENGTH, 1);
            let mut output = vec![0_u16; 33 * 20 * 3];
            recipe.write_rgb48(&y, &cb, &cr, STRIDE, (2, 1, 33, 20), &mut output, &[]).unwrap();
            expected.expect_u16(&output, &what("RGB48"));
            let detail = i16_words(next_seed(), LENGTH, 5);
            recipe.write_rgb48(&y, &cb, &cr, STRIDE, (2, 1, 33, 20), &mut output, &detail).unwrap();
            expected.expect_u16(&output, &what("sharpened RGB48"));
        }
        expected.finish();
    }

    #[test]
    fn fused_multiply_add_rounds_once() {
        // Where the product rounded to a float first gives another result.
        let x = 1.0_f32 + f32::EPSILON;
        assert_eq!(f32::EPSILON * f32::EPSILON, fused_multiply_add(x, x, -(1.0 + 2.0 * f32::EPSILON)));
        assert_eq!(0.0, x * x - (1.0 + 2.0 * f32::EPSILON));
        // The product is 64 - 2^-40. The sum lies 2^-40 below the middle of two floats (2^30 + 128
        // and 2^30 + 256); as a double it is that middle, which would round to the even upper float.
        let step = 2.0_f32.powi(-20);
        let lower = 2.0_f32.powi(30) + 128.0;
        assert_eq!(lower, fused_multiply_add(8.0 + step, 8.0 - step, lower));
        assert_eq!(-lower, fused_multiply_add(-8.0 - step, 8.0 - step, -lower));
        let mut lcg = crate::color::quick_demosaic::oracle_support::Lcg::new(99);
        // No float is nearer to the exact sum (the double sum and its exact error) than the result.
        // (`f32::mul_add` is no reference: with the GNU toolchain on Windows it is not rounded
        // correctly, for example for 12681.615 * 7590.3857 + 5751.363.)
        for _ in 0..20000 {
            let mut value = || (f32::from(lcg.next()) - 32768.0) * (f32::from(lcg.next()) + 1.0) / 65536.0;
            let (a, b, c) = (value(), value(), value());
            let result = fused_multiply_add(a, b, c);
            let product = f64::from(a) * f64::from(b);
            let sum = product + f64::from(c);
            let virtual_addend = sum - product;
            let error = (product - (sum - virtual_addend)) + (f64::from(c) - virtual_addend);
            let distance = |float: f32| ((f64::from(float) - sum) - error).abs();
            assert!(
                distance(result) <= distance(result.next_up()) && distance(result) <= distance(result.next_down()),
                "{a} * {b} + {c} = {result}"
            );
        }
    }

    #[test]
    fn arguments_are_checked_like_the_original() {
        let camera = camera(R5C);
        let new = |range_index: i32, residual_stops: f32, gamma: RawGamma| {
            HqColorRecipe::new(&camera, tables(0), range_index, residual_stops, gamma, false, None)
        };
        assert!(matches!(new(12, f32::NAN, RawGamma::CanonLog2), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(new(12, 12.5, RawGamma::CanonLog2), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(new(37, 0.0, RawGamma::CanonLog2), Err(Error::ArgumentOutOfRange(_))));
        assert!(matches!(new(12, 0.0, RawGamma::Pq), Err(Error::ArgumentOutOfRange(_))));
        let recipe = new(12, -12.0, RawGamma::CanonLog2).unwrap();

        let (mut y, mut cb, mut cr) = (vec![0_u16; 20], vec![0_i16; 20], vec![0_i16; 20]);
        assert!(recipe.apply_camera_matrix(&mut y, &mut cb, &mut cr, 5, (0, 0, 5, 4)).is_ok());
        assert!(matches!(recipe.apply_camera_matrix(&mut y, &mut cb, &mut cr, 5, (1, 0, 5, 4)), Err(Error::Argument(_))));
        assert!(matches!(recipe.apply_camera_matrix(&mut y, &mut cb, &mut cr, 6, (0, 0, 5, 3)), Err(Error::Argument(_))));
        assert!(matches!(recipe.apply_camera_matrix(&mut y, &mut cb[1..], &mut cr, 5, (0, 0, 5, 4)), Err(Error::Argument(_))));
        let mut output = vec![0_u16; 60];
        assert!(recipe.write_rgb48(&y, &cb, &cr, 5, (0, 0, 5, 4), &mut output, &[]).is_ok());
        assert!(matches!(recipe.write_rgb48(&y, &cb, &cr, 5, (0, 0, 5, 4), &mut output[1..], &[]), Err(Error::Argument(_))));
        assert!(matches!(recipe.write_rgb48(&y, &cb, &cr, 5, (0, 0, 5, 4), &mut output, &[0; 19]), Err(Error::Argument(_))));
        assert!(matches!(
            recipe.apply_noise_reduced_matrix(&y[1..], &y, &y, &mut vec![0; 20], &mut cb, &mut cr, 5, (0, 0, 5, 4)),
            Err(Error::Argument(_))
        ));
    }
}
