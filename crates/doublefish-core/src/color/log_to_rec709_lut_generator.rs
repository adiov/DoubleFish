//! Port of src/DoubleFish.Core/Color/LogToRec709LutGenerator.cs.
//!
//! Bakes [`LogToRec709Look`] into a 3D LUT by evaluating it at every grid point.
//!
//! Grid index i on an axis stands for the input code value fraction i / (size - 1): index 0 is
//! 10-bit code 0 and the last index is code 1023. Because the input is log-encoded, an evenly
//! spaced grid spends its points evenly over the stops of exposure, which is why a modest
//! 33-point grid is enough for a smooth result.

use super::cube_lut::CubeLut;
use super::log_to_rec709_look::{LogSourceFormat, LogToRec709Look};
use super::matrix3x3::Vector3;
use super::Result;

/// Default grid size. 33 is the customary size for camera LUTs. Measured on a grey ramp,
/// interpolating between 33 points is within 3.8 ten-bit codes (0.4%) of the exact formula, worst
/// right at the highlight knee; that is a smooth, invisible deviation, not banding. The file is
/// about 1 MB.
pub(crate) const DEFAULT_SIZE: i32 = 33;

/// Optional finer grid (about 7.5 MB); brings the worst grey-ramp deviation down to about 1.1 ten-bit codes.
pub(crate) const HIGH_PRECISION_SIZE: i32 = 65;

/// Generates the LUT for one recording format.
///
/// `source`: log curve and gamut of the footage. `size`: grid points per axis; [`DEFAULT_SIZE`]
/// (the C# default) or [`HIGH_PRECISION_SIZE`] are the intended values.
///
/// # Errors
/// [`super::Error::ArgumentOutOfRange`] for a size a [`CubeLut`] cannot have.
pub(crate) fn generate(source: &LogSourceFormat, size: i32) -> Result<CubeLut> {
    let look = LogToRec709Look::new(source);
    let title = format!("DoubleFish {:?} {} to Rec.709", source.curve, source.gamut.name);
    let mut lut = CubeLut::new(size, Some(&title))?;
    let last_index = f64::from(size - 1);

    for blue_index in 0..size {
        for green_index in 0..size {
            for red_index in 0..size {
                let log_code_values = Vector3::new(
                    f64::from(red_index) / last_index,
                    f64::from(green_index) / last_index,
                    f64::from(blue_index) / last_index,
                );

                lut.set_entry(red_index, green_index, blue_index, look.convert(log_code_values))?;
            }
        }
    }

    Ok(lut)
}
