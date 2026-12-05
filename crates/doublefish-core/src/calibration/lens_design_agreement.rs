//! Port of src/DoubleFish.Core/Calibration/LensDesignAgreement.cs.
//!
//! Compares the design section of a clip's lens data block with the built-in design of the lens
//! the clip names.
//!
//! **Why.** The design section is the same for every unit of a lens type, and for the lenses this
//! program knows we have those numbers ourselves (`factory_lens_defaults`). The block has no
//! checksum that we know of, so this comparison is the only way to notice a design value that was
//! damaged in storage but still lies in the range some lens could have: a field of view of 9
//! instead of 140 degrees, say, which would enlarge the picture scale fifteen times. A block that
//! disagrees is treated as damaged and the caller falls back to the built-in design.
//!
//! **How strict.** The tolerances are wide on purpose (a few percent). A later production
//! revision of a lens might carry slightly retuned design numbers, and those must still be
//! accepted, because the block also holds the per-unit measurements that the built-in design
//! cannot replace. Gross damage is caught; a change within the tolerances is not, and cannot be.

use super::lens_data_block::LensDataBlock;
use crate::api::{DistortionCoefficients, FactoryLensDesign};
use crate::support::dotnet_text::format_double_custom;

const NANOMETRES_PER_MILLIMETRE: f64 = 1_000_000.0;
const MILLIDEGREES_PER_DEGREE: f64 = 1_000.0;

/// The field angle at which the normalised angle t is 1.
const QUARTER_TURN_DEGREES: f64 = 90.0;

/// The field of view and the image circle diameter may differ from the design by this fraction (5 %).
pub(crate) const RELATIVE_TOLERANCE: f64 = 0.05;

/// Each design circle centre may lie this far (0.5 mm) from the built-in design position, in x and in y.
pub(crate) const CENTER_TOLERANCE_MILLIMETRES: f64 = 0.5;

/// The distortion factor D(t) may differ from the built-in design's by this much (0.02, i.e. 2 %
/// of the image radius) anywhere inside the field of view.
pub(crate) const DISTORTION_FACTOR_TOLERANCE: f64 = 0.02;

/// Step, in degrees of field angle, at which the two distortion curves are compared.
const DISTORTION_COMPARE_STEP_DEGREES: f64 = 0.5;

/// Looks for a design value of the block that the known design of the lens rules out.
///
/// * `block`: a block that already passed `lens_data_block_parser::find_problem`.
/// * `design`: the built-in design of the lens the clip names.
///
/// Returns a readable description of the first disagreement, or `None` when the block fits the
/// design.
///
/// # Panics
/// When the block does not hold six finite distortion coefficients (the C# constructor of
/// `DistortionCoefficients` throws); a validated block always does.
pub(crate) fn find_disagreement(block: &LensDataBlock, design: &FactoryLensDesign) -> Option<String> {
    let fov_degrees = f64::from(block.fov_millidegrees) / MILLIDEGREES_PER_DEGREE;
    if !is_within_fraction(fov_degrees, design.fov_degrees) {
        return Some(format!(
            "it states a field of view of {} degrees, the lens has {}.",
            format_double_custom(fov_degrees, 3),
            format_double_custom(design.fov_degrees, 3)
        ));
    }

    let diameter_millimetres = f64::from(block.image_circle_diameter_nanometres) / NANOMETRES_PER_MILLIMETRE;
    if !is_within_fraction(diameter_millimetres, design.image_circle_diameter_millimetres) {
        return Some(format!(
            "it states an image circle of {} mm, the lens has {} mm.",
            format_double_custom(diameter_millimetres, 3),
            format_double_custom(design.image_circle_diameter_millimetres, 3)
        ));
    }

    // The built-in designs put the left eye's circle on the +x side, the right eye's on the -x side, both at y = 0.
    let left_x_millimetres = f64::from(block.left_circle_center_x_nanometres) / NANOMETRES_PER_MILLIMETRE;
    let right_x_millimetres = f64::from(block.right_circle_center_x_nanometres) / NANOMETRES_PER_MILLIMETRE;
    let left_y_millimetres = f64::from(block.left_circle_center_y_nanometres) / NANOMETRES_PER_MILLIMETRE;
    let right_y_millimetres = f64::from(block.right_circle_center_y_nanometres) / NANOMETRES_PER_MILLIMETRE;
    let centres_agree = (left_x_millimetres - design.circle_center_offset_millimetres).abs() <= CENTER_TOLERANCE_MILLIMETRES
        && (right_x_millimetres + design.circle_center_offset_millimetres).abs() <= CENTER_TOLERANCE_MILLIMETRES
        && left_y_millimetres.abs() <= CENTER_TOLERANCE_MILLIMETRES
        && right_y_millimetres.abs() <= CENTER_TOLERANCE_MILLIMETRES;
    if !centres_agree {
        return Some(format!(
            "it places the design circle centres at ({}, {}) and ({}, {}) mm, the lens has them {} mm either side of the sensor middle.",
            format_double_custom(left_x_millimetres, 3),
            format_double_custom(left_y_millimetres, 3),
            format_double_custom(right_x_millimetres, 3),
            format_double_custom(right_y_millimetres, 3),
            format_double_custom(design.circle_center_offset_millimetres, 3)
        ));
    }

    let block_distortion = DistortionCoefficients::new(&block.distortion_percent_coefficients)
        .expect("a validated block holds six finite distortion coefficients");
    let half_fov_degrees = design.fov_degrees / 2.0;
    let step_count = (half_fov_degrees / DISTORTION_COMPARE_STEP_DEGREES).ceil() as i32;
    for step in 1..=step_count {
        let field_angle_degrees = half_fov_degrees * f64::from(step) / f64::from(step_count);
        let normalised_field_angle = field_angle_degrees / QUARTER_TURN_DEGREES;
        let difference = block_distortion.distortion_factor(normalised_field_angle)
            - design.distortion_percent_coefficients.distortion_factor(normalised_field_angle);
        // The C# test is `!(Math.Abs(difference) <= tolerance)`: not-a-number disagrees too.
        if difference.is_nan() || difference.abs() > DISTORTION_FACTOR_TOLERANCE {
            return Some(format!(
                "its distortion coefficients differ from the lens's by {} % of the image radius at {field_angle_degrees:.1} degrees off axis.",
                format_double_custom(difference * 100.0, 2)
            ));
        }
    }

    None
}

fn is_within_fraction(value: f64, expected: f64) -> bool {
    (value - expected).abs() <= expected.abs() * RELATIVE_TOLERANCE
}
