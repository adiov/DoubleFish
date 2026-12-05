//! Port of src/DoubleFish.Core/Calibration/LensDataBlockParser.cs.
//!
//! Decodes the lens data block that the camera stores in every clip shot with a dual lens (maker
//! note tag `maker_note_tags::LENS_DATA_BLOCK`).
//!
//! **Layout.** A fixed-size binary record, all numbers **big-endian** (whatever the byte order of
//! the surrounding Exif data). A header says how much of the record is used and how it divides
//! into two sections: the first holds the lens *design* (the same for every unit of the lens
//! type), the second the *factory measurements of this unit*. Unused space is zero.
//!
//! A block is accepted only if its header is consistent and both the design values and the
//! per-unit values lie within the ranges a real dual lens can have (see [`find_problem`]);
//! otherwise the caller falls back to the built-in design values. The block carries no checksum
//! that we know of, so a damaged number that stays inside those ranges cannot be told from a real
//! one here; `lens_design_agreement` adds a comparison with the known design when the lens is one
//! this program knows.

use super::lens_data_block::LensDataBlock;
use crate::api::{DistortionCoefficients, FactoryLensModel};
use crate::support::dotnet_text;

// ---- Header --------------------------------------------------------------

/// The block starts with these two bytes.
const SIGNATURE_MARKER: u16 = 0xFEEE;

/// Offset of the two marker bytes.
const SIGNATURE_MARKER_OFFSET: usize = 0x00;

/// Offset of the 16-bit layout version that follows the marker.
const LAYOUT_VERSION_OFFSET: usize = 0x02;

/// The layout version of the block this decoder was written from (EOS R50 V with the RF-S 3.9mm
/// lens), whose values were checked against pictures.
pub(crate) const KNOWN_LAYOUT_VERSION: u16 = 0x013D;

/// The layout version an EOS R5 C writes with the RF 5.2mm lens (a shorter block of 800 bytes
/// with the same header and section layout). Counted as known because its design section decodes
/// to this project's built-in design table for that lens (`factory_lens_defaults`, numbers from
/// the reference study, not from a publication of the lens maker) to the last stored digit, and
/// its per-unit section passes every range check; it has not been checked against pictures.
pub(crate) const KNOWN_EARLIER_LAYOUT_VERSION: u16 = 0x012D;

/// The layout tested with an EOS R50 V and RF-S 7.8mm dual lens.
pub(crate) const KNOWN_RF_S78_LAYOUT_VERSION: u16 = 0x0142;

/// Offset of the number of bytes in use (header + both sections).
const USED_LENGTH_OFFSET: usize = 0x20;

/// Offset of the position of the design section (which is also the header length).
const DESIGN_SECTION_OFFSET_OFFSET: usize = 0x24;

/// Offset of the length of the design section.
const DESIGN_SECTION_LENGTH_OFFSET: usize = 0x28;

/// Offset of the length of the per-unit section.
const UNIT_SECTION_LENGTH_OFFSET: usize = 0x2C;

/// Shortest block that holds every field read here.
pub(crate) const MINIMUM_BLOCK_LENGTH_BYTES: usize = 0x140;

// ---- Design section ------------------------------------------------------

/// Where the design section must start for the field offsets below to be right.
const EXPECTED_DESIGN_SECTION_OFFSET: i64 = 0x60;

const LEFT_CIRCLE_CENTER_X_OFFSET: usize = 0x60; // int32, nm, + = right
const LEFT_CIRCLE_CENTER_Y_OFFSET: usize = 0x64; // int32, nm, + = up
const RIGHT_CIRCLE_CENTER_X_OFFSET: usize = 0x68; // int32, nm
const RIGHT_CIRCLE_CENTER_Y_OFFSET: usize = 0x6C; // int32, nm
const IMAGE_CIRCLE_DIAMETER_OFFSET: usize = 0x70; // int32, nm
const FOV_OFFSET: usize = 0x74; // int32, 1/1000 degree
const BASELINE_OFFSET: usize = 0x78; // int32, nm
const DISTORTION_COEFFICIENTS_OFFSET: usize = 0x7C; // 6 x float32, percent

/// Number of distortion coefficients stored.
const DISTORTION_COEFFICIENT_COUNT: usize = 6;

/// Offset just past the last design field read.
const DESIGN_FIELDS_END_OFFSET: usize = DISTORTION_COEFFICIENTS_OFFSET + (DISTORTION_COEFFICIENT_COUNT * size_of::<f32>());

// ---- Per-unit section ----------------------------------------------------

/// Where the per-unit section must start for the field offsets below to be right.
const EXPECTED_UNIT_SECTION_OFFSET: i64 = 0xB0;

const LEFT_CENTER_OFFSET_X_OFFSET: usize = 0xB0; // int32, nm, + = right
const LEFT_CENTER_OFFSET_Y_OFFSET: usize = 0xB4; // int32, nm, + = up
const RIGHT_CENTER_OFFSET_X_OFFSET: usize = 0xB8; // int32, nm
const RIGHT_CENTER_OFFSET_Y_OFFSET: usize = 0xBC; // int32, nm
const LEFT_ROLL_OFFSET: usize = 0xC0; // int32, 1/1000 degree
const LEFT_PSI_OFFSET: usize = 0xC4; // int32, 1/1000 degree, tilt (psi in our formulas)
const LEFT_LAMBDA_OFFSET: usize = 0xC8; // int32, 1/1000 degree, pan (lambda in our formulas)
const RIGHT_ROLL_OFFSET: usize = 0xCC; // int32, 1/1000 degree
const RIGHT_PSI_OFFSET: usize = 0xD0; // int32, 1/1000 degree, tilt
const RIGHT_LAMBDA_OFFSET: usize = 0xD4; // int32, 1/1000 degree, pan
const LEFT_MAGNIFY_HORIZONTAL_OFFSET: usize = 0xD8; // uint32, /16384, scales x
const LEFT_MAGNIFY_VERTICAL_OFFSET: usize = 0xDC; // uint32, /16384, scales y
const RIGHT_MAGNIFY_HORIZONTAL_OFFSET: usize = 0xE0; // uint32, /16384, scales x
const RIGHT_MAGNIFY_VERTICAL_OFFSET: usize = 0xE4; // uint32, /16384, scales y
const LEFT_CALIBRATION_SHIFT_X_OFFSET: usize = 0xE8; // int32, nm
const LEFT_CALIBRATION_SHIFT_Y_OFFSET: usize = 0xEC; // int32, nm
const RIGHT_CALIBRATION_SHIFT_X_OFFSET: usize = 0xF0; // int32, nm
const RIGHT_CALIBRATION_SHIFT_Y_OFFSET: usize = 0xF4; // int32, nm

/// Offset just past the per-unit fields required by projection.
const UNIT_FIELDS_END_OFFSET: usize = RIGHT_MAGNIFY_VERTICAL_OFFSET + size_of::<u32>();

// ---- Accepted ranges -----------------------------------------------------

/// A unit's optical centre may be at most this far (1 mm) from the design position.
pub(crate) const MAX_CENTER_OFFSET_NANOMETRES: i32 = 1_000_000;

/// A unit's per-eye angles may be at most this large (5 degrees).
pub(crate) const MAX_EYE_ANGLE_MILLIDEGREES: i32 = 5_000;

/// Smallest field of view accepted (20 degrees). The narrowest dual lens known has 63 degrees;
/// anything far below is not a lens of this kind but a damaged number (it would enlarge the pixel
/// scale many times).
pub(crate) const MIN_FOV_MILLIDEGREES: i32 = 20_000;

/// Largest field of view accepted (300 degrees). The lens model measures the angle from the lens
/// axis, so it cannot describe a full turn; the widest fisheye lenses made stay well below this.
pub(crate) const MAX_FOV_MILLIDEGREES: i32 = 300_000;

/// Longest distance on the sensor that a circle diameter or a design centre position may state
/// (100 mm): more than any camera sensor measures across.
pub(crate) const MAX_SENSOR_DISTANCE_NANOMETRES: i32 = 100_000_000;

/// Longest baseline accepted between the two lens axes (500 mm); real dual lenses have 10 to 65 mm.
pub(crate) const MAX_BASELINE_NANOMETRES: i32 = 500_000_000;

/// The distortion factor D(t) must stay at or above this everywhere in the modelled field. D is a
/// correction of a few percent to the ideal "radius proportional to angle" law (1 = no
/// correction); half or less is not a lens.
pub(crate) const MIN_DISTORTION_FACTOR: f64 = 0.5;

/// The distortion factor D(t) must stay at or below this everywhere in the modelled field.
pub(crate) const MAX_DISTORTION_FACTOR: f64 = 1.5;

/// Step, in degrees of field angle, at which the distortion curve is examined.
const DISTORTION_CHECK_STEP_DEGREES: f64 = 0.5;

/// The field angle at which the normalised angle t is 1.
const QUARTER_TURN_DEGREES: f64 = 90.0;

const MILLIDEGREES_PER_DEGREE: f64 = 1_000.0;

/// Smallest per-unit magnification accepted: 0.9 of design size. Units differ from the design by
/// a few percent (the sample unit by 2.6 %); a tenth is already far outside what leaves a
/// factory, and a wider range would let a damaged value enlarge the circle past the frame.
pub(crate) const MIN_MAGNIFY_RAW: u32 = (LensDataBlock::MAGNIFY_UNITY * 9 / 10) as u32;

/// Largest per-unit magnification accepted: 1.1 of design size.
pub(crate) const MAX_MAGNIFY_RAW: u32 = (LensDataBlock::MAGNIFY_UNITY * 11 / 10) as u32;

/// Decodes and validates a block.
///
/// * `block`: the bytes of the maker note value.
/// * `notes`: receives a readable reason when the block is refused, or a remark when it is
///   accepted with a reservation.
///
/// Returns the decoded values, or `None` when the block is unusable.
pub(crate) fn try_parse(block: &[u8], notes: &mut Vec<String>) -> Option<LensDataBlock> {
    if block.len() < MINIMUM_BLOCK_LENGTH_BYTES {
        notes.push(format!(
            "The lens data block is too short ({} bytes, at least {MINIMUM_BLOCK_LENGTH_BYTES} expected).",
            block.len()
        ));
        return None;
    }

    let marker = read_u16(block, SIGNATURE_MARKER_OFFSET);
    if marker != SIGNATURE_MARKER {
        notes.push(format!("The lens data block does not start with the expected marker (found 0x{marker:04X})."));
        return None;
    }

    if !header_is_consistent(block, notes) {
        return None;
    }

    let has_calibration_shifts =
        i64::from(read_u32(block, USED_LENGTH_OFFSET)) >= (RIGHT_CALIBRATION_SHIFT_Y_OFFSET + size_of::<i32>()) as i64;

    let coefficients: Vec<f64> = (0..DISTORTION_COEFFICIENT_COUNT)
        .map(|index| {
            let offset = DISTORTION_COEFFICIENTS_OFFSET + (index * size_of::<f32>());
            f64::from(f32::from_be_bytes([block[offset], block[offset + 1], block[offset + 2], block[offset + 3]]))
        })
        .collect();

    let parsed = LensDataBlock {
        left_circle_center_x_nanometres: read_i32(block, LEFT_CIRCLE_CENTER_X_OFFSET),
        left_circle_center_y_nanometres: read_i32(block, LEFT_CIRCLE_CENTER_Y_OFFSET),
        right_circle_center_x_nanometres: read_i32(block, RIGHT_CIRCLE_CENTER_X_OFFSET),
        right_circle_center_y_nanometres: read_i32(block, RIGHT_CIRCLE_CENTER_Y_OFFSET),
        image_circle_diameter_nanometres: read_i32(block, IMAGE_CIRCLE_DIAMETER_OFFSET),
        fov_millidegrees: read_i32(block, FOV_OFFSET),
        baseline_nanometres: read_i32(block, BASELINE_OFFSET),
        distortion_percent_coefficients: coefficients,
        left_center_offset_x_nanometres: read_i32(block, LEFT_CENTER_OFFSET_X_OFFSET),
        left_center_offset_y_nanometres: read_i32(block, LEFT_CENTER_OFFSET_Y_OFFSET),
        right_center_offset_x_nanometres: read_i32(block, RIGHT_CENTER_OFFSET_X_OFFSET),
        right_center_offset_y_nanometres: read_i32(block, RIGHT_CENTER_OFFSET_Y_OFFSET),
        left_roll_millidegrees: read_i32(block, LEFT_ROLL_OFFSET),
        left_psi_millidegrees: read_i32(block, LEFT_PSI_OFFSET),
        left_lambda_millidegrees: read_i32(block, LEFT_LAMBDA_OFFSET),
        right_roll_millidegrees: read_i32(block, RIGHT_ROLL_OFFSET),
        right_psi_millidegrees: read_i32(block, RIGHT_PSI_OFFSET),
        right_lambda_millidegrees: read_i32(block, RIGHT_LAMBDA_OFFSET),
        left_magnify_horizontal_raw: read_u32(block, LEFT_MAGNIFY_HORIZONTAL_OFFSET),
        left_magnify_vertical_raw: read_u32(block, LEFT_MAGNIFY_VERTICAL_OFFSET),
        right_magnify_horizontal_raw: read_u32(block, RIGHT_MAGNIFY_HORIZONTAL_OFFSET),
        right_magnify_vertical_raw: read_u32(block, RIGHT_MAGNIFY_VERTICAL_OFFSET),
        left_calibration_shift_nanometres: if has_calibration_shifts {
            (read_i32(block, LEFT_CALIBRATION_SHIFT_X_OFFSET), read_i32(block, LEFT_CALIBRATION_SHIFT_Y_OFFSET))
        } else {
            (0, 0)
        },
        right_calibration_shift_nanometres: if has_calibration_shifts {
            (read_i32(block, RIGHT_CALIBRATION_SHIFT_X_OFFSET), read_i32(block, RIGHT_CALIBRATION_SHIFT_Y_OFFSET))
        } else {
            (0, 0)
        },
    };

    if let Some(problem) = find_problem(&parsed) {
        notes.push(format!("The lens data block failed validation: {problem}"));
        return None;
    }

    let layout_version = read_u16(block, LAYOUT_VERSION_OFFSET);
    if !matches!(layout_version, KNOWN_LAYOUT_VERSION | KNOWN_EARLIER_LAYOUT_VERSION | KNOWN_RF_S78_LAYOUT_VERSION) {
        notes.push(format!(
            "The lens data block has layout version 0x{layout_version:04X}, which this program has not been tested with. Its values passed all checks and are used."
        ));
    }

    Some(parsed)
}

/// Checks a decoded block (or built-in design data) against the ranges a real lens can have.
///
/// Returns a readable description of the first problem, or `None` when everything is plausible.
pub(crate) fn find_problem(block: &LensDataBlock) -> Option<String> {
    if block.fov_millidegrees < MIN_FOV_MILLIDEGREES || block.fov_millidegrees > MAX_FOV_MILLIDEGREES {
        return Some(format!(
            "the field of view ({} thousandths of a degree) is outside {MIN_FOV_MILLIDEGREES} to {MAX_FOV_MILLIDEGREES}.",
            block.fov_millidegrees
        ));
    }

    if block.image_circle_diameter_nanometres <= 0 || block.image_circle_diameter_nanometres > MAX_SENSOR_DISTANCE_NANOMETRES {
        return Some(format!(
            "the image circle diameter ({} nm) is not between 0 and {MAX_SENSOR_DISTANCE_NANOMETRES} nm.",
            block.image_circle_diameter_nanometres
        ));
    }

    if block.baseline_nanometres <= 0 || block.baseline_nanometres > MAX_BASELINE_NANOMETRES {
        return Some(format!(
            "the baseline ({} nm) is not between 0 and {MAX_BASELINE_NANOMETRES} nm.",
            block.baseline_nanometres
        ));
    }

    let design_centres = [
        block.left_circle_center_x_nanometres,
        block.left_circle_center_y_nanometres,
        block.right_circle_center_x_nanometres,
        block.right_circle_center_y_nanometres,
    ];
    if design_centres.iter().any(|&value| i64::from(value).abs() > i64::from(MAX_SENSOR_DISTANCE_NANOMETRES)) {
        return Some(format!(
            "a design circle centre is more than {MAX_SENSOR_DISTANCE_NANOMETRES} nm from the sensor middle."
        ));
    }

    // A dual lens puts one circle on each side of the sensor middle.
    let centres_on_opposite_sides = (block.left_circle_center_x_nanometres > 0 && block.right_circle_center_x_nanometres < 0)
        || (block.left_circle_center_x_nanometres < 0 && block.right_circle_center_x_nanometres > 0);
    if !centres_on_opposite_sides {
        return Some(format!(
            "the two design circle centres ({} nm and {} nm) are not on opposite sides of the sensor middle.",
            block.left_circle_center_x_nanometres, block.right_circle_center_x_nanometres
        ));
    }

    if block.distortion_percent_coefficients.len() != DISTORTION_COEFFICIENT_COUNT
        || block.distortion_percent_coefficients.iter().any(|value| !value.is_finite())
    {
        return Some("a distortion coefficient is not a finite number.".to_string());
    }

    if let Some(distortion_problem) = find_distortion_problem(block) {
        return Some(distortion_problem);
    }

    let center_offsets = [
        block.left_center_offset_x_nanometres,
        block.left_center_offset_y_nanometres,
        block.right_center_offset_x_nanometres,
        block.right_center_offset_y_nanometres,
    ];
    if center_offsets.iter().any(|&value| i64::from(value).abs() > i64::from(MAX_CENTER_OFFSET_NANOMETRES)) {
        return Some(format!("an optical centre offset is larger than {MAX_CENTER_OFFSET_NANOMETRES} nm."));
    }

    let angles = [
        block.left_roll_millidegrees,
        block.left_psi_millidegrees,
        block.left_lambda_millidegrees,
        block.right_roll_millidegrees,
        block.right_psi_millidegrees,
        block.right_lambda_millidegrees,
    ];
    if angles.iter().any(|&value| i64::from(value).abs() > i64::from(MAX_EYE_ANGLE_MILLIDEGREES)) {
        return Some(format!("a per-eye angle is larger than {MAX_EYE_ANGLE_MILLIDEGREES} thousandths of a degree."));
    }

    let magnifications = [
        block.left_magnify_horizontal_raw,
        block.left_magnify_vertical_raw,
        block.right_magnify_horizontal_raw,
        block.right_magnify_vertical_raw,
    ];
    if magnifications.iter().any(|&value| !(MIN_MAGNIFY_RAW..=MAX_MAGNIFY_RAW).contains(&value)) {
        return Some("a magnification value is outside 0.9 to 1.1 of the design size.".to_string());
    }

    None
}

/// Checks that the distortion polynomial describes a lens over the whole field the model is
/// evaluated for (half the field of view plus half of
/// [`FactoryLensModel::FIELD_ANGLE_CLAMP_MARGIN_DEGREES`]): the factor D(t) stays between
/// [`MIN_DISTORTION_FACTOR`] and [`MAX_DISTORTION_FACTOR`], and the image radius t x D(t) keeps
/// growing with the angle. A lens whose radius went down again would show two directions on one
/// pixel, and the inverse projection relies on the growth. Coefficients damaged in storage fail
/// one of the two.
fn find_distortion_problem(block: &LensDataBlock) -> Option<String> {
    // The caller has checked that there are six finite coefficients, which is all `new` asks for.
    let distortion = DistortionCoefficients::new(&block.distortion_percent_coefficients).ok()?;
    let modelled_half_field_degrees = ((f64::from(block.fov_millidegrees) / MILLIDEGREES_PER_DEGREE)
        + FactoryLensModel::FIELD_ANGLE_CLAMP_MARGIN_DEGREES)
        / 2.0;
    let step_count = (modelled_half_field_degrees / DISTORTION_CHECK_STEP_DEGREES).ceil() as i32;

    let mut previous_relative_radius = 0.0;
    for step in 1..=step_count {
        let field_angle_degrees = modelled_half_field_degrees * f64::from(step) / f64::from(step_count);
        let normalised_field_angle = field_angle_degrees / QUARTER_TURN_DEGREES;
        let factor = distortion.distortion_factor(normalised_field_angle);
        // Written with a negation so that a factor that is not a number is refused too.
        #[allow(clippy::nonminimal_bool, clippy::neg_cmp_op_on_partial_ord)]
        if !(factor >= MIN_DISTORTION_FACTOR && factor <= MAX_DISTORTION_FACTOR) {
            return Some(format!(
                "the distortion coefficients give a factor of {} at {field_angle_degrees:.1} degrees off axis, outside {} to {}.",
                format_general_6(factor),
                dotnet_text::format_double(MIN_DISTORTION_FACTOR),
                dotnet_text::format_double(MAX_DISTORTION_FACTOR)
            ));
        }

        let relative_radius = normalised_field_angle * factor;
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(relative_radius > previous_relative_radius) {
            return Some(format!(
                "the distortion coefficients make the image radius stop growing at {field_angle_degrees:.1} degrees off axis."
            ));
        }

        previous_relative_radius = relative_radius;
    }

    None
}

fn header_is_consistent(block: &[u8], notes: &mut Vec<String>) -> bool {
    let used_length = i64::from(read_u32(block, USED_LENGTH_OFFSET));
    let design_section_offset = i64::from(read_u32(block, DESIGN_SECTION_OFFSET_OFFSET));
    let design_section_length = i64::from(read_u32(block, DESIGN_SECTION_LENGTH_OFFSET));
    let unit_section_length = i64::from(read_u32(block, UNIT_SECTION_LENGTH_OFFSET));

    // The three parts must add up to the stated total, and there must be something.
    let lengths_add_up =
        used_length != 0 && used_length == design_section_offset + design_section_length + unit_section_length;
    if !lengths_add_up || used_length > block.len() as i64 {
        notes.push(format!(
            "The lens data block header is inconsistent (used {used_length}, sections at {design_section_offset} with lengths {design_section_length} and {unit_section_length}, block of {} bytes).",
            block.len()
        ));
        return false;
    }

    // The field offsets in this file are absolute, so the sections must sit where we expect them.
    let sections_where_expected = design_section_offset == EXPECTED_DESIGN_SECTION_OFFSET
        && design_section_offset + design_section_length == EXPECTED_UNIT_SECTION_OFFSET
        && design_section_offset + design_section_length >= DESIGN_FIELDS_END_OFFSET as i64
        && used_length >= UNIT_FIELDS_END_OFFSET as i64;
    if !sections_where_expected {
        notes.push(format!(
            "The lens data block uses an unknown layout (design section at {design_section_offset}, length {design_section_length}; per-unit section length {unit_section_length})."
        ));
        return false;
    }

    true
}

fn read_u16(block: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes([block[offset], block[offset + 1]])
}

fn read_i32(block: &[u8], offset: usize) -> i32 {
    read_u32(block, offset) as i32
}

fn read_u32(block: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes([block[offset], block[offset + 1], block[offset + 2], block[offset + 3]])
}

/// `value.ToString("G6", CultureInfo.InvariantCulture)`: six significant digits without trailing
/// zeros, as plain digits while the decimal exponent is from -4 to 5 and as `d.dddddE+XX`
/// otherwise (as .NET writes 0.0001 but 1E-05).
fn format_general_6(value: f64) -> String {
    const PRECISION: i32 = 6;
    if value.is_nan() {
        return "NaN".to_string();
    }

    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }

    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.to_string();
    }

    let sign = if value < 0.0 { "-" } else { "" };
    let scientific = format!("{:.*e}", (PRECISION - 1) as usize, value.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("`{:e}` always writes an exponent");
    let exponent: i32 = exponent.parse().expect("`{:e}` writes a decimal exponent");
    let digits: String = mantissa.chars().filter(|character| *character != '.').collect();
    let digits = digits.trim_end_matches('0');

    if !(-4..PRECISION).contains(&exponent) {
        let mut text = format!("{sign}{}", &digits[..1]);
        if digits.len() > 1 {
            text.push('.');
            text.push_str(&digits[1..]);
        }

        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        text.push_str(&format!("E{exponent_sign}{:02}", exponent.abs()));
        return text;
    }

    let mut text = sign.to_string();
    if exponent < 0 {
        text.push_str("0.");
        text.extend(std::iter::repeat_n('0', (-exponent - 1) as usize));
        text.push_str(digits);
    } else {
        let whole = (exponent + 1) as usize;
        if digits.len() <= whole {
            text.push_str(digits);
            text.extend(std::iter::repeat_n('0', whole - digits.len()));
        } else {
            text.push_str(&digits[..whole]);
            text.push('.');
            text.push_str(&digits[whole..]);
        }
    }

    text
}

#[cfg(test)]
mod tests {
    use super::format_general_6;

    /// NOT ported from the C#: the "G6" text of a few values. The expected texts were produced
    /// by .NET 10 (`value.ToString("G6", CultureInfo.InvariantCulture)`).
    #[test]
    fn general_format_has_six_significant_digits() {
        for (value, expected) in [
            (2.5e30, "2.5E+30"),
            (999_999.5, "1E+06"),
            (0.999_999_51, "1"),
            (-1e32, "-1E+32"),
            (0.123_456_5, "0.123456"),
            (1.000_000_5e31, "1E+31"),
            (2.000_001_5, "2"),
            (100_000.0, "100000"),
            (0.2, "0.2"),
            (1.0, "1"),
            (-0.336617, "-0.336617"),
            (1.234_567_89, "1.23457"),
            (123_456.7, "123457"),
            (1_234_567.0, "1.23457E+06"),
            (0.000_012_345_678, "1.23457E-05"),
            (0.000_123_456_78, "0.000123457"),
            (1e34, "1E+34"),
            (f64::NAN, "NaN"),
        ] {
            assert_eq!(expected, format_general_6(value), "{value}");
        }
    }
}
