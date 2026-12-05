//! Port of src/DoubleFish.Core/Calibration/FactoryLensDefaults.cs.
//!
//! Built-in design values for the dual lenses this program knows, used when a clip names its lens
//! but carries no usable lens data block. Public entry point: it lives in the Calibration folder
//! with its implementation, but in the `Api` namespace in the C#.
//!
//! These numbers describe the optical **design** of each lens type: where the two image circles
//! are meant to fall on the sensor, how large they are, and how the lens bends rays compared with
//! an ideal fisheye. They are the same for every unit. What they cannot contain is the factory
//! measurement of an individual unit (optical centre offsets of up to tens of pixels, per-eye
//! rotation, magnification), so a model made from them has [`CalibrationSource::LensDefault`] and
//! is less exact than one read from the clip.

use std::sync::OnceLock;

use super::lens_data_block::LensDataBlock;
use super::{factory_lens_model_builder, lens_data_block_parser, Result};
use crate::api::{self, CalibrationSource, DistortionCoefficients, FactoryLensDesign, FactoryLensModel};
use crate::support::dotnet_text;

const NANOMETRES_PER_MILLIMETRE: f64 = 1_000_000.0;
const MILLIDEGREES_PER_DEGREE: f64 = 1_000.0;

/// A length in a caller-made design must not exceed this (1000 mm), so that it fits the
/// whole-nanometre storage unit; the plausibility checks that follow are much tighter.
const LARGEST_DESIGN_LENGTH_MILLIMETRES: f64 = 1_000.0;

/// An angle in a caller-made design must not exceed this (a full turn) to fit the whole-millidegree unit.
const LARGEST_DESIGN_ANGLE_DEGREES: f64 = 360.0;

/// RF 5.2mm F2.8 L Dual Fisheye (full-frame, about 190 degrees per eye). Design values of the
/// lens: circle centres 9.25 mm either side of the sensor middle, 17.060578 mm image circle at
/// 190 degrees, 60 mm baseline. The sensor width is that of a full-frame body recording across
/// its whole width.
pub fn rf_52mm_dual_fisheye() -> &'static FactoryLensDesign {
    &all()[0]
}

/// RF-S 3.9mm F3.5 STM Dual Fisheye (APS-C, 140 degrees per eye in the lens data; advertised as
/// 144). Design values of the lens: circle centres 5.9 mm either side of the sensor middle,
/// 9.43108 mm image circle at 140 degrees, 60 mm baseline. The sensor width is the one recorded
/// by an EOS R50 V in 3840 x 2160.
pub fn rf_s_39mm_dual_fisheye() -> &'static FactoryLensDesign {
    &all()[1]
}

/// RF-S 7.8mm F4 STM Dual (APS-C, 63 degrees per eye; a narrow-angle stereo lens, not a fisheye,
/// although the same lens model describes it). Design values of the lens: circle centres 5.9 mm
/// either side of the sensor middle, 9.437626 mm image circle at 63 degrees, 11.8 mm baseline.
/// Its field is far too narrow for a VR180 picture; the entry exists so that such clips are
/// recognised and projected correctly.
pub fn rf_s_78mm_dual() -> &'static FactoryLensDesign {
    &all()[2]
}

/// All built-in lens designs. The list is read-only (a shared slice: the caller cannot change it).
pub fn all() -> &'static [FactoryLensDesign] {
    static ALL: OnceLock<[FactoryLensDesign; 3]> = OnceLock::new();
    ALL.get_or_init(|| {
        let coefficients = |values: [f64; DistortionCoefficients::COEFFICIENT_COUNT]| {
            DistortionCoefficients::new(&values).expect("six finite coefficients")
        };
        [
            FactoryLensDesign {
                lens_name: "RF5.2mm F2.8 L DUAL FISHEYE".to_string(),
                circle_center_offset_millimetres: 9.25,
                image_circle_diameter_millimetres: 17.060578,
                fov_degrees: 190.0,
                distortion_percent_coefficients: coefficients([0.38027, -6.8598, 22.823669, -46.43227, 49.545078, -19.376539]),
                baseline_millimetres: 60.0,
                typical_sensor_width_millimetres: 36.0,
            },
            FactoryLensDesign {
                lens_name: "RF-S3.9mm F3.5 STM DUAL FISHEYE".to_string(),
                circle_center_offset_millimetres: 5.9,
                image_circle_diameter_millimetres: 9.43108,
                fov_degrees: 140.0,
                distortion_percent_coefficients: coefficients([
                    0.00296814817580844,
                    -6.54859723316869,
                    0.381182768361256,
                    2.28188015883128,
                    1.58522510416248,
                    -0.586418333695244,
                ]),
                baseline_millimetres: 60.0,
                typical_sensor_width_millimetres: 22.32,
            },
            FactoryLensDesign {
                lens_name: "RF-S7.8mm F4 STM DUAL".to_string(),
                circle_center_offset_millimetres: 5.9,
                image_circle_diameter_millimetres: 9.437626,
                fov_degrees: 63.0,
                distortion_percent_coefficients: coefficients([
                    -0.0026408452544461,
                    66.826126697907,
                    -11.8639375242484,
                    280.267871832345,
                    -682.996796840343,
                    1593.91463216868,
                ]),
                baseline_millimetres: 11.8,
                typical_sensor_width_millimetres: 22.32,
            },
        ]
    })
}

/// Finds the design for a lens name as cameras write it. The comparison ignores case, spaces and
/// hyphens and looks only at the part that identifies the lens ("RF5.2mm", "RF-S3.9mm",
/// "RF-S7.8mm" together with the word "DUAL"), so small differences in how the name is written do
/// not matter.
///
/// `lens_name` is the lens name from the clip; it may be `None` or empty. Returns the design (one
/// of the entries of [`all`]), or `None` when the name is not one of the known dual lenses.
pub fn find_by_lens_name(lens_name: Option<&str>) -> Option<&'static FactoryLensDesign> {
    let lens_name = lens_name.filter(|name| !dotnet_text::is_null_or_white_space(Some(name)))?;

    let wanted = simplify_name(lens_name);
    if !wanted.contains("DUAL") {
        return None;
    }

    all().iter().find(|design| wanted.starts_with(&focal_length_part(design)))
}

/// Makes a [`FactoryLensModel`] from design values for a given frame and recorded sensor area.
/// Both eyes get the design centre, no rotation and magnification 1; the source is
/// [`CalibrationSource::LensDefault`].
///
/// * `design`: the lens design.
/// * `frame_width_pixels`, `frame_height_pixels`: size of the source frame.
/// * `sensor_width_millimetres`: width of the sensor area the frame covers. Pass `None` to assume
///   `FactoryLensDesign::typical_sensor_width_millimetres`.
/// * `sensor_height_millimetres`: height of that sensor area. Pass `None` to assume square pixels
///   (width times frame height / frame width).
///
/// Fails with `ArgumentOutOfRange` when the frame or the sensor area does not have a positive,
/// finite size, and with `Argument` when the design is not a plausible dual lens (a design you
/// built yourself: the built-in ones always pass). It must satisfy the same checks as lens data
/// read from a clip: field of view between 20 and 300 degrees, a positive image circle diameter,
/// centre offset and baseline of sensible size, and distortion coefficients that give a radius
/// growing with the angle. The message names the value at fault.
pub fn create_model(
    design: &FactoryLensDesign,
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    sensor_width_millimetres: Option<f64>,
    sensor_height_millimetres: Option<f64>,
) -> Result<FactoryLensModel> {
    api::Error::throw_if_less_than(frame_width_pixels, 1, "frameWidthPixels")?;
    api::Error::throw_if_less_than(frame_height_pixels, 1, "frameHeightPixels")?;

    let width_millimetres = sensor_width_millimetres.unwrap_or(design.typical_sensor_width_millimetres);
    let height_millimetres = sensor_height_millimetres
        .unwrap_or_else(|| width_millimetres * f64::from(frame_height_pixels) / f64::from(frame_width_pixels));
    // The C# test is `!(width > 0.0) || !double.IsFinite(width) || ...`.
    let is_positive_and_finite = |value: f64| value > 0.0 && value.is_finite();
    if !is_positive_and_finite(width_millimetres) || !is_positive_and_finite(height_millimetres) {
        return Err(api::Error::ArgumentOutOfRange {
            message: "The sensor area must have a positive, finite size.".to_string(),
            parameter_name: "sensorWidthMillimetres",
        }
        .into());
    }

    let block = to_validated_lens_data_block(design)?;
    factory_lens_model_builder::build(
        &block,
        &design.lens_name,
        width_millimetres * NANOMETRES_PER_MILLIMETRE,
        height_millimetres * NANOMETRES_PER_MILLIMETRE,
        frame_width_pixels,
        frame_height_pixels,
        CalibrationSource::LensDefault,
        None,
        None,
    )
}

/// Converts a design that may come from outside this module (the struct is public) and refuses
/// it with a readable message unless it passes the checks that lens data from a clip must pass.
///
/// Fails with `Argument` when the design is not a plausible dual lens. (The C# also refuses a
/// design without distortion coefficients; in Rust the field always holds six finite values.)
fn to_validated_lens_data_block(design: &FactoryLensDesign) -> Result<LensDataBlock> {
    // First the raw numbers: they must be finite and small enough for the
    // whole-nanometre and whole-millidegree units used from here on.
    let magnitudes = [
        ("CircleCenterOffsetMillimetres", design.circle_center_offset_millimetres, LARGEST_DESIGN_LENGTH_MILLIMETRES),
        ("ImageCircleDiameterMillimetres", design.image_circle_diameter_millimetres, LARGEST_DESIGN_LENGTH_MILLIMETRES),
        ("BaselineMillimetres", design.baseline_millimetres, LARGEST_DESIGN_LENGTH_MILLIMETRES),
        ("FovDegrees", design.fov_degrees, LARGEST_DESIGN_ANGLE_DEGREES),
    ];
    for (name, value, limit) in magnitudes {
        if !value.is_finite() || value.abs() > limit {
            return Err(api::Error::argument(
                format!(
                    "The lens design is not usable: {name} is {}, which is not a finite value of at most {}.",
                    dotnet_text::format_double(value),
                    dotnet_text::format_double(limit)
                ),
                "design",
            )
            .into());
        }
    }

    if dotnet_text::is_null_or_white_space(Some(&design.lens_name)) {
        return Err(api::Error::argument(
            "The lens design is not usable: it needs a lens name and distortion coefficients.",
            "design",
        )
        .into());
    }

    let block = to_lens_data_block(design);
    if let Some(problem) = lens_data_block_parser::find_problem(&block) {
        return Err(api::Error::argument(format!("The lens design is not usable: {problem}"), "design").into());
    }

    Ok(block)
}

/// The design in the camera's storage units, with all per-unit values neutral. For the built-in
/// designs, and for designs already checked by [`to_validated_lens_data_block`].
///
/// # Panics
/// For other designs whose values do not fit the 32-bit storage units (the C# conversion is
/// `checked` and throws `OverflowException`).
pub(crate) fn to_lens_data_block(design: &FactoryLensDesign) -> LensDataBlock {
    let center_offset_nanometres = to_whole_units(design.circle_center_offset_millimetres * NANOMETRES_PER_MILLIMETRE);
    LensDataBlock {
        left_circle_center_x_nanometres: center_offset_nanometres,
        left_circle_center_y_nanometres: 0,
        right_circle_center_x_nanometres: -center_offset_nanometres,
        right_circle_center_y_nanometres: 0,
        image_circle_diameter_nanometres: to_whole_units(design.image_circle_diameter_millimetres * NANOMETRES_PER_MILLIMETRE),
        fov_millidegrees: to_whole_units(design.fov_degrees * MILLIDEGREES_PER_DEGREE),
        baseline_nanometres: to_whole_units(design.baseline_millimetres * NANOMETRES_PER_MILLIMETRE),
        distortion_percent_coefficients: design.distortion_percent_coefficients.as_slice().to_vec(),
        ..LensDataBlock::default()
    }
}

/// `checked((int)Math.Round(value, MidpointRounding.AwayFromZero))`.
fn to_whole_units(value: f64) -> i32 {
    let rounded = value.round();
    // Every whole number strictly between -2^31 - 1 and 2^31 converts; anything else (and
    // not-a-number) is an overflow in the C#.
    assert!(rounded > -2_147_483_649.0 && rounded < 2_147_483_648.0, "Arithmetic operation resulted in an overflow.");
    rounded as i32
}

/// Upper case without spaces, hyphens or underscores: "RF-S3.9mm F3.5" becomes "RFS3.9MMF3.5".
fn simplify_name(name: &str) -> String {
    name.chars().filter(|character| !matches!(character, ' ' | '-' | '_')).map(to_upper_invariant).collect()
}

/// `char.ToUpperInvariant` on one UTF-16 unit: the one-to-one upper-case letter. A character whose
/// upper case is several characters (such as the German sharp s), or that lies outside the basic
/// plane (a surrogate pair in .NET), stays as it is.
fn to_upper_invariant(character: char) -> char {
    if u32::from(character) > 0xFFFF {
        return character;
    }

    let mut upper = character.to_uppercase();
    match (upper.next(), upper.next()) {
        (Some(single), None) => single,
        _ => character,
    }
}

/// The start of a design's simplified name up to and including "MM": "RFS3.9MM".
fn focal_length_part(design: &FactoryLensDesign) -> String {
    const UNIT: &str = "MM";
    let simplified = simplify_name(&design.lens_name);
    match simplified.find(UNIT) {
        Some(unit_position) => simplified[..unit_position + UNIT.len()].to_string(),
        None => simplified,
    }
}
