//! Port of src/DoubleFish.Cli/Commands/ConversionOptions.cs.
//!
//! The options that describe *how the picture is converted* (lens, circles, rotations, output
//! size, colour). "convert" and "preview" share them, which is what lets a preview show exactly
//! what a conversion will do.

use doublefish_core::api::{
    CalibrationSource, ConversionSettings, EyeCalibration, FactoryLensModel, LensPreset, MediaInfo, ProjectionMode,
    Rotation,
};
use doublefish_core::calibration::{calibrated_settings, clip_calibration};
use doublefish_core::corrections::{
    automatic_parallax, automatic_stabilization, parallax_sidecar, StabilizationDetectionMode, StabilizationStrength,
};
use doublefish_core::ffmpeg::preview_renderer;
use doublefish_core::lenses::{circle_detector, lens_presets};
use doublefish_core::{CancellationToken, TimeSpan};

use crate::command_line::{value_parsers, CanBeItsValue, ParsedArguments};
use crate::commands::{describe, global_options, raw_options};
use crate::console;
use crate::core_access;
use crate::{CliError, Result};

pub const LENS: &str = "--lens";
pub const FOV: &str = "--fov";
pub const EYE_SIZE: &str = "--eye-size";
pub const NO_SWAP: &str = "--no-swap";
pub const SWAP: &str = "--swap";
pub const HORIZON: &str = "--horizon";
pub const LEFT_OFFSET: &str = "--left-offset";
pub const RIGHT_OFFSET: &str = "--right-offset";
pub const AUTO_CIRCLES: &str = "--auto-circles";
pub const AUTO_CENTERS: &str = "--auto-centers";
pub const CIRCLES_TIME: &str = "--circles-time";
pub const LEFT_CIRCLE: &str = "--left-circle";
pub const RIGHT_CIRCLE: &str = "--right-circle";
pub const COLOR: &str = "--color";
pub const CALIBRATION: &str = "--calibration";
pub const PROJECTION: &str = "--projection";
pub const MASK: &str = "--mask";
pub const AUTO_HORIZON: &str = "--auto-horizon";
pub const AUTO_PARALLAX: &str = "--auto-parallax";
pub const STABILIZE: &str = "--stabilize";
pub const STABILIZATION_DETECTION: &str = "--stabilization-detection";
pub const LEFT_CENTER: &str = "--left-center";
pub const RIGHT_CENTER: &str = "--right-center";

/// Value of `--calibration`: the clip's own lens data, then the built-in lens design, then the preset.
const CALIBRATION_AUTO: &str = "auto";

/// Value of `--calibration`: the lens preset, whatever the clip carries.
const CALIBRATION_PRESET: &str = "preset";

const CALIBRATION_SIDECAR: &str = "sidecar";

/// The shared options that take a value.
pub const VALUE_OPTION_NAMES: [&str; 28] = [
    LENS,
    FOV,
    EYE_SIZE,
    HORIZON,
    LEFT_OFFSET,
    RIGHT_OFFSET,
    CIRCLES_TIME,
    LEFT_CIRCLE,
    RIGHT_CIRCLE,
    COLOR,
    CALIBRATION,
    PROJECTION,
    MASK,
    LEFT_CENTER,
    RIGHT_CENTER,
    STABILIZE,
    STABILIZATION_DETECTION,
    global_options::FFMPEG_DIRECTORY,
    global_options::RAW_TABLES,
    raw_options::VALUE_OPTION_NAMES[0],
    raw_options::VALUE_OPTION_NAMES[1],
    raw_options::VALUE_OPTION_NAMES[2],
    raw_options::VALUE_OPTION_NAMES[3],
    raw_options::VALUE_OPTION_NAMES[4],
    raw_options::VALUE_OPTION_NAMES[5],
    raw_options::VALUE_OPTION_NAMES[6],
    raw_options::VALUE_OPTION_NAMES[7],
    raw_options::VALUE_OPTION_NAMES[8],
];

/// The shared options whose value may be left out (see [`ParsedArguments::parse`]):
/// `--auto-horizon` alone levels tilt and roll, `--auto-horizon roll` only the roll.
pub const OPTIONAL_VALUE_OPTIONS: [(&str, CanBeItsValue); 1] = [(AUTO_HORIZON, value_parsers::is_auto_horizon_axes)];

/// The shared options that take no value.
pub const FLAG_NAMES: [&str; 7] = [
    NO_SWAP,
    SWAP,
    AUTO_CIRCLES,
    AUTO_CENTERS,
    AUTO_PARALLAX,
    raw_options::FLAG_NAMES[0],
    raw_options::FLAG_NAMES[1],
];

/// Builds the conversion settings: the starting values for this clip (from its lens calibration
/// or from a lens preset, see [`create_starting_settings`]), then every option the user gave on
/// top.
///
/// - `arguments`: the parsed command line.
/// - `source`: the probed source clip.
/// - `default_circles_time`: where `--auto-circles` and `--auto-centers` look when
///   `--circles-time` is not given.
/// - `cancellation_token`: cancels circle detection.
///
/// # Errors
/// [`CliError::Usage`] when an option value is unreadable or the lens preset is unknown.
pub fn build_settings(
    arguments: &ParsedArguments,
    source: &MediaInfo,
    default_circles_time: TimeSpan,
    cancellation_token: &CancellationToken,
) -> Result<ConversionSettings> {
    let raw = raw_options::read(arguments, source)?;
    let mut settings = create_starting_settings(arguments, source, cancellation_token)?;
    if arguments.has_flag(AUTO_PARALLAX) {
        let lens =
            estimate_parallax_lens(source, settings.lens_model.as_ref(), default_circles_time, cancellation_token)?;
        settings = calibrated_settings::create(source, &lens, ProjectionMode::Fast)?;
    }

    if preview_renderer::is_cinema_raw(source) {
        settings.projection = ProjectionMode::Precise;
        settings.raw_development = raw;
    } else if source.is_r5c_dual_fisheye_mp4(settings.lens_model.as_ref()) {
        settings.projection = ProjectionMode::Precise;
    }

    let starting_eye_size_pixels = settings.output_eye_size_pixels;
    let size_of_the_circles_may_have_changed = arguments.has_flag(AUTO_CIRCLES)
        || arguments.get_value(LEFT_CIRCLE).is_some()
        || arguments.get_value(RIGHT_CIRCLE).is_some()
        || arguments.get_value(FOV).is_some();

    settings = apply_circles(arguments, source, settings, default_circles_time, cancellation_token)?;
    settings = apply_fov(arguments, settings)?;
    settings = apply_projection_and_mask(arguments, settings)?;
    settings = apply_rotations(arguments, source, settings)?;
    settings = apply_eye_order(arguments, settings)?;

    let requested_eye_size_pixels = arguments
        .get_value(EYE_SIZE)
        .map(|eye_size_text| value_parsers::parse_integer(EYE_SIZE, eye_size_text))
        .transpose()?;
    settings.output_eye_size_pixels = choose_output_eye_size_pixels(
        &settings,
        starting_eye_size_pixels,
        requested_eye_size_pixels,
        size_of_the_circles_may_have_changed,
    );

    if let Some(color_text) = arguments.get_value(COLOR) {
        settings.color = value_parsers::parse_color(COLOR, color_text)?;
    }

    if let Some(strength) = arguments.get_value(STABILIZE) {
        return apply_stabilization(arguments, source, settings, strength, cancellation_token);
    }

    if arguments.get_value(STABILIZATION_DETECTION).is_some() {
        return Err(CliError::usage(format!("{STABILIZATION_DETECTION} requires {STABILIZE}.")));
    }

    Ok(settings)
}

/// The settings of a RAW source preview (`preview --source` with RAW development options).
pub(crate) fn build_raw_source_settings(
    arguments: &ParsedArguments,
    source: &MediaInfo,
    time: TimeSpan,
    cancellation_token: &CancellationToken,
) -> Result<ConversionSettings> {
    let raw = raw_options::read(arguments, source)?;
    let mut settings = ConversionSettings::create_default(source, &lens_presets::all()[0]);
    let estimate_parallax = arguments.has_flag(AUTO_PARALLAX);
    let use_saved_parallax =
        arguments.get_value(CALIBRATION).is_some_and(|value| value.eq_ignore_ascii_case(CALIBRATION_SIDECAR));
    let corrects_optics =
        raw.as_ref().is_some_and(|raw| raw.correct_chromatic_aberration || raw.correct_peripheral_illumination);
    settings.raw_development = raw;
    if (estimate_parallax || use_saved_parallax) && corrects_optics {
        let calibration = create_starting_settings(arguments, source, cancellation_token)?;
        let lens = if estimate_parallax {
            Some(estimate_parallax_lens(source, calibration.lens_model.as_ref(), time, cancellation_token)?)
        } else {
            calibration.lens_model
        };
        settings.lens_model = lens;
    }

    Ok(settings)
}

fn estimate_parallax_lens(
    source: &MediaInfo,
    lens: Option<&FactoryLensModel>,
    time: TimeSpan,
    cancellation_token: &CancellationToken,
) -> Result<FactoryLensModel> {
    let Some(native_lens) = lens.filter(|lens| lens.source == CalibrationSource::ClipMetadata) else {
        return Err(CliError::usage(format!("{AUTO_PARALLAX} requires the source's stereo lens calibration.")));
    };

    console::error_write_line("Analyzing stereo alignment…");
    let Some(fit) = automatic_parallax::estimate_for(source, native_lens, time, cancellation_token)? else {
        return Err(CliError::usage(format!(
            "{AUTO_PARALLAX} could not find enough stereo matches for an alignment."
        )));
    };

    console::error_write_line(&match &fit.reference_quality {
        Some(quality) => format!(
            "Parallax: {} matches, {:.2} px at frame {}.",
            fit.matched_features,
            quality.reprojection_error_pixels,
            quality.source_frame + 1
        ),
        None => {
            format!("Parallax: {} matches, {:.2}° to {:.2}°.", fit.matched_features, fit.before_degrees, fit.after_degrees)
        }
    });
    Ok(fit.lens_model)
}

fn apply_stabilization(
    arguments: &ParsedArguments,
    source: &MediaInfo,
    mut settings: ConversionSettings,
    value: &str,
    cancellation_token: &CancellationToken,
) -> Result<ConversionSettings> {
    let strength = match value.to_lowercase().as_str() {
        "standard" => StabilizationStrength::Standard,
        "prioritize-stability" => StabilizationStrength::PrioritizeStability,
        _ => return Err(CliError::usage(format!("{STABILIZE} must be standard or prioritize-stability."))),
    };
    let detection = match arguments.get_value(STABILIZATION_DETECTION).map(str::to_lowercase).as_deref() {
        None | Some("speed") => StabilizationDetectionMode::PrioritizeSpeed,
        Some("accuracy") => StabilizationDetectionMode::PrioritizeAccuracy,
        Some(_) => return Err(CliError::usage(format!("{STABILIZATION_DETECTION} must be speed or accuracy."))),
    };
    if settings.projection == ProjectionMode::Fast && arguments.get_value(PROJECTION).is_some() {
        return Err(CliError::usage(format!("{STABILIZE} requires precise projection.")));
    }

    let mut lens = match &settings.lens_model {
        Some(lens) if automatic_stabilization::can_analyze(source, lens) => lens.clone(),
        _ => {
            return Err(CliError::usage(format!(
                "{STABILIZE} requires a supported calibrated movie longer than ten seconds."
            )))
        }
    };

    if source.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c)
        && source.is_r5c_dual_fisheye(Some(&lens))
        && !lens.has_reference_parallax_correction
        && !arguments.has_flag(AUTO_PARALLAX)
        && !arguments.has_flag(AUTO_CENTERS)
        && ![LEFT_CENTER, RIGHT_CENTER, LEFT_CIRCLE, RIGHT_CIRCLE, LEFT_OFFSET, RIGHT_OFFSET, FOV]
            .iter()
            .any(|option| arguments.get_value(option).is_some())
    {
        if let Some(saved) = parallax_sidecar::read_saved(&source.path, &lens, cancellation_token)? {
            lens = saved.lens_model;
            console::error_write_line("Using saved RAW parallax geometry for motion analysis.");
        }
    }

    let analysis_version = core_access::get_r5c_analysis_version(source, &lens)?;
    if analysis_version == core_access::LOCAL_R5C_ANALYSIS_VERSION {
        console::error_write_line("Using the locally installed stabilization table.");
    } else if analysis_version < 0 {
        console::error_write_line("Using the DoubleFish model for RAW stabilization analysis.");
    }

    console::error_write_line("Analyzing camera motion…");
    let mut progress = motion_analysis_progress();
    let (standard, stability) = automatic_stabilization::analyze_both_with_detection(
        source,
        &lens,
        detection,
        Some(&mut progress),
        cancellation_token,
    )?;
    let path = if strength == StabilizationStrength::Standard { standard } else { stability };
    let Some(path) = path else {
        return Err(CliError::usage(format!("{STABILIZE} could not track camera motion in the source.")));
    };

    console::error_write_line(&format!("Stabilization: {} analyzed frames.", path.frame_count()));
    settings.projection = ProjectionMode::Precise;
    settings.stabilization = Some(path);
    Ok(settings)
}

/// `MotionAnalysisProgress`: one line per ten percent of the motion analysis, none for 0 and 100.
fn motion_analysis_progress() -> impl FnMut(f64) {
    let mut reported_percent = 0;
    move |fraction: f64| {
        let percent = (fraction * 10.0) as i32 * 10;
        if percent <= reported_percent || percent >= 100 {
            return;
        }

        reported_percent = percent;
        console::error_write_line(&format!("Analyzing camera motion… {percent}%"));
    }
}

/// The output eye size of a conversion.
///
/// - `--eye-size` wins.
/// - Otherwise, in fast projection, the recommended size is worked out again when an option may
///   have changed a circle's radius or field of view, because it depends on them.
/// - In precise projection radius and field of view are ignored (the image scale is the lens
///   model's), so they must not change the file's resolution either: the size the calibration
///   proposed stands.
///
/// `settings` are the settings after all other options were applied, `starting_eye_size_pixels`
/// the size proposed by the calibration or the preset, `requested_eye_size_pixels` the value of
/// `--eye-size`, and `size_of_the_circles_may_have_changed` is true when a circle or
/// field-of-view option was given.
pub fn choose_output_eye_size_pixels(
    settings: &ConversionSettings,
    starting_eye_size_pixels: i32,
    requested_eye_size_pixels: Option<i32>,
    size_of_the_circles_may_have_changed: bool,
) -> i32 {
    if let Some(requested) = requested_eye_size_pixels {
        return requested;
    }

    let circle_size_decides_the_output_size =
        size_of_the_circles_may_have_changed && settings.projection != ProjectionMode::Precise;
    if circle_size_decides_the_output_size {
        ConversionSettings::recommend_output_eye_size_pixels(&settings.left_eye, &settings.right_eye)
    } else {
        starting_eye_size_pixels
    }
}

/// Refuses `--auto-circles` for settings that carry a lens calibration. There the radius belongs
/// to the factory field of view. A detected circle is the edge of the lit area, which is larger
/// (892 px against 813 px on the RF-S 3.9mm sample): taking it would magnify the fast projection
/// by about 10 % and be ignored by the precise one. Refused rather than applied silently.
///
/// # Errors
/// [`CliError::Usage`] when the settings carry a lens model.
pub fn refuse_detected_circle_size_with_lens_calibration(settings: &ConversionSettings) -> Result<()> {
    if settings.lens_model.is_none() {
        return Ok(());
    }

    Err(CliError::usage(format!(
        "{AUTO_CIRCLES} cannot be combined with the clip's lens calibration: the detected radius is the edge of the lit area, \
         not the radius that belongs to the calibrated field of view. Use {AUTO_CENTERS} to take only the detected centres, \
         or '{CALIBRATION} {CALIBRATION_PRESET}' to convert from the lens preset and the detected circles."
    )))
}

/// The settings before the user's edits, from the best source allowed by `--calibration`, and one
/// line on standard error that says which source it was (followed by the reader's notes, if any).
///
/// - `auto`: the clip's own lens data (this lens unit's factory measurements); failing that the
///   built-in design of the lens the clip names; failing that the lens preset.
/// - `preset`: the lens preset (`--lens`, or the first one).
/// - `sidecar`: the enabled parallax correction saved beside the clip.
///
/// Without `--calibration` the default is `auto`, except that naming a preset with `--lens` means
/// that preset is wanted.
///
/// This default is a change of behaviour for command lines written before the option existed:
/// without `--lens` they used the first preset and now use the clip's calibration when it has one.
/// The one old option that does not fit a calibration, `--auto-circles`, is refused with it (see
/// [`apply_circles`]).
fn create_starting_settings(
    arguments: &ParsedArguments,
    source: &MediaInfo,
    cancellation_token: &CancellationToken,
) -> Result<ConversionSettings> {
    let preset_id = arguments.get_value(LENS);
    let mode = match arguments.get_value(CALIBRATION) {
        Some(value) => value.to_lowercase(),
        None => (if preset_id.is_none() { CALIBRATION_AUTO } else { CALIBRATION_PRESET }).to_string(),
    };
    if !matches!(mode.as_str(), CALIBRATION_AUTO | CALIBRATION_PRESET | CALIBRATION_SIDECAR) {
        return Err(CliError::usage(format!(
            "{CALIBRATION}: '{mode}' is not {CALIBRATION_AUTO}, {CALIBRATION_PRESET} or {CALIBRATION_SIDECAR}."
        )));
    }

    let use_saved_parallax = mode == CALIBRATION_SIDECAR;
    if use_saved_parallax && arguments.has_flag(AUTO_PARALLAX) {
        return Err(CliError::usage(format!(
            "{CALIBRATION} {CALIBRATION_SIDECAR} cannot be combined with {AUTO_PARALLAX}."
        )));
    }

    let mut preset = find_preset(preset_id)?;
    if mode != CALIBRATION_PRESET {
        let calibration = clip_calibration::read(&source.path, source, cancellation_token)?;
        if use_saved_parallax {
            let saved = match calibration.model.as_ref().filter(|model| model.source == CalibrationSource::ClipMetadata) {
                Some(factory) => parallax_sidecar::read(&source.path, factory, cancellation_token)?,
                None => None,
            };
            let Some(saved) = saved else {
                return Err(CliError::usage(format!(
                    "{CALIBRATION} {CALIBRATION_SIDECAR} requires factory lens calibration and an enabled parallax correction saved beside the clip."
                )));
            };

            console::error_write_line("calibration:  saved parallax correction");
            write_notes(&calibration.notes);
            return Ok(calibrated_settings::create(source, &saved.lens_model, ProjectionMode::Precise)?);
        }

        if let Some(model) = &calibration.model {
            console::error_write_line(&format!("calibration:  {}", describe::calibration_source(&calibration)));
            write_notes(&calibration.notes);
            let projection = if model.is_single_fisheye { ProjectionMode::Precise } else { ProjectionMode::Fast };
            return Ok(calibrated_settings::create(source, model, projection)?);
        }

        if preset_id.is_none() {
            if let Some(suggested) = lens_presets::suggest_for(&calibration) {
                preset = suggested;
            }
        }

        console::error_write_line(&format!(
            "calibration:  lens preset {} (the clip carries no usable lens calibration)",
            preset.id
        ));
        write_notes(&calibration.notes);
    } else {
        console::error_write_line(&format!("calibration:  lens preset {}", preset.id));
    }

    Ok(ConversionSettings::create_default(source, preset))
}

fn write_notes(notes: &[String]) {
    for note in notes {
        console::error_write_line(&format!("  note: {note}"));
    }
}

/// The preset with the given id, or the default preset (the first one) when no id is given.
///
/// # Errors
/// [`CliError::Usage`] when no preset has that id.
pub fn find_preset(preset_id: Option<&str>) -> Result<&'static LensPreset> {
    let Some(preset_id) = preset_id else {
        return Ok(&lens_presets::all()[0]);
    };

    lens_presets::find_by_id(preset_id).ok_or_else(|| {
        CliError::usage(format!("{LENS}: there is no lens preset '{preset_id}'. Run 'doublefish presets' for the list."))
    })
}

fn apply_circles(
    arguments: &ParsedArguments,
    source: &MediaInfo,
    mut settings: ConversionSettings,
    default_circles_time: TimeSpan,
    cancellation_token: &CancellationToken,
) -> Result<ConversionSettings> {
    let use_detected_circles = arguments.has_flag(AUTO_CIRCLES);
    let use_detected_centers_only = arguments.has_flag(AUTO_CENTERS);
    if use_detected_circles && use_detected_centers_only {
        return Err(CliError::usage(format!("{AUTO_CIRCLES} and {AUTO_CENTERS} cannot be used together.")));
    }

    let has_lens_calibration = settings.lens_model.is_some();
    if use_detected_circles {
        refuse_detected_circle_size_with_lens_calibration(&settings)?;
    }

    if use_detected_circles || use_detected_centers_only {
        let circles_time = match arguments.get_value(CIRCLES_TIME) {
            Some(time_text) => value_parsers::parse_time(CIRCLES_TIME, time_text)?,
            None => default_circles_time,
        };
        if settings.is_single_fisheye {
            let circle = circle_detector::detect_single(&source.path, circles_time, cancellation_token)?;
            console::error_write_line(&format!(
                "Detected circle: centre {:.2},{:.2} radius {:.2} px",
                circle.center_x_pixels, circle.center_y_pixels, circle.radius_pixels
            ));
            if use_detected_centers_only {
                settings.left_eye.center_x_pixels = circle.center_x_pixels;
                settings.left_eye.center_y_pixels = circle.center_y_pixels;
            } else {
                settings.left_eye = settings.left_eye.with_circle(&circle);
            }
        } else {
            let found = circle_detector::detect(&source.path, circles_time, cancellation_token)?;
            console::error_write_line(&format!("Detected circles: {}", describe::circles(&found)));

            // The lit edge need not be the same as the lens's nominal field of view.
            settings =
                if use_detected_centers_only { settings.with_circle_centers(&found) } else { settings.with_circles(&found) };
        }

        if has_lens_calibration {
            console::error_write_line(
                "  note: the detected centres replace the optical centres of the lens calibration (the factory-measured ones are normally better).",
            );
        }
    }

    // Circles typed by hand win over detected ones.
    if let Some(left_text) = arguments.get_value(LEFT_CIRCLE) {
        settings.left_eye = settings.left_eye.with_circle(&value_parsers::parse_circle(LEFT_CIRCLE, left_text)?);
    }

    if let Some(right_text) = arguments.get_value(RIGHT_CIRCLE) {
        settings.right_eye = settings.right_eye.with_circle(&value_parsers::parse_circle(RIGHT_CIRCLE, right_text)?);
    }

    // A centre alone keeps the radius, which matters with a lens calibration: there the radius
    // belongs to the lens model.
    if let Some(left_center_text) = arguments.get_value(LEFT_CENTER) {
        let (x, y) = value_parsers::parse_center(LEFT_CENTER, left_center_text)?;
        settings.left_eye.center_x_pixels = x;
        settings.left_eye.center_y_pixels = y;
    }

    if let Some(right_center_text) = arguments.get_value(RIGHT_CENTER) {
        let (x, y) = value_parsers::parse_center(RIGHT_CENTER, right_center_text)?;
        settings.right_eye.center_x_pixels = x;
        settings.right_eye.center_y_pixels = y;
    }

    Ok(settings)
}

fn apply_fov(arguments: &ParsedArguments, mut settings: ConversionSettings) -> Result<ConversionSettings> {
    let Some(fov_text) = arguments.get_value(FOV) else {
        return Ok(settings);
    };

    let fov_degrees = value_parsers::parse_number(FOV, fov_text)?;
    settings.left_eye.fov_degrees = fov_degrees;
    settings.right_eye.fov_degrees = fov_degrees;
    Ok(settings)
}

fn apply_rotations(
    arguments: &ParsedArguments,
    source: &MediaInfo,
    mut settings: ConversionSettings,
) -> Result<ConversionSettings> {
    let horizon_text = arguments.get_value(HORIZON);
    let auto_horizon_text = arguments.get_value(AUTO_HORIZON);
    if horizon_text.is_some() && auto_horizon_text.is_some() {
        return Err(CliError::usage(format!(
            "{HORIZON} and {AUTO_HORIZON} cannot be used together: both set the horizon."
        )));
    }

    if let Some(horizon_text) = horizon_text {
        settings.horizon = value_parsers::parse_rotation(HORIZON, horizon_text)?;
    }

    if let Some(auto_horizon_text) = auto_horizon_text {
        let (level_tilt, level_roll) = value_parsers::parse_auto_horizon_axes(AUTO_HORIZON, auto_horizon_text)?;
        if settings.lens_model.as_ref().and_then(|lens| lens.get_auto_horizon(level_tilt, level_roll)).is_none()
            && !core_access::can_apply_recorded_orientation(&settings, source)
        {
            console::error_write_line(&format!(
                "warning: {AUTO_HORIZON}: this clip has no supported recorded camera attitude; the horizon is left as it is."
            ));
        }

        settings = settings.with_auto_horizon_for(source, level_tilt, level_roll);
    } else if core_access::can_apply_recorded_orientation(&settings, source) {
        let manual = settings.horizon;
        settings = settings.with_recorded_horizon(Some(source), &manual, false, false, None);
    }

    if let Some(left_text) = arguments.get_value(LEFT_OFFSET) {
        settings.left_eye = with_offset(settings.left_eye, &value_parsers::parse_rotation(LEFT_OFFSET, left_text)?);
    }

    if let Some(right_text) = arguments.get_value(RIGHT_OFFSET) {
        settings.right_eye = with_offset(settings.right_eye, &value_parsers::parse_rotation(RIGHT_OFFSET, right_text)?);
    }

    Ok(settings)
}

fn apply_projection_and_mask(arguments: &ParsedArguments, mut settings: ConversionSettings) -> Result<ConversionSettings> {
    if let Some(projection_text) = arguments.get_value(PROJECTION) {
        settings.projection = value_parsers::parse_projection(PROJECTION, projection_text)?;
    }

    if let Some(mask_text) = arguments.get_value(MASK) {
        settings.lens_mask = value_parsers::parse_lens_mask(MASK, mask_text)?;
    }

    Ok(settings)
}

fn with_offset(mut eye: EyeCalibration, offset: &Rotation) -> EyeCalibration {
    eye.yaw_degrees = offset.yaw_degrees;
    eye.pitch_degrees = offset.pitch_degrees;
    eye.roll_degrees = offset.roll_degrees;
    eye
}

fn apply_eye_order(arguments: &ParsedArguments, mut settings: ConversionSettings) -> Result<ConversionSettings> {
    let no_swap = arguments.has_flag(NO_SWAP);
    let swap = arguments.has_flag(SWAP);
    if no_swap && swap {
        return Err(CliError::usage(format!("{NO_SWAP} and {SWAP} cannot be used together.")));
    }

    if no_swap {
        settings.swap_eyes = false;
    } else if swap {
        settings.swap_eyes = true;
    }

    Ok(settings)
}
