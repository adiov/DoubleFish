//! Port of src/DoubleFish.Cli/Commands/Describe.cs.
//!
//! Formats engine values for printing. Everything uses the invariant culture (decimal point), so
//! the output can be pasted back into an option and parsed by scripts.

use doublefish_core::api::{
    CalibrationSource, ClipCalibrationResult, ColorTransform, ColorTransformKind, ConversionSettings, EyeCalibration,
    EyeCircle, EyeCircles, FactoryEyeModel, FactoryLensModel, LensMaskMode, MediaInfo, ProjectionMode, TheaterCrop,
    VideoOutputLayout,
};
use doublefish_core::calibration::camera_attitude;
use doublefish_core::support::dotnet_text;
use doublefish_core::TimeSpan;


/// Formats a number with up to `decimals` decimals, decimal point.
/// (`Math.Round(value, decimals).ToString("0.##", CultureInfo.InvariantCulture)`.)
pub fn number(value: f64, decimals: usize) -> String {
    dotnet_text::format_double_custom(math_round(value, decimals), decimals)
}

/// `Describe.Number(value)` with the C# default of two decimals.
pub fn number2(value: f64) -> String {
    number(value, 2)
}

/// `Math.Round(double value, int digits)`: scale by the power of ten, round halves to even, scale
/// back; a value of 1e16 or more is already whole and stays as it is.
fn math_round(value: f64, digits: usize) -> f64 {
    const ROUND_POWER_10: [f64; 16] =
        [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15];

    if value.abs() < 1e16 {
        let power10 = ROUND_POWER_10[digits];
        return (value * power10).round_ties_even() / power10;
    }

    value
}

/// "x,y,r" of one circle, in the form `--left-circle` accepts.
pub fn circle(circle: &EyeCircle) -> String {
    format!("{},{},{}", number2(circle.center_x_pixels), number2(circle.center_y_pixels), number2(circle.radius_pixels))
}

/// Both circles on one line.
pub fn circles(circles: &EyeCircles) -> String {
    format!(
        "left {}  right {}  (centreX,centreY,radius in source pixels)",
        circle(&circles.left),
        circle(&circles.right)
    )
}

/// A time as h:mm:ss.fff (`time.ToString(@"h\:mm\:ss\.fff", CultureInfo.InvariantCulture)`).
pub fn time(time: TimeSpan) -> String {
    let (hours, minutes, seconds, milliseconds) = time_parts(time);
    format!("{hours}:{minutes:02}:{seconds:02}.{milliseconds:03}")
}

/// A time as h:mm:ss (`time.ToString(@"h\:mm\:ss", CultureInfo.InvariantCulture)`).
pub fn time_without_fraction(time: TimeSpan) -> String {
    let (hours, minutes, seconds, _) = time_parts(time);
    format!("{hours}:{minutes:02}:{seconds:02}")
}

/// The parts a custom `TimeSpan` format prints: the hours within the day (whole days are not
/// shown), minutes, seconds and the milliseconds cut off, all of the absolute value (a custom
/// format prints no sign).
fn time_parts(time: TimeSpan) -> (u64, u64, u64, u64) {
    const TICKS_PER_MILLISECOND: u64 = 10_000;

    let ticks = time.ticks().unsigned_abs();
    let total_milliseconds = ticks / TICKS_PER_MILLISECOND;
    let total_seconds = total_milliseconds / 1000;
    ((total_seconds / 3600) % 24, (total_seconds / 60) % 60, total_seconds % 60, total_milliseconds % 1000)
}

/// A colour tag, or "untagged" when the file does not say.
pub fn tag(tag: Option<&str>) -> &str {
    tag.unwrap_or("untagged")
}

/// The clip's start timecode with its way of counting, or "none". Example:
/// "00:48:50;01 (drop-frame)". A timecode whose frame number does not exist at the clip's frame
/// rate is shown with a remark, because an export then writes no timecode.
pub fn start_timecode(info: &MediaInfo) -> String {
    let Some(timecode) = &info.start_timecode else {
        return "none".to_string();
    };

    let flavour = if timecode.is_drop_frame() { "drop-frame" } else { "non-drop" };
    let remark = if timecode.can_count_at(info.frame_rate) {
        ""
    } else {
        "; not a valid timecode at this frame rate, exports will carry none"
    };
    format!("{timecode} ({flavour}{remark})")
}

/// `Describe.Settings(settings)` with the C# defaults: the 3D 180 layout, the 16:9 crop and the
/// dimensions of the layout.
pub fn settings_with_defaults(settings: &ConversionSettings) -> Vec<String> {
    self::settings(settings, VideoOutputLayout::Stereo180, TheaterCrop::Wide, None)
}

/// The settings a conversion or preview will use, one fact per line.
pub fn settings(
    settings: &ConversionSettings,
    layout: VideoOutputLayout,
    theater_crop: TheaterCrop,
    encoded_dimensions: Option<(i32, i32)>,
) -> Vec<String> {
    let mut lines = Vec::new();
    if settings.is_single_fisheye {
        lines.push(format!("source circle: {}", eye(&settings.left_eye)));
    } else {
        lines.push(format!("left circle:  {}", eye(&settings.left_eye)));
        lines.push(format!("right circle: {}", eye(&settings.right_eye)));
        let recorded_half_turn = settings.projection == ProjectionMode::Precise
            && !layout.is_theater()
            && settings.recorded_equirectangular_orientation.as_ref().is_some_and(|orientation| orientation.reflect_output);
        let order = if recorded_half_turn {
            "recorded 180° orientation"
        } else if settings.swap_eyes {
            "swapped"
        } else {
            "as recorded"
        };
        let viewer_eye = if settings.swap_eyes != recorded_half_turn { "right" } else { "left" };
        lines.push(format!("eye order:    {order} (the left half of the source is the viewer's {viewer_eye} eye)"));
    }

    lines.push(format!(
        "horizon:      yaw {}, pitch {}, roll {} degrees",
        number2(settings.horizon.yaw_degrees),
        number2(settings.horizon.pitch_degrees),
        number2(settings.horizon.roll_degrees)
    ));
    let (width, height) =
        encoded_dimensions.unwrap_or_else(|| layout.get_dimensions(settings.output_eye_size_pixels, theater_crop));
    lines.push(format!("output:       {width} x {height} ({} pixels wide per eye)", settings.output_eye_size_pixels));
    lines.push(format!(
        "projection:   {}",
        if settings.is_single_fisheye && layout.is_theater() {
            "rectilinear (estimated equidistant lens)"
        } else if settings.projection == ProjectionMode::Precise {
            "precise (own remap through the lens's factory model)"
        } else {
            "fast (FFmpeg, ideal fisheye)"
        }
    ));
    lines.push(format!("lens mask:    {}", lens_mask(settings.lens_mask)));
    lines.push(format!("colour:       {}", color(&settings.color)));
    lines
}

/// Where a calibration came from, with the lens and camera the clip names.
pub fn calibration_source(calibration: &ClipCalibrationResult) -> String {
    let source = match calibration.source {
        CalibrationSource::ClipMetadata => "clip metadata (this lens unit's factory measurements)",
        CalibrationSource::LensDefault => "built-in lens design (no per-unit measurements)",
        #[allow(unreachable_patterns)]
        _ => "none",
    };

    let lens = calibration.lens_name.as_deref().unwrap_or("unnamed lens");
    match &calibration.camera_model_name {
        Some(camera) => format!("{source}; {lens} on {camera}"),
        None => format!("{source}; {lens}"),
    }
}

/// The numbers of a lens model, one fact per line, for the probe command.
pub fn lens_model(model: &FactoryLensModel, source: Option<&MediaInfo>) -> Vec<String> {
    let mut lines = vec![
        format!("  field of view:  {} degrees", number2(model.fov_degrees)),
        format!(
            "  sensor area:    {} x {} mm on {} x {} pixels",
            number(model.sensor_width_millimetres, 4),
            number(model.sensor_height_millimetres, 4),
            model.frame_width_pixels,
            model.frame_height_pixels
        ),
    ];
    if model.is_single_fisheye {
        lines.push(format!("  source circle:  {}", eye_model(&model.left_eye, "full frame")));
    } else {
        const LEFT_HALF: &str = "left half of the frame";
        const RIGHT_HALF: &str = "right half of the frame";
        let left_is_right_half = model.left_eye_is_right_half_of_frame;
        lines.push(format!(
            "  left eye:       {}",
            eye_model(&model.left_eye, if left_is_right_half { RIGHT_HALF } else { LEFT_HALF })
        ));
        lines.push(format!(
            "  right eye:      {}",
            eye_model(&model.right_eye, if left_is_right_half { LEFT_HALF } else { RIGHT_HALF })
        ));
    }

    lines.push(match (model.camera_roll_degrees, model.camera_tilt_degrees) {
        (Some(roll), Some(tilt)) => format!(
            "  camera:         roll {}, tilt {} degrees when recording{}",
            number(roll, 1),
            number(tilt, 1),
            if model.camera_is_upside_down() { " (upside down)" } else { "" }
        ),
        _ => "  camera:         attitude not recorded".to_string(),
    });
    lines.push(match model.get_auto_horizon(true, true) {
        Some(horizon) => format!(
            "  auto horizon:   yaw {}, pitch {}, roll {} degrees (--auto-horizon)",
            number(horizon.yaw_degrees, 3),
            number(horizon.pitch_degrees, 3),
            number(horizon.roll_degrees, 3)
        ),
        None if camera_attitude::supports_inverted_r5c(source, Some(model)) => {
            "  auto horizon:   available for precise equirectangular projection (--auto-horizon)".to_string()
        }
        None => "  auto horizon:   not available".to_string(),
    });
    lines
}

fn eye_model(eye: &FactoryEyeModel, frame_region: &str) -> String {
    format!(
        "{frame_region}, centre {},{}, 90-degree radius {} px, magnification {} x {}, yaw {}, pitch {}, roll {}",
        number2(eye.center_x_pixels),
        number2(eye.center_y_pixels),
        number2(eye.radius_90_pixels),
        number(eye.magnify_horizontal, 5),
        number(eye.magnify_vertical, 5),
        number(eye.yaw_degrees, 3),
        number(eye.pitch_degrees, 3),
        number(eye.roll_degrees, 3)
    )
}

fn lens_mask(mode: LensMaskMode) -> &'static str {
    match mode {
        LensMaskMode::Automatic => "sharp edge at the lens's field of view",
        LensMaskMode::Off => "off",
        LensMaskMode::Feathered => "soft edge over the last 2 degrees of the field",
        LensMaskMode::HardEdge => "sharp edge with no neighbouring-lens fade",
    }
}

fn eye(eye: &EyeCalibration) -> String {
    format!(
        "centre {},{} radius {} px, {} degrees, offset yaw {}, pitch {}, roll {}",
        number2(eye.center_x_pixels),
        number2(eye.center_y_pixels),
        number2(eye.radius_pixels),
        number2(eye.fov_degrees),
        number(eye.yaw_degrees, 3),
        number(eye.pitch_degrees, 3),
        number(eye.roll_degrees, 3)
    )
}

fn color(color: &ColorTransform) -> String {
    match color.kind {
        ColorTransformKind::None => "unchanged".to_string(),
        // The name of the enumeration value, as `ToString()` gives it in the C#.
        ColorTransformKind::BuiltIn => format!("built-in {:?}", color.built_in),
        ColorTransformKind::CustomCubeLut => format!("LUT {}", color.custom_cube_lut_path.as_deref().unwrap_or("")),
    }
}
