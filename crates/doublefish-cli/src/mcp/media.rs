use std::path::Path;

use doublefish_core::api::MediaInfo;
use doublefish_core::calibration::clip_calibration;
use doublefish_core::ffmpeg::{media_probe, preview_renderer};
use doublefish_core::support::base64_encode;
use doublefish_core::{CancellationToken, TimeSpan};
use serde_json::{json, Map, Value};

use crate::command_line::ParsedArguments;
use crate::commands::conversion_options;
use crate::core_access;

const DEFAULT_WIDTH: i64 = 768;
const MIN_WIDTH: i64 = 4; // Two even-width eyes in the projected image.
const MAX_DIMENSION: i64 = 1280;

// Preview and export pass these same choices through the CLI settings builder.
const CONVERSION_OPTIONS: [(&str, &str, &[&str], &str); 2] = [
    ("projection", conversion_options::PROJECTION, &["fast", "precise"],
     "Projection method. Omit to use the normal DoubleFish choice for this clip."),
    ("calibration", conversion_options::CALIBRATION, &["auto", "preset", "sidecar"],
     "Auto uses the recorded lens data when available. Preset uses DoubleFish's default lens preset. Sidecar uses an enabled parallax correction saved beside the clip."),
];

pub(super) fn conversion_properties() -> Map<String, Value> {
    CONVERSION_OPTIONS
        .iter()
        .map(|(name, _, choices, description)| {
            ((*name).into(), json!({"type": "string", "enum": choices, "description": description}))
        })
        .collect()
}

pub(super) fn conversion_arguments(arguments: &Map<String, Value>) -> Result<Vec<String>, String> {
    let mut options = Vec::new();
    for (name, flag, choices, _) in CONVERSION_OPTIONS {
        if let Some(value) = arguments.get(name) {
            let value = value
                .as_str()
                .filter(|value| choices.contains(value))
                .ok_or_else(|| format!("{name} must be one of {}.", choices.join(", ")))?;
            options.push(format!("{flag}={value}"));
        }
    }
    Ok(options)
}

pub(super) fn tools() -> Vec<Value> {
    let path =
        json!({"type": "string", "description": "Absolute path to the source file on the machine running DoubleFish."});
    let mut preview = conversion_properties();
    preview.insert("input_path".into(), path.clone());
    preview.insert(
        "time_seconds".into(),
        json!({
            "type": "number", "minimum": 0, "default": 0, "description": "Position in seconds from the start of the clip."
        }),
    );
    preview.insert(
        "width".into(),
        json!({
            "type": "integer", "minimum": MIN_WIDTH, "maximum": MAX_DIMENSION, "default": DEFAULT_WIDTH,
            "description": "Maximum preview width in pixels. The image preserves its aspect ratio."
        }),
    );
    preview.insert("view".into(), json!({
        "type": "string", "enum": ["projected", "source"], "default": "projected",
        "description": "Projected shows the converted frame. Source shows the recorded frame for checking the lens circles."
    }));
    vec![
        json!({
            "name": "inspect_clip",
            "description": "Read a local clip's dimensions, timing, codec, color, audio and camera calibration. For MP4 or MOV, also inspect its recorded VR layout.",
            "inputSchema": {"type": "object", "properties": {"input_path": path}, "required": ["input_path"], "additionalProperties": false},
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        }),
        json!({
            "name": "preview_frame",
            "description": "Render one frame of a local clip and return an inline PNG. Projection and calibration options apply to the projected view.",
            "inputSchema": {"type": "object", "properties": preview, "required": ["input_path"], "additionalProperties": false},
            "annotations": {"readOnlyHint": true, "openWorldHint": false}
        }),
    ]
}

pub(super) fn existing_input(arguments: &Map<String, Value>) -> Result<&str, String> {
    let path = arguments
        .get("input_path")
        .and_then(Value::as_str)
        .filter(|path| Path::new(path).is_absolute())
        .ok_or("input_path must be an absolute file path.")?;
    if !Path::new(path).is_file() {
        return Err(format!("The input file was not found: {path}"));
    }
    Ok(path)
}

pub(super) fn data_result(data: Value) -> Value {
    json!({"content": [{"type": "text", "text": data.to_string()}], "structuredContent": data})
}

pub(super) fn call(name: &str, arguments: &Map<String, Value>, token: &CancellationToken) -> Result<Value, String> {
    let path = existing_input(arguments)?;
    match name {
        "inspect_clip" => inspect_clip(path, token),
        "preview_frame" => preview_frame(path, arguments, token),
        _ => Err(format!("Unknown media tool '{name}'.")),
    }
}

fn inspect_clip(path: &str, token: &CancellationToken) -> Result<Value, String> {
    let media = media_probe::probe(path, token).map_err(|error| error.to_string())?;
    let calibration = clip_calibration::read(path, &media, token).map_err(|error| error.to_string())?;
    let mut info = json!({
        "path": media.path,
        "width": media.width, "height": media.height, "is_still_image": media.is_still_image,
        "duration_seconds": media.duration.total_seconds(),
        "frame_rate": media.frame_rate.to_string(), "estimated_frame_count": media.estimated_frame_count(),
        "start_timecode": media.start_timecode.as_ref().map(ToString::to_string),
        "video_codec": media.video_codec, "pixel_format": media.pixel_format, "bit_depth": media.bit_depth,
        "color": {"primaries": media.color_primaries, "transfer": media.color_transfer, "matrix": media.color_matrix,
                  "range": media.color_range, "recorded_canon_log3": media.has_recorded_canon_log3},
        "audio": {"present": media.has_audio, "codec": media.audio_codec, "channels": media.audio_channel_count},
        "calibration": {"source": format!("{:?}", calibration.source), "camera": calibration.camera_model_name,
                        "lens": calibration.lens_name, "focal_length_mm": calibration.focal_length_millimetres,
                        "notes": calibration.notes}
    });
    if Path::new(path)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4") || ext.eq_ignore_ascii_case("mov"))
    {
        info["vr"] = match core_access::read_spherical_video_metadata(path) {
            Ok(metadata) => json!({
                "layout": metadata.detected_layout.map(|layout| format!("{layout:?}")),
                "stereo_mode": metadata.stereo, "projection": metadata.projection_type,
                "has_spherical_box": metadata.has_spherical_box, "is_vr180_side_by_side": metadata.is_vr180_side_by_side
            }),
            Err(error) => json!({"error": error.to_string()}),
        };
    }
    Ok(data_result(info))
}

fn preview_frame(path: &str, arguments: &Map<String, Value>, token: &CancellationToken) -> Result<Value, String> {
    let time = arguments
        .get("time_seconds")
        .map_or(Some(0.0), Value::as_f64)
        .filter(|seconds| *seconds >= 0.0)
        .and_then(TimeSpan::try_from_seconds)
        .ok_or("time_seconds must be a nonnegative number within the supported time range.")?;
    let width = arguments
        .get("width")
        .map_or(Some(DEFAULT_WIDTH), Value::as_i64)
        .filter(|width| (MIN_WIDTH..=MAX_DIMENSION).contains(width))
        .ok_or_else(|| format!("width must be an integer from {MIN_WIDTH} to {MAX_DIMENSION}."))?;
    let settings = conversion_arguments(arguments)?;
    let source_view = match arguments.get("view").map_or(Some("projected"), Value::as_str) {
        Some("source") if !settings.is_empty() => return Err("Use projection and calibration with view 'projected'.".into()),
        Some("source") => true,
        Some("projected") => false,
        _ => return Err("view must be 'source' or 'projected'.".into()),
    };

    let media = media_probe::probe(path, token).map_err(|error| error.to_string())?;
    let png = if source_view {
        let width = source_preview_width(&media, width)?;
        let calibration = clip_calibration::read(path, &media, token).map_err(|error| error.to_string())?;
        preview_renderer::render_source_frame_with_lens(&media, time, width, calibration.model.as_ref(), token, None, false)
    } else {
        let options = ParsedArguments::parse(&settings, &conversion_options::VALUE_OPTION_NAMES, &[], &[])
            .map_err(|error| error.to_string())?;
        let conversion =
            conversion_options::build_settings(&options, &media, time, token).map_err(|error| error.to_string())?;
        preview_renderer::render_frame(&media, &conversion, time, width as i32, token)
    }
    .map_err(|error| error.to_string())?;
    Ok(json!({"content": [{"type": "image", "mimeType": "image/png", "data": base64_encode(&png)}]}))
}

fn source_preview_width(media: &MediaInfo, requested: i64) -> Result<i32, String> {
    if media.width <= 0 || media.height <= 0 {
        return Err("The clip has no usable frame dimensions.".into());
    }
    let width = requested.min(MAX_DIMENSION * i64::from(media.width) / i64::from(media.height));
    if width < 2 {
        return Err("The frame is too tall to fit a source preview.".into());
    }
    Ok(width as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_and_export_only_pass_advertised_conversion_choices() {
        let options = json!({"projection": "precise", "calibration": "sidecar"});
        assert_eq!(
            conversion_arguments(options.as_object().unwrap()).unwrap(),
            ["--projection=precise", "--calibration=sidecar"]
        );
        for invalid in [json!({"projection": "FAST"}), json!({"calibration": null}), json!({"calibration": "--overwrite"})] {
            assert!(conversion_arguments(invalid.as_object().unwrap()).is_err());
        }
    }

    #[test]
    fn tall_source_frames_also_fit_the_preview_bounds() {
        let media = MediaInfo { width: 720, height: 2880, ..Default::default() };
        assert_eq!(source_preview_width(&media, MAX_DIMENSION).unwrap(), MAX_DIMENSION as i32 / 4);
    }
}
