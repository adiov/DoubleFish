//! Resolved projection settings shared by DoubleFish and its OpenFX effect.

pub mod app_location;
mod fields;
pub mod frame_renderer;
pub use frame_renderer::{
    FrameRenderer, FrameSetup, HostFrame, InputScaling, PixelBounds, RenderReport, StereoSource, View,
};
#[cfg(test)]
mod tests;

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::api::{
    ConversionSettings, MediaInfo, ProjectionMode, Rational, StabilizationPath, TheaterCrop, VideoOutputLayout,
};
use crate::support::{base64_decode, base64_encode, calendar::civil_from_days, pack_rotations, unpack_rotations};
use crate::CancellationToken;
use fields::{read, Field};
use serde_json::{json, Value};

/// Appended to the complete name, including the recording's extension.
pub const LINK_FILE_SUFFIX: &str = ".doublefish-link.json";
const MAX_BYTES: usize = 64 * 1024 * 1024;
const MAX_FRAMES: i64 = 2_000_000;
const FORMAT: &str = "DoubleFish link";
const SIZE_ERROR: &str = "The Resolve link exceeds 64 MiB.";

type Result<T> = std::result::Result<T, String>;

/// The link that travels with this recording.
pub fn link_file_path(recording_path: &Path) -> PathBuf {
    let mut name = recording_path.as_os_str().to_owned();
    name.push(LINK_FILE_SUFFIX);
    name.into()
}

/// Recording properties in camera coordinates. Only the base name travels in the link.
#[derive(Clone, Debug, PartialEq)]
pub struct LinkSource {
    pub file_name: String,
    pub length: i64,
    pub width: i32,
    pub height: i32,
    pub frame_rate: Rational,
    pub frame_count: Option<i64>,
}

/// Export geometry at its natural resolution.
#[derive(Clone, Debug, PartialEq)]
pub struct LinkOutput {
    pub layout: VideoOutputLayout,
    pub theater_crop: TheaterCrop,
    pub eye_size: i32,
}

/// The inexpensive identity check performed when opening or reloading a link.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingCheck {
    Matches,
    LengthDiffers,
    Unreadable,
}

/// An immutable snapshot of the geometry used to render a recording.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipLink {
    written_by: String,
    written_utc: String,
    source: LinkSource,
    output: LinkOutput,
    settings: ConversionSettings,
}

fn now_utc() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let (year, month, day) = civil_from_days((seconds / 86400) as i64);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        seconds / 3600 % 24,
        seconds / 60 % 60,
        seconds % 60
    )
}

fn check_count(count: i64) -> Result<()> {
    if !(1..=MAX_FRAMES).contains(&count) {
        return Err("FrameCount must be between 1 and 2,000,000.".into());
    }
    Ok(())
}

fn read_path(value: &Value) -> Result<Option<StabilizationPath>> {
    if value.is_null() {
        return Ok(None);
    }
    let count = read(value, "FrameCount")?;
    check_count(count)?;
    let first = read(value, "FirstFrame")?;
    let has_mask = read(value, "HasMask")?;
    let text = value["Rotations"].as_str().ok_or("Missing Rotations.")?;
    if text.len() != count as usize * if has_mask { 64 } else { 32 } {
        return Err("The rotation payload length does not match FrameCount.".into());
    }
    let bytes = base64_decode(text).ok_or("Invalid base64 rotations.")?;
    unpack_rotations(first, count as i32, has_mask, &bytes).map(Some)
}

fn write_path(path: &StabilizationPath) -> Value {
    // All frames of an immutable path exist and this token cannot be cancelled.
    let bytes = pack_rotations(path, &CancellationToken::none()).expect("validated stabilization path");
    json!({
        "FirstFrame": path.first_source_frame(), "FrameCount": path.frame_count(),
        "HasMask": bytes.len() == path.frame_count() as usize * 48,
        "Rotations": base64_encode(&bytes),
    })
}

impl ClipLink {
    /// Capture the geometry of the export, omitting all colour, RAW and trim settings.
    pub fn capture(
        media: &MediaInfo,
        frame_count: Option<i64>,
        settings: &ConversionSettings,
        layout: VideoOutputLayout,
        theater_crop: TheaterCrop,
        written_by: &str,
    ) -> Result<Self> {
        let lens = settings
            .lens_model
            .as_ref()
            .ok_or("A Resolve link needs the lens's factory calibration.")?;
        if [lens.camera_roll_degrees, lens.camera_tilt_degrees]
            .into_iter()
            .flatten()
            .any(|a| !a.is_finite())
        {
            return Err("The recorded camera angles must be finite.".into());
        }
        let path = Path::new(&media.path);
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("Invalid recording name.")?;
        let length = fs::metadata(path).map_err(|e| e.to_string())?.len();
        let source = LinkSource {
            file_name: file_name.into(),
            length: length.try_into().map_err(|_| "Recording too large.")?,
            width: media.width,
            height: media.height,
            frame_rate: media.frame_rate,
            frame_count,
        };
        let output = LinkOutput {
            layout,
            theater_crop,
            eye_size: settings.output_eye_size_pixels,
        };
        let settings = ConversionSettings {
            projection: ProjectionMode::Precise,
            color: crate::api::ColorTransform::none(),
            eye_match: None,
            raw_development: None,
            trim: crate::api::TrimRange::WHOLE_CLIP,
            ..settings.clone()
        };
        let link = Self {
            written_by: written_by.into(),
            written_utc: now_utc(),
            source,
            output,
            settings,
        };
        link.validate()?;
        // Check the schema before saving. JSON represents non-finite numbers as null.
        let value = link.value();
        if value.to_string().len() > MAX_BYTES {
            return Err(SIZE_ERROR.into());
        }
        Self::decode(&value, read_path(&value["Stabilization"])?)
    }

    /// Camera-frame dimensions and recording identity.
    pub fn source(&self) -> &LinkSource {
        &self.source
    }

    /// Layout, crop and natural eye size.
    pub fn output(&self) -> &LinkOutput {
        &self.output
    }

    /// The Precise settings for the entire clip.
    pub fn settings(&self) -> &ConversionSettings {
        &self.settings
    }

    /// ISO 8601 UTC timestamp at capture.
    pub fn written_utc(&self) -> &str {
        &self.written_utc
    }

    /// Equality for automatic saves. The capture time alone does not warrant a rewrite.
    pub fn same_content(&self, other: &Self) -> bool {
        self.source == other.source
            && self.output == other.output
            && self.settings == other.settings
            && self.written_by == other.written_by
    }

    /// Write version 1 as UTF-8 JSON.
    pub fn to_json(&self) -> String {
        self.value().to_string()
    }

    fn value(&self) -> Value {
        let ConversionSettings {
            left_eye,
            right_eye,
            is_single_fisheye,
            swap_eyes,
            horizon,
            recorded_equirectangular_orientation,
            lens_mask,
            lens_model,
            stabilization,
            output_eye_size_pixels,
            color: _,
            eye_match: _,
            raw_development: _,
            trim: _,
            projection: _,
        } = &self.settings;
        let s = &self.source;
        json!({
            "Format": FORMAT, "Version": 1, "WrittenBy": self.written_by, "WrittenUtc": self.written_utc,
            "Source": {
                "FileName": s.file_name, "Length": s.length, "Width": s.width, "Height": s.height,
                "FrameRateNumerator": s.frame_rate.numerator, "FrameRateDenominator": s.frame_rate.denominator,
                "FrameCount": s.frame_count,
            },
            "Output": {
                "Layout": self.output.layout.encode(), "TheaterCrop": self.output.theater_crop.encode(),
                "EyeSize": output_eye_size_pixels,
            },
            "Geometry": {
                "LeftEye": left_eye.encode(), "RightEye": right_eye.encode(), "IsSingleFisheye": is_single_fisheye,
                "SwapEyes": swap_eyes, "Horizon": horizon.encode(),
                "RecordedOrientation": recorded_equirectangular_orientation.encode(),
                "LensModel": lens_model.encode(), "LensMask": lens_mask.encode(),
            },
            "Stabilization": stabilization.as_ref().map(write_path),
        })
    }

    /// Parse and validate a link. Additional properties are reserved for future versions.
    pub fn from_json(text: &str) -> Result<Self> {
        if text.len() > MAX_BYTES {
            return Err(SIZE_ERROR.into());
        }
        let value: Value = serde_json::from_str(text).map_err(|e| format!("Invalid link JSON: {e}"))?;
        if value["Format"] != FORMAT {
            return Err("Expected Format DoubleFish link.".into());
        }
        if value["Version"] != 1 {
            return Err("This link was made by a newer DoubleFish.".into());
        }
        let stabilization = read_path(value.get("Stabilization").ok_or("Missing Stabilization.")?)?;
        Self::decode(&value, stabilization)
    }

    fn decode(value: &Value, stabilization: Option<StabilizationPath>) -> Result<Self> {
        let s = &value["Source"];
        let source = LinkSource {
            file_name: read(s, "FileName")?,
            length: read(s, "Length")?,
            width: read(s, "Width")?,
            height: read(s, "Height")?,
            frame_rate: Rational::new(read(s, "FrameRateNumerator")?, read(s, "FrameRateDenominator")?),
            frame_count: read(s, "FrameCount")?,
        };
        let o = &value["Output"];
        let output = LinkOutput {
            layout: read(o, "Layout")?,
            theater_crop: read(o, "TheaterCrop")?,
            eye_size: read(o, "EyeSize")?,
        };
        let g = &value["Geometry"];
        let settings = ConversionSettings {
            left_eye: read(g, "LeftEye")?,
            right_eye: read(g, "RightEye")?,
            is_single_fisheye: read(g, "IsSingleFisheye")?,
            swap_eyes: read(g, "SwapEyes")?,
            horizon: read(g, "Horizon")?,
            recorded_equirectangular_orientation: read(g, "RecordedOrientation")?,
            output_eye_size_pixels: output.eye_size,
            stabilization,
            projection: ProjectionMode::Precise,
            lens_model: Some(read(g, "LensModel")?),
            lens_mask: read(g, "LensMask")?,
            ..Default::default()
        };
        let link = Self {
            written_by: read(value, "WrittenBy")?,
            written_utc: read(value, "WrittenUtc")?,
            source,
            output,
            settings,
        };
        link.validate()?;
        Ok(link)
    }

    fn validate(&self) -> Result<()> {
        let s = &self.source;
        if s.length < 0 || s.file_name.is_empty() {
            return Err("Invalid recording identity.".into());
        }
        if ![s.width, s.height, self.output.eye_size]
            .into_iter()
            .all(|n| (2..=32767).contains(&n))
        {
            return Err("Frame sizes must be between 2 and 32767 pixels.".into());
        }
        let lens = self.settings.lens_model.as_ref().ok_or("Missing lens model.")?;
        if (lens.frame_width_pixels, lens.frame_height_pixels) != (s.width, s.height) {
            return Err("Lens model frame size differs from Source.".into());
        }
        if !self.settings.horizon.within_portable_limits() {
            return Err("The horizon rotation is out of range.".into());
        }
        if let Some(orientation) = self.settings.recorded_equirectangular_orientation {
            if !orientation.levelling.within_portable_limits() {
                return Err("The recorded orientation's levelling rotation is out of range.".into());
            }
        }
        if let Some(count) = s.frame_count {
            check_count(count)?;
        }
        if let Some(path) = &self.settings.stabilization {
            check_count(i64::from(path.frame_count()))?;
            let total = s.frame_count.ok_or("Stabilization requires a source FrameCount.")?;
            if path.first_source_frame() > total - i64::from(path.frame_count()) {
                return Err("Stabilization extends beyond the source FrameCount.".into());
            }
        }
        Ok(())
    }

    /// Read at most 64 MiB, even if the file grows between the size check and the read.
    pub fn read(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        if !meta.is_file() || meta.len() > MAX_BYTES as u64 {
            return Err(SIZE_ERROR.into());
        }
        let mut text = String::new();
        file.take(MAX_BYTES as u64 + 1)
            .read_to_string(&mut text)
            .map_err(|e| e.to_string())?;
        Self::from_json(&text)
    }

    /// Compare lengths without reading the recording or trusting the name in the link.
    pub fn check_recording(&self, recording_path: &Path) -> RecordingCheck {
        match fs::metadata(recording_path) {
            Ok(m) if m.is_file() && m.len() == self.source.length as u64 => RecordingCheck::Matches,
            Ok(m) if m.is_file() => RecordingCheck::LengthDiffers,
            _ => RecordingCheck::Unreadable,
        }
    }
}
