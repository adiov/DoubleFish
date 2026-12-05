//! Port of the analysis members of `SavedClipEdits` and `TrackedClipEdits`
//! (`src/DoubleFish.App/MainWindow.ClipEdits.cs`: `SavedParallax`, `SavedStabilizationPath`,
//! `StabilizationGeometry`) and of `src/DoubleFish.App/MainWindow.PortableStabilization.cs`
//! (`StabilizationProvenance`, the portable stabilization bundle and the geometry hash).
//!
//! This is what keeps a stereo alignment and a stabilization analysis between runs: the JSON is
//! what `System.Text.Json` writes for the C# records, so a result saved by either app is read by
//! the other, and the rules that throw a stored result away are the C# ones (the source stamp, the
//! analysis versions, the provenance of a stabilization path).

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use doublefish_core::api::{CalibrationSource, FactoryEyeModel, FactoryLensModel, MediaInfo, Rotation, StabilizationPath};
use doublefish_core::corrections::{
    automatic_parallax, mp4_stabilization_luma, stabilization_luma, AutomaticParallaxResult, ParallaxSearchQuality,
    StabilizationDetectionMode, StabilizationStrength,
};
use doublefish_core::ffmpeg::preview_renderer;
use doublefish_core::support::base64_encode;
use doublefish_core::{CancellationToken, TimeSpan};

use crate::clip_edits::{double, to_hex_string};
use crate::portable_clip_edits::{parse_time_span, CANCELED};

/// `StabilizationAnalysisRevision`: bump when changing the recorded motion analysis or the
/// interpretation of its corrections.
pub const STABILIZATION_ANALYSIS_REVISION: i32 = 1;
/// `MaximumPortableStabilizationFrames`.
pub const MAXIMUM_PORTABLE_STABILIZATION_FRAMES: i32 = 500_000;
/// `RotationBytes`.
const ROTATION_BYTES: usize = 3 * 8;

const TICKS_PER_SECOND: i64 = 10_000_000;

// ---- small JSON pieces -------------------------------------------------------------------------

fn number(object: &Map<String, Value>, key: &str) -> Option<f64> {
    match object.get(key) {
        None => Some(0.0),
        Some(value) => value.as_f64(),
    }
}

fn whole(object: &Map<String, Value>, key: &str) -> Option<i64> {
    match object.get(key) {
        None => Some(0),
        Some(value) => value.as_i64(),
    }
}

fn int32(object: &Map<String, Value>, key: &str) -> Option<i32> {
    whole(object, key).and_then(|value| i32::try_from(value).ok())
}

fn boolean(object: &Map<String, Value>, key: &str) -> Option<bool> {
    match object.get(key) {
        None => Some(false),
        Some(value) => value.as_bool(),
    }
}

/// The member, unless it is missing or null.
fn member<'a>(object: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    object.get(key).filter(|value| !value.is_null())
}

/// A `TimeSpan` as `System.Text.Json` writes it (the "c" format): `[-][d.]hh:mm:ss[.fffffff]`.
pub fn format_time_span(time: TimeSpan) -> String {
    let ticks = time.ticks();
    let magnitude = ticks.unsigned_abs();
    let per_second = TICKS_PER_SECOND as u64;
    let (seconds, fraction) = (magnitude / per_second, magnitude % per_second);
    let (days, second_of_day) = (seconds / 86_400, seconds % 86_400);
    let mut text = String::new();
    if ticks < 0 {
        text.push('-');
    }
    if days > 0 {
        text.push_str(&format!("{days}."));
    }
    text.push_str(&format!("{:02}:{:02}:{:02}", second_of_day / 3600, second_of_day / 60 % 60, second_of_day % 60));
    if fraction != 0 {
        text.push_str(&format!(".{fraction:07}"));
    }
    text
}

/// `TimeSpan?` as JSON.
pub fn time_span_to_json(time: Option<TimeSpan>) -> Value {
    time.map_or(Value::Null, |time| Value::from(format_time_span(time)))
}

/// `TimeSpan?` from JSON. `Err` for a value that is neither null nor a time span.
pub fn time_span_from_json(value: Option<&Value>) -> Result<Option<TimeSpan>, ()> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => parse_time_span(text).map(|ticks| Some(TimeSpan::from_ticks(ticks))).ok_or(()),
        Some(_) => Err(()),
    }
}

const EYE_KEYS: [&str; 8] = [
    "CenterXPixels",
    "CenterYPixels",
    "Radius90Pixels",
    "MagnifyHorizontal",
    "MagnifyVertical",
    "YawDegrees",
    "PitchDegrees",
    "RollDegrees",
];

fn eye_values(eye: &FactoryEyeModel) -> [f64; 8] {
    [
        eye.center_x_pixels,
        eye.center_y_pixels,
        eye.radius_90_pixels,
        eye.magnify_horizontal,
        eye.magnify_vertical,
        eye.yaw_degrees,
        eye.pitch_degrees,
        eye.roll_degrees,
    ]
}

/// `FactoryEyeModel` as `System.Text.Json` writes the record.
pub fn eye_to_json(eye: &FactoryEyeModel) -> Value {
    let mut object = Map::new();
    for (key, value) in EYE_KEYS.iter().zip(eye_values(eye)) {
        object.insert((*key).to_owned(), double(value));
    }
    Value::Object(object)
}

/// `Ok(None)` for null, `Err` for a value that is not an eye.
fn eye_from_json(value: Option<&Value>) -> Result<Option<FactoryEyeModel>, ()> {
    let object = match value {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(object)) => object,
        Some(_) => return Err(()),
    };
    let mut values = [0.0; 8];
    for (value, key) in values.iter_mut().zip(EYE_KEYS) {
        *value = number(object, key).ok_or(())?;
    }
    let [x, y, radius, horizontal, vertical, yaw, pitch, roll] = values;
    Ok(Some(FactoryEyeModel::new(x, y, radius, horizontal, vertical, yaw, pitch, roll)))
}

fn rotation_to_json(rotation: &Rotation) -> Value {
    let mut object = Map::new();
    object.insert("YawDegrees".into(), double(rotation.yaw_degrees));
    object.insert("PitchDegrees".into(), double(rotation.pitch_degrees));
    object.insert("RollDegrees".into(), double(rotation.roll_degrees));
    Value::Object(object)
}

fn rotation_from_json(value: &Value) -> Option<Rotation> {
    let object = value.as_object()?;
    Some(Rotation::new(number(object, "YawDegrees")?, number(object, "PitchDegrees")?, number(object, "RollDegrees")?))
}

// ---- stabilization paths -----------------------------------------------------------------------

/// `_stabilizationPaths`: one analysis gives the paths of both strengths.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StabilizationPaths {
    pub standard: Option<StabilizationPath>,
    pub prioritize_stability: Option<StabilizationPath>,
}

impl StabilizationPaths {
    pub fn get(&self, strength: StabilizationStrength) -> Option<&StabilizationPath> {
        match strength {
            StabilizationStrength::Standard => self.standard.as_ref(),
            StabilizationStrength::PrioritizeStability => self.prioritize_stability.as_ref(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.standard.is_none() && self.prioritize_stability.is_none()
    }

    pub fn clear(&mut self) {
        *self = StabilizationPaths::default();
    }

    /// Takes over the paths an analysis found (a strength without a result keeps what it had).
    pub fn merge(&mut self, found: &StabilizationPaths) {
        if let Some(path) = &found.standard {
            self.standard = Some(path.clone());
        }
        if let Some(path) = &found.prioritize_stability {
            self.prioritize_stability = Some(path.clone());
        }
    }

    /// `Dictionary<StabilizationStrength, SavedStabilizationPath>` as JSON (enum keys are names).
    pub fn to_json(&self) -> Value {
        let mut object = Map::new();
        if let Some(path) = &self.standard {
            object.insert("Standard".into(), path_to_json(path));
        }
        if let Some(path) = &self.prioritize_stability {
            object.insert("PrioritizeStability".into(), path_to_json(path));
        }
        Value::Object(object)
    }

    /// `None` for what the C# refuses: a value that is no dictionary, an undefined strength, the
    /// same strength twice, a null or invalid path.
    pub fn from_json(value: Option<&Value>) -> Option<StabilizationPaths> {
        let object = value?.as_object()?;
        let mut paths = StabilizationPaths::default();
        for (key, value) in object {
            let slot = match key.as_str() {
                "Standard" | "0" => &mut paths.standard,
                "PrioritizeStability" | "1" => &mut paths.prioritize_stability,
                _ => return None,
            };
            if slot.is_some() {
                return None;
            }
            *slot = Some(path_from_json(value)?);
        }
        Some(paths)
    }
}

/// `SavedStabilizationPath.Capture`.
fn path_to_json(path: &StabilizationPath) -> Value {
    let first = path.first_source_frame();
    let frames = i64::from(path.frame_count());
    let rotations: Vec<Value> = (0..frames)
        .map(|index| path.get_correction(first + index).map_or(Value::Null, |rotation| rotation_to_json(&rotation)))
        .collect();
    let has_mask = path.get_mask_correction(first).ok().flatten().is_some();
    let mask = if has_mask {
        Value::Array(
            (0..frames)
                .map(|index| {
                    path.get_mask_correction(first + index).ok().flatten().map_or(Value::Null, |rotation| rotation_to_json(&rotation))
                })
                .collect(),
        )
    } else {
        Value::Null
    };
    let mut object = Map::new();
    object.insert("FirstFrame".into(), Value::from(first));
    object.insert("Rotations".into(), Value::Array(rotations));
    object.insert("MaskRotations".into(), mask);
    Value::Object(object)
}

/// `SavedStabilizationPath.Restore`.
fn path_from_json(value: &Value) -> Option<StabilizationPath> {
    let object = value.as_object()?;
    let rotations = |key: &str| -> Option<Option<Vec<Rotation>>> {
        match member(object, key) {
            None => Some(None),
            Some(value) => value.as_array()?.iter().map(rotation_from_json).collect::<Option<Vec<_>>>().map(Some),
        }
    };
    let picture = rotations("Rotations")??;
    let mask = rotations("MaskRotations")?;
    StabilizationPath::new(whole(object, "FirstFrame")?, &picture, mask.as_deref()).ok()
}

/// `CoversWholeClip`.
pub fn covers_whole_clip(paths: &StabilizationPaths, frame_count: i32) -> bool {
    let whole = |path: &Option<StabilizationPath>| {
        path.as_ref().is_some_and(|path| path.first_source_frame() == 0 && path.frame_count() == frame_count)
    };
    frame_count > 0 && whole(&paths.standard) && whole(&paths.prioritize_stability)
}

// ---- stabilization geometry --------------------------------------------------------------------

/// `StabilizationGeometry`: the two eyes an analysis was made for, and what its input was.
#[derive(Clone, Debug, PartialEq)]
pub struct StabilizationGeometry {
    pub left: FactoryEyeModel,
    pub right: FactoryEyeModel,
    /// Negative: the provider of the R5 C RAW analysis picture; positive: the MP4 transfer.
    pub analysis_version: i32,
}

impl StabilizationGeometry {
    /// `StabilizationGeometry.From`.
    pub fn from(source: Option<&MediaInfo>, lens: Option<&FactoryLensModel>) -> Option<StabilizationGeometry> {
        let lens = lens?;
        let mut analysis_version = 0;
        if let Some(source) = source {
            // A model that cannot be read gives no version here; the analysis itself reports the error.
            analysis_version = stabilization_luma::get_r5c_analysis_version(source, Some(lens)).unwrap_or(0);
            if analysis_version == 0 {
                if let Some(transfer) = mp4_stabilization_luma::get_transfer(source, lens) {
                    analysis_version = transfer as i32;
                }
            }
        }
        Some(StabilizationGeometry { left: lens.left_eye, right: lens.right_eye, analysis_version })
    }

    /// `HasDifferentR5CRawTable`.
    pub fn has_different_r5c_raw_table(&self, current: &StabilizationGeometry) -> bool {
        self.left == current.left
            && self.right == current.right
            && self.analysis_version <= 0
            && current.analysis_version <= 0
            && self.analysis_version != current.analysis_version
    }

    /// `ForPortable`: explicit rotations travel with the edits and do not depend on the receiving
    /// machine's table.
    pub fn for_portable(&self) -> StabilizationGeometry {
        StabilizationGeometry { analysis_version: self.analysis_version.max(0), ..self.clone() }
    }

    pub fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("Left".into(), eye_to_json(&self.left));
        object.insert("Right".into(), eye_to_json(&self.right));
        object.insert("AnalysisVersion".into(), Value::from(self.analysis_version));
        Value::Object(object)
    }

    /// `Ok(None)` for null and for a geometry without both eyes (it equals no geometry of a lens).
    pub fn from_json(value: Option<&Value>) -> Result<Option<StabilizationGeometry>, ()> {
        let object = match value {
            None | Some(Value::Null) => return Ok(None),
            Some(Value::Object(object)) => object,
            Some(_) => return Err(()),
        };
        let (left, right) = (eye_from_json(object.get("Left"))?, eye_from_json(object.get("Right"))?);
        let analysis_version = int32(object, "AnalysisVersion").ok_or(())?;
        Ok(left.zip(right).map(|(left, right)| StabilizationGeometry { left, right, analysis_version }))
    }
}

// ---- provenance --------------------------------------------------------------------------------

/// `StabilizationProvenance`: what a stored stabilization analysis was made from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StabilizationProvenance {
    pub revision: i32,
    pub frame_count: i32,
    /// `StabilizationDetectionMode` as its number (a file may hold any number).
    pub detection: i32,
    pub geometry_sha256: String,
}

impl StabilizationProvenance {
    /// `StabilizationProvenance.Capture`.
    pub fn capture(
        media: &MediaInfo,
        lens: &FactoryLensModel,
        detection: StabilizationDetectionMode,
        paths: &StabilizationPaths,
    ) -> Option<StabilizationProvenance> {
        let frame_count = paths.standard.as_ref().map_or(0, StabilizationPath::frame_count);
        (frame_count > 0 && covers_whole_clip(paths, frame_count)).then(|| StabilizationProvenance {
            revision: STABILIZATION_ANALYSIS_REVISION,
            frame_count,
            detection: detection as i32,
            geometry_sha256: stabilization_geometry_hash(media, lens),
        })
    }

    /// `Matches`.
    pub fn matches(&self, media: &MediaInfo, lens: &FactoryLensModel, detection: StabilizationDetectionMode) -> bool {
        self.revision == STABILIZATION_ANALYSIS_REVISION
            && self.detection == detection as i32
            && self.geometry_sha256 == stabilization_geometry_hash(media, lens)
    }

    pub fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("Revision".into(), Value::from(self.revision));
        object.insert("FrameCount".into(), Value::from(self.frame_count));
        object.insert("Detection".into(), Value::from(self.detection));
        object.insert("GeometrySha256".into(), Value::from(self.geometry_sha256.as_str()));
        Value::Object(object)
    }

    pub fn from_json(value: Option<&Value>) -> Result<Option<StabilizationProvenance>, ()> {
        let object = match value {
            None | Some(Value::Null) => return Ok(None),
            Some(Value::Object(object)) => object,
            Some(_) => return Err(()),
        };
        Ok(Some(StabilizationProvenance {
            revision: int32(object, "Revision").ok_or(())?,
            frame_count: int32(object, "FrameCount").ok_or(())?,
            detection: int32(object, "Detection").ok_or(())?,
            geometry_sha256: match object.get("GeometrySha256") {
                None | Some(Value::Null) => String::new(),
                Some(value) => value.as_str().ok_or(())?.to_owned(),
            },
        }))
    }
}

// ---- the geometry hash -------------------------------------------------------------------------

/// A `double` as .NET prints it (`double.ToString()` of .NET Core 3.0 and later, which is what
/// `Utf8JsonWriter` writes): the shortest digits that read back the same, in scientific notation
/// when the decimal point would be more than 17 digits to the right of the first digit or more
/// than three zeros to its left (measured on .NET 10: 1e16 is `10000000000000000`, 1e17 is `1E+17`).
pub fn dotnet_double(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0");
    }
    // Rust's `{:e}` is the shortest round-trip digits with a decimal exponent.
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    // `number.Scale`: the position of the decimal point relative to the first digit.
    let scale = exponent + 1;
    if !(-3..=17).contains(&scale) {
        let fraction = if digits.len() > 1 { format!(".{}", &digits[1..]) } else { String::new() };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        return format!("{sign}{}{fraction}E{exponent_sign}{:02}", &digits[..1], exponent.abs());
    }
    if scale <= 0 {
        return format!("{sign}0.{}{digits}", "0".repeat(scale.unsigned_abs() as usize));
    }
    let scale = scale as usize;
    if digits.len() <= scale {
        format!("{sign}{digits}{}", "0".repeat(scale - digits.len()))
    } else {
        format!("{sign}{}.{}", &digits[..scale], &digits[scale..])
    }
}

/// A string as `System.Text.Json` writes it with its default encoder: everything outside basic
/// Latin and the characters that matter in HTML are written as `\uXXXX`.
pub fn dotnet_json_string(text: &str) -> String {
    let mut json = String::with_capacity(text.len() + 2);
    json.push('"');
    for unit in text.encode_utf16() {
        match unit {
            0x08 => json.push_str("\\b"),
            0x09 => json.push_str("\\t"),
            0x0A => json.push_str("\\n"),
            0x0C => json.push_str("\\f"),
            0x0D => json.push_str("\\r"),
            0x5C => json.push_str("\\\\"),
            0x22 | 0x26 | 0x27 | 0x2B | 0x3C | 0x3E | 0x60 => json.push_str(&format!("\\u{unit:04X}")),
            0x20..=0x7E => json.push(unit as u8 as char),
            _ => json.push_str(&format!("\\u{unit:04X}")),
        }
    }
    json.push('"');
    json
}

fn eye_hash_json(eye: &FactoryEyeModel) -> String {
    let members: Vec<String> =
        EYE_KEYS.iter().zip(eye_values(eye)).map(|(key, value)| format!("\"{key}\":{}", dotnet_double(value))).collect();
    format!("{{{}}}", members.join(","))
}

/// The bytes `JsonSerializer.SerializeToUtf8Bytes` gives for the anonymous object of
/// `StabilizationGeometryHash`, member for member.
pub fn stabilization_geometry_json(media: &MediaInfo, lens: &FactoryLensModel) -> String {
    let transfer = mp4_stabilization_luma::get_transfer(media, lens).map_or_else(|| "null".to_owned(), |transfer| (transfer as i32).to_string());
    let distortion: Vec<String> = lens.distortion_percent_coefficients.as_slice().iter().map(|value| dotnet_double(*value)).collect();
    let members = [
        format!("\"Numerator\":{}", media.frame_rate.numerator),
        format!("\"Denominator\":{}", media.frame_rate.denominator),
        format!("\"Transfer\":{transfer}"),
        format!("\"FrameWidthPixels\":{}", lens.frame_width_pixels),
        format!("\"FrameHeightPixels\":{}", lens.frame_height_pixels),
        format!("\"LensName\":{}", dotnet_json_string(&lens.lens_name)),
        format!("\"Source\":{}", lens.source as i32),
        format!("\"IsSingleFisheye\":{}", lens.is_single_fisheye),
        format!("\"IsEosR5C\":{}", lens.is_eos_r5c),
        format!("\"LeftEyeIsRightHalfOfFrame\":{}", lens.left_eye_is_right_half_of_frame),
        // This field name participates in the hash of existing portable edits.
        format!("\"HasCanonParallaxCorrection\":{}", lens.has_reference_parallax_correction),
        format!("\"FovDegrees\":{}", dotnet_double(lens.fov_degrees)),
        format!("\"SensorWidthMillimetres\":{}", dotnet_double(lens.sensor_width_millimetres)),
        format!("\"SensorHeightMillimetres\":{}", dotnet_double(lens.sensor_height_millimetres)),
        format!("\"LeftEye\":{}", eye_hash_json(&lens.left_eye)),
        format!("\"RightEye\":{}", eye_hash_json(&lens.right_eye)),
        format!("\"Distortion\":[{}]", distortion.join(",")),
        format!("\"LeftShiftX\":{}", lens.left_calibration_shift_nanometres.0),
        format!("\"LeftShiftY\":{}", lens.left_calibration_shift_nanometres.1),
        format!("\"RightShiftX\":{}", lens.right_calibration_shift_nanometres.0),
        format!("\"RightShiftY\":{}", lens.right_calibration_shift_nanometres.1),
    ];
    format!("{{{}}}", members.join(","))
}

/// `StabilizationGeometryHash`.
pub fn stabilization_geometry_hash(media: &MediaInfo, lens: &FactoryLensModel) -> String {
    to_hex_string(&Sha256::digest(stabilization_geometry_json(media, lens).as_bytes()))
}

// ---- the stereo alignment ----------------------------------------------------------------------

/// `SavedParallax`: a fitted stereo alignment without the lens model it was fitted from.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedParallax {
    pub left_eye: Option<FactoryEyeModel>,
    pub right_eye: Option<FactoryEyeModel>,
    pub uses_reference_geometry: bool,
    pub matched_features: i32,
    pub before_degrees: f64,
    pub after_degrees: f64,
    pub quality: Option<ParallaxSearchQuality>,
    pub analysis_version: i32,
}

impl SavedParallax {
    /// `SavedParallax.Capture`.
    pub fn capture(result: &AutomaticParallaxResult) -> SavedParallax {
        SavedParallax {
            left_eye: Some(result.lens_model.left_eye),
            right_eye: Some(result.lens_model.right_eye),
            uses_reference_geometry: result.lens_model.has_reference_parallax_correction,
            matched_features: result.matched_features,
            before_degrees: result.before_degrees,
            after_degrees: result.after_degrees,
            quality: result.reference_quality,
            analysis_version: result.analysis_version,
        }
    }

    /// `SavedParallax.Restore`: the alignment on the factory lens model of the clip.
    pub fn restore(&self, factory: &FactoryLensModel) -> Option<AutomaticParallaxResult> {
        let valid = |eye: &FactoryEyeModel| eye.radius_90_pixels > 0.0 && eye.magnify_horizontal > 0.0 && eye.magnify_vertical > 0.0;
        let (left_eye, right_eye) = (self.left_eye.filter(valid)?, self.right_eye.filter(valid)?);
        if self.matched_features < 0 {
            return None;
        }
        let corrected = FactoryLensModel {
            left_eye,
            right_eye,
            has_reference_parallax_correction: self.uses_reference_geometry,
            ..factory.clone()
        };
        Some(AutomaticParallaxResult {
            lens_model: corrected,
            matched_features: self.matched_features,
            before_degrees: self.before_degrees,
            after_degrees: self.after_degrees,
            reference_quality: self.quality,
            inspection: None,
            analysis_version: self.analysis_version,
        })
    }

    pub fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("LeftEye".into(), self.left_eye.as_ref().map_or(Value::Null, eye_to_json));
        object.insert("RightEye".into(), self.right_eye.as_ref().map_or(Value::Null, eye_to_json));
        object.insert("UsesReferenceGeometry".into(), Value::from(self.uses_reference_geometry));
        object.insert("MatchedFeatures".into(), Value::from(self.matched_features));
        object.insert("BeforeDegrees".into(), double(self.before_degrees));
        object.insert("AfterDegrees".into(), double(self.after_degrees));
        object.insert(
            "Quality".into(),
            self.quality.as_ref().map_or(Value::Null, |quality| {
                let mut object = Map::new();
                object.insert("SourceFrame".into(), Value::from(quality.source_frame));
                object.insert("PassedGate".into(), Value::from(quality.passed_gate));
                object.insert("DetectionRatio".into(), double(quality.detection_ratio));
                object.insert("Score".into(), double(quality.score));
                object.insert("ReprojectionErrorPixels".into(), double(quality.reprojection_error_pixels));
                Value::Object(object)
            }),
        );
        object.insert("AnalysisVersion".into(), Value::from(self.analysis_version));
        Value::Object(object)
    }

    /// `Ok(None)` for null, `Err` for a value `System.Text.Json` refuses.
    pub fn from_json(value: Option<&Value>) -> Result<Option<SavedParallax>, ()> {
        let object = match value {
            None | Some(Value::Null) => return Ok(None),
            Some(Value::Object(object)) => object,
            Some(_) => return Err(()),
        };
        let quality = match member(object, "Quality") {
            None => None,
            Some(value) => {
                let quality = value.as_object().ok_or(())?;
                Some(ParallaxSearchQuality {
                    source_frame: whole(quality, "SourceFrame").ok_or(())?,
                    passed_gate: boolean(quality, "PassedGate").ok_or(())?,
                    detection_ratio: number(quality, "DetectionRatio").ok_or(())?,
                    score: number(quality, "Score").ok_or(())?,
                    reprojection_error_pixels: number(quality, "ReprojectionErrorPixels").ok_or(())?,
                })
            }
        };
        Ok(Some(SavedParallax {
            left_eye: eye_from_json(object.get("LeftEye"))?,
            right_eye: eye_from_json(object.get("RightEye"))?,
            uses_reference_geometry: boolean(object, "UsesReferenceGeometry").ok_or(())?,
            matched_features: int32(object, "MatchedFeatures").ok_or(())?,
            before_degrees: number(object, "BeforeDegrees").ok_or(())?,
            after_degrees: number(object, "AfterDegrees").ok_or(())?,
            quality,
            analysis_version: int32(object, "AnalysisVersion").ok_or(())?,
        }))
    }
}

/// The alignment a stored fit gives for this clip, when its analysis version can still be used
/// (`AutomaticParallax.CanRestoreAnalysisVersion`) and the clip carries its factory lens data.
pub fn restore_parallax(
    saved: Option<&SavedParallax>,
    media: &MediaInfo,
    factory: Option<&FactoryLensModel>,
    explicitly_imported: bool,
) -> Option<AutomaticParallaxResult> {
    let (saved, factory) = (saved?, factory.filter(|factory| factory.source == CalibrationSource::ClipMetadata)?);
    automatic_parallax::can_restore_analysis_version(media, factory, saved.analysis_version, explicitly_imported)
        .then(|| saved.restore(factory))
        .flatten()
}

// ---- what is tracked for one clip --------------------------------------------------------------

/// The analysis part of `TrackedClipEdits`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackedAnalysis {
    pub parallax: Option<AutomaticParallaxResult>,
    /// The time of the frame the alignment was (or is to be) analyzed at.
    pub analysis_time: Option<TimeSpan>,
    pub geometry: Option<StabilizationGeometry>,
    pub paths: StabilizationPaths,
    pub provenance: Option<StabilizationProvenance>,
    pub prefer_portable_stabilization: bool,
    pub prefer_portable_parallax: bool,
}

/// The members of `SavedClipEdits` this type reads and writes.
pub const ANALYSIS_KEYS: [&str; 7] = [
    "AnalysisTime",
    "Geometry",
    "StabilizationPaths",
    "Parallax",
    "Provenance",
    "PreferPortableStabilization",
    "PreferPortableParallax",
];

impl TrackedAnalysis {
    /// The analysis members of a saved file, for the clip it is opened for (`LoadSavedClipEdits`).
    /// `None` when the file is not one the C# reads.
    pub fn from_document(document: &Map<String, Value>, media: &MediaInfo, factory: Option<&FactoryLensModel>) -> Option<TrackedAnalysis> {
        let paths = StabilizationPaths::from_json(document.get("StabilizationPaths"))?;
        let saved_parallax = SavedParallax::from_json(document.get("Parallax")).ok()?;
        let prefer_portable_parallax = boolean(document, "PreferPortableParallax")?;
        let parallax = restore_parallax(saved_parallax.as_ref(), media, factory, prefer_portable_parallax);
        Some(TrackedAnalysis {
            prefer_portable_parallax: prefer_portable_parallax && parallax.is_some(),
            parallax,
            analysis_time: time_span_from_json(document.get("AnalysisTime")).ok()?,
            geometry: StabilizationGeometry::from_json(document.get("Geometry")).ok()?,
            paths,
            provenance: StabilizationProvenance::from_json(document.get("Provenance")).ok()?,
            prefer_portable_stabilization: boolean(document, "PreferPortableStabilization")?,
        })
    }

    /// Writes the members as `TrySaveClipEditsOnClose` does.
    pub fn write_to(&self, document: &mut Map<String, Value>) {
        document.insert("AnalysisTime".into(), time_span_to_json(self.analysis_time));
        document.insert("Geometry".into(), self.geometry.as_ref().map_or(Value::Null, StabilizationGeometry::to_json));
        document.insert("StabilizationPaths".into(), self.paths.to_json());
        document.insert("Parallax".into(), self.parallax.as_ref().map_or(Value::Null, |parallax| SavedParallax::capture(parallax).to_json()));
        document.insert("Provenance".into(), self.provenance.as_ref().map_or(Value::Null, StabilizationProvenance::to_json));
        // `JsonIgnoreCondition.WhenWritingDefault`.
        for (key, value) in [
            ("PreferPortableStabilization", self.prefer_portable_stabilization),
            ("PreferPortableParallax", self.prefer_portable_parallax),
        ] {
            if value {
                document.insert(key.into(), Value::from(true));
            } else {
                document.remove(key);
            }
        }
    }
}

// ---- the portable stabilization bundle ---------------------------------------------------------

/// The bytes of a Base64 text with padding, as `System.Text.Json` reads a `byte[]`.
pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let padding = bytes.iter().rev().take_while(|byte| **byte == b'=').count();
    if padding > 2 {
        return None;
    }
    let mut decoded = Vec::with_capacity(bytes.len() / 4 * 3);
    for (index, chunk) in bytes.chunks_exact(4).enumerate() {
        let last = (index + 1) * 4 == bytes.len();
        let mut group = 0_u32;
        for (position, byte) in chunk.iter().enumerate() {
            let value = match byte {
                b'A'..=b'Z' => byte - b'A',
                b'a'..=b'z' => byte - b'a' + 26,
                b'0'..=b'9' => byte - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' if last && position >= 4 - padding => 0,
                _ => return None,
            };
            group = group << 6 | u32::from(value);
        }
        let kept = if last { 3 - padding } else { 3 };
        decoded.extend_from_slice(&group.to_be_bytes()[1..1 + kept]);
    }
    Some(decoded)
}

fn check_canceled(cancellation: &CancellationToken) -> Result<(), String> {
    if cancellation.is_cancellation_requested() { Err(CANCELED.to_owned()) } else { Ok(()) }
}

/// `ReadPortableStabilizationFrameCount`: the number of pictures the stored rotations must cover.
pub fn read_portable_stabilization_frame_count(media: &MediaInfo, cancellation: &CancellationToken) -> Result<Option<i64>, String> {
    check_canceled(cancellation)?;
    if !preview_renderer::is_cinema_raw(media) {
        return Ok(media.reported_video_frame_count.filter(|_| media.has_matching_video_frame_rates).map(i64::from));
    }
    // `CrxFormatException` in the C#: a file that is not a complete recording has no count.
    Ok(doublefish_crx::CrmFile::open_with(&media.path, true).ok().map(|file| i64::from(file.frame_count())))
}

/// `Pack`: yaw, pitch and roll of every frame as little-endian doubles, each followed by the
/// lens-mask rotation when the path has one.
fn pack(path: &StabilizationPath, cancellation: &CancellationToken) -> Result<Vec<u8>, String> {
    let has_mask = path.get_mask_correction(0).map_err(|error| error.to_string())?.is_some();
    let frames = path.frame_count() as usize;
    let mut payload = Vec::with_capacity(frames * ROTATION_BYTES * if has_mask { 2 } else { 1 });
    let mut write = |rotation: Rotation| {
        payload.extend_from_slice(&rotation.yaw_degrees.to_le_bytes());
        payload.extend_from_slice(&rotation.pitch_degrees.to_le_bytes());
        payload.extend_from_slice(&rotation.roll_degrees.to_le_bytes());
    };
    for frame in 0..frames as i64 {
        if frame & 4095 == 0 {
            check_canceled(cancellation)?;
        }
        write(path.get_correction(frame).map_err(|error| error.to_string())?);
        if has_mask {
            if let Some(mask) = path.get_mask_correction(frame).map_err(|error| error.to_string())? {
                write(mask);
            }
        }
    }
    Ok(payload)
}

/// The SHA-256 of a path's rotations as the portable bundle packs them; printed by the check run
/// to compare a path with what the C# reads from the same file.
pub fn path_sha256(path: &StabilizationPath) -> String {
    pack(path, &CancellationToken::none()).map_or_else(|error| error, |payload| to_hex_string(&Sha256::digest(&payload)))
}

/// `CapturePortableStabilization`: the bundle of a `.doublefish.json` file, or `None` when the
/// analysis does not cover the whole clip as it is now.
pub fn capture_portable_stabilization(
    analysis: &TrackedAnalysis,
    detection: StabilizationDetectionMode,
    media: &MediaInfo,
    lens: Option<&FactoryLensModel>,
    cancellation: &CancellationToken,
) -> Result<Option<Value>, String> {
    let (Some(provenance), Some(geometry), Some(lens)) = (&analysis.provenance, &analysis.geometry, lens) else { return Ok(None) };
    if provenance.frame_count > MAXIMUM_PORTABLE_STABILIZATION_FRAMES
        || !provenance.matches(media, lens, detection)
        || !covers_whole_clip(&analysis.paths, provenance.frame_count)
        || read_portable_stabilization_frame_count(media, cancellation)? != Some(i64::from(provenance.frame_count))
    {
        return Ok(None);
    }
    let mut paths = Map::new();
    for (key, path) in [("Standard", &analysis.paths.standard), ("PrioritizeStability", &analysis.paths.prioritize_stability)] {
        if let Some(path) = path {
            paths.insert(key.into(), Value::from(base64_encode(&pack(path, cancellation)?)));
        }
    }
    let mut bundle = Map::new();
    bundle.insert("Provenance".into(), provenance.to_json());
    bundle.insert("Geometry".into(), geometry.for_portable().to_json());
    bundle.insert("Paths".into(), Value::Object(paths));
    Ok(Some(Value::Object(bundle)))
}

/// The stabilization a portable file brought (`PortableStabilizationBundle`, restored).
#[derive(Clone, Debug, PartialEq)]
pub struct PortableStabilization {
    pub provenance: StabilizationProvenance,
    pub geometry: Option<StabilizationGeometry>,
    pub paths: StabilizationPaths,
}

/// `ReadPortableStabilization`, for a bundle that passed `ValidatePortableStabilization`.
/// `Ok(None)` when the bundle is of another revision or does not cover the clip.
pub fn read_portable_stabilization(
    bundle: Option<&Value>,
    media: &MediaInfo,
    cancellation: &CancellationToken,
) -> Result<Option<PortableStabilization>, String> {
    let invalid = || "The clip edits contain an invalid stabilization bundle.".to_owned();
    let Some(bundle) = bundle else { return Ok(None) };
    let object = bundle.as_object().ok_or_else(invalid)?;
    let provenance = StabilizationProvenance::from_json(object.get("Provenance")).ok().flatten().ok_or_else(invalid)?;
    if provenance.revision != STABILIZATION_ANALYSIS_REVISION
        || read_portable_stabilization_frame_count(media, cancellation)? != Some(i64::from(provenance.frame_count))
    {
        return Ok(None);
    }

    let frame_count = usize::try_from(provenance.frame_count).map_err(|_| invalid())?;
    let mut paths = StabilizationPaths::default();
    for (key, payload) in object.get("Paths").and_then(Value::as_object).ok_or_else(invalid)? {
        let payload = payload.as_str().and_then(base64_decode).ok_or_else(invalid)?;
        let has_mask = payload.len() != frame_count * ROTATION_BYTES;
        if payload.len() != frame_count * ROTATION_BYTES * if has_mask { 2 } else { 1 } {
            return Err("The stabilization data length does not match its frame count.".to_owned());
        }
        let mut values = payload.chunks_exact(8).map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap_or([0; 8])));
        let mut read = || -> Result<Rotation, String> {
            let (yaw, pitch, roll) = (values.next().unwrap_or(f64::NAN), values.next().unwrap_or(f64::NAN), values.next().unwrap_or(f64::NAN));
            if !yaw.is_finite() || !pitch.is_finite() || !roll.is_finite() || yaw.abs() > 180.000001 || pitch.abs() > 90.000001 || roll.abs() > 180.000001 {
                return Err("The stabilization data contain an invalid rotation.".to_owned());
            }
            Ok(Rotation::new(yaw, pitch, roll))
        };
        let mut picture = Vec::with_capacity(frame_count);
        let mut mask = has_mask.then(|| Vec::with_capacity(frame_count));
        for frame in 0..frame_count {
            if frame & 4095 == 0 {
                check_canceled(cancellation)?;
            }
            picture.push(read()?);
            if let Some(mask) = &mut mask {
                mask.push(read()?);
            }
        }
        let path = StabilizationPath::new(0, &picture, mask.as_deref()).map_err(|error| error.to_string())?;
        match key.as_str() {
            "Standard" | "0" => paths.standard = Some(path),
            "PrioritizeStability" | "1" => paths.prioritize_stability = Some(path),
            _ => return Err(invalid()),
        }
    }
    let geometry = StabilizationGeometry::from_json(object.get("Geometry")).map_err(|()| invalid())?;
    Ok(Some(PortableStabilization { provenance, geometry, paths }))
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use doublefish_core::api::Rational;

    pub fn eye(seed: f64) -> FactoryEyeModel {
        FactoryEyeModel::new(3072.125 + seed, 1024.5, 900.25, 1.015625, 1.0234375, 0.1875, 0.3125, -0.0625)
    }

    pub fn lens() -> FactoryLensModel {
        FactoryLensModel {
            lens_name: "RF5.2mm F2.8 L DUAL FISHEYE".into(),
            source: CalibrationSource::ClipMetadata,
            frame_width_pixels: 8192,
            frame_height_pixels: 4096,
            fov_degrees: 190.0,
            left_eye: eye(0.0),
            right_eye: eye(-2000.0),
            ..FactoryLensModel::default()
        }
    }

    pub fn media(frames: u32) -> MediaInfo {
        MediaInfo {
            path: "clip.mp4".into(),
            width: 8192,
            height: 4096,
            video_codec: "hevc".into(),
            frame_rate: Rational::new(30000, 1001),
            duration: TimeSpan::from_seconds(f64::from(frames) * 1001.0 / 30000.0),
            reported_video_frame_count: Some(frames),
            has_matching_video_frame_rates: true,
            ..MediaInfo::default()
        }
    }

    pub fn path(frames: usize, first: i64, mask: bool, step: f64) -> StabilizationPath {
        let picture: Vec<Rotation> = (0..frames).map(|frame| Rotation::new(frame as f64 * step, -0.30000000000000004, 0.0)).collect();
        let masks: Vec<Rotation> = (0..frames).map(|frame| Rotation::new(0.0, frame as f64 * step * 0.5, 1e-7)).collect();
        StabilizationPath::new(first, &picture, mask.then_some(masks.as_slice())).unwrap()
    }

    /// The output of `System.Text.Json` on .NET 10 for these values (printed by a C# program).
    #[test]
    fn doubles_and_strings_are_written_like_system_text_json() {
        let numbers = [
            (0.0, "0"),
            (-0.0, "-0"),
            (1.0, "1"),
            (1.5, "1.5"),
            (0.1, "0.1"),
            (1e-5, "1E-05"),
            (0.0001, "0.0001"),
            (0.00012345, "0.00012345"),
            (1e14, "100000000000000"),
            (1e15, "1000000000000000"),
            (1e16, "10000000000000000"),
            (1e17, "1E+17"),
            (9.9e16, "99000000000000000"),
            (99999999999999990.0, "99999999999999980"),
            (12345678901234567.0, "12345678901234568"),
            (0.00099, "0.00099"),
            (9.999e-5, "9.999E-05"),
            (1.2345678901234568e17, "1.2345678901234568E+17"),
            (123456789012345.6, "123456789012345.6"),
            (1234567890123456.7, "1234567890123456.8"),
            (-2.5e-7, "-2.5E-07"),
            (5e-324, "5E-324"),
            (1.7976931348623157e308, "1.7976931348623157E+308"),
            (190.0, "190"),
            (0.2345678901234567, "0.2345678901234567"),
            (1e21, "1E+21"),
            (100.0, "100"),
            (12345678.9, "12345678.9"),
        ];
        for (value, expected) in numbers {
            assert_eq!(dotnet_double(value), expected);
        }
        assert_eq!(
            dotnet_json_string("RF5.2mm F2.8 L DUAL FISHEYE \"q\" \\ / <a> & ' + ` é \u{2019} \t\n \u{1} \u{1F600} ~"),
            "\"RF5.2mm F2.8 L DUAL FISHEYE \\u0022q\\u0022 \\\\ / \\u003Ca\\u003E \\u0026 \\u0027 \\u002B \\u0060 \\u00E9 \\u2019 \\t\\n \\u0001 \\uD83D\\uDE00 ~\""
        );
    }

    #[test]
    fn time_spans_are_written_like_system_text_json() {
        for (ticks, text) in [(0, "00:00:00"), (15_000_000, "00:00:01.5000000"), (36_001_234_567, "01:00:00.1234567"), (1_080_000_000_000, "1.06:00:00")] {
            assert_eq!(format_time_span(TimeSpan::from_ticks(ticks)), text);
            assert_eq!(time_span_from_json(Some(&Value::from(text))), Ok(Some(TimeSpan::from_ticks(ticks))));
        }
        assert_eq!(time_span_to_json(None), Value::Null);
        assert_eq!(time_span_from_json(Some(&Value::from(3))), Err(()));
    }

    #[test]
    fn base64_is_the_dotnet_one() {
        for (bytes, text) in [(&b""[..], ""), (b"A", "QQ=="), (b"AB", "QUI="), (b"ABC", "QUJD"), (&[1, 2, 3, 255][..], "AQID/w==")] {
            assert_eq!(base64_encode(bytes), text);
            assert_eq!(base64_decode(text).as_deref(), Some(bytes));
        }
        assert_eq!(base64_decode("QQ="), None);
        assert_eq!(base64_decode("Q=Q="), None);
        assert_eq!(base64_decode("QUJD===="), None);
    }

    #[test]
    fn paths_round_trip_and_refuse_what_the_csharp_refuses() {
        let paths = StabilizationPaths { standard: Some(path(3, 0, false, 0.1)), prioritize_stability: Some(path(3, 0, true, 0.2)) };
        let json = paths.to_json();
        assert_eq!(json["Standard"]["FirstFrame"], 0);
        assert_eq!(json["Standard"]["MaskRotations"], Value::Null);
        assert_eq!(json["Standard"]["Rotations"][1]["PitchDegrees"], -0.30000000000000004);
        assert_eq!(json["PrioritizeStability"]["MaskRotations"].as_array().map(Vec::len), Some(3));
        assert_eq!(StabilizationPaths::from_json(Some(&json)), Some(paths.clone()));
        // Through text, as a file.
        let reread: Value = serde_json::from_str(&json.to_string()).unwrap();
        assert_eq!(StabilizationPaths::from_json(Some(&reread)), Some(paths));

        assert_eq!(StabilizationPaths::from_json(Some(&serde_json::json!({}))), Some(StabilizationPaths::default()));
        assert_eq!(StabilizationPaths::from_json(None), None);
        for broken in [
            serde_json::json!({ "Other": { "FirstFrame": 0, "Rotations": [{}] } }),
            serde_json::json!({ "Standard": null }),
            serde_json::json!({ "Standard": { "FirstFrame": 0, "Rotations": [] } }),
            serde_json::json!({ "Standard": { "FirstFrame": -1, "Rotations": [{}] } }),
            serde_json::json!({ "Standard": { "FirstFrame": 0, "Rotations": [{}], "MaskRotations": [{}, {}] } }),
            serde_json::json!({ "Standard": { "FirstFrame": 0, "Rotations": [{}] }, "0": { "FirstFrame": 0, "Rotations": [{}] } }),
        ] {
            assert_eq!(StabilizationPaths::from_json(Some(&broken)), None, "{broken}");
        }
    }

    #[test]
    fn a_saved_alignment_is_restored_on_the_factory_lens() {
        // Synthetic fit in the saved Parallax format. The eyes are deliberately different.
        let json = serde_json::json!({
            "LeftEye":{"CenterXPixels":3072.125,"CenterYPixels":1024.5,"Radius90Pixels":900.25,"MagnifyHorizontal":1.015625,"MagnifyVertical":1.0234375,"YawDegrees":0.1875,"PitchDegrees":0.3125,"RollDegrees":-0.0625},
            "RightEye":{"CenterXPixels":1025.75,"CenterYPixels":1020.25,"Radius90Pixels":900.25,"MagnifyHorizontal":1.015625,"MagnifyVertical":1.0234375,"YawDegrees":-0.125,"PitchDegrees":0.3125,"RollDegrees":-0.0625},
            "UsesReferenceGeometry":true,"MatchedFeatures":24,"BeforeDegrees":0.75,"AfterDegrees":0.125,
            "Quality":{"SourceFrame":18,"PassedGate":true,"DetectionRatio":0.8,"Score":1.25,"ReprojectionErrorPixels":0.375},
            "AnalysisVersion":12
        });
        let saved = SavedParallax::from_json(Some(&json)).unwrap().unwrap();
        assert_eq!(saved.to_json(), json, "written back member for member");
        assert_eq!((saved.matched_features, saved.analysis_version), (24, 12));

        let factory = lens();
        let result = saved.restore(&factory).unwrap();
        assert_eq!(result.lens_model.left_eye.center_x_pixels, 3072.125);
        assert_eq!(result.lens_model.right_eye.yaw_degrees, -0.125);
        assert!(result.lens_model.has_reference_parallax_correction);
        assert_eq!(result.lens_model.lens_name, factory.lens_name, "the rest is the factory lens");
        assert_eq!(result.reference_quality.unwrap().source_frame, 18);
        assert_eq!(SavedParallax::capture(&result), saved);

        let without_radius = SavedParallax { left_eye: Some(FactoryEyeModel { radius_90_pixels: 0.0, ..eye(0.0) }), ..saved.clone() };
        assert_eq!(without_radius.restore(&factory), None);
        assert_eq!(SavedParallax { right_eye: None, ..saved.clone() }.restore(&factory), None);
        assert_eq!(SavedParallax { matched_features: -1, ..saved }.restore(&factory), None);
        assert_eq!(SavedParallax::from_json(Some(&Value::Null)), Ok(None));
        assert_eq!(SavedParallax::from_json(Some(&Value::from(1))), Err(()));
        // The eyes are missing: read, but not restorable.
        let partial = SavedParallax::from_json(Some(&serde_json::json!({ "MatchedFeatures": 3 }))).unwrap().unwrap();
        assert_eq!(partial.restore(&factory), None);
    }

    #[test]
    fn geometry_tells_a_changed_raw_table_from_a_changed_lens() {
        let lens = lens();
        let geometry = StabilizationGeometry::from(None, Some(&lens)).unwrap();
        assert_eq!((geometry.left, geometry.right, geometry.analysis_version), (lens.left_eye, lens.right_eye, 0));
        assert_eq!(StabilizationGeometry::from(None, None), None);
        assert_eq!(StabilizationGeometry::from_json(Some(&geometry.to_json())), Ok(Some(geometry.clone())));
        assert_eq!(StabilizationGeometry::from_json(Some(&serde_json::json!({ "Left": {}, "Right": null, "AnalysisVersion": 5 }))), Ok(None));

        let local = StabilizationGeometry { analysis_version: -1, ..geometry.clone() };
        let with_model = StabilizationGeometry { analysis_version: i32::MIN | 0x123_4567, ..geometry.clone() };
        let mp4 = StabilizationGeometry { analysis_version: 5, ..geometry.clone() };
        assert!(local.has_different_r5c_raw_table(&with_model) && with_model.has_different_r5c_raw_table(&local));
        assert!(geometry.has_different_r5c_raw_table(&local), "a stored version 0 against a table");
        assert!(!local.has_different_r5c_raw_table(&local));
        assert!(!mp4.has_different_r5c_raw_table(&local) && !local.has_different_r5c_raw_table(&mp4));
        let other_lens = StabilizationGeometry { left: eye(1.0), ..with_model.clone() };
        assert!(!local.has_different_r5c_raw_table(&other_lens));
        assert_eq!(with_model.for_portable().analysis_version, 0);
        assert_eq!(mp4.for_portable(), mp4);
    }

    #[test]
    fn provenance_ties_paths_to_the_revision_the_detection_and_the_geometry() {
        let (media, lens) = (media(4), lens());
        let whole = StabilizationPaths { standard: Some(path(4, 0, false, 0.1)), prioritize_stability: Some(path(4, 0, true, 0.2)) };
        let provenance = StabilizationProvenance::capture(&media, &lens, StabilizationDetectionMode::PrioritizeAccuracy, &whole).unwrap();
        assert_eq!((provenance.revision, provenance.frame_count, provenance.detection), (1, 4, 1));
        assert_eq!(provenance.geometry_sha256.len(), 64);
        assert!(provenance.matches(&media, &lens, StabilizationDetectionMode::PrioritizeAccuracy));
        assert!(!provenance.matches(&media, &lens, StabilizationDetectionMode::PrioritizeSpeed));
        let moved = FactoryLensModel { left_eye: eye(0.5), ..lens.clone() };
        assert!(!provenance.matches(&media, &moved, StabilizationDetectionMode::PrioritizeAccuracy));
        assert!(!StabilizationProvenance { revision: 2, ..provenance.clone() }.matches(&media, &lens, StabilizationDetectionMode::PrioritizeAccuracy));
        assert_eq!(StabilizationProvenance::from_json(Some(&provenance.to_json())), Ok(Some(provenance)));

        // A trimmed analysis, one strength, or different lengths have no provenance.
        let speed = StabilizationDetectionMode::PrioritizeSpeed;
        let late = StabilizationPaths { standard: Some(path(4, 2, false, 0.1)), prioritize_stability: Some(path(4, 2, false, 0.1)) };
        assert_eq!(StabilizationProvenance::capture(&media, &lens, speed, &late), None);
        let one = StabilizationPaths { standard: Some(path(4, 0, false, 0.1)), prioritize_stability: None };
        assert_eq!(StabilizationProvenance::capture(&media, &lens, speed, &one), None);
        let uneven = StabilizationPaths { standard: Some(path(4, 0, false, 0.1)), prioritize_stability: Some(path(3, 0, false, 0.1)) };
        assert_eq!(StabilizationProvenance::capture(&media, &lens, speed, &uneven), None);
        assert!(covers_whole_clip(&whole, 4) && !covers_whole_clip(&whole, 5) && !covers_whole_clip(&late, 4));
    }

    #[test]
    fn the_geometry_json_has_the_members_of_the_csharp_object_in_order() {
        let json = stabilization_geometry_json(&media(4), &lens());
        assert!(json.starts_with("{\"Numerator\":30000,\"Denominator\":1001,\"Transfer\":null,\"FrameWidthPixels\":8192,\"FrameHeightPixels\":4096,\"LensName\":\"RF5.2mm F2.8 L DUAL FISHEYE\",\"Source\":0,\"IsSingleFisheye\":false,"), "{json}");
        assert!(json.contains("\"HasCanonParallaxCorrection\":false,\"FovDegrees\":190,"), "{json}");
        assert!(json.contains("\"LeftEye\":{\"CenterXPixels\":3072.125,\"CenterYPixels\":1024.5,"), "{json}");
        assert!(json.ends_with(",\"Distortion\":[0,0,0,0,0,0],\"LeftShiftX\":0,\"LeftShiftY\":0,\"RightShiftX\":0,\"RightShiftY\":0}"), "{json}");
        let parsed: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.as_object().unwrap().len(), 21);
        // SHA-256 of the independently serialized synthetic record, including field order.
        assert_eq!(stabilization_geometry_hash(&media(4), &lens()), "9C910CED66E7A2B61B5AC943A96F96533997BD9F04915B35859B94EAD3F12EA8");
    }

    /// Compare byte-for-byte with independently recorded reference results. Each item in the
    /// external JSON array has a clip path relative to the reference, a hash, a frame count,
    /// and optionally the expected serialized geometry string.
    #[test]
    fn the_geometry_hash_of_the_sample_clips_is_the_csharp_one() {
        let Some(reference) = std::env::var_os("DOUBLEFISH_TEST_GEOMETRY_REFERENCE") else {
            println!("Geometry reference comparison skipped: set DOUBLEFISH_TEST_GEOMETRY_REFERENCE.");
            return;
        };
        let reference = std::path::Path::new(&reference);
        let bytes = std::fs::read(reference).expect("cannot read DOUBLEFISH_TEST_GEOMETRY_REFERENCE");
        let samples: Vec<Value> = serde_json::from_slice(&bytes).expect("expected a JSON array of geometry references");
        assert!(!samples.is_empty(), "expected at least one geometry reference");
        if doublefish_core::ffmpeg::ffmpeg_installation::try_locate().is_none() {
            println!("Geometry reference comparison skipped: FFmpeg is unavailable.");
            return;
        }
        for (index, sample) in samples.iter().enumerate() {
            let path = reference.parent().unwrap().join(sample["clip"].as_str().expect("missing clip path"));
            assert!(path.is_file(), "missing clip for geometry reference {index}");
            let hash = sample["hash"].as_str().expect("missing reference hash");
            let frames = sample["frames"].as_i64().expect("missing reference frame count");
            let clip = crate::clip::open(&path.to_string_lossy(), None, &CancellationToken::none()).unwrap();
            let lens = clip.calibration.model.as_ref().expect("the sample carries its lens data");
            if let Some(geometry) = sample.get("geometry") {
                let expected = geometry.as_str().expect("expected a serialized geometry string");
                assert!(stabilization_geometry_json(&clip.media, lens) == expected, "geometry differs for reference {index}");
            }
            assert!(stabilization_geometry_hash(&clip.media, lens) == hash, "hash differs for reference {index}");
            assert_eq!(read_portable_stabilization_frame_count(&clip.media, &CancellationToken::none()), Ok(Some(frames)));
        }
    }

    #[test]
    fn a_portable_bundle_carries_both_paths_and_is_refused_for_another_clip() {
        let (media, lens) = (media(5), lens());
        let none = CancellationToken::none();
        let speed = StabilizationDetectionMode::PrioritizeSpeed;
        let paths = StabilizationPaths { standard: Some(path(5, 0, false, 0.25)), prioritize_stability: Some(path(5, 0, true, 0.5)) };
        let analysis = TrackedAnalysis {
            geometry: Some(StabilizationGeometry { analysis_version: -1, ..StabilizationGeometry::from(None, Some(&lens)).unwrap() }),
            provenance: StabilizationProvenance::capture(&media, &lens, speed, &paths),
            paths: paths.clone(),
            ..TrackedAnalysis::default()
        };
        let bundle = capture_portable_stabilization(&analysis, speed, &media, Some(&lens), &none).unwrap().unwrap();
        assert_eq!(crate::portable_clip_edits::validate_portable_stabilization(&bundle), Ok(()));
        assert_eq!(bundle["Geometry"]["AnalysisVersion"], 0, "a table version does not travel");
        assert_eq!(bundle["Paths"]["Standard"].as_str().map(str::len), Some(5 * 24 / 3 * 4));
        assert_eq!(bundle["Paths"]["PrioritizeStability"].as_str().map(str::len), Some(2 * 5 * 24 / 3 * 4));

        let restored = read_portable_stabilization(Some(&bundle), &media, &none).unwrap().unwrap();
        assert_eq!(restored.paths, paths);
        assert_eq!(Some(&restored.provenance), analysis.provenance.as_ref());
        assert_eq!(restored.geometry, analysis.geometry.as_ref().map(StabilizationGeometry::for_portable));

        // Another number of frames: nothing to capture, nothing to restore.
        assert_eq!(read_portable_stabilization(Some(&bundle), &self::media(6), &none), Ok(None));
        assert_eq!(capture_portable_stabilization(&analysis, speed, &self::media(6), Some(&lens), &none), Ok(None));
        assert_eq!(capture_portable_stabilization(&analysis, StabilizationDetectionMode::PrioritizeAccuracy, &media, Some(&lens), &none), Ok(None));
        assert_eq!(capture_portable_stabilization(&analysis, speed, &media, None, &none), Ok(None));
        let without_provenance = TrackedAnalysis { provenance: None, ..analysis.clone() };
        assert_eq!(capture_portable_stabilization(&without_provenance, speed, &media, Some(&lens), &none), Ok(None));

        // A rotation outside the range of an angle.
        let mut bytes = base64_decode(bundle["Paths"]["Standard"].as_str().unwrap()).unwrap();
        bytes[..8].copy_from_slice(&181.0_f64.to_le_bytes());
        let mut broken = bundle.clone();
        broken["Paths"]["Standard"] = Value::from(base64_encode(&bytes));
        assert_eq!(
            read_portable_stabilization(Some(&broken), &media, &none),
            Err("The stabilization data contain an invalid rotation.".to_owned())
        );
        let cancelled = doublefish_core::CancellationTokenSource::new();
        cancelled.cancel();
        assert_eq!(read_portable_stabilization(Some(&bundle), &media, &cancelled.token()), Err(CANCELED.to_owned()));
    }

    #[test]
    fn the_analysis_members_of_a_saved_file_round_trip() {
        let (media, lens) = (media(3), lens());
        let paths = StabilizationPaths { standard: Some(path(3, 0, false, 0.1)), prioritize_stability: Some(path(3, 0, true, 0.2)) };
        let analysis = TrackedAnalysis {
            parallax: None,
            analysis_time: Some(TimeSpan::from_ticks(15_000_000)),
            geometry: StabilizationGeometry::from(Some(&media), Some(&lens)),
            provenance: StabilizationProvenance::capture(&media, &lens, StabilizationDetectionMode::PrioritizeSpeed, &paths),
            paths,
            prefer_portable_stabilization: true,
            prefer_portable_parallax: false,
        };
        let mut document = Map::new();
        document.insert("PreferPortableParallax".into(), Value::from(true));
        analysis.write_to(&mut document);
        assert_eq!(document["AnalysisTime"], "00:00:01.5000000");
        assert_eq!(document["PreferPortableStabilization"], true);
        assert!(!document.contains_key("PreferPortableParallax"), "false is left out");
        assert_eq!(document["Parallax"], Value::Null);
        let text = Value::Object(document).to_string();
        let Value::Object(reread) = serde_json::from_str::<Value>(&text).unwrap() else { panic!() };
        assert_eq!(TrackedAnalysis::from_document(&reread, &media, Some(&lens)), Some(analysis));

        // A file without the newer members, as older versions wrote it.
        let Value::Object(old) = serde_json::json!({ "StabilizationPaths": {} }) else { panic!() };
        assert_eq!(TrackedAnalysis::from_document(&old, &media, Some(&lens)), Some(TrackedAnalysis::default()));
        let Value::Object(broken) = serde_json::json!({ "StabilizationPaths": {}, "AnalysisTime": "soon" }) else { panic!() };
        assert_eq!(TrackedAnalysis::from_document(&broken, &media, Some(&lens)), None);
        assert_eq!(TrackedAnalysis::from_document(&Map::new(), &media, Some(&lens)), None, "the paths are required");
    }
}
