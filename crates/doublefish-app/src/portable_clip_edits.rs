//! Port of the document part of `src/DoubleFish.App/MainWindow.PortableClipEdits.cs` and of the
//! checks of `MainWindow.PortableStabilization.cs`: the `.doublefish.json` file that carries the
//! edits of one recording to another computer, and the identity (length and SHA-256) that ties
//! it to the recording's content.
//!
//! The JSON is what `System.Text.Json` writes for the C# `PortableClipEdits` record, so a file
//! saved by either app loads in the other. Two deliberate differences:
//! - This app reads number fields with a decimal point or a decimal comma, so it does not refuse
//!   a file for its `NumericCulture`. It writes the name of the user's regional format there (as
//!   the C# does) and a decimal point in the fields, which the C# reads under every format.
//! - Otherwise as the C#: a file with a stabilization bundle is format version 2 (the bundle is
//!   packed and restored in `saved_analysis.rs`), one without is version 1.

use std::io::Read;

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use doublefish_core::api::{CalibrationSource, ColorTransformKind};
use doublefish_core::CancellationToken;

use crate::clip::{OpenedClip, SAVED_SIDECAR_CALIBRATION_KEY};
use crate::clip_edits::{to_hex_string, ClipEdits};

pub const LEGACY_PORTABLE_CLIP_EDITS_VERSION: i64 = 1;
pub const PORTABLE_CLIP_EDITS_VERSION: i64 = 2;
const MAXIMUM_LEGACY_PORTABLE_CLIP_EDITS_BYTES: u64 = 1024 * 1024;
const MAXIMUM_PORTABLE_CLIP_EDITS_BYTES: u64 = 64 * 1024 * 1024;
pub const PORTABLE_CLIP_EDITS_EXTENSION: &str = ".doublefish.json";
const MAXIMUM_PORTABLE_STABILIZATION_FRAMES: i64 = 500_000;
const ROTATION_BYTES: i64 = 3 * 8;
const TICKS_PER_SECOND: i64 = 10_000_000;

pub const CANCELED: &str = "The operation was canceled.";

/// `PortableClipEditsSizeLimit`.
pub fn size_limit(version: i64) -> u64 {
    if version == LEGACY_PORTABLE_CLIP_EDITS_VERSION { MAXIMUM_LEGACY_PORTABLE_CLIP_EDITS_BYTES } else { MAXIMUM_PORTABLE_CLIP_EDITS_BYTES }
}

/// `PortableContentIdentity`: the length and SHA-256 of a file's content.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortableContentIdentity {
    pub length: i64,
    pub sha256: String,
}

impl PortableContentIdentity {
    pub fn is_valid(&self) -> bool {
        self.length > 0 && self.sha256.len() == 64 && self.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    }

    /// `ReadPortableIdentityAsync`: reads the whole file. Blocking; for a worker thread.
    pub fn read(path: &str, cancellation: &CancellationToken) -> Result<PortableContentIdentity, String> {
        let mut file = std::fs::File::open(path).map_err(|error| error.to_string())?;
        let mut hash = Sha256::new();
        let mut buffer = vec![0_u8; 1024 * 1024];
        let mut length: i64 = 0;
        loop {
            if cancellation.is_cancellation_requested() {
                return Err(CANCELED.to_owned());
            }
            let count = file.read(&mut buffer).map_err(|error| error.to_string())?;
            if count == 0 {
                break;
            }
            hash.update(&buffer[..count]);
            length += count as i64;
        }
        Ok(PortableContentIdentity { length, sha256: to_hex_string(&hash.finalize()) })
    }

    fn from_json(value: &Value) -> Option<PortableContentIdentity> {
        let object = value.as_object()?;
        Some(PortableContentIdentity {
            length: object.get("Length")?.as_i64()?,
            sha256: object.get("Sha256").and_then(Value::as_str).unwrap_or_default().to_owned(),
        })
    }

    fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("Length".into(), Value::from(self.length));
        object.insert("Sha256".into(), Value::from(self.sha256.as_str()));
        Value::Object(object)
    }
}

/// A `TimeSpan` in the form `System.Text.Json` writes (`[-][d.]hh:mm:ss[.fffffff]`), as ticks.
pub fn parse_time_span(text: &str) -> Option<i64> {
    let (negative, text) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let mut parts = text.split(':');
    let (first, minutes, last) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let (days, hours) = match first.split_once('.') {
        Some((days, hours)) => (days.parse::<i64>().ok()?, hours),
        None => (0, first),
    };
    let (seconds, fraction) = match last.split_once('.') {
        Some((seconds, fraction)) if !fraction.is_empty() && fraction.len() <= 7 && fraction.bytes().all(|byte| byte.is_ascii_digit()) => {
            (seconds, fraction.parse::<i64>().ok()? * 10_i64.pow(7 - fraction.len() as u32))
        }
        Some(_) => return None,
        None => (last, 0),
    };
    let digits = |text: &str, maximum: i64| text.parse::<i64>().ok().filter(|value| text.len() <= 2 && !text.is_empty() && (0..=maximum).contains(value));
    let (hours, minutes, seconds) = (digits(hours, 23)?, digits(minutes, 59)?, digits(seconds, 59)?);
    let ticks = days.checked_mul(86_400)?.checked_add(hours * 3600 + minutes * 60 + seconds)?.checked_mul(TICKS_PER_SECOND)?.checked_add(fraction)?;
    Some(if negative { -ticks } else { ticks })
}

/// `PortableClipEdits`: the document of a `.doublefish.json` file.
#[derive(Clone, Debug, PartialEq)]
pub struct PortableClipEdits {
    pub version: i64,
    pub source: PortableContentIdentity,
    pub numeric_culture: String,
    /// `None` when the file's settings cannot be restored.
    pub settings: Option<ClipEdits>,
    /// The key in the file is `CanonSidecar`.
    pub reference_sidecar: Option<PortableContentIdentity>,
    /// `AnalysisTime`: null or a time span, as JSON.
    pub analysis_time: Value,
    /// `SavedParallax`, as JSON.
    pub parallax: Value,
    /// `PortableStabilizationBundle`, as JSON.
    pub stabilization: Option<Value>,
}

impl PortableClipEdits {
    /// Reads the text of a file. The error is the message for the status line.
    pub fn from_json(text: &str) -> Result<PortableClipEdits, String> {
        let value: Value = serde_json::from_str(text).map_err(|error| format!("The file is not a clip edits document. {error}"))?;
        let object = value.as_object().ok_or("The file is not a clip edits document.")?;
        let required = |key: &str| object.get(key).ok_or_else(|| format!("The clip edits file has no {key}."));
        let invalid = || "The clip edits file has invalid settings.".to_owned();
        Ok(PortableClipEdits {
            version: required("Version")?.as_i64().ok_or_else(invalid)?,
            source: PortableContentIdentity::from_json(required("Source")?).ok_or_else(invalid)?,
            numeric_culture: required("NumericCulture")?.as_str().unwrap_or_default().to_owned(),
            settings: ClipEdits::from_json(required("Settings")?),
            reference_sidecar: match object.get("CanonSidecar").filter(|value| !value.is_null()) {
                None => None,
                Some(value) => Some(PortableContentIdentity::from_json(value).ok_or_else(invalid)?),
            },
            analysis_time: object.get("AnalysisTime").cloned().unwrap_or(Value::Null),
            parallax: object.get("Parallax").cloned().unwrap_or(Value::Null),
            stabilization: object.get("Stabilization").filter(|value| !value.is_null()).cloned(),
        })
    }

    pub fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("Version".into(), Value::from(self.version));
        object.insert("Source".into(), self.source.to_json());
        object.insert("NumericCulture".into(), Value::from(self.numeric_culture.as_str()));
        object.insert("Settings".into(), self.settings.as_ref().map_or(Value::Null, |settings| Value::Object(settings.to_json())));
        object.insert("CanonSidecar".into(), self.reference_sidecar.as_ref().map_or(Value::Null, PortableContentIdentity::to_json));
        object.insert("AnalysisTime".into(), self.analysis_time.clone());
        object.insert("Parallax".into(), self.parallax.clone());
        if let Some(stabilization) = &self.stabilization {
            object.insert("Stabilization".into(), stabilization.clone());
        }
        Value::Object(object)
    }

    /// `ValidatePortableSettings`, for the clip that is open.
    pub fn validate(&self, clip: &OpenedClip) -> Result<(), String> {
        if self.version != LEGACY_PORTABLE_CLIP_EDITS_VERSION && self.version != PORTABLE_CLIP_EDITS_VERSION {
            return Err("This version of DoubleFish cannot read the clip edits format.".to_owned());
        }
        if (self.version == PORTABLE_CLIP_EDITS_VERSION) != self.stabilization.is_some() {
            return Err("The stabilization bundle does not match the clip edits format.".to_owned());
        }
        if let Some(stabilization) = &self.stabilization {
            validate_portable_stabilization(stabilization)?;
        }

        let invalid = || "The clip edits file has invalid settings.".to_owned();
        let settings = self.settings.as_ref().ok_or_else(invalid)?;
        let analysis_time = match &self.analysis_time {
            Value::Null => None,
            Value::String(text) => Some(parse_time_span(text).ok_or_else(invalid)?),
            _ => return Err(invalid()),
        };
        if !self.source.is_valid()
            || self.reference_sidecar.as_ref().is_some_and(|sidecar| !sidecar.is_valid())
            || !settings.playhead_seconds.is_finite()
            || settings.playhead_seconds < 0.0
            || settings.raw_development.as_ref().is_some_and(|raw| !clip.is_cinema_raw || raw.validate().iter().any(|problem| problem.is_error()))
            || analysis_time.is_some_and(|ticks| ticks < 0 || ticks > clip.media.duration.ticks())
            || (settings.calibration_label == SAVED_SIDECAR_CALIBRATION_KEY && self.reference_sidecar.is_none())
        {
            return Err(invalid());
        }

        if let Some(colour) = &settings.colour {
            let transform = &colour.transform;
            if !colour.lut_path.is_empty()
                || transform.custom_cube_lut_path.is_some()
                || transform.kind == ColorTransformKind::CustomCubeLut
            {
                return Err("Portable clip edits support source colour and built-in transforms.".to_owned());
            }
        }

        if !self.parallax.is_null() {
            let from_clip = clip.camera_attitude_source().is_some_and(|factory| factory.source == CalibrationSource::ClipMetadata);
            if analysis_time.is_none() || !from_clip || !valid_saved_parallax(&self.parallax) {
                return Err("The clip edits contain invalid alignment data.".to_owned());
            }
        }
        Ok(())
    }
}

/// The checks of `SavedParallax.Restore` that need no lens model.
fn valid_saved_parallax(parallax: &Value) -> bool {
    let Some(object) = parallax.as_object() else { return false };
    let valid_eye = |key: &str| {
        object.get(key).and_then(Value::as_object).is_some_and(|eye| {
            ["Radius90Pixels", "MagnifyHorizontal", "MagnifyVertical"]
                .iter()
                .all(|member| eye.get(*member).and_then(Value::as_f64).is_some_and(|value| value > 0.0))
        })
    };
    valid_eye("LeftEye") && valid_eye("RightEye") && object.get("MatchedFeatures").and_then(Value::as_i64).unwrap_or(0) >= 0
}

/// The byte count of a Base64 text (`byte[]` in `System.Text.Json`), without decoding it.
fn base64_length(text: &str) -> Option<i64> {
    if text.len() % 4 != 0 {
        return None;
    }
    let padding = text.bytes().rev().take_while(|byte| *byte == b'=').count();
    (padding <= 2).then(|| (text.len() / 4 * 3 - padding) as i64)
}

/// `ValidatePortableStabilization`.
pub fn validate_portable_stabilization(bundle: &Value) -> Result<(), String> {
    let invalid = || "The clip edits contain an invalid stabilization bundle.".to_owned();
    let object = bundle.as_object().ok_or_else(invalid)?;
    let provenance = object.get("Provenance").and_then(Value::as_object).ok_or_else(invalid)?;
    let frame_count = provenance.get("FrameCount").and_then(Value::as_i64).unwrap_or(0);
    let identity = provenance.get("GeometrySha256").and_then(Value::as_str).unwrap_or_default();
    let geometry = object.get("Geometry").and_then(Value::as_object);
    let paths = object.get("Paths").and_then(Value::as_object).ok_or_else(invalid)?;
    if provenance.get("Revision").and_then(Value::as_i64).unwrap_or(0) <= 0
        || !(1..=MAXIMUM_PORTABLE_STABILIZATION_FRAMES).contains(&frame_count)
        || identity.len() != 64
        || !identity.bytes().all(|byte| byte.is_ascii_hexdigit())
        || !matches!(provenance.get("Detection").and_then(Value::as_i64), Some(0 | 1))
        || !geometry.is_some_and(|geometry| ["Left", "Right"].iter().all(|eye| geometry.get(*eye).is_some_and(Value::is_object)))
        || paths.len() != 2
        || !paths.contains_key("Standard")
        || !paths.contains_key("PrioritizeStability")
    {
        return Err(invalid());
    }

    let picture_bytes = frame_count * ROTATION_BYTES;
    for payload in paths.values() {
        let length = payload.as_str().and_then(base64_length);
        if length != Some(picture_bytes) && length != Some(2 * picture_bytes) {
            return Err("The stabilization data length does not match its frame count.".to_owned());
        }
    }
    Ok(())
}

/// `ValidatePortableFilePath`.
pub fn validate_portable_file_path(file_path: &str, source_path: &str) -> Result<(), String> {
    let full = std::path::absolute(file_path).map_or_else(|_| file_path.to_owned(), |path| path.to_string_lossy().into_owned());
    let matches = |other: &str| full.to_lowercase() == other.to_lowercase();
    if !full.to_lowercase().ends_with(PORTABLE_CLIP_EDITS_EXTENSION) || matches(source_path) || matches(&format!("{source_path}.XML")) {
        return Err("Choose a separate .doublefish.json file.".to_owned());
    }
    Ok(())
}

/// Reads and parses a `.doublefish.json` file, with the size limits of `LoadPortableClipEditsAsync`.
pub fn read_document(path: &str) -> Result<PortableClipEdits, String> {
    let length = std::fs::metadata(path).map_err(|error| error.to_string())?.len();
    if length == 0 || length > MAXIMUM_PORTABLE_CLIP_EDITS_BYTES {
        return Err("The clip edits file size is invalid.".to_owned());
    }
    let text = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
    let document = PortableClipEdits::from_json(text.strip_prefix('\u{feff}').unwrap_or(&text))?;
    if length > size_limit(document.version) {
        return Err("The clip edits file size is invalid.".to_owned());
    }
    Ok(document)
}

/// `CultureInfo.CurrentCulture.Name`: the name of the user's regional format, such as `en-US`.
#[cfg(windows)]
pub fn numeric_culture() -> String {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserDefaultLocaleName(locale_name: *mut u16, count: i32) -> i32;
    }
    // LOCALE_NAME_MAX_LENGTH.
    let mut buffer = [0_u16; 85];
    // SAFETY: the buffer is valid for the 85 characters the call is told about.
    let length = unsafe { GetUserDefaultLocaleName(buffer.as_mut_ptr(), buffer.len() as i32) };
    // The count includes the terminating zero.
    if length <= 1 { String::new() } else { String::from_utf16_lossy(&buffer[..length as usize - 1]) }
}

/// The name of the user's regional format, from `LC_ALL`, `LC_NUMERIC` or `LANG`.
#[cfg(not(windows))]
pub fn numeric_culture() -> String {
    let locale = ["LC_ALL", "LC_NUMERIC", "LANG"]
        .iter()
        .filter_map(|variable| std::env::var(variable).ok())
        .find(|value| !value.is_empty())
        .unwrap_or_default();
    culture_name_of_locale(&locale)
}

/// `pl_PL.UTF-8` → `pl-PL`; the C locale → the invariant culture's empty name.
#[cfg_attr(windows, allow(dead_code))]
fn culture_name_of_locale(locale: &str) -> String {
    let name = locale.split(['.', '@']).next().unwrap_or_default();
    if name.is_empty() || name == "C" || name == "POSIX" { String::new() } else { name.replace('_', "-") }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(byte: char) -> PortableContentIdentity {
        PortableContentIdentity { length: 12, sha256: std::iter::repeat_n(byte, 64).collect() }
    }

    #[test]
    fn identity_is_the_length_and_hash_of_the_content() {
        let folder = crate::clip_edits::tests::test_folder("portable-identity");
        let path = folder.join("abc.bin");
        std::fs::write(&path, b"abc").unwrap();
        let read = PortableContentIdentity::read(&path.to_string_lossy(), &CancellationToken::none()).unwrap();
        assert_eq!(read.length, 3);
        assert_eq!(read.sha256, "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD");
        assert!(read.is_valid());
        assert!(!PortableContentIdentity { length: 0, ..read.clone() }.is_valid());
        assert!(!PortableContentIdentity { sha256: "XYZ".into(), ..read }.is_valid());
        assert!(PortableContentIdentity::read(&folder.join("absent").to_string_lossy(), &CancellationToken::none()).is_err());
        let cancelled = doublefish_core::CancellationTokenSource::new();
        cancelled.cancel();
        assert_eq!(PortableContentIdentity::read(&path.to_string_lossy(), &cancelled.token()).unwrap_err(), CANCELED);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn time_spans_parse_like_dotnet() {
        assert_eq!(parse_time_span("00:00:00"), Some(0));
        assert_eq!(parse_time_span("00:00:01.5000000"), Some(15_000_000));
        assert_eq!(parse_time_span("01:02:03.25"), Some((3723 * 4 + 1) * 2_500_000));
        assert_eq!(parse_time_span("1.00:00:00"), Some(864_000_000_000));
        assert_eq!(parse_time_span("-00:00:01"), Some(-10_000_000));
        assert_eq!(parse_time_span("00:61:00"), None);
        assert_eq!(parse_time_span("12"), None);
        assert_eq!(parse_time_span("00:00:00.12345678"), None);
    }

    #[test]
    fn file_path_must_be_a_separate_doublefish_json() {
        let source = std::env::temp_dir().join("clip.mp4").to_string_lossy().into_owned();
        let beside = |name: &str| std::env::temp_dir().join(name).to_string_lossy().into_owned();
        assert_eq!(validate_portable_file_path(&beside("clip.mp4.doublefish.json"), &source), Ok(()));
        assert_eq!(validate_portable_file_path(&beside("EDITS.DoubleFish.JSON"), &source), Ok(()));
        let refused = Err("Choose a separate .doublefish.json file.".to_owned());
        assert_eq!(validate_portable_file_path(&beside("clip.json"), &source), refused);
        assert_eq!(validate_portable_file_path(&source, &source), refused);
        let odd_source = beside("odd.doublefish.json");
        assert_eq!(validate_portable_file_path(&beside("ODD.doublefish.json"), &odd_source), refused);
        assert_eq!(validate_portable_file_path(&beside("odd.doublefish.json.xml"), &odd_source), refused);
    }

    #[test]
    fn stabilization_bundle_is_checked_for_its_shape() {
        let payload = |bytes: usize| Value::from("A".repeat(bytes / 3 * 4));
        let bundle = |frames: i64, standard: Value, stability: Value| {
            serde_json::json!({
                "Provenance": { "Revision": 1, "FrameCount": frames, "Detection": 0, "GeometrySha256": "0".repeat(64) },
                "Geometry": { "Left": {}, "Right": {}, "AnalysisVersion": 0 },
                "Paths": { "Standard": standard, "PrioritizeStability": stability },
            })
        };
        assert_eq!(validate_portable_stabilization(&bundle(2, payload(48), payload(96))), Ok(()));
        assert_eq!(
            validate_portable_stabilization(&bundle(2, payload(48), payload(72))),
            Err("The stabilization data length does not match its frame count.".to_owned())
        );
        let invalid = Err("The clip edits contain an invalid stabilization bundle.".to_owned());
        assert_eq!(validate_portable_stabilization(&bundle(0, payload(0), payload(0))), invalid);
        assert_eq!(validate_portable_stabilization(&bundle(500_001, payload(48), payload(48))), invalid);
        let mut one_path = bundle(2, payload(48), payload(48));
        one_path["Paths"].as_object_mut().unwrap().remove("Standard");
        assert_eq!(validate_portable_stabilization(&one_path), invalid);
        assert_eq!(base64_length("QUJD"), Some(3));
        assert_eq!(base64_length("QUI="), Some(2));
        assert_eq!(base64_length("QQ=="), Some(1));
        assert_eq!(base64_length("QQ="), None);
    }

    #[test]
    fn document_round_trips_and_names_what_is_wrong() {
        let folder = crate::clip_edits::tests::test_folder("portable-document");
        let (session, export) = crate::clip_edits::tests::session_for(&folder.join("clip.mp4"));
        let settings = ClipEdits::capture(&session, &export, &crate::session::ColourModel::default()).unwrap();
        let document = PortableClipEdits {
            version: LEGACY_PORTABLE_CLIP_EDITS_VERSION,
            source: identity('A'),
            numeric_culture: "en-US".into(),
            settings: Some(settings),
            reference_sidecar: None,
            analysis_time: Value::Null,
            parallax: Value::Null,
            stabilization: None,
        };
        let text = document.to_json().to_string();
        assert_eq!(PortableClipEdits::from_json(&text), Ok(document.clone()));
        assert!(document.to_json().get("Stabilization").is_none(), "a missing bundle is left out, as in the C#");
        assert!(text.contains("\"CanonSidecar\":null"));
        assert_eq!(document.validate(&session.clip), Ok(()));

        let check = |change: &dyn Fn(&mut PortableClipEdits)| {
            let mut changed = document.clone();
            change(&mut changed);
            changed.validate(&session.clip).unwrap_err()
        };
        assert_eq!(check(&|document| document.version = 3), "This version of DoubleFish cannot read the clip edits format.");
        assert_eq!(check(&|document| document.version = 2), "The stabilization bundle does not match the clip edits format.");
        let invalid = "The clip edits file has invalid settings.";
        let mut matched = document.clone();
        let gains = doublefish_core::color::eye_match::EyeMatch::new([0.98, 1.02, 1.01]).unwrap();
        matched.settings.as_mut().unwrap().eye_match = Some(gains);
        let mut json = matched.to_json();
        let restored = PortableClipEdits::from_json(&json.to_string()).unwrap();
        assert_eq!(restored, matched);
        assert_eq!(restored.validate(&session.clip), Ok(()));
        for bad in [serde_json::json!([1.0, 1.0]), serde_json::json!([1.0, -1.0, 1.0])] {
            json["Settings"]["EyeMatchGains"] = bad;
            let broken = PortableClipEdits::from_json(&json.to_string()).unwrap();
            assert_eq!(broken.validate(&session.clip).unwrap_err(), invalid);
        }
        assert_eq!(check(&|document| document.source.sha256 = "short".into()), invalid);
        assert_eq!(check(&|document| document.settings = None), invalid);
        assert_eq!(check(&|document| document.settings.as_mut().unwrap().playhead_seconds = -1.0), invalid);
        assert_eq!(check(&|document| document.analysis_time = Value::from("00:00:11")), invalid, "past the end of the clip");
        assert_eq!(check(&|document| document.analysis_time = Value::from("soon")), invalid);
        assert_eq!(
            check(&|document| document.settings.as_mut().unwrap().raw_development = Some(Default::default())),
            invalid,
            "RAW development on a clip that is not Cinema RAW Light"
        );
        assert_eq!(
            check(&|document| {
                let mut colour = crate::clip_edits::ColourEdits::capture(&Default::default());
                colour.lut_path = "local.cube".into();
                document.settings.as_mut().unwrap().colour = Some(colour);
            }),
            "Portable clip edits support source colour and built-in transforms."
        );
        assert_eq!(
            check(&|document| document.parallax = serde_json::json!({ "MatchedFeatures": 3 })),
            "The clip edits contain invalid alignment data."
        );

        assert_eq!(PortableClipEdits::from_json("{}").unwrap_err(), "The clip edits file has no Version.");
        assert!(PortableClipEdits::from_json("not json").unwrap_err().starts_with("The file is not a clip edits document."));
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn culture_names_follow_the_locale() {
        assert_eq!(culture_name_of_locale("pl_PL.UTF-8"), "pl-PL");
        assert_eq!(culture_name_of_locale("en_US"), "en-US");
        assert_eq!(culture_name_of_locale("C"), "");
        assert_eq!(culture_name_of_locale(""), "");
        // Whatever the machine says, it is a culture name or empty.
        assert!(numeric_culture().len() < 85);
    }
}
