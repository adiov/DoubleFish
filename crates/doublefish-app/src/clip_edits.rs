//! Port of `src/DoubleFish.App/MainWindow.ClipEdits.cs`: the edits of each clip, remembered while
//! the app runs and saved when it closes, so they come back when the same source is opened again.
//!
//! One file per source in `<data folder>/clip-edits-v1`, named by the SHA-256 of the upper-cased
//! full source path, with the JSON that `System.Text.Json` writes for the C# `SavedClipEdits`
//! record (property names as they are, enums as numbers, dates as ISO 8601). Both apps read and
//! write the same files: the settings here, the stereo alignment and the stabilization paths with
//! their provenance in `saved_analysis.rs`. Members this app does not know are kept as they were
//! read and written back unchanged.
//!
//! The C# writes number fields with the regional decimal separator. This app writes a decimal
//! point and reads both, so a saved text with a decimal comma is shown with a point; a field the
//! user did not change is written back exactly as it was saved.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use doublefish_core::api::{
    BuiltInColorTransform, CalibrationSource, ColorTransform, ColorTransformKind, FactoryLensModel, LensMaskMode, MediaInfo,
    ProjectionMode, RawColorSpace, RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode, RawWhiteBalanceSample, TheaterCrop,
    TheaterDisplayMode, VideoOutputLayout,
};
use doublefish_core::color::eye_match::EyeMatch;
use doublefish_core::corrections::{automatic_parallax, AutomaticParallaxResult, StabilizationDetectionMode, StabilizationStrength};
use doublefish_core::TimeSpan;
use doublefish_core::ffmpeg::still_image_exporter::StillImageLayout;

use crate::clip::CalibrationChoice;
use crate::export_panel::{ExportLayoutSelection, ExportPanelState};
use crate::saved_analysis::{
    restore_parallax, PortableStabilization, SavedParallax, StabilizationGeometry, StabilizationPaths, StabilizationProvenance,
    TrackedAnalysis, ANALYSIS_KEYS,
};
use crate::session::{AngleField, ClipSession, ColourChoice, ColourModel, EyeFields, COLOURS};

#[path = "legacy_clip_colour.rs"]
mod legacy_clip_colour;
pub(crate) use legacy_clip_colour::restore_clip_colour;

/// The folder of the saved edits inside the data folder (`ClipEditsDirectory`).
pub const CLIP_EDITS_FOLDER_NAME: &str = "clip-edits-v1";
const EYE_MATCH_GAINS: &str = "EyeMatchGains";

const PROJECTIONS: [ProjectionMode; 2] = [ProjectionMode::Fast, ProjectionMode::Precise];
const LENS_MASKS: [LensMaskMode; 4] =
    [LensMaskMode::Automatic, LensMaskMode::Off, LensMaskMode::Feathered, LensMaskMode::HardEdge];
const VIDEO_LAYOUTS: [VideoOutputLayout; 6] = [
    VideoOutputLayout::Stereo180,
    VideoOutputLayout::Stereo360,
    VideoOutputLayout::Mono180,
    VideoOutputLayout::Mono360,
    VideoOutputLayout::StereoTheater,
    VideoOutputLayout::MonoTheater,
];
const THEATER_CROPS: [TheaterCrop; 7] = [
    TheaterCrop::Wide,
    TheaterCrop::Tall,
    TheaterCrop::Square,
    TheaterCrop::Standard,
    TheaterCrop::Portrait,
    TheaterCrop::PortraitClassic,
    TheaterCrop::Uncropped,
];
const THEATER_MODES: [TheaterDisplayMode; 2] = [TheaterDisplayMode::Mode1, TheaterDisplayMode::Mode2];
const STILL_LAYOUTS: [StillImageLayout; 6] = [
    StillImageLayout::Stereo180,
    StillImageLayout::Theater16x9,
    StillImageLayout::Theater8x9,
    StillImageLayout::TheaterUncropped,
    StillImageLayout::Mono180,
    StillImageLayout::MonoTheater,
];
const RAW_COLOR_SPACES: [RawColorSpace; 4] =
    [RawColorSpace::CinemaGamut, RawColorSpace::Bt709, RawColorSpace::Bt2020, RawColorSpace::DciP3];
const RAW_GAMMAS: [RawGamma; 10] = [
    RawGamma::CanonLog2,
    RawGamma::CanonLog3,
    RawGamma::WideDr,
    RawGamma::Bt709,
    RawGamma::Dci,
    RawGamma::Bt2020,
    RawGamma::Pq,
    RawGamma::Hlg,
    RawGamma::Cmt709,
    RawGamma::Canon709,
];
const RAW_WHITE_BALANCES: [RawWhiteBalanceMode; 3] =
    [RawWhiteBalanceMode::ShootingSettings, RawWhiteBalanceMode::Custom, RawWhiteBalanceMode::Click];
const COLOR_KINDS: [ColorTransformKind; 3] =
    [ColorTransformKind::None, ColorTransformKind::BuiltIn, ColorTransformKind::CustomCubeLut];

/// The enum value with this number (`Enum.IsDefined` and the cast in one).
macro_rules! defined {
    ($all:expr, $number:expr) => {{
        let number: i64 = $number;
        $all.iter().copied().find(|value| *value as i64 == number)
    }};
}

fn built_in_from_number(number: i64) -> Option<BuiltInColorTransform> {
    COLOURS.iter().find_map(|(_, choice)| match choice {
        ColourChoice::BuiltIn(transform) if *transform as i64 == number => Some(*transform),
        _ => None,
    })
}

// ---- JSON members ---------------------------------------------------------------------------

/// The member, unless it is missing or null.
fn member<'a>(object: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    object.get(key).filter(|value| !value.is_null())
}

fn text(object: &Map<String, Value>, key: &str) -> Option<String> {
    object.get(key).and_then(Value::as_str).map(str::to_owned)
}

fn flag(object: &Map<String, Value>, key: &str) -> bool {
    object.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn whole(object: &Map<String, Value>, key: &str) -> Option<i64> {
    object.get(key).and_then(Value::as_i64)
}

fn number(object: &Map<String, Value>, key: &str) -> Option<f64> {
    object.get(key).and_then(Value::as_f64)
}

/// A `double` as `System.Text.Json` writes it: a whole number without a fraction (`0`, not `0.0`).
pub fn double(value: f64) -> Value {
    if value.fract() == 0.0 && value.abs() < 9_007_199_254_740_992.0 {
        Value::from(value as i64)
    } else {
        Value::from(value)
    }
}

fn optional<T: Into<Value>>(value: Option<T>) -> Value {
    value.map_or(Value::Null, Into::into)
}

/// A number typed with a decimal comma, in the form this app writes; other text as it is.
fn invariant_number_text(text: &str) -> String {
    let trimmed = text.trim();
    let comma_decimal =
        trimmed.matches(',').count() == 1 && !trimmed.contains('.') && trimmed.replace(',', ".").parse::<f64>().is_ok();
    if comma_decimal { text.replace(',', ".") } else { text.to_owned() }
}

// ---- the edits ------------------------------------------------------------------------------

/// `EyeEdits`: what the user typed, including edits that are still incomplete.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct EyeEdits {
    pub center_x: String,
    pub center_y: String,
    pub radius: String,
    pub fov: String,
    pub yaw: String,
    pub pitch: String,
    pub roll: String,
}

impl EyeEdits {
    const KEYS: [&'static str; 7] = ["CenterX", "CenterY", "Radius", "Fov", "Yaw", "Pitch", "Roll"];

    fn capture(eye: &EyeFields) -> EyeEdits {
        EyeEdits {
            center_x: eye.center_x.clone(),
            center_y: eye.center_y.clone(),
            radius: eye.radius.clone(),
            fov: eye.fov.clone(),
            yaw: eye.yaw.clone(),
            pitch: eye.pitch.clone(),
            roll: eye.roll.clone(),
        }
    }

    fn apply(&self, eye: &mut EyeFields) {
        eye.center_x = invariant_number_text(&self.center_x);
        eye.center_y = invariant_number_text(&self.center_y);
        eye.radius = invariant_number_text(&self.radius);
        eye.fov = invariant_number_text(&self.fov);
        eye.yaw = invariant_number_text(&self.yaw);
        eye.pitch = invariant_number_text(&self.pitch);
        eye.roll = invariant_number_text(&self.roll);
    }

    fn texts_mut(&mut self) -> [&mut String; 7] {
        [&mut self.center_x, &mut self.center_y, &mut self.radius, &mut self.fov, &mut self.yaw, &mut self.pitch, &mut self.roll]
    }

    fn from_json(value: &Value) -> Option<EyeEdits> {
        let object = value.as_object()?;
        let mut eye = EyeEdits::default();
        for (field, key) in eye.texts_mut().into_iter().zip(Self::KEYS) {
            *field = text(object, key)?;
        }
        Some(eye)
    }

    fn to_json(&self) -> Value {
        let mut copy = self.clone();
        let mut object = Map::new();
        for (field, key) in copy.texts_mut().into_iter().zip(Self::KEYS) {
            object.insert(key.to_owned(), Value::from(field.as_str()));
        }
        Value::Object(object)
    }
}

/// `AngleEdit`: one axis of the manual horizon.
#[derive(Clone, Debug, PartialEq)]
pub struct AngleEdit {
    pub text: String,
    pub slider_value: f64,
}

impl AngleEdit {
    fn capture(field: &AngleField) -> AngleEdit {
        AngleEdit { text: field.text.clone(), slider_value: field.slider }
    }

    fn apply(&self, field: &mut AngleField) {
        field.slider = self.slider_value.clamp(AngleField::MINIMUM, AngleField::MAXIMUM);
        field.text = invariant_number_text(&self.text);
    }

    fn from_json(value: &Value) -> Option<AngleEdit> {
        let object = value.as_object()?;
        let slider_value = number(object, "SliderValue").unwrap_or(0.0);
        Some(AngleEdit { text: text(object, "Text")?, slider_value }).filter(|_| slider_value.is_finite())
    }

    fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("Text".into(), Value::from(self.text.as_str()));
        object.insert("SliderValue".into(), double(self.slider_value));
        Value::Object(object)
    }
}

/// `ColourEdits`: the Colour tab of a Cinema RAW Light clip.
#[derive(Clone, Debug, PartialEq)]
pub struct ColourEdits {
    pub transform: ColorTransform,
    pub lut_path: String,
    pub preview: bool,
    pub export: bool,
    pub use_recorded_display_assist: bool,
}

impl ColourEdits {
    /// `CaptureColour`.
    pub fn capture(colour: &ColourModel) -> ColourEdits {
        let transform = match colour.choice {
            ColourChoice::Source | ColourChoice::RecordedDisplayAssist => ColorTransform::none(),
            ColourChoice::BuiltIn(built_in) => ColorTransform::from_built_in(built_in),
            // The picker's entry has no path; the path is the field beside it.
            ColourChoice::CustomCubeLut => ColorTransform { kind: ColorTransformKind::CustomCubeLut, ..ColorTransform::none() },
        };
        ColourEdits {
            transform,
            lut_path: colour.lut_path.clone(),
            preview: colour.apply_to_preview,
            export: colour.apply_to_export,
            use_recorded_display_assist: colour.choice == ColourChoice::RecordedDisplayAssist,
        }
    }

    /// `RestoreColour`.
    pub fn apply(&self, colour: &mut ColourModel) {
        colour.lut_path = self.lut_path.clone();
        colour.choice = match (self.transform.kind, self.use_recorded_display_assist) {
            (ColorTransformKind::None, true) => ColourChoice::RecordedDisplayAssist,
            (ColorTransformKind::BuiltIn, false) => ColourChoice::BuiltIn(self.transform.built_in),
            (ColorTransformKind::CustomCubeLut, false) if self.transform.custom_cube_lut_path.is_none() => ColourChoice::CustomCubeLut,
            _ => ColourChoice::Source,
        };
        colour.apply_to_preview = self.preview;
        colour.apply_to_export = self.export;
    }

    fn from_json(value: &Value) -> Option<ColourEdits> {
        let object = value.as_object()?;
        let transform = object.get("Transform")?.as_object()?;
        Some(ColourEdits {
            transform: ColorTransform {
                kind: defined!(COLOR_KINDS, whole(transform, "Kind").unwrap_or(0))?,
                built_in: built_in_from_number(whole(transform, "BuiltIn").unwrap_or(0))?,
                custom_cube_lut_path: text(transform, "CustomCubeLutPath"),
            },
            lut_path: text(object, "LutPath")?,
            preview: flag(object, "Preview"),
            export: flag(object, "Export"),
            use_recorded_display_assist: flag(object, "UseRecordedDisplayAssist"),
        })
    }

    fn to_json(&self) -> Value {
        let mut transform = Map::new();
        transform.insert("Kind".into(), Value::from(self.transform.kind as i32));
        transform.insert("BuiltIn".into(), Value::from(self.transform.built_in as i32));
        transform.insert("CustomCubeLutPath".into(), optional(self.transform.custom_cube_lut_path.as_deref()));
        let mut object = Map::new();
        object.insert("Transform".into(), Value::Object(transform));
        object.insert("LutPath".into(), Value::from(self.lut_path.as_str()));
        object.insert("Preview".into(), Value::from(self.preview));
        object.insert("Export".into(), Value::from(self.export));
        object.insert("UseRecordedDisplayAssist".into(), Value::from(self.use_recorded_display_assist));
        Value::Object(object)
    }
}

fn raw_development_from_json(value: &Value) -> Option<RawDevelopmentSettings> {
    let object = value.as_object()?;
    let defaults = RawDevelopmentSettings::default();
    let integer = |key: &str, default: i32| match object.get(key) {
        None => Some(default),
        Some(value) => value.as_i64().and_then(|value| i32::try_from(value).ok()),
    };
    let click = match member(object, "ClickWhiteBalance") {
        None => None,
        Some(sample) => {
            let sample = sample.as_object()?;
            Some(RawWhiteBalanceSample::new(number(sample, "SourceX")?, number(sample, "SourceY")?, whole(sample, "FrameIndex")?))
        }
    };
    Some(RawDevelopmentSettings {
        quick_development: flag(object, "QuickDevelopment"),
        correct_chromatic_aberration: flag(object, "CorrectChromaticAberration"),
        correct_peripheral_illumination: flag(object, "CorrectPeripheralIllumination"),
        color_space: defined!(RAW_COLOR_SPACES, whole(object, "ColorSpace").unwrap_or(0))?,
        gamma: defined!(RAW_GAMMAS, whole(object, "Gamma").unwrap_or(0))?,
        white_balance: defined!(RAW_WHITE_BALANCES, whole(object, "WhiteBalance").unwrap_or(0))?,
        color_temperature_kelvin: integer("ColorTemperatureKelvin", defaults.color_temperature_kelvin)?,
        white_balance_shift: number(object, "WhiteBalanceShift").unwrap_or(0.0),
        click_white_balance: click,
        iso_speed: match member(object, "IsoSpeed") {
            None => None,
            Some(value) => Some(i32::try_from(value.as_i64()?).ok()?),
        },
        brightness_stops: number(object, "BrightnessStops").unwrap_or(0.0),
        sharpness_enabled: flag(object, "SharpnessEnabled"),
        sharpness_strength: integer("SharpnessStrength", defaults.sharpness_strength)?,
        sharpness_fineness: integer("SharpnessFineness", defaults.sharpness_fineness)?,
        sharpness_threshold: integer("SharpnessThreshold", defaults.sharpness_threshold)?,
        noise_reduction: integer("NoiseReduction", defaults.noise_reduction)?,
    })
}

fn raw_development_to_json(settings: &RawDevelopmentSettings) -> Value {
    let mut object = Map::new();
    object.insert("QuickDevelopment".into(), Value::from(settings.quick_development));
    object.insert("CorrectChromaticAberration".into(), Value::from(settings.correct_chromatic_aberration));
    object.insert("CorrectPeripheralIllumination".into(), Value::from(settings.correct_peripheral_illumination));
    object.insert("ColorSpace".into(), Value::from(settings.color_space as i32));
    object.insert("Gamma".into(), Value::from(settings.gamma as i32));
    object.insert("WhiteBalance".into(), Value::from(settings.white_balance as i32));
    object.insert("ColorTemperatureKelvin".into(), Value::from(settings.color_temperature_kelvin));
    object.insert("WhiteBalanceShift".into(), double(settings.white_balance_shift));
    object.insert(
        "ClickWhiteBalance".into(),
        settings.click_white_balance.map_or(Value::Null, |sample| {
            let mut point = Map::new();
            point.insert("SourceX".into(), double(sample.source_x));
            point.insert("SourceY".into(), double(sample.source_y));
            point.insert("FrameIndex".into(), Value::from(sample.frame_index));
            Value::Object(point)
        }),
    );
    object.insert("IsoSpeed".into(), optional(settings.iso_speed));
    object.insert("BrightnessStops".into(), double(settings.brightness_stops));
    object.insert("SharpnessEnabled".into(), Value::from(settings.sharpness_enabled));
    object.insert("SharpnessStrength".into(), Value::from(settings.sharpness_strength));
    object.insert("SharpnessFineness".into(), Value::from(settings.sharpness_fineness));
    object.insert("SharpnessThreshold".into(), Value::from(settings.sharpness_threshold));
    object.insert("NoiseReduction".into(), Value::from(settings.noise_reduction));
    Value::Object(object)
}

fn layout_from_json(value: &Value) -> Option<ExportLayoutSelection> {
    let object = value.as_object()?;
    Some(ExportLayoutSelection {
        video_layout: match member(object, "VideoLayout") {
            None => None,
            Some(value) => Some(defined!(VIDEO_LAYOUTS, value.as_i64()?)?),
        },
        video_crop: defined!(THEATER_CROPS, whole(object, "VideoCrop").unwrap_or(0))?,
        still_layout: match member(object, "StillLayout") {
            None => None,
            Some(value) => Some(defined!(STILL_LAYOUTS, value.as_i64()?)?),
        },
        extend_still_to_360: flag(object, "ExtendStillTo360"),
        still_mono_crop: defined!(THEATER_CROPS, whole(object, "StillMonoCrop").unwrap_or(0))?,
        theater_mode: defined!(THEATER_MODES, whole(object, "TheaterMode").unwrap_or(0))?,
    })
}

fn layout_to_json(layout: &ExportLayoutSelection) -> Value {
    let mut object = Map::new();
    object.insert("VideoLayout".into(), optional(layout.video_layout.map(|layout| layout as i32)));
    object.insert("VideoCrop".into(), Value::from(layout.video_crop as i32));
    object.insert("StillLayout".into(), optional(layout.still_layout.map(|layout| layout as i32)));
    object.insert("ExtendStillTo360".into(), Value::from(layout.extend_still_to_360));
    object.insert("StillMonoCrop".into(), Value::from(layout.still_mono_crop as i32));
    object.insert("TheaterMode".into(), Value::from(layout.theater_mode as i32));
    Value::Object(object)
}

/// `ClipEdits`: what is remembered for one clip.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipEdits {
    pub preset_id: Option<String>,
    pub calibration_label: String,
    pub estimated_calibration_confirmed: bool,
    pub left_eye: EyeEdits,
    pub right_eye: EyeEdits,
    pub yaw: AngleEdit,
    pub pitch: AngleEdit,
    pub roll: AngleEdit,
    pub level_tilt: bool,
    pub level_roll: bool,
    pub swap_eyes: bool,
    pub projection: ProjectionMode,
    pub lens_mask: LensMaskMode,
    pub raw_development: Option<RawDevelopmentSettings>,
    pub colour: Option<ColourEdits>,
    /// Matched RGB gains are local to the recording even when its colour transform is shared.
    pub eye_match: Option<EyeMatch>,
    /// The "Apply alignment" switch (from the alignment section, see `CorrectionChoices`).
    pub use_automatic_parallax: Option<bool>,
    /// `StabilizationStrength` as its number.
    pub stabilization: Option<i32>,
    pub trim_start: String,
    pub trim_end: String,
    pub playhead_seconds: f64,
    pub export_layout: Option<ExportLayoutSelection>,
    /// `StabilizationDetectionMode` as its number; null for a clip without recorded motion.
    pub detection_mode: Option<i32>,
    pub theater_lens_mask: Option<LensMaskMode>,
}

impl ClipEdits {
    /// `CaptureClipEdits`. `None` without a calibration choice.
    pub fn capture(session: &ClipSession, export: &ExportPanelState, colour: &ColourModel) -> Option<ClipEdits> {
        session.defaults.as_ref()?;
        let calibration = session.selected_choice()?;
        let media = &session.clip.media;
        let separate_video_masks = !media.is_still_image && media.is_r5c_dual_fisheye(session.clip.camera_attitude_source());
        Some(ClipEdits {
            preset_id: calibration.preset_id.clone(),
            calibration_label: calibration.saved_label.clone(),
            estimated_calibration_confirmed: session.estimated_calibration_confirmed,
            left_eye: EyeEdits::capture(&session.left_eye),
            right_eye: EyeEdits::capture(&session.right_eye),
            yaw: AngleEdit::capture(&session.horizon[0]),
            pitch: AngleEdit::capture(&session.horizon[1]),
            roll: AngleEdit::capture(&session.horizon[2]),
            level_tilt: session.auto_tilt,
            level_roll: session.auto_roll,
            swap_eyes: session.swap_eyes,
            projection: session.projection,
            lens_mask: session.vr_lens_mask(),
            raw_development: session.raw_development.clone().filter(|_| session.clip.is_cinema_raw),
            colour: session.clip.is_cinema_raw.then(|| ColourEdits::capture(colour)),
            eye_match: session.eye_match.filter(|_| !session.is_single_fisheye()),
            use_automatic_parallax: None,
            stabilization: None,
            trim_start: session.trim_start.clone(),
            trim_end: session.trim_end.clone(),
            playhead_seconds: session.timeline,
            export_layout: Some(export.capture_layout_settings()),
            detection_mode: None,
            theater_lens_mask: separate_video_masks.then(|| session.theater_lens_mask()),
        })
    }

    /// `Matches`: the calibration choice these edits were made with.
    pub fn matches(&self, choice: &CalibrationChoice) -> bool {
        match &self.preset_id {
            Some(preset) => choice.preset_id.as_ref() == Some(preset),
            None => choice.preset_id.is_none() && choice.saved_label == self.calibration_label,
        }
    }

    /// `MatchesChoice`: both edits were made with the same calibration choice.
    pub fn matches_choice(&self, edits: &ClipEdits) -> bool {
        self.preset_id == edits.preset_id && self.calibration_label == edits.calibration_label
    }

    /// `EditsChanged`: the position of the timeline alone is no change.
    pub fn changed_from(&self, previous: &ClipEdits) -> bool {
        ClipEdits { playhead_seconds: previous.playhead_seconds, ..self.clone() } != *previous
    }

    fn texts_mut(&mut self) -> Vec<&mut String> {
        let mut texts: Vec<&mut String> = Vec::new();
        texts.extend(self.left_eye.texts_mut());
        texts.extend(self.right_eye.texts_mut());
        texts.extend([&mut self.yaw.text, &mut self.pitch.text, &mut self.roll.text, &mut self.trim_start, &mut self.trim_end]);
        texts
    }

    /// Takes the members the session does not expose from the saved edits, and the saved form
    /// of every number text that still says the same.
    fn carry_from(&mut self, mut saved: ClipEdits) {
        self.use_automatic_parallax = saved.use_automatic_parallax;
        self.stabilization = saved.stabilization;
        self.detection_mode = saved.detection_mode;
        for (current, saved) in self.texts_mut().into_iter().zip(saved.texts_mut()) {
            if *current != *saved && *current == invariant_number_text(saved) {
                current.clone_from(saved);
            }
        }
    }

    /// Reads the `Settings` member. `None` when a member has the wrong type or a value the
    /// C# refuses (`CanRestore`).
    pub fn from_json(value: &Value) -> Option<ClipEdits> {
        let object = value.as_object()?;
        let optional_number = |key: &str, maximum: i64| match member(object, key) {
            None => Some(None),
            Some(value) => value.as_i64().filter(|number| (0..=maximum).contains(number)).map(|number| Some(number as i32)),
        };
        Some(ClipEdits {
            preset_id: match member(object, "PresetId") {
                None => None,
                Some(value) => Some(value.as_str()?.to_owned()),
            },
            calibration_label: text(object, "CalibrationLabel")?,
            estimated_calibration_confirmed: flag(object, "EstimatedCalibrationConfirmed"),
            left_eye: EyeEdits::from_json(object.get("LeftEye")?)?,
            right_eye: EyeEdits::from_json(object.get("RightEye")?)?,
            yaw: AngleEdit::from_json(object.get("Yaw")?)?,
            pitch: AngleEdit::from_json(object.get("Pitch")?)?,
            roll: AngleEdit::from_json(object.get("Roll")?)?,
            level_tilt: flag(object, "LevelTilt"),
            level_roll: flag(object, "LevelRoll"),
            swap_eyes: flag(object, "SwapEyes"),
            projection: defined!(PROJECTIONS, whole(object, "Projection").unwrap_or(0))?,
            lens_mask: defined!(LENS_MASKS, whole(object, "LensMask").unwrap_or(0))?,
            raw_development: match member(object, "RawDevelopment") {
                None => None,
                Some(value) => Some(raw_development_from_json(value)?),
            },
            colour: match member(object, "Colour") {
                None => None,
                Some(value) => Some(ColourEdits::from_json(value)?),
            },
            eye_match: match member(object, EYE_MATCH_GAINS) {
                None => None,
                Some(value) => Some(EyeMatch::new(serde_json::from_value(value.clone()).ok()?)?),
            },
            use_automatic_parallax: match member(object, "UseAutomaticParallax") {
                None => None,
                Some(value) => Some(value.as_bool()?),
            },
            stabilization: optional_number("Stabilization", 1)?,
            trim_start: text(object, "TrimStart")?,
            trim_end: text(object, "TrimEnd")?,
            playhead_seconds: number(object, "PlayheadSeconds").unwrap_or(0.0),
            export_layout: match member(object, "ExportLayout") {
                None => None,
                Some(value) => Some(layout_from_json(value)?),
            },
            detection_mode: optional_number("DetectionMode", 1)?,
            theater_lens_mask: match member(object, "TheaterLensMask") {
                None => None,
                Some(value) => Some(defined!(LENS_MASKS, value.as_i64()?)?),
            },
        })
    }

    /// The `Settings` member as the C# writes it.
    pub fn to_json(&self) -> Map<String, Value> {
        let mut object = Map::new();
        object.insert("PresetId".into(), optional(self.preset_id.as_deref()));
        object.insert("CalibrationLabel".into(), Value::from(self.calibration_label.as_str()));
        object.insert("EstimatedCalibrationConfirmed".into(), Value::from(self.estimated_calibration_confirmed));
        object.insert("LeftEye".into(), self.left_eye.to_json());
        object.insert("RightEye".into(), self.right_eye.to_json());
        object.insert("Yaw".into(), self.yaw.to_json());
        object.insert("Pitch".into(), self.pitch.to_json());
        object.insert("Roll".into(), self.roll.to_json());
        object.insert("LevelTilt".into(), Value::from(self.level_tilt));
        object.insert("LevelRoll".into(), Value::from(self.level_roll));
        object.insert("SwapEyes".into(), Value::from(self.swap_eyes));
        object.insert("Projection".into(), Value::from(self.projection as i32));
        object.insert("LensMask".into(), Value::from(self.lens_mask as i32));
        object.insert("RawDevelopment".into(), self.raw_development.as_ref().map_or(Value::Null, raw_development_to_json));
        object.insert("Colour".into(), self.colour.as_ref().map_or(Value::Null, ColourEdits::to_json));
        if let Some(eye_match) = self.eye_match {
            object.insert(EYE_MATCH_GAINS.into(), serde_json::json!(eye_match.gains()));
        }
        object.insert("UseAutomaticParallax".into(), optional(self.use_automatic_parallax));
        object.insert("Stabilization".into(), optional(self.stabilization));
        object.insert("TrimStart".into(), Value::from(self.trim_start.as_str()));
        object.insert("TrimEnd".into(), Value::from(self.trim_end.as_str()));
        object.insert("PlayheadSeconds".into(), double(self.playhead_seconds));
        object.insert("ExportLayout".into(), self.export_layout.as_ref().map_or(Value::Null, layout_to_json));
        object.insert("DetectionMode".into(), optional(self.detection_mode));
        object.insert("TheaterLensMask".into(), optional(self.theater_lens_mask.map(|mask| mask as i32)));
        object
    }
}

// ---- the source stamp -----------------------------------------------------------------------

/// Ticks (100 ns) between 0001-01-01 and 1970-01-01, the zero of `DateTime` and of Unix time.
const UNIX_EPOCH_TICKS: i64 = 621_355_968_000_000_000;
const TICKS_PER_SECOND: i64 = 10_000_000;

fn date_time_ticks(time: std::io::Result<SystemTime>) -> Option<i64> {
    let since_unix = match time.ok()?.duration_since(UNIX_EPOCH) {
        Ok(after) => i64::try_from(after.as_nanos() / 100).ok()?,
        Err(before) => -i64::try_from(before.duration().as_nanos().div_ceil(100)).ok()?,
    };
    since_unix.checked_add(UNIX_EPOCH_TICKS)
}

/// Days from 1970-01-01 to a date of the proleptic Gregorian calendar.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year.rem_euclid(400);
    let day_of_year = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 { month_index + 3 } else { month_index - 9 };
    (year_of_era + era * 400 + i64::from(month <= 2), month, day)
}

/// A UTC `DateTime` as `System.Text.Json` writes it: `2026-11-28T09:50:54.5336993Z`, without
/// the fraction when it is zero and without its trailing zeros.
pub fn format_date_time(ticks: i64) -> String {
    let unix = ticks - UNIX_EPOCH_TICKS;
    let (seconds, fraction) = (unix.div_euclid(TICKS_PER_SECOND), unix.rem_euclid(TICKS_PER_SECOND));
    let (days, second_of_day) = (seconds.div_euclid(86_400), seconds.rem_euclid(86_400));
    let (year, month, day) = civil_from_days(days);
    let mut text = format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}",
        second_of_day / 3600,
        second_of_day / 60 % 60,
        second_of_day % 60
    );
    if fraction != 0 {
        text.push_str(format!(".{fraction:07}").trim_end_matches('0'));
    }
    text.push('Z');
    text
}

/// Reads an ISO 8601 date and time (`Z`, an offset, or neither) as UTC ticks.
pub fn parse_date_time(text: &str) -> Option<i64> {
    let bytes = text.as_bytes();
    if bytes.len() < 19 || !text.is_ascii() || bytes[4] != b'-' || bytes[7] != b'-' || bytes[10] != b'T' || bytes[13] != b':' || bytes[16] != b':' {
        return None;
    }
    let digits = |range: std::ops::Range<usize>| text[range].parse::<i64>().ok();
    let (year, month, day) = (digits(0..4)?, digits(5..7)?, digits(8..10)?);
    let (hour, minute, second) = (digits(11..13)?, digits(14..16)?, digits(17..19)?);
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let mut rest = &text[19..];
    let mut fraction = 0;
    if let Some(after_point) = rest.strip_prefix('.') {
        let length = after_point.bytes().take_while(u8::is_ascii_digit).count();
        if length == 0 {
            return None;
        }
        let kept = &after_point[..length.min(7)];
        fraction = kept.parse::<i64>().ok()? * 10_i64.pow(7 - kept.len() as u32);
        rest = &after_point[length..];
    }
    let offset_seconds = match rest {
        "" | "Z" => 0,
        offset if offset.len() == 6 && (offset.starts_with('+') || offset.starts_with('-')) && &offset[3..4] == ":" => {
            let seconds = offset[1..3].parse::<i64>().ok()? * 3600 + offset[4..6].parse::<i64>().ok()? * 60;
            if offset.starts_with('-') { -seconds } else { seconds }
        }
        _ => return None,
    };
    let seconds = days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60 + second - offset_seconds;
    Some(seconds * TICKS_PER_SECOND + fraction + UNIX_EPOCH_TICKS)
}

/// `SourceFileStamp`: the size and the two dates of a file, in `DateTime` ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceFileStamp {
    pub length: i64,
    pub created_utc: i64,
    pub modified_utc: i64,
}

impl SourceFileStamp {
    pub fn read(path: &str) -> Option<SourceFileStamp> {
        let file = std::fs::metadata(path).ok().filter(std::fs::Metadata::is_file)?;
        let modified_utc = date_time_ticks(file.modified())?;
        Some(SourceFileStamp {
            length: i64::try_from(file.len()).ok()?,
            created_utc: date_time_ticks(file.created()).unwrap_or(modified_utc),
            modified_utc,
        })
    }

    fn from_json(value: &Value) -> Option<SourceFileStamp> {
        let object = value.as_object()?;
        Some(SourceFileStamp {
            length: whole(object, "Length")?,
            created_utc: parse_date_time(object.get("CreatedUtc")?.as_str()?)?,
            modified_utc: parse_date_time(object.get("ModifiedUtc")?.as_str()?)?,
        })
    }

    fn to_json(self) -> Value {
        let mut object = Map::new();
        object.insert("Length".into(), Value::from(self.length));
        object.insert("CreatedUtc".into(), Value::from(format_date_time(self.created_utc)));
        object.insert("ModifiedUtc".into(), Value::from(format_date_time(self.modified_utc)));
        Value::Object(object)
    }
}

/// `ClipSourceStamp`: the source file and its `.XML` settings file, to notice that either changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipSourceStamp {
    pub source: SourceFileStamp,
    pub sidecar: Option<SourceFileStamp>,
}

impl ClipSourceStamp {
    pub fn read(path: &str) -> Option<ClipSourceStamp> {
        Some(ClipSourceStamp { source: SourceFileStamp::read(path)?, sidecar: SourceFileStamp::read(&format!("{path}.XML")) })
    }

    fn from_json(value: &Value) -> Option<ClipSourceStamp> {
        let object = value.as_object()?;
        Some(ClipSourceStamp {
            source: SourceFileStamp::from_json(object.get("Source")?)?,
            sidecar: match member(object, "Sidecar") {
                None => None,
                Some(value) => Some(SourceFileStamp::from_json(value)?),
            },
        })
    }

    fn to_json(self) -> Value {
        let mut object = Map::new();
        object.insert("Source".into(), self.source.to_json());
        object.insert("Sidecar".into(), self.sidecar.map_or(Value::Null, SourceFileStamp::to_json));
        Value::Object(object)
    }
}

/// `string.ToUpperInvariant`: one character for each character (no "ß" to "SS"), and the
/// dotless i stays as it is.
fn to_upper_invariant(text: &str) -> String {
    text.chars()
        .map(|character| {
            let mut upper = character.to_uppercase();
            match (upper.next(), upper.next()) {
                (Some(single), None) if character != '\u{131}' => single,
                _ => character,
            }
        })
        .collect()
}

/// Upper-case hexadecimal (`Convert.ToHexString`).
pub fn to_hex_string(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02X}")).collect()
}

/// `ClipEditsPath`: the file name of a source's saved edits.
pub fn clip_edits_file_name(source_path: &str) -> String {
    let full = std::path::absolute(source_path).map_or_else(|_| source_path.to_owned(), |path| path.to_string_lossy().into_owned());
    format!("{}.json", to_hex_string(&Sha256::digest(to_upper_invariant(&full).as_bytes())))
}

// ---- the store ------------------------------------------------------------------------------

/// `TrackedClipEdits`: the edits of one source, its analyses, and the saved file's other members.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackedClipEdits {
    pub path: String,
    pub source: ClipSourceStamp,
    pub settings: ClipEdits,
    /// The stereo alignment and the stabilization paths (`Parallax`, `AnalysisTime`, `Geometry`,
    /// `StabilizationPaths`, `Provenance` and the two `PreferPortable…` switches).
    pub analysis: TrackedAnalysis,
    /// Members of the saved file this app does not know (anything newer), kept for writing back.
    pub document: Map<String, Value>,
}

impl TrackedClipEdits {
    /// `SavedClipEdits` as JSON: the kept members with this app's `Source`, `Settings` and analyses.
    fn to_json(&self) -> Value {
        let mut document = self.document.clone();
        document.insert("Source".into(), self.source.to_json());
        let mut settings = match document.remove("Settings") {
            Some(Value::Object(saved)) => saved,
            _ => Map::new(),
        };
        // A disabled match omits the optional field, so clear any gains from the previous save.
        settings.remove(EYE_MATCH_GAINS);
        settings.extend(self.settings.to_json());
        document.insert("Settings".into(), Value::Object(settings));
        self.analysis.write_to(&mut document);
        Value::Object(document)
    }

    /// `Settings.Stabilization` as the strength.
    pub fn stabilization(&self) -> Option<StabilizationStrength> {
        strength_from_number(self.settings.stabilization)
    }

    /// `Settings.DetectionMode ?? PrioritizeSpeed`, as its number.
    pub fn detection_number(&self) -> i32 {
        self.settings.detection_mode.unwrap_or(StabilizationDetectionMode::PrioritizeSpeed as i32)
    }
}

/// `StabilizationStrength` from the number `ClipEdits` stores.
pub fn strength_from_number(number: Option<i32>) -> Option<StabilizationStrength> {
    match number? {
        0 => Some(StabilizationStrength::Standard),
        1 => Some(StabilizationStrength::PrioritizeStability),
        _ => None,
    }
}

/// `StabilizationDetectionMode` from the number `ClipEdits` stores.
pub fn detection_from_number(number: Option<i32>) -> Option<StabilizationDetectionMode> {
    match number? {
        0 => Some(StabilizationDetectionMode::PrioritizeSpeed),
        1 => Some(StabilizationDetectionMode::PrioritizeAccuracy),
        _ => None,
    }
}

/// The selections of the stereo alignment and image stabilization sections, as `ClipEdits`
/// stores them (`UseAutomaticParallax`, `Stabilization`, `DetectionMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CorrectionChoices {
    pub use_automatic_parallax: Option<bool>,
    pub stabilization: Option<i32>,
    pub detection_mode: Option<i32>,
}

impl CorrectionChoices {
    /// The three members of `CaptureClipEdits` that come from the two sections.
    pub fn capture(corrections: &crate::corrections::CorrectionsState) -> CorrectionChoices {
        CorrectionChoices {
            use_automatic_parallax: corrections.parallax_lens().map(|_| corrections.apply_automatic_parallax),
            stabilization: corrections.strength.map(|strength| strength as i32),
            detection_mode: corrections.has_recorded_motion.then_some(corrections.detection as i32),
        }
    }
}

/// What `RememberClipEdits` reads from the alignment and stabilization sections.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CorrectionsCapture {
    pub choices: CorrectionChoices,
    /// `_automaticParallax`.
    pub automatic_parallax: Option<AutomaticParallaxResult>,
    /// `_clipParallaxAnalysisTime`.
    pub analysis_time: Option<TimeSpan>,
    /// `StabilizationGeometry.From(_media, StabilizationLens)`.
    pub geometry: Option<StabilizationGeometry>,
    /// `_stabilizationPaths`.
    pub paths: StabilizationPaths,
    /// `_stabilizationProvenance`.
    pub provenance: Option<StabilizationProvenance>,
    /// `_savedParallax?.Enabled`.
    pub saved_parallax_enabled: Option<bool>,
}

/// Edits from a portable file, waiting for the clip to be opened again (`PortableClipOpening`).
#[derive(Clone, Debug, PartialEq)]
pub struct PortableClipOpening {
    pub path: String,
    pub stamp: ClipSourceStamp,
    pub settings: ClipEdits,
    /// `AnalysisTime` and `Parallax` of the portable file.
    pub analysis_time: Option<TimeSpan>,
    pub parallax: Option<SavedParallax>,
    /// The restored stabilization bundle, when it covers this clip.
    pub stabilization: Option<PortableStabilization>,
}

/// The edits of every source opened so far, by path (compared without case, like the C#).
#[derive(Default)]
pub struct ClipEditsStore {
    /// Old edit files can contain a pending colour adjustment for the current source.
    legacy_colour: Option<legacy_clip_colour::LegacyColour>,
    applied_legacy_colour: bool,
    local_colour: bool,
    /// Where the files are; `None` keeps the edits in memory only (tests and check runs).
    directory: Option<PathBuf>,
    edits: HashMap<String, TrackedClipEdits>,
    pending_saves: HashSet<String>,
    persisted: HashSet<String>,
    /// `_activeClipSourceStamp`.
    active_stamp: Option<ClipSourceStamp>,
    /// `_initialClipEdits`: the open clip before any saved edit was applied.
    initial: Option<ClipEdits>,
    /// What the alignment and stabilization sections hold, for the next `remember`. Without it
    /// (tests of the settings alone) the stored selections and analyses stay as they are.
    pub corrections: Option<CorrectionsCapture>,
    /// Set by "Load clip edits…" right before the clip is opened again.
    pub portable_opening: Option<PortableClipOpening>,
    /// What became of `portable_opening` when the clip was opened.
    pub portable_outcome: Option<Result<(), String>>,
    /// The clip that was just opened took its edits from a portable file (`portable is not null`
    /// in `LoadClipCoreAsync`); read once by the alignment code.
    pub opened_from_portable: bool,
    /// "Save clip edits…" and "Load clip edits…" in progress (`portable_ui.rs`).
    pub transfer: crate::portable_ui::Transfer,
}

impl ClipEditsStore {
    /// A store that reads and writes the files of `directory`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn in_directory(directory: PathBuf) -> ClipEditsStore {
        ClipEditsStore { directory: Some(directory), ..ClipEditsStore::default() }
    }

    /// Reads and writes the user's saved edits (`ClipEditsDirectory`) from now on.
    pub fn use_data_folder(&mut self) {
        self.directory = doublefish_core::support::user_folders::data_folder().map(|folder| folder.join(CLIP_EDITS_FOLDER_NAME));
    }

    /// Reads and writes the saved edits in `folder` (the `--data-folder` check option).
    pub fn use_folder(&mut self, folder: &Path) {
        self.directory = Some(folder.join(CLIP_EDITS_FOLDER_NAME));
    }

    fn key(path: &str) -> String {
        path.to_lowercase()
    }

    pub fn get(&self, path: &str) -> Option<&TrackedClipEdits> {
        self.edits.get(&Self::key(path))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn contains(&self, path: &str) -> bool {
        self.get(path).is_some()
    }

    pub fn active_stamp(&self) -> Option<ClipSourceStamp> {
        self.active_stamp
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn has_pending_saves(&self) -> bool {
        !self.pending_saves.is_empty()
    }

    /// Forgets that some edits could not be written (the user chose to close and discard them).
    pub fn discard_pending_saves(&mut self) {
        self.pending_saves.clear();
    }

    /// The selections of the two sections at the moment `_initialClipEdits` is captured: they are
    /// part of the clip's state before any saved edit, so they alone are no reason to save.
    pub fn set_initial_choices(&mut self, choices: CorrectionChoices) {
        if let Some(initial) = &mut self.initial {
            initial.use_automatic_parallax = choices.use_automatic_parallax;
            initial.stabilization = choices.stabilization;
            initial.detection_mode = choices.detection_mode;
        }
    }

    /// `_initialClipEdits = CaptureClipEdits()` at the end of `ImportReferenceClipEdits`: what the
    /// EOS VR Utility file brought is the clip's starting point too.
    pub fn recapture_initial(&mut self, session: &ClipSession, export: &ExportPanelState, colour: &ColourModel, choices: CorrectionChoices) {
        self.initial = ClipEdits::capture(session, export, colour);
        self.set_initial_choices(choices);
    }

    /// `_initialClipEdits = initial with { Stabilization = requested }`.
    pub fn set_initial_stabilization(&mut self, strength: StabilizationStrength) {
        if let Some(initial) = &mut self.initial {
            initial.stabilization = Some(strength as i32);
        }
    }

    /// `HasMeaningfulClipEdits`.
    fn has_meaningful_edits(&self, edits: &ClipEdits, capture: Option<&CorrectionsCapture>) -> bool {
        let Some(initial) = &self.initial else { return false };
        let comparable = ClipEdits { use_automatic_parallax: initial.use_automatic_parallax, ..edits.clone() };
        let Some(capture) = capture else {
            // Without the two sections their selections are not this app's to judge.
            let comparable = ClipEdits { stabilization: initial.stabilization, detection_mode: initial.detection_mode, ..comparable };
            return comparable.changed_from(initial);
        };
        comparable.changed_from(initial)
            || edits.use_automatic_parallax.is_some_and(|enabled| enabled != capture.saved_parallax_enabled.unwrap_or(true))
            || capture.automatic_parallax.is_some()
            || !capture.paths.is_empty()
    }

    /// `RememberClipEdits`.
    pub fn remember(&mut self, session: &ClipSession, export: &ExportPanelState, colour: &ColourModel) {
        let path = &session.clip.media.path;
        let capture = self.corrections.take();
        let (Some(stamp), Some(mut edits)) = (self.active_stamp, ClipEdits::capture(session, export, colour)) else {
            return;
        };
        if self.local_colour {
            edits.colour = Some(ColourEdits::capture(colour));
        }
        let key = Self::key(path);
        let previous = self.edits.get(&key);
        if let Some(previous) = previous {
            edits.carry_from(previous.settings.clone());
        }

        let analysis = match (&capture, previous) {
            (None, previous) => previous.map(|previous| previous.analysis.clone()).unwrap_or_default(),
            (Some(capture), previous) => {
                edits.use_automatic_parallax = capture.choices.use_automatic_parallax;
                edits.stabilization = capture.choices.stabilization;
                edits.detection_mode = capture.choices.detection_mode;
                match previous {
                    Some(previous)
                        if previous.analysis.analysis_time.is_some()
                            && previous.analysis.parallax.is_none()
                            && capture.automatic_parallax.is_none()
                            && previous.settings.matches_choice(&edits)
                            && capture.paths.is_empty() =>
                    {
                        // Keep the rebuild input and cached path if a pending alignment was skipped or failed.
                        edits.use_automatic_parallax = edits.use_automatic_parallax.or(previous.settings.use_automatic_parallax);
                        edits.stabilization = edits.stabilization.or(previous.settings.stabilization);
                        previous.analysis.clone()
                    }
                    _ => {
                        let keep_portable_stabilization = previous.is_some_and(|previous| {
                            previous.analysis.prefer_portable_stabilization && !capture.paths.is_empty() && capture.paths == previous.analysis.paths
                        });
                        let keep_portable_parallax = previous.is_some_and(|previous| {
                            previous.analysis.prefer_portable_parallax
                                && capture.automatic_parallax.is_some()
                                && capture.automatic_parallax == previous.analysis.parallax
                        });
                        TrackedAnalysis {
                            analysis_time: capture.automatic_parallax.as_ref().and(capture.analysis_time),
                            parallax: capture.automatic_parallax.clone(),
                            geometry: if keep_portable_stabilization {
                                previous.and_then(|previous| previous.analysis.geometry.clone())
                            } else {
                                capture.geometry.clone()
                            },
                            paths: capture.paths.clone(),
                            provenance: capture.provenance.clone(),
                            prefer_portable_stabilization: keep_portable_stabilization,
                            prefer_portable_parallax: keep_portable_parallax,
                        }
                    }
                }
            }
        };

        let meaningful = self.has_meaningful_edits(&edits, capture.as_ref());
        let changed = previous.is_none_or(|previous| {
            edits.changed_from(&previous.settings) || previous.source != stamp || analysis != previous.analysis
        });
        if (self.persisted.contains(&key) || meaningful) && changed {
            self.pending_saves.insert(key.clone());
        }
        let mut document = previous.map(|previous| previous.document.clone()).unwrap_or_default();
        if std::mem::take(&mut self.applied_legacy_colour) {
            document.remove("CopiedSettings");
            self.pending_saves.insert(key.clone());
        }
        self.edits.insert(key, TrackedClipEdits { path: path.clone(), source: stamp, settings: edits, analysis, document });
    }

    /// `CompleteStabilization` for a clip that is not open: the analysis that was asked for while
    /// it was open has finished. Returns the strength the clip's edits ask for when they took it.
    pub fn complete_background_stabilization(
        &mut self,
        path: &str,
        source: ClipSourceStamp,
        geometry: &StabilizationGeometry,
        detection: StabilizationDetectionMode,
        paths: &StabilizationPaths,
        provenance: Option<StabilizationProvenance>,
    ) -> Option<StabilizationStrength> {
        let key = Self::key(path);
        let tracked = self.edits.get_mut(&key)?;
        let requested = tracked.stabilization()?;
        if tracked.source != source || tracked.analysis.geometry.as_ref() != Some(geometry) || tracked.detection_number() != detection as i32 {
            return None;
        }
        tracked.analysis.paths = paths.clone();
        tracked.analysis.provenance = provenance;
        tracked.analysis.prefer_portable_stabilization = false;
        self.pending_saves.insert(key);
        Some(requested)
    }

    /// `LoadSavedClipEdits`: the remembered edits when the source is unchanged, else the file.
    fn load_saved(&mut self, path: &str, media: &MediaInfo, factory: Option<&FactoryLensModel>) {
        let key = Self::key(path);
        if let Some(tracked) = self.edits.get_mut(&key) {
            if Some(tracked.source) == self.active_stamp {
                // The table the alignment was found with may have been replaced meanwhile.
                if let Some(parallax) = &tracked.analysis.parallax {
                    let usable = factory.is_some_and(|factory| {
                        factory.source == CalibrationSource::ClipMetadata
                            && automatic_parallax::can_restore_analysis_version(
                                media,
                                factory,
                                parallax.analysis_version,
                                tracked.analysis.prefer_portable_parallax,
                            )
                    });
                    if !usable {
                        tracked.analysis.parallax = None;
                        tracked.analysis.prefer_portable_parallax = false;
                    }
                }
                return;
            }
            self.edits.remove(&key);
            self.pending_saves.remove(&key);
            self.persisted.remove(&key);
        }
        let (Some(source), Some(directory)) = (self.active_stamp, &self.directory) else { return };
        // Missing, unreadable or invalid application data should not prevent opening the source.
        let Ok(text) = std::fs::read_to_string(directory.join(clip_edits_file_name(path))) else { return };
        let Ok(Value::Object(mut document)) = serde_json::from_str::<Value>(text.strip_prefix('\u{feff}').unwrap_or(&text)) else { return };
        let saved_source = document.get("Source").and_then(ClipSourceStamp::from_json);
        if saved_source == Some(source) {
            self.legacy_colour = document.get("CopiedSettings").and_then(legacy_clip_colour::LegacyColour::from_json);
        }
        let settings = document.get("Settings").and_then(ClipEdits::from_json);
        let analysis = TrackedAnalysis::from_document(&document, media, factory);
        if let (Some(settings), true, Some(analysis)) = (settings, saved_source == Some(source), analysis) {
            for analysis_key in ANALYSIS_KEYS {
                document.remove(analysis_key);
            }
            self.edits.insert(key.clone(), TrackedClipEdits { path: path.to_owned(), source, settings, analysis, document });
            self.persisted.insert(key);
        }
    }

    /// `RestorePortableClipState`.
    fn restore_portable(&mut self, path: &str, opening: PortableClipOpening, media: &MediaInfo, factory: Option<&FactoryLensModel>) {
        if Some(opening.stamp) != self.active_stamp {
            self.portable_outcome = Some(Err("The clip or its XML settings file changed while loading edits.".to_owned()));
            return;
        }
        let parallax = restore_parallax(opening.parallax.as_ref(), media, factory, true);
        let analysis = TrackedAnalysis {
            prefer_portable_parallax: parallax.is_some(),
            parallax,
            analysis_time: opening.analysis_time,
            prefer_portable_stabilization: opening.stabilization.is_some(),
            geometry: opening.stabilization.as_ref().and_then(|stabilization| stabilization.geometry.clone()),
            provenance: opening.stabilization.as_ref().map(|stabilization| stabilization.provenance.clone()),
            paths: opening.stabilization.map(|stabilization| stabilization.paths).unwrap_or_default(),
        };
        let key = Self::key(path);
        self.edits.insert(
            key.clone(),
            TrackedClipEdits { path: path.to_owned(), source: opening.stamp, settings: opening.settings, analysis, document: Map::new() },
        );
        self.pending_saves.insert(key);
        self.portable_outcome = Some(Ok(()));
        self.opened_from_portable = true;
    }

    /// `LoadSavedClipEdits`, `RestoreClipCalibrationChoice` and `RestoreClipEdits`: called once
    /// when a clip was opened and its session holds the defaults of the first calibration choice.
    /// The alignment and stabilization of the saved edits are put back by `corrections::clip_ready`.
    pub fn restore(&mut self, session: &mut ClipSession, export: &mut ExportPanelState, colour: &mut ColourModel) {
        let path = session.clip.media.path.clone();
        let key = Self::key(&path);
        let media = session.clip.media.clone();
        let factory = session.clip.camera_attitude_source().cloned();
        self.initial = None;
        self.legacy_colour = None;
        self.applied_legacy_colour = false;
        self.local_colour = false;
        self.opened_from_portable = false;
        self.active_stamp = ClipSourceStamp::read(&path);
        self.load_saved(&path, &media, factory.as_ref());
        if let Some(opening) = self.portable_opening.take() {
            if Self::key(&opening.path) == key {
                self.restore_portable(&path, opening, &media, factory.as_ref());
            }
        }

        // Select the saved calibration before anything else reads the choice.
        let saved = self.edits.get(&key).map(|tracked| tracked.settings.clone());
        if let Some(edits) = &saved {
            if let Some(index) = session.clip.choices.iter().position(|choice| edits.matches(choice)) {
                let reselect = index != session.choice;
                session.choice = index;
                session.estimated_calibration_confirmed = edits.estimated_calibration_confirmed;
                if reselect {
                    session.apply_lens_defaults(true, export);
                }
            }
        }

        export.restore_layout_settings(None);
        let projection = session.defaults.as_ref().map_or(ProjectionMode::Fast, |defaults| defaults.projection);
        session.set_projection_mode(projection, export);
        session.switch_video_lens_mask(export);
        self.initial = ClipEdits::capture(session, export, colour);
        let Some(edits) = saved else { return };

        export.restore_layout_settings(edits.export_layout.as_ref());
        if session.selected_choice().is_some_and(|choice| edits.matches(choice)) {
            session.set_projection_mode(edits.projection, export);
            session.set_clip_lens_masks(edits.lens_mask, edits.theater_lens_mask.unwrap_or(edits.lens_mask), export);
            edits.left_eye.apply(&mut session.left_eye);
            edits.right_eye.apply(&mut session.right_eye);
            edits.yaw.apply(&mut session.horizon[0]);
            edits.pitch.apply(&mut session.horizon[1]);
            edits.roll.apply(&mut session.horizon[2]);
            session.swap_eyes = edits.swap_eyes;
            session.eye_match = edits.eye_match.filter(|_| !session.is_single_fisheye());
        } else {
            let projection = session.projection;
            session.set_projection_mode(projection, export);
            session.switch_video_lens_mask(export);
        }

        session.auto_tilt = edits.level_tilt && session.clip.has_camera_attitude;
        session.auto_roll = edits.level_roll && session.clip.has_camera_attitude;
        if session.clip.is_cinema_raw {
            if let Some(development) = &edits.raw_development {
                // `SetRawDevelopment`: quick development is a preference, not a clip edit.
                let quick_development = session.raw_development.as_ref().map_or(development.quick_development, |current| current.quick_development);
                session.raw_development = Some(RawDevelopmentSettings { quick_development, ..development.clone() });
            }
            if let Some(saved_colour) = &edits.colour {
                saved_colour.apply(colour);
            }
        }
        session.trim_start = invariant_number_text(&edits.trim_start);
        session.trim_end = invariant_number_text(&edits.trim_end);
        if edits.playhead_seconds.is_finite() {
            session.timeline = edits.playhead_seconds.clamp(0.0, session.timeline_maximum());
        }
    }

    /// `TrySaveClipEditsOnClose`, after the caller remembered the open clip: writes the changed
    /// edits. False when some could not be written (they stay in memory).
    pub fn save(&mut self) -> bool {
        let Some(directory) = self.directory.clone() else { return true };
        for key in self.pending_saves.clone() {
            let Some(tracked) = self.edits.get(&key) else {
                self.pending_saves.remove(&key);
                continue;
            };
            if Some(tracked.source) != ClipSourceStamp::read(&tracked.path) {
                continue;
            }
            let destination = directory.join(clip_edits_file_name(&tracked.path));
            if write_atomically(&destination, tracked.to_json().to_string().as_bytes()).is_ok() {
                self.pending_saves.remove(&key);
                self.persisted.insert(key);
            }
        }
        self.pending_saves.is_empty()
    }
}

/// Writes a temporary file beside the target and moves it over the target.
pub fn write_atomically(destination: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(folder) = destination.parent() {
        std::fs::create_dir_all(folder)?;
    }
    let unique = SystemTime::now().duration_since(UNIX_EPOCH).map(|elapsed| elapsed.as_nanos()).unwrap_or_default();
    let mut temporary = destination.as_os_str().to_owned();
    temporary.push(format!(".{:x}{unique:x}.tmp", std::process::id()));
    let temporary = PathBuf::from(temporary);
    let result = std::fs::write(&temporary, bytes).and_then(|()| std::fs::rename(&temporary, destination));
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::clip::OpenedClip;
    use doublefish_core::api::{ClipCalibrationResult, ConversionSettings, MediaInfo, Rational, RawDevelopmentCapabilities};
    use doublefish_core::lenses::lens_presets;
    use doublefish_core::TimeSpan;

    /// An empty folder of this test's own under the system's temporary folder.
    pub fn test_folder(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!("doublefish-app-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    /// A session over a small file that stands for a clip with lens presets as its choices.
    pub fn session_for(path: &Path) -> (ClipSession, ExportPanelState) {
        if !path.exists() {
            std::fs::write(path, b"not really a clip").unwrap();
        }
        let media = MediaInfo {
            path: path.to_string_lossy().into_owned(),
            width: 3840,
            height: 1920,
            video_codec: "h264".into(),
            pixel_format: "yuv420p".into(),
            bit_depth: 8,
            frame_rate: Rational::new(25, 1),
            duration: TimeSpan::from_seconds(10.0),
            reported_video_frame_count: Some(250),
            has_matching_video_frame_rates: true,
            ..MediaInfo::default()
        };
        let choices: Vec<CalibrationChoice> = lens_presets::all()
            .iter()
            .map(|preset| CalibrationChoice {
                saved_label: preset.name.clone(),
                preset_id: Some(preset.id.clone()),
                settings: ConversionSettings::create_default(&media, preset),
                keep_detected_radius: true,
            })
            .collect();
        let initial_choice = choices.iter().position(|choice| choice.preset_id.as_deref() == Some(lens_presets::GENERIC_180_ID));
        let clip = OpenedClip {
            media,
            calibration: ClipCalibrationResult::default(),
            is_cinema_raw: false,
            raw_capabilities: RawDevelopmentCapabilities::default(),
            choices,
            initial_choice,
            calibration_details: Vec::new(),
            has_camera_attitude: false,
            has_recorded_motion: false,
            source_video_issue: None,
            details: String::new(),
            metadata: Vec::new(),
        };
        let mut export = ExportPanelState::default();
        export.set_clip(&clip.media, None);
        let size = export.capture_size_settings();
        let session = ClipSession::new(clip, &mut export);
        export.complete_clip_format(&size);
        (session, export)
    }

    fn edit(session: &mut ClipSession, export: &mut ExportPanelState) {
        let other = session.clip.choices.iter().position(|choice| choice.preset_id.as_deref() == Some(lens_presets::GENERIC_200_ID)).unwrap();
        session.select_choice(other, export);
        session.left_eye.center_x = "1000.5".into();
        session.right_eye.yaw = "-1.25".into();
        session.horizon[2].text = "3".into();
        session.horizon[2].text_changed();
        session.swap_eyes = true;
        session.set_clip_lens_masks(LensMaskMode::HardEdge, LensMaskMode::HardEdge, export);
        session.trim_start = "1".into();
        session.trim_end = "2.5".into();
        session.timeline = 4.0;
        export.set_video_layout(VideoOutputLayout::Mono180);
    }

    #[test]
    fn edits_come_back_from_the_saved_file() {
        let folder = test_folder("clip-edits-round-trip");
        let clip_path = folder.join("clip.mp4");
        let data = folder.join("data").join(CLIP_EDITS_FOLDER_NAME);
        let mut colour = ColourModel::default();

        let mut store = ClipEditsStore::in_directory(data.clone());
        let (mut session, mut export) = session_for(&clip_path);
        store.restore(&mut session, &mut export, &mut colour);
        store.remember(&session, &export, &colour);
        assert!(store.save() && !data.exists(), "an untouched clip leaves no file");

        edit(&mut session, &mut export);
        let edited = ClipEdits::capture(&session, &export, &colour).unwrap();
        store.remember(&session, &export, &colour);
        assert!(store.has_pending_saves());
        assert!(store.save());
        let file = data.join(clip_edits_file_name(&session.clip.media.path));
        assert!(file.is_file());
        assert_eq!(std::fs::read_dir(&data).unwrap().count(), 1, "no temporary file is left behind");

        // The same app, later: the clip is opened again and shows the remembered edits.
        let (mut again, mut again_export) = session_for(&clip_path);
        store.restore(&mut again, &mut again_export, &mut colour);
        assert_eq!(ClipEdits::capture(&again, &again_export, &colour).unwrap(), edited);

        // Another run of the app reads the file.
        let mut second = ClipEditsStore::in_directory(data.clone());
        let (mut reopened, mut reopened_export) = session_for(&clip_path);
        second.restore(&mut reopened, &mut reopened_export, &mut colour);
        assert_eq!(ClipEdits::capture(&reopened, &reopened_export, &colour).unwrap(), edited);
        assert_eq!(reopened.selected_choice().unwrap().preset_id.as_deref(), Some(lens_presets::GENERIC_200_ID));
        assert!(reopened.estimated_calibration_confirmed && reopened.swap_eyes);
        assert_eq!((reopened.left_eye.center_x.as_str(), reopened.trim_end.as_str(), reopened.timeline), ("1000.5", "2.5", 4.0));
        assert_eq!((reopened.horizon[2].slider, reopened.lens_mask), (3.0, LensMaskMode::HardEdge));
        assert_eq!(reopened_export.video_layout, VideoOutputLayout::Mono180);
        second.remember(&reopened, &reopened_export, &colour);
        assert!(!second.has_pending_saves(), "nothing changed, nothing to write");

        // A changed source no longer matches its saved edits.
        std::fs::write(&clip_path, b"another recording under the same name").unwrap();
        let mut third = ClipEditsStore::in_directory(data);
        let (mut changed, mut changed_export) = session_for(&clip_path);
        third.restore(&mut changed, &mut changed_export, &mut colour);
        assert!(!third.contains(&changed.clip.media.path));
        assert_eq!(changed.selected_choice().unwrap().preset_id.as_deref(), Some(lens_presets::GENERIC_180_ID));
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn eye_matching_is_a_reversible_clip_edit_without_a_local_colour_transform() {
        let folder = test_folder("clip-edits-eye-match");
        let path = folder.join("take.mp4");
        let mut colour = ColourModel::default();
        let mut store = ClipEditsStore::in_directory(folder.clone());
        let (mut session, mut export) = session_for(&path);
        store.restore(&mut session, &mut export, &mut colour);
        assert!(session.eye_match.is_none());
        let matched = EyeMatch::new([1.025, 0.99, 1.01]).unwrap();
        session.eye_match = Some(matched);
        store.remember(&session, &export, &colour);
        assert!(store.has_pending_saves() && store.save());

        // Opening successive clips in a batch must restore only the matching source's gains.
        let (mut other, mut other_export) = session_for(&folder.join("other.mp4"));
        store.restore(&mut other, &mut other_export, &mut colour);
        assert!(other.eye_match.is_none());
        let (mut again, mut again_export) = session_for(&path);
        store.restore(&mut again, &mut again_export, &mut colour);
        assert_eq!(again.eye_match, Some(matched));

        let mut reopened = ClipEditsStore::in_directory(folder.clone());
        let (mut session, mut export) = session_for(&path);
        reopened.restore(&mut session, &mut export, &mut colour);
        assert_eq!(session.eye_match, Some(matched));
        assert!(reopened.get(&session.clip.media.path).unwrap().settings.colour.is_none());
        session.eye_match = None;
        reopened.remember(&session, &export, &colour);
        assert!(reopened.has_pending_saves() && reopened.save());
        let file = folder.join(clip_edits_file_name(&session.clip.media.path));
        let saved: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
        assert!(saved["Settings"].get(EYE_MATCH_GAINS).is_none());
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_file_of_the_csharp_app_is_read_and_its_other_members_are_kept() {
        let folder = test_folder("clip-edits-csharp");
        let clip_path = folder.join("clip.mp4");
        let data = folder.join(CLIP_EDITS_FOLDER_NAME);
        std::fs::create_dir_all(&data).unwrap();
        let (probe, _) = session_for(&clip_path);
        let path = probe.clip.media.path.clone();
        let stamp = ClipSourceStamp::read(&path).unwrap();
        let preset = probe.selected_choice().unwrap();

        // The shape `System.Text.Json` writes, with a regional decimal comma in the fields.
        let text = r#"{"Source":SOURCE,"Settings":{"PresetId":"PRESET","CalibrationLabel":"LABEL","EstimatedCalibrationConfirmed":true,
            "LeftEye":{"CenterX":"1000,125","CenterY":"1020,25","Radius":"900,125","Fov":"190","Yaw":"0,375","Pitch":"0,625","Roll":"-0,125"},
            "RightEye":{"CenterX":"3072,125","CenterY":"1024,5","Radius":"900,25","Fov":"190","Yaw":"0,125","Pitch":"0,375","Roll":"-0,5"},
            "Yaw":{"Text":"0","SliderValue":0},"Pitch":{"Text":"1,5","SliderValue":1.5},"Roll":{"Text":"0","SliderValue":0},
            "LevelTilt":false,"LevelRoll":false,"SwapEyes":true,"Projection":0,"LensMask":2,"RawDevelopment":null,"Colour":null,
            "UseAutomaticParallax":true,"Stabilization":1,"TrimStart":"","TrimEnd":"7,5","PlayheadSeconds":2,
            "ExportLayout":{"VideoLayout":2,"VideoCrop":0,"StillLayout":null,"ExtendStillTo360":false,"StillMonoCrop":0,"TheaterMode":0},
            "DetectionMode":1,"TheaterLensMask":null,"FutureSetting":[1,2]},
            "AnalysisTime":"00:00:01.5000000","Geometry":{"Left":EYE,"Right":EYE,"AnalysisVersion":5},
            "StabilizationPaths":{"Standard":{"FirstFrame":0,"Rotations":[{"YawDegrees":0.1,"PitchDegrees":-0.30000000000000004,"RollDegrees":0}],"MaskRotations":null}},
            "Parallax":{"MatchedFeatures":24,"BeforeDegrees":0.75},"Provenance":null,"FutureMember":"kept"}"#
            .replace("EYE", r#"{"CenterXPixels":3072.125,"CenterYPixels":1024.5,"Radius90Pixels":900.25,"MagnifyHorizontal":1.015625,"MagnifyVertical":1.0234375,"YawDegrees":0.1875,"PitchDegrees":0.3125,"RollDegrees":-0.0625}"#)
            .replace("SOURCE", &stamp.to_json().to_string())
            .replace("PRESET", preset.preset_id.as_deref().unwrap())
            .replace("LABEL", &preset.saved_label);
        let file = data.join(clip_edits_file_name(&path));
        std::fs::write(&file, &text).unwrap();
        let original: Value = serde_json::from_str(&text).unwrap();

        let mut colour = ColourModel::default();
        let mut store = ClipEditsStore::in_directory(data);
        let (mut session, mut export) = session_for(&clip_path);
        store.restore(&mut session, &mut export, &mut colour);
        assert_eq!(session.left_eye.center_x, "1000.125", "shown with a decimal point");
        assert_eq!((session.horizon[1].text.as_str(), session.horizon[1].slider), ("1.5", 1.5));
        assert_eq!((session.trim_end.as_str(), session.timeline), ("7.5", 2.0));
        assert!(session.swap_eyes && session.estimated_calibration_confirmed);
        assert_eq!(session.lens_mask, LensMaskMode::Feathered);
        assert_eq!(export.video_layout, VideoOutputLayout::Mono180);

        // Nothing was edited: the file is not rewritten.
        store.remember(&session, &export, &colour);
        assert!(!store.has_pending_saves());

        session.trim_start = "0.5".into();
        store.remember(&session, &export, &colour);
        assert!(store.save());
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        // This clip has no factory lens data, so the fitted alignment cannot be put on a lens: it is
        // dropped, as the C# drops it. The other analysis members come back as they were.
        assert_eq!(saved["Parallax"], Value::Null);
        for key in ["AnalysisTime", "Geometry", "StabilizationPaths", "Provenance", "FutureMember", "Source"] {
            assert_eq!(saved[key], original[key], "{key}");
        }
        let (settings, before) = (&saved["Settings"], &original["Settings"]);
        assert_eq!(settings["TrimStart"], "0.5");
        for key in ["LeftEye", "RightEye", "Pitch", "TrimEnd", "UseAutomaticParallax", "Stabilization", "DetectionMode", "FutureSetting", "ExportLayout", "PresetId"] {
            assert_eq!(settings[key], before[key], "{key}");
        }
        assert_eq!(settings.as_object().unwrap().len(), before.as_object().unwrap().len());
        let _ = std::fs::remove_dir_all(&folder);
    }

    /// With `DOUBLEFISH_APP_TEST_SAVED_EDITS` naming a file the C# app saved (read only): this
    /// app reads its settings and stamp and writes them back member for member.
    #[test]
    fn a_real_file_of_the_csharp_app_reads_and_writes_back_the_same() {
        let Some(path) = std::env::var_os("DOUBLEFISH_APP_TEST_SAVED_EDITS") else {
            println!("DOUBLEFISH_APP_TEST_SAVED_EDITS is not set: the comparison with a file of the C# app was not run.");
            return;
        };
        let text = std::fs::read_to_string(path).expect("cannot read DOUBLEFISH_APP_TEST_SAVED_EDITS");
        let document: Value = serde_json::from_str(&text).unwrap();
        let settings = ClipEdits::from_json(&document["Settings"]).expect("the settings can be restored");
        assert_eq!(Value::Object(settings.to_json()), document["Settings"]);
        let source = ClipSourceStamp::from_json(&document["Source"]).expect("the stamp can be read");
        assert_eq!(source.to_json(), document["Source"]);
        let parallax = SavedParallax::from_json(document.get("Parallax")).expect("the alignment can be read");
        assert_eq!(parallax.map_or(Value::Null, |parallax| parallax.to_json()), document["Parallax"]);
        let geometry = StabilizationGeometry::from_json(document.get("Geometry")).expect("the geometry can be read");
        assert_eq!(geometry.map_or(Value::Null, |geometry| geometry.to_json()), document["Geometry"]);
        let paths = StabilizationPaths::from_json(document.get("StabilizationPaths")).expect("the paths can be read");
        assert_eq!(paths.to_json(), document["StabilizationPaths"]);
        let provenance = StabilizationProvenance::from_json(document.get("Provenance")).expect("the provenance can be read");
        assert_eq!(provenance.map_or(Value::Null, |provenance| provenance.to_json()), document["Provenance"]);
    }

    #[test]
    fn settings_round_trip_through_json_and_refuse_undefined_values() {
        let folder = test_folder("clip-edits-json");
        let (mut session, mut export) = session_for(&folder.join("clip.mp4"));
        edit(&mut session, &mut export);
        let colour = ColourModel { choice: ColourChoice::BuiltIn(BuiltInColorTransform::Bt2020PqToRec709), ..ColourModel::default() };
        let mut edits = ClipEdits::capture(&session, &export, &colour).unwrap();
        edits.raw_development = Some(RawDevelopmentSettings {
            gamma: RawGamma::CanonLog3,
            white_balance: RawWhiteBalanceMode::Click,
            click_white_balance: Some(RawWhiteBalanceSample::new(0.25, 0.75, 12)),
            iso_speed: Some(800),
            brightness_stops: -0.5,
            ..RawDevelopmentSettings::default()
        });
        edits.colour = Some(ColourEdits::capture(&colour));
        edits.theater_lens_mask = Some(LensMaskMode::Off);
        edits.stabilization = Some(1);
        let json = Value::Object(edits.to_json());
        assert_eq!(ClipEdits::from_json(&json), Some(edits.clone()));
        assert_eq!(json["Colour"]["Transform"]["Kind"], 1);
        assert_eq!(json["Colour"]["Transform"]["BuiltIn"], 5);
        assert_eq!(json["RawDevelopment"]["ClickWhiteBalance"]["FrameIndex"], 12);
        assert_eq!(json.as_object().unwrap().len(), 23, "the members of the C# record");

        let mut restored = ColourModel::default();
        edits.colour.as_ref().unwrap().apply(&mut restored);
        assert_eq!(restored, colour);

        for (key, value) in [("Projection", Value::from(2)), ("LensMask", Value::from(9)), ("Stabilization", Value::from(2)), ("LeftEye", Value::Null), ("TrimStart", Value::Null)] {
            let mut broken = json.clone();
            broken[key] = value;
            assert_eq!(ClipEdits::from_json(&broken), None, "{key}");
        }
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn dates_are_written_like_system_text_json() {
        let ticks = parse_date_time("2026-11-28T09:50:54.5336993Z").unwrap();
        assert_eq!(format_date_time(ticks), "2026-11-28T09:50:54.5336993Z");
        // 2026-11-28 is 20,785 days after 1970-01-01.
        assert_eq!(ticks, UNIX_EPOCH_TICKS + (20_785 * 86_400 + 9 * 3600 + 50 * 60 + 54) * TICKS_PER_SECOND + 5_336_993);
        assert_eq!(format_date_time(parse_date_time("2026-11-28T09:51:42Z").unwrap()), "2026-11-28T09:51:42Z");
        assert_eq!(format_date_time(parse_date_time("2024-02-29T23:59:59.5").unwrap()), "2024-02-29T23:59:59.5Z");
        assert_eq!(parse_date_time("2026-11-28T10:50:54+01:00"), parse_date_time("2026-11-28T09:50:54Z"));
        assert_eq!(format_date_time(UNIX_EPOCH_TICKS), "1970-01-01T00:00:00Z");
        assert_eq!(format_date_time(UNIX_EPOCH_TICKS - 1), "1969-12-31T23:59:59.9999999Z");
        assert_eq!(parse_date_time("yesterday"), None);
        assert_eq!(parse_date_time("2026-13-01T00:00:00Z"), None);
    }

    #[test]
    fn file_names_are_the_hash_of_the_upper_cased_path() {
        // SHA-256 of the UTF-8 text "D:\CLIPS\A001.MP4", as `Convert.ToHexString` prints it.
        #[cfg(windows)]
        assert_eq!(clip_edits_file_name("D:\\Clips\\a001.mp4"), clip_edits_file_name("d:\\clips\\A001.MP4"));
        assert_eq!(to_upper_invariant("straße ı é.mp4"), "STRAßE ı É.MP4");
        assert_eq!(to_hex_string(&Sha256::digest(b"abc")), "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD");
        let name = clip_edits_file_name("clip.mp4");
        assert!(name.len() == 69 && name.ends_with(".json"));
    }

    #[test]
    fn comma_decimals_become_points_and_other_text_stays() {
        assert_eq!(invariant_number_text("1000,125"), "1000.125");
        assert_eq!(invariant_number_text("-0,375"), "-0.375");
        assert_eq!(invariant_number_text("1.5"), "1.5");
        assert_eq!(invariant_number_text("1,234,5"), "1,234,5");
        assert_eq!(invariant_number_text("a,b"), "a,b");
        assert_eq!(invariant_number_text(""), "");
    }
}
