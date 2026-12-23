//! The editing state of the open clip and how it becomes a `ConversionSettings`: the model
//! behind the Correction and Colour tabs and the timeline. Ports `ReadSettings`, `ReadColor`
//! and the trim/time helpers of `MainWindow.Settings.cs`, `ApplyLensDefaults`, `SetProjectionMode`
//! and the lens-mask pair of `MainWindow.Calibration.cs`, the trim texts of `MainWindow.xaml.cs`,
//! `GetPlaybackBounds` of `MainWindow.Playback.cs`, the preview widths of
//! `MainWindow.PreviewResolution.cs`, and `EyeEditor`/`AngleEditor`.
//!
//! No widget code here: the UI edits these fields and the functions read them.

use doublefish_core::api::{
    BuiltInColorTransform, CalibrationSource, CinemaRawPreviewScale, ColorTransform, ColorTransformKind,
    ConversionSettings, ExportRequest, EyeCalibration, EyeCircle, LensMaskMode, MediaInfo, ProjectionMode,
    RawDevelopmentSettings, Rotation, StabilizationPath, TrimRange, VideoOutputLayout,
};
use doublefish_core::color::r5c_mp4_display_assist;
use doublefish_core::ffmpeg::still_image_exporter::StillImageLayout;
use doublefish_core::remap::NativeFisheyePreview;
use doublefish_core::timing::source_timecode_readout;
use doublefish_core::TimeSpan;

use crate::clip::{file_name, CalibrationChoice, OpenedClip, SAVED_SIDECAR_CALIBRATION_KEY};
use crate::export_panel::{ExportPanelState, StillFormat};
use crate::field_values::{self, format, format_count, format_decimals};

pub const PROJECTION_MODES: [(&str, ProjectionMode); 2] = [("Fast", ProjectionMode::Fast), ("Precise", ProjectionMode::Precise)];
pub const LENS_MASK_MODES: [(&str, LensMaskMode); 4] = [
    ("Automatic", LensMaskMode::Automatic),
    ("Feathered", LensMaskMode::Feathered),
    ("Hard edge", LensMaskMode::HardEdge),
    ("Off", LensMaskMode::Off),
];

pub const RECORDED_DISPLAY_ASSIST_KEY: &str = "RecordedDisplayAssist";

/// One entry of the "Colour transform" picker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourChoice {
    Source,
    RecordedDisplayAssist,
    BuiltIn(BuiltInColorTransform),
    CustomCubeLut,
}

pub const COLOURS: [(&str, ColourChoice); 13] = [
    ("Source colour", ColourChoice::Source),
    ("Recorded display assist", ColourChoice::RecordedDisplayAssist),
    ("C-Log 3 / Cinema Gamut → Rec.709", ColourChoice::BuiltIn(BuiltInColorTransform::CanonLog3CinemaGamutToRec709)),
    ("C-Log 3 / Cinema Gamut display assist", ColourChoice::BuiltIn(BuiltInColorTransform::CanonLog3CinemaGamutViewAssist)),
    ("C-Log 3 / BT.2020 → Rec.709", ColourChoice::BuiltIn(BuiltInColorTransform::CanonLog3Rec2020ToRec709)),
    ("C-Log 3 / BT.2020 display assist", ColourChoice::BuiltIn(BuiltInColorTransform::CanonLog3Rec2020ViewAssist)),
    ("C-Log 3 / BT.709 → Rec.709", ColourChoice::BuiltIn(BuiltInColorTransform::CanonLog3Rec709ToRec709)),
    ("C-Log 3 / BT.709 display assist", ColourChoice::BuiltIn(BuiltInColorTransform::CanonLog3Rec709ViewAssist)),
    ("C-Log 2 / Cinema Gamut → Rec.709", ColourChoice::BuiltIn(BuiltInColorTransform::CanonLog2CinemaGamutToRec709)),
    ("C-Log / BT.709 → Rec.709", ColourChoice::BuiltIn(BuiltInColorTransform::CanonLogRec709ToRec709)),
    ("PQ / BT.2020 → Rec.709", ColourChoice::BuiltIn(BuiltInColorTransform::Bt2020PqToRec709)),
    ("HLG / BT.2020 → Rec.709", ColourChoice::BuiltIn(BuiltInColorTransform::Bt2020HlgToRec709)),
    ("Custom .cube LUT", ColourChoice::CustomCubeLut),
];

fn built_in_name(transform: BuiltInColorTransform) -> &'static str {
    use BuiltInColorTransform::*;
    match transform {
        CanonLog3CinemaGamutToRec709 => "CanonLog3CinemaGamutToRec709",
        CanonLog3Rec2020ToRec709 => "CanonLog3Rec2020ToRec709",
        CanonLog3Rec709ToRec709 => "CanonLog3Rec709ToRec709",
        CanonLogRec709ToRec709 => "CanonLogRec709ToRec709",
        CanonLog2CinemaGamutToRec709 => "CanonLog2CinemaGamutToRec709",
        Bt2020PqToRec709 => "Bt2020PqToRec709",
        Bt2020HlgToRec709 => "Bt2020HlgToRec709",
        CanonLog3CinemaGamutViewAssist => "CanonLog3CinemaGamutViewAssist",
        CanonLog3Rec709ViewAssist => "CanonLog3Rec709ViewAssist",
        CanonLog3Rec2020ViewAssist => "CanonLog3Rec2020ViewAssist",
    }
}

impl ColourChoice {
    /// `ColorKey`: the value kept in the preferences (the C# enum names).
    pub fn key(self) -> &'static str {
        match self {
            ColourChoice::Source => "None",
            ColourChoice::RecordedDisplayAssist => RECORDED_DISPLAY_ASSIST_KEY,
            ColourChoice::BuiltIn(transform) => built_in_name(transform),
            ColourChoice::CustomCubeLut => "CustomCubeLut",
        }
    }

    pub fn label(self) -> &'static str {
        COLOURS.iter().find(|(_, choice)| *choice == self).map_or("", |(label, _)| *label)
    }
}

/// The Colour tab.
#[derive(Clone, Debug, PartialEq)]
pub struct ColourModel {
    pub choice: ColourChoice,
    pub lut_path: String,
    pub apply_to_preview: bool,
    pub apply_to_export: bool,
}

impl Default for ColourModel {
    fn default() -> Self {
        ColourModel { choice: ColourChoice::Source, lut_path: String::new(), apply_to_preview: true, apply_to_export: true }
    }
}

impl ColourModel {
    /// The Colour tab as the preferences describe it (`InitializePickers`).
    pub fn from_preferences(color: Option<&str>, lut_path: Option<&str>, preview: Option<bool>, export: Option<bool>) -> ColourModel {
        let saved_lut = lut_path.filter(|path| std::path::Path::new(path).is_file());
        let choice = COLOURS
            .iter()
            .map(|(_, choice)| *choice)
            .find(|choice| (*choice != ColourChoice::CustomCubeLut || saved_lut.is_some()) && Some(choice.key()) == color)
            .unwrap_or(ColourChoice::Source);
        ColourModel {
            choice,
            lut_path: saved_lut.unwrap_or_default().to_owned(),
            apply_to_preview: preview.unwrap_or(true),
            apply_to_export: export.unwrap_or(true),
        }
    }

    /// `ReadColor`.
    pub fn read(&self, for_export: bool, clip: Option<&OpenedClip>) -> Result<ColorTransform, String> {
        let apply = if for_export { self.apply_to_export } else { self.apply_to_preview };
        if !apply {
            return Ok(ColorTransform::none());
        }
        match self.choice {
            ColourChoice::Source => Ok(ColorTransform::none()),
            ColourChoice::RecordedDisplayAssist => Ok(clip
                .filter(|clip| !clip.is_cinema_raw)
                .and_then(|clip| r5c_mp4_display_assist::resolve(&clip.media, clip.camera_attitude_source()))
                .map_or_else(ColorTransform::none, ColorTransform::from_built_in)),
            ColourChoice::BuiltIn(transform) => Ok(ColorTransform::from_built_in(transform)),
            ColourChoice::CustomCubeLut => {
                let path = self.lut_path.trim();
                if path.is_empty() {
                    return Err("Choose a .cube LUT file.".to_owned());
                }
                let full = std::path::absolute(path).map_err(|error| error.to_string())?;
                ColorTransform::from_cube_lut(&full.to_string_lossy()).map_err(|error| error.to_string())
            }
        }
    }

    /// `RefreshExportColourSummary`. `raw_output_label` is the RAW panel's output colour.
    pub fn export_summary(&self, clip: Option<&OpenedClip>, raw_output_label: Option<&str>) -> String {
        let Some(clip) = clip else { return String::new() };
        let label = match self.read(true, Some(clip)) {
            Ok(transform) => match transform.kind {
                ColorTransformKind::CustomCubeLut => {
                    let path = transform.custom_cube_lut_path.unwrap_or_default();
                    if std::path::Path::new(&path).is_file() { file_name(&path) } else { format!("Missing LUT · {}", file_name(&path)) }
                }
                ColorTransformKind::BuiltIn => ColourChoice::BuiltIn(transform.built_in).label().to_owned(),
                ColorTransformKind::None if clip.is_cinema_raw => raw_output_label.unwrap_or("Source colour").to_owned(),
                ColorTransformKind::None => "Source colour".to_owned(),
            },
            Err(_) => "Choose a .cube LUT file".to_owned(),
        };
        format!("Export colour · {label}")
    }
}

/// `AngleEditor`: one axis of the manual horizon.
#[derive(Clone, Debug, PartialEq)]
pub struct AngleField {
    pub axis: &'static str,
    pub text: String,
    pub slider: f64,
    original: f64,
}

impl AngleField {
    pub const MINIMUM: f64 = -20.0;
    pub const MAXIMUM: f64 = 20.0;

    pub fn new(axis: &'static str) -> AngleField {
        AngleField { axis, text: "0".to_owned(), slider: 0.0, original: 0.0 }
    }

    pub fn set_angle(&mut self, value: f64, update_default: bool) {
        if update_default {
            self.original = value;
        }
        self.text = format(value);
        self.slider = value.clamp(Self::MINIMUM, Self::MAXIMUM);
    }

    pub fn reset(&mut self) {
        self.set_angle(self.original, true);
    }

    pub fn slider_changed(&mut self) {
        self.text = format(self.slider);
    }

    pub fn text_changed(&mut self) {
        if let Some(value) = field_values::try_number(&self.text) {
            self.slider = value.clamp(Self::MINIMUM, Self::MAXIMUM);
        }
    }

    pub fn read(&self) -> Result<f64, String> {
        field_values::number_or_original(&self.text, &format!("horizon {}", self.axis.to_lowercase()), self.original)
    }
}

/// `EyeEditor`: the seven fields of one source circle.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct EyeFields {
    pub name: String,
    pub center_x: String,
    pub center_y: String,
    pub radius: String,
    pub fov: String,
    pub yaw: String,
    pub pitch: String,
    pub roll: String,
}

impl EyeFields {
    pub fn set_calibration(&mut self, eye: &EyeCalibration) {
        self.set_circle(&eye.to_circle());
        self.fov = format(eye.fov_degrees);
        self.yaw = format(eye.yaw_degrees);
        self.pitch = format(eye.pitch_degrees);
        self.roll = format(eye.roll_degrees);
    }

    pub fn set_circle(&mut self, circle: &EyeCircle) {
        self.set_center(circle);
        self.radius = format(circle.radius_pixels);
    }

    pub fn set_center(&mut self, circle: &EyeCircle) {
        self.center_x = format(circle.center_x_pixels);
        self.center_y = format(circle.center_y_pixels);
    }

    pub fn read_calibration(&self, initial: &EyeCalibration, use_circle_size: bool) -> Result<EyeCalibration, String> {
        let read = |text: &str, name: &str, original: f64| {
            field_values::number_or_original(text, &format!("{} {name}", self.name), original)
        };
        let mut eye = initial.clone();
        eye.center_x_pixels = read(&self.center_x, "center X", initial.center_x_pixels)?;
        eye.center_y_pixels = read(&self.center_y, "center Y", initial.center_y_pixels)?;
        if use_circle_size {
            eye.radius_pixels = read(&self.radius, "radius", initial.radius_pixels)?;
            eye.fov_degrees = read(&self.fov, "field of view", initial.fov_degrees)?;
        }
        eye.yaw_degrees = read(&self.yaw, "yaw", initial.yaw_degrees)?;
        eye.pitch_degrees = read(&self.pitch, "pitch", initial.pitch_degrees)?;
        eye.roll_degrees = read(&self.roll, "roll", initial.roll_degrees)?;
        Ok(eye)
    }
}

/// The entries of "Preview width".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewWidthChoice {
    Px640,
    Px1000,
    Px1600,
    /// The native Quarter raster of a CRM (2048 px).
    Raw2048,
    Full,
    Half,
    Quarter,
}

impl PreviewWidthChoice {
    pub fn label(self) -> &'static str {
        match self {
            PreviewWidthChoice::Px640 => "640 px",
            PreviewWidthChoice::Px1000 => "1000 px",
            PreviewWidthChoice::Px1600 => "1600 px",
            PreviewWidthChoice::Raw2048 => "2048 px",
            PreviewWidthChoice::Full => "Full",
            PreviewWidthChoice::Half => "Half",
            PreviewWidthChoice::Quarter => "Quarter",
        }
    }

    fn native_divisor(self) -> i32 {
        match self {
            PreviewWidthChoice::Full => 1,
            PreviewWidthChoice::Half => 2,
            PreviewWidthChoice::Quarter => 4,
            _ => 0,
        }
    }
}

/// What the preview shows, apart from the clip's own edits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreviewView {
    /// Momentary comparison in the Colour tab. Never used when building an export.
    pub bypass_eye_match: bool,
    pub show_source: bool,
    pub width: PreviewWidthChoice,
    /// Packed stereo render width while a headset is watching.
    pub headset_width: Option<i32>,
    pub raw_scale: CinemaRawPreviewScale,
    /// "Pick white" is active: the sensor view is shown at a fixed width.
    pub picking_raw_white: bool,
}

impl PreviewView {
    /// The scale these settings are developed at. The picker belongs to Quick development and keeps
    /// its choice while it is disabled; full quality is always developed at full size.
    pub fn processing_scale(&self, settings: &ConversionSettings) -> CinemaRawPreviewScale {
        if settings.raw_development.as_ref().is_some_and(|raw| raw.quick_development) {
            self.raw_scale
        } else {
            CinemaRawPreviewScale::Full
        }
    }
}

impl Default for PreviewView {
    fn default() -> Self {
        PreviewView {
            bypass_eye_match: false,
            show_source: false,
            width: PreviewWidthChoice::Px1000,
            headset_width: None,
            raw_scale: CinemaRawPreviewScale::Full,
            picking_raw_white: false,
        }
    }
}

/// The clip being edited.
#[derive(Clone, Debug)]
pub struct ClipSession {
    pub clip: OpenedClip,
    pub choice: usize,
    /// `_defaults`: the settings of the selected calibration choice.
    pub defaults: Option<ConversionSettings>,
    pub estimated_calibration_confirmed: bool,
    pub advanced_open: bool,
    pub projection: ProjectionMode,
    pub lens_mask: LensMaskMode,
    vr_lens_mask: LensMaskMode,
    theater_lens_mask: LensMaskMode,
    theater_mask_selected: bool,
    pub swap_eyes: bool,
    /// A fixed match for this recording, independent of the display LUT.
    pub eye_match: Option<doublefish_core::color::eye_match::EyeMatch>,
    pub auto_tilt: bool,
    pub auto_roll: bool,
    pub horizon: [AngleField; 3],
    pub left_eye: EyeFields,
    pub right_eye: EyeFields,
    pub trim_start: String,
    pub trim_end: String,
    /// The position of the timeline in seconds.
    pub timeline: f64,
    /// The selected stabilization path, when an analysis is applied (`ReadStabilization`).
    pub stabilization: Option<StabilizationPath>,
    /// A strength is selected whose path is not analyzed yet: what an export fails with
    /// (`ReadStabilization(forExport: true)`). The projection is Precise meanwhile.
    pub stabilization_pending: Option<&'static str>,
    /// Applies the selected stereo alignment to settings (`ApplyParallax`); set by the alignment code.
    pub parallax_lens: Option<doublefish_core::api::FactoryLensModel>,
    /// `_rawPreviewOpticalLens`: the lens packet a Cinema RAW Light picture is developed with (the
    /// alignment saved beside the clip or found by the analysis, else the factory lens); set by
    /// the alignment code.
    pub raw_preview_optical_lens: Option<doublefish_core::api::FactoryLensModel>,
    /// The RAW development of a CRM clip (the RAW Dev tab).
    pub raw_development: Option<RawDevelopmentSettings>,
    /// The message of a RAW Dev field that cannot be read; `raw_development` is then the last readable state.
    pub raw_development_error: Option<String>,
}

impl ClipSession {
    pub fn new(clip: OpenedClip, export: &mut ExportPanelState) -> ClipSession {
        let choice = clip.initial_choice.unwrap_or(0);
        let mut session = ClipSession {
            clip,
            choice,
            defaults: None,
            estimated_calibration_confirmed: false,
            advanced_open: false,
            projection: ProjectionMode::Fast,
            lens_mask: LensMaskMode::Automatic,
            vr_lens_mask: LensMaskMode::Automatic,
            theater_lens_mask: LensMaskMode::Automatic,
            theater_mask_selected: false,
            swap_eyes: false,
            eye_match: None,
            auto_tilt: false,
            auto_roll: false,
            horizon: [AngleField::new("Pan °"), AngleField::new("Tilt °"), AngleField::new("Roll °")],
            left_eye: EyeFields::default(),
            right_eye: EyeFields::default(),
            trim_start: String::new(),
            trim_end: String::new(),
            timeline: 0.0,
            stabilization: None,
            stabilization_pending: None,
            parallax_lens: None,
            raw_preview_optical_lens: None,
            raw_development: None,
            raw_development_error: None,
        };
        session.estimated_calibration_confirmed = false;
        session.apply_lens_defaults(true, export);
        session
    }

    pub fn media(&self) -> &MediaInfo {
        &self.clip.media
    }

    /// `_rawPreviewOpticalLens`, or the factory lens until the alignment code has set it.
    pub fn raw_optical_lens(&self) -> Option<&doublefish_core::api::FactoryLensModel> {
        self.raw_preview_optical_lens.as_ref().or(self.clip.camera_attitude_source())
    }

    pub fn selected_choice(&self) -> Option<&CalibrationChoice> {
        self.clip.choices.get(self.choice)
    }

    pub fn is_single_fisheye(&self) -> bool {
        self.defaults.as_ref().is_some_and(|defaults| defaults.is_single_fisheye)
    }

    pub fn stereo_output(&self, export: &ExportPanelState) -> bool {
        self.defaults.as_ref().is_some_and(|s| !s.is_single_fisheye) && if self.clip.media.is_still_image {
            matches!(export.still_format, StillFormat::Stereo180 | StillFormat::Extended360 | StillFormat::Theater)
        } else {
            matches!(export.video_layout, VideoOutputLayout::Stereo180 | VideoOutputLayout::Stereo360 | VideoOutputLayout::StereoTheater)
        }
    }

    /// `CalibrationChanged`.
    pub fn select_choice(&mut self, index: usize, export: &mut ExportPanelState) {
        self.choice = index;
        self.estimated_calibration_confirmed = self.selected_choice().is_some_and(|choice| choice.preset_id.is_some());
        self.apply_lens_defaults(false, export);
    }

    /// `ApplyLensDefaults`.
    pub fn apply_lens_defaults(&mut self, initialize_clip: bool, export: &mut ExportPanelState) {
        let Some(choice) = self.selected_choice().cloned() else { return };
        let settings = choice.settings;
        let needs_lens_setup = settings.lens_model.as_ref().map(|model| model.source) != Some(CalibrationSource::ClipMetadata);
        if initialize_clip {
            self.advanced_open = needs_lens_setup;
        }
        let media = self.clip.media.clone();
        export.set_source_geometry(
            settings.is_single_fisheye,
            settings.lens_model.is_some(),
            media.is_r5c_dual_fisheye(settings.lens_model.as_ref()),
        );
        self.left_eye.set_calibration(&settings.left_eye);
        self.right_eye.set_calibration(&settings.right_eye);
        self.left_eye.name = if settings.is_single_fisheye { "Source circle" } else { "Left source circle" }.to_owned();
        self.right_eye.name = "Right source circle".to_owned();
        self.set_horizon(&settings.horizon, true);
        self.swap_eyes = settings.swap_eyes;

        let automatic_eye_size = if media.is_still_image && !settings.is_single_fisheye {
            (media.width / 2) & !1
        } else {
            ExportRequest::recommend_output_eye_size_pixels(&media, &settings)
        };
        let wanted_projection = if initialize_clip { settings.projection } else { self.projection };
        let mask = settings.lens_mask;
        self.defaults = Some(settings);
        self.set_projection_mode(wanted_projection, export);
        export.set_recommended_eye_size(automatic_eye_size);

        if initialize_clip {
            self.set_clip_lens_masks(mask, mask, export);
            self.trim_start.clear();
            self.trim_end.clear();
        }
    }

    pub fn needs_lens_setup(&self) -> bool {
        self.defaults.as_ref().and_then(|settings| settings.lens_model.as_ref()).map(|model| model.source)
            != Some(CalibrationSource::ClipMetadata)
    }

    fn still_theater(&self, export: &ExportPanelState) -> bool {
        self.clip.media.is_still_image
            && !matches!(export.preview_layout(), StillImageLayout::Stereo180 | StillImageLayout::Mono180)
    }

    /// `SetProjectionMode`.
    pub fn set_projection_mode(&mut self, mode: ProjectionMode, export: &ExportPanelState) {
        let has_lens_model = self.defaults.as_ref().is_some_and(|defaults| defaults.lens_model.is_some());
        self.projection = if !has_lens_model {
            ProjectionMode::Fast
        } else if self.still_theater(export) || self.stabilization.is_some() || self.stabilization_pending.is_some() {
            ProjectionMode::Precise
        } else {
            mode
        };
    }

    /// Whether the Projection picker can be changed, and its tooltip.
    pub fn projection_picker(&self, export: &ExportPanelState) -> (bool, &'static str) {
        let has_lens_model = self.defaults.as_ref().is_some_and(|defaults| defaults.lens_model.is_some());
        let theater = self.still_theater(export);
        let stabilized = self.stabilization.is_some() || self.stabilization_pending.is_some();
        let tooltip = if !has_lens_model {
            "Precise projection needs a factory lens model."
        } else if self.clip.is_cinema_raw {
            "Cinema RAW Light uses Precise projection."
        } else if theater {
            "Theater uses Precise projection."
        } else if stabilized {
            "Image stabilization uses Precise projection."
        } else {
            "Precise uses the factory lens model. Fast uses the ideal-fisheye fit."
        };
        (has_lens_model && !self.clip.is_cinema_raw && !theater && !stabilized, tooltip)
    }

    fn has_separate_video_lens_masks(&self) -> bool {
        !self.clip.media.is_still_image && self.clip.media.is_r5c_dual_fisheye(self.clip.camera_attitude_source())
    }

    pub fn vr_lens_mask(&self) -> LensMaskMode {
        if self.theater_mask_selected { self.vr_lens_mask } else { self.lens_mask }
    }

    pub fn theater_lens_mask(&self) -> LensMaskMode {
        if self.theater_mask_selected { self.lens_mask } else { self.theater_lens_mask }
    }

    /// `SetClipLensMasks`.
    pub fn set_clip_lens_masks(&mut self, vr: LensMaskMode, theater: LensMaskMode, export: &ExportPanelState) {
        self.vr_lens_mask = vr;
        self.theater_lens_mask = theater;
        self.theater_mask_selected = self.has_separate_video_lens_masks() && export.video_layout.is_theater();
        self.lens_mask = if self.theater_mask_selected { theater } else { vr };
    }

    /// `SwitchVideoLensMask`: the VR and Theater layouts of an R5 C clip keep separate masks.
    pub fn switch_video_lens_mask(&mut self, export: &ExportPanelState) {
        let theater = self.has_separate_video_lens_masks() && export.video_layout.is_theater();
        if theater != self.theater_mask_selected {
            self.set_clip_lens_masks(self.vr_lens_mask(), self.theater_lens_mask(), export);
        }
    }

    pub fn set_horizon(&mut self, rotation: &Rotation, update_default: bool) {
        self.horizon[0].set_angle(rotation.yaw_degrees, update_default);
        self.horizon[1].set_angle(rotation.pitch_degrees, update_default);
        self.horizon[2].set_angle(rotation.roll_degrees, update_default);
    }

    pub fn reset_horizon(&mut self) {
        let rotation = self.defaults.as_ref().map_or(Rotation::NONE, |defaults| defaults.horizon.clone());
        self.set_horizon(&rotation, true);
    }

    fn read_manual_horizon(&self) -> Result<Rotation, String> {
        Ok(Rotation::new(self.horizon[0].read()?, self.horizon[1].read()?, self.horizon[2].read()?))
    }

    /// `UpdateCalibrationStatus`: the lines under "Lens calibration".
    pub fn calibration_status(&self) -> String {
        let Some(choice) = self.selected_choice() else { return String::new() };
        let lens_name = match &choice.preset_id {
            None => choice
                .settings
                .lens_model
                .as_ref()
                .and_then(|model| crate::clip::display_model_name(Some(&model.lens_name)))
                .map(str::to_owned),
            Some(_) => Some(choice.label().to_owned()),
        };
        let description = if choice.preset_id.is_some() && !self.estimated_calibration_confirmed {
            "Estimated from a lens preset. Check the selected lens before exporting."
        } else if choice.preset_id.is_some() {
            "Using the selected lens preset."
        } else if choice.saved_label == SAVED_SIDECAR_CALIBRATION_KEY {
            "Using the stereo alignment saved alongside the clip."
        } else if choice.settings.lens_model.as_ref().map(|model| model.source) == Some(CalibrationSource::LensDefault) {
            "Using the built-in calibration for this lens."
        } else {
            "Using the factory calibration recorded in this file."
        };
        match lens_name {
            Some(name) if !name.trim().is_empty() => format!("{name}\n{description}"),
            _ => description.to_owned(),
        }
    }

    // ---- time ----------------------------------------------------------------------------

    /// `FrameSeconds`.
    pub fn frame_seconds(&self) -> f64 {
        let fps = self.clip.media.frame_rate_fps();
        if fps > 0.0 { 1.0 / fps } else { 0.04 }
    }

    /// `LastFrameTime` in seconds: the maximum of the timeline.
    pub fn timeline_maximum(&self) -> f64 {
        let media = &self.clip.media;
        if media.duration <= TimeSpan::ZERO {
            return 0.0;
        }
        (media.duration.total_seconds() - self.frame_seconds()).max(0.0)
    }

    /// A seek shows the first frame at or after the requested time.
    pub fn frame_at_or_after(&self, seconds: f64) -> i64 {
        (seconds / self.frame_seconds() - 1e-8).ceil() as i64
    }

    pub fn preview_time(&self) -> TimeSpan {
        seek_time(self.timeline)
    }

    /// `StepFrame`.
    pub fn step_frame(&mut self, direction: i64) {
        let frame = self.frame_at_or_after(self.timeline) + direction;
        self.timeline = (frame as f64 * self.frame_seconds()).clamp(0.0, self.timeline_maximum());
    }

    /// `UpdateFrameClock`: the elapsed time and, when the clip has one, the source timecode.
    pub fn frame_clock(&self) -> (String, Option<String>) {
        let elapsed = self.preview_time();
        let media = &self.clip.media;
        let timecode = media.start_timecode.and_then(|start| {
            let video_time = (elapsed.total_seconds() - media.video_start_time.total_seconds()).max(0.0);
            start.advanced_by(self.frame_at_or_after(video_time), media.frame_rate)
        });
        (format_trim_clock(elapsed.total_seconds()), timecode.map(|label| format!("TC {label}")))
    }

    /// `MarkIn`: sets the trim start to the current frame; the error is a status line.
    pub fn mark_in(&mut self) -> Result<(), String> {
        if read_playback_marker(&self.trim_end).is_some_and(|end| seek_time(self.timeline).total_seconds() >= end) {
            return Err("Choose an in point before the out point.".to_owned());
        }
        self.trim_start = format_trim_seconds(self.timeline);
        Ok(())
    }

    /// `MarkOut`.
    pub fn mark_out(&mut self) -> Result<(), String> {
        let mut end = self.timeline + self.frame_seconds();
        if self.clip.media.duration > TimeSpan::ZERO {
            end = end.min(self.clip.media.duration.total_seconds());
        }
        if read_playback_marker(&self.trim_start).is_some_and(|start| seek_time(end).total_seconds() <= start) {
            return Err("Choose an out point at or after the in-point frame.".to_owned());
        }
        self.trim_end = format_trim_seconds(end);
        Ok(())
    }

    pub fn has_trim(&self) -> bool {
        !self.trim_start.trim().is_empty() || !self.trim_end.trim().is_empty()
    }

    /// `UpdateTrimSummary`: (line under the timeline, line beside "Start export"); `None` for
    /// a photo or a clip of unknown length.
    pub fn trim_summary(&self) -> Option<(String, String)> {
        let video = &self.clip.media;
        if video.is_still_image || video.duration <= TimeSpan::ZERO {
            return None;
        }
        let (has_start, has_end) = (!self.trim_start.trim().is_empty(), !self.trim_end.trim().is_empty());
        let clip_seconds = video.duration.total_seconds();
        let start = if has_start { read_playback_marker(&self.trim_start) } else { Some(0.0) };
        let end = if has_end { read_playback_marker(&self.trim_end) } else { Some(clip_seconds) };
        let (first, last) = match (start, end) {
            (Some(first), Some(last)) if first < last.min(clip_seconds) && last < MAX_TIME_SPAN_SECONDS => (first, last.min(clip_seconds)),
            _ => {
                return Some((
                    "Invalid trim range. Check the start and end in Export.".to_owned(),
                    "Check the trim start and end.".to_owned(),
                ))
            }
        };

        let clip_length = format_range_duration(clip_seconds);
        if !has_start && !has_end {
            return Some((format!("Full clip  ·  {}", format_trim_clock(last)), format!("Full clip · {clip_length}")));
        }

        let trim = TrimRange::new(
            has_start.then(|| TimeSpan::from_seconds(first)),
            has_end.then(|| TimeSpan::from_seconds(last)),
        );
        let frames = source_timecode_readout::selected_frames(video, &trim).ok().flatten();
        let selected = match frames {
            Some((_, 1)) => "1 frame".to_owned(),
            Some((_, count)) => format!("{} frames", format_count(count)),
            None => format_range_duration(last - first),
        };
        let mut summary = format!(
            "In {}  ·  Out {}  ·  Duration {}",
            format_trim_clock(first),
            format_trim_clock(last),
            format_trim_clock(last - first)
        );
        if let Some((first_label, last_label)) = source_timecode_readout::selection(video, frames) {
            summary.push_str(&format!("\nSource frames {first_label} – {last_label}"));
        }
        Some((summary, format!("Selected {selected} of {clip_length}")))
    }

    /// The trim markers as fractions of the clip (`UpdateTrimTrack`); `None` hides the track.
    pub fn trim_track(&self) -> Option<(Option<f64>, Option<f64>)> {
        let duration = self.clip.media.duration.total_seconds();
        let start = read_playback_marker(&self.trim_start);
        let end = read_playback_marker(&self.trim_end);
        if duration <= 0.0 || (start.is_none() && end.is_none()) {
            return None;
        }
        Some((start.map(|start| (start / duration).clamp(0.0, 1.0)), end.map(|end| (end / duration).clamp(0.0, 1.0))))
    }

    /// `GetPlaybackBounds`: (first position, last frame position, end) in seconds.
    pub fn playback_bounds(&self) -> (f64, f64, f64) {
        let maximum = self.timeline_maximum();
        let frame_seconds = self.frame_seconds();
        let first = read_playback_marker(&self.trim_start).unwrap_or(0.0).max(0.0);
        let mut last = maximum;
        let duration = self.clip.media.duration.total_seconds();
        let clip_end = if duration > 0.0 { duration } else { last + frame_seconds };
        let mut end = clip_end;
        if let Some(marker) = read_playback_marker(&self.trim_end).filter(|marker| *marker > first && *marker < clip_end) {
            end = marker;
            let frame = (end / frame_seconds - 1e-8).ceil() - 1.0;
            last = last.min(frame * frame_seconds);
        }
        // A partially entered or invalid trim should never trap the viewer.
        if first <= last { (first, last, end) } else { (0.0, maximum, clip_end) }
    }

    // ---- preview size --------------------------------------------------------------------

    fn uses_video_theater_preview(&self, show_source: bool, export: &ExportPanelState) -> bool {
        !show_source
            && !self.clip.media.is_still_image
            && export.video_layout.is_theater()
            && self.defaults.as_ref().is_some_and(|settings| settings.is_single_fisheye || settings.lens_model.is_some())
    }

    /// `UsesVideoTheaterPreview`.
    pub fn video_theater_preview(&self, view: &PreviewView, export: &ExportPanelState) -> bool {
        self.uses_video_theater_preview(view.show_source, export)
    }

    /// `NativePreviewSource`: whether Full/Half/Quarter are offered.
    pub fn native_preview_available(&self, show_source: bool, export: &ExportPanelState) -> bool {
        let media = &self.clip.media;
        let Some(recorded_lens) = self.clip.camera_attitude_source().filter(|lens| lens.source == CalibrationSource::ClipMetadata) else {
            return false;
        };
        if media.is_still_image || !media.has_standard_r5c_mp4_dimensions() || !media.is_r5c_dual_fisheye(Some(recorded_lens)) {
            return false;
        }
        let projection_lens = self.defaults.as_ref().and_then(|defaults| defaults.lens_model.as_ref());
        if show_source {
            return media.is_r5c_dual_fisheye_mp4(Some(recorded_lens))
                || (self.clip.is_cinema_raw && NativeFisheyePreview::supports_raw(media, projection_lens));
        }
        self.defaults.as_ref().is_some_and(|defaults| !defaults.is_single_fisheye)
            && projection_lens.is_some_and(|lens| media.is_r5c_dual_fisheye(Some(lens)))
            && self.projection == ProjectionMode::Precise
            && !self.uses_video_theater_preview(false, export)
    }

    /// Spherical output and its eye layout. The projected preview always carries the front hemisphere.
    pub fn spherical_layout(&self, view: &PreviewView, export: &ExportPanelState) -> Option<(bool, bool)> {
        if view.show_source || view.picking_raw_white {
            return None;
        }
        let (stereo, extended) = if self.clip.media.is_still_image {
            match export.still_format {
                StillFormat::Stereo180 => (true, false),
                StillFormat::Extended360 => (true, true),
                StillFormat::Mono180 => (false, false),
                StillFormat::MonoExtended360 => (false, true),
                StillFormat::Theater | StillFormat::MonoTheater => return None,
            }
        } else {
            match export.video_layout {
                VideoOutputLayout::Stereo180 => (true, false),
                VideoOutputLayout::Stereo360 => (true, true),
                VideoOutputLayout::Mono180 => (false, false),
                VideoOutputLayout::Mono360 => (false, true),
                VideoOutputLayout::StereoTheater | VideoOutputLayout::MonoTheater => return None,
            }
        };
        Some((stereo && !self.defaults.as_ref()?.is_single_fisheye, extended))
    }

    fn headset_preview_width(&self, view: &PreviewView, export: &ExportPanelState) -> Option<i32> {
        view.headset_width.filter(|_| matches!(self.spherical_layout(view, export), Some((true, _))))
    }

    pub fn fast_headset_playback(&self, view: &PreviewView, export: &ExportPanelState) -> bool {
        !self.clip.is_cinema_raw && self.projection == ProjectionMode::Fast && self.headset_preview_width(view, export).is_some()
    }

    /// `NativePreviewWidth`.
    pub fn native_preview_width(&self, view: &PreviewView, export: &ExportPanelState) -> Option<i32> {
        let divisor = view.width.native_divisor();
        if divisor == 0 || self.headset_preview_width(view, export).is_some() || view.picking_raw_white
            || !self.native_preview_available(view.show_source, export) {
            return None;
        }
        let aligned_source_width = self.clip.media.width / 256 * 256;
        Some((aligned_source_width / divisor).max(1024))
    }

    /// `PreviewWidth`.
    pub fn preview_width(&self, view: &PreviewView, export: &ExportPanelState) -> i32 {
        self.headset_preview_width(view, export).or_else(|| self.native_preview_width(view, export)).unwrap_or(match view.width {
            PreviewWidthChoice::Px640 => 640,
            PreviewWidthChoice::Px1600 => 1600,
            PreviewWidthChoice::Raw2048 => 2048,
            _ => 1000,
        })
    }

    /// `UseNativeFisheyePreview`.
    pub fn use_native_fisheye_preview(&self, view: &PreviewView, export: &ExportPanelState) -> bool {
        view.show_source && self.native_preview_width(view, export).is_some()
    }

    // ---- settings ------------------------------------------------------------------------

    /// `RawDevelopmentPanel.ReadSettings` for a CRM clip: an export always develops in full quality.
    pub fn read_raw_development(&self, for_export: bool) -> Result<Option<RawDevelopmentSettings>, String> {
        if !self.clip.is_cinema_raw {
            return Ok(None);
        }
        if let Some(message) = &self.raw_development_error {
            return Err(message.clone());
        }
        Ok(self.raw_development.clone().map(|raw| RawDevelopmentSettings { quick_development: raw.quick_development && !for_export, ..raw }))
    }

    /// `ReadSettings`.
    pub fn read_settings(
        &self,
        for_export: bool,
        colour: &ColourModel,
        export: &ExportPanelState,
        view: &PreviewView,
    ) -> Result<ConversionSettings, String> {
        let defaults = self.defaults.as_ref().ok_or("Open a clip first.")?;
        let media = &self.clip.media;
        let is_video = !media.is_still_image;
        let color = colour.read(for_export, Some(&self.clip))?;
        let precise_video_export = !defaults.is_single_fisheye
            && for_export
            && is_video
            && (export.video_layout.is_theater()
                || export.is_neural_upscale_selected()
                || export.codec == doublefish_core::api::VideoCodec::DpxSequence);
        let projection = if precise_video_export { ProjectionMode::Precise } else { self.projection };
        let use_circle_size = projection == ProjectionMode::Fast;

        let mut settings = defaults.clone();
        settings.left_eye = self.left_eye.read_calibration(&defaults.left_eye, use_circle_size)?;
        settings.right_eye = self.right_eye.read_calibration(&defaults.right_eye, use_circle_size)?;
        settings.projection = projection;
        settings.lens_mask = self.lens_mask;
        settings.swap_eyes = self.swap_eyes;
        settings.output_eye_size_pixels = if for_export {
            export.read_eye_size()?
        } else {
            self.headset_preview_width(view, export).or_else(|| self.native_preview_width(view, export))
                .map_or(defaults.output_eye_size_pixels, |width| width / 2)
        };
        settings.color = color;
        if self.stereo_output(export) && (for_export || !(view.show_source || view.picking_raw_white || view.bypass_eye_match)) {
            settings.eye_match = self.eye_match;
        } else {
            settings.eye_match = None;
        }
        settings.raw_development = self.read_raw_development(for_export)?;
        if let (true, Some(message)) = (for_export, self.stabilization_pending) {
            return Err(message.to_owned());
        }
        settings.stabilization = self.stabilization.clone();
        settings.trim = if for_export && is_video {
            TrimRange::new(read_trim_time(&self.trim_start, "trim start")?, read_trim_time(&self.trim_end, "trim end")?)
        } else {
            TrimRange::WHOLE_CLIP
        };
        let settings = crate::corrections::apply_parallax(self, settings)?;

        let settings = settings.with_recorded_horizon(
            Some(media),
            &self.read_manual_horizon()?,
            self.auto_tilt,
            self.auto_roll,
            self.clip.camera_attitude_source(),
        );
        validate_problems(&settings.validate(Some(media)))?;
        Ok(settings)
    }
}

/// `TimeSpan.MaxValue.TotalSeconds`.
const MAX_TIME_SPAN_SECONDS: f64 = 922_337_203_685.477_5;

/// `ValidateProblems`: the errors of a validation, joined, as one message.
pub fn validate_problems(problems: &[doublefish_core::api::SettingsProblem]) -> Result<(), String> {
    let mut errors: Vec<&str> = Vec::new();
    for problem in problems.iter().filter(|problem| problem.is_error()) {
        if !errors.contains(&problem.message.as_str()) {
            errors.push(&problem.message);
        }
    }
    if errors.is_empty() { Ok(()) } else { Err(errors.join(" ")) }
}

/// `ReadExportWarnings`: fails on errors, returns the distinct warnings.
pub fn read_export_warnings(problems: &[doublefish_core::api::SettingsProblem]) -> Result<Vec<String>, String> {
    validate_problems(problems)?;
    let mut warnings: Vec<String> = Vec::new();
    for problem in problems.iter().filter(|problem| !problem.is_error()) {
        if !warnings.contains(&problem.message) {
            warnings.push(problem.message.clone());
        }
    }
    Ok(warnings)
}

/// FFmpeg arguments have microsecond precision. Rounding a frame time up could skip that frame
/// or include an extra frame at an exclusive trim end.
pub fn seek_time(seconds: f64) -> TimeSpan {
    TimeSpan::from_ticks((seconds * 1_000_000.0).floor() as i64 * 10)
}

pub fn format_trim_seconds(seconds: f64) -> String {
    format_decimals(seek_time(seconds).total_seconds(), 6)
}

/// `ReadPlaybackMarker`: a non-negative number, else nothing.
pub fn read_playback_marker(text: &str) -> Option<f64> {
    field_values::try_number(text).filter(|value| *value >= 0.0)
}

fn read_trim_time(text: &str, field_name: &str) -> Result<Option<TimeSpan>, String> {
    if text.trim().is_empty() {
        return Ok(None);
    }
    let seconds = field_values::number(text, field_name)?;
    if !(0.0..MAX_TIME_SPAN_SECONDS).contains(&seconds) {
        return Err(format!("Enter a non-negative time in seconds for {field_name}."));
    }
    Ok(Some(TimeSpan::from_seconds(seconds)))
}

/// `hh:mm:ss.fff` with hours that may pass 24.
pub fn format_trim_clock(seconds: f64) -> String {
    let milliseconds = TimeSpan::from_seconds(seconds).ticks() / 10_000;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        milliseconds / 3_600_000,
        milliseconds / 60_000 % 60,
        milliseconds / 1000 % 60,
        milliseconds % 1000
    )
}

fn format_range_duration(seconds: f64) -> String {
    if seconds < 60.0 { format!("{} s", format(seconds)) } else { format_trim_clock(seconds) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip::CalibrationChoice;
    use doublefish_core::api::{ClipCalibrationResult, Rational, RawDevelopmentCapabilities, Timecode};
    use doublefish_core::lenses::lens_presets;

    fn media() -> MediaInfo {
        MediaInfo {
            path: std::env::temp_dir().join("clip.mp4").to_string_lossy().into_owned(),
            width: 3840,
            height: 1920,
            video_codec: "h264".into(),
            pixel_format: "yuv420p".into(),
            bit_depth: 8,
            frame_rate: Rational::new(25, 1),
            duration: TimeSpan::from_seconds(10.0),
            reported_video_frame_count: Some(250),
            has_matching_video_frame_rates: true,
            start_timecode: Timecode::new(1, 0, 0, 0, false).ok(),
            ..MediaInfo::default()
        }
    }

    #[test]
    fn a_scale_left_from_quick_development_does_not_reach_full_quality() {
        use doublefish_core::api::RawDevelopmentSettings;
        let view = PreviewView { raw_scale: CinemaRawPreviewScale::Quarter, ..PreviewView::default() };
        let scale = |quick_development| {
            let raw_development = Some(RawDevelopmentSettings { quick_development, ..RawDevelopmentSettings::default() });
            view.processing_scale(&ConversionSettings { raw_development, ..ConversionSettings::default() })
        };
        assert_eq!(scale(true), CinemaRawPreviewScale::Quarter);
        assert_eq!(scale(false), CinemaRawPreviewScale::Full);
    }

    fn opened(media: MediaInfo) -> OpenedClip {
        let choices: Vec<CalibrationChoice> = lens_presets::all()
            .iter()
            .map(|preset| CalibrationChoice {
                saved_label: preset.name.clone(),
                preset_id: Some(preset.id.clone()),
                settings: ConversionSettings::create_default(&media, preset),
                keep_detected_radius: true,
            })
            .collect();
        let initial = choices.iter().position(|choice| choice.preset_id.as_deref() == Some(lens_presets::GENERIC_180_ID));
        OpenedClip {
            media,
            calibration: ClipCalibrationResult::default(),
            is_cinema_raw: false,
            raw_capabilities: RawDevelopmentCapabilities::default(),
            choices,
            initial_choice: initial,
            calibration_details: Vec::new(),
            has_camera_attitude: false,
            has_recorded_motion: false,
            source_video_issue: None,
            details: String::new(),
            metadata: Vec::new(),
        }
    }

    fn session() -> (ClipSession, ExportPanelState) {
        let clip = opened(media());
        let mut export = ExportPanelState::default();
        let size = export.capture_size_settings();
        export.set_clip(&clip.media, None);
        let session = ClipSession::new(clip, &mut export);
        export.complete_clip_format(&size);
        (session, export)
    }

    #[test]
    fn stepping_starts_immediately_and_scrubbing_coalesces_until_release() {
        let (session, export) = session();
        let mut state = crate::app::AppState::new(None, Default::default());
        state.session = Some(session);
        state.export = export;
        state.step_frame(1);
        assert_eq!(state.status, "Rendering preview…");
        assert!(state.preview_due_in().is_none());
        assert_eq!(state.session.as_ref().unwrap().timeline, 0.04);

        // The worker can finish, but its event remains queued until the UI processes it.
        state.status.clear();
        for seconds in [0.2, 0.4, 1.0] {
            state.session.as_mut().unwrap().timeline = seconds;
            state.timeline_moved();
            assert!(state.status.is_empty(), "the current render continues during a drag");
        }
        state.timeline_released();
        assert_eq!(state.status, "Rendering preview…");
        assert!(state.preview_due_in().is_none());
        assert_eq!(state.session.as_ref().unwrap().timeline, 1.0);
        state.stop_preview();
    }

    #[test]
    fn untouched_fields_give_back_the_calibration_defaults() {
        let (session, export) = session();
        let defaults = session.defaults.clone().unwrap();
        let settings = session.read_settings(false, &ColourModel::default(), &export, &PreviewView::default()).unwrap();
        assert_eq!(settings.left_eye, defaults.left_eye, "text of the default reads back exactly");
        assert_eq!(settings.right_eye, defaults.right_eye);
        assert_eq!(settings.projection, ProjectionMode::Fast);
        assert_eq!(settings.trim, TrimRange::WHOLE_CLIP);
        assert_eq!(settings.output_eye_size_pixels, defaults.output_eye_size_pixels);
        assert_eq!(session.calibration_status().lines().last(), Some("Estimated from a lens preset. Check the selected lens before exporting."));
        assert!(session.advanced_open, "a preset needs lens setup");
    }

    #[test]
    fn edited_fields_reach_the_settings() {
        let (mut session, mut export) = session();
        session.left_eye.center_x = "1000.5".into();
        session.right_eye.yaw = "-1,25".into();
        session.swap_eyes = true;
        session.lens_mask = LensMaskMode::HardEdge;
        session.horizon[2].text = "3".into();
        session.trim_start = "1".into();
        session.trim_end = "2.5".into();
        export.size_option = 2048;
        let colour = ColourModel { choice: ColourChoice::BuiltIn(BuiltInColorTransform::Bt2020PqToRec709), ..ColourModel::default() };

        let preview = session.read_settings(false, &colour, &export, &PreviewView::default()).unwrap();
        assert_eq!(preview.left_eye.center_x_pixels, 1000.5);
        assert_eq!(preview.right_eye.yaw_degrees, -1.25);
        assert!(preview.swap_eyes);
        assert_eq!(preview.lens_mask, LensMaskMode::HardEdge);
        assert_eq!(preview.horizon.roll_degrees, 3.0);
        assert_eq!(preview.color, ColorTransform::from_built_in(BuiltInColorTransform::Bt2020PqToRec709));
        assert_eq!(preview.trim, TrimRange::WHOLE_CLIP, "the preview ignores the trim");

        let exported = session.read_settings(true, &colour, &export, &PreviewView::default()).unwrap();
        assert_eq!(exported.output_eye_size_pixels, 2048);
        assert_eq!(exported.trim, TrimRange::new(Some(TimeSpan::from_seconds(1.0)), Some(TimeSpan::from_seconds(2.5))));

        let no_export_colour = ColourModel { apply_to_export: false, ..colour };
        assert_eq!(session.read_settings(true, &no_export_colour, &export, &PreviewView::default()).unwrap().color, ColorTransform::none());
    }

    #[test]
    fn bad_fields_name_themselves() {
        let (mut session, export) = session();
        session.left_eye.radius = "wide".into();
        assert_eq!(
            session.read_settings(false, &ColourModel::default(), &export, &PreviewView::default()).unwrap_err(),
            "Enter a number for Left source circle radius."
        );
        session.left_eye.radius = format(session.defaults.as_ref().unwrap().left_eye.radius_pixels);
        session.horizon[0].text = "x".into();
        assert_eq!(
            session.read_settings(false, &ColourModel::default(), &export, &PreviewView::default()).unwrap_err(),
            "Enter a number for horizon pan °."
        );
        session.horizon[0].reset();
        session.trim_end = "-4".into();
        assert_eq!(
            session.read_settings(true, &ColourModel::default(), &export, &PreviewView::default()).unwrap_err(),
            "Enter a non-negative time in seconds for trim end."
        );
        let lut = ColourModel { choice: ColourChoice::CustomCubeLut, ..ColourModel::default() };
        assert_eq!(lut.read(false, None).unwrap_err(), "Choose a .cube LUT file.");
        assert_eq!(lut.export_summary(Some(&session.clip), None), "Export colour · Choose a .cube LUT file");
    }

    #[test]
    fn choosing_another_preset_reloads_the_fields_and_confirms_it() {
        let (mut session, mut export) = session();
        session.left_eye.center_x = "1".into();
        let other = session
            .clip
            .choices
            .iter()
            .position(|choice| choice.preset_id.as_deref() == Some(lens_presets::GENERIC_200_ID))
            .unwrap();
        session.select_choice(other, &mut export);
        let defaults = session.defaults.clone().unwrap();
        assert_eq!(session.left_eye.center_x, format(defaults.left_eye.center_x_pixels));
        assert_eq!(session.left_eye.fov, "200");
        assert!(session.estimated_calibration_confirmed);
        assert_eq!(session.calibration_status().lines().last(), Some("Using the selected lens preset."));
        let (enabled, tooltip) = session.projection_picker(&export);
        assert!(!enabled);
        assert_eq!(tooltip, "Precise projection needs a factory lens model.");
    }

    #[test]
    fn angle_field_follows_text_and_slider() {
        let mut angle = AngleField::new("Roll °");
        angle.set_angle(12.3456, true);
        assert_eq!((angle.text.as_str(), angle.read()), ("12.346", Ok(12.3456)));
        angle.slider = -7.5;
        angle.slider_changed();
        assert_eq!(angle.read(), Ok(-7.5));
        angle.text = "270".into();
        angle.text_changed();
        assert_eq!((angle.slider, angle.read()), (20.0, Ok(270.0)));
        angle.reset();
        assert_eq!(angle.read(), Ok(12.3456));
    }

    #[test]
    fn colour_keys_match_the_preferences_of_the_csharp_app() {
        assert_eq!(ColourChoice::Source.key(), "None");
        assert_eq!(ColourChoice::RecordedDisplayAssist.key(), "RecordedDisplayAssist");
        assert_eq!(ColourChoice::BuiltIn(BuiltInColorTransform::Bt2020HlgToRec709).key(), "Bt2020HlgToRec709");
        let model = ColourModel::from_preferences(Some("CanonLog3CinemaGamutViewAssist"), None, Some(false), None);
        assert_eq!(model.choice.label(), "C-Log 3 / Cinema Gamut display assist");
        assert!(!model.apply_to_preview && model.apply_to_export);
        // A custom LUT whose file is gone falls back to source colour.
        assert_eq!(ColourModel::from_preferences(Some("CustomCubeLut"), Some("Z:\\gone.cube"), None, None).choice, ColourChoice::Source);
    }

    #[test]
    fn frame_stepping_and_clock() {
        let (mut session, _) = session();
        assert_eq!(session.frame_seconds(), 0.04);
        assert_eq!(session.timeline_maximum(), 9.96);
        session.step_frame(1);
        session.step_frame(1);
        assert_eq!(session.frame_at_or_after(session.timeline), 2);
        assert_eq!(session.frame_clock(), ("00:00:00.080".to_owned(), Some("TC 01:00:00:02".to_owned())));
        session.step_frame(-5);
        assert_eq!(session.timeline, 0.0);
        session.timeline = 9.96;
        session.step_frame(1);
        assert_eq!(session.timeline, 9.96);
    }

    #[test]
    fn marks_and_trim_texts() {
        let (mut session, _) = session();
        assert_eq!(session.trim_summary(), Some(("Full clip  ·  00:00:10.000".to_owned(), "Full clip · 10 s".to_owned())));
        assert_eq!(session.trim_track(), None);

        session.timeline = 2.0;
        session.mark_in().unwrap();
        assert_eq!(session.trim_start, "2");
        session.timeline = 1.0;
        assert_eq!(session.mark_out().unwrap_err(), "Choose an out point at or after the in-point frame.");
        session.timeline = 3.96;
        session.mark_out().unwrap();
        assert_eq!(session.trim_end, "4");
        session.timeline = 5.0;
        assert_eq!(session.mark_in().unwrap_err(), "Choose an in point before the out point.");

        let (summary, range) = session.trim_summary().unwrap();
        assert_eq!(range, "Selected 50 frames of 10 s");
        assert_eq!(
            summary,
            "In 00:00:02.000  ·  Out 00:00:04.000  ·  Duration 00:00:02.000\nSource frames 01:00:02:00 – 01:00:03:24"
        );
        assert_eq!(session.trim_track(), Some((Some(0.2), Some(0.4))));
        assert_eq!(session.playback_bounds(), (2.0, 3.96, 4.0));

        session.trim_end = "1".into();
        assert_eq!(session.trim_summary().unwrap().1, "Check the trim start and end.");
        assert_eq!(session.playback_bounds(), (2.0, 9.96, 10.0), "an out point before the in point is ignored");
        session.trim_start = "abc".into();
        assert_eq!(session.playback_bounds().0, 0.0);
    }

    #[test]
    fn trim_seconds_are_floored_to_microseconds() {
        assert_eq!(seek_time(1.000_000_9).ticks(), 10_000_000);
        assert_eq!(format_trim_seconds(1.0 / 3.0), "0.333333");
        assert_eq!(format_trim_seconds(2.0), "2");
        assert_eq!(format_trim_clock(3723.4567), "01:02:03.456");
        assert_eq!(format_range_duration(59.5), "59.5 s");
        assert_eq!(format_range_duration(61.0), "00:01:01.000");
    }

    #[test]
    fn watching_a_headset_changes_render_size_only_for_the_projected_stereo_preview() {
        let (session, mut export) = session();
        let colour = ColourModel::from_preferences(None, None, None, None);
        let mut view = PreviewView { headset_width: Some(3840), ..Default::default() };
        assert_eq!(session.preview_width(&view, &export), 3840);
        assert_eq!(session.read_settings(false, &colour, &export, &view).unwrap().output_eye_size_pixels, 1920);
        let export_width = session.read_settings(true, &colour, &export, &view).unwrap().output_eye_size_pixels;
        view.show_source = true;
        assert_eq!(session.preview_width(&view, &export), 1000);
        view.show_source = false;
        export.video_layout = VideoOutputLayout::Mono180;
        assert_eq!(session.preview_width(&view, &export), 1000);
        export.video_layout = VideoOutputLayout::Stereo180;
        view.headset_width = None;
        assert_eq!(session.preview_width(&view, &export), 1000);
        assert_eq!(session.read_settings(true, &colour, &export, &view).unwrap().output_eye_size_pixels, export_width);
    }

    #[test]
    fn preview_width_follows_the_picker() {
        let (session, export) = session();
        let mut view = PreviewView::default();
        assert_eq!(session.preview_width(&view, &export), 1000);
        view.width = PreviewWidthChoice::Px640;
        assert_eq!(session.preview_width(&view, &export), 640);
        view.width = PreviewWidthChoice::Full;
        assert_eq!(session.native_preview_width(&view, &export), None, "native sizes need a calibrated R5 C clip");
        assert_eq!(session.preview_width(&view, &export), 1000);
    }
}
