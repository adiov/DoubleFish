//! Port of the state and rules of `src/DoubleFish.App/ExportPanel.xaml.cs` and
//! `ExportPanel.VideoPreferences.cs`. The widgets are in `ui::export_tab`; this file holds what
//! the pickers contain, how one choice changes the others, and how the fields become an
//! `EncoderOptions`, an output path and the summaries.

use doublefish_core::api::{
    AudioMode, ConversionSettings, EncoderOptions, EncoderSpeed, ExportRequest, MediaInfo, RateControlMode, Rational,
    TheaterCrop, TheaterDisplayMode, VideoCodec, VideoOutputLayout,
};
use doublefish_core::ffmpeg::still_image_exporter::{StillImageExportRequest, StillImageLayout};
use doublefish_core::ffmpeg::{media_probe, preview_renderer};

use crate::clip::{file_name, parent_folder};
use crate::field_values;
use crate::preferences::{ExportSizeSelection, R5CVideoExportPreferences, VideoExportFormat};

pub const RECOMMENDED_SIZE: i32 = 0;
pub const CUSTOM_SIZE: i32 = -1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StillFormat {
    Stereo180,
    Extended360,
    Mono180,
    MonoExtended360,
    Theater,
    MonoTheater,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoPreset {
    HeadsetPlayback,
    Editing,
    Custom,
}

pub const CODECS: [(&str, VideoCodec); 5] = [
    ("H.265 / HEVC", VideoCodec::H265),
    ("H.264 / AVC", VideoCodec::H264),
    ("H.265 / NVIDIA", VideoCodec::H265Nvenc),
    ("ProRes 422 HQ", VideoCodec::ProRes422HQ),
    ("DPX image sequence", VideoCodec::DpxSequence),
];
pub const MOVIE_DEPTHS: [(&str, i32); 3] = [("Automatic", 0), ("8-bit", 8), ("10-bit", 10)];
pub const DPX_DEPTHS: [(&str, i32); 2] = [("16-bit", 16), ("10-bit", 10)];
pub const MOVIE_AUDIO: [(&str, Option<AudioMode>); 4] = [
    ("Automatic", None),
    ("Copy source", Some(AudioMode::Copy)),
    ("Encode AAC", Some(AudioMode::Aac)),
    ("Mute", Some(AudioMode::None)),
];
pub const DPX_AUDIO: [(&str, Option<AudioMode>); 2] =
    [("Separate WAV tracks", Some(AudioMode::Copy)), ("Mute", Some(AudioMode::None))];
pub const CONTAINERS: [(&str, &str); 2] = [("MP4", ".mp4"), ("MOV", ".mov")];
pub const VIDEO_LAYOUTS: [(&str, VideoOutputLayout); 6] = [
    ("3D 180°", VideoOutputLayout::Stereo180),
    ("Extend to 3D 360°", VideoOutputLayout::Stereo360),
    ("2D 180°", VideoOutputLayout::Mono180),
    ("Extend to 2D 360°", VideoOutputLayout::Mono360),
    ("3D Theater", VideoOutputLayout::StereoTheater),
    ("2D Theater", VideoOutputLayout::MonoTheater),
];
pub const VIDEO_THEATER_CROPS: [(&str, TheaterCrop); 7] = [
    ("16:9", TheaterCrop::Wide),
    ("8:9", TheaterCrop::Tall),
    ("1:1", TheaterCrop::Square),
    ("4:3", TheaterCrop::Standard),
    ("9:16", TheaterCrop::Portrait),
    ("3:4", TheaterCrop::PortraitClassic),
    ("Uncropped", TheaterCrop::Uncropped),
];
pub const THEATER_MODES: [(&str, TheaterDisplayMode); 2] =
    [("Mode 1 · Square pixels", TheaterDisplayMode::Mode1), ("Mode 2 · 16:9 display", TheaterDisplayMode::Mode2)];
pub const SPEEDS: [(&str, EncoderSpeed); 3] =
    [("Balanced", EncoderSpeed::Balanced), ("Fast", EncoderSpeed::Fast), ("Slow", EncoderSpeed::Slow)];
pub const RATES: [(&str, RateControlMode); 2] =
    [("Constant quality", RateControlMode::ConstantQuality), ("Target bitrate", RateControlMode::TargetBitrate)];
pub const VIDEO_PRESETS: [(&str, VideoPreset); 3] =
    [("Headset playback", VideoPreset::HeadsetPlayback), ("Editing", VideoPreset::Editing), ("Custom", VideoPreset::Custom)];
pub const STILL_THEATER_CROPS: [(&str, StillImageLayout); 3] = [
    ("16:9", StillImageLayout::Theater16x9),
    ("8:9", StillImageLayout::Theater8x9),
    ("Uncropped", StillImageLayout::TheaterUncropped),
];
const STILL_LAYOUTS: [(&str, StillFormat); 5] = [
    ("3D 180°", StillFormat::Stereo180),
    ("Extend to 3D 360°", StillFormat::Extended360),
    ("2D 180°", StillFormat::Mono180),
    ("Extend to 2D 360°", StillFormat::MonoExtended360),
    ("3D Theater", StillFormat::Theater),
];
const STANDARD_VIDEO_EYE_SIZES: [i32; 4] = [2048, 2880, 3072, 4096];
const STILL_EYE_SIZES: [i32; 6] = [8192, 6144, 4096, 3072, 2880, 2048];

pub fn codec_name(codec: VideoCodec) -> &'static str {
    match codec {
        VideoCodec::H264 => "H264",
        VideoCodec::H265 => "H265",
        VideoCodec::H265Nvenc => "H265Nvenc",
        VideoCodec::ProRes422HQ => "ProRes422HQ",
        VideoCodec::DpxSequence => "DpxSequence",
    }
}

fn codec_from_number(number: i32) -> Option<VideoCodec> {
    CODECS.iter().map(|(_, codec)| *codec).find(|codec| *codec as i32 == number)
}

pub fn label_of<T: PartialEq + Copy>(options: &[(&'static str, T)], value: T) -> &'static str {
    options.iter().find(|(_, option)| *option == value).map_or("", |(label, _)| *label)
}

fn is_hevc(codec: VideoCodec) -> bool {
    matches!(codec, VideoCodec::H265 | VideoCodec::H265Nvenc)
}

/// `ExportLayoutSelection`.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportLayoutSelection {
    pub video_layout: Option<VideoOutputLayout>,
    pub video_crop: TheaterCrop,
    pub still_layout: Option<StillImageLayout>,
    pub extend_still_to_360: bool,
    pub still_mono_crop: TheaterCrop,
    pub theater_mode: TheaterDisplayMode,
}

#[derive(Clone, Debug, PartialEq)]
struct EncodingSelection {
    codec: VideoCodec,
    container: &'static str,
    layout: VideoOutputLayout,
    size: i32,
    custom_size: String,
    depth: i32,
    hevc444: bool,
    speed: EncoderSpeed,
    rate_control: RateControlMode,
    quality: String,
    video_bitrate: String,
    audio: Option<AudioMode>,
    audio_bitrate: String,
    write_metadata: bool,
}

/// What a change in the panel asks of the rest of the window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PanelEffects {
    /// `VideoProjectionChanged`: the projected video preview shows another layout or crop.
    pub video_projection_changed: bool,
    /// `StillProjectionChanged`.
    pub still_projection_changed: bool,
    /// `EditingPresetChanged`.
    pub editing_preset_changed: bool,
}

#[derive(Clone, Debug)]
pub struct ExportPanelState {
    media: Option<MediaInfo>,
    r5c_dual_fisheye: bool,
    single_fisheye: bool,
    has_lens_model: bool,
    recommended_eye_size: i32,
    automatic_output_folder: Option<String>,
    before_editing_preset: Option<EncodingSelection>,
    dpx_options: bool,
    r5c_video_preferences: R5CVideoExportPreferences,
    active_r5c_format: Option<VideoOutputLayout>,
    general_video_format: Option<VideoExportFormat>,
    opening_clip: bool,
    pub preferred_codec: VideoCodec,
    pub editing_preset_notice: bool,

    pub codec: VideoCodec,
    pub container: &'static str,
    pub video_layout: VideoOutputLayout,
    pub video_crop: TheaterCrop,
    pub theater_mode: TheaterDisplayMode,
    pub still_format: StillFormat,
    pub still_theater_crop: StillImageLayout,
    pub still_mono_crop: TheaterCrop,
    pub size_option: i32,
    pub custom_eye_size: String,
    pub still_quality: i32,
    pub output_name: String,
    pub output_folder: String,
    pub depth: i32,
    pub hevc444: bool,
    pub speed: EncoderSpeed,
    pub rate_control: RateControlMode,
    pub quality_text: String,
    pub bitrate_text: String,
    pub audio: Option<AudioMode>,
    pub audio_bitrate_text: String,
    pub write_metadata: bool,
    pub use_neural_upscale: bool,
    pub neural_shader_path: String,
    pub preset: VideoPreset,
    pub encoding_expanded: bool,
}

impl Default for ExportPanelState {
    fn default() -> Self {
        let defaults = EncoderOptions::default();
        ExportPanelState {
            media: None,
            r5c_dual_fisheye: false,
            single_fisheye: false,
            has_lens_model: false,
            recommended_eye_size: 0,
            automatic_output_folder: None,
            before_editing_preset: None,
            dpx_options: false,
            r5c_video_preferences: R5CVideoExportPreferences::default(),
            active_r5c_format: None,
            general_video_format: None,
            opening_clip: false,
            preferred_codec: VideoCodec::H265,
            editing_preset_notice: false,
            codec: VideoCodec::H265,
            container: ".mp4",
            video_layout: VideoOutputLayout::Stereo180,
            video_crop: TheaterCrop::Wide,
            theater_mode: TheaterDisplayMode::Mode1,
            still_format: StillFormat::Stereo180,
            still_theater_crop: StillImageLayout::Theater16x9,
            still_mono_crop: TheaterCrop::Wide,
            size_option: RECOMMENDED_SIZE,
            custom_eye_size: String::new(),
            still_quality: 10,
            output_name: String::new(),
            output_folder: String::new(),
            depth: 0,
            hevc444: false,
            speed: EncoderSpeed::Balanced,
            rate_control: RateControlMode::ConstantQuality,
            quality_text: defaults.quality.to_string(),
            bitrate_text: defaults.video_bitrate_kbps.to_string(),
            audio: None,
            audio_bitrate_text: defaults.audio_bitrate_kbps.to_string(),
            write_metadata: true,
            use_neural_upscale: false,
            neural_shader_path: String::new(),
            preset: VideoPreset::HeadsetPlayback,
            encoding_expanded: false,
        }
    }
}

impl ExportPanelState {
    pub fn media(&self) -> Option<&MediaInfo> {
        self.media.as_ref()
    }

    pub fn is_still_image(&self) -> bool {
        self.media.as_ref().is_some_and(|media| media.is_still_image)
    }

    pub fn is_editing_preset_active(&self) -> bool {
        self.before_editing_preset.is_some()
    }

    pub fn selected_theater_mode(&self) -> TheaterDisplayMode {
        if self.video_layout == VideoOutputLayout::StereoTheater && self.codec != VideoCodec::DpxSequence {
            self.theater_mode
        } else {
            TheaterDisplayMode::Mode1
        }
    }

    fn extend_still_to_360(&self) -> bool {
        matches!(self.still_format, StillFormat::Extended360 | StillFormat::MonoExtended360)
    }

    fn monoscopic_still(&self) -> bool {
        matches!(self.still_format, StillFormat::Mono180 | StillFormat::MonoExtended360 | StillFormat::MonoTheater)
    }

    /// `PreviewLayout`.
    pub fn preview_layout(&self) -> StillImageLayout {
        if !self.is_still_image() {
            return StillImageLayout::Stereo180;
        }
        match self.still_format {
            StillFormat::Theater => self.still_theater_crop,
            StillFormat::MonoTheater => StillImageLayout::MonoTheater,
            _ => StillImageLayout::Stereo180,
        }
    }

    fn still_output_layout(&self) -> StillImageLayout {
        if matches!(self.still_format, StillFormat::Mono180 | StillFormat::MonoExtended360) {
            StillImageLayout::Mono180
        } else {
            self.preview_layout()
        }
    }

    pub fn neural_upscale_offered(&self) -> bool {
        let Ok(pixels) = self.read_eye_size() else { return false };
        !self.is_still_image()
            && self.codec != VideoCodec::DpxSequence
            && self.media.as_ref().is_some_and(|source| ExportRequest::supports_neural_upscale(source, self.video_layout, pixels))
    }

    pub fn is_neural_upscale_selected(&self) -> bool {
        self.use_neural_upscale && self.neural_upscale_offered()
    }

    pub fn selected_neural_shader_path(&self) -> Option<String> {
        let path = self.neural_shader_path.trim();
        (self.is_neural_upscale_selected() && !path.is_empty()).then(|| path.to_owned())
    }

    pub fn supports_editing_preset(&self) -> bool {
        self.media.as_ref().is_some_and(supports_editing_preset)
    }

    // ---- picker contents ---------------------------------------------------------------

    pub fn video_layout_options(&self) -> Vec<(&'static str, VideoOutputLayout)> {
        VIDEO_LAYOUTS
            .iter()
            .copied()
            .filter(|(_, layout)| {
                !self.single_fisheye
                    || matches!(layout, VideoOutputLayout::Mono180 | VideoOutputLayout::Mono360 | VideoOutputLayout::MonoTheater)
            })
            .collect()
    }

    pub fn still_layout_options(&self) -> Vec<(&'static str, StillFormat)> {
        if self.single_fisheye {
            vec![STILL_LAYOUTS[2], STILL_LAYOUTS[3], ("2D Theater", StillFormat::MonoTheater)]
        } else if self.has_lens_model {
            STILL_LAYOUTS.to_vec()
        } else {
            STILL_LAYOUTS[..4].to_vec()
        }
    }

    pub fn depth_options(&self) -> &'static [(&'static str, i32)] {
        if self.codec == VideoCodec::DpxSequence { &DPX_DEPTHS } else { &MOVIE_DEPTHS }
    }

    pub fn audio_options(&self) -> &'static [(&'static str, Option<AudioMode>)] {
        if self.codec == VideoCodec::DpxSequence { &DPX_AUDIO } else { &MOVIE_AUDIO }
    }

    /// The entries of "Output resolution": label and eye size (or the two special values).
    pub fn size_options(&self) -> Vec<(String, i32)> {
        if !self.is_still_image() {
            return video_sizes(self.video_layout);
        }
        match self.still_format {
            StillFormat::Theater => vec![("3840 px wide".to_owned(), 1920), ("1920 px wide".to_owned(), 960)],
            StillFormat::MonoTheater => vec![("1920 px wide".to_owned(), 1920), ("3840 px wide".to_owned(), 3840)],
            _ => {
                let (mono, extended) = (self.monoscopic_still(), self.extend_still_to_360());
                let mut options = vec![("Automatic (match input resolution)".to_owned(), RECOMMENDED_SIZE)];
                options.extend(STILL_EYE_SIZES.iter().map(|&eye| {
                    let width = if mono && !extended { eye } else { eye * 2 };
                    let height = if extended && !mono { eye * 2 } else { eye };
                    (format!("{width} × {height}"), eye)
                }));
                options
            }
        }
    }

    /// Keeps the selected size when the new list has it, else selects the first entry.
    fn update_size_options(&mut self) {
        let options = self.size_options();
        if !options.iter().any(|(_, value)| *value == self.size_option) {
            self.size_option = options[0].1;
        }
    }

    // ---- clip --------------------------------------------------------------------------

    /// `SetPreferredCodec`.
    pub fn set_preferred_codec(&mut self, codec_name_text: Option<&str>) {
        self.preferred_codec = CODECS
            .iter()
            .map(|(_, codec)| *codec)
            .find(|codec| Some(codec_name(*codec)) == codec_name_text)
            .unwrap_or(VideoCodec::H265);
        if self.before_editing_preset.is_none() {
            self.set_codec(self.preferred_codec, false);
        }
    }

    pub fn set_r5c_video_export_preferences(&mut self, preferences: Option<R5CVideoExportPreferences>) {
        self.r5c_video_preferences = preferences.unwrap_or_default();
    }

    pub fn capture_r5c_video_export_preferences(&mut self) -> Option<R5CVideoExportPreferences> {
        self.remember_r5c_video_format(None);
        let preferences = &self.r5c_video_preferences;
        (preferences.stereo_vr.is_some() || preferences.stereo_theater.is_some()).then(|| preferences.clone())
    }

    /// `SetClip`.
    pub fn set_clip(&mut self, media: &MediaInfo, preferred_output_folder: Option<&str>) {
        self.remember_r5c_video_format(None);
        self.opening_clip = true;
        let was_still_image = self.is_still_image();
        let restored_preset = !supports_editing_preset(media) && self.before_editing_preset.is_some();
        if restored_preset {
            self.undo_editing_preset();
        }

        self.media = Some(media.clone());
        self.r5c_dual_fisheye = false;
        self.editing_preset_notice = restored_preset;
        if !media.is_still_image && self.active_r5c_format.is_none() && self.before_editing_preset.is_none() {
            self.set_codec(self.preferred_codec, false);
        }

        let clip_folder = parent_folder(&media.path).unwrap_or_default();
        let current_folder = self.output_folder.trim().to_owned();
        if current_folder.is_empty() || Some(&current_folder) == self.automatic_output_folder.as_ref() {
            let folder = preferred_output_folder
                .filter(|folder| std::path::Path::new(folder).is_dir())
                .map_or(clip_folder, str::to_owned);
            self.automatic_output_folder = Some(folder.clone());
            self.output_folder = folder;
        }

        self.output_name = self.default_output_name(media, self.output_folder.trim(), None);
        self.update_size_options();
        if was_still_image != media.is_still_image {
            self.size_option = self.size_options()[0].1;
        }
    }

    /// `SetSourceGeometry`.
    pub fn set_source_geometry(&mut self, single_fisheye: bool, has_lens_model: bool, r5c_dual_fisheye: bool) {
        self.single_fisheye = single_fisheye;
        self.has_lens_model = has_lens_model;
        self.r5c_dual_fisheye = r5c_dual_fisheye;
        let video = self.video_layout_options();
        if !video.iter().any(|(_, layout)| *layout == self.video_layout) {
            self.video_layout = video[0].1;
        }
        let still = self.still_layout_options();
        if !still.iter().any(|(_, format)| *format == self.still_format) {
            self.still_format = still[0].1;
        }
        self.update_size_options();
        if self.track_video_formats() && self.r5c_video_format_family() != self.active_r5c_format {
            let previous = self.capture_video_format();
            self.update_video_format_family(previous, false);
        }
    }

    /// `SetRecommendedEyeSize`.
    pub fn set_recommended_eye_size(&mut self, eye_size: i32) {
        let previous = self.recommended_eye_size.to_string();
        self.recommended_eye_size = eye_size;
        if self.custom_eye_size.is_empty() || (self.size_option != CUSTOM_SIZE && self.custom_eye_size == previous) {
            self.custom_eye_size = eye_size.to_string();
        }
    }

    pub fn capture_layout_settings(&self) -> ExportLayoutSelection {
        if self.is_still_image() {
            ExportLayoutSelection {
                video_layout: None,
                video_crop: TheaterCrop::Wide,
                still_layout: Some(self.still_output_layout()),
                extend_still_to_360: self.extend_still_to_360(),
                still_mono_crop: self.still_mono_crop,
                theater_mode: TheaterDisplayMode::Mode1,
            }
        } else {
            ExportLayoutSelection {
                video_layout: Some(self.video_layout),
                video_crop: self.video_crop,
                still_layout: None,
                extend_still_to_360: false,
                still_mono_crop: TheaterCrop::Wide,
                theater_mode: self.theater_mode,
            }
        }
    }

    pub fn restore_layout_settings(&mut self, selection: Option<&ExportLayoutSelection>) -> PanelEffects {
        if self.is_still_image() {
            let layout = selection.and_then(|selection| selection.still_layout).unwrap_or(if self.single_fisheye {
                StillImageLayout::Mono180
            } else {
                StillImageLayout::Stereo180
            });
            let extended = selection.is_some_and(|selection| selection.extend_still_to_360);
            let format = match layout {
                StillImageLayout::Mono180 if extended => StillFormat::MonoExtended360,
                StillImageLayout::Mono180 => StillFormat::Mono180,
                StillImageLayout::MonoTheater => StillFormat::MonoTheater,
                StillImageLayout::Stereo180 if extended => StillFormat::Extended360,
                StillImageLayout::Stereo180 => StillFormat::Stereo180,
                _ => StillFormat::Theater,
            };
            if format == StillFormat::Theater {
                self.still_theater_crop = layout;
            }
            if format == StillFormat::MonoTheater {
                self.still_mono_crop = selection.map_or(TheaterCrop::Wide, |selection| selection.still_mono_crop);
            }
            let options = self.still_layout_options();
            let format = if options.iter().any(|(_, option)| *option == format) { format } else { options[0].1 };
            return self.set_still_format(format);
        }

        self.video_crop = selection.map_or(TheaterCrop::Wide, |selection| selection.video_crop);
        self.theater_mode = selection.map_or(TheaterDisplayMode::Mode1, |selection| selection.theater_mode);
        let wanted = selection.and_then(|selection| selection.video_layout).unwrap_or(if self.single_fisheye {
            VideoOutputLayout::Mono180
        } else {
            VideoOutputLayout::Stereo180
        });
        let options = self.video_layout_options();
        let layout = if options.iter().any(|(_, option)| *option == wanted) { wanted } else { options[0].1 };
        self.set_video_layout(layout)
    }

    pub fn capture_size_settings(&self) -> ExportSizeSelection {
        ExportSizeSelection { eye_size_option: self.size_option, custom_eye_size: self.custom_eye_size.clone() }
    }

    pub fn restore_size_settings(&mut self, settings: &ExportSizeSelection) -> bool {
        let options = self.size_options();
        if !options.iter().any(|(_, value)| *value == settings.eye_size_option) {
            self.size_option = options[0].1;
            return false;
        }
        self.size_option = settings.eye_size_option;
        if self.size_option == CUSTOM_SIZE {
            self.custom_eye_size = settings.custom_eye_size.clone();
        }
        true
    }

    // ---- changes made in the panel -----------------------------------------------------

    /// `CodecChanged`. `by_user` is false when the panel itself selects the codec.
    pub fn set_codec(&mut self, codec: VideoCodec, by_user: bool) {
        self.codec = codec;
        if by_user && self.track_video_formats() && self.active_r5c_format.is_none() {
            self.preferred_codec = codec;
        }
        let dpx = codec == VideoCodec::DpxSequence;
        if codec == VideoCodec::ProRes422HQ {
            self.container = ".mov";
        }
        if self.dpx_options != dpx {
            self.dpx_options = dpx;
            self.depth = self.depth_options()[0].1;
            self.audio = self.audio_options()[0].1;
        }
        if !self.is_still_image() {
            self.update_size_options();
        }
        self.refresh_preset();
    }

    /// `VideoLayoutChanged`.
    pub fn set_video_layout(&mut self, layout: VideoOutputLayout) -> PanelEffects {
        let previous = self.video_layout;
        if previous == layout {
            return PanelEffects::default();
        }
        let previous_format =
            (self.track_video_formats() && self.media.as_ref().is_some_and(|media| !media.is_still_image))
                .then(|| self.capture_video_format());
        self.video_layout = layout;
        let Some(media) = self.media.clone().filter(|media| !media.is_still_image) else {
            return PanelEffects::default();
        };

        let folder = self.output_folder.trim().to_owned();
        if self.output_name == self.default_output_name(&media, &folder, Some(previous)) {
            self.output_name = self.default_output_name(&media, &folder, None);
        }
        self.update_size_options();
        if let Some(format) = previous_format {
            if self.r5c_video_format_family() != self.active_r5c_format {
                self.update_video_format_family(format, false);
            }
        }
        self.refresh_preset();
        // Moving between mono and stereo also changes whether to render the matched right eye.
        let mono = |value| matches!(value, VideoOutputLayout::Mono180 | VideoOutputLayout::Mono360 | VideoOutputLayout::MonoTheater);
        PanelEffects {
            video_projection_changed: layout.is_theater() || previous.is_theater() || mono(previous) != mono(layout),
            ..PanelEffects::default()
        }
    }

    /// `VideoTheaterCropChanged`.
    pub fn set_video_crop(&mut self, crop: TheaterCrop) -> PanelEffects {
        self.video_crop = crop;
        PanelEffects {
            video_projection_changed: !self.is_still_image() && self.video_layout.is_theater(),
            ..PanelEffects::default()
        }
    }

    /// `StillLayoutChanged`.
    pub fn set_still_format(&mut self, format: StillFormat) -> PanelEffects {
        self.still_format = format;
        if !self.is_still_image() {
            return PanelEffects::default();
        }
        self.update_size_options();
        PanelEffects { still_projection_changed: true, ..PanelEffects::default() }
    }

    /// `VideoPresetChanged`.
    pub fn apply_video_preset(&mut self, preset: VideoPreset) -> PanelEffects {
        let mut effects = PanelEffects::default();
        if !self.media.as_ref().is_some_and(|media| !media.is_still_image) {
            return effects;
        }
        self.preset = preset;
        if preset == VideoPreset::Custom {
            self.encoding_expanded = true;
            return effects;
        }

        if self.before_editing_preset.take().is_some() {
            effects.editing_preset_changed = true;
        }
        let editing = preset == VideoPreset::Editing;
        let defaults = EncoderOptions::default();
        self.set_codec(if editing { VideoCodec::ProRes422HQ } else { VideoCodec::H265 }, true);
        self.container = if editing { ".mov" } else { ".mp4" };
        if !editing {
            self.depth = 0;
            self.hevc444 = false;
            self.speed = defaults.speed;
            self.rate_control = RateControlMode::ConstantQuality;
            self.quality_text = defaults.quality.to_string();
        }
        self.audio = None;
        self.audio_bitrate_text = defaults.audio_bitrate_kbps.to_string();
        self.write_metadata = true;
        self.encoding_expanded = false;
        self.refresh_preset();
        effects
    }

    /// `ApplyNvidiaEditingPreset`: applies the preset, or undoes it when it is active.
    pub fn toggle_nvidia_editing_preset(&mut self) -> PanelEffects {
        let Some(media) = self.media.clone().filter(supports_editing_preset) else { return PanelEffects::default() };
        if self.before_editing_preset.is_some() {
            self.undo_editing_preset();
            return PanelEffects { editing_preset_changed: true, ..PanelEffects::default() };
        }

        self.remember_r5c_video_format(None);
        self.before_editing_preset = Some(EncodingSelection {
            codec: self.codec,
            container: self.container,
            layout: self.video_layout,
            size: self.size_option,
            custom_size: self.custom_eye_size.clone(),
            depth: self.depth,
            hevc444: self.hevc444,
            speed: self.speed,
            rate_control: self.rate_control,
            quality: self.quality_text.clone(),
            video_bitrate: self.bitrate_text.clone(),
            audio: self.audio,
            audio_bitrate: self.audio_bitrate_text.clone(),
            write_metadata: self.write_metadata,
        });
        let settings = EncoderOptions::create_nvidia_editing_default(&media);
        self.set_codec(settings.codec, false);
        self.container = ".mp4";
        let mut effects = self.set_video_layout(VideoOutputLayout::Stereo180);
        self.size_option = 4096;
        self.depth = settings.bit_depth;
        self.hevc444 = settings.hevc444;
        self.speed = settings.speed;
        self.rate_control = settings.rate_control;
        self.bitrate_text = settings.video_bitrate_kbps.to_string();
        self.audio = Some(AudioMode::Aac);
        self.audio_bitrate_text = settings.audio_bitrate_kbps.to_string();
        self.write_metadata = settings.inject_vr180_metadata;
        self.refresh_preset();
        effects.editing_preset_changed = true;
        effects
    }

    fn undo_editing_preset(&mut self) {
        let Some(previous) = self.before_editing_preset.take() else { return };
        self.set_codec(previous.codec, false);
        self.container = previous.container;
        let _ = self.set_video_layout(previous.layout);
        self.size_option = previous.size;
        self.custom_eye_size = previous.custom_size;
        self.depth = previous.depth;
        self.hevc444 = previous.hevc444;
        self.speed = previous.speed;
        self.rate_control = previous.rate_control;
        self.quality_text = previous.quality;
        self.bitrate_text = previous.video_bitrate;
        self.audio = previous.audio;
        self.audio_bitrate_text = previous.audio_bitrate;
        self.write_metadata = previous.write_metadata;
        self.update_size_options();
        self.refresh_preset();
    }

    /// Shows the preset that matches the fields (`RefreshEncodingSummary` calls `ShowVideoPreset`).
    pub fn refresh_preset(&mut self) {
        if self.media.as_ref().is_some_and(|media| !media.is_still_image) {
            self.preset = self.read_encoder().map_or(VideoPreset::Custom, |encoder| self.matching_video_preset(&encoder));
        }
    }

    fn matching_video_preset(&self, encoder: &EncoderOptions) -> VideoPreset {
        let defaults = EncoderOptions::default();
        let default_audio = self.audio.is_none()
            && (encoder.audio != AudioMode::Aac || encoder.audio_bitrate_kbps == defaults.audio_bitrate_kbps);
        if !default_audio || !self.write_metadata || self.is_editing_preset_active() {
            return VideoPreset::Custom;
        }
        if encoder.codec == VideoCodec::ProRes422HQ {
            return VideoPreset::Editing;
        }
        if encoder.codec == VideoCodec::H265
            && self.container == ".mp4"
            && self.depth == 0
            && !encoder.hevc444
            && encoder.speed == defaults.speed
            && encoder.rate_control == RateControlMode::ConstantQuality
            && encoder.quality == defaults.quality
        {
            VideoPreset::HeadsetPlayback
        } else {
            VideoPreset::Custom
        }
    }

    // ---- the R5 C format families (ExportPanel.VideoPreferences.cs) ------------------------

    fn track_video_formats(&self) -> bool {
        !self.opening_clip && self.before_editing_preset.is_none()
    }

    pub fn r5c_video_format_family(&self) -> Option<VideoOutputLayout> {
        if !self.r5c_dual_fisheye || !self.media.as_ref().is_some_and(|media| !media.is_still_image) {
            return None;
        }
        match self.video_layout {
            VideoOutputLayout::Stereo180 | VideoOutputLayout::Stereo360 => Some(VideoOutputLayout::Stereo180),
            VideoOutputLayout::StereoTheater => Some(VideoOutputLayout::StereoTheater),
            _ => None,
        }
    }

    pub fn capture_video_format(&self) -> VideoExportFormat {
        VideoExportFormat {
            size: Some(self.capture_size_settings()),
            codec: self.codec as i32,
            container: self.container.to_owned(),
            depth: self.depth,
            hevc444: self.hevc444,
        }
    }

    fn remember_r5c_video_format(&mut self, format: Option<VideoExportFormat>) {
        if !self.track_video_formats() {
            return;
        }
        if let Some(family) = self.active_r5c_format {
            let format = format.unwrap_or_else(|| self.capture_video_format());
            if family == VideoOutputLayout::StereoTheater {
                self.r5c_video_preferences.stereo_theater = Some(format);
            } else {
                self.r5c_video_preferences.stereo_vr = Some(format);
            }
        }
    }

    /// `CompleteClipFormat`: called when the clip's lens geometry is known.
    pub fn complete_clip_format(&mut self, previous_size: &ExportSizeSelection) {
        self.opening_clip = false;
        if !self.track_video_formats() || (self.r5c_video_format_family().is_none() && self.active_r5c_format.is_none()) {
            self.restore_size_settings(previous_size);
            self.refresh_preset();
            return;
        }
        let mut format = self.capture_video_format();
        format.size = Some(previous_size.clone());
        self.update_video_format_family(format, true);
        if self.is_still_image() {
            self.restore_size_settings(previous_size);
        }
        self.refresh_preset();
    }

    fn update_video_format_family(&mut self, previous: VideoExportFormat, opening_clip: bool) {
        let family = self.r5c_video_format_family();
        if !self.track_video_formats() || (!opening_clip && family == self.active_r5c_format) {
            return;
        }
        if self.active_r5c_format.is_none() {
            self.general_video_format = Some(previous.clone());
        } else if !opening_clip {
            self.remember_r5c_video_format(Some(previous.clone()));
        }

        self.active_r5c_format = family;
        if let Some(next) = family {
            let saved = if next == VideoOutputLayout::StereoTheater {
                self.r5c_video_preferences.stereo_theater.clone()
            } else {
                self.r5c_video_preferences.stereo_vr.clone()
            };
            let format = saved.or_else(|| self.general_video_format.clone()).unwrap_or(previous);
            self.apply_video_format(&format, self.audio);
        } else if let Some(general) = self.general_video_format.take() {
            self.apply_video_format(&general, self.audio);
        }
    }

    /// `ApplyVideoFormat`. Returns false when the format's size is not offered.
    pub fn apply_video_format(&mut self, format: &VideoExportFormat, audio: Option<AudioMode>) -> bool {
        let preferred = self.preferred_codec;
        self.set_codec(codec_from_number(format.codec).unwrap_or(CODECS[0].1), false);
        self.preferred_codec = preferred;
        self.container = if self.codec == VideoCodec::ProRes422HQ {
            ".mov"
        } else {
            CONTAINERS.iter().map(|(_, extension)| *extension).find(|extension| *extension == format.container).unwrap_or(".mp4")
        };
        self.depth = self
            .depth_options()
            .iter()
            .map(|(_, depth)| *depth)
            .find(|depth| *depth == format.depth)
            .unwrap_or(self.depth_options()[0].1);
        self.hevc444 = format.hevc444;
        self.audio =
            self.audio_options().iter().map(|(_, mode)| *mode).find(|mode| *mode == audio).unwrap_or(self.audio_options()[0].1);
        let applied = self.is_still_image() || format.size.as_ref().is_none_or(|size| self.restore_size_settings(size));
        self.refresh_preset();
        applied
    }

    // ---- reading the fields ------------------------------------------------------------

    /// `ReadEyeSize`.
    pub fn read_eye_size(&self) -> Result<i32, String> {
        let pixels = match self.size_option {
            RECOMMENDED_SIZE => self.recommended_eye_size,
            CUSTOM_SIZE => field_values::even_size(&self.custom_eye_size)?,
            selected => selected,
        };
        let (minimum, maximum) =
            (ConversionSettings::MIN_OUTPUT_EYE_SIZE_PIXELS, ConversionSettings::MAX_OUTPUT_EYE_SIZE_PIXELS);
        if pixels < minimum || pixels > maximum {
            return Err(format!("Enter a width per eye from {minimum} to {maximum} pixels."));
        }
        Ok(pixels)
    }

    fn audio_mode(&self, defaults: &EncoderOptions) -> AudioMode {
        if self.media.as_ref().is_some_and(|media| media.has_audio) {
            self.audio.unwrap_or(defaults.audio)
        } else {
            AudioMode::None
        }
    }

    pub fn uses_aac(&self) -> bool {
        self.media
            .as_ref()
            .is_some_and(|media| media.has_audio && self.audio_mode(&EncoderOptions::create_default(media)) == AudioMode::Aac)
    }

    /// `ReadEncoder`.
    pub fn read_encoder(&self) -> Result<EncoderOptions, String> {
        let media = self.media.as_ref().ok_or("Open a clip first.")?;
        let defaults = EncoderOptions::create_default(media);
        let codec = self.codec;
        let use_rate_control = !matches!(codec, VideoCodec::ProRes422HQ | VideoCodec::DpxSequence);
        let full_chroma = is_hevc(codec) && self.hevc444;
        let bit_depth = if full_chroma || codec == VideoCodec::ProRes422HQ {
            10
        } else if codec == VideoCodec::H264 && self.depth == 0 {
            8
        } else if self.depth == 0 {
            defaults.bit_depth
        } else {
            self.depth
        };
        let rate = self.rate_control;
        let audio = self.audio_mode(&defaults);
        Ok(EncoderOptions {
            codec,
            bit_depth,
            hevc444: full_chroma,
            speed: self.speed,
            rate_control: rate,
            quality: if use_rate_control && rate == RateControlMode::ConstantQuality {
                field_values::integer_in_range(&self.quality_text, "quality", EncoderOptions::MIN_QUALITY, EncoderOptions::MAX_QUALITY)?
            } else {
                defaults.quality
            },
            video_bitrate_kbps: if use_rate_control && rate == RateControlMode::TargetBitrate {
                field_values::integer_in_range(&self.bitrate_text, "video bitrate", 1, i32::MAX)?
            } else {
                defaults.video_bitrate_kbps
            },
            audio,
            audio_bitrate_kbps: if audio == AudioMode::Aac {
                field_values::integer_in_range(&self.audio_bitrate_text, "AAC bitrate", 1, i32::MAX)?
            } else {
                defaults.audio_bitrate_kbps
            },
            inject_vr180_metadata: codec != VideoCodec::DpxSequence
                && self.video_layout != VideoOutputLayout::MonoTheater
                && self.write_metadata,
        })
    }

    /// `ReadStillExport`.
    pub fn read_still_export(
        &self,
        settings: ConversionSettings,
        output_path: &str,
        overwrite: bool,
    ) -> Result<StillImageExportRequest, String> {
        let media = self.media.clone().ok_or("Open a photo first.")?;
        let mut request = StillImageExportRequest::new(media, output_path, settings);
        request.image_quality = self.still_quality;
        request.extend_to_360 = self.extend_still_to_360();
        request.overwrite_existing_output = overwrite;
        request.layout = self.still_output_layout();
        request.mono_theater_crop = self.still_mono_crop;
        Ok(request)
    }

    /// `ReadOutputPath`.
    pub fn read_output_path(&self) -> Result<String, String> {
        let media = self.media.as_ref().ok_or("Open a clip first.")?;
        self.build_output_path(&read_output_folder(media, &self.output_folder)?, &self.output_name)
    }

    /// `ReadOutputPathForClip`: the default name of the panel's clip in another folder.
    pub fn read_output_path_for_clip(&self, folder_text: &str) -> Result<String, String> {
        let media = self.media.as_ref().ok_or("Open a clip first.")?;
        let folder = read_output_folder(media, folder_text)?;
        self.build_output_path(&folder, &self.default_output_name(media, &folder, None))
    }

    pub fn default_output_name(&self, media: &MediaInfo, folder: &str, layout: Option<VideoOutputLayout>) -> String {
        let base_name = std::path::Path::new(&media.path)
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default();
        let source_folder = parent_folder(&media.path).unwrap_or_default();
        let trimmed = folder.trim_end_matches(['\\', '/']);
        let use_original_name = media.is_still_image && !trimmed.eq_ignore_ascii_case(source_folder.trim_end_matches(['\\', '/']));
        let suffix = if media.is_still_image {
            "_vr180"
        } else {
            match layout.unwrap_or(self.video_layout) {
                VideoOutputLayout::Stereo360 => "_vr360",
                VideoOutputLayout::Mono180 => "_2d180",
                VideoOutputLayout::Mono360 => "_2d360",
                VideoOutputLayout::StereoTheater => "_sbs",
                VideoOutputLayout::MonoTheater => "_theater",
                VideoOutputLayout::Stereo180 => "_vr180",
            }
        };
        if use_original_name { base_name } else { base_name + suffix }
    }

    fn build_output_path(&self, folder: &str, name: &str) -> Result<String, String> {
        let mut name = name.trim().to_owned();
        if name.is_empty() || name.ends_with('.') || name.chars().any(is_invalid_file_name_char) {
            return Err("Enter a valid output file name without a folder path.".to_owned());
        }
        let join = |name: &str| std::path::Path::new(folder).join(name).to_string_lossy().into_owned();

        if !self.is_still_image() && self.codec == VideoCodec::DpxSequence {
            return Ok(join(&name));
        }
        if self.is_still_image() {
            if !media_probe::is_jpeg_still_path(&name) {
                name.push_str(".JPG");
            }
            return Ok(join(&name));
        }

        let extension = self.container;
        let typed = std::path::Path::new(&name)
            .extension()
            .map(|extension| format!(".{}", extension.to_string_lossy()))
            .unwrap_or_default();
        if typed.eq_ignore_ascii_case(".mp4") || typed.eq_ignore_ascii_case(".mov") {
            if !typed.eq_ignore_ascii_case(extension) {
                return Err(format!("The file name must end in {extension} for the selected container."));
            }
        } else {
            name.push_str(extension);
        }
        Ok(join(&name))
    }

    // ---- the texts under the pickers ---------------------------------------------------

    pub fn extension_label(&self) -> &'static str {
        if self.is_still_image() {
            ".JPG"
        } else if self.codec == VideoCodec::DpxSequence {
            ""
        } else {
            self.container
        }
    }

    pub fn destination_name_label(&self) -> &'static str {
        if !self.is_still_image() && self.codec == VideoCodec::DpxSequence { "Sequence folder name" } else { "File name" }
    }

    pub fn metadata_label(&self) -> &'static str {
        if self.video_layout == VideoOutputLayout::StereoTheater { "Write stereo metadata" } else { "Write spherical metadata" }
    }

    /// `RefreshDimensions`: the accent line under "Output resolution".
    pub fn dimensions_text(&self) -> String {
        if self.recommended_eye_size <= 0 {
            return "Side-by-side VR180".to_owned();
        }
        let Ok(pixels) = self.read_eye_size() else {
            return format!(
                "Enter an even width per eye from {} to {} px.",
                ConversionSettings::MIN_OUTPUT_EYE_SIZE_PIXELS,
                ConversionSettings::MAX_OUTPUT_EYE_SIZE_PIXELS
            );
        };
        if !self.is_still_image() {
            let (width, mut height) = self.video_layout.get_dimensions(pixels, self.video_crop);
            let half_height = ExportRequest::uses_half_height_stereo_360_for(
                self.video_layout,
                pixels,
                self.codec,
                Some(self.container),
                self.r5c_dual_fisheye,
            );
            if half_height {
                height /= 2;
            }
            let label = label_of(&VIDEO_LAYOUTS, self.video_layout);
            return format!("{width} × {height} · {label}{}", if half_height { " · Half height" } else { "" });
        }

        let layout = self.preview_layout();
        if layout == StillImageLayout::MonoTheater {
            let (width, height) = VideoOutputLayout::MonoTheater.get_dimensions(pixels, self.still_mono_crop);
            return format!("{width} × {height} · 2D Theater");
        }
        let (mono, extended) = (self.monoscopic_still(), self.extend_still_to_360());
        let height = match layout {
            StillImageLayout::Theater16x9 => pixels * 9 / 16,
            StillImageLayout::Theater8x9 | StillImageLayout::TheaterUncropped => pixels * 9 / 8,
            _ if extended && !mono => pixels * 2,
            _ => pixels,
        };
        let width = if mono && !extended { pixels } else { pixels * 2 };
        let description = if layout != StillImageLayout::Stereo180 {
            "Side-by-side Theater"
        } else {
            match self.still_format {
                StillFormat::Extended360 => "Top-bottom 360°",
                StillFormat::Mono180 => "2D 180°",
                StillFormat::MonoExtended360 => "2D 360°",
                _ => "Side-by-side VR180",
            }
        };
        format!("{width} × {height} · {description}")
    }

    /// `RefreshEncodingSummary`: (output format summary, encoding summary); `None` for a photo.
    pub fn encoding_summaries(&self) -> Option<(String, String)> {
        if self.media.is_none() || self.is_still_image() {
            return None;
        }
        let encoder = match self.read_encoder() {
            Ok(encoder) => encoder,
            Err(message) => return Some((message.clone(), message)),
        };
        let dpx = encoder.codec == VideoCodec::DpxSequence;
        let sampling = match encoder.codec {
            VideoCodec::DpxSequence => "RGB",
            VideoCodec::ProRes422HQ => "4:2:2",
            _ if encoder.hevc444 => "4:4:4",
            _ => "4:2:0",
        };
        let mut details = vec![format!("{}-bit {sampling}", encoder.bit_depth)];
        if !matches!(encoder.codec, VideoCodec::DpxSequence | VideoCodec::ProRes422HQ) {
            details.push(if encoder.rate_control == RateControlMode::TargetBitrate {
                format!("{} Mbps target", field_values::format(f64::from(encoder.video_bitrate_kbps) / 1000.0))
            } else {
                format!("Quality {}", encoder.quality)
            });
        }
        details.push(match encoder.audio {
            AudioMode::Copy if dpx => "WAV tracks".to_owned(),
            AudioMode::Copy => "Source audio".to_owned(),
            AudioMode::Aac => format!("AAC {} kbps", encoder.audio_bitrate_kbps),
            AudioMode::None => "No audio".to_owned(),
        });
        if !dpx && self.video_layout != VideoOutputLayout::MonoTheater {
            let metadata =
                if self.video_layout == VideoOutputLayout::StereoTheater { "Stereo metadata" } else { "Spherical metadata" };
            details.push(format!("{metadata} {}", if encoder.inject_vr180_metadata { "on" } else { "off" }));
        }

        let codec = label_of(&CODECS, encoder.codec);
        let format =
            if dpx { codec.to_owned() } else { format!("{} video · {codec}", self.container[1..].to_uppercase()) };
        let audio = match encoder.audio {
            AudioMode::None => "No audio",
            AudioMode::Copy if dpx => "Separate WAV tracks",
            AudioMode::Copy => "Original audio",
            AudioMode::Aac => "AAC audio",
        };
        Some((format!("{format} · {audio}"), details.join(" · ")))
    }
}

fn supports_editing_preset(media: &MediaInfo) -> bool {
    preview_renderer::is_cinema_raw(media)
        && media.width == 8192
        && media.height == 4320
        && media.bit_depth == 12
        && media.frame_rate == Rational::new(60000, 1001)
}

fn video_sizes(layout: VideoOutputLayout) -> Vec<(String, i32)> {
    if layout == VideoOutputLayout::StereoTheater {
        return vec![("3840 px wide".to_owned(), 1920), ("1920 px wide".to_owned(), 960)];
    }
    if layout == VideoOutputLayout::MonoTheater {
        return vec![("1920 px wide".to_owned(), 1920), ("3840 px wide".to_owned(), 3840)];
    }
    let mut sizes = vec![("Automatic".to_owned(), RECOMMENDED_SIZE)];
    sizes.extend(STANDARD_VIDEO_EYE_SIZES.iter().map(|&eye_size| {
        let (width, height) = layout.get_dimensions(eye_size, TheaterCrop::Wide);
        (format!("{width} × {height}"), eye_size)
    }));
    sizes.push(("Custom width per eye (px)".to_owned(), CUSTOM_SIZE));
    sizes
}

/// `Path.GetInvalidFileNameChars()` of Windows, on every system, so that an export name made on
/// one machine is valid on the other.
fn is_invalid_file_name_char(character: char) -> bool {
    matches!(character, '"' | '<' | '>' | '|' | ':' | '*' | '?' | '\\' | '/') || (character as u32) < 32
}

fn read_output_folder(media: &MediaInfo, folder_text: &str) -> Result<String, String> {
    let folder_text = folder_text.trim();
    if folder_text.is_empty() {
        return Err("Choose an output folder.".to_owned());
    }
    let mut folder = std::path::PathBuf::from(folder_text);
    if folder.is_relative() {
        folder = std::path::Path::new(&parent_folder(&media.path).unwrap_or_default()).join(folder);
    }
    if !folder.is_dir() {
        return Err(format!("The output folder does not exist: {}", folder.display()));
    }
    Ok(folder.to_string_lossy().into_owned())
}

/// The name of an output for the queue row.
pub fn output_file_name(path: &str) -> String {
    file_name(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doublefish_core::TimeSpan;

    fn video() -> MediaInfo {
        MediaInfo {
            path: std::env::temp_dir().join("sample-video.MP4").to_string_lossy().into_owned(),
            width: 3840,
            height: 2160,
            video_codec: "hevc".into(),
            bit_depth: 10,
            frame_rate: Rational::new(30000, 1001),
            duration: TimeSpan::from_seconds(10.0),
            has_audio: true,
            audio_codec: Some("aac".into()),
            ..MediaInfo::default()
        }
    }

    fn photo() -> MediaInfo {
        MediaInfo {
            path: std::env::temp_dir().join("sample-photo.JPG").to_string_lossy().into_owned(),
            is_still_image: true,
            width: 8192,
            height: 5464,
            ..MediaInfo::default()
        }
    }

    fn panel_for(media: &MediaInfo) -> ExportPanelState {
        let mut panel = ExportPanelState::default();
        let size = panel.capture_size_settings();
        panel.set_clip(media, None);
        panel.set_source_geometry(false, true, false);
        panel.set_recommended_eye_size(1920);
        panel.complete_clip_format(&size);
        panel
    }

    #[test]
    fn a_new_clip_gets_the_headset_preset_and_default_name() {
        let panel = panel_for(&video());
        assert_eq!(panel.preset, VideoPreset::HeadsetPlayback);
        assert_eq!(panel.output_name, "sample-video_vr180");
        assert_eq!(panel.extension_label(), ".mp4");
        assert_eq!(panel.dimensions_text(), "3840 × 1920 · 3D 180°");
        let path = panel.read_output_path().unwrap();
        assert!(path.ends_with("sample-video_vr180.mp4"), "{path}");
        let encoder = panel.read_encoder().unwrap();
        assert_eq!(encoder.codec, VideoCodec::H265);
        assert_eq!(encoder.rate_control, RateControlMode::ConstantQuality);
        assert!(encoder.inject_vr180_metadata);
    }

    #[test]
    fn settings_become_encoder_options() {
        let mut panel = panel_for(&video());
        panel.set_codec(VideoCodec::H264, true);
        assert_eq!(panel.read_encoder().unwrap().bit_depth, 8);
        panel.set_codec(VideoCodec::H265, true);
        panel.hevc444 = true;
        panel.depth = 8;
        let encoder = panel.read_encoder().unwrap();
        assert!(encoder.hevc444);
        assert_eq!(encoder.bit_depth, 10);
        panel.rate_control = RateControlMode::TargetBitrate;
        panel.bitrate_text = "45000".into();
        panel.audio = Some(AudioMode::Aac);
        panel.audio_bitrate_text = "256".into();
        let encoder = panel.read_encoder().unwrap();
        assert_eq!((encoder.video_bitrate_kbps, encoder.audio, encoder.audio_bitrate_kbps), (45000, AudioMode::Aac, 256));
        assert_eq!(panel.encoding_summaries().unwrap().1, "10-bit 4:4:4 · 45 Mbps target · AAC 256 kbps · Spherical metadata on");
        panel.refresh_preset();
        assert_eq!(panel.preset, VideoPreset::Custom);
        panel.bitrate_text = "x".into();
        assert_eq!(panel.read_encoder().unwrap_err(), "Enter a whole number of at least 1 for video bitrate.");
    }

    #[test]
    fn prores_and_dpx_change_the_other_pickers() {
        let mut panel = panel_for(&video());
        panel.apply_video_preset(VideoPreset::Editing);
        assert_eq!((panel.codec, panel.container, panel.preset), (VideoCodec::ProRes422HQ, ".mov", VideoPreset::Editing));
        assert_eq!(panel.read_encoder().unwrap().bit_depth, 10);
        assert_eq!(panel.encoding_summaries().unwrap().0, "MOV video · ProRes 422 HQ · Original audio");

        panel.set_codec(VideoCodec::DpxSequence, true);
        assert_eq!((panel.depth, panel.audio), (16, Some(AudioMode::Copy)));
        assert_eq!(panel.extension_label(), "");
        assert_eq!(panel.destination_name_label(), "Sequence folder name");
        let encoder = panel.read_encoder().unwrap();
        assert!(!encoder.inject_vr180_metadata);
        assert_eq!(panel.encoding_summaries().unwrap(), ("DPX image sequence · Separate WAV tracks".into(), "16-bit RGB · WAV tracks".into()));
        assert!(!panel.read_output_path().unwrap().ends_with(".mov"));

        panel.apply_video_preset(VideoPreset::HeadsetPlayback);
        assert_eq!((panel.codec, panel.container, panel.depth, panel.audio), (VideoCodec::H265, ".mp4", 0, None));
        assert_eq!(panel.preset, VideoPreset::HeadsetPlayback);
    }

    #[test]
    fn the_layout_renames_a_default_name_and_keeps_a_typed_one() {
        let mut panel = panel_for(&video());
        let effects = panel.set_video_layout(VideoOutputLayout::Stereo360);
        assert!(!effects.video_projection_changed);
        assert_eq!(panel.output_name, "sample-video_vr360");
        assert_eq!(panel.dimensions_text(), "3840 × 3840 · Extend to 3D 360°");
        panel.output_name = "mine".into();
        let effects = panel.set_video_layout(VideoOutputLayout::StereoTheater);
        assert!(effects.video_projection_changed);
        assert_eq!(panel.output_name, "mine");
        assert_eq!(panel.size_option, 1920);
        assert_eq!(panel.metadata_label(), "Write stereo metadata");
        assert!(panel.set_video_layout(VideoOutputLayout::Stereo180).video_projection_changed);
        assert_eq!(panel.size_option, RECOMMENDED_SIZE);
    }

    #[test]
    fn eye_size_comes_from_the_selected_entry() {
        let mut panel = panel_for(&video());
        assert_eq!(panel.read_eye_size(), Ok(1920));
        panel.size_option = 4096;
        assert_eq!(panel.read_eye_size(), Ok(4096));
        panel.size_option = CUSTOM_SIZE;
        panel.custom_eye_size = "3001".into();
        assert_eq!(panel.read_eye_size().unwrap_err(), "Enter a positive even number for the width per eye in pixels.");
        assert_eq!(panel.dimensions_text(), "Enter an even width per eye from 256 to 8192 px.");
        panel.custom_eye_size = "100".into();
        assert_eq!(panel.read_eye_size().unwrap_err(), "Enter a width per eye from 256 to 8192 pixels.");
        panel.custom_eye_size = "3000".into();
        assert_eq!(panel.read_eye_size(), Ok(3000));
    }

    #[test]
    fn output_names_are_checked() {
        let mut panel = panel_for(&video());
        panel.output_name = "a/b".into();
        assert_eq!(panel.read_output_path().unwrap_err(), "Enter a valid output file name without a folder path.");
        panel.output_name = "clip.mov".into();
        assert_eq!(panel.read_output_path().unwrap_err(), "The file name must end in .mp4 for the selected container.");
        panel.output_name = "clip.MP4".into();
        assert!(panel.read_output_path().unwrap().ends_with("clip.MP4"));
        panel.output_folder = String::new();
        assert_eq!(panel.read_output_path().unwrap_err(), "Choose an output folder.");
        panel.output_folder = "Z:\\no\\such\\folder\\anywhere".into();
        assert!(panel.read_output_path().unwrap_err().starts_with("The output folder does not exist: "));
    }

    #[test]
    fn photo_layouts_sizes_and_names() {
        let mut panel = panel_for(&photo());
        assert_eq!(panel.output_name, "sample-photo_vr180");
        assert!(panel.read_output_path().unwrap().ends_with("sample-photo_vr180.JPG"));
        assert_eq!(panel.extension_label(), ".JPG");
        assert_eq!(panel.encoding_summaries(), None);
        assert_eq!(panel.size_options()[1], ("16384 × 8192".to_owned(), 8192));
        assert_eq!(panel.dimensions_text(), "3840 × 1920 · Side-by-side VR180");
        assert!(panel.set_still_format(StillFormat::Extended360).still_projection_changed);
        assert_eq!(panel.dimensions_text(), "3840 × 3840 · Top-bottom 360°");
        panel.set_still_format(StillFormat::Mono180);
        assert_eq!(panel.dimensions_text(), "1920 × 1920 · 2D 180°");
        panel.set_still_format(StillFormat::Theater);
        assert_eq!(panel.size_option, 1920);
        assert_eq!(panel.dimensions_text(), "3840 × 1080 · Side-by-side Theater");
        assert_eq!(panel.preview_layout(), StillImageLayout::Theater16x9);

        let selection = panel.capture_layout_settings();
        let mut other = panel_for(&photo());
        other.restore_layout_settings(Some(&selection));
        assert_eq!(other.still_format, StillFormat::Theater);
        other.restore_layout_settings(None);
        assert_eq!(other.still_format, StillFormat::Stereo180);
    }

    #[test]
    fn single_fisheye_offers_the_2d_layouts_only() {
        let mut panel = ExportPanelState::default();
        panel.set_clip(&video(), None);
        panel.set_source_geometry(true, false, false);
        let layouts: Vec<_> = panel.video_layout_options().into_iter().map(|(_, layout)| layout).collect();
        assert_eq!(layouts, [VideoOutputLayout::Mono180, VideoOutputLayout::Mono360, VideoOutputLayout::MonoTheater]);
        assert_eq!(panel.video_layout, VideoOutputLayout::Mono180);
    }

    #[test]
    fn r5c_theater_keeps_its_own_format() {
        let mut panel = ExportPanelState::default();
        let size = panel.capture_size_settings();
        panel.set_clip(&video(), None);
        panel.set_source_geometry(false, true, true);
        panel.set_recommended_eye_size(4096);
        panel.complete_clip_format(&size);
        assert_eq!(panel.r5c_video_format_family(), Some(VideoOutputLayout::Stereo180));

        panel.set_video_layout(VideoOutputLayout::StereoTheater);
        panel.set_codec(VideoCodec::ProRes422HQ, true);
        panel.size_option = 960;
        panel.set_video_layout(VideoOutputLayout::Stereo180);
        assert_eq!((panel.codec, panel.container), (VideoCodec::H265, ".mp4"));
        panel.set_video_layout(VideoOutputLayout::StereoTheater);
        assert_eq!((panel.codec, panel.container, panel.size_option), (VideoCodec::ProRes422HQ, ".mov", 960));

        let saved = panel.capture_r5c_video_export_preferences().unwrap();
        assert_eq!(saved.stereo_theater.as_ref().unwrap().codec, VideoCodec::ProRes422HQ as i32);
        assert_eq!(saved.stereo_vr.as_ref().unwrap().codec, VideoCodec::H265 as i32);
    }
}
