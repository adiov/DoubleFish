//! Opening a clip: the engine calls of `MainWindow.LoadClipCoreAsync`, `SetCalibrationChoices`
//! (`MainWindow.Calibration.cs`), `DescribeClip` (`MainWindow.Settings.cs`) and `UpdateClipMetadata`
//! (`MainWindow.Library.cs`), as one blocking function for a worker thread.

use crate::preview::AppError;
use doublefish_core::api::{
    CalibrationSource, ClipCalibrationResult, ConversionSettings, FactoryLensModel, LensMaskMode, MediaInfo,
    ProjectionMode, RawDevelopmentCapabilities, RawDevelopmentSettings,
};
use doublefish_core::calibration::{calibrated_settings, camera_attitude, clip_calibration};
use doublefish_core::ffmpeg::{media_probe, preview_renderer};
use doublefish_core::lenses::lens_presets;
use doublefish_core::timing::source_timecode_readout;
use doublefish_core::{CancellationToken, TimeSpan};

use crate::field_values::{format_count, format_decimals};

/// The value existing clip edits use for corrections loaded from an adjacent XML file.
pub const SAVED_SIDECAR_CALIBRATION_KEY: &str = "Canon sidecar correction";
const SIDECAR_CALIBRATION_LABEL: &str = "Saved stereo alignment";

/// One entry of the "Calibration source" picker.
#[derive(Clone, Debug)]
pub struct CalibrationChoice {
    pub saved_label: String,
    pub preset_id: Option<String>,
    pub settings: ConversionSettings,
    pub keep_detected_radius: bool,
}

impl CalibrationChoice {
    pub fn label(&self) -> &str {
        if self.saved_label == SAVED_SIDECAR_CALIBRATION_KEY {
            SIDECAR_CALIBRATION_LABEL
        } else {
            &self.saved_label
        }
    }
}

/// Everything read from a file when it is opened.
#[derive(Clone, Debug)]
pub struct OpenedClip {
    pub media: MediaInfo,
    pub calibration: ClipCalibrationResult,
    pub is_cinema_raw: bool,
    pub raw_capabilities: RawDevelopmentCapabilities,
    pub choices: Vec<CalibrationChoice>,
    /// Index into `choices` of the choice to select first; `None` when there is no choice.
    pub initial_choice: Option<usize>,
    /// Lines for the tooltip of the calibration picker.
    pub calibration_details: Vec<String>,
    pub has_camera_attitude: bool,
    /// `_clipHasRecordedMotion`: the clip carries the camera's motion record, so the detection
    /// mode of the stabilization analysis is offered.
    pub has_recorded_motion: bool,
    /// The message shown in place of the preview when the video cannot be decoded.
    pub source_video_issue: Option<String>,
    pub details: String,
    pub metadata: Vec<(String, String)>,
}

impl OpenedClip {
    /// The lens model recorded in the file (`_cameraAttitudeSource`).
    pub fn camera_attitude_source(&self) -> Option<&FactoryLensModel> {
        self.calibration.model.as_ref()
    }
}

pub const SUPPORTED_VIDEO_EXTENSIONS: [&str; 5] = ["mp4", "mov", "mkv", "mxf", "crm"];

/// `FolderClips.IsSupportedPath`.
pub fn is_supported_path(path: &str) -> bool {
    let extension = std::path::Path::new(path).extension().and_then(|extension| extension.to_str()).unwrap_or("");
    SUPPORTED_VIDEO_EXTENSIONS.iter().any(|known| known.eq_ignore_ascii_case(extension))
        || media_probe::is_jpeg_still_path(path)
}

pub fn file_name(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map_or_else(|| path.to_owned(), |name| name.to_string_lossy().into_owned())
}

pub fn parent_folder(path: &str) -> Option<String> {
    std::path::Path::new(path)
        .parent()
        .filter(|folder| !folder.as_os_str().is_empty())
        .map(|folder| folder.to_string_lossy().into_owned())
}

/// Probes the file, reads its calibration and builds the calibration choices.
/// `preferred_preset_id` is the preset the user chose last (`AppPreferences.LensPreset`).
/// An FFmpeg failure keeps its output for the tooltip of the status line (`ShowError`).
pub fn open(path: &str, preferred_preset_id: Option<&str>, cancellation: &CancellationToken) -> Result<OpenedClip, AppError> {
    let media = media_probe::probe(path, cancellation)?;
    let calibration = clip_calibration::read(&media.path, &media, cancellation).map_err(|error| AppError::message(error.to_string()))?;
    let has_recorded_motion = doublefish_core::corrections::automatic_stabilization::has_recorded_motion(
        &media,
        calibration.camera_model_name.as_deref(),
        cancellation,
    )
    .map_err(|error| AppError::message(error.to_string()))?;
    let is_cinema_raw = preview_renderer::is_cinema_raw(&media);
    let raw_capabilities =
        RawDevelopmentSettings::get_capabilities_for_lens(&media, calibration.model.as_ref(), cancellation)
            .map_err(|error| AppError::message(error.to_string()))?;
    if cancellation.is_cancellation_requested() {
        return Err(AppError { message: "The operation was canceled.".to_owned(), details: None, cancelled: true });
    }

    let (choices, initial_choice, calibration_details) =
        calibration_choices(&media, &calibration, is_cinema_raw, preferred_preset_id);
    let has_camera_attitude = calibration.model.as_ref().is_some_and(|model| model.get_auto_horizon(true, true).is_some())
        || camera_attitude::supports_inverted_r5c(Some(&media), calibration.model.as_ref());
    let source_video_issue = ConversionSettings::get_source_video_issue(Some(&media)).map(|problem| problem.message);
    let details = describe_clip(path, &media, is_cinema_raw);
    let metadata = clip_metadata(&media, &calibration, is_cinema_raw);
    Ok(OpenedClip {
        media,
        calibration,
        is_cinema_raw,
        raw_capabilities,
        choices,
        initial_choice,
        calibration_details,
        has_camera_attitude,
        has_recorded_motion,
        source_video_issue,
        details,
        metadata,
    })
}

fn calibration_choices(
    media: &MediaInfo,
    calibration: &ClipCalibrationResult,
    is_cinema_raw: bool,
    preferred_preset_id: Option<&str>,
) -> (Vec<CalibrationChoice>, Option<usize>, Vec<String>) {
    let mut choices: Vec<CalibrationChoice> = if is_cinema_raw {
        Vec::new()
    } else {
        lens_presets::all()
            .iter()
            .map(|preset| CalibrationChoice {
                saved_label: preset.name.clone(),
                preset_id: Some(preset.id.clone()),
                settings: ConversionSettings::create_default(media, preset),
                keep_detected_radius: preset.id != lens_presets::RF_S_39MM_ID,
            })
            .collect()
    };

    let mut details = calibration.notes.clone();
    details.extend(display_model_name(calibration.camera_model_name.as_deref()).map(str::to_owned));
    details.extend(display_model_name(calibration.lens_name.as_deref()).map(str::to_owned));

    let mut from_clip = false;
    if let Some(model) = &calibration.model {
        let mode = if is_cinema_raw || media.is_still_image || model.is_single_fisheye || media.is_r5c_dual_fisheye_mp4(Some(model)) {
            ProjectionMode::Precise
        } else {
            ProjectionMode::Fast
        };
        match calibrated_settings::create(media, model, mode) {
            Ok(mut settings) => {
                if is_cinema_raw || media.is_still_image {
                    settings.lens_mask = LensMaskMode::Feathered;
                }
                let blocking = settings
                    .validate(Some(media))
                    .into_iter()
                    .find(|problem| problem.is_error() && problem.field != ConversionSettings::SOURCE_VIDEO_PROBLEM_FIELD);
                match blocking {
                    Some(problem) => details.push(format!("Using a lens preset. {}", problem.message)),
                    None => {
                        let label = match (calibration.source, media.is_still_image) {
                            (CalibrationSource::ClipMetadata, true) => "Factory calibration (from photo)",
                            (CalibrationSource::ClipMetadata, false) => "Factory calibration (from clip)",
                            _ => "Lens design defaults",
                        };
                        choices.insert(
                            0,
                            CalibrationChoice {
                                saved_label: label.to_owned(),
                                preset_id: None,
                                settings,
                                keep_detected_radius: false,
                            },
                        );
                        from_clip = true;
                    }
                }
            }
            Err(error) => details.push(format!("Using a lens preset. {error}")),
        }
    }

    let suggested = lens_presets::suggest_for(calibration).map(|preset| preset.id.as_str());
    let initial = if from_clip {
        Some(0)
    } else {
        suggested
            .and_then(|id| choices.iter().position(|choice| choice.preset_id.as_deref() == Some(id)))
            .or_else(|| {
                preferred_preset_id
                    .and_then(|id| choices.iter().position(|choice| choice.preset_id.as_deref() == Some(id)))
            })
            .or(if choices.is_empty() { None } else { Some(0) })
    };
    (choices, initial, details)
}

/// `DisplayModelName`: the name without a leading "Canon ".
pub fn display_model_name(name: Option<&str>) -> Option<&str> {
    name.map(|name| {
        if name.len() >= 6 && name.is_char_boundary(6) && name[..6].eq_ignore_ascii_case("Canon ") {
            &name[6..]
        } else {
            name
        }
    })
}

/// `hh:mm:ss` of a time span below one day (`{time:hh\:mm\:ss}`).
fn clock(time: TimeSpan, with_milliseconds: bool) -> String {
    let total_milliseconds = time.ticks() / 10_000;
    let (hours, minutes, seconds, milliseconds) = (
        total_milliseconds / 3_600_000 % 24,
        total_milliseconds / 60_000 % 60,
        total_milliseconds / 1000 % 60,
        total_milliseconds % 1000,
    );
    let days = total_milliseconds / 86_400_000;
    let mut text = format!("{hours:02}:{minutes:02}:{seconds:02}");
    if with_milliseconds {
        text.push_str(&format!(".{milliseconds:03}"));
        if days > 0 {
            text = format!("{days}.{text}");
        }
    }
    text
}

/// `MainWindow.DescribeClip`: the line under the application title.
pub fn describe_clip(path: &str, media: &MediaInfo, is_cinema_raw: bool) -> String {
    let name = file_name(path);
    if media.is_still_image {
        return format!("{name}  ·  {} × {}  ·  JPEG photo", media.width, media.height);
    }

    let format = if is_cinema_raw { "Cinema RAW Light".to_owned() } else { media.video_codec.to_uppercase() };
    let mut details = format!("{name}  ·  {} × {}  ·  {format}", media.width, media.height);
    if media.bit_depth > 0 && (!is_cinema_raw || media.bit_depth != 8) {
        details.push_str(&format!(" {}-bit", media.bit_depth));
    }
    if media.frame_rate_fps() > 0.0 {
        details.push_str(&format!("  ·  {} fps", format_decimals(media.frame_rate_fps(), 2)));
    }
    if media.duration > TimeSpan::ZERO {
        details.push_str(&format!("  ·  {}", clock(media.duration, false)));
    }
    details
}

fn reported(value: Option<&str>) -> String {
    match value {
        Some(text) if !text.trim().is_empty() => text.to_owned(),
        _ => "Unreported".to_owned(),
    }
}

fn describe_file_size(path: &str) -> String {
    const MEBIBYTE: f64 = 1024.0 * 1024.0;
    match std::fs::metadata(path) {
        Ok(file) if (file.len() as f64) < MEBIBYTE => format!("{} bytes", format_count(file.len() as i64)),
        Ok(file) => {
            // `N1`: one decimal and thousands separators.
            let text = format!("{:.1}", file.len() as f64 / MEBIBYTE);
            let (whole, fraction) = text.split_once('.').unwrap_or((&text, "0"));
            format!("{}.{fraction} MiB", format_count(whole.parse().unwrap_or(0)))
        }
        Err(_) => "Unavailable".to_owned(),
    }
}

/// `MainWindow.DescribeAudioLayout`.
pub fn describe_audio_layout(media: &MediaInfo) -> Option<String> {
    let tracks = media.audio_stream_count;
    let channels = media.audio_channel_count;
    if tracks == 0 {
        return None;
    }
    if tracks == channels && tracks > 1 {
        return Some(format!("{tracks} mono tracks"));
    }
    let track_label = if tracks == 1 { "1 track".to_owned() } else { format!("{tracks} tracks") };
    if channels == 0 {
        return Some(track_label);
    }
    let channel_label = if channels == 1 { "1 channel".to_owned() } else { format!("{channels} channels") };
    Some(format!("{channel_label} in {track_label}"))
}

/// `MainWindow.UpdateClipMetadata`: the rows of the Metadata panel.
pub fn clip_metadata(media: &MediaInfo, calibration: &ClipCalibrationResult, is_cinema_raw: bool) -> Vec<(String, String)> {
    let mut fields: Vec<(String, String)> = Vec::new();
    let mut add = |label: &str, value: String| fields.push((label.to_owned(), value));

    add("File", file_name(&media.path));
    add("Location", parent_folder(&media.path).unwrap_or_else(|| media.path.clone()));
    add("File size", describe_file_size(&media.path));
    if !media.is_still_image {
        add("Duration", if media.duration <= TimeSpan::ZERO { "Unknown".to_owned() } else { clock(media.duration, true) });
        add("Start timecode", reported(media.start_timecode.map(|timecode| timecode.to_string()).as_deref()));
        if let Some(end) = source_timecode_readout::end(media) {
            add("End timecode", end.to_string());
        }
        if let Some(start) = media.start_timecode {
            add("Timecode mode", if start.is_drop_frame() { "Drop-frame (DF)" } else { "Non-drop-frame (NDF)" }.to_owned());
        }
    }
    add("Camera", reported(display_model_name(calibration.camera_model_name.as_deref())));
    add("Lens", reported(display_model_name(calibration.lens_name.as_deref())));
    add(
        "Available calibration",
        match calibration.source {
            CalibrationSource::ClipMetadata if media.is_still_image => "Factory data in photo",
            CalibrationSource::ClipMetadata => "Factory data in clip",
            CalibrationSource::LensDefault => "Built-in lens design",
            CalibrationSource::None => "Lens preset or manual",
        }
        .to_owned(),
    );
    add(if media.is_still_image { "Image size" } else { "Frame size" }, format!("{} × {}", media.width, media.height));
    if media.is_still_image {
        add("Format", "JPEG".to_owned());
    } else {
        let mut frame_rate = if media.frame_rate.is_valid() {
            format!("{} fps", format_decimals(media.frame_rate_fps(), 3))
        } else {
            "Unknown".to_owned()
        };
        if media.frame_rate.is_valid() && media.frame_rate.denominator != 1 {
            frame_rate.push_str(&format!(" ({})", media.frame_rate));
        }
        add("Frame rate", frame_rate);
        add(
            "Video codec",
            if is_cinema_raw { "Cinema RAW Light".to_owned() } else { reported(Some(&media.video_codec.to_uppercase())) },
        );
    }
    add("Pixel format", reported(Some(&media.pixel_format)));
    add("Bit depth", if media.bit_depth > 0 { format!("{} bit", media.bit_depth) } else { "Unknown".to_owned() });
    add("Colour primaries", reported(media.color_primaries.as_deref()));
    add(
        "Transfer",
        if media.has_recorded_canon_log3 { "C-Log 3 (camera metadata)".to_owned() } else { reported(media.color_transfer.as_deref()) },
    );
    add("Colour matrix", reported(media.color_matrix.as_deref()));
    add(
        "Colour range",
        match media.color_range.as_deref() {
            Some("pc") => "Full".to_owned(),
            Some("tv") => "Limited".to_owned(),
            other => reported(other),
        },
    );
    if !media.is_still_image {
        add(
            "Audio",
            if media.has_audio { reported(media.audio_codec.as_deref().map(str::to_uppercase).as_deref()) } else { "No audio".to_owned() },
        );
        if let Some(audio_layout) = describe_audio_layout(media) {
            add("Audio layout", audio_layout);
        }
        if media.audio_sample_rate > 0 {
            add("Audio sample rate", format!("{} Hz", format_count(i64::from(media.audio_sample_rate))));
        }
        if media.audio_bit_depth > 0 {
            add("Audio bit depth", format!("{} bit", media.audio_bit_depth));
        }
    }
    fields
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_paths_follow_the_extension() {
        assert!(is_supported_path("a.MP4"));
        assert!(is_supported_path("C:\\x\\b.crm"));
        assert!(is_supported_path("photo.JPEG"));
        assert!(!is_supported_path("notes.txt"));
        assert!(!is_supported_path("raw.cr3"));
    }

    #[test]
    fn audio_layout_names_tracks_and_channels() {
        let layout = |tracks, channels| {
            describe_audio_layout(&MediaInfo { audio_stream_count: tracks, audio_channel_count: channels, ..MediaInfo::default() })
        };
        assert_eq!(layout(0, 2), None);
        assert_eq!(layout(4, 4).as_deref(), Some("4 mono tracks"));
        assert_eq!(layout(1, 1).as_deref(), Some("1 channel in 1 track"));
        assert_eq!(layout(1, 2).as_deref(), Some("2 channels in 1 track"));
        assert_eq!(layout(2, 8).as_deref(), Some("8 channels in 2 tracks"));
        assert_eq!(layout(2, 0).as_deref(), Some("2 tracks"));
        assert_eq!(layout(1, 0).as_deref(), Some("1 track"));
    }

    #[test]
    fn canon_prefix_is_dropped_from_model_names() {
        assert_eq!(display_model_name(Some("Canon EOS R5 C")), Some("EOS R5 C"));
        assert_eq!(display_model_name(Some("canon x")), Some("x"));
        assert_eq!(display_model_name(Some("RF5.2mm")), Some("RF5.2mm"));
        assert_eq!(display_model_name(None), None);
    }

    #[test]
    fn clip_line_lists_size_codec_rate_and_length() {
        // A path of this system (`Path` knows only its own system's separators): D:\clips\A001.MP4 on Windows.
        let folder = std::path::Path::new(if cfg!(windows) { "D:\\" } else { "/" }).join("clips");
        let media = MediaInfo {
            path: folder.join("A001.MP4").to_string_lossy().into_owned(),
            width: 8192,
            height: 4096,
            video_codec: "hevc".into(),
            bit_depth: 10,
            frame_rate: doublefish_core::api::Rational::new(30000, 1001),
            duration: TimeSpan::from_seconds(3723.5),
            ..MediaInfo::default()
        };
        assert_eq!(describe_clip(&media.path, &media, false), "A001.MP4  ·  8192 × 4096  ·  HEVC 10-bit  ·  29.97 fps  ·  01:02:03");
        assert_eq!(parent_folder(&media.path), Some(folder.to_string_lossy().into_owned()));
        let photo = MediaInfo { path: "p.JPG".into(), is_still_image: true, width: 8192, height: 5464, ..MediaInfo::default() };
        assert_eq!(describe_clip(&photo.path, &photo, false), "p.JPG  ·  8192 × 5464  ·  JPEG photo");
    }
}
