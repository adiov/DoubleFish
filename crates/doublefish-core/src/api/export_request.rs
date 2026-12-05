//! Port of src/DoubleFish.Core/Api/ExportRequest.cs.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

use super::conversion_settings::is_cinema_raw;
use super::{
    AudioMode, ConversionSettings, EncoderOptions, MediaInfo, ProjectionMode, RawDevelopmentSettings, SettingsProblem,
    TheaterCrop, TheaterDisplayMode, VideoCodec, VideoOutputLayout,
};
use crate::calibration::{calibrated_settings, factory_lens_defaults};
use crate::projection::pixel_format_family;
use crate::support::{dotnet_path, dotnet_text, user_folders};

const ART_CNN_NAME: &str = "ArtCNN_C4F16.glsl";
const ART_CNN_SHADER: &[u8] = include_bytes!("../../assets/ArtCNN_C4F16.glsl");

/// FFmpeg requires a file path for a custom shader. Cache the bundled shader in the user's cache.
fn cached_art_cnn_shader() -> Option<PathBuf> {
    static FILE_NAME: LazyLock<String> = LazyLock::new(|| {
        let mut hasher = DefaultHasher::new();
        ART_CNN_SHADER.hash(&mut hasher);
        format!("ArtCNN_C4F16-{:016x}.glsl", hasher.finish())
    });
    static WRITE_LOCK: Mutex<()> = Mutex::new(());

    let directory = user_folders::cache_folder()?.join("shaders");
    let path = directory.join(FILE_NAME.as_str());
    let is_complete = || std::fs::metadata(&path).is_ok_and(|file| file.is_file() && file.len() == ART_CNN_SHADER.len() as u64);
    if is_complete() {
        return Some(path);
    }

    let _guard = WRITE_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if is_complete() {
        return Some(path);
    }

    std::fs::create_dir_all(directory).ok()?;
    let staging = path.with_extension(format!("glsl.{}.tmp", std::process::id()));
    let result = std::fs::write(&staging, ART_CNN_SHADER).and_then(|()| std::fs::rename(&staging, &path));
    if result.is_err() {
        let _ = std::fs::remove_file(staging);
    }
    // Another DoubleFish process may have published the same file while we were writing it.
    is_complete().then_some(path)
}

/// One conversion job for the exporter: which clip, where to write the result, what the picture
/// should look like and how to encode it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExportRequest {
    /// Full path of the dual fisheye source clip.
    pub input_path: String,

    /// Full path of the new directory for DPX, or of the output file for a video codec. The file
    /// extension chooses .mp4 or .mov for H.264 and H.265, .mov for ProRes.
    pub output_path: String,

    /// Geometry, colour and trim. The same value shown in the preview.
    pub settings: ConversionSettings,

    /// Codec, quality, audio and metadata choices.
    pub encoder: EncoderOptions,

    /// The packing and coverage of the encoded frame.
    pub layout: VideoOutputLayout,

    /// The per-eye aspect ratio for Theater exports.
    pub theater_crop: TheaterCrop,

    /// Display aspect ratio to use for a 3D Theater movie.
    pub theater_mode: TheaterDisplayMode,

    /// Double the decoded source with the bundled ArtCNN shader before Precise projection.
    pub use_neural_upscale: bool,

    /// Enable neural upscaling using a custom mpv-compatible shader in place of ArtCNN.
    pub neural_upscale_shader_path: Option<String>,

    /// Whether an existing file at `output_path` may be replaced. Default false: the export
    /// refuses to start rather than destroy a file. Set it to true after the user has confirmed.
    pub overwrite_existing_output: bool,
}

impl ExportRequest {
    /// The C# constructor: the four required values, everything else at its default.
    pub fn new(
        input_path: impl Into<String>,
        output_path: impl Into<String>,
        settings: ConversionSettings,
        encoder: EncoderOptions,
    ) -> ExportRequest {
        ExportRequest {
            input_path: input_path.into(),
            output_path: output_path.into(),
            settings,
            encoder,
            ..ExportRequest::default()
        }
    }

    pub(crate) fn uses_estimated_theater_lens(&self) -> bool {
        self.layout == VideoOutputLayout::MonoTheater && theater_lens_settings_uses_estimate(&self.settings)
    }

    pub(crate) fn active_neural_shader_path(&self) -> Option<String> {
        self.neural_upscale_shader_path.clone().or_else(|| {
            self.use_neural_upscale.then(|| {
                let base_directory = std::env::current_exe()
                    .ok()
                    .and_then(|executable| executable.parent().map(std::path::Path::to_path_buf))
                    .unwrap_or_default();
                let adjacent_shader = base_directory.join(ART_CNN_NAME);
                if adjacent_shader.is_file() {
                    return adjacent_shader.to_string_lossy().into_owned();
                }
                cached_art_cnn_shader().unwrap_or(adjacent_shader).to_string_lossy().into_owned()
            })
        })
    }

    /// Chooses the automatic VR eye size for a known recording format or the calibrated detail estimate.
    pub fn recommend_output_eye_size_pixels(source: &MediaInfo, settings: &ConversionSettings) -> i32 {
        if source.width == 8192 && source.height == 4320 && is_cinema_raw(source) {
            return 4096;
        }

        if source.width == 3840
            && source.height == 2160
            && factory_lens_defaults::find_by_lens_name(settings.lens_model.as_ref().map(|model| model.lens_name.as_str()))
                == Some(factory_lens_defaults::rf_s_39mm_dual_fisheye())
        {
            return 2048;
        }

        calibrated_settings::get_calibrated_mp4_eye_size(source, settings.lens_model.as_ref())
            .unwrap_or(settings.output_eye_size_pixels)
    }

    /// Whether the source and output dimensions support 2x neural upscaling.
    pub fn supports_neural_upscale(source: &MediaInfo, layout: VideoOutputLayout, eye_size: i32) -> bool {
        !source.is_still_image
            && !is_cinema_raw(source)
            && dotnet_text::equals_ordinal_ignore_case(dotnet_path::get_extension(&source.path), ".mp4")
            && matches!(source.width, 3840 | 4096)
            && source.height == 2160
            && pixel_format_family::is_y_cb_cr(Some(&source.pixel_format))
            && matches!(layout, VideoOutputLayout::Stereo180 | VideoOutputLayout::Stereo360)
            && eye_size == 4096
    }

    pub(crate) fn uses_half_height_stereo_360(&self, source: Option<&MediaInfo>) -> bool {
        Self::uses_half_height_stereo_360_for(
            self.layout,
            self.settings.output_eye_size_pixels,
            self.encoder.codec,
            Some(dotnet_path::get_extension(&self.output_path)),
            source.is_some_and(|source| source.is_r5c_dual_fisheye(self.settings.lens_model.as_ref())),
        )
    }

    /// The static overload of `UsesHalfHeightStereo360`.
    pub fn uses_half_height_stereo_360_for(
        layout: VideoOutputLayout,
        eye_size: i32,
        codec: VideoCodec,
        output_extension: Option<&str>,
        is_r5c_dual_fisheye: bool,
    ) -> bool {
        is_r5c_dual_fisheye
            && layout == VideoOutputLayout::Stereo360
            && eye_size >= 2985
            && matches!(codec, VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H265Nvenc)
            && output_extension.is_some_and(|extension| dotnet_text::equals_ordinal_ignore_case(extension, ".mp4"))
    }

    /// The encoded frame size (width, height).
    pub fn get_encoded_dimensions(&self, source: Option<&MediaInfo>) -> (i32, i32) {
        if self.uses_half_height_stereo_360(source) {
            (self.settings.output_width_pixels(), self.settings.output_height_pixels())
        } else {
            self.layout.get_dimensions(self.settings.output_eye_size_pixels, self.theater_crop)
        }
    }

    /// Checks the whole job: `ConversionSettings::validate` (fields prefixed "Settings."),
    /// `EncoderOptions::validate` (fields prefixed "Encoder."), and the paths ("InputPath",
    /// "OutputPath"). An empty list means the job can run. Entries with `ProblemSeverity::Error`
    /// make the exporter fail with `Error::InvalidSettings`.
    ///
    /// This touches the file system only to check that files and folders exist. Whether an
    /// existing output file can really be replaced (it may be read-only or open in a player) is
    /// checked by the exporter itself, before encoding starts.
    ///
    /// `source` is the probe result of `input_path`, when the caller already has it. It enables
    /// the checks that depend on the clip (frame size, length, audio codec). Pass `None` to skip
    /// them.
    ///
    /// The C# also reports enum values that are not defined ("Choose a supported 3D Theater
    /// display mode.", "Choose a supported video layout.", "Choose a supported Theater crop.");
    /// a Rust enum cannot hold such a value.
    pub fn validate(&self, source: Option<&MediaInfo>) -> Vec<SettingsProblem> {
        let mut problems = Vec::new();

        let mut export_settings = self.settings.clone();
        if let Some(raw) = export_settings.raw_development.as_mut().filter(|raw| raw.quick_development) {
            *raw = RawDevelopmentSettings { quick_development: false, ..raw.clone() };
        }

        if self.uses_estimated_theater_lens() && export_settings.projection == ProjectionMode::Precise {
            export_settings.projection = ProjectionMode::Fast;
        }

        problems.extend(export_settings.validate(source).into_iter().map(|problem| problem.with_field_prefix("Settings.")));
        problems.extend(self.encoder.validate().into_iter().map(|problem| problem.with_field_prefix("Encoder.")));

        self.validate_paths(&mut problems);
        if self.theater_mode == TheaterDisplayMode::Mode2
            && (self.layout != VideoOutputLayout::StereoTheater || self.encoder.codec == VideoCodec::DpxSequence)
        {
            problems.push(SettingsProblem::error("TheaterMode", "Mode 2 applies to 3D Theater movie files."));
        }

        self.validate_neural_upscale(&mut problems, source);

        if self.settings.is_single_fisheye
            && matches!(
                self.layout,
                VideoOutputLayout::Stereo180 | VideoOutputLayout::Stereo360 | VideoOutputLayout::StereoTheater
            )
        {
            problems.push(SettingsProblem::error("Layout", "A single-fisheye source requires a 2D layout."));
        }

        if self.layout.extends_to_360() && self.settings.output_eye_size_pixels % 4 != 0 {
            problems.push(SettingsProblem::error(
                "Settings.OutputEyeSizePixels",
                "360-degree padding requires an eye size divisible by four to align the chroma planes.",
            ));
        }

        if self.layout.is_theater() && self.settings.projection != ProjectionMode::Precise && !self.uses_estimated_theater_lens() {
            problems.push(SettingsProblem::error("Layout", "Theater video requires Precise projection and lens calibration."));
        }

        self.validate_encoder_against_job(&mut problems, source);

        problems
    }

    fn validate_neural_upscale(&self, problems: &mut Vec<SettingsProblem>, source: Option<&MediaInfo>) {
        let Some(shader_path) = self.active_neural_shader_path() else {
            return;
        };

        let field = if self.neural_upscale_shader_path.is_none() { "UseNeuralUpscale" } else { "NeuralUpscaleShaderPath" };
        if !Self::is_neural_shader_file_name(&shader_path) || !dotnet_path::file_exists(&shader_path) {
            let message = if self.neural_upscale_shader_path.is_none() {
                "DoubleFish could not prepare the bundled ArtCNN shader. Check that your cache folder is writable."
            } else {
                "Choose an existing .glsl or .hook shader file."
            };
            problems.push(SettingsProblem::error(field, message));
        }

        if self.settings.projection != ProjectionMode::Precise
            || self.encoder.codec == VideoCodec::DpxSequence
            || !matches!(self.layout, VideoOutputLayout::Stereo180 | VideoOutputLayout::Stereo360)
            || self.settings.output_eye_size_pixels != 4096
            || source.is_some_and(|source| !Self::supports_neural_upscale(source, self.layout, self.settings.output_eye_size_pixels))
        {
            problems.push(SettingsProblem::error(
                field,
                "Neural upscaling requires Precise projection of a 4K MP4 to an 8K 3D 180\u{b0} or 360\u{b0} video.",
            ));
        }
    }

    pub(crate) fn is_neural_shader_file_name(path: &str) -> bool {
        matches!(dotnet_path::get_extension(path).to_lowercase().as_str(), ".glsl" | ".hook")
    }

    /// True when [`Self::validate`] reports no errors (warnings are allowed).
    pub fn is_valid(&self, source: Option<&MediaInfo>) -> bool {
        !self.validate(source).iter().any(SettingsProblem::is_error)
    }

    fn validate_paths(&self, problems: &mut Vec<SettingsProblem>) {
        let input_is_blank = dotnet_text::is_null_or_white_space(Some(&self.input_path));
        if input_is_blank {
            problems.push(SettingsProblem::error("InputPath", "Choose a source clip."));
        } else if !dotnet_path::file_exists(&self.input_path) {
            problems.push(SettingsProblem::error("InputPath", format!("The source clip was not found: {}", self.input_path)));
        }

        if dotnet_text::is_null_or_white_space(Some(&self.output_path)) {
            problems.push(SettingsProblem::error("OutputPath", "Choose where to save the converted clip."));
            return;
        }

        if !input_is_blank && paths_point_to_same_file(&self.input_path, &self.output_path) {
            problems.push(SettingsProblem::error("OutputPath", "The output file must not be the source clip itself."));
            return;
        }

        let extension = dotnet_path::get_extension(&self.output_path).to_lowercase();
        let is_mov = extension == ".mov";
        let is_mp4 = extension == ".mp4";
        let is_dpx = self.encoder.codec == VideoCodec::DpxSequence;
        if self.encoder.codec == VideoCodec::ProRes422HQ && !is_mov {
            problems.push(SettingsProblem::error("OutputPath", "ProRes output must be saved as a .mov file."));
        } else if !is_dpx && !is_mov && !is_mp4 {
            problems.push(SettingsProblem::error("OutputPath", "The output file must end in .mp4 or .mov."));
        }

        let full_output_path = match dotnet_path::get_full_path(&self.output_path) {
            Ok(full_output_path) => full_output_path,
            Err(message) => {
                // Characters Windows does not allow in a path, or a path that is too long.
                problems.push(SettingsProblem::error("OutputPath", format!("The output file name is not a valid path: {message}")));
                return;
            }
        };

        if let Some(output_folder) = dotnet_path::get_directory_name(&full_output_path) {
            if !dotnet_path::directory_exists(&output_folder) {
                problems.push(SettingsProblem::error("OutputPath", format!("The output folder does not exist: {output_folder}")));
            }
        }

        if is_dpx && (dotnet_path::directory_exists(&full_output_path) || dotnet_path::file_exists(&full_output_path)) {
            problems.push(SettingsProblem::error("OutputPath", "Choose a new directory name for the DPX sequence."));
        } else if !self.overwrite_existing_output && dotnet_path::file_exists(&self.output_path) {
            problems.push(SettingsProblem::error(
                "OutputPath",
                "The output file already exists. Confirm overwriting or choose another name.",
            ));
        }
    }

    fn validate_encoder_against_job(&self, problems: &mut Vec<SettingsProblem>, source: Option<&MediaInfo>) {
        let (width, height) = self.get_encoded_dimensions(source);

        if self.encoder.codec == VideoCodec::DpxSequence
            && self.settings.projection != ProjectionMode::Precise
            && !self.uses_estimated_theater_lens()
        {
            problems.push(SettingsProblem::error("Encoder.Codec", "DPX export requires Precise projection."));
        }

        // Widest frame that typical H.264 decoders accept; libx264 itself can
        // go further but the result rarely plays.
        const WIDEST_COMMON_H264_FRAME_PIXELS: i32 = 4096;
        if self.encoder.codec == VideoCodec::H264 && width.max(height) > WIDEST_COMMON_H264_FRAME_PIXELS {
            problems.push(SettingsProblem::warning(
                "Encoder.Codec",
                format!("A {width} x {height} frame is larger than most H.264 players can decode. Use H.265 or a smaller output size."),
            ));
        }

        // Measured with FFmpeg 7.1.1 on an NVIDIA card: hevc_nvenc encodes
        // 8192 x 4096 but refuses 8704 x 4352 ("No capable devices found").
        // 8192 is the documented maximum of current cards; older ones allow less.
        const LARGEST_NVENC_HEVC_FRAME_PIXELS: i32 = 8192;
        if self.encoder.codec == VideoCodec::H265Nvenc && width.max(height) > LARGEST_NVENC_HEVC_FRAME_PIXELS {
            problems.push(SettingsProblem::error(
                "Encoder.Codec",
                format!("NVENC H.265 cannot encode a frame side larger than {LARGEST_NVENC_HEVC_FRAME_PIXELS} pixels. Use software H.265 or a smaller output size."),
            ));
        }

        let non_aac_audio_being_copied = source
            .filter(|source| source.has_audio && self.encoder.audio == AudioMode::Copy)
            .and_then(|source| source.audio_codec.as_deref().or(Some("")))
            .filter(|codec| !dotnet_text::equals_ordinal_ignore_case(codec, "aac"));
        let output_is_mp4 = dotnet_text::equals_ordinal_ignore_case(dotnet_path::get_extension(&self.output_path), ".mp4");
        if let Some(audio_codec) = non_aac_audio_being_copied.filter(|_| output_is_mp4) {
            problems.push(SettingsProblem::warning(
                "Encoder.Audio",
                format!("The source audio is '{audio_codec}', which may not be allowed in an .mp4 file. Choose AAC if the export fails or plays without sound."),
            ));
        }
    }
}

// `TheaterLensSettings.UsesEstimate`.
#[cfg(feature = "remap")]
use crate::remap::theater_lens_settings::uses_estimate as theater_lens_settings_uses_estimate;

/// A copy of `remap::theater_lens_settings::uses_estimate` (`TheaterLensSettings.UsesEstimate`),
/// used only when this module is built without the `remap` feature.
#[cfg(not(feature = "remap"))]
fn theater_lens_settings_uses_estimate(settings: &ConversionSettings) -> bool {
    settings.is_single_fisheye && settings.lens_model.is_none()
}

fn paths_point_to_same_file(first_path: &str, second_path: &str) -> bool {
    // A path that cannot even be normalised is reported by the other checks.
    match (dotnet_path::get_full_path(first_path), dotnet_path::get_full_path(second_path)) {
        (Ok(first), Ok(second)) => dotnet_text::equals_ordinal_ignore_case(&first, &second),
        _ => false,
    }
}
