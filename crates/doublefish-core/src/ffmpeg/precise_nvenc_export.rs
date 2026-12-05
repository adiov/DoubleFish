//! Port of src/DoubleFish.Core/FFmpeg/PreciseNvencExport.cs.
//!
//! The RAW precise export with the hardware encoder sink of this process (`crate::sink`) instead of
//! raw frames through the standard input of an encoding FFmpeg:
//!
//! ```text
//! CRM -> decode (several frames ahead) -> develop (with the optical corrections and the colour
//!     table) -> project -> Y'CbCr 10 bit -> sink: NVENC
//!     -> HEVC stream -> ffmpeg -c:v copy (+ sound, timecode) -> file
//! ```
//!
//! Used for H.265 on the hardware encoder (`VideoCodec::H265Nvenc`), 4:4:4, 10 bit, with a target
//! bit rate: full or limited range, BT.709 or BT.2020 matrix (range, matrix, primaries and transfer
//! tags go into the stream); every other export, and this one when the sink cannot be opened, keeps
//! FFmpeg's encoder (`raw_frame_pipeline::run_from_source`). Setting the environment variable
//! `DOUBLEFISH_NVENC_IN_PROCESS` to `0` also keeps it, and `DOUBLEFISH_NVENC_COLOUR` set to `0`
//! keeps it for everything but full range with the BT.709 matrix (the rule before limited range and
//! BT.2020 were taken here: a LUT, a BT.709-type gamma in BT.709, the BT.2020 colour space).
//!
//! **Limited-range levels.** Canon's BT.709 HEVC export confirms black at 64 and white at 940.
//! The converter uses 64 + 876 Y' and 512 + 896 C, following Canon's kernel (`yuv_code`).
//! FFmpeg's unadjusted 16-bit limited-range conversion puts white at 943. R5 C dual-fisheye
//! exports through FFmpeg normalize the RGB input for nominal levels. Set
//! `DOUBLEFISH_NVENC_LEVELS` to `ffmpeg` to compare both routes using the unadjusted FFmpeg levels.
//!
//! **GPU handoff.** The wgpu projector samples the RAW developer's packed RGB16 buffer when
//! possible. Frames processed on the CPU enter the same projector as planar G, B, R. On Windows,
//! a Vulkan projector and CUDA NVENC sink on the same GPU can share a dedicated Y'CbCr buffer.
//! Vulkan copies the projected planes into it, then CUDA copies them into a free NVENC input slot.
//! An external timeline semaphore orders reuse of the shared buffer.
//!
//! If sharing is unavailable at setup or `DOUBLEFISH_NVENC_INTEROP=0`, the projector reads Y'CbCr
//! back and submits it through host memory. If projection is unavailable for a frame, the CPU
//! remaps and converts it using `yuv_code`.
//!
//! **Which sink (differs from the C#).** [`sink_kinds`]: on Windows the two NVENC kinds, as in the
//! C#; whether "CUDA is usable" is not asked here, it is the answer of `sink::open` for the kind
//! (the sink loads the NVIDIA libraries itself and refuses when one is missing). On macOS the
//! `VideoToolboxPipe` kind, under the same conditions: the frames are the same Y'CbCr 4:4:4 10-bit
//! codes, an FFmpeg process encodes them with hevc_videotoolbox on the hardware, and because that
//! has no 4:4:4 the file holds 4:2:2 (or 4:2:0) 10-bit, which the sink reports
//! (`VideoSinkResult::substitution`) and the export passes on (`ExportResult::encoder_notes`).
//! Nothing of the macOS road has run.
//!
//! **Memory.** Nothing grows with the clip: the decoder holds its mosaics in flight, the encoder
//! four input frames, and at most three frame buffers are allocated here.

use std::time::Instant;

use super::cinema_raw_development_session::CinemaRawDevelopmentSession;
use super::cinema_raw_frame_source;
use super::export_command_builder::{self, EncoderPlatform};
use super::export_job_runner::EncodingProgress;
use super::ffmpeg_process::{FFmpegProgressSnapshot, FFmpegRunResult};
use super::output_color_tags::OutputColorTags;
use super::precise_export_command_builder;
use super::precise_frame_window::PreciseFrameWindow;
use super::raw_frame_pipeline::{RawFramePipelineResult, RawFrameTransform};
use super::{ffmpeg_argument_format, ffmpeg_errors, throw_if_cancellation_requested, Error, Result};
use crate::api::{
    CalibrationSource, ColorTransformKind, ConversionSettings, EncoderOptions, EncoderSpeed, ExportRequest, LensMaskMode, MediaInfo,
    ProjectionMode, RateControlMode, Rational, RawColorSpace, RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode, Rotation, VideoCodec,
    VideoOutputLayout,
};
use crate::remap::{yuv_code, Packing444};
use crate::sink::{self, FrameLayout, VideoSink, VideoSinkError, VideoSinkKind, VideoSinkResult, VideoSinkSettings};
use crate::{CancellationToken, TimeSpan};

const SWITCH_VARIABLE: &str = "DOUBLEFISH_NVENC_IN_PROCESS";
pub(crate) const COLOUR_SWITCH_VARIABLE: &str = "DOUBLEFISH_NVENC_COLOUR";
const LEVELS_VARIABLE: &str = "DOUBLEFISH_NVENC_LEVELS";

#[cfg(all(windows, feature = "gpu"))]
fn open_shared_surface(sink: &mut dyn VideoSink, frame_bytes: usize) -> std::result::Result<doublefish_gpu::SharedBuffer, String> {
    let context = crate::gpu::context().ok_or("GPU projection is unavailable")?;
    let surface = doublefish_gpu::SharedBuffer::new(context, frame_bytes as u64).map_err(|error| error.to_string())?;
    sink.prepare_vulkan_surface(&surface.descriptor()).map_err(|error| error.to_string())?;
    Ok(surface)
}

pub(crate) fn use_ffmpeg_limited_levels() -> bool {
    std::env::var(LEVELS_VARIABLE).ok().as_deref() == Some("ffmpeg")
}

pub(crate) fn get_verified_raw_packing(source: &MediaInfo, request: &ExportRequest, raw: &RawDevelopmentSettings) -> Option<Packing444> {
    let settings = &request.settings;
    let verified_profile = match settings.output_eye_size_pixels {
        4096 => {
            (raw.color_space == RawColorSpace::CinemaGamut && raw.gamma == RawGamma::CanonLog2)
                || (raw.color_space == RawColorSpace::DciP3 && raw.gamma == RawGamma::Dci)
        }
        2048 | 2880 | 3072 => {
            raw.color_space == RawColorSpace::CinemaGamut
                && raw.gamma == RawGamma::CanonLog2
                && raw.white_balance == RawWhiteBalanceMode::ShootingSettings
                && raw.white_balance_shift == 0.0
                && raw.iso_speed.is_none()
                && raw.brightness_stops == 0.0
                && !raw.sharpness_enabled
                && raw.noise_reduction == 0
                && !raw.correct_chromatic_aberration
                && !raw.correct_peripheral_illumination
                && settings.lens_mask == LensMaskMode::Feathered
                && settings.stabilization.is_none()
                && settings.recorded_equirectangular_orientation.is_none()
                && settings.lens_model.as_ref().is_some_and(|model| !model.has_reference_parallax_correction)
                && settings.horizon == Rotation::NONE
                && settings.get_lens_model_with_edits() == settings.lens_model
        }
        _ => false,
    };
    let verified = source.width == 8192
        && source.height == 4320
        && source.bit_depth == 12
        && source.frame_rate == Rational::new(60000, 1001)
        && cinema_raw_frame_source::is_cinema_raw(source)
        && source.is_r5c_dual_fisheye(settings.lens_model.as_ref())
        && settings.lens_model.as_ref().is_some_and(|model| model.source == CalibrationSource::ClipMetadata)
        && settings.projection == ProjectionMode::Precise
        && settings.color.kind == ColorTransformKind::None
        && request.layout == VideoOutputLayout::Stereo180
        && request.encoder.codec == VideoCodec::H265Nvenc
        && request.encoder.bit_depth == 10
        && request.encoder.hevc444
        && request.encoder.rate_control == RateControlMode::TargetBitrate
        && verified_profile;
    if verified { Packing444::new(1, true).ok() } else { None }
}

/// The sink kinds `TryOpenSink` tries, in order. [`EncoderPlatform::Nvidia`] is the C#: the encoder
/// fed from CUDA device memory, then from system memory. Not in the C#: on
/// [`EncoderPlatform::VideoToolbox`] (macOS) it is the one kind that exists there.
pub(crate) fn sink_kinds(platform: EncoderPlatform) -> &'static [VideoSinkKind] {
    match platform {
        EncoderPlatform::Nvidia => &[VideoSinkKind::NvencCuda, VideoSinkKind::NvencSystemMemory],
        EncoderPlatform::VideoToolbox => &[VideoSinkKind::VideoToolboxPipe],
    }
}

/// The part of `TryOpenSink` before an encoder is opened: the settings of the sink (their `kind`
/// is still `Auto`) and the R'G'B' to Y'CbCr matrix of the export's range and matrix tags, or
/// `None` when the export is not of the kind described on the module.
///
/// `limited_range_and_bt2020` is false when `DOUBLEFISH_NVENC_COLOUR` is `0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn get_sink_settings(
    ffmpeg_path: &str,
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    window: &PreciseFrameWindow,
    output_file_path: &str,
    frame_count: i64,
    limited_range_and_bt2020: bool,
) -> Result<Option<(VideoSinkSettings, [i64; 12])>> {
    let tags = OutputColorTags::for_export(source, &settings.color);
    let rate = source.frame_rate;
    let width = settings.output_width_pixels();
    let height = settings.output_height_pixels();
    let is_this_export = encoder.codec == VideoCodec::H265Nvenc
        && encoder.hevc444
        && encoder.bit_depth == 10
        && encoder.rate_control == RateControlMode::TargetBitrate;
    if !is_this_export {
        return Ok(None);
    }

    let (Some((matrix_coefficients, full_range)), Some(primaries), Some(transfer)) = (
        get_sink_colour(&tags, limited_range_and_bt2020),
        get_primaries_code(tags.primaries.as_deref()),
        get_transfer_code(tags.transfer.as_deref()),
    ) else {
        return Ok(None);
    };

    if width > 8192
        || height > 8192
        || width % 2 != 0
        || height % 2 != 0
        || frame_count < 1
        || !rate.is_valid()
        || rate.numerator > i64::from(i32::MAX / 2)
        || rate.denominator > i64::from(i32::MAX)
    {
        return Ok(None);
    }

    // Level 6.2 as in PreciseExportCommandBuilder. The peak stays at 2000 Mbit/s there, which gives the
    // file its target rate (measured: 2004 Mbit/s for a 2000 Mbit/s target).
    let level62 = width == 8192 && height == 4096 && rate == Rational::new(60000, 1001);
    let megabits: f64 = f64::from(encoder.video_bitrate_kbps) / 1000.0;
    let peak: f64 = if level62 { megabits.max((megabits * 1.25).min(2000.0)) } else { megabits * 1.25 };
    if megabits > 2147.0 || peak > 2147.0 {
        return Ok(None);
    }

    let yuv_matrix = yuv_code::get_matrix(matrix_coefficients, full_range, use_ffmpeg_limited_levels(), false)?;
    let mux = precise_export_command_builder::get_mux_arguments(source, settings, encoder, window, output_file_path, frame_count)?;
    let mut outputs = mux.output_arguments;
    precise_export_command_builder::add_r5c_log_mp4_metadata(&mut outputs, source, settings, encoder, &tags, output_file_path, false, false);

    // The time scale FFmpeg gives a track of this frame rate when it encodes the pictures itself.
    let mut time_scale = rate.numerator as i32;
    while time_scale < 10000 {
        time_scale *= 2;
    }

    outputs.extend(["-video_track_timescale".to_string(), ffmpeg_argument_format::integer(time_scale)]);
    let sink_settings = VideoSinkSettings {
        width,
        height,
        frame_rate_numerator: rate.numerator as i32,
        frame_rate_denominator: rate.denominator as i32,
        output_path: output_file_path.to_string(),
        container_format: export_command_builder::get_container_format(output_file_path).to_string(),
        ffmpeg_path: ffmpeg_path.to_string(),
        cuda_device_ordinal: export_command_builder::requested_device_ordinal(),
        preset: match encoder.speed {
            EncoderSpeed::Fast => 2,
            EncoderSpeed::Balanced => 4,
            EncoderSpeed::Slow => 7,
        },
        bitrate_mbps: Some(megabits),
        max_bitrate_mbps: Some(peak),

        // The same buffer as FFmpeg's encoder is given on the other road.
        vbv_buffer_megabits: Some(f64::from(precise_export_command_builder::get_nvidia_editing_buffer_kilobits(encoder)) / 1000.0),
        hevc_level_idc: level62.then_some(186),
        colour_primaries: primaries,
        transfer_characteristics: transfer,
        matrix_coefficients,
        full_range,
        gop_frames: 15,
        frame_count: Some(frame_count),
        mux_input_arguments: mux.input_arguments,
        mux_map_arguments: mux.map_arguments,
        mux_output_arguments: outputs,
        ..VideoSinkSettings::default()
    };
    Ok(Some((sink_settings, yuv_matrix)))
}

/// Opens the encoder for this export, or returns no sink when the export is not of the kind
/// described on the module or the encoder cannot be opened on this machine. `source` is the
/// developed clip's description (frame rate, colour tags, audio).
///
/// The second value is the C# `out long[] yuvMatrix`: the R'G'B' to Y'CbCr matrix of the export's
/// range and matrix tags (`yuv_code::get_matrix`), for the projector and [`run`]. As in the C# it
/// is `yuv_code::bt709_full_range_10` when the export is not of this kind, and the export's own
/// matrix when it is, also when no encoder opens.
///
/// Where the C# opens the sink "on a CUDA context", the counterpart here is `sink::open` for each
/// kind of [`sink_kinds`]: the sink finds out by itself whether the NVIDIA encoder and CUDA (or,
/// on macOS, a VideoToolbox hardware encoder in the located ffmpeg) can be used, and its refusal
/// (`VideoSinkError::Sink`) is the answer "not on this machine".
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_open_sink(
    ffmpeg_path: &str,
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    window: &PreciseFrameWindow,
    output_file_path: &str,
    frame_count: i64,
    cancellation_token: &CancellationToken,
) -> Result<(Option<Box<dyn VideoSink>>, [i64; 12])> {
    if in_process_encoder_is_switched_off() {
        return Ok((None, *yuv_code::bt709_full_range_10()));
    }

    let limited_range_and_bt2020 = std::env::var(COLOUR_SWITCH_VARIABLE).ok().as_deref() != Some("0");
    let planned = get_sink_settings(ffmpeg_path, source, settings, encoder, window, output_file_path, frame_count, limited_range_and_bt2020)?;
    let Some((sink_settings, yuv_matrix)) = planned else {
        return Ok((None, *yuv_code::bt709_full_range_10()));
    };

    for kind in sink_kinds(EncoderPlatform::current()) {
        match sink::open(&VideoSinkSettings { kind: *kind, ..sink_settings.clone() }, cancellation_token) {
            Ok(sink) => {
                #[cfg(test)]
                let sink = test_state::record_submitted_frames(sink);
                return Ok((Some(sink), yuv_matrix));
            }

            // No NVIDIA driver, no free encoder session or device memory, a refused setting: FFmpeg encodes.
            Err(VideoSinkError::Sink(_)) => {}
            Err(other) => return Err(from_sink_error(other)),
        }
    }

    Ok((None, yuv_matrix))
}

/// `Environment.GetEnvironmentVariable(SwitchVariable) == "0"`.
fn in_process_encoder_is_switched_off() -> bool {
    #[cfg(test)]
    if test_state::keeps_ffmpegs_encoder() {
        return true;
    }

    std::env::var(SWITCH_VARIABLE).ok().as_deref() == Some("0")
}

/// For the tests that compare the two roads: the switch `DOUBLEFISH_NVENC_IN_PROCESS=0` for the
/// exports of one thread, without touching the environment the other tests read.
#[cfg(test)]
pub(crate) mod test_state {
    use std::cell::{Cell, RefCell};
    use std::sync::{Arc, Mutex};

    use sha2::{Digest, Sha256};

    use crate::sink::{FormatSubstitution, FrameLayout, VideoSink, VideoSinkError, VideoSinkResult};

    thread_local! {
        static KEEP_FFMPEGS_ENCODER: Cell<bool> = const { Cell::new(false) };
        static SUBMITTED_FRAMES: RefCell<Option<Arc<Mutex<Vec<(i64, String)>>>>> = const { RefCell::new(None) };
    }

    /// For the tests that compare the frames of two roads: while it lives, the sinks the exports of
    /// this thread open note the number and the SHA-256 of every frame they are handed.
    pub(crate) struct RecordSubmittedFrames(Arc<Mutex<Vec<(i64, String)>>>);

    impl RecordSubmittedFrames {
        pub(crate) fn on_this_thread() -> RecordSubmittedFrames {
            let frames = Arc::new(Mutex::new(Vec::new()));
            SUBMITTED_FRAMES.with(|submitted| *submitted.borrow_mut() = Some(Arc::clone(&frames)));
            RecordSubmittedFrames(frames)
        }

        /// The frames handed to the sinks so far, in the order they came.
        pub(crate) fn frames(&self) -> Vec<(i64, String)> {
            self.0.lock().unwrap().clone()
        }
    }

    impl Drop for RecordSubmittedFrames {
        fn drop(&mut self) {
            SUBMITTED_FRAMES.with(|submitted| *submitted.borrow_mut() = None);
        }
    }

    /// The sink itself, or around it the note-taker of [`RecordSubmittedFrames`].
    pub(super) fn record_submitted_frames(sink: Box<dyn VideoSink>) -> Box<dyn VideoSink> {
        match SUBMITTED_FRAMES.with(|submitted| submitted.borrow().clone()) {
            Some(frames) => Box::new(RecordingSink { sink, frames }),
            None => sink,
        }
    }

    struct RecordingSink {
        sink: Box<dyn VideoSink>,
        frames: Arc<Mutex<Vec<(i64, String)>>>,
    }

    impl VideoSink for RecordingSink {
        fn description(&self) -> String {
            self.sink.description()
        }

        fn open_notes(&self) -> &[String] {
            self.sink.open_notes()
        }

        fn add_open_notes(&mut self, notes: &[String]) {
            self.sink.add_open_notes(notes);
        }

        fn frame_at_position(&self, position: i64) -> i64 {
            self.sink.frame_at_position(position)
        }

        fn submit(&mut self, frame_index: i64, frame: &[u8], layout: FrameLayout) -> Result<(), VideoSinkError> {
            let hash: String = Sha256::digest(frame).iter().map(|byte| format!("{byte:02X}")).collect();
            self.frames.lock().unwrap().push((frame_index, hash));
            self.sink.submit(frame_index, frame, layout)
        }

        fn accepts_cuda_frames(&self) -> bool {
            self.sink.accepts_cuda_frames()
        }

        fn submit_cuda_frame(&mut self, frame_index: i64, device_pointer: u64) -> Result<(), VideoSinkError> {
            self.sink.submit_cuda_frame(frame_index, device_pointer)
        }

        fn format_substitution(&self) -> Option<&FormatSubstitution> {
            self.sink.format_substitution()
        }

        fn finish(&mut self) -> Result<VideoSinkResult, VideoSinkError> {
            self.sink.finish()
        }

        fn dispose(&mut self) {
            self.sink.dispose();
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self.sink.as_any()
        }
    }

    pub(super) fn keeps_ffmpegs_encoder() -> bool {
        KEEP_FFMPEGS_ENCODER.with(Cell::get)
    }

    /// While it lives, the exports this thread runs keep FFmpeg's encoder.
    pub(crate) struct KeepFFmpegsEncoder(());

    impl KeepFFmpegsEncoder {
        pub(crate) fn on_this_thread() -> KeepFFmpegsEncoder {
            KEEP_FFMPEGS_ENCODER.with(|keep| keep.set(true));
            KeepFFmpegsEncoder(())
        }
    }

    impl Drop for KeepFFmpegsEncoder {
        fn drop(&mut self) {
            KEEP_FFMPEGS_ENCODER.with(|keep| keep.set(false));
        }
    }
}

/// The exceptions of the sink that the C# does not catch as `VideoSinkException`, as the errors
/// of this module.
fn from_sink_error(error: VideoSinkError) -> Error {
    match error {
        VideoSinkError::Canceled => Error::Cancelled,
        VideoSinkError::ArgumentOutOfRange(message) => Error::argument_out_of_range(message, "settings"),
        VideoSinkError::Argument(message) => Error::argument(message, "frame"),
        VideoSinkError::InvalidOperation(message) | VideoSinkError::ObjectDisposed(message) | VideoSinkError::Sink(message) => {
            Error::InvalidOperation(message)
        }
        VideoSinkError::NotSupported(message) => Error::NotSupported(message),
    }
}

// The H.273 codes of the tags a developed Cinema RAW clip can carry (RawColorDevelopment.GetDevelopedMediaInfo).
// None: a tag this encoder road does not write, so FFmpeg's encoder keeps the export.
pub(crate) fn get_primaries_code(tag: Option<&str>) -> Option<i32> {
    match tag {
        None => Some(2),
        Some("bt709") => Some(1),
        Some("bt2020") => Some(9),
        Some("smpte431") => Some(11),
        _ => None,
    }
}

/// The matrix code and range (`(MatrixCoefficients, FullRange)`) this encoder road writes for
/// these tags, or `None` when FFmpeg's encoder keeps the export: a range or matrix that is not
/// known, and with `limited_range_and_bt2020` false (`DOUBLEFISH_NVENC_COLOUR=0`; the C# default
/// is true) everything but full range with the BT.709 matrix.
pub(crate) fn get_sink_colour(tags: &OutputColorTags, limited_range_and_bt2020: bool) -> Option<(i32, bool)> {
    let matrix = get_matrix_code(tags.matrix.as_deref())?;
    let range = tags.range.as_deref();
    if matches!(range, Some("pc" | "tv")) && (limited_range_and_bt2020 || (range == Some("pc") && tags.matrix.as_deref() == Some("bt709"))) {
        Some((matrix, range == Some("pc")))
    } else {
        None
    }
}

// The two matrices YuvCode has; a developed clip carries "bt2020nc" in the BT.2020 colour space and "bt709" otherwise.
pub(crate) fn get_matrix_code(tag: Option<&str>) -> Option<i32> {
    match tag {
        Some("bt709") => Some(1),
        Some("bt2020nc") => Some(9),
        _ => None,
    }
}

pub(crate) fn get_transfer_code(tag: Option<&str>) -> Option<i32> {
    match tag {
        None => Some(2),
        Some("bt709") => Some(1),
        Some("smpte2084") => Some(16),
        Some("smpte428") => Some(17),
        Some("arib-std-b67") => Some(18),
        _ => None,
    }
}

/// `RunAsync`: develops, projects and encodes the frames in order, then closes the file and
/// disposes the sink.
///
/// - `transform_frame`: the processor remap of one G, B, R frame (with the stabilisation, when
///   there is one).
/// - `source_frame_bytes`, `output_frame_bytes`, `output_width_pixels`, `output_height_pixels`:
///   `resampler.SourceFrameBytes` and so on of the C# (the resampler itself is inside
///   `transform_frame` here).
/// - `select_frame`: told the source frame before it is projected (the stabilised export builds
///   that frame's map then, when it has a device projector).
/// - `yuv_matrix`: the matrix [`try_open_sink`] gave.
/// - `packing`: the verified packing of [`get_verified_raw_packing`], when the export has one.
/// - `device_project_yuv`: projects resident packed RGB16 or host G, B, R planes to the sink's
///   Y'CbCr layout using `yuv_matrix` or `packing`. A refused frame follows the existing host path.
///
/// Returns what the C# returns and, beside it, what the finished sink reports (the C# drops it).
///
/// Fails with `FFmpegFailed` when the encoder, the driver or the muxing FFmpeg failed, and with
/// [`Error::Cancelled`] when the token was cancelled; the muxing FFmpeg is gone then.
///
/// The C# starts a thread-pool thread for this; here the calling thread does the work.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    mut sink: Box<dyn VideoSink>,
    raw: &mut CinemaRawDevelopmentSession,
    transform_frame: &mut RawFrameTransform<'_>,
    source_frame_bytes: usize,
    output_frame_bytes: usize,
    output_width_pixels: i32,
    output_height_pixels: i32,
    first_frame: i64,
    last_frame_exclusive: i64,
    frames_per_second: f64,
    mut encoding_progress: Option<EncodingProgress<'_>>,
    cancellation_token: &CancellationToken,
    mut select_frame: Option<&mut dyn FnMut(i64) -> Result<()>>,
    yuv_matrix: Option<&[i64; 12]>,
    packing: Option<Packing444>,
    mut device_project_yuv: Option<&mut crate::gpu::ProjectFrame<'_>>,
) -> Result<(RawFramePipelineResult, VideoSinkResult)> {
    use crate::gpu::{ProjectionInput, YuvDestination, YuvProjection};

    let mut source_frame: Option<Vec<u8>> = None;
    let mut rgb_frame: Option<Vec<u8>> = None;
    let mut yuv_frame: Option<Vec<u8>> = None;
    let mut resident_frames = 0_i64;
    #[cfg(all(windows, feature = "gpu"))]
    let mut shared_frames = 0_i64;
    #[cfg(all(windows, feature = "gpu"))]
    let (mut shared_surface, transport_note) = if device_project_yuv.is_some() && sink.accepts_cuda_frames()
        && std::env::var("DOUBLEFISH_NVENC_INTEROP").as_deref() != Ok("0")
    {
        match open_shared_surface(sink.as_mut(), output_frame_bytes) {
            Ok(surface) => (Some(surface), None),
            Err(reason) => (None, Some(format!("Using the host YUV handoff: {reason}"))),
        }
    } else {
        (None, None)
    };
    let watch = Instant::now();
    let elapsed_seconds = || watch.elapsed().as_secs_f64().max(0.001);
    let mut encode = || -> std::result::Result<(RawFramePipelineResult, VideoSinkResult), RunError> {
        for frame in first_frame..last_frame_exclusive {
            throw_if_cancellation_requested(cancellation_token)?;
            let number = frame - first_frame;
            if let Some(select_frame) = select_frame.as_mut() {
                select_frame(frame)?;
            }

            let mut projection = YuvProjection::Unavailable;
            match device_project_yuv.as_mut() {
                Some(project_yuv) => {
                    let mut project = |input: ProjectionInput<'_>| {
                        #[cfg(all(windows, feature = "gpu"))]
                        let destination = match shared_surface.as_mut() {
                            Some(surface) => YuvDestination::Shared(surface),
                            None => YuvDestination::Host(yuv_frame.get_or_insert_with(|| vec![0_u8; output_frame_bytes])),
                        };
                        #[cfg(not(all(windows, feature = "gpu")))]
                        let destination = YuvDestination::Host(yuv_frame.get_or_insert_with(|| vec![0_u8; output_frame_bytes]));
                        projection = project_yuv(input, destination);
                        !matches!(projection, YuvProjection::Unavailable)
                    };
                    let resident = raw.read_planar_or_project(
                        frame,
                        || source_frame.get_or_insert_with(|| vec![0_u8; source_frame_bytes]).as_mut_slice(),
                        cancellation_token,
                        Some(&mut project),
                    )?;
                    resident_frames += i64::from(resident);
                    if !resident {
                        project(ProjectionInput::Planar(source_frame.as_deref().expect("host frame filled")));
                    }
                }
                None => {
                    let source_frame = source_frame.get_or_insert_with(|| vec![0_u8; source_frame_bytes]);
                    raw.read_planar_frame(frame, source_frame, cancellation_token)?;
                }
            };
            match projection {
                YuvProjection::Host => sink.submit(number, yuv_frame.as_deref().expect("projected host YUV"), FrameLayout::Planar16)?,
                #[cfg(all(windows, feature = "gpu"))]
                YuvProjection::Shared(ready) => {
                    let ready = ready.map_err(|error| VideoSinkError::Sink(format!("Publishing the projected YUV frame failed: {error}")))?;
                    sink.submit_vulkan_frame(number, ready)?;
                    shared_frames += 1;
                }
                YuvProjection::Unavailable => {
                    let rgb_frame = rgb_frame.get_or_insert_with(|| vec![0_u8; output_frame_bytes]);
                    transform_frame(source_frame.as_deref().expect("host frame filled"), rgb_frame)?;
                    let output: &[u8] = match &packing {
                        Some(native_packing) => {
                            yuv_code::from_planar_rgb_to_444(
                                rgb_frame,
                                output_width_pixels,
                                output_height_pixels,
                                native_packing.matrix_coefficients(),
                                native_packing.full_range(),
                                cancellation_token,
                                true,
                            )?;
                            rgb_frame
                        }
                        None => {
                            let yuv_frame = yuv_frame.get_or_insert_with(|| vec![0_u8; output_frame_bytes]);
                            yuv_code::from_planar_rgb(
                                rgb_frame,
                                yuv_frame,
                                output_width_pixels,
                                output_height_pixels,
                                yuv_matrix.unwrap_or(yuv_code::bt709_full_range_10()),
                            )?;
                            yuv_frame
                        }
                    };
                    sink.submit(number, output, FrameLayout::Planar16)?;
                }
            }

            if let Some(encoding_progress) = encoding_progress.as_mut() {
                encoding_progress(&FFmpegProgressSnapshot {
                    frame: number + 1,
                    fps: (number + 1) as f64 / elapsed_seconds(),
                    out_time: TimeSpan::from_seconds((number + 1) as f64 / frames_per_second),
                    is_end: false,
                });
            }
        }

        let frames = last_frame_exclusive - first_frame;
        let mut sink_result = sink.finish()?;
        sink_result.notes.push(format!("RAW frames projected from GPU-resident RGB16: {resident_frames}/{frames}"));
        #[cfg(all(windows, feature = "gpu"))]
        {
            sink_result.notes.push(format!("YUV frames submitted to NVENC through Vulkan/CUDA interop: {shared_frames}/{frames}"));
            sink_result.notes.extend(transport_note.iter().cloned());
        }
        if let Some(encoding_progress) = encoding_progress.as_mut() {
            encoding_progress(&FFmpegProgressSnapshot {
                frame: frames,
                fps: frames as f64 / elapsed_seconds(),
                out_time: TimeSpan::from_seconds(frames as f64 / frames_per_second),
                is_end: true,
            });
        }

        Ok((
            RawFramePipelineResult { encoder: FFmpegRunResult { exit_code: 0, standard_error: String::new() }, frames_written: frames },
            sink_result,
        ))
    };
    let outcome = encode();

    // `finally`. Before the caller deletes the partial file: the muxing FFmpeg must have let go of it.
    sink.dispose();
    drop(sink);
    match outcome {
        Ok(result) => Ok(result),
        Err(RunError::Other(error)) => Err(error),

        // `catch (VideoSinkException error)`.
        Err(RunError::Sink(VideoSinkError::Sink(message))) => {
            throw_if_cancellation_requested(cancellation_token)?;
            Err(ffmpeg_errors::failed(encoder_failure_message(EncoderPlatform::current()), 1, message))
        }
        Err(RunError::Sink(other)) => Err(from_sink_error(other)),
    }
}

/// The message of the `FFmpegFailedException` of [`run`]. The C# names the NVIDIA encoder; on
/// macOS the sink is not that one.
pub(crate) fn encoder_failure_message(platform: EncoderPlatform) -> &'static str {
    match platform {
        EncoderPlatform::Nvidia => "The clip could not be encoded and written with the NVIDIA encoder.",
        EncoderPlatform::VideoToolbox => "The clip could not be encoded and written with the VideoToolbox encoder.",
    }
}

/// What the loop of [`run`] fails with: a sink's error (told apart as the C# `catch` does) or
/// anything else.
enum RunError {
    Sink(VideoSinkError),
    Other(Error),
}

impl From<VideoSinkError> for RunError {
    fn from(error: VideoSinkError) -> RunError {
        RunError::Sink(error)
    }
}

impl<E: Into<Error>> From<E> for RunError {
    fn from(error: E) -> RunError {
        RunError::Other(error.into())
    }
}
