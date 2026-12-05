//! Port of `src/DoubleFish.Core/Sink/VideoSink.cs`: the sink kinds, the settings record, the result, the error,
//! the `VideoSink` base class with what its implementations share, and `SubmissionOrder`.
//!
//! `VideoSink.Open` follows the copy of this file in `modules/DoubleFish.RawPipeline` (the two ffmpeg kinds are
//! part of the port; Core's C# left them out), and knows the macOS kind.

use std::any::Any;
use std::fmt;

use crate::support::dotnet_text::{format_double_custom, is_null_or_white_space};
use crate::CancellationToken;

use super::ffmpeg_locator::FFmpegLocator;
use super::ffmpeg_sinks::{FFmpegChunkedSink, FFmpegPipeSink};
use super::video_toolbox::VideoToolboxCodec;

/// How the frames reach the encoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum VideoSinkKind {
    /// The fastest route that opens on this machine. Windows: [`Self::NvencCuda`], else
    /// [`Self::NvencSystemMemory`], else [`Self::FFmpegPipe`]. macOS: [`Self::VideoToolboxPipe`].
    #[default]
    Auto,

    /// One ffmpeg process with hevc_nvenc; raw frames through its standard input. The baseline.
    FFmpegPipe,

    /// Several ffmpeg/hevc_nvenc processes, each fed one run of whole GOPs; the elementary streams are joined without re-encoding.
    FFmpegChunked,

    /// The NVIDIA encoder API in this process, frames copied into the encoder's system-memory input buffers.
    NvencSystemMemory,

    /// The NVIDIA encoder API in this process, frames in CUDA device memory (uploaded here, or handed over as device pointers).
    NvencCuda,

    /// Not in the C#. macOS: one ffmpeg process with a VideoToolbox encoder (hardware only); raw frames through
    /// its standard input. See [`VideoSinkSettings::video_toolbox_codec`].
    VideoToolboxPipe,
}

/// The layout of one Y'CbCr 4:4:4 frame handed to [`VideoSink::submit`]. All little-endian.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FrameLayout {
    /// Three planes (Y, Cb, Cr) of 16-bit words, the 10-bit code in the HIGH ten bits (code << 6; lower bits ignored). FFmpeg "yuv444p16le". 6 bytes per pixel.
    Planar16,

    /// Three planes (Y, Cb, Cr) of 16-bit words holding the 10-bit code 0..1023. FFmpeg "yuv444p10le". 6 bytes per pixel.
    Planar10,

    /// One 32-bit word per pixel: Cb in bits 0..9, Y in bits 10..19, Cr in bits 20..29. FFmpeg "xv30le". 4 bytes per pixel.
    PackedXv30,
}

/// Everything a sink needs to know. Sizes in pixels; the codec is HEVC 4:4:4 10-bit (Range Extensions), no
/// B-frames, wherever the hardware encodes that (see [`FormatSubstitution`] for where it does not).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VideoSinkSettings {
    pub(crate) width: i32,

    pub(crate) height: i32,

    pub(crate) frame_rate_numerator: i32,

    pub(crate) frame_rate_denominator: i32,

    /// The MP4 file to write. The sink writes exactly this path; a caller that wants a ".partial" name passes it and renames after [`VideoSink::finish`].
    pub(crate) output_path: String,

    pub(crate) kind: VideoSinkKind,

    pub(crate) cuda_device_ordinal: Option<i32>,

    /// Distance of the key frames (every one an IDR picture with parameter sets, so that GOPs can be encoded apart and joined).
    pub(crate) gop_frames: i32,

    /// NVENC preset 1..7 (p1 fastest .. p7 best).
    pub(crate) preset: i32,

    /// Average bit rate in Mbit/s (VBR). `None` = constant QP [`Self::constant_qp`].
    pub(crate) bitrate_mbps: Option<f64>,

    /// Peak bit rate in Mbit/s; `None` = 1.25 x the average. The encoder refuses to open when it is above what the HEVC level allows (2000 Mbit/s at level 6.2, high tier, 4:4:4 10-bit).
    pub(crate) max_bitrate_mbps: Option<f64>,

    /// Rate-control buffer in Mbit. `None` = the NVENC sinks leave it to the driver (measured: a 3 s export at 2000 Mbit/s
    /// then averages 2007 Mbit/s, the reference file 2005); the ffmpeg sinks must name one and use one second at the
    /// peak rate (the same 3 s then average 2306 Mbit/s).
    pub(crate) vbv_buffer_megabits: Option<f64>,

    pub(crate) constant_qp: i32,

    /// HEVC level as level_idc (30 x the level: 183 = 6.1, 186 = 6.2); `None` = the encoder chooses the lowest that fits (6.1 for 8192 x 4096 at 59.94 fps; the reference files say 6.2).
    pub(crate) hevc_level_idc: Option<i32>,

    pub(crate) lossless: bool,

    /// Colour tags written into the stream: full range and the matrix (1 = BT.709); transfer and primaries stay unspecified.
    pub(crate) full_range: bool,

    pub(crate) matrix_coefficients: i32,

    /// Colour primaries the NVENC and VideoToolbox sinks write into the stream, as the H.273 code (1 = BT.709, 11 = DCI-P3); 2 = unspecified.
    pub(crate) colour_primaries: i32,

    /// Transfer characteristics the NVENC and VideoToolbox sinks write into the stream, as the H.273 code (1 = BT.709, 17 = SMPTE 428); 2 = unspecified.
    pub(crate) transfer_characteristics: i32,

    /// Encoders working side by side: NVENC sessions ([`VideoSinkKind::NvencCuda`], [`VideoSinkKind::NvencSystemMemory`])
    /// or ffmpeg processes ([`VideoSinkKind::FFmpegChunked`]). 0 = the sink's default (1 session; 2 processes).
    /// With more than one, frames must be submitted in the order [`VideoSink::frame_at_position`] gives.
    pub(crate) parallelism: i32,

    /// Number of frames that will be submitted; needed by [`VideoSinkKind::FFmpegChunked`] (to cut the ranges), optional otherwise.
    pub(crate) frame_count: Option<i64>,

    /// ffmpeg input options placed after the video input of the muxing command, for example `-ss 11.46 -t 3.003 -vn -i clip.CRM` for the sound.
    pub(crate) mux_input_arguments: Vec<String>,

    /// ffmpeg options after `-map 0:v`: audio maps, filters and audio codec. Empty = `-an`.
    pub(crate) mux_map_arguments: Vec<String>,

    /// ffmpeg output options placed before the output file: `-tag:v hvc1 -brand mp42 -video_track_timescale 60000 -timecode ...`.
    pub(crate) mux_output_arguments: Vec<String>,

    pub(crate) ffmpeg_path: String,

    /// ffmpeg's muxer name for the output file: "mp4" or "mov".
    pub(crate) container_format: String,

    /// NVENC split-frame encoding (one picture on several encoder engines, frames still submitted in order):
    /// `None` = the sink's default (forced on 2 engines when there is one session, the GPU reports two engines and the
    /// picture is UHD or larger; else the driver's choice), 0 = off, 1 = the driver decides, 2 or 3 = forced on that many.
    pub(crate) split_encode: Option<i32>,

    /// Input buffers per NVENC session (frames that may be in the encoder at once). 201 MB each at 8192 x 4096.
    pub(crate) buffers_per_session: i32,

    /// The most encoded video, in MiB, that the NVENC kinds keep in memory for a muxing writer that is slower than the
    /// encoder. Above it [`VideoSink::submit`] blocks until the writer has caught up (back-pressure), so the
    /// memory of the sink is bounded by this plus the pictures still inside the encoder (at most
    /// [`Self::buffers_per_session`] per session; with several sessions also one group of GOPs, which has to be
    /// submitted out of order). 256 MiB is one second of video at 2000 Mbit/s. The ffmpeg kinds queue no encoded video.
    pub(crate) max_queued_megabytes: i32,

    /// The part of [`Self::vbv_buffer_megabits`], 0..1, handed to the encoder as its initial buffer delay (NVENC
    /// kinds, VBR only; needs the buffer size). `None` or 0 = the driver's default. Measured where this sink was
    /// developed (one encoder engine, VBR, 2000 Mbit/s target; not repeated for Core): a named buffer with 1 here takes away the quality dip of the second and third picture that one encoder engine
    /// shows with the driver's defaults, and makes the first second of the file about 14 % larger.
    pub(crate) vbv_initial_fullness: Option<f64>,

    /// NVENC kinds: how long, in seconds, the muxing writer (the ffmpeg that writes the MP4) may take no data at all
    /// while [`VideoSink::submit`] or [`VideoSink::finish`] waits for it. After that the writer is
    /// ended and the waiting call fails with [`VideoSinkError::Sink`]; the sink has failed. In
    /// [`VideoSink::finish`] it also covers the time after the last picture was handed over: an ffmpeg that
    /// then uses no processor time, reads and writes nothing and leaves the size of the output file as it is for this
    /// long (ffmpeg and every process below it are looked at together). A writer that is
    /// merely slow never trips it (progress is counted per MiB taken). Default 60; `None` = wait for as long as it
    /// takes (only a cancel ends the wait then). The ffmpeg kinds do not have it.
    pub(crate) writer_stall_timeout_seconds: Option<f64>,

    /// Not in the C#. [`VideoSinkKind::VideoToolboxPipe`]: which VideoToolbox encoder. HEVC is the default; it is
    /// encoded as 4:2:2 or 4:2:0 10-bit (the hardware has no 4:4:4 HEVC), and the sink says so
    /// ([`VideoSink::format_substitution`]). ProRes 4444 keeps the full chroma and needs the "mov" container.
    pub(crate) video_toolbox_codec: VideoToolboxCodec,

    /// Not in the C#. [`VideoSinkKind::VideoToolboxPipe`] without a bit rate: VideoToolbox's constant quality, 1..100
    /// (100 best). `None` = derived from [`Self::constant_qp`] (see `video_toolbox::quality_for`).
    pub(crate) video_toolbox_quality: Option<i32>,
}

impl Default for VideoSinkSettings {
    fn default() -> VideoSinkSettings {
        VideoSinkSettings {
            width: 0,
            height: 0,
            frame_rate_numerator: 0,
            frame_rate_denominator: 0,
            output_path: String::new(),
            kind: VideoSinkKind::Auto,
            cuda_device_ordinal: None,
            gop_frames: 15,
            preset: 4,
            bitrate_mbps: None,
            max_bitrate_mbps: None,
            vbv_buffer_megabits: None,
            constant_qp: 14,
            hevc_level_idc: None,
            lossless: false,
            full_range: true,
            matrix_coefficients: 1,
            colour_primaries: 2,
            transfer_characteristics: 2,
            parallelism: 0,
            frame_count: None,
            mux_input_arguments: Vec::new(),
            mux_map_arguments: Vec::new(),
            mux_output_arguments: Vec::new(),
            ffmpeg_path: "ffmpeg".to_string(),
            container_format: "mp4".to_string(),
            split_encode: None,
            buffers_per_session: 4,
            max_queued_megabytes: 256,
            vbv_initial_fullness: None,
            writer_stall_timeout_seconds: Some(60.0),
            video_toolbox_codec: VideoToolboxCodec::Hevc,
            video_toolbox_quality: None,
        }
    }
}

impl VideoSinkSettings {
    /// Bytes of one frame in the given layout. Like the C# `checked` product, it does not wrap: a size that does
    /// not fit 31 bits is a panic (validated settings stay far below).
    pub(crate) fn bytes_per_frame(&self, layout: FrameLayout) -> usize {
        let bytes = self
            .width
            .checked_mul(self.height)
            .and_then(|pixels| pixels.checked_mul(if layout == FrameLayout::PackedXv30 { 4 } else { 6 }))
            .expect("the frame size overflows 31 bits");
        bytes.max(0) as usize
    }

    pub(crate) fn frame_rate_text(&self) -> String {
        format!("{}/{}", self.frame_rate_numerator, self.frame_rate_denominator)
    }

    /// Fails with [`VideoSinkError::ArgumentOutOfRange`] when a setting is outside its range.
    pub(crate) fn validate(&self) -> Result<(), VideoSinkError> {
        fn check(ok: bool, message: impl FnOnce() -> String) -> Result<(), VideoSinkError> {
            if ok {
                Ok(())
            } else {
                Err(VideoSinkError::ArgumentOutOfRange(format!("{} (Parameter 'settings')", message())))
            }
        }

        let (width, height) = (self.width, self.height);
        check((144..=8192).contains(&width) && (144..=8192).contains(&height) && width % 2 == 0 && height % 2 == 0, || {
            format!("The frame size {width} x {height} is outside 144..8192 or odd.")
        })?;
        check(self.frame_rate_numerator > 0 && self.frame_rate_denominator > 0, || "The frame rate must be positive.".to_string())?;
        check(self.gop_frames >= 1, || "The key-frame distance must be at least 1.".to_string())?;
        check((1..=7).contains(&self.preset), || "The NVENC preset must be 1..7.".to_string())?;
        check(self.bitrate_mbps.is_none_or(|rate| rate.is_finite() && rate > 0.0 && rate <= 2147.0), || {
            "The bit rate must be between 0 and 2147 Mbit/s.".to_string()
        })?;
        check(
            self.max_bitrate_mbps.is_none_or(|peak| peak.is_finite() && peak >= self.bitrate_mbps.unwrap_or(0.0) && peak <= 2147.0),
            || "The peak bit rate must be at least the average and at most 2147 Mbit/s.".to_string(),
        )?;
        check((0..=51).contains(&self.constant_qp), || "The constant QP must be 0..51.".to_string())?;
        check((0..=8).contains(&self.parallelism), || "The parallelism must be 0..8.".to_string())?;
        check((1..=16).contains(&self.buffers_per_session), || "The buffers per session must be 1..16.".to_string())?;
        check(self.frame_count.is_none_or(|count| count >= 1), || "The frame count must be at least 1.".to_string())?;
        check((1..=1 << 20).contains(&self.max_queued_megabytes), || "The queue limit must be 1 MiB .. 1 TiB.".to_string())?;
        check(
            self.vbv_initial_fullness.is_none_or(|fullness| (0.0..=1.0).contains(&fullness) && self.vbv_buffer_megabits.is_some()),
            || "The initial buffer fullness must be 0..1 and needs a buffer size.".to_string(),
        )?;
        check(self.vbv_buffer_megabits.is_none_or(|buffer| buffer.is_finite() && buffer > 0.0 && buffer <= 4294.0), || {
            "The rate-control buffer must be between 0 and 4294 Mbit.".to_string()
        })?;
        check(
            self.writer_stall_timeout_seconds.is_none_or(|seconds| seconds.is_finite() && (0.1..=86400.0).contains(&seconds)),
            || "The stall timeout of the writer must be 0.1 .. 86400 s, or null for none.".to_string(),
        )?;

        // Not in the C#: the setting of the macOS kind.
        check(self.video_toolbox_quality.is_none_or(|quality| (1..=100).contains(&quality)), || {
            "The VideoToolbox quality must be 1..100.".to_string()
        })?;

        check(!is_null_or_white_space(Some(&self.output_path)), || "An output path is needed.".to_string())
    }
}

/// Not in the C#: the sink encodes something else than HEVC 4:4:4 10-bit, because the hardware encoder of this
/// machine has no such format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FormatSubstitution {
    /// What the frames are: "HEVC 4:4:4 10-bit".
    pub(crate) requested: String,

    /// What is written, for example "HEVC 4:2:2 10-bit (hevc_videotoolbox, p210le)".
    pub(crate) used: String,

    /// Why, in words.
    pub(crate) reason: String,
}

/// What a finished sink reports.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VideoSinkResult {
    pub(crate) frames: i64,

    /// Bytes of the video elementary stream (0 when ffmpeg encoded and muxed in one step).
    pub(crate) video_bytes: i64,

    /// First submit to the end of [`VideoSink::finish`], seconds.
    pub(crate) seconds: f64,

    /// Time the submitting thread spent inside [`VideoSink::submit`] (copy / upload / pipe write and waiting for a free buffer), seconds.
    pub(crate) submit_seconds: f64,

    /// From the last submit to the finished file (flush, join, mux), seconds.
    pub(crate) finish_seconds: f64,

    pub(crate) description: String,

    pub(crate) commands: Vec<String>,

    pub(crate) notes: Vec<String>,

    /// The most encoded video that waited in memory for the muxing writer at one time, bytes (NVENC kinds; 0 otherwise).
    pub(crate) peak_queued_bytes: i64,

    /// Time [`VideoSink::submit`] was held back because the queue for the muxing writer was full, seconds (part of [`Self::submit_seconds`]).
    pub(crate) back_pressure_seconds: f64,

    /// Not in the C#: `Some` when the file does not hold HEVC 4:4:4 10-bit (the VideoToolbox kind).
    pub(crate) substitution: Option<FormatSubstitution>,
}

/// What the sinks fail with. The cases are the C# exception types.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum VideoSinkError {
    /// `VideoSinkException`: a sink failed: the encoder, the driver, or ffmpeg. The message carries what they said.
    Sink(String),

    /// `OperationCanceledException`: the token given to [`open`] was cancelled.
    Canceled,

    /// `ArgumentOutOfRangeException`: a setting outside its range.
    ArgumentOutOfRange(String),

    /// `ArgumentException`: a frame of the wrong size.
    Argument(String),

    /// `InvalidOperationException`: a frame out of order, or a call after [`VideoSink::finish`].
    InvalidOperation(String),

    /// `ObjectDisposedException` (an `InvalidOperationException` in .NET): a call on a sink that was finished or disposed.
    ObjectDisposed(String),

    /// `NotSupportedException`.
    NotSupported(String),
}

impl VideoSinkError {
    /// True for what C# catches as `InvalidOperationException` (which `ObjectDisposedException` derives from).
    pub(crate) fn is_invalid_operation(&self) -> bool {
        matches!(self, VideoSinkError::InvalidOperation(_) | VideoSinkError::ObjectDisposed(_))
    }

    /// `Exception.Message`.
    pub(crate) fn message(&self) -> &str {
        match self {
            VideoSinkError::Canceled => "The operation was canceled.",
            VideoSinkError::Sink(message)
            | VideoSinkError::ArgumentOutOfRange(message)
            | VideoSinkError::Argument(message)
            | VideoSinkError::InvalidOperation(message)
            | VideoSinkError::ObjectDisposed(message)
            | VideoSinkError::NotSupported(message) => message,
        }
    }
}

impl fmt::Display for VideoSinkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message())
    }
}

impl std::error::Error for VideoSinkError {}

/// Takes finished Y'CbCr 4:4:4 10-bit frames and writes an HEVC MP4. One thread submits; frame numbers start at 0.
/// ```text
/// let mut sink = sink::open(&settings, &cancellation)?;
/// for p in 0..count { let n = sink.frame_at_position(p); sink.submit(n, frame_n, FrameLayout::Planar16)?; }
/// let result = sink.finish()?;      // the file is complete and closed
/// ```
/// The output is always in frame order, whatever the submission order. [`Self::submit`] blocks while the encoder
/// or the muxing writer is behind, so memory is bounded: raw frames by [`VideoSinkSettings::buffers_per_session`],
/// encoded video waiting for the writer by [`VideoSinkSettings::max_queued_megabytes`]. An output path that
/// cannot be written is refused by [`open`]. A failure of the encoder, the driver or ffmpeg (also an ffmpeg
/// that is killed or ends by itself) surfaces as [`VideoSinkError::Sink`] from the next [`Self::submit`] or
/// from [`Self::finish`]; cancelling the token given to [`open`] makes them fail with
/// [`VideoSinkError::Canceled`], for every kind. Submitting more or fewer frames than
/// [`VideoSinkSettings::frame_count`] says, or calling [`Self::finish`] twice, is an error.
/// Dropping the sink (or [`Self::dispose`]) without [`Self::finish`] stops everything; the NVENC kinds then remove
/// the unfinished output file (also at once when the token is cancelled), the ffmpeg kinds leave a broken or
/// missing file for the caller to delete. On the NVENC kinds a cancel is honoured within a second also while
/// [`Self::finish`] waits for a muxing writer that is behind, and a writer that takes nothing for
/// [`VideoSinkSettings::writer_stall_timeout_seconds`] fails the sink instead of holding it for ever.
/// What the sink does not do: sound beyond passing the caller's ffmpeg arguments on, the VR180
/// boxes, the final rename.
pub(crate) trait VideoSink: Send {
    /// What was opened, in words.
    fn description(&self) -> String;

    /// Why a faster kind was passed over (only with [`VideoSinkKind::Auto`]).
    fn open_notes(&self) -> &[String];

    /// `OpenNotes.AddRange`.
    fn add_open_notes(&mut self, notes: &[String]);

    /// The frame number to submit as the `position`-th frame. The identity for sinks with one encoder;
    /// with several, the order that keeps all of them fed (frames of different GOP runs interleaved).
    /// Submitting in another order is an error.
    fn frame_at_position(&self, position: i64) -> i64 {
        position
    }

    /// Hands over frame `frame_index`. The bytes are copied before the call returns; the buffer can be reused at once.
    fn submit(&mut self, frame_index: i64, frame: &[u8], layout: FrameLayout) -> Result<(), VideoSinkError>;

    /// True when [`Self::submit_cuda_frame`] can be used (the sink encodes from CUDA device memory).
    fn accepts_cuda_frames(&self) -> bool {
        false
    }

    /// Hands over a frame that already lies in CUDA device memory of the device's PRIMARY context, in
    /// [`FrameLayout::Planar16`] layout with rows of exactly width x 2 bytes (three planes one after the other,
    /// width x height x 6 bytes). It is copied device-to-device before the call returns.
    fn submit_cuda_frame(&mut self, _frame_index: i64, _device_pointer: u64) -> Result<(), VideoSinkError> {
        Err(VideoSinkError::NotSupported("This sink does not take CUDA frames.".to_string()))
    }

    /// Imports the projector's dedicated Vulkan allocation and timeline into the encoder's primary CUDA
    /// context. Call before publishing the first frame. An unsupported import can use host submission instead.
    #[cfg(all(windows, feature = "gpu"))]
    fn prepare_vulkan_surface(&mut self, _surface: &doublefish_gpu::CudaInteropDescriptor) -> Result<(), VideoSinkError> {
        Err(VideoSinkError::NotSupported("This sink does not import Vulkan frames.".to_string()))
    }

    /// Consumes a published frame at the odd timeline value `ready_value`. Success releases the surface
    /// at `ready_value + 1` and submits an encoder-owned copy. Failure terminates this export.
    #[cfg(all(windows, feature = "gpu"))]
    fn submit_vulkan_frame(&mut self, _frame_index: i64, _ready_value: u64) -> Result<(), VideoSinkError> {
        Err(VideoSinkError::NotSupported("This sink does not import Vulkan frames.".to_string()))
    }

    /// Not in the C#: `Some` when the sink writes something else than HEVC 4:4:4 10-bit; known as soon as the sink is open.
    fn format_substitution(&self) -> Option<&FormatSubstitution> {
        None
    }

    /// Waits for every frame, closes the file and returns the figures. After it only [`Self::dispose`] may be called.
    fn finish(&mut self) -> Result<VideoSinkResult, VideoSinkError>;

    /// `Dispose()`. Also runs when the sink is dropped; calling it twice is harmless.
    fn dispose(&mut self);

    /// For the callers (tests) that need the implementation behind the trait.
    fn as_any(&self) -> &dyn Any;
}

/// Opens the sink named by [`VideoSinkSettings::kind`]; [`VideoSinkKind::Auto`] falls back along NVENC CUDA, NVENC
/// system memory, ffmpeg pipe on Windows, and is the VideoToolbox pipe on macOS.
///
/// Fails with [`VideoSinkError::Sink`] when the requested kind cannot be opened on this machine, or the output
/// path cannot be written.
pub(crate) fn open(settings: &VideoSinkSettings, cancellation: &CancellationToken) -> Result<Box<dyn VideoSink>, VideoSinkError> {
    settings.validate()?;
    if cancellation.is_cancellation_requested() {
        return Err(VideoSinkError::Canceled);
    }

    FFmpegLocator::check_output_writable(&settings.output_path)?;
    let on_macos = cfg!(target_os = "macos");
    match settings.kind {
        VideoSinkKind::FFmpegPipe | VideoSinkKind::FFmpegChunked if on_macos => Err(VideoSinkError::Sink(format!(
            "The sink kind {:?} encodes with hevc_nvenc, which macOS does not have; use VideoToolboxPipe (or Auto).",
            settings.kind
        ))),
        VideoSinkKind::FFmpegPipe => Ok(Box::new(FFmpegPipeSink::new(settings, cancellation))),
        VideoSinkKind::FFmpegChunked => Ok(Box::new(FFmpegChunkedSink::new(settings, cancellation)?)),
        VideoSinkKind::NvencCuda => open_nvenc(settings, true, cancellation),
        VideoSinkKind::NvencSystemMemory => open_nvenc(settings, false, cancellation),
        VideoSinkKind::VideoToolboxPipe => open_video_toolbox(settings, cancellation),
        VideoSinkKind::Auto if on_macos => open_video_toolbox(settings, cancellation),
        VideoSinkKind::Auto => {
            let mut reasons: Vec<String> = Vec::new();
            for cuda in [true, false] {
                match open_nvenc(settings, cuda, cancellation) {
                    Ok(mut sink) => {
                        sink.add_open_notes(&reasons);
                        return Ok(sink);
                    }
                    Err(VideoSinkError::Sink(message)) => {
                        reasons.push(format!("{} not used: {message}", if cuda { "NVENC from CUDA memory" } else { "NVENC from system memory" }));
                    }
                    Err(other) => return Err(other),
                }
            }

            let mut pipe = FFmpegPipeSink::new(settings, cancellation);
            pipe.add_open_notes(&reasons);
            Ok(Box::new(pipe))
        }
    }
}

#[cfg(windows)]
fn open_nvenc(settings: &VideoSinkSettings, cuda: bool, cancellation: &CancellationToken) -> Result<Box<dyn VideoSink>, VideoSinkError> {
    Ok(Box::new(super::nvenc_sink::NvencSink::new(settings, cuda, cancellation)?))
}

#[cfg(not(windows))]
fn open_nvenc(_settings: &VideoSinkSettings, _cuda: bool, _cancellation: &CancellationToken) -> Result<Box<dyn VideoSink>, VideoSinkError> {
    Err(VideoSinkError::Sink("The NVIDIA encoder library (nvEncodeAPI64.dll) is not available on this machine: it exists on Windows only.".to_string()))
}

fn open_video_toolbox(settings: &VideoSinkSettings, cancellation: &CancellationToken) -> Result<Box<dyn VideoSink>, VideoSinkError> {
    if !cfg!(target_os = "macos") {
        return Err(VideoSinkError::Sink("The sink kind VideoToolboxPipe needs macOS: VideoToolbox is Apple's encoder interface.".to_string()));
    }

    Ok(Box::new(FFmpegPipeSink::new_video_toolbox(settings, cancellation)?))
}

// ---- shared by the implementations ----

/// ffmpeg options for hevc_nvenc that say what the settings say (used by the two ffmpeg sinks).
pub(crate) fn ffmpeg_nvenc_arguments(s: &VideoSinkSettings) -> Vec<String> {
    let mut a: Vec<String> = [
        "-c:v", "hevc_nvenc", "-profile:v", "rext", "-pix_fmt", "yuv444p16le",
        "-preset", &format!("p{}", s.preset), "-tune", if s.lossless { "lossless" } else { "hq" },
        "-g", &s.gop_frames.to_string(), "-bf", "0", "-tier", "high", "-forced-idr", "1",
        "-rc-lookahead", "0", "-spatial-aq", "0", "-temporal-aq", "0",
    ]
    .iter()
    .map(|text| text.to_string())
    .collect();
    if let Some(level) = s.hevc_level_idc {
        a.extend(["-level".to_string(), format_double_custom(f64::from(level) / 30.0, 1)]);
    }

    if s.lossless {
    } else if let Some(mbps) = s.bitrate_mbps {
        // The buffer is named (one second at the peak rate): left to ffmpeg it becomes twice the average, which
        // overflows 31 bits above 1073 Mbit/s and makes the encoder refuse to open ("Invalid Level").
        let peak = f64::min(s.max_bitrate_mbps.unwrap_or(mbps * 1.25), 2147.0);
        a.extend(
            ["-rc", "vbr", "-b:v", &megabits(mbps), "-maxrate", &megabits(peak), "-bufsize", &megabits(f64::min(s.vbv_buffer_megabits.unwrap_or(peak), 2147.0))]
                .iter()
                .map(|text| text.to_string()),
        );
    } else {
        a.extend(["-rc".to_string(), "constqp".to_string(), "-qp".to_string(), s.constant_qp.to_string()]);
    }

    a.extend(["-color_range", if s.full_range { "pc" } else { "tv" }, "-colorspace", matrix_name(s.matrix_coefficients)].iter().map(|text| text.to_string()));
    a
}

pub(crate) fn megabits(mbps: f64) -> String {
    format_double_custom(mbps, 3) + "M"
}

pub(crate) fn matrix_name(coefficients: i32) -> &'static str {
    match coefficients {
        1 => "bt709",
        5 | 6 => "smpte170m",
        9 => "bt2020nc",
        _ => "unknown",
    }
}

pub(crate) fn pixel_format_name(layout: FrameLayout) -> &'static str {
    match layout {
        FrameLayout::Planar16 => "yuv444p16le",
        FrameLayout::Planar10 => "yuv444p10le",
        FrameLayout::PackedXv30 => "xv30le",
    }
}

pub(crate) fn quote(arguments: &[String]) -> String {
    arguments
        .iter()
        .map(|a| if a.is_empty() || a.chars().any(|c| matches!(c, ' ' | ';' | '[' | '|')) { format!("\"{a}\"") } else { a.clone() })
        .collect::<Vec<String>>()
        .join(" ")
}

/// The orders in which frames are submitted when several encoders work side by side.
pub(crate) struct SubmissionOrder;

impl SubmissionOrder {
    /// Whole GOPs dealt out in turn to `encoders` encoders (GOP g goes to encoder g mod encoders).
    /// Order: groups of that many GOPs; inside a group the frames of its GOPs alternate, so every encoder gets its
    /// own frames in rising order and none waits for a whole GOP of another.
    pub(crate) fn interleaved_gops(frames: i64, gop: i32, encoders: i32) -> Vec<i64> {
        let mut order = Vec::with_capacity(frames.max(0) as usize);
        let group = i64::from(encoders) * i64::from(gop);
        let mut start = 0_i64;
        while start < frames {
            for i in 0..gop {
                for e in 0..encoders {
                    let frame = start + (i64::from(e) * i64::from(gop)) + i64::from(i);
                    if frame < frames {
                        order.push(frame);
                    }
                }
            }

            start += group;
        }

        order
    }

    /// Consecutive runs of `run_length` frames, one encoder each: the i-th frames of all runs, then the next.
    pub(crate) fn interleaved_runs(frames: i64, run_length: i64) -> Vec<i64> {
        let mut order = Vec::with_capacity(frames.max(0) as usize);
        for i in 0..run_length {
            let mut first = 0_i64;
            while first < frames {
                if first + i < frames {
                    order.push(first + i);
                }

                first += run_length;
            }
        }

        order
    }
}
