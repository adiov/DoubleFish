//! Not a port of a C# file: how the Corrections folder reaches the Cinema RAW Light classes of the
//! FFmpeg folder.
//!
//! The analysis of a Cinema RAW Light clip reads its frames through three C# classes of the
//! FFmpeg folder: `CinemaRawFullDevelopmentSession`, `CinemaRawDevelopmentSession` and the
//! instance side of `CinemaRawFrameSource`. Each has a trait here that says only "give me this
//! frame in this layout", with the members the Corrections folder calls and nothing else, and
//! [`CinemaRawSessions`] stands for their static members and constructors, with exactly the
//! arguments the Corrections folder passes.
//!
//! [`FFmpegSessions`] is the classes themselves, and the one the public entry points
//! (`automatic_parallax::estimate_for`, `automatic_stabilization::analyze*`) use; they have the
//! parameters of the C#. The traits stay inside the crate for the tests: a real clip reaches only
//! the roads its camera takes (an EOS R5 C clip is developed in this process), while the tests of
//! `tests/*_seams_oracle_tests.rs` hand out frames of their own to compare the reduced
//! development, the external decoder, the green plane of the Bayer samples, the R5 Mark II
//! tracking and the failures of each with numbers the C# engine wrote.
//
// GPU seam: doublefish-gpu: the members of `CinemaRawFullDevelopmentSession` that keep a frame in
// device memory (`TryDevelopAsync(..., keepOnDevice: true)`, `DeviceFrame`) are, with
// `CudaStabilizationLuma.TryRead`, one member here: `try_develop_stabilization_luma`.
// `StabilizationLuma` is its only user in this folder (see `stabilization_luma`).

use super::Result;
use crate::api::{ColorTransform, MediaInfo, RawDevelopmentSettings};
use crate::ffmpeg::cinema_raw_development_session::{self, CinemaRawDevelopmentSession};
use crate::ffmpeg::cinema_raw_frame_source::{self, CinemaRawFrameSource};
use crate::ffmpeg::cinema_raw_full_development_session::{self, CinemaRawFullDevelopmentSession};
use crate::{CancellationToken, TimeSpan};

/// The optional arguments of `CinemaRawFullDevelopmentSession.TryOpenAsync`; `Default` holds the
/// C# defaults.
pub(crate) use crate::ffmpeg::cinema_raw_full_development_session::TryOpenOptions as FullDevelopmentOptions;

/// Stands for an opened `CinemaRawFullDevelopmentSession`: the frames of a clip developed in
/// this process. Dropping it is `Dispose`.
pub(crate) trait CinemaRawFullDevelopment: Send {
    /// `FrameCount`.
    fn frame_count(&self) -> i32;

    /// `Width`: the width of a developed frame in pixels.
    fn width(&self) -> i32;

    /// `Height`: the height of a developed frame in pixels.
    fn height(&self) -> i32;

    /// `IsEosR5C`.
    fn is_eos_r5c(&self) -> bool;

    /// `TryDevelopAsync(frameIndex, cancellationToken)`: the developed frame, valid until the
    /// next call, or `None` when the frame cannot be developed.
    fn try_develop(&mut self, frame_index: i64, cancellation_token: &CancellationToken) -> Result<Option<DevelopedFrame<'_>>>;

    /// `TryDevelopAsync(frameIndex, cancellationToken, keepOnDevice: true)` and, when the frame
    /// stayed on the device, `CudaStabilizationLuma.TryRead(DeviceFrame, destination)`: the analysis
    /// luma of the frame, computed where the frame lies. The stand-ins of the tests have no device.
    fn try_develop_stabilization_luma(
        &mut self,
        _frame_index: i64,
        _cancellation_token: &CancellationToken,
        _nodes: &[u16],
        _transfer: &[u16],
        _destination: &mut [f32],
    ) -> Result<DeviceLuma<'_>> {
        Ok(DeviceLuma::Unavailable)
    }
}

/// What [`CinemaRawFullDevelopment::try_develop_stabilization_luma`] did with a frame.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) enum DeviceLuma<'session> {
    /// The device developed the frame and wrote its luma to the destination.
    Read,
    /// The frame was developed, but into system memory: the caller computes the luma from it.
    Developed(DevelopedFrame<'session>),
    /// Nothing was developed: the caller takes [`CinemaRawFullDevelopment::try_develop`].
    Unavailable,
}

/// What `CinemaRawFullDevelopmentSession.TryDevelopAsync` leaves behind for its caller.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DevelopedFrame<'session> {
    /// The returned memory: packed red, green, blue of 16 bits per channel (`3 * Width * Height`
    /// words, rows from the top).
    pub(crate) rgb: &'session [u16],

    /// `LastDevelopmentUsedCuda` after the call: whether the frame was developed with the
    /// arithmetic of the graphics card (which fuses the camera matrix and the luma weights).
    pub(crate) used_cuda: bool,
}

/// Stands for a `CinemaRawDevelopmentSession`: the frames of a clip developed and reduced to a
/// given size. Dropping it is `Dispose`.
pub(crate) trait CinemaRawReducedDevelopment: Send {
    /// `ReadPlanarFrameAsync(frameIndex, planarRgb, cancellationToken)`: fills `planar_rgb` (a
    /// buffer of [`CinemaRawSessions::allocate_frame`] for the size of the session) with the
    /// planes green, blue, red of little-endian 16-bit words.
    fn read_planar_frame(&mut self, frame_index: i64, planar_rgb: &mut [u8], cancellation_token: &CancellationToken) -> Result<()>;
}

/// Stands for an opened `CinemaRawFrameSource`: the decoder of a clip outside this process (or
/// the native library). Dropping it is `Dispose`.
pub(crate) trait CinemaRawDecoder: Send {
    /// `SupportsNativeBayerAnalysis`.
    fn supports_native_bayer_analysis(&self) -> bool;

    /// `ReadBayerGreenAsync(frameIndex, greyscale, width, height, cancellationToken)`: an
    /// area-averaged green plane of `width` x `height` samples from the Bayer samples. Fails with
    /// `FFmpegFailed` (in [`super::Error::Api`]) when the decoder could not read the frame.
    fn read_bayer_green(
        &mut self,
        frame_index: i64,
        greyscale: &mut [u16],
        width: i32,
        height: i32,
        cancellation_token: &CancellationToken,
    ) -> Result<()>;

    /// `SupportsAnalysisDng`.
    fn supports_analysis_dng(&self) -> bool;

    /// `GetAnalysisDngAsync(frameIndex, cancellationToken)`: the path of a DNG file with the
    /// Bayer samples of the frame, valid until the next call.
    fn get_analysis_dng(&mut self, frame_index: i64, cancellation_token: &CancellationToken) -> Result<String>;

    /// `DecodeFrameAsync(frameIndex, rgb48, quickDevelopment, halfSize, cancellationToken)`: the
    /// developed frame (of half the size of the clip with `half_size`) as packed red, green, blue
    /// of little-endian 16-bit words, into a buffer of [`CinemaRawSessions::allocate_frame`].
    fn decode_frame(
        &mut self,
        frame_index: i64,
        rgb48: &mut [u8],
        quick_development: bool,
        half_size: bool,
        cancellation_token: &CancellationToken,
    ) -> Result<()>;
}

/// Stands for the static members and the constructors of the three classes.
pub(crate) trait CinemaRawSessions {
    /// `CinemaRawFullDevelopmentSession.CanConsider(source, settings)`.
    fn can_consider(&self, source: &MediaInfo, settings: &RawDevelopmentSettings) -> bool;

    /// `CinemaRawFullDevelopmentSession.TryOpenAsync(source, settings, cancellationToken, ...)`:
    /// `None` when the clip cannot be developed in this process.
    fn try_open_full_development(
        &self,
        source: &MediaInfo,
        settings: &RawDevelopmentSettings,
        cancellation_token: &CancellationToken,
        options: &FullDevelopmentOptions<'_>,
    ) -> Result<Option<Box<dyn CinemaRawFullDevelopment>>>;

    /// `new CinemaRawDevelopmentSession(source, settings, color, width, height)`.
    fn open_reduced_development(
        &self,
        source: &MediaInfo,
        settings: &RawDevelopmentSettings,
        color: &ColorTransform,
        width: i32,
        height: i32,
    ) -> Result<Box<dyn CinemaRawReducedDevelopment>>;

    /// `CinemaRawDevelopmentSession.AllocateFrame(width, height)`: a buffer for one frame of
    /// three planes (or three channels) of 16-bit words.
    fn allocate_frame(&self, width: i32, height: i32) -> Result<Vec<u8>>;

    /// `CinemaRawFrameSource.GetPreviewFrameIndex(source, time)`: the frame a preview time shows.
    fn get_preview_frame_index(&self, source: &MediaInfo, time: TimeSpan) -> i64;

    /// `CinemaRawFrameSource.Open(source)`. Fails with `FFmpegNotFound` (in
    /// [`super::Error::Api`]) when no decoder is installed.
    fn open_frame_source(&self, source: &MediaInfo) -> Result<Box<dyn CinemaRawDecoder>>;
}

/// The classes of the FFmpeg folder themselves: every member is the C# call of its name, with the
/// defaults of the C# for the arguments the Corrections folder leaves out.
pub(crate) struct FFmpegSessions;

impl CinemaRawSessions for FFmpegSessions {
    fn can_consider(&self, source: &MediaInfo, settings: &RawDevelopmentSettings) -> bool {
        cinema_raw_full_development_session::can_consider(source, settings)
    }

    fn try_open_full_development(
        &self,
        source: &MediaInfo,
        settings: &RawDevelopmentSettings,
        cancellation_token: &CancellationToken,
        options: &FullDevelopmentOptions<'_>,
    ) -> Result<Option<Box<dyn CinemaRawFullDevelopment>>> {
        let session = CinemaRawFullDevelopmentSession::try_open(source, settings, cancellation_token, *options)?;
        Ok(session.map(|session| Box::new(session) as Box<dyn CinemaRawFullDevelopment>))
    }

    fn open_reduced_development(
        &self,
        source: &MediaInfo,
        settings: &RawDevelopmentSettings,
        color: &ColorTransform,
        width: i32,
        height: i32,
    ) -> Result<Box<dyn CinemaRawReducedDevelopment>> {
        Ok(Box::new(CinemaRawDevelopmentSession::new(source, settings, color, width, height, false, None, None, false)?))
    }

    fn allocate_frame(&self, width: i32, height: i32) -> Result<Vec<u8>> {
        Ok(cinema_raw_development_session::allocate_frame(width, height)?)
    }

    fn get_preview_frame_index(&self, source: &MediaInfo, time: TimeSpan) -> i64 {
        cinema_raw_frame_source::get_preview_frame_index(source, time)
    }

    fn open_frame_source(&self, source: &MediaInfo) -> Result<Box<dyn CinemaRawDecoder>> {
        Ok(Box::new(CinemaRawFrameSource::open(source)?))
    }
}

impl CinemaRawFullDevelopment for CinemaRawFullDevelopmentSession {
    fn frame_count(&self) -> i32 {
        CinemaRawFullDevelopmentSession::frame_count(self)
    }

    fn width(&self) -> i32 {
        CinemaRawFullDevelopmentSession::width(self)
    }

    fn height(&self) -> i32 {
        CinemaRawFullDevelopmentSession::height(self)
    }

    fn is_eos_r5c(&self) -> bool {
        CinemaRawFullDevelopmentSession::is_eos_r5c(self)
    }

    fn try_develop(&mut self, frame_index: i64, cancellation_token: &CancellationToken) -> Result<Option<DevelopedFrame<'_>>> {
        // `TryDevelopAsync(frameIndex, cancellationToken)`: the frame stays in this process.
        let developed = CinemaRawFullDevelopmentSession::try_develop_reporting(self, frame_index, cancellation_token)?;
        Ok(developed.map(|(rgb, used_cuda)| DevelopedFrame { rgb, used_cuda }))
    }

    #[cfg(feature = "gpu")]
    fn try_develop_stabilization_luma(
        &mut self,
        frame_index: i64,
        cancellation_token: &CancellationToken,
        nodes: &[u16],
        transfer: &[u16],
        destination: &mut [f32],
    ) -> Result<DeviceLuma<'_>> {
        use cinema_raw_full_development_session::StabilizationLumaRead;
        let read = CinemaRawFullDevelopmentSession::try_develop_stabilization_luma(self, frame_index, cancellation_token, nodes, transfer, destination)?;
        Ok(match read {
            StabilizationLumaRead::Read => DeviceLuma::Read,
            StabilizationLumaRead::Developed(rgb, used_cuda) => DeviceLuma::Developed(DevelopedFrame { rgb, used_cuda }),
            StabilizationLumaRead::Unavailable => DeviceLuma::Unavailable,
        })
    }
}

impl CinemaRawReducedDevelopment for CinemaRawDevelopmentSession {
    fn read_planar_frame(&mut self, frame_index: i64, planar_rgb: &mut [u8], cancellation_token: &CancellationToken) -> Result<()> {
        Ok(CinemaRawDevelopmentSession::read_planar_frame(self, frame_index, planar_rgb, cancellation_token)?)
    }
}

impl CinemaRawDecoder for CinemaRawFrameSource {
    fn supports_native_bayer_analysis(&self) -> bool {
        CinemaRawFrameSource::supports_native_bayer_analysis(self)
    }

    fn read_bayer_green(
        &mut self,
        frame_index: i64,
        greyscale: &mut [u16],
        width: i32,
        height: i32,
        cancellation_token: &CancellationToken,
    ) -> Result<()> {
        Ok(CinemaRawFrameSource::read_bayer_green(self, frame_index, greyscale, width, height, cancellation_token)?)
    }

    fn supports_analysis_dng(&self) -> bool {
        CinemaRawFrameSource::supports_analysis_dng(self)
    }

    fn get_analysis_dng(&mut self, frame_index: i64, cancellation_token: &CancellationToken) -> Result<String> {
        Ok(CinemaRawFrameSource::get_analysis_dng(self, frame_index, cancellation_token)?)
    }

    fn decode_frame(
        &mut self,
        frame_index: i64,
        rgb48: &mut [u8],
        quick_development: bool,
        half_size: bool,
        cancellation_token: &CancellationToken,
    ) -> Result<()> {
        Ok(CinemaRawFrameSource::decode_frame(self, frame_index, rgb48, quick_development, half_size, cancellation_token)?)
    }
}
