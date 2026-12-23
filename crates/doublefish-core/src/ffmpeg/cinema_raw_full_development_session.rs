//! Port of src/DoubleFish.Core/FFmpeg/CinemaRawFullDevelopmentSession.cs.
//!
//! Managed Cinema RAW Light development with camera-specific calibration: `doublefish-crx`
//! decodes the Bayer frame and the `color` module develops it.
//!
//! The C# develops on the graphics processor where it can (`CudaHqFrameDeveloper`,
//! `CudaQuickFrameDeveloper`, the CUDA optics). With the cargo feature `gpu` this session does the
//! same with the developers of the crate `doublefish-gpu`
//! (`color::device_frame_developers`), on the device [`crate::gpu::context`] gives when the session
//! is opened; without the feature or a device everything is developed on the processor.
//!
//! **Which frames the device develops.** The frames the C# gives to CUDA and reads back: Quick
//! development (the peripheral illumination and the colour table stay on the processor around it),
//! and full-quality development without a detail stage (noise reduction, sharpening), with the
//! optical corrections and the colour table as stages of the same run unless
//! `DOUBLEFISH_CUDA_OPTICS` is `0`. On these roads the kernels are specified to write the words of
//! the processor, and `ffmpeg::tests::gpu_development_tests` compares them on a real clip.
//!
//! **Where the C# with CUDA computes other words by design**, this port stays on the processor
//! unless the environment variable [`DEVICE_ARITHMETIC_VARIABLE`] is `1`:
//!
//! - `fuseCudaCameraMatrix` (the stabilization analysis, which asks for it here only with that
//!   variable or for the R5 Mark II) and `HqColorRecipe.RequiresFusedCudaMatrix`
//!   (the calibrated full quality of the cameras with `UseFusedHqCudaMatrix`): the kernel contracts
//!   the products of the camera matrix, the processor does not;
//! - a calibrated Bayer preparation (`LinearHqBayer`, the 14-bit bodies in calibrated full quality):
//!   the kernel `workingBayerCalibrated` numbers its dither grid one column to the right of the
//!   processor's, and some bodies have processor codes of their own (`AddHqCpuBlackBeforeTruncation`);
//! - `correctAberrationBeforeNoise`, the processor's detail order when CUDA is selected
//!   (`CudaProgram.HasSelectedDevice()` in `TryOpenAsync`).
//!
//! So [`CinemaRawFullDevelopmentSession::last_development_used_cuda`] answers true when the device
//! developed the frame, and a caller that opened the session with `fuse_cuda_camera_matrix` (the
//! stabilization luma, which then fuses its luma weights as the C# does) sees it only with that
//! variable.
//!
//! Eligible HQ frames are consumed directly on wgpu by the export projector. The separate
//! `keep_on_device` interface for CUDA-pointer callers remains unavailable: what the C# does with
//! `keepOnDevice`, this port does when the caller hands a projector to
//! [`CinemaRawFullDevelopmentSession::try_develop_for_output`].
//!
//! **The CRX components as input of the device developer** (`CanDevelopComponents`, kernel
//! `componentsToBayer`). In playback of an 8K 12-bit EOS R5 C clip in full quality the C# does not
//! let the decoder interleave its four component planes into a mosaic: the prefetch workers decode
//! the signed planes, and the device writes the mosaic. With 16 processors a second worker with a
//! decoder of its own then decodes the frame after the next one too
//! ([`CinemaRawFullDevelopmentSession::has_two_frame_lookahead`]). The conditions are those of the
//! C#, with the projector in the place of `keepOnDevice`; a frame without a projector or without
//! a prediction (a paused render), and a frame the device fails on, return to the mosaic.
//!
//! The C# class is `IDisposable`; here dropping the session ends its workers (the decode-ahead
//! threads and the playback prefetch) and closes the files. The session is used from one thread
//! at a time; its decoder is behind a mutex only because the prefetch worker borrows it between
//! two frames.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use doublefish_crx::{CrmFile, CrxCfaLayout, CrxDecoder, CrxError, CrxRect, CrxScale, CrxSize};

use crate::api::{
    CalibrationSource, FactoryLensModel, MediaInfo, RawColorSpace, RawDevelopmentCapabilities, RawDevelopmentSettings, RawGamma,
    RawWhiteBalanceMode,
};
use crate::calibration::raw_calibration_tables::RawCalibrationTables;
use crate::calibration::raw_camera_profile::RawCameraProfile;
use crate::calibration::raw_frame_metadata::{RawFrameMetadata, RawMetadataTrack};
use crate::calibration::raw_optical_corrections::RawOpticalCorrections;
use crate::calibration::{clip_calibration, factory_lens_defaults};
#[cfg(feature = "gpu")]
use crate::color::device_frame_developers::{DeviceDevelopment, DeviceHqFrameDeveloper, DeviceQuickFrameDeveloper};
use crate::color::hq_color_recipe::HqColorRecipe;
use crate::color::linear_hq_bayer::LinearHqBayer;
use crate::color::quick_color_recipe::QuickColorRecipe;
use crate::color::raw_color_development::{DevelopmentError, RawWhiteBalanceGains};
use crate::color::raw_profile_lut::RawProfileLut;
use crate::color::{hq_frame_developer, hq_sharpness, quick_demosaic, raw_exposure, raw_white_balance};
use crate::CancellationToken;

use super::cinema_raw_decode_ahead::{from_crx_error, CinemaRawDecodeAhead, LinkedCrxToken};
use super::cinema_raw_frame_source;
use super::cinema_raw_playback_prefetch::{CinemaRawPlaybackPrefetch, PrefetchDecode};
use super::{throw_if_cancellation_requested, Error, Result};

const GAIN_UNIT: i32 = 1024;

/// Set to `0`, frames with an optical correction are developed on the processor and the colour
/// table and the processor's optical noise order are applied there.
pub(crate) const CUDA_OPTICS_VARIABLE: &str = "DOUBLEFISH_CUDA_OPTICS";

fn cuda_optics_enabled() -> bool {
    std::env::var(CUDA_OPTICS_VARIABLE).ok().as_deref() != Some("0")
}

/// Set to `1`, the session also takes the roads on which the C# with CUDA computes other words
/// than its processor path by design (see the module text). Not in the C#, where the presence of
/// a CUDA device decides.
pub(crate) const DEVICE_ARITHMETIC_VARIABLE: &str = "DOUBLEFISH_GPU_ARITHMETIC";

/// What [`CinemaRawFullDevelopmentSession::try_develop_stabilization_luma`] did with a frame.
#[cfg(feature = "gpu")]
pub(crate) enum StabilizationLumaRead<'a> {
    /// The device developed the frame and wrote its luma to the destination.
    Read,
    /// The frame was developed into system memory (and whether with the device's arithmetic).
    Developed(&'a [u16], bool),
    /// Nothing was developed, or the device lost the frame: the caller develops it as usual.
    Unavailable,
}

pub(crate) enum DevelopedOutput<'a> {
    Pixels(&'a [u16]),
    #[cfg(feature = "gpu")]
    Projected,
}

pub(crate) fn device_arithmetic_asked() -> bool {
    std::env::var(DEVICE_ARITHMETIC_VARIABLE).ok().as_deref() == Some("1")
}

/// `CudaProgram.HasSelectedDevice()`, where `TryOpenAsync` asks it to choose the order of the
/// processor's detail stages: a different arithmetic, so only when it is asked for.
fn cuda_has_selected_device() -> bool {
    device_arithmetic_asked() && crate::gpu::has_selected_device()
}

/// `Environment.ProcessorCount`.
fn processor_count() -> usize {
    std::thread::available_parallelism().map_or(1, |count| count.get())
}

/// The optional arguments of [`CinemaRawFullDevelopmentSession::try_open`]; the `Default` has the
/// C# defaults.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TryOpenOptions<'lens> {
    pub(crate) lens: Option<&'lens FactoryLensModel>,
    pub(crate) processing_scale: CrxScale,
    pub(crate) export_optics: bool,
    pub(crate) fuse_cuda_camera_matrix: bool,
    pub(crate) use_r5c_stabilization_calibration: bool,
    pub(crate) use_rendering_calibration: bool,
    pub(crate) use_parallel_finest_bands: bool,
    pub(crate) use_rendering_forward_for_stabilization: bool,
    pub(crate) use_installed_paused_optics: bool,
}

impl Default for TryOpenOptions<'_> {
    fn default() -> Self {
        TryOpenOptions {
            lens: None,
            processing_scale: CrxScale::Full,
            export_optics: false,
            fuse_cuda_camera_matrix: false,
            use_r5c_stabilization_calibration: false,
            use_rendering_calibration: false,
            use_parallel_finest_bands: false,
            use_rendering_forward_for_stabilization: false,
            use_installed_paused_optics: false,
        }
    }
}

/// `Func<long, long?> predictNextFrame`: the frame the caller expects to ask for after the given one.
pub(crate) type PredictNextFrame<'callback> = &'callback mut dyn FnMut(i64) -> Option<i64>;

/// Managed Cinema RAW Light development with camera-specific calibration.
pub(crate) struct CinemaRawFullDevelopmentSession {
    file: Arc<CrmFile>,
    decoder: Arc<Mutex<CrxDecoder>>,
    metadata: RawMetadataTrack,
    camera: RawCameraProfile,
    calibration: &'static RawCalibrationTables,
    calibrated_bayer_tables: &'static RawCalibrationTables,
    settings: RawDevelopmentSettings,
    optical_lens: Option<FactoryLensModel>,
    use_design_optical_centres: bool,
    color_table: Option<Arc<RawProfileLut>>,
    quick_development: bool,
    fuse_cuda_camera_matrix: bool,
    use_calibrated_bayer: bool,
    use_calibrated_companded_response: bool,
    correct_aberration_before_noise: bool,
    processing_scale: CrxScale,
    allow_playback_components: bool,
    mosaic_size: CrxSize,
    crop: CrxRect,
    mosaic_length: i32,
    output_length: i32,
    mosaic: Option<Vec<u16>>,
    raw_rgb: Option<Vec<u16>>,
    developed: Option<Vec<u16>>,
    /// Range index, residual stops, uses the calibrated high quality.
    recipe_key: Option<(i32, f32, bool)>,
    // The recipes and the preparation are shared with the device developers, which keep the ones
    // they uploaded (the C# compares references).
    quick_recipe: Option<Arc<QuickColorRecipe>>,
    high_quality_recipe: Option<Arc<HqColorRecipe>>,
    /// Range, red, blue.
    bayer_key: Option<(i32, i32, i32)>,
    bayer_preparation: Option<Arc<LinearHqBayer>>,
    /// The device of this session, chosen on the thread that opened it; `None` keeps everything on
    /// the processor.
    #[cfg(feature = "gpu")]
    gpu: Option<&'static doublefish_gpu::GpuContext>,
    /// [`DEVICE_ARITHMETIC_VARIABLE`] when the session was opened.
    #[cfg(feature = "gpu")]
    device_arithmetic: bool,
    #[cfg(feature = "gpu")]
    cuda: Option<DeviceHqFrameDeveloper>,
    #[cfg(feature = "gpu")]
    cuda_quick: Option<DeviceQuickFrameDeveloper>,
    checked_cuda: bool,
    device_developed_frames: i64,
    /// Not in the C#: the frames of this session the device developed from CRX components.
    component_developed_frames: i64,
    decode_ahead: Option<CinemaRawDecodeAhead>,
    playback_prefetch: Option<CinemaRawPlaybackPrefetch>,
    second_playback_prefetch: Option<CinemaRawPlaybackPrefetch>,
    second_playback_decoder: Option<Arc<Mutex<CrxDecoder>>>,
    /// Read by the prefetch worker, which decodes components or a mosaic accordingly.
    prefetch_components: Arc<AtomicBool>,
    sampled_white_balance: Option<RawWhiteBalanceGains>,
    device_frame: u64,
    last_development_used_cuda: bool,
}

/// `CinemaRawFullDevelopmentSession.CanConsider`.
pub(crate) fn can_consider(source: &MediaInfo, settings: &RawDevelopmentSettings) -> bool {
    if !(source.width > 0 && source.height > 0 && matches!(source.bit_depth, 12 | 14))
        || !cinema_raw_frame_source::is_cinema_raw(source)
        || (source.raw_camera_profile.is_none() && !(source.width == 8192 && source.height == 4320))
        || !RawDevelopmentSettings::is_gamma_available(settings.color_space, settings.gamma)
    {
        return false;
    }

    matches!(settings.white_balance, RawWhiteBalanceMode::Custom | RawWhiteBalanceMode::Click)
        || (settings.white_balance == RawWhiteBalanceMode::ShootingSettings && settings.white_balance_shift == 0.0)
}

fn uses_optics(settings: &RawDevelopmentSettings) -> bool {
    settings.correct_peripheral_illumination || (!settings.quick_development && settings.correct_chromatic_aberration)
}

pub(super) fn uses_detail(settings: &RawDevelopmentSettings) -> bool {
    !settings.quick_development && (settings.noise_reduction > 0 || (settings.sharpness_enabled && settings.sharpness_strength > 0))
}

fn to_fixed_gain(gain: f64) -> i32 {
    (gain * f64::from(GAIN_UNIT)).round_ties_even() as i32
}

fn round_mosaic_to_nominal_bayer(mosaic: &mut [u16]) {
    for code in mosaic {
        *code = RawCalibrationTables::round_to_nominal_code(i32::from(*code));
    }
}

fn try_get_base_iso(frame: &RawFrameMetadata) -> Option<i32> {
    frame.base_iso.or(if frame.iso_speed.is_some_and(|iso| iso <= 800) { Some(800) } else { None })
}

/// What the C# `catch (NotSupportedException or InvalidDataException or EndOfStreamException)`
/// of `TryOpenAsync` turns into "no session". (`CrxFormatException` is none of the three.)
fn is_unusable_stream(error: &CrxError) -> bool {
    match error {
        CrxError::NotSupported(_) => true,
        CrxError::Io(error) => error.kind() == std::io::ErrorKind::UnexpectedEof,
        _ => false,
    }
}

/// `MemoryMarshal.Cast<ushort, short>`: the same memory as signed samples.
fn as_signed(samples: &mut [u16]) -> &mut [i16] {
    // SAFETY: `u16` and `i16` have the same size and alignment and every bit pattern is valid for
    // both; the borrow of the source lasts as long as the result.
    unsafe { std::slice::from_raw_parts_mut(samples.as_mut_ptr().cast::<i16>(), samples.len()) }
}

fn from_development_error(error: DevelopmentError) -> Error {
    match error {
        DevelopmentError::Api(error) => Error::Api(error),
        DevelopmentError::Color(error) => error.into(),
    }
}

impl CinemaRawFullDevelopmentSession {
    #[allow(clippy::too_many_arguments)]
    fn new(
        file: Arc<CrmFile>,
        decoder: CrxDecoder,
        metadata: RawMetadataTrack,
        camera: RawCameraProfile,
        tables: &'static RawCalibrationTables,
        settings: RawDevelopmentSettings,
        optical_lens: Option<FactoryLensModel>,
        color_table: Option<Arc<RawProfileLut>>,
        processing_scale: CrxScale,
        use_design_optical_centres: bool,
        fuse_cuda_camera_matrix: bool,
        allow_playback_components: bool,
        correct_aberration_before_noise: bool,
    ) -> Result<CinemaRawFullDevelopmentSession> {
        let calibrated_hq = !settings.quick_development
            && settings.white_balance == RawWhiteBalanceMode::ShootingSettings
            && settings.white_balance_shift == 0.0
            && !settings.correct_chromatic_aberration
            && !settings.correct_peripheral_illumination
            && settings.noise_reduction == 0
            && (!settings.sharpness_enabled || settings.sharpness_strength == 0)
            && (camera.supports_calibrated_hq_exposure_adjustments || (settings.iso_speed.is_none() && settings.brightness_stops == 0.0));
        let use_calibrated_bayer = calibrated_hq && camera.has_calibrated_hq_bayer();
        let use_calibrated_companded_response = calibrated_hq && camera.has_calibrated_hq_companded_response();
        let calibrated_tables = || {
            RawCalibrationTables::for_camera(Some(&camera), camera.bit_depth, true)
                .ok_or_else(|| Error::invalid_operation("The camera has no calibrated high-quality tables."))
        };
        let calibration = if use_calibrated_companded_response { calibrated_tables()? } else { tables };
        let calibrated_bayer_tables = if use_calibrated_bayer && camera.round_to_nominal_bayer { calibrated_tables()? } else { calibration };
        let mosaic_size = file.video().stream.get_mosaic_size(processing_scale);
        let crop = file.video().get_picture_window(processing_scale);
        let mosaic_length = mosaic_size.width.checked_mul(mosaic_size.height).ok_or(Error::Overflow)?;
        let output_length = crop.width.checked_mul(crop.height).and_then(|pixels| pixels.checked_mul(3)).ok_or(Error::Overflow)?;
        Ok(CinemaRawFullDevelopmentSession {
            file,
            decoder: Arc::new(Mutex::new(decoder)),
            metadata,
            quick_development: settings.quick_development,
            camera,
            calibration,
            calibrated_bayer_tables,
            settings,
            optical_lens,
            use_design_optical_centres,
            color_table,
            fuse_cuda_camera_matrix,
            use_calibrated_bayer,
            use_calibrated_companded_response,
            correct_aberration_before_noise,
            processing_scale,
            allow_playback_components,
            mosaic_size,
            crop,
            mosaic_length,
            output_length,
            mosaic: None,
            raw_rgb: None,
            developed: None,
            recipe_key: None,
            quick_recipe: None,
            high_quality_recipe: None,
            bayer_key: None,
            bayer_preparation: None,
            #[cfg(feature = "gpu")]
            gpu: crate::gpu::context(),
            #[cfg(feature = "gpu")]
            device_arithmetic: device_arithmetic_asked(),
            #[cfg(feature = "gpu")]
            cuda: None,
            #[cfg(feature = "gpu")]
            cuda_quick: None,
            checked_cuda: false,
            device_developed_frames: 0,
            component_developed_frames: 0,
            decode_ahead: None,
            playback_prefetch: None,
            second_playback_prefetch: None,
            second_playback_decoder: None,
            prefetch_components: Arc::new(AtomicBool::new(false)),
            sampled_white_balance: None,
            device_frame: 0,
            last_development_used_cuda: false,
        })
    }

    pub(crate) fn frame_count(&self) -> i32 {
        self.file.frame_count()
    }

    pub(crate) fn width(&self) -> i32 {
        self.crop.width
    }

    pub(crate) fn height(&self) -> i32 {
        self.crop.height
    }

    pub(crate) fn has_two_frame_lookahead(&self) -> bool {
        self.second_playback_prefetch.is_some() && self.prefetch_components.load(Ordering::SeqCst)
    }

    /// Announces that frames will be asked for one after the other up to `end_frame_exclusive`:
    /// the frames after the one being developed are then decoded ahead on other threads.
    /// `frames_in_flight` full-size mosaics exist at once ([`super::cinema_raw_decode_ahead::frames_in_flight`]).
    pub(crate) fn expect_frames_in_order(&mut self, end_frame_exclusive: i64, frames_in_flight: i32) {
        if self.decode_ahead.is_none() {
            self.decode_ahead = Some(CinemaRawDecodeAhead::new(
                Arc::clone(&self.file),
                self.mosaic_length,
                end_frame_exclusive.min(i64::from(self.file.frame_count())),
                self.processing_scale,
                frames_in_flight,
            ));
        }
    }

    /// Device address of the frame last developed with `keep_on_device` (packed 16-bit R, G, B).
    // GPU seam: doublefish-gpu. The frames of this engine do not travel as device addresses: the value
    // is 0, or 1 while the full-quality device developer holds the frame last developed for a projector
    // (`try_develop_for_output`), which `try_develop_stabilization_luma` asks for.
    pub(crate) fn device_frame(&self) -> u64 {
        self.device_frame
    }

    /// The C# `TryDevelopAsync(frameIndex, cancellationToken, keepOnDevice: true)` followed by
    /// `CudaStabilizationLuma.TryRead(DeviceFrame, destination)`: develops the frame, leaves the
    /// picture on the device when the device developed it, and reads its analysis luma there (the
    /// cube `nodes`, then the linear `transfer` table).
    ///
    /// A session whose frames the device does not develop (see the module text: by default that is
    /// every session that fuses the camera matrix) answers
    /// [`StabilizationLumaRead::Unavailable`] without developing anything.
    #[cfg(feature = "gpu")]
    pub(crate) fn try_develop_stabilization_luma(
        &mut self,
        frame_index: i64,
        cancellation_token: &CancellationToken,
        nodes: &[u16],
        transfer: &[u16],
        destination: &mut [f32],
    ) -> Result<StabilizationLumaRead<'_>> {
        if self.gpu.is_none() || self.quick_development || !(self.device_arithmetic || !self.fuse_cuda_camera_matrix) {
            return Ok(StabilizationLumaRead::Unavailable);
        }

        let mut keep = |input: crate::gpu::ProjectionInput<'_>| matches!(input, crate::gpu::ProjectionInput::Resident(_));
        let kept = match self.try_develop_for_output(frame_index, cancellation_token, false, false, None, None, Some(&mut keep))? {
            Some(DevelopedOutput::Projected) => true,
            Some(DevelopedOutput::Pixels(_)) => false,
            None => return Ok(StabilizationLumaRead::Unavailable),
        };
        if kept {
            let read = self.device_frame != 0
                && self.cuda.as_mut().is_some_and(|cuda| cuda.try_read_stabilization_luma(nodes, transfer, destination));
            return Ok(if read { StabilizationLumaRead::Read } else { StabilizationLumaRead::Unavailable });
        }

        // What `try_develop_for_output` has just returned: the developed picture in the session's buffer.
        let used_cuda = self.last_development_used_cuda;
        let output_length = self.output_length as usize;
        Ok(match self.developed.as_deref() {
            Some(developed) => StabilizationLumaRead::Developed(&developed[..output_length], used_cuda),
            None => StabilizationLumaRead::Unavailable,
        })
    }

    /// Whether the latest frame was successfully developed with CUDA: here, by a developer of
    /// `doublefish-gpu` on the device. Always false without the cargo feature `gpu`. (The callers of
    /// this crate read it with the frame, through [`Self::try_develop_reporting`].)
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn last_development_used_cuda(&self) -> bool {
        self.last_development_used_cuda
    }

    /// Not in the C#: the number of frames of this session the device developed.
    pub(crate) fn device_developed_frames(&self) -> i64 {
        self.device_developed_frames
    }

    /// Not in the C#: the number of frames of this session the device developed from the CRX
    /// component planes (kernel `componentsToBayer`) instead of a mosaic.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn component_developed_frames(&self) -> i64 {
        self.component_developed_frames
    }

    /// Not in the C#: the next frame the device developer of this session is given fails there, as
    /// on a lost device. False when the session has no device developer yet.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn fail_next_device_frame_for_test(&mut self) -> bool {
        self.cuda.as_mut().map(|cuda| cuda.fail_next_development = true).is_some()
    }

    /// Not in the C#: the session takes the roads of [`DEVICE_ARITHMETIC_VARIABLE`], for the tests
    /// that measure them.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn take_device_arithmetic_roads(&mut self) {
        self.device_arithmetic = true;
    }

    /// Not in the C#: the picture the last development left in the session's buffer.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn developed_for_test(&self) -> &[u16] {
        &self.developed.as_deref().expect("a frame was developed")[..self.output_length as usize]
    }

    /// Not in the C#: the times of the last development on the device (handed over, picture back).
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn last_device_times(&self) -> Option<(std::time::Duration, std::time::Duration)> {
        self.cuda.as_ref().map(|cuda| cuda.last_times).or(self.cuda_quick.as_ref().map(|quick| quick.last_times))
    }

    /// `TryDevelopAsync(frameIndex, cancellationToken)` with `LastDevelopmentUsedCuda` after it: the
    /// developed frame and whether the device developed it.
    pub(crate) fn try_develop_reporting(
        &mut self,
        frame_index: i64,
        cancellation_token: &CancellationToken,
    ) -> Result<Option<(&[u16], bool)>> {
        if self.try_develop(frame_index, cancellation_token, false, false, None, None)?.is_none() {
            return Ok(None);
        }

        // What `try_develop` has just returned: the developed picture in the session's buffer.
        let used_cuda = self.last_development_used_cuda;
        let output_length = self.output_length as usize;
        Ok(self.developed.as_deref().map(|developed| (&developed[..output_length], used_cuda)))
    }

    pub(crate) fn is_eos_r5c(&self) -> bool {
        self.camera.is_eos_r5c
    }

    /// `CinemaRawFullDevelopmentSession.TryOpenAsync`: the session, or `None` when this clip or
    /// these settings are not for the managed developer.
    pub(crate) fn try_open(
        source: &MediaInfo,
        settings: &RawDevelopmentSettings,
        cancellation_token: &CancellationToken,
        options: TryOpenOptions<'_>,
    ) -> Result<Option<CinemaRawFullDevelopmentSession>> {
        let TryOpenOptions {
            lens,
            mut processing_scale,
            export_optics,
            fuse_cuda_camera_matrix,
            use_r5c_stabilization_calibration,
            use_rendering_calibration,
            use_parallel_finest_bands,
            use_rendering_forward_for_stabilization,
            use_installed_paused_optics,
        } = options;
        if !can_consider(source, settings) {
            return Ok(None);
        }

        if !matches!(processing_scale, CrxScale::Full | CrxScale::Half | CrxScale::Quarter) {
            return Err(Error::argument_out_of_range("Specified argument was out of the range of valid values.", "processingScale"));
        }

        if !settings.quick_development {
            processing_scale = CrxScale::Full;
        }

        let camera = match &source.raw_camera_profile {
            Some(camera) => Some(camera.clone()),
            None => RawCameraProfile::try_read(Path::new(&source.path), cancellation_token)?,
        };
        let Some(camera) = camera else {
            return Ok(None);
        };
        let Some(mut tables) = RawCalibrationTables::for_camera(Some(&camera), source.bit_depth, false) else {
            return Ok(None);
        };

        let uses_optics = uses_optics(settings);
        let uses_detail = uses_detail(settings);
        let uses_full_frame_response = source.width == 8192 && source.height == 4320;
        let may_use_r5c_detail = camera.is_eos_r5c && uses_detail;
        let may_use_r5c_measured_response =
            use_rendering_calibration && camera.is_eos_r5c && !uses_detail && (!settings.quick_development || uses_full_frame_response);
        let render_calibrated_log2 = use_rendering_calibration
            && !use_r5c_stabilization_calibration
            && matches!(settings.color_space, RawColorSpace::Bt709 | RawColorSpace::Bt2020)
            && settings.gamma == RawGamma::CanonLog2;
        // Canon develops every body through the same output tables; neither the body nor the lens chooses them
        // (reference note 09, 2.4). So does full-quality development here, for every body and lens.
        let uses_calibrated_output = !settings.quick_development
            && (render_calibrated_log2
                || matches!(
                    (settings.color_space, settings.gamma),
                    (
                        RawColorSpace::Bt709,
                        RawGamma::Bt709 | RawGamma::CanonLog3 | RawGamma::WideDr | RawGamma::Cmt709 | RawGamma::Canon709
                    ) | (RawColorSpace::Bt2020, RawGamma::Bt2020 | RawGamma::CanonLog3 | RawGamma::WideDr | RawGamma::Pq | RawGamma::Hlg)
                        | (RawColorSpace::DciP3, RawGamma::CanonLog2 | RawGamma::CanonLog3 | RawGamma::Dci)
                ));
        let may_use_r5c_output = camera.is_eos_r5c && uses_calibrated_output;
        let source_lens: Option<FactoryLensModel> =
            if !uses_optics && !may_use_r5c_detail && !may_use_r5c_output && !may_use_r5c_measured_response {
                None
            } else {
                match lens {
                    Some(lens)
                        if lens.source == CalibrationSource::ClipMetadata
                            && (lens.frame_width_pixels, lens.frame_height_pixels) == (source.width, source.height) =>
                    {
                        Some(lens.clone())
                    }
                    _ => clip_calibration::read(&source.path, source, cancellation_token)?.model,
                }
            };
        if uses_optics && source_lens.is_none() {
            return Ok(None);
        }

        let rf52mm = factory_lens_defaults::find_by_lens_name(source_lens.as_ref().map(|lens| lens.lens_name.as_str()))
            == Some(factory_lens_defaults::rf_52mm_dual_fisheye());
        if may_use_r5c_detail && rf52mm {
            tables = if uses_full_frame_response {
                RawCalibrationTables::for_r5c_rendering_detail()
            } else {
                RawCalibrationTables::for_r5c_detail()
            };
        }

        if use_r5c_stabilization_calibration && camera.is_eos_r5c {
            tables = if use_rendering_forward_for_stabilization {
                RawCalibrationTables::for_r5c_stabilization_with_rendering_forward()
            } else {
                RawCalibrationTables::for_r5c_measured_response()
            };
        } else if may_use_r5c_measured_response && rf52mm {
            tables = if uses_full_frame_response {
                RawCalibrationTables::for_r5c_rendering_response()
            } else {
                RawCalibrationTables::for_r5c_measured_response()
            };
        }

        // The native export's RAW centre packet uses design centres plus the enabled parallax offsets.
        let optical_lens = if uses_optics { source_lens } else { None };

        let Some(metadata) = RawMetadataTrack::try_open(Path::new(&source.path), cancellation_token)? else {
            return Ok(None);
        };

        let file = match CrmFile::open(&source.path) {
            Ok(file) => file,
            Err(error) if is_unusable_stream(&error) => return Ok(None),
            Err(error) => return Err(from_crx_error(error)),
        };
        let picture = file.video().get_picture_window(CrxScale::Full);
        let stream = file.video().stream.clone();
        if picture.width != source.width
            || picture.height != source.height
            || stream.median_bits != camera.bit_depth
            || !(stream.version == 0x200 && stream.plane_count == 4 && stream.encoding_type == 3)
        {
            return Ok(None);
        }

        if (!settings.quick_development || settings.white_balance == RawWhiteBalanceMode::Click) && stream.cfa_layout != CrxCfaLayout::Rggb {
            return Ok(None);
        }

        let guard = 4 + if settings.sharpness_enabled && settings.sharpness_strength > 0 { hq_sharpness::HALO } else { 0 };
        let right_guard = guard + if settings.noise_reduction > 0 { 1 } else { 0 };
        if !settings.quick_development
            && (picture.x < guard + 1
                || picture.y < guard
                || picture.x + picture.width + right_guard > stream.coded_width
                || picture.y + picture.height + guard > stream.coded_height)
        {
            return Ok(None);
        }

        if processing_scale != CrxScale::Full {
            let reduced = file.video().get_picture_window(processing_scale);
            if reduced.width != source.width / processing_scale as i32 || reduced.height != source.height / processing_scale as i32 {
                return Ok(None);
            }
        }

        let use_paused_optics_color_table = use_installed_paused_optics
            && optical_lens
                .as_ref()
                .is_some_and(|lens| lens.source == CalibrationSource::ClipMetadata && !lens.has_reference_parallax_correction)
            && settings.correct_peripheral_illumination
            && settings.correct_chromatic_aberration
            && matches!(
                (settings.color_space, settings.gamma),
                (RawColorSpace::Bt709, RawGamma::Bt709) | (RawColorSpace::Bt2020, RawGamma::Hlg)
            );
        let use_installed_color_tables = use_rendering_calibration
            && !use_r5c_stabilization_calibration
            && uses_full_frame_response
            && source.bit_depth == 12
            && (export_optics || !uses_detail && (!uses_optics || use_paused_optics_color_table));
        let color_table = if settings.color_space == RawColorSpace::CinemaGamut {
            None
        } else {
            let table = if uses_calibrated_output {
                RawProfileLut::for_r5c_output(settings.color_space, settings.gamma, use_installed_color_tables)
            } else {
                RawProfileLut::for_output(settings.color_space, settings.gamma)
            };
            match table {
                Ok(table) => Some(table),
                Err(crate::color::Error::NotSupported(_) | crate::color::Error::InvalidData(_)) => return Ok(None),
                Err(error) => return Err(error.into()),
            }
        };
        // The two native detail backends feed different Bayer buffers to the noise stage.
        let correct_aberration_before_noise = export_optics
            && color_table.as_ref().is_some_and(|table| table.uses_installed_data())
            && settings.noise_reduction > 0
            && settings.correct_chromatic_aberration
            && cuda_optics_enabled()
            && cuda_has_selected_device();
        let playback_components = use_rendering_calibration
            && use_parallel_finest_bands
            && camera.is_eos_r5c
            && (source.width == 8192 && source.height == 4320 && source.bit_depth == 12)
            && processing_scale == CrxScale::Full
            && !settings.quick_development
            && settings.white_balance == RawWhiteBalanceMode::ShootingSettings;
        let mut decoder = match CrxDecoder::with_options(&stream, 4, use_parallel_finest_bands, playback_components) {
            Ok(decoder) => decoder,
            Err(error) if is_unusable_stream(&error) => return Ok(None),
            Err(error) => return Err(from_crx_error(error)),
        };
        decoder.set_reduced_scale_correction(None);
        let use_design_optical_centres =
            export_optics && !optical_lens.as_ref().is_some_and(|lens| lens.has_reference_parallax_correction);
        CinemaRawFullDevelopmentSession::new(
            Arc::new(file),
            decoder,
            metadata,
            camera,
            tables,
            settings.clone(),
            optical_lens,
            color_table,
            processing_scale,
            use_design_optical_centres,
            fuse_cuda_camera_matrix,
            playback_components,
            correct_aberration_before_noise,
        )
        .map(Some)
    }

    /// `CinemaRawFullDevelopmentSession.ReadCapabilitiesAsync`.
    pub(crate) fn read_capabilities(
        source: &MediaInfo,
        lens: Option<&FactoryLensModel>,
        cancellation_token: &CancellationToken,
    ) -> Result<RawDevelopmentCapabilities> {
        let Some(session) = Self::try_open(source, &RawDevelopmentSettings::default(), cancellation_token, TryOpenOptions::default())?
        else {
            return Ok(RawDevelopmentCapabilities::default());
        };

        let initial = session.metadata.read_frame(0, cancellation_token, lens.is_some())?;
        let Some(frame) = initial.filter(|frame| {
            frame.iso_speed.is_some_and(|iso| iso > 0)
                && frame.range_index().is_some()
                && frame.white_balance.is_some_and(|white| white.baked_red > 0 && white.baked_blue > 0)
        }) else {
            return Ok(RawDevelopmentCapabilities::default());
        };

        let profile = frame.lens_profile.as_ref();
        let crop = session.crop;
        let mosaic_size = session.mosaic_size;
        Ok(RawDevelopmentCapabilities {
            available: true,
            uses_reference_developer: true,
            quick_development: true,
            wide_dr: true,
            click_white_balance: true,
            custom_iso: session.camera.bit_depth == 14 || try_get_base_iso(&frame).is_some(),
            sharpness: crop.x >= 7
                && crop.y >= 6
                && crop.x + crop.width + 6 <= mosaic_size.width
                && crop.y + crop.height + 6 <= mosaic_size.height,
            noise_reduction: crop.x + crop.width + 5 <= mosaic_size.width,
            chromatic_aberration: RawOpticalCorrections::try_create(
                profile,
                lens,
                mosaic_size.width,
                mosaic_size.height,
                crop,
                false,
                true,
                false,
            )
            .is_some(),
            peripheral_illumination: RawOpticalCorrections::try_create(
                profile,
                lens,
                mosaic_size.width,
                mosaic_size.height,
                crop,
                true,
                false,
                false,
            )
            .is_some(),
        })
    }

    /// Develops one frame to packed 16-bit R, G, B of [`Self::width`] x [`Self::height`]. `None`
    /// when this frame cannot be developed here.
    ///
    /// With `keep_on_device` the C# leaves the picture in CUDA memory at `DeviceFrame` and answers
    /// with an empty buffer, or null when this frame cannot be developed there (the caller then
    /// asks again without it). Here that CUDA pointer is unavailable. The wgpu export projector
    /// receives resident frames through `try_develop_for_output`.
    ///
    /// C# defaults: `keep_on_device` false, `allow_quick_device_frame` false, `predict_next_frame`
    /// null, `end_frame_exclusive` null.
    pub(crate) fn try_develop(
        &mut self,
        frame_index: i64,
        cancellation_token: &CancellationToken,
        keep_on_device: bool,
        allow_quick_device_frame: bool,
        predict_next_frame: Option<PredictNextFrame<'_>>,
        end_frame_exclusive: Option<i64>,
    ) -> Result<Option<&[u16]>> {
        let output = self.try_develop_for_output(
            frame_index, cancellation_token, keep_on_device, allow_quick_device_frame, predict_next_frame, end_frame_exclusive, None,
        )?;
        Ok(output.map(|output| match output {
            DevelopedOutput::Pixels(pixels) => pixels,
            #[cfg(feature = "gpu")]
            DevelopedOutput::Projected => unreachable!("this development has no projector"),
        }))
    }

    /// Delivers packed RGB to the caller or lets its projector consume the GPU buffer directly.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_develop_for_output(
        &mut self,
        frame_index: i64,
        cancellation_token: &CancellationToken,
        keep_on_device: bool,
        allow_quick_device_frame: bool,
        mut predict_next_frame: Option<PredictNextFrame<'_>>,
        end_frame_exclusive: Option<i64>,
        project: Option<&mut crate::gpu::ProjectDeveloped<'_>>,
    ) -> Result<Option<DevelopedOutput<'_>>> {
        #[cfg(not(feature = "gpu"))]
        let _ = project;
        self.last_development_used_cuda = false;
        self.device_frame = 0;
        self.device_frame = 0;
        let sharpness = if self.settings.sharpness_enabled {
            hq_sharpness::Settings::new(self.settings.sharpness_strength, self.settings.sharpness_fineness, self.settings.sharpness_threshold)
        } else {
            hq_sharpness::Settings::default()
        };
        let detail_on_cpu = uses_detail(&self.settings);
        let processor_stages = detail_on_cpu || (!cuda_optics_enabled() && (uses_optics(&self.settings) || self.color_table.is_some()));
        if keep_on_device
            && (processor_stages || (self.quick_development && (!allow_quick_device_frame || self.color_table.is_some())))
        {
            return Ok(None);
        }

        let apply_optics = uses_optics(&self.settings);
        if frame_index < 0 || frame_index >= i64::from(self.file.frame_count()) {
            return Ok(None);
        }

        let Some(frame) = self.metadata.read_frame(frame_index, cancellation_token, apply_optics)? else {
            return Ok(None);
        };
        let (Some(iso), Some(range), Some(white)) = (frame.iso_speed, frame.range_index(), frame.white_balance) else {
            return Ok(None);
        };
        if !(white.baked_red > 0 && white.baked_blue > 0) {
            return Ok(None);
        }

        let stream = &self.file.video().stream;
        let optical = if apply_optics {
            RawOpticalCorrections::try_create(
                frame.lens_profile.as_ref(),
                self.optical_lens.as_ref(),
                stream.coded_width,
                stream.coded_height,
                self.file.video().get_picture_window(CrxScale::Full),
                self.settings.correct_peripheral_illumination,
                !self.quick_development && self.settings.correct_chromatic_aberration,
                self.use_design_optical_centres,
            )
        } else {
            None
        };
        if apply_optics && optical.is_none() {
            return Ok(None);
        }

        let base_iso = try_get_base_iso(&frame);
        if self.settings.iso_speed.is_some() && base_iso.is_none() && self.camera.bit_depth == 12 {
            return Ok(None);
        }

        let as_shot = white.as_shot_gains();
        let gains = match self.settings.white_balance {
            RawWhiteBalanceMode::Custom if self.camera.bit_depth == 14 => raw_white_balance::from_linear_sensor_kelvin(
                &white,
                self.settings.color_temperature_kelvin,
                self.settings.white_balance_shift,
                self.camera.white_balance_tint,
            ),
            RawWhiteBalanceMode::Custom => {
                raw_white_balance::from_r5c_kelvin(&white, self.settings.color_temperature_kelvin, self.settings.white_balance_shift)
            }
            RawWhiteBalanceMode::Click => {
                if self.sampled_white_balance.is_none() {
                    self.sampled_white_balance = self.read_click_white_balance(cancellation_token)?;
                }

                self.sampled_white_balance
            }
            RawWhiteBalanceMode::ShootingSettings => Some(as_shot),
        };
        let Some(white_balance) = gains else {
            return Ok(None);
        };
        let white_balance =
            self.camera.get_bayer_white_balance(white_balance, as_shot, !self.quick_development, frame.dynamic_range_tenths_percent);
        let fixed_white_balance =
            (to_fixed_gain(white_balance.red), to_fixed_gain(white_balance.green), to_fixed_gain(white_balance.blue));

        let has_preparation = self.prepare_calibrated_bayer(frame.dynamic_range_tenths_percent, as_shot);
        let brightness = self.settings.brightness_stops as f32;
        let exposure = match self.camera.bit_depth {
            14 if has_preparation && self.camera.supports_calibrated_hq_exposure_adjustments => {
                raw_exposure::resolve_calibrated_linear(iso, self.settings.iso_speed, range, brightness)?
            }
            14 => raw_exposure::resolve_linear(
                iso,
                self.settings.iso_speed,
                range,
                brightness,
                if self.camera.preserve_recorded_range_overflow && !has_preparation { frame.dynamic_range_tenths_percent } else { None },
            )?,
            _ => raw_exposure::resolve_r5c(iso, self.settings.iso_speed, range, base_iso.unwrap_or(800), brightness)?,
        };
        let key = (exposure.0, exposure.1, has_preparation || self.use_calibrated_companded_response);
        if self.recipe_key != Some(key) {
            let gamma = if self.color_table.is_none() { self.settings.gamma } else { RawGamma::CanonLog2 };
            if self.quick_development {
                self.quick_recipe = Some(Arc::new(QuickColorRecipe::new(&self.camera, self.calibration, key.0, key.1, gamma)?));
            } else {
                let installed_output_gamma = if (sharpness.strength > 0 || self.correct_aberration_before_noise)
                    && self.color_table.as_ref().is_some_and(|table| table.uses_installed_data())
                {
                    Some(self.settings.gamma)
                } else {
                    None
                };
                self.high_quality_recipe = Some(Arc::new(HqColorRecipe::new(
                    &self.camera,
                    if has_preparation { self.calibrated_bayer_tables } else { self.calibration },
                    key.0,
                    key.1,
                    gamma,
                    key.2,
                    installed_output_gamma,
                )?));
            }

            self.recipe_key = Some(key);
        }

        let mosaic_length = self.mosaic_length as usize;
        let output_length = self.output_length as usize;

        // `allowPlaybackComponents && decodeAhead is null && keepOnDevice && predictNextFrame is not null`, then
        // `cuda is { CanDevelopComponents: true }`. The C# has returned above when a `keepOnDevice` frame needs
        // stages of the processor; here the projector stands for `keepOnDevice` (see the module text), so the
        // same question is asked of it.
        let components = self.allow_playback_components
            && self.decode_ahead.is_none()
            && project.is_some()
            && !processor_stages
            && predict_next_frame.is_some()
            && self.can_develop_components(has_preparation);

        // True when the frame is in this session's own mosaic buffer, false when it stays in the
        // decode-ahead buffer.
        let own_mosaic;
        if let Some(decode_ahead) = self.decode_ahead.as_mut() {
            own_mosaic = self.quick_development
                && (self.camera.round_to_nominal_bayer || optical.as_ref().is_some_and(|optical| optical.peripheral_illumination));
            if own_mosaic {
                // The ahead buffer may be borrowed again after a repeated frame request.
                let ahead = decode_ahead.take(frame_index, cancellation_token)?;
                let mosaic = self.mosaic.get_or_insert_with(|| vec![0_u16; mosaic_length]);
                mosaic[..mosaic_length].copy_from_slice(ahead);
            }
        } else {
            own_mosaic = true;
            if self.mosaic.is_none() {
                self.mosaic = Some(vec![0_u16; mosaic_length]);
            }

            // A paused render or failed device frame returns to Bayer. Drain the worker before
            // changing how it fills the same two buffers, even if the next index matches its guess.
            if self.playback_prefetch.is_some() && self.prefetch_components.load(Ordering::SeqCst) != components {
                self.discard_playback_prefetch()?;
            }

            self.prefetch_components.store(components, Ordering::SeqCst);
            if predict_next_frame.is_some() {
                if self.playback_prefetch.is_none() {
                    self.playback_prefetch = Some(CinemaRawPlaybackPrefetch::new(self.mosaic_length, self.decode_playback_frame()));
                }

                // Each worker owns its decoder and its destination until the next frame takes it.
                if components && processor_count() >= 16 && self.second_playback_prefetch.is_none() {
                    let second_decoder = Arc::new(Mutex::new(
                        CrxDecoder::with_options(&self.file.video().stream, 4, true, true).map_err(from_crx_error)?,
                    ));
                    self.second_playback_prefetch =
                        Some(CinemaRawPlaybackPrefetch::new(self.mosaic_length, self.decode_second_playback_frame(&second_decoder)));
                    self.second_playback_decoder = Some(second_decoder);
                }
            }

            let mosaic = self.mosaic.as_mut().expect("the mosaic was allocated above");
            match self.playback_prefetch.as_mut() {
                None => {
                    let linked = LinkedCrxToken::new(cancellation_token);
                    self.decoder
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .decode_bayer_file(&self.file, frame_index as i32, self.processing_scale, &mut mosaic[..mosaic_length], linked.token())
                        .map_err(from_crx_error)?;
                }
                Some(first) => {
                    let worker = match self.second_playback_prefetch.as_mut() {
                        Some(second) if second.pending_frame().map(i64::from) == Some(frame_index) => second,
                        _ => first,
                    };
                    worker.take_or_decode(frame_index as i32, mosaic, cancellation_token)?;
                }
            }

            let frame_count = i64::from(self.frame_count());
            let lookahead_end = end_frame_exclusive.unwrap_or(frame_count).min(frame_count);
            match predict_next_frame.as_mut().and_then(|predict| predict(frame_index)) {
                Some(next) if next > frame_index && next < lookahead_end => {
                    self.queue_playback_frames(next as i32, lookahead_end, components, cancellation_token)?;
                }
                _ => {
                    if self.second_playback_prefetch.is_some() {
                        self.discard_playback_prefetch()?;
                    }
                }
            }
        }

        let crop = self.crop;
        let mosaic_size = self.mosaic_size;
        let calibration = self.calibration;
        let rectangle = (crop.x, crop.y, crop.width, crop.height);
        // True when the device has already applied the colour table to the developed picture.
        let table_applied = if let Some(quick) = self.quick_recipe.as_ref() {
            if self.camera.round_to_nominal_bayer {
                round_mosaic_to_nominal_bayer(&mut self.mosaic.as_mut().expect("the quick developer copied the mosaic")[..mosaic_length]);
            }

            if let Some(optical) = optical.as_ref().filter(|optical| optical.peripheral_illumination) {
                optical.profile.apply_peripheral_illumination(
                    &mut self.mosaic.as_mut().expect("the quick developer copied the mosaic")[..mosaic_length],
                    mosaic_size.width,
                    (0, 0, mosaic_size.width, mosaic_size.height),
                    optical.first_half_centre,
                    optical.second_half_centre,
                    calibration,
                    cancellation_token,
                    self.processing_scale as i32,
                )?;
            }

            throw_if_cancellation_requested(cancellation_token)?;
            let red_site = self.file.video().stream.cfa_layout as i32;
            let quick_white_balance = (fixed_white_balance.0, fixed_white_balance.1, fixed_white_balance.2, GAIN_UNIT);
            if !(apply_optics && processor_stages) && !self.checked_cuda {
                // `cudaQuick = CudaQuickFrameDeveloper.TryCreate(mosaicSize, crop, redSite, calibration.Forward.Length, quick)`.
                #[cfg(feature = "gpu")]
                {
                    self.cuda_quick = self.gpu.and_then(|context| {
                        DeviceQuickFrameDeveloper::try_create(
                            context,
                            mosaic_size.width,
                            mosaic_size.height,
                            rectangle,
                            red_site,
                            calibration.forward().len(),
                        )
                    });
                }

                self.checked_cuda = true;
            }

            if keep_on_device {
                // GPU seam: doublefish-gpu (`DeviceFrame = cudaQuick?.TryDevelopOnDevice(bayer, quick, quickWhiteBalance) ?? 0`).
                self.device_frame = 0;
                self.last_development_used_cuda = false;
                return Ok(None);
            }

            let bayer: &[u16] = if own_mosaic {
                &self.mosaic.as_ref().expect("the mosaic was decoded above")[..mosaic_length]
            } else {
                self.decode_ahead.as_mut().expect("the frames are decoded ahead").take(frame_index, cancellation_token)?
            };
            #[cfg(feature = "gpu")]
            let developed_on_device = match self.cuda_quick.as_mut().map(|developer| {
                // The Quick developer leaves any output colour table to the CPU.
                developer.develop_for_output(
                    bayer, quick, quick_white_balance,
                    || self.developed.get_or_insert_with(|| vec![0_u16; output_length]),
                    project.filter(|_| self.color_table.is_none()),
                )
            }) {
                Some(DeviceDevelopment::Projected) => {
                    self.last_development_used_cuda = true;
                    self.device_developed_frames += 1;
                    throw_if_cancellation_requested(cancellation_token)?;
                    return Ok(Some(DevelopedOutput::Projected));
                }
                Some(DeviceDevelopment::ReadBack) => true,
                _ => false,
            };
            #[cfg(not(feature = "gpu"))]
            let developed_on_device = false;
            if developed_on_device {
                self.last_development_used_cuda = true;
                self.device_developed_frames += 1;
            } else {
                // `cudaQuick?.Dispose(); cudaQuick = null;`
                #[cfg(feature = "gpu")]
                {
                    self.cuda_quick = None;
                }

                const BORDER_X: i32 = quick_demosaic::WORKING_BORDER_X;
                const BORDER_Y: i32 = quick_demosaic::WORKING_BORDER_Y;
                let output = self.developed.get_or_insert_with(|| vec![0_u16; output_length]);
                let padded_width = crop.width + BORDER_X * 2;
                let padded_height = crop.height + BORDER_Y * 2;
                let padded_length =
                    padded_width.checked_mul(padded_height).and_then(|pixels| pixels.checked_mul(3)).ok_or(Error::Overflow)? as usize;
                let packed = &mut self.raw_rgb.get_or_insert_with(|| vec![0_u16; padded_length])[..padded_length];
                quick_demosaic::develop_with_working_margins(
                    bayer,
                    mosaic_size.width,
                    mosaic_size.height,
                    rectangle,
                    red_site,
                    packed,
                    cancellation_token,
                    calibration.forward().len() as i32 - 1,
                )?;
                quick.apply(
                    packed,
                    padded_width,
                    padded_height,
                    (BORDER_X, BORDER_Y, crop.width, crop.height),
                    output,
                    quick_white_balance,
                    cancellation_token,
                )?;
            }

            false
        } else {
            if !detail_on_cpu && !(apply_optics && processor_stages) && !self.checked_cuda {
                self.ensure_hq_cuda_developer();
            }

            if keep_on_device {
                // GPU seam: doublefish-gpu (`cuda.TryDevelopOnDevice(bayer, highQualityRecipe, fixedWhiteBalance, optical,
                // deviceTable, preparation, components)`).
                self.device_frame = 0;
                self.last_development_used_cuda = false;
                return Ok(None);
            }

            let bayer: &[u16] = if own_mosaic {
                &self.mosaic.as_ref().expect("the mosaic was decoded above")[..mosaic_length]
            } else {
                self.decode_ahead.as_mut().expect("the frames are decoded ahead").take(frame_index, cancellation_token)?
            };
            // Shared, not borrowed: a failed component frame decodes its mosaic below, which takes the session.
            let recipe = &Arc::clone(self.high_quality_recipe.as_ref().expect("the recipe was built above"));
            let preparation = if has_preparation { self.bayer_preparation.clone() } else { None };
            let preparation = preparation.as_ref();
            // `!detailOnCpu && cuda is not null && !(applyOptics && processorStages) && cuda.TryDevelop(bayer,
            // highQualityRecipe, fixedWhiteBalance, output, optical, deviceTable, preparation)`. Not in the C#: a
            // frame whose kernels are not specified to write the processor's words is given to the device only
            // when that was asked for (see the module text).
            #[cfg(feature = "gpu")]
            let developed_with_table = {
                // On the device the optical corrections and the colour table are stages of the same run.
                let device_table = if processor_stages { None } else { self.color_table.as_ref() };
                let developed = match self.cuda.as_mut() {
                    Some(cuda) if !detail_on_cpu && !(apply_optics && processor_stages)
                        && (self.device_arithmetic
                            || DeviceHqFrameDeveloper::gives_processor_words(
                                self.fuse_cuda_camera_matrix,
                                recipe,
                                preparation.map(Arc::as_ref),
                            )) => {
                        // A colour table pending on the CPU must be applied before projection.
                        let project = project.filter(|_| !processor_stages);
                        match cuda.develop_for_output(
                            bayer, recipe, fixed_white_balance,
                            || self.developed.get_or_insert_with(|| vec![0_u16; output_length]).as_mut_slice(),
                            optical.as_ref(), device_table, preparation, components, project,
                        ) {
                            DeviceDevelopment::Projected => {
                                self.last_development_used_cuda = true;
                                self.device_frame = 1;
                                self.device_developed_frames += 1;
                                self.component_developed_frames += i64::from(components);
                                throw_if_cancellation_requested(cancellation_token)?;
                                return Ok(Some(DevelopedOutput::Projected));
                            }
                            DeviceDevelopment::ReadBack => true,
                            DeviceDevelopment::Failed => false,
                        }
                    }
                    _ => false,
                };
                developed.then_some(device_table.is_some())
            };
            #[cfg(not(feature = "gpu"))]
            let developed_with_table: Option<bool> = None;
            if developed_with_table.is_some() {
                self.last_development_used_cuda = true;
                self.device_developed_frames += 1;
                self.component_developed_frames += i64::from(components);
            } else {
                // A failed device frame returns to Bayer. The C# answers null to `keepOnDevice`, and its caller
                // asks for the same frame again without it: the prefetch is drained and the mosaic decoded.
                // Here the frame is still owed to this call, so the same happens before the processor develops.
                let bayer: &[u16] = if components {
                    self.return_to_bayer(frame_index, cancellation_token)?;
                    &self.mosaic.as_ref().expect("the mosaic was decoded above")[..mosaic_length]
                } else {
                    bayer
                };
                let output = self.developed.get_or_insert_with(|| vec![0_u16; output_length]);
                hq_frame_developer::develop(
                    bayer,
                    mosaic_size.width,
                    mosaic_size.height,
                    rectangle,
                    calibration,
                    recipe,
                    output,
                    cancellation_token,
                    Some(fixed_white_balance),
                    optical.as_ref(),
                    sharpness,
                    self.settings.noise_reduction,
                    preparation.map(Arc::as_ref),
                    self.correct_aberration_before_noise,
                )?;
            }

            developed_with_table == Some(true)
        };

        let output = &mut self.developed.as_mut().expect("the output was allocated above")[..output_length];
        if let (Some(color_table), false) = (&self.color_table, table_applied) {
            color_table.apply_rgb48_words(output, crop.width, crop.height, cancellation_token)?;
        }

        throw_if_cancellation_requested(cancellation_token)?;
        Ok(Some(DevelopedOutput::Pixels(output)))
    }

    fn ensure_hq_cuda_developer(&mut self) {
        if self.checked_cuda {
            return;
        }

        // `cuda = CudaHqFrameDeveloper.TryCreate(mosaicSize, crop, calibration, highQualityRecipe, fuseCudaCameraMatrix,
        // useCalibratedBayer, useNominalBayer: camera.RoundToNominalBayer, componentStream: allowPlaybackComponents ?
        // file.Video.Stream : null)`.
        // Not in the C#: no developer is made for a session that fuses the camera matrix unless that arithmetic
        // was asked for, because none of its frames would be given to it.
        #[cfg(feature = "gpu")]
        if self.device_arithmetic || !self.fuse_cuda_camera_matrix {
            self.cuda = self.gpu.and_then(|context| {
                DeviceHqFrameDeveloper::try_create(
                    context,
                    self.mosaic_size.width,
                    self.mosaic_size.height,
                    (self.crop.x, self.crop.y, self.crop.width, self.crop.height),
                    self.calibration,
                    self.fuse_cuda_camera_matrix,
                    self.use_calibrated_bayer,
                    self.camera.round_to_nominal_bayer,
                    self.allow_playback_components.then(|| &self.file.video().stream),
                )
            });
        }

        #[cfg(not(feature = "gpu"))]
        let _ = self.fuse_cuda_camera_matrix;
        self.checked_cuda = true;
    }

    /// `EnsureHqCudaDeveloper(); components = cuda is { CanDevelopComponents: true }`. Not in the C#: as
    /// for every frame of this port, the device is asked only when its kernels are specified to write the
    /// processor's words for this frame, or that arithmetic was asked for (see the module text); a frame
    /// that would then be developed on the processor is decoded as a mosaic.
    #[cfg(feature = "gpu")]
    fn can_develop_components(&mut self, has_preparation: bool) -> bool {
        self.ensure_hq_cuda_developer();
        let Some(recipe) = self.high_quality_recipe.as_ref() else {
            return false;
        };
        let preparation = if has_preparation { self.bayer_preparation.as_deref() } else { None };
        self.cuda.as_ref().is_some_and(DeviceHqFrameDeveloper::can_develop_components)
            && (self.device_arithmetic
                || DeviceHqFrameDeveloper::gives_processor_words(self.fuse_cuda_camera_matrix, recipe, preparation))
    }

    /// Without the cargo feature `gpu` there is no device developer to take the components.
    #[cfg(not(feature = "gpu"))]
    fn can_develop_components(&mut self, _has_preparation: bool) -> bool {
        self.ensure_hq_cuda_developer();
        false
    }

    /// What the C# does between a `keepOnDevice` frame the device failed on and the same frame asked
    /// for again without it: the prefetch workers are drained before the format of their buffers
    /// changes, and the frame is decoded as a mosaic into the session's buffer, which held its
    /// components.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    fn return_to_bayer(&mut self, frame_index: i64, cancellation_token: &CancellationToken) -> Result<()> {
        self.discard_playback_prefetch()?;
        self.prefetch_components.store(false, Ordering::SeqCst);
        let mosaic_length = self.mosaic_length as usize;
        let mosaic = self.mosaic.as_mut().expect("the frame was decoded into the session's buffer");
        let linked = LinkedCrxToken::new(cancellation_token);
        self.decoder
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .decode_bayer_file(&self.file, frame_index as i32, self.processing_scale, &mut mosaic[..mosaic_length], linked.token())
            .map_err(from_crx_error)
    }

    /// `PrepareCalibratedBayer`: true when [`Self::bayer_preparation`] is the preparation of this
    /// frame, false when the frame has none (null in the C#).
    fn prepare_calibrated_bayer(&mut self, recorded_range: Option<i32>, as_shot: RawWhiteBalanceGains) -> bool {
        let Some(recorded_range) = recorded_range.filter(|&range| self.use_calibrated_bayer && range > 0) else {
            return false;
        };

        let red = to_fixed_gain(as_shot.red);
        let blue = to_fixed_gain(as_shot.blue);
        if red < 1 || blue < 1 {
            return false;
        }

        let key = (recorded_range, red, blue);
        if self.bayer_key != Some(key) {
            self.bayer_preparation = Some(Arc::new(LinearHqBayer::new(
                self.calibrated_bayer_tables,
                key.0,
                key.1,
                key.2,
                self.camera.add_hq_cpu_black_before_truncation,
                self.camera.round_to_nominal_bayer,
            )));
            self.bayer_key = Some(key);
        }

        true
    }

    /// `DecodePlaybackFrame`, for the prefetch worker: the components when the device developer
    /// takes them, the mosaic otherwise.
    fn decode_playback_frame(&self) -> PrefetchDecode {
        let decoder = Arc::clone(&self.decoder);
        let file = Arc::clone(&self.file);
        let components = Arc::clone(&self.prefetch_components);
        let processing_scale = self.processing_scale;
        let mosaic_length = self.mosaic_length as usize;
        Arc::new(move |frame_index, buffer, cancellation_token| {
            let mut decoder = decoder.lock().unwrap_or_else(PoisonError::into_inner);
            if components.load(Ordering::SeqCst) {
                decoder.decode_components_file(&file, frame_index, processing_scale, as_signed(&mut buffer[..mosaic_length]), cancellation_token)
            } else {
                decoder.decode_bayer_file(&file, frame_index, processing_scale, &mut buffer[..mosaic_length], cancellation_token)
            }
        })
    }

    /// `DecodeSecondPlaybackFrame`.
    fn decode_second_playback_frame(&self, second_playback_decoder: &Arc<Mutex<CrxDecoder>>) -> PrefetchDecode {
        let decoder = Arc::clone(second_playback_decoder);
        let file = Arc::clone(&self.file);
        let processing_scale = self.processing_scale;
        let mosaic_length = self.mosaic_length as usize;
        Arc::new(move |frame_index, buffer, cancellation_token| {
            decoder.lock().unwrap_or_else(PoisonError::into_inner).decode_components_file(
                &file,
                frame_index,
                processing_scale,
                as_signed(&mut buffer[..mosaic_length]),
                cancellation_token,
            )
        })
    }

    fn queue_playback_frames(
        &mut self,
        next: i32,
        end_frame_exclusive: i64,
        components: bool,
        cancellation_token: &CancellationToken,
    ) -> Result<()> {
        let first = self.playback_prefetch.as_mut().expect("the prefetch exists when frames are queued");
        let second = match self.second_playback_prefetch.as_mut() {
            Some(second) if components => second,
            _ => return first.start(next, cancellation_token),
        };

        let following = if i64::from(next) + 1 < end_frame_exclusive { Some(next + 1) } else { None };
        let discard_first = match first.pending_frame() {
            Some(pending) if pending != next && Some(pending) != following => first.discard(),
            _ => Ok(()),
        };
        let discard_second = match second.pending_frame() {
            Some(pending) if pending != next && Some(pending) != following => second.discard(),
            _ => Ok(()),
        };
        finish_discards(discard_first, discard_second)?;

        throw_if_cancellation_requested(cancellation_token)?;
        let mut schedule = |index: i32| -> Result<()> {
            if first.pending_frame() == Some(index) || second.pending_frame() == Some(index) {
                return Ok(());
            }

            if first.pending_frame().is_none() { first.start(index, cancellation_token) } else { second.start(index, cancellation_token) }
        };
        schedule(next)?;
        if let Some(frame) = following {
            schedule(frame)?;
        }

        Ok(())
    }

    /// Ends the frames that are being decoded ahead for playback and waits until they have ended.
    pub(crate) fn discard_playback_prefetch(&mut self) -> Result<()> {
        let first = self.playback_prefetch.as_mut().map_or(Ok(()), CinemaRawPlaybackPrefetch::discard);
        let second = self.second_playback_prefetch.as_mut().map_or(Ok(()), CinemaRawPlaybackPrefetch::discard);
        finish_discards(first, second)
    }

    fn read_click_white_balance(&mut self, cancellation_token: &CancellationToken) -> Result<Option<RawWhiteBalanceGains>> {
        let Some(sample) = self.settings.click_white_balance else {
            return Ok(None);
        };
        if sample.frame_index < 0 || sample.frame_index >= i64::from(self.file.frame_count()) {
            return Ok(None);
        }

        let Some(white) = self
            .metadata
            .read_frame(sample.frame_index, cancellation_token, false)?
            .and_then(|frame| frame.white_balance)
            .filter(|white| white.baked_red > 0 && white.baked_blue > 0)
        else {
            return Ok(None);
        };

        // The SDK samples the selected CRX level and caches the resulting gains for following frames.
        let mosaic_length = self.mosaic_length as usize;
        let mosaic = &mut self.mosaic.get_or_insert_with(|| vec![0_u16; mosaic_length])[..mosaic_length];
        {
            let linked = LinkedCrxToken::new(cancellation_token);
            self.decoder
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .decode_bayer_file(&self.file, sample.frame_index as i32, self.processing_scale, mosaic, linked.token())
                .map_err(from_crx_error)?;
        }

        let crop = (self.crop.x, self.crop.y, self.crop.width, self.crop.height);
        if self.camera.bit_depth == 14 {
            return raw_white_balance::measure_click(
                mosaic,
                self.mosaic_size.width,
                crop,
                self.file.video().stream.cfa_layout as i32,
                self.calibration.forward(),
                512,
                sample,
            )
            .map(Some)
            .map_err(from_development_error);
        }

        let click_response: &[u16] = if self.camera.is_eos_r5c {
            let picture = self.file.video().get_picture_window(CrxScale::Full);
            RawCalibrationTables::r5c_click_response(picture.width == 8192 && picture.height == 4320)
        } else {
            self.calibration.forward()
        };
        Ok(raw_white_balance::from_r5c_click(mosaic, self.mosaic_size.width, crop, click_response, &white, sample)?)
    }
}

/// `FinishDiscardsAsync`: both discards have run; the failure of the second one comes first, as
/// an exception of a `finally` block replaces the one in flight.
fn finish_discards(first: Result<()>, second: Result<()>) -> Result<()> {
    second?;
    first
}

impl Drop for CinemaRawFullDevelopmentSession {
    fn drop(&mut self) {
        let _ = self.discard_playback_prefetch();
        // The workers end before the decoders and the file they use go.
        self.playback_prefetch = None;
        self.second_playback_prefetch = None;
        self.second_playback_decoder = None;
        self.decode_ahead = None;
    }
}
