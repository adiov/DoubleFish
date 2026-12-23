//! Port of src/DoubleFish.Core/FFmpeg/CinemaRawDevelopmentSession.cs.
//!
//! Develops indexed RAW frames once before the source preview, remap or export. One session
//! reuses the packed decode buffer and colour transform.
//!
//! A session first tries the managed developer ([`CinemaRawFullDevelopmentSession`]) and falls
//! back to the external tools ([`CinemaRawFrameSource`]) with the general colour development of
//! `color::raw_color_development`.
//!
//! The C# class is `IDisposable` and its methods are asynchronous; here the methods block and
//! dropping the session releases everything. A session is used from one thread at a time.
//!
//! `CudaCubeLut` (a LUT applied to a frame in device memory) is [`DeviceCubeLut`] with the cargo
//! feature `gpu`: a frame the developer left on the device goes through the table there and on to
//! the projector ([`CinemaRawDevelopmentSession::read_planar_or_project_predicted`]), with the
//! words of the processor stage ([`write_planar_frame`]).

use std::sync::{Arc, Mutex, PoisonError};
use std::time::SystemTime;

use doublefish_crx::CrxScale;
use rayon::prelude::*;

use crate::api::{
    ColorTransform, FactoryLensModel, MediaInfo, RawColorSpace, RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode,
};
use crate::color::cube_lut::CubeLut;
use crate::color::matrix3x3::Vector3;
use crate::color::raw_color_development::{DevelopmentError, RawColorDevelopment};
use crate::color::{cube_lut_reader, lut_provider};
use crate::support::dotnet_math;
use crate::CancellationToken;

use super::cinema_raw_decode_ahead;
use super::cinema_raw_frame_source::{CacheIdentity, CinemaRawFrameSource};
use super::cinema_raw_full_development_session::{CinemaRawFullDevelopmentSession, PredictNextFrame, TryOpenOptions};
use super::precise_frame_format;
use super::precise_preview;
use super::{throw_if_cancellation_requested, Error, Result};

// RAW adjustment sliders usually request the same frame repeatedly.
// Preserve a single undecorated source frame for those requests.
static LATEST_PREVIEW_FRAME: Mutex<Option<Arc<CachedFrame>>> = Mutex::new(None);

#[derive(Clone, Debug, PartialEq)]
struct PreviewFrameKey {
    source_path: String,
    file_length: u64,
    file_last_write_utc: SystemTime,
    width: i32,
    height: i32,
    quick_development: bool,
    frame_index: i64,
    decoder: CacheIdentity,
}

#[derive(Debug)]
struct CachedFrame {
    key: PreviewFrameKey,
    pixels: Vec<u8>,
}

/// `CudaCubeLut.Allowed`: the switch of the LUT stage on the device.
// GPU seam: doublefish-gpu.
fn cuda_cube_lut_allowed() -> bool {
    std::env::var("DOUBLEFISH_CUDA_LUT").ok().as_deref() != Some("0")
}

/// The C# `CudaCubeLut`: a [`CubeLut`] applied to a developed frame that lies on the device (packed
/// 16-bit R, G, B), for the export that projects the picture without bringing it back to system
/// memory. The kernel (`apply_cube.wgsl` of doublefish-gpu) interpolates with about 48 bits where
/// the processor has 53 and names the few pixels whose rounding that could change; those are
/// computed here by [`CubeLut::sample_tetrahedral`], so every word equals the processor's.
#[cfg(feature = "gpu")]
pub(crate) struct DeviceCubeLut {
    stage: doublefish_gpu::CubeLutStage<'static>,
    /// False after a failed kernel; the caller then keeps the table on the processor.
    usable: bool,
    last_flagged_pairs: usize,
}

#[cfg(feature = "gpu")]
impl DeviceCubeLut {
    /// `TryCreate`: uploads the table and reserves one frame of `pixel_count` pixels, or `None` when
    /// the device cannot be used, has no room for them, or the table is not one the kernel was
    /// made for (see `doublefish_gpu::CubeLutStage::new`).
    pub(crate) fn try_create(lut: &CubeLut, pixel_count: usize) -> Option<DeviceCubeLut> {
        let context = crate::gpu::context()?;
        let (cells, weights) = lut.device_axis()?;
        let mut stage = doublefish_gpu::CubeLutStage::new(context, lut.size() as usize, lut.values(), &cells, &weights, pixel_count).ok()?;
        Self::gives_the_processors_words(&mut stage, lut, pixel_count).then_some(DeviceCubeLut { stage, usable: true, last_flagged_pairs: 0 })
    }

    /// Not in the C#, whose kernel runs on one vendor's devices: a short frame of fixed samples goes
    /// through the new stage and is compared with the processor's. A device whose arithmetic does
    /// not keep the kernel's exact sums (none is known) fails here, and the table stays on the
    /// processor.
    fn gives_the_processors_words(stage: &mut doublefish_gpu::CubeLutStage<'static>, lut: &CubeLut, pixel_count: usize) -> bool {
        let pixels = pixel_count.min(1 << 15);
        // A fixed sequence over all codes, with both ends of the range.
        let mut state = 0x2545_F491_u32;
        let source: Vec<u16> = (0..3 * pixels)
            .map(|index| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match index % 61 {
                    0 => 0,
                    1 => u16::MAX,
                    _ => (state >> 16) as u16,
                }
            })
            .collect();
        let mut device = vec![0_u16; source.len()];
        let Ok(flagged) = stage.apply_short(&source, &mut device) else { return false };
        let undecided: std::collections::HashSet<usize> = flagged.iter().map(|pair| pair.pair as usize).collect();
        let scale = 1.0 / (f64::from(1) * f64::from(u16::MAX));
        source.chunks_exact(3).zip(device.chunks_exact(3)).enumerate().all(|(pixel, (rgb, actual))| {
            let colour =
                lut.sample_tetrahedral(Vector3::new(f64::from(rgb[0]) * scale, f64::from(rgb[1]) * scale, f64::from(rgb[2]) * scale));
            undecided.contains(&(pixel / 2)) || actual == [to_sample(colour.x), to_sample(colour.y), to_sample(colour.z)]
        })
    }

    /// `TryApply`: applies the table to the packed frame and leaves the result in [`Self::frame`].
    /// False: nothing usable was written, and the stage is unusable from then on.
    fn try_apply(&mut self, lut: &CubeLut, packed_rgb: doublefish_gpu::ResidentRgb16<'_>) -> bool {
        if !self.usable {
            return false;
        }

        let flagged = self.stage.apply(packed_rgb).map(<[doublefish_gpu::CubeFlaggedPair]>::to_vec);
        self.finish(lut, flagged)
    }

    /// For tests: the same for a packed frame in system memory, and the frame it leaves.
    #[cfg(test)]
    pub(crate) fn try_apply_words(&mut self, lut: &CubeLut, packed_rgb: &[u16], output: &mut [u16]) -> bool {
        let flagged = self.stage.apply_words(packed_rgb).map(<[doublefish_gpu::CubeFlaggedPair]>::to_vec);
        self.finish(lut, flagged) && self.stage.read_frame(output).is_ok()
    }

    /// For tests: the stage without the upload and the read-back of the frame, as in an export.
    #[cfg(test)]
    pub(crate) fn try_apply_uploaded_again(&mut self, lut: &CubeLut) -> bool {
        let flagged = self.stage.apply_uploaded_again().map(<[doublefish_gpu::CubeFlaggedPair]>::to_vec);
        self.finish(lut, flagged)
    }

    /// Pixel pairs of the last frame that the processor computed itself.
    #[cfg(test)]
    pub(crate) fn last_flagged_pairs(&self) -> usize {
        self.last_flagged_pairs
    }

    fn finish(&mut self, lut: &CubeLut, flagged: std::result::Result<Vec<doublefish_gpu::CubeFlaggedPair>, doublefish_gpu::GpuError>) -> bool {
        let stage = &mut self.stage;
        let applied = flagged.and_then(|flagged| {
            // The pixels the kernel left to the processor: the processor stage for one sample per pixel.
            let scale = 1.0 / (f64::from(1) * f64::from(u16::MAX));
            let samples: Vec<u16> = flagged
                .iter()
                .flat_map(|pair| pair.source.chunks_exact(3).map(|rgb| (rgb[0], rgb[1], rgb[2])).collect::<Vec<_>>())
                .flat_map(|(red, green, blue)| {
                    let colour =
                        lut.sample_tetrahedral(Vector3::new(f64::from(red) * scale, f64::from(green) * scale, f64::from(blue) * scale));
                    [to_sample(colour.x), to_sample(colour.y), to_sample(colour.z)]
                })
                .collect();
            stage.patch(&samples).map(|()| flagged.len())
        });
        self.usable = applied.is_ok();
        self.last_flagged_pairs = applied.unwrap_or(0);
        self.usable
    }

    /// `Frame`: the frame the last [`Self::try_apply`] wrote.
    fn frame(&self) -> doublefish_gpu::ResidentRgb16<'_> {
        self.stage.frame()
    }
}

fn from_development_error(error: DevelopmentError) -> Error {
    match error {
        DevelopmentError::Api(error) => Error::Api(error),
        DevelopmentError::Color(error) => error.into(),
    }
}

pub(crate) struct CinemaRawDevelopmentSession {
    source: MediaInfo,
    settings: RawDevelopmentSettings,
    lens: Option<FactoryLensModel>,
    processing_scale: CrxScale,
    export_optics: bool,
    decoder: Option<CinemaRawFrameSource>,
    buffer: Option<Vec<u8>>,
    managed: Option<CinemaRawFullDevelopmentSession>,
    checked_managed: bool,
    buffer_length: i32,
    width: i32,
    height: i32,
    decoded_width: i32,
    decoded_height: i32,
    half_size: bool,
    /// Length and time of the last write of the source file.
    preview_file: Option<(u64, SystemTime)>,
    lut: Option<CubeLut>,
    // GPU seam: doublefish-gpu (`CudaCubeLut? _deviceLut`).
    #[cfg(feature = "gpu")]
    device_lut: Option<DeviceCubeLut>,
    checked_device_lut: bool,
    development: Option<RawColorDevelopment>,
    /// The choice between the processor and the device of the thread that made the session
    /// (`CudaProgram.ProcessorSelection`, which the C# carries in an `AsyncLocal`): the managed
    /// developer is opened with it, on whichever thread reads the first frame.
    processor: crate::gpu::ProcessorSelection,

    /// Lets the decoder work ahead up to this exclusive frame index for export or playback.
    /// `None` decodes frames only on request. (An `init` property in the C#: set it before the
    /// first frame is read.)
    pub(crate) end_of_frames_in_order: Option<i64>,

    /// Not in the C#: with `end_of_frames_in_order`, decodes more frames at once for an encoder that
    /// would otherwise wait for them ([`cinema_raw_decode_ahead::frames_in_flight`]).
    pub(crate) decode_for_fast_encoder: bool,

    /// (An `init` property in the C#.)
    pub(crate) use_parallel_finest_bands: bool,

    /// Uses the recorded camera and lens response for display and export. (An `init` property in the C#.)
    pub(crate) use_rendering_calibration: bool,

    /// (An `init` property in the C#.)
    pub(crate) use_installed_paused_optics: bool,
}

// The export reads its frames on a thread of its own: the session has to be movable to it.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<CinemaRawDevelopmentSession>();
    assert_send::<super::cinema_raw_playback::CinemaRawPlayback>();
};

impl CinemaRawDevelopmentSession {
    /// C# defaults: `reuse_preview_frame` false, `lens` null, `processing_scale` null,
    /// `export_optics` false.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        source: &MediaInfo,
        settings: &RawDevelopmentSettings,
        color: &ColorTransform,
        width: i32,
        height: i32,
        reuse_preview_frame: bool,
        lens: Option<&FactoryLensModel>,
        processing_scale: Option<CrxScale>,
        export_optics: bool,
    ) -> Result<CinemaRawDevelopmentSession> {
        let half_size = processing_scale != Some(CrxScale::Full)
            && settings.quick_development
            && source.width % 2 == 0
            && source.height % 2 == 0
            && width <= source.width / 2
            && height <= source.height / 2;
        let decoded_width = if half_size { source.width / 2 } else { source.width };
        let decoded_height = if half_size { source.height / 2 } else { source.height };
        let buffer_length = precise_frame_format::get_frame_bytes(decoded_width, decoded_height)?;
        let preview_file = if reuse_preview_frame {
            let file = std::fs::metadata(&source.path)?;
            Some((file.len(), file.modified()?))
        } else {
            None
        };
        crate::api::Error::throw_if_any_error(&settings.validate())?;
        let lut = match lut_provider::get_lut_path(color)? {
            Some(lut_path) => Some(cube_lut_reader::read(&lut_path)?),
            None => None,
        };
        Ok(CinemaRawDevelopmentSession {
            source: source.clone(),
            settings: settings.clone(),
            lens: lens.cloned(),
            processing_scale: processing_scale.unwrap_or(CrxScale::Full),
            export_optics,
            decoder: None,
            buffer: None,
            managed: None,
            checked_managed: false,
            buffer_length,
            width,
            height,
            decoded_width,
            decoded_height,
            half_size,
            preview_file,
            lut,
            #[cfg(feature = "gpu")]
            device_lut: None,
            checked_device_lut: false,
            development: None,
            processor: crate::gpu::processor_selection(),
            end_of_frames_in_order: None,
            decode_for_fast_encoder: false,
            use_parallel_finest_bands: false,
            use_rendering_calibration: false,
            use_installed_paused_optics: false,
        })
    }

    /// Develops the frame and leaves it in CUDA memory as packed 16-bit R, G, B of the source size, for
    /// the CUDA projectors. Returns its device address, valid until the next frame is developed, or 0
    /// when this frame has to go through [`Self::read_planar_frame`] because device development,
    /// output dimensions, or the LUT are unsupported. The ordinary reduced sensor view can request the
    /// full developed picture.
    ///
    /// A LUT is the last stage here as it is in [`Self::read_planar_frame`]: after the development
    /// (with its optical corrections and colour table), before anything is projected (`CudaCubeLut`,
    /// the same words as the processor stage).
    ///
    /// This port has no device: the answer is always 0.
    ///
    /// C# defaults: `allow_quick_device_frame` false, `predict_next_frame` null,
    /// `end_frame_exclusive` null, `for_reduced_sensor_preview` false.
    pub(crate) fn try_develop_on_device(
        &mut self,
        frame_index: i64,
        cancellation_token: &CancellationToken,
        allow_quick_device_frame: bool,
        predict_next_frame: Option<PredictNextFrame<'_>>,
        end_frame_exclusive: Option<i64>,
        for_reduced_sensor_preview: bool,
    ) -> Result<u64> {
        let source_size = self.width == self.source.width && self.height == self.source.height;
        if !source_size
            && (!for_reduced_sensor_preview
                || self.processing_scale != CrxScale::Full
                || self.lut.is_some()
                || !(!self.settings.quick_development
                    && self.settings.color_space == RawColorSpace::CinemaGamut
                    && self.settings.gamma == RawGamma::CanonLog2))
        {
            return Ok(0);
        }

        if self.lut.is_some() && !self.device_lut_possible() {
            return Ok(0);
        }

        self.open_managed(cancellation_token)?;
        let Some(managed) = self.managed.as_mut() else {
            return Ok(0);
        };
        if !source_size && (managed.width() != self.source.width || managed.height() != self.source.height) {
            return Ok(0);
        }

        let on_device = managed
            .try_develop(frame_index, cancellation_token, true, allow_quick_device_frame, predict_next_frame, end_frame_exclusive)?
            .is_some_and(<[u16]>::is_empty);
        let developed = if on_device { managed.device_frame() } else { 0 };
        if developed == 0 || self.lut.is_none() {
            return Ok(developed);
        }

        // The table is uploaded when the first frame has been developed on the device, so that an export
        // whose frames never stay there (a detail stage on the processor, say) reserves nothing for it.
        // GPU seam: doublefish-gpu (`_deviceLut = CudaCubeLut.TryCreate(_lut, checked(_width * _height))`,
        // `_deviceLut.TryApply(developed)`, `_deviceLut.Frame`). The frames of this engine do not travel
        // as device addresses: its device table is applied in `read_planar_or_project_predicted`.
        self.checked_device_lut = true;
        Ok(0)
    }

    /// Not in the C#: the number of frames of this session a developer on the device developed
    /// (`CinemaRawFullDevelopmentSession::device_developed_frames`), for the report of an export.
    /// Always 0 without the cargo feature `gpu`.
    pub(crate) fn device_developed_frames(&self) -> i64 {
        self.managed.as_ref().map_or(0, CinemaRawFullDevelopmentSession::device_developed_frames)
    }

    pub(crate) fn has_two_frame_lookahead(&self) -> bool {
        self.managed.as_ref().is_some_and(CinemaRawFullDevelopmentSession::has_two_frame_lookahead)
    }

    pub(crate) fn discard_playback_prefetch(&mut self) -> Result<()> {
        self.managed.as_mut().map_or(Ok(()), CinemaRawFullDevelopmentSession::discard_playback_prefetch)
    }

    // False once the LUT is known not to run on the device (the switch, no room for it, a failed kernel):
    // the frames of the rest of the session then go to the processor without being developed twice.
    fn device_lut_possible(&self) -> bool {
        // GPU seam: doublefish-gpu (`_checkedDeviceLut ? _deviceLut is { Usable: true } : CudaCubeLut.Allowed`).
        if !self.checked_device_lut {
            return cuda_cube_lut_allowed();
        }

        #[cfg(feature = "gpu")]
        {
            self.device_lut.as_ref().is_some_and(|lut| lut.usable)
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    /// `OpenManagedAsync`: opens the managed developer at the first call; `self.managed` is `None`
    /// afterwards when this clip is not for it.
    fn open_managed(&mut self, cancellation_token: &CancellationToken) -> Result<()> {
        if !self.checked_managed {
            let _selection = crate::gpu::ProcessorScope::with(self.processor);
            self.managed = CinemaRawFullDevelopmentSession::try_open(
                &self.source,
                &self.settings,
                cancellation_token,
                TryOpenOptions {
                    lens: self.lens.as_ref(),
                    processing_scale: self.processing_scale,
                    export_optics: self.export_optics,
                    use_rendering_calibration: self.use_rendering_calibration,
                    use_parallel_finest_bands: self.use_parallel_finest_bands && self.end_of_frames_in_order.is_none(),
                    use_installed_paused_optics: self.use_installed_paused_optics,
                    ..TryOpenOptions::default()
                },
            )?;
            if let (Some(end), Some(managed)) = (self.end_of_frames_in_order, self.managed.as_mut()) {
                managed.expect_frames_in_order(end, cinema_raw_decode_ahead::frames_in_flight(self.decode_for_fast_encoder));
            }

            self.checked_managed = true;
        }

        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn can_attempt_resident_projection(&self) -> bool {
        self.can_attempt_native_preview() && (self.width, self.height) == self.resident_raster_size()
    }

    /// The same for a session with a LUT: the developed frame can go through the table on the
    /// device ([`DeviceCubeLut`]) and on to a projector.
    #[cfg(feature = "gpu")]
    pub(crate) fn can_attempt_resident_projection_through_lut(&self) -> bool {
        self.lut.is_some()
            && self.device_lut_possible()
            && self.can_develop_resident()
            && (self.width, self.height) == self.resident_raster_size()
    }

    #[cfg(feature = "gpu")]
    pub(super) fn resident_raster_size(&self) -> (i32, i32) {
        let divisor = if self.settings.quick_development { self.processing_scale as i32 } else { 1 };
        (self.source.width / divisor, self.source.height / divisor)
    }

    /// One developed frame as 16-bit planar G, B, R of the session's size.
    pub(crate) fn read_planar_frame(&mut self, frame_index: i64, planar_rgb: &mut [u8], cancellation_token: &CancellationToken) -> Result<()> {
        self.read_planar_or_project(frame_index, || planar_rgb, cancellation_token, None).map(|_| ())
    }

    /// Returns true when the projection consumed the developed device frame. Otherwise fills the planar frame.
    pub(crate) fn read_planar_or_project<'a>(
        &mut self,
        frame_index: i64,
        planar_rgb: impl FnOnce() -> &'a mut [u8],
        cancellation_token: &CancellationToken,
        project: Option<&mut crate::gpu::ProjectDeveloped<'_>>,
    ) -> Result<bool> {
        self.read_planar_or_project_predicted(frame_index, planar_rgb, cancellation_token, None, None, project)
    }

    pub(crate) fn read_planar_or_project_predicted<'a>(
        &mut self,
        frame_index: i64,
        planar_rgb: impl FnOnce() -> &'a mut [u8],
        cancellation_token: &CancellationToken,
        predict: Option<PredictNextFrame<'_>>,
        end: Option<i64>,
        project: Option<&mut crate::gpu::ProjectDeveloped<'_>>,
    ) -> Result<bool> {
        self.open_managed(cancellation_token)?;
        #[cfg(feature = "gpu")]
        let device_lut_possible = self.lut.is_some() && self.device_lut_possible();
        if let Some(managed) = self.managed.as_mut() {
            let (width, height) = (managed.width(), managed.height());
            let project = project.filter(|_| width == self.width && height == self.height);
            // GPU seam: doublefish-gpu (`CudaCubeLut`). A LUT is the last stage before the projection:
            // a frame that stays on the device goes through the device table, and the projector gets
            // the table's frame. When the table cannot run there the frame comes back as pixels and
            // `write_planar_frame` applies the table, as for every frame without the feature.
            use super::cinema_raw_full_development_session::DevelopedOutput;
            #[cfg(feature = "gpu")]
            let developed = match (project, self.lut.as_ref()) {
                (Some(project), Some(lut)) if device_lut_possible => {
                    let (device_lut, checked, processor) = (&mut self.device_lut, &mut self.checked_device_lut, self.processor);
                    let pixel_count = width.max(0) as usize * height.max(0) as usize;
                    let mut through_lut = |input: crate::gpu::ProjectionInput<'_>| {
                        let crate::gpu::ProjectionInput::Resident(developed) = input else { return false };
                        // The table is uploaded when the first frame has stayed on the device.
                        if !*checked {
                            *checked = true;
                            let _selection = crate::gpu::ProcessorScope::with(processor);
                            *device_lut = DeviceCubeLut::try_create(lut, pixel_count);
                        }

                        let Some(stage) = device_lut.as_mut() else { return false };
                        stage.try_apply(lut, developed) && project(crate::gpu::ProjectionInput::Resident(stage.frame()))
                    };
                    managed.try_develop_for_output(frame_index, cancellation_token, false, false, predict, end, Some(&mut through_lut))?
                }
                (_, Some(_)) => managed.try_develop_for_output(frame_index, cancellation_token, false, false, predict, end, None)?,
                (project, None) => managed.try_develop_for_output(frame_index, cancellation_token, false, false, predict, end, project)?,
            };
            #[cfg(not(feature = "gpu"))]
            let developed = managed.try_develop_for_output(
                frame_index,
                cancellation_token,
                false,
                false,
                predict,
                end,
                project.filter(|_| self.lut.is_none()),
            )?;
            match developed {
                #[cfg(feature = "gpu")]
                Some(DevelopedOutput::Projected) => return Ok(true),
                Some(DevelopedOutput::Pixels(developed)) => {
                    write_planar_frame(developed, width, height, planar_rgb(), self.width, self.height, self.lut.as_ref(), cancellation_token)?;
                    return Ok(false);
                }
                None => {}
            }
        }
        let mut packed_rgb = self.buffer.take().unwrap_or_else(|| vec![0_u8; self.buffer_length as usize]);
        let outcome = self.read_tool_frame(frame_index, &mut packed_rgb, planar_rgb(), cancellation_token);
        self.buffer = Some(packed_rgb);
        outcome.map(|_| false)
    }

    /// The part of `ReadPlanarFrameAsync` that develops with the external tools.
    fn read_tool_frame(
        &mut self,
        frame_index: i64,
        packed_rgb: &mut [u8],
        planar_rgb: &mut [u8],
        cancellation_token: &CancellationToken,
    ) -> Result<()> {
        let mut same_as_sample = false;
        if self.development.is_none() {
            let mut gains = None;
            if let (RawWhiteBalanceMode::Click, Some(sample)) = (self.settings.white_balance, self.settings.click_white_balance) {
                self.decode_frame(sample.frame_index, packed_rgb, cancellation_token)?;
                gains = Some(
                    RawColorDevelopment::measure_white_balance(packed_rgb, self.decoded_width, self.decoded_height, sample)
                        .map_err(from_development_error)?,
                );
                same_as_sample = sample.frame_index == frame_index;
            }

            self.development = Some(
                RawColorDevelopment::create(
                    &self.settings,
                    self.source.raw_shooting_iso_speed,
                    self.source.raw_shooting_color_temperature_kelvin,
                    gains,
                    None,
                )
                .map_err(from_development_error)?,
            );
        }

        if !same_as_sample {
            self.decode_frame(frame_index, packed_rgb, cancellation_token)?;
        }

        let development = self.development.as_ref().expect("the development was created above");
        development.apply(packed_rgb, self.decoded_width, self.decoded_height, cancellation_token)?;
        write_planar_frame(
            &*packed_rgb,
            self.decoded_width,
            self.decoded_height,
            planar_rgb,
            self.width,
            self.height,
            self.lut.as_ref(),
            cancellation_token,
        )
    }

    /// Keeps the calibrated developer's true sensor raster for a native RGB24 preview. On a declined
    /// handoff the same decoded frame is available for the preview's ordinary CPU packing.
    #[cfg(feature = "gpu")]
    pub(crate) fn develop_native_preview(
        &mut self, frame: i64, expected_source: (i32, i32), token: &CancellationToken, predict: Option<PredictNextFrame<'_>>, end: Option<i64>,
        project: &mut crate::gpu::ProjectDeveloped<'_>,
    ) -> Result<Option<super::cinema_raw_full_development_session::DevelopedOutput<'_>>> {
        self.open_managed(token)?;
        let Some(managed) = self.managed.as_mut() else { return Ok(None) };
        if self.lut.is_some() || (managed.width(), managed.height()) != expected_source {
            return Ok(None);
        }
        managed.try_develop_for_output(frame, token, false, false, predict, end, Some(project))
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn can_attempt_native_preview(&self) -> bool {
        self.lut.is_none() && self.can_develop_resident()
    }

    /// True when the developer may leave this session's frames on the device.
    #[cfg(feature = "gpu")]
    fn can_develop_resident(&self) -> bool {
        !self.processor.use_cpu
            && (!self.settings.quick_development || self.settings.color_space == RawColorSpace::CinemaGamut)
            && !super::cinema_raw_full_development_session::uses_detail(&self.settings)
            && super::cinema_raw_full_development_session::can_consider(&self.source, &self.settings)
    }

    /// The frame from the managed developer as RGB24 rows (the high byte of every sample); false
    /// when this clip or frame is not for it.
    pub(crate) fn try_read_calibrated_preview_rgb24(
        &mut self,
        frame_index: i64,
        rgb: &mut [u8],
        planar_scratch: &mut [u8],
        cancellation_token: &CancellationToken,
    ) -> Result<bool> {
        self.open_managed(cancellation_token)?;
        let Some(managed) = self.managed.as_mut() else {
            return Ok(false);
        };
        let (managed_width, managed_height) = (managed.width(), managed.height());
        let Some(developed) = managed.try_develop(frame_index, cancellation_token, false, false, None, None)? else {
            return Ok(false);
        };

        throw_if_cancellation_requested(cancellation_token)?;
        if self.lut.is_none() && managed_width == self.width && managed_height == self.height {
            copy_high_bytes(developed, rgb)?;
        } else {
            write_planar_frame(
                developed,
                managed_width,
                managed_height,
                planar_scratch,
                self.width,
                self.height,
                self.lut.as_ref(),
                cancellation_token,
            )?;
            precise_preview::copy_planar_rgb16_to_rows8(planar_scratch, rgb, self.width, self.height, true);
        }

        Ok(true)
    }

    fn decode_frame(&mut self, frame_index: i64, packed_rgb: &mut [u8], cancellation_token: &CancellationToken) -> Result<()> {
        throw_if_cancellation_requested(cancellation_token)?;
        if self.decoder.is_none() {
            self.decoder = Some(CinemaRawFrameSource::open(&self.source)?);
        }

        let decoder = self.decoder.as_mut().expect("the decoder was opened above");
        let key = self.preview_file.map(|(file_length, file_last_write_utc)| PreviewFrameKey {
            source_path: self.source.path.clone(),
            file_length,
            file_last_write_utc,
            width: self.decoded_width,
            height: self.decoded_height,
            quick_development: self.settings.quick_development,
            frame_index,
            decoder: decoder.cache_identity(),
        });

        if let Some(key) = &key {
            let cached = LATEST_PREVIEW_FRAME.lock().unwrap_or_else(PoisonError::into_inner).clone();
            if let Some(cached) = cached.filter(|cached| cached.key == *key) {
                packed_rgb[..cached.pixels.len()].copy_from_slice(&cached.pixels);
                return Ok(());
            }
        }

        decoder.decode_frame(frame_index, packed_rgb, self.settings.quick_development, self.half_size, cancellation_token)?;
        if let Some(key) = key {
            throw_if_cancellation_requested(cancellation_token)?;
            let frame = Arc::new(CachedFrame { key, pixels: packed_rgb.to_vec() });
            *LATEST_PREVIEW_FRAME.lock().unwrap_or_else(PoisonError::into_inner) = Some(frame);
        }

        Ok(())
    }
}

/// `CinemaRawDevelopmentSession.GetDevelopedMediaInfo`.
pub(crate) fn get_developed_media_info(source: &MediaInfo, settings: &RawDevelopmentSettings) -> MediaInfo {
    RawColorDevelopment::get_developed_media_info(source, settings)
}

/// `CinemaRawDevelopmentSession.AllocateFrame`: a buffer for one frame of 16-bit planes.
pub(crate) fn allocate_frame(width: i32, height: i32) -> Result<Vec<u8>> {
    Ok(vec![0_u8; precise_frame_format::get_frame_bytes(width, height)? as usize])
}

pub(super) fn copy_high_bytes(source: &[u16], destination: &mut [u8]) -> Result<()> {
    if source.len() != destination.len() {
        return Err(Error::argument("The RGB24 buffer must hold one byte per source sample.", "destination"));
    }

    for (target, sample) in destination.iter_mut().zip(source) {
        *target = (sample >> 8) as u8;
    }

    Ok(())
}

/// Packed 16-bit R, G, B samples: the words themselves, or their bytes with the low byte first
/// (`ReadOnlyMemory<T>` seen through `MemoryMarshal.Cast<T, ushort>` in the C#).
pub(crate) trait PackedRgb16: Sync {
    fn sample(&self, index: usize) -> u16;
    fn sample_count(&self) -> usize;
}

impl PackedRgb16 for [u16] {
    #[inline]
    fn sample(&self, index: usize) -> u16 {
        self[index]
    }

    fn sample_count(&self) -> usize {
        self.len()
    }
}

impl PackedRgb16 for [u8] {
    #[inline]
    fn sample(&self, index: usize) -> u16 {
        u16::from_le_bytes([self[2 * index], self[2 * index + 1]])
    }

    fn sample_count(&self) -> usize {
        self.len() / 2
    }
}

/// `CinemaRawDevelopmentSession.WritePlanarFrame`: packed R, G, B to 16-bit planes G, B, R of
/// `width` x `height`, each output sample the mean of the source samples it covers, then through
/// the LUT when there is one.
///
/// # Errors
/// [`Error::Cancelled`]; an argument error when a buffer is too small for its size (the C# fails
/// with `IndexOutOfRangeException` there) or the output is larger than the source without a LUT
/// (`DivideByZeroException`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_planar_frame<Packed: PackedRgb16 + ?Sized>(
    packed_rgb: &Packed,
    source_width: i32,
    source_height: i32,
    planar_rgb: &mut [u8],
    width: i32,
    height: i32,
    lut: Option<&CubeLut>,
    cancellation_token: &CancellationToken,
) -> Result<()> {
    throw_if_cancellation_requested(cancellation_token)?;
    if width <= 0 || height <= 0 {
        return Ok(());
    }

    let (columns, rows) = (width as usize, height as usize);
    let length = columns * rows;
    const WORD: usize = size_of::<u16>();
    if planar_rgb.len() < 3 * length * WORD {
        return Err(Error::argument("The planar buffer does not hold three planes of the frame.", "planarRgb"));
    }

    if packed_rgb.sample_count() < 3 * source_width.max(0) as usize * source_height.max(0) as usize {
        return Err(Error::argument("The packed buffer does not hold the source frame.", "packedRgb"));
    }

    let (first, rest) = planar_rgb[..3 * length * WORD].split_at_mut(length * WORD);
    let (second, third) = rest.split_at_mut(length * WORD);
    let planes = first.par_chunks_mut(columns * WORD).zip(second.par_chunks_mut(columns * WORD)).zip(third.par_chunks_mut(columns * WORD));
    let write = |target: &mut [u8], x: usize, value: u16| target[x * WORD..(x + 1) * WORD].copy_from_slice(&value.to_le_bytes());

    if source_width == width && source_height == height && lut.is_none() {
        return planes.enumerate().try_for_each(|(y, ((green_row, blue_row), red_row))| {
            throw_if_cancellation_requested(cancellation_token)?;
            for x in 0..columns {
                let index = y * columns + x;
                write(green_row, x, packed_rgb.sample(3 * index + 1));
                write(blue_row, x, packed_rgb.sample(3 * index + 2));
                write(red_row, x, packed_rgb.sample(3 * index));
            }

            Ok(())
        });
    }

    if lut.is_none() && (width > source_width || height > source_height) {
        return Err(Error::argument("The frame cannot be enlarged.", "width"));
    }

    planes.enumerate().try_for_each(|(y, ((green_row, blue_row), red_row))| {
        throw_if_cancellation_requested(cancellation_token)?;
        let y = y as i32;
        let y_start = y * source_height / height;
        let y_end = (y + 1) * source_height / height;
        for x in 0..width {
            let x_start = x * source_width / width;
            let x_end = (x + 1) * source_width / width;
            let mut red = 0_i64;
            let mut green = 0_i64;
            let mut blue = 0_i64;
            for sample_y in y_start..y_end {
                let first = ((sample_y * source_width + x_start) * 3) as usize;
                let end = first + ((x_end - x_start) * 3) as usize;
                let mut index = first;
                while index < end {
                    red += i64::from(packed_rgb.sample(index));
                    green += i64::from(packed_rgb.sample(index + 1));
                    blue += i64::from(packed_rgb.sample(index + 2));
                    index += 3;
                }
            }

            let count = (x_end - x_start) * (y_end - y_start);
            let target = x as usize;
            match lut {
                None => {
                    let count = i64::from(count);
                    write(green_row, target, ((green + count / 2) / count) as u16);
                    write(blue_row, target, ((blue + count / 2) / count) as u16);
                    write(red_row, target, ((red + count / 2) / count) as u16);
                }
                Some(lut) => {
                    let scale = 1.0 / (f64::from(count) * f64::from(u16::MAX));
                    let colour = lut.sample_tetrahedral(Vector3::new(red as f64 * scale, green as f64 * scale, blue as f64 * scale));
                    write(green_row, target, to_sample(colour.y));
                    write(blue_row, target, to_sample(colour.z));
                    write(red_row, target, to_sample(colour.x));
                }
            }
        }

        Ok(())
    })
}

fn to_sample(value: f64) -> u16 {
    (dotnet_math::clamp(value, 0.0, 1.0) * f64::from(u16::MAX)).round_ties_even() as u16
}
