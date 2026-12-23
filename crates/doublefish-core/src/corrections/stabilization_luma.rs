//! Port of src/DoubleFish.Core/Corrections/StabilizationLuma.cs.
//!
//! Develops RAW stabilization luma with the full-quality recipe and as-shot settings.
//!
//! The C# class wraps a `CinemaRawFullDevelopmentSession` of the FFmpeg folder; here it wraps the
//! trait that names it ([`super::seams::CinemaRawFullDevelopment`]), which the session itself
//! implements and the tests stand in for.
//!
//! GPU seam: doublefish-gpu: the C# keeps the developed frame in the memory of the graphics card
//! when it can and computes the luma there (`CudaStabilizationLuma`). With the cargo feature `gpu`
//! the decoder does both in one call (`CinemaRawFullDevelopment::try_develop_stabilization_luma`,
//! the kernel `stabilization_luma` of doublefish-gpu); the places are marked in
//! [`StabilizationLuma::try_read_into`].
//!
//! The C# with CUDA fuses the camera matrix and the luma weights, which gives other words than its
//! processor path. Here the device takes the processor's arithmetic for the EOS R5 C analysis, so the
//! motion path is the same with and without a device. The fused arithmetic is for
//! `DOUBLEFISH_GPU_ARITHMETIC=1` only. The R5 Mark II accuracy mode stays on the processor: its
//! calibrated Bayer preparation has no such road.

use std::sync::{Arc, OnceLock};

use doublefish_stabilizer::Trajectory;

use super::hybrid_gyro_trajectory::HybridGyroTrajectory;
use super::hybrid_optical_analysis::HybridOpticalAnalysis;
use super::numerics::Vector3;
use super::parallel::{self, SharedSlice};
use super::seams::{CinemaRawFullDevelopment, CinemaRawSessions, FullDevelopmentOptions};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::conversion_settings::is_cinema_raw;
use crate::api::{CalibrationSource, FactoryLensModel, MediaInfo, RawColorSpace, RawDevelopmentSettings, RawGamma};
use crate::calibration::factory_lens_defaults;
use crate::color::colour_model::ColourModel;
use crate::color::raw_profile_lut::RawProfileLut;
use crate::ffmpeg::cinema_raw_full_development_session::device_arithmetic_asked;
use crate::support::{cmath, dotnet_math};
use crate::CancellationToken;

pub const LOCAL_R5C_ANALYSIS_VERSION: i32 = -1;

/// `LinearBt709.Value`.
pub(crate) fn linear_bt709() -> &'static [u16] {
    static TABLE: OnceLock<Vec<u16>> = OnceLock::new();
    TABLE.get_or_init(create_linear_transfer)
}

/// Develops RAW stabilization luma with the full-quality recipe and as-shot settings. Dropping
/// it is the C# `Dispose`.
pub(crate) struct StabilizationLuma {
    decoder: Box<dyn CinemaRawFullDevelopment>,
    color_transform: Arc<RawProfileLut>,
    /// Whether the session fuses the camera matrix on the device; the luma weights follow it.
    fuses_on_device: bool,
    width: i32,
    height: i32,
    luma: Option<Vec<f32>>,
    // GPU seam: doublefish-gpu: `CudaStabilizationLuma? deviceLuma` and `bool checkedDeviceLuma`:
    // whether the luma of the next frame is asked of the device.
    device_luma: bool,
    checked_device_luma: bool,
}

/// What the C# `TryOpenAsync(source, cancellationToken, lens)` decides before it opens the decoder.
#[derive(Clone)]
pub(crate) struct OpenChoice {
    /// The colour table of the analysis, or `None` for the default of the opened clip
    /// (see [`default_transform`]).
    pub(crate) transform: Option<Arc<RawProfileLut>>,
    pub(crate) use_r5c_stabilization_calibration: bool,
    pub(crate) use_parallel_finest_bands: bool,
}

/// The first half of the C# `TryOpenAsync(MediaInfo source, CancellationToken cancellationToken,
/// FactoryLensModel? lens = null)`.
pub(crate) fn open_choice(source: &MediaInfo, lens: Option<&FactoryLensModel>) -> Result<OpenChoice> {
    let use_r5c_stabilization_calibration =
        factory_lens_defaults::find_by_lens_name(lens.map(|lens| lens.lens_name.as_str()))
            == Some(factory_lens_defaults::rf_52mm_dual_fisheye());
    let use_parallel_finest_bands = use_r5c_stabilization_calibration
        && lens.is_some_and(|lens| lens.source == CalibrationSource::ClipMetadata)
        && is_r5c_raw_frame(source);
    let (local, model) = get_r5c_analysis_source(source, lens)?;
    let transform = match model {
        None => local,
        Some(model) => RawProfileLut::model_output(RawColorSpace::Bt709, RawGamma::CanonLog2, &model)?,
    };
    Ok(OpenChoice { transform, use_r5c_stabilization_calibration, use_parallel_finest_bands })
}

/// `source is { Width: 8192, Height: 4320, BitDepth: 12, RawCameraProfile.IsEosR5C: true }`.
fn is_r5c_raw_frame(source: &MediaInfo) -> bool {
    source.width == 8192
        && source.height == 4320
        && source.bit_depth == 12
        && source.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c)
}

/// Negative versions distinguish interchangeable RAW analysis providers from MP4 transfers.
pub fn get_r5c_analysis_version(source: &MediaInfo, lens: Option<&FactoryLensModel>) -> Result<i32> {
    let (local, model) = get_r5c_analysis_source(source, lens)?;
    if local.is_some() {
        return Ok(LOCAL_R5C_ANALYSIS_VERSION);
    }

    let Some(model) = model else {
        return Ok(0);
    };
    // `int.Parse(model.Identity.AsSpan(0, 7), NumberStyles.HexNumber, CultureInfo.InvariantCulture)`;
    // the identity is the start of a SHA-256 in hexadecimal digits.
    let digits = i32::from_str_radix(&model.identity()[..7], 16)
        .map_err(|_| Error::invalid_data("The identity of the colour model is not hexadecimal."))?;
    Ok(i32::MIN | digits)
}

/// (Local, Model)
fn get_r5c_analysis_source(
    source: &MediaInfo,
    lens: Option<&FactoryLensModel>,
) -> Result<(Option<Arc<RawProfileLut>>, Option<Arc<ColourModel>>)> {
    if !is_r5c_raw_frame(source)
        || !is_cinema_raw(source)
        || factory_lens_defaults::find_by_lens_name(lens.map(|lens| lens.lens_name.as_str()))
            != Some(factory_lens_defaults::rf_52mm_dual_fisheye())
    {
        return Ok((None, None));
    }

    match RawProfileLut::installed_r5c_stabilization_table() {
        Some(local) => Ok((Some(local), None)),
        None => {
            Ok((None, RawProfileLut::compatible_output_colour_model(RawColorSpace::Bt709, RawGamma::CanonLog2)?))
        }
    }
}

/// The colour table the C# private `TryOpenAsync` falls back to when it was given none.
pub(crate) fn default_transform(
    use_r5c_stabilization_calibration: bool,
    reader_is_eos_r5c: bool,
) -> Result<Arc<RawProfileLut>> {
    if use_r5c_stabilization_calibration && reader_is_eos_r5c {
        Ok(RawProfileLut::for_r5c_stabilization())
    } else {
        Ok(RawProfileLut::for_output(RawColorSpace::Bt709, RawGamma::CanonLog2)?)
    }
}

impl StabilizationLuma {
    pub(crate) fn frame_count(&self) -> i32 {
        self.decoder.frame_count()
    }

    /// `PlaneLength` (`checked(width * height)`).
    pub(crate) fn plane_length(&self) -> Result<i32> {
        self.width.checked_mul(self.height).ok_or(Error::Overflow)
    }

    /// `TryOpenAsync(MediaInfo source, CancellationToken cancellationToken, FactoryLensModel? lens = null)`.
    ///
    /// `sessions`: the Cinema RAW Light classes (`seams::FFmpegSessions` outside the tests).
    pub(crate) fn try_open(
        source: &MediaInfo,
        cancellation_token: &CancellationToken,
        lens: Option<&FactoryLensModel>,
        sessions: &dyn CinemaRawSessions,
    ) -> Result<Option<StabilizationLuma>> {
        let choice = open_choice(source, lens)?;
        StabilizationLuma::try_open_with(
            source,
            choice.transform,
            cancellation_token,
            choice.use_r5c_stabilization_calibration,
            choice.use_parallel_finest_bands,
            device_arithmetic_asked(),
            sessions,
        )
    }

    /// The private `TryOpenAsync(MediaInfo source, RawProfileLut? transform, CancellationToken cancellationToken,
    /// bool useR5CStabilizationCalibration = false, bool useParallelFinestBands = false)`.
    ///
    /// `fuses_on_device`: the arithmetic of the C# with CUDA, which always asks for it. A session that
    /// asks for it develops on the processor unless `DOUBLEFISH_GPU_ARITHMETIC` is `1`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_open_with(
        source: &MediaInfo,
        transform: Option<Arc<RawProfileLut>>,
        cancellation_token: &CancellationToken,
        use_r5c_stabilization_calibration: bool,
        use_parallel_finest_bands: bool,
        fuses_on_device: bool,
        sessions: &dyn CinemaRawSessions,
    ) -> Result<Option<StabilizationLuma>> {
        let settings = RawDevelopmentSettings::default();
        if !sessions.can_consider(source, &settings) {
            return Ok(None);
        }

        let reader = sessions.try_open_full_development(
            source,
            &settings,
            cancellation_token,
            &FullDevelopmentOptions {
                fuse_cuda_camera_matrix: fuses_on_device,
                use_r5c_stabilization_calibration,
                use_parallel_finest_bands,
                use_rendering_forward_for_stabilization: use_r5c_stabilization_calibration && transform.is_some(),
                ..FullDevelopmentOptions::default()
            },
        )?;
        let Some(reader) = reader else {
            return Ok(None);
        };
        let transform = match transform {
            Some(transform) => transform,
            None => default_transform(use_r5c_stabilization_calibration, reader.is_eos_r5c())?,
        };
        Ok(Some(StabilizationLuma {
            decoder: reader,
            color_transform: transform,
            fuses_on_device,
            width: source.width,
            height: source.height,
            luma: None,
            device_luma: false,
            checked_device_luma: false,
        }))
    }

    /// For tests: whether the luma of the next frame is asked of the device.
    #[cfg(test)]
    pub(crate) fn asks_the_device_for_luma(&self) -> bool {
        self.checked_device_luma && self.device_luma
    }

    /// For tests: the device does not give the luma of any later frame.
    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn do_not_ask_the_device_for_luma(&mut self) {
        (self.checked_device_luma, self.device_luma) = (true, false);
    }

    /// `AnalyzeR5MarkIIAccuracyAsync`.
    pub(crate) fn analyze_r5_mark_ii_accuracy(
        source: &MediaInfo,
        lens: &FactoryLensModel,
        measured: &[Vector3],
        step: i32,
        mut progress: Option<&mut dyn FnMut(f64)>,
        cancellation_token: &CancellationToken,
        sessions: &dyn CinemaRawSessions,
    ) -> Result<Option<Trajectory>> {
        let reader = StabilizationLuma::try_open_with(
            source,
            Some(RawProfileLut::for_r5_mark_ii_accuracy()),
            cancellation_token,
            false,
            false,
            true,
            sessions,
        )?;
        let Some(mut reader) = reader else {
            return Ok(None);
        };
        if reader.frame_count() < 2 || reader.frame_count() as usize != measured.len() {
            return Ok(None);
        }

        let motion = HybridGyroTrajectory::start_recording(measured, source.frame_rate, step, cancellation_token)?;
        let mut tracking = HybridOpticalAnalysis::new(lens, motion, source.frame_rate_fps(), step);
        let mut plane = vec![0.0_f32; reader.plane_length()? as usize];
        let r#final = reader.frame_count() - 1;
        let mut frame = 0;
        loop {
            if !reader.try_read_into(i64::from(frame), &mut plane, cancellation_token)? {
                return Ok(None);
            }

            tracking.add_frame(&plane, frame, cancellation_token)?;
            if let Some(progress) = progress.as_mut() {
                progress(f64::from(frame) / f64::from(r#final));
            }

            if frame == r#final {
                return Ok(Some(tracking.motion().to_trajectory()?));
            }

            frame += step.min(r#final - frame);
        }
    }

    /// `TryReadAsync`: the reusable luma plane for single-frame diagnostics, valid until the next read.
    pub(crate) fn try_read(&mut self, frame_index: i64, cancellation_token: &CancellationToken) -> Result<Option<&[f32]>> {
        let mut plane = match self.luma.take() {
            Some(plane) => plane,
            None => vec![0.0_f32; self.plane_length()? as usize],
        };
        let read = self.try_read_into(frame_index, &mut plane, cancellation_token);
        self.luma = Some(plane);
        if !read? {
            return Ok(None);
        }

        Ok(self.luma.as_deref())
    }

    /// `TryReadIntoAsync`: develops a frame into a plane owned by the caller.
    pub(crate) fn try_read_into(
        &mut self,
        frame_index: i64,
        destination: &mut [f32],
        cancellation_token: &CancellationToken,
    ) -> Result<bool> {
        if destination.len() as i64 != i64::from(self.plane_length()?) {
            return Err(Error::argument("The destination must hold one full luma plane.", "destination"));
        }

        throw_if_cancellation_requested(cancellation_token)?;
        // GPU seam: doublefish-gpu: `CudaStabilizationLuma.TryCreate(colorTransform, LinearBt709.Value, PlaneLength)`
        // once per reader (its conditions: a cube without a stretch and without a pre-table, and a device);
        // with it `decoder.TryDevelopAsync(frameIndex, cancellationToken, keepOnDevice: true)`,
        // `decoder.LastDevelopmentUsedCuda`, `decoder.DeviceFrame` (the packed RGB frame on the device) and
        // `gpu.TryRead(packedRgb, destination)`, which are one call of the decoder here. When the device does
        // not give the luma, the device luma is dropped for the rest of the clip. The C# then reuses the RGB
        // frame the device still holds (`TryRecoverDeviceFrame`); here the frame is developed once more below,
        // with the same result. A session that fuses the camera matrix develops nothing on the device by
        // default (see `ffmpeg::cinema_raw_full_development_session`), and the decoder says so first.
        if !self.checked_device_luma {
            let (_, stretch, pre_table) = self.color_transform.worker_tables();
            self.device_luma = !stretch && pre_table.is_none() && crate::gpu::has_selected_device();
            self.checked_device_luma = true;
        }

        if self.device_luma {
            let (nodes, _, _) = self.color_transform.worker_tables();
            match self.decoder.try_develop_stabilization_luma(frame_index, cancellation_token, nodes, linear_bt709(), destination)? {
                super::seams::DeviceLuma::Read => {
                    throw_if_cancellation_requested(cancellation_token)?;
                    return Ok(true);
                }
                // Keep subsequent reads on the original path; this frame is developed already.
                super::seams::DeviceLuma::Developed(developed) => {
                    self.device_luma = false;
                    write_luma(
                        &self.color_transform,
                        linear_bt709(),
                        self.width,
                        self.height,
                        developed.rgb,
                        destination,
                        self.fuses_on_device && developed.used_cuda,
                        cancellation_token,
                    )?;
                    return Ok(true);
                }
                super::seams::DeviceLuma::Unavailable => self.device_luma = false,
            }
        }

        // Processor path:
        let Some(developed) = self.decoder.try_develop(frame_index, cancellation_token)? else {
            return Ok(false);
        };

        write_luma(
            &self.color_transform,
            linear_bt709(),
            self.width,
            self.height,
            developed.rgb,
            destination,
            self.fuses_on_device && developed.used_cuda,
            cancellation_token,
        )?;
        Ok(true)
    }

    // GPU seam: doublefish-gpu: private bool TryRecoverDeviceFrame(CudaStabilizationLuma gpu, ulong packedRgb,
    //     float[] destination, CancellationToken cancellationToken)
    // It copies the RGB frame back with `gpu.TryCopyRgb(packedRgb, rgb)` (3 x PlaneLength samples) and runs
    // `write_luma(rgb, destination, fuseLuma: true, ...)` on it, so the processor keeps CUDA's luma arithmetic.
}

/// `WriteLuma`: the luma of a developed frame (`developed`: three 16-bit samples per pixel, red
/// first) through the colour table and the linear transfer. The C# method reads `colorTransform`,
/// `width`, `height` and `LinearBt709` from its object; here they are arguments (`linear` is
/// [`linear_bt709`] in the application).
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_luma(
    color_transform: &RawProfileLut,
    linear: &[u16],
    width: i32,
    height: i32,
    developed: &[u16],
    destination: &mut [f32],
    fuse_luma: bool,
    cancellation_token: &CancellationToken,
) -> Result<()> {
    // Canon's CUDA development fuses the camera matrix and the final luma weights.
    // Its CPU path rounds the individual products before summation.
    let width = width.max(0) as usize;
    let shared = SharedSlice::new(destination);
    parallel::for_range(0, height, cancellation_token, |row| {
        let mut mapped = [0_u16; 3];
        let start = row as usize * width;
        // SAFETY: every row writes only its own `width` elements.
        let output = unsafe { shared.part(start, width) };
        for (offset, value) in output.iter_mut().enumerate() {
            let index = (start + offset) * 3;
            color_transform.sample(developed[index], developed[index + 1], developed[index + 2], &mut mapped);
            let green = f32::from(linear[usize::from(mapped[1])]) * 0.7152_f32;
            let code = if fuse_luma {
                dotnet_math::fused_multiply_add_f32(
                    f32::from(linear[usize::from(mapped[2])]),
                    0.0722_f32,
                    dotnet_math::fused_multiply_add_f32(f32::from(linear[usize::from(mapped[0])]), 0.2126_f32, green),
                ) as i32
            } else {
                (green
                    + f32::from(linear[usize::from(mapped[0])]) * 0.2126_f32
                    + f32::from(linear[usize::from(mapped[2])]) * 0.0722_f32) as i32
            };
            // `Math.Min(1f, code / 16383f)`.
            let unit = code as f32 / 16383.0_f32;
            *value = if unit < 1.0 { unit } else { 1.0 };
        }

        Ok(())
    })
}

fn create_linear_transfer() -> Vec<u16> {
    const OFFSET: f64 = 0.092864125;
    const SLOPE: f64 = 0.24136077;
    const GAIN: f64 = 87.099375;
    const LINEAR_SCALE: f64 = 1.0 / 64.0;
    let mut table = vec![0_u16; usize::from(u16::MAX) + 1];
    for (i, entry) in table.iter_mut().enumerate() {
        let signal = i as f64 / f64::from(u16::MAX);
        let magnitude = cmath::pow(10.0, (signal - OFFSET).abs() / SLOPE) - 1.0;
        let signed = if signal < OFFSET { -magnitude } else { magnitude };
        let code = ((signed / GAIN) * LINEAR_SCALE * f64::from(u16::MAX) + 0.5) as i32;
        *entry = code.clamp(0, i32::from(u16::MAX)) as u16;
    }

    table
}
