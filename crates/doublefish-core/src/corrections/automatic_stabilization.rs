//! Port of src/DoubleFish.Core/Corrections/AutomaticStabilization.cs.
//!
//! The C# class `AutomaticStabilization` (namespace `DoubleFish.Core.Api`) tracks scene features
//! across successive video frames to stabilize rotational camera motion.
//!
//! The frames of a Cinema RAW Light clip come from the sessions of the FFmpeg folder, named
//! through the traits of `super::seams` so that the tests can hand out frames of their own. The
//! frames of every other clip come from FFmpeg, through the `ffmpeg` module.

use doublefish_stabilizer::{
    path_smoother, stabilization_application, CorrectionStrength, SmoothingOptions, Trajectory, ZeroWeightBehaviour,
};

use super::numerics::{Quaternion, Vector3, Vector4};
use super::parallel::{self, SharedSlice};
use super::raw_analysis_frame_reader::RawAnalysisFrameReader;
use super::seams::{CinemaRawSessions, FFmpegSessions};
use super::stabilization_analysis::StabilizationAnalysis;
use super::stabilization_luma::StabilizationLuma;
use super::{
    eos_movie_gyro, mp4_stabilization_luma, recorded_log_stabilization_luma, reborrow_progress,
    throw_if_cancellation_requested, Error, Result,
};
use crate::api::conversion_settings::is_cinema_raw;
use crate::api::{CalibrationSource, FactoryLensModel, MediaInfo, Rotation, StabilizationPath, ViewerEye};
use crate::calibration::factory_eye_rotation;
use crate::projection::view_direction::{angles, ViewDirection};
use crate::support::{cmath, dotnet_math};
use crate::CancellationToken;

/// The strength of optical camera-motion smoothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StabilizationStrength {
    /// Apply the angle-weighted stabilization filter.
    #[default]
    Standard,

    /// Apply the uniform camera-motion smoothing filter.
    PrioritizeStability,
}

/// How frequently image tracking anchors the recorded gyroscope path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StabilizationDetectionMode {
    /// Track scene features about six times per second on a supported gyro recording.
    #[default]
    PrioritizeSpeed,

    /// Track scene features about 30 times per second on a supported gyro recording.
    PrioritizeAccuracy,
}

const TRACKING_WIDTH: i32 = 1280;
pub(crate) const TRACKING_VIEW_SIZE: i32 = 320;
const ANALYSIS_FRAMES_PER_SECOND: f64 = 12.0;
/// Canon's reader queues up to five developed planes for the ordered tracker.
pub(crate) const R5C_READY_PLANE_CAPACITY: i32 = 5;
const MAXIMUM_ACCURACY_GYRO_DRIFT_DEGREES_PER_SECOND: f64 = 0.45;

/// Analyzes the source clip from beginning to end (`AnalyzeAsync` in the C#). Analysis is
/// independent of the selected trim and creative colour, and yields one correction per source
/// frame in display order. Progress is reported between zero and one.
///
/// - `source`: the source clip.
/// - `native_factory_model`: the source-resolution lens calibration with any active parallax adjustments.
/// - `strength`: the correction filter to apply after tracking.
/// - `progress`: optional progress through the source clip.
/// - `cancellation_token`: cancels reading and analysis.
///
/// Returns `None` when stabilization is unavailable for the source or lens.
pub fn analyze(
    source: &MediaInfo,
    native_factory_model: &FactoryLensModel,
    strength: StabilizationStrength,
    progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
) -> Result<Option<StabilizationPath>> {
    analyze_with_sessions(source, native_factory_model, strength, progress, cancellation_token, &FFmpegSessions)
}

/// [`analyze`] with the Cinema RAW Light classes it develops a clip with (see `super::seams`).
pub(crate) fn analyze_with_sessions(
    source: &MediaInfo,
    native_factory_model: &FactoryLensModel,
    strength: StabilizationStrength,
    mut progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
    cinema_raw: &dyn CinemaRawSessions,
) -> Result<Option<StabilizationPath>> {
    // `ArgumentOutOfRangeException.ThrowIfGreaterThan((uint)strength, ...)`: the Rust enumeration
    // holds no other value.
    throw_if_cancellation_requested(cancellation_token)?;

    if !can_analyze(source, native_factory_model) {
        return Ok(None);
    }

    if uses_r5c_development(source) || mp4_stabilization_luma::is_supported(source, native_factory_model) {
        let trajectory =
            analyze_r5c(source, native_factory_model, reborrow_progress(&mut progress), cancellation_token, cinema_raw)?;
        let Some(trajectory) = trajectory else {
            return Ok(None);
        };

        let path = apply_trajectory_correction(&trajectory, strength, cancellation_token, None)?;
        if let Some(progress) = progress.as_mut() {
            progress(1.0);
        }

        return Ok(Some(path));
    }

    let hybrid = analyze_hybrid_video(
        source,
        native_factory_model,
        StabilizationDetectionMode::PrioritizeSpeed,
        reborrow_progress(&mut progress),
        cancellation_token,
        cinema_raw,
    )?;
    if let Some(hybrid) = hybrid {
        let path = apply_trajectory_correction(&hybrid, strength, cancellation_token, Some(&hybrid_smoothing()))?;
        if let Some(progress) = progress.as_mut() {
            progress(1.0);
        }

        return Ok(Some(path));
    }

    let tracking = track_reduced_preview(source, native_factory_model, progress, cancellation_token, None, cinema_raw)?;
    match tracking {
        Some((motion, frame_count)) => {
            Ok(Some(smooth(&motion, frame_count, source.frame_rate_fps(), strength, cancellation_token)?))
        }
        None => Ok(None),
    }
}

/// Analyzes the entire source once and returns the corrections for both strengths, as
/// (Standard, PrioritizeStability): the C# `AnalyzeBothAsync` without a detection mode.
///
/// Both are `None` when stabilization is unavailable for the source or lens.
pub fn analyze_both(
    source: &MediaInfo,
    native_factory_model: &FactoryLensModel,
    progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
) -> Result<(Option<StabilizationPath>, Option<StabilizationPath>)> {
    analyze_both_with_detection(
        source,
        native_factory_model,
        StabilizationDetectionMode::PrioritizeSpeed,
        progress,
        cancellation_token,
    )
}

/// Analyses the source once, with a choice of tracking cadence when recorded gyro is supported:
/// the C# `AnalyzeBothAsync` with a detection mode. Returns (Standard, PrioritizeStability).
pub fn analyze_both_with_detection(
    source: &MediaInfo,
    native_factory_model: &FactoryLensModel,
    detection: StabilizationDetectionMode,
    progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
) -> Result<(Option<StabilizationPath>, Option<StabilizationPath>)> {
    analyze_both_with_sessions(source, native_factory_model, detection, progress, cancellation_token, &FFmpegSessions)
}

/// [`analyze_both_with_detection`] with the Cinema RAW Light classes it develops a clip with
/// (see `super::seams`).
pub(crate) fn analyze_both_with_sessions(
    source: &MediaInfo,
    native_factory_model: &FactoryLensModel,
    detection: StabilizationDetectionMode,
    mut progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
    cinema_raw: &dyn CinemaRawSessions,
) -> Result<(Option<StabilizationPath>, Option<StabilizationPath>)> {
    // `ArgumentOutOfRangeException.ThrowIfGreaterThan((uint)detection, ...)`: the Rust enumeration
    // holds no other value.
    throw_if_cancellation_requested(cancellation_token)?;

    if !can_analyze(source, native_factory_model) {
        return Ok((None, None));
    }

    if uses_r5c_development(source) || mp4_stabilization_luma::is_supported(source, native_factory_model) {
        let trajectory =
            analyze_r5c(source, native_factory_model, reborrow_progress(&mut progress), cancellation_token, cinema_raw)?;
        let Some(trajectory) = trajectory else {
            return Ok((None, None));
        };

        let standard = apply_trajectory_correction(&trajectory, StabilizationStrength::Standard, cancellation_token, None)?;
        let stability =
            apply_trajectory_correction(&trajectory, StabilizationStrength::PrioritizeStability, cancellation_token, None)?;
        if let Some(progress) = progress.as_mut() {
            progress(1.0);
        }

        return Ok((Some(standard), Some(stability)));
    }

    let hybrid = analyze_hybrid_video(
        source,
        native_factory_model,
        detection,
        reborrow_progress(&mut progress),
        cancellation_token,
        cinema_raw,
    )?;
    if let Some(hybrid) = hybrid {
        let smoothing = hybrid_smoothing();
        let standard =
            apply_trajectory_correction(&hybrid, StabilizationStrength::Standard, cancellation_token, Some(&smoothing))?;
        let stability = apply_trajectory_correction(
            &hybrid,
            StabilizationStrength::PrioritizeStability,
            cancellation_token,
            Some(&smoothing),
        )?;
        if let Some(progress) = progress.as_mut() {
            progress(1.0);
        }

        return Ok((Some(standard), Some(stability)));
    }

    let tracking = track_reduced_preview(source, native_factory_model, progress, cancellation_token, None, cinema_raw)?;
    match tracking {
        Some((motion, frame_count)) => Ok((
            Some(smooth(&motion, frame_count, source.frame_rate_fps(), StabilizationStrength::Standard, cancellation_token)?),
            Some(smooth(
                &motion,
                frame_count,
                source.frame_rate_fps(),
                StabilizationStrength::PrioritizeStability,
                cancellation_token,
            )?),
        )),
        None => Ok((None, None)),
    }
}

/// Whether there is enough calibrated video to attempt image-based stabilization.
pub fn can_analyze(source: &MediaInfo, lens: &FactoryLensModel) -> bool {
    !source.is_still_image
        && source.width >= TRACKING_WIDTH
        && source.height >= 2
        && lens.source == CalibrationSource::ClipMetadata
        && lens.frame_width_pixels == source.width
        && lens.frame_height_pixels == source.height
        && has_enough_footage(source)
}

pub fn has_enough_footage(source: &MediaInfo) -> bool {
    if !source.frame_rate.is_valid() {
        return false;
    }

    let rate = source.frame_rate;
    let nominal_denominator = if rate.denominator == 1001 { 1000 } else { rate.denominator };
    source.estimated_frame_count() as f64 > 10.0 * (rate.numerator as f64 / nominal_denominator as f64).ceil()
}

/// Whether recorded gyroscope samples are available for this camera and recording mode.
/// (`HasRecordedMotionAsync` in the C#.)
pub fn has_recorded_motion(
    source: &MediaInfo,
    camera_model_name: Option<&str>,
    cancellation_token: &CancellationToken,
) -> Result<bool> {
    eos_movie_gyro::has_samples(source, camera_model_name, cancellation_token)
}

pub(crate) fn uses_r5c_development(source: &MediaInfo) -> bool {
    is_cinema_raw(source) && source.width == 8192 && source.height == 4320 && source.bit_depth == 12
}

/// `AnalyzeR5CAsync`.
fn analyze_r5c(
    source: &MediaInfo,
    lens: &FactoryLensModel,
    mut progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
    cinema_raw: &dyn CinemaRawSessions,
) -> Result<Option<Trajectory>> {
    if !can_analyze_r5c(source, lens) {
        return Ok(None);
    }

    let mut analysis = StabilizationAnalysis::new(lens, source.frame_rate_fps())?;
    if let Some(progress) = progress.as_mut() {
        progress(0.0);
    }

    if uses_r5c_development(source) {
        let Some(mut reader) = StabilizationLuma::try_open(source, cancellation_token, Some(lens), cinema_raw)? else {
            return Ok(None);
        };
        if reader.frame_count() < 2 || !track_r5c_frames(&mut reader, &mut analysis, progress, cancellation_token)? {
            return Ok(None);
        }
    } else if let Some(transfer) = mp4_stabilization_luma::get_transfer(source, lens) {
        mp4_stabilization_luma::track_async(
            source,
            transfer,
            source.reported_video_frame_count.expect("a clip with a transfer reports its frame count") as i32,
            &mut analysis,
            progress,
            cancellation_token,
        )?;
    } else {
        return Ok(None);
    }

    Ok(Some(r5c_trajectory(&analysis, source)?))
}

/// The first test of the C# `AnalyzeR5CAsync`.
pub(crate) fn can_analyze_r5c(source: &MediaInfo, lens: &FactoryLensModel) -> bool {
    source.frame_rate.numerator <= i64::from(i32::MAX)
        && source.frame_rate.denominator <= i64::from(i32::MAX)
        && lens.frame_width_pixels == source.width
        && lens.frame_height_pixels == source.height
}

/// The end of the C# `AnalyzeR5CAsync`: the tracked path in degrees.
pub(crate) fn r5c_trajectory(analysis: &StabilizationAnalysis, source: &MediaInfo) -> Result<Trajectory> {
    const DEGREES_PER_RADIAN: f64 = 180.0 / std::f64::consts::PI;
    let path = analysis.path();
    let pan = path.iter().map(|angles| angles.pan * DEGREES_PER_RADIAN).collect();
    let tilt = path.iter().map(|angles| angles.tilt * DEGREES_PER_RADIAN).collect();
    let roll = path.iter().map(|angles| angles.roll * DEGREES_PER_RADIAN).collect();
    Ok(Trajectory::from_path(
        source.frame_rate.numerator as i32,
        source.frame_rate.denominator as i32,
        pan,
        tilt,
        roll,
    )?)
}

/// `TrackR5CFramesAsync`: a producer thread develops the frames in order and queues at most
/// [`R5C_READY_PLANE_CAPACITY`] planes; this thread tracks them in the same order, so the result
/// does not depend on how the two are scheduled. True when every frame was tracked (the
/// producer stops quietly at a frame that cannot be developed).
///
/// The C# stops the producer through a token linked to the caller's. Here the producer looks at
/// a flag of its own and at the caller's token between frames, and a frame that is being
/// developed when the consumer stops is finished first.
pub(crate) fn track_r5c_frames(
    reader: &mut StabilizationLuma,
    analysis: &mut StabilizationAnalysis,
    mut progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
) -> Result<bool> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;

    // Canon's reader queues up to five developed planes for the ordered tracker.
    let (ready_writer, ready_reader) = mpsc::sync_channel::<Result<Vec<f32>>>(R5C_READY_PLANE_CAPACITY as usize);
    let (reusable_writer, reusable_reader) = mpsc::channel::<Vec<f32>>();
    let stop = AtomicBool::new(false);
    let frame_count = reader.frame_count();
    let mut tracked = 0;
    let consumed = std::thread::scope(|scope| {
        let stop = &stop;
        // `ProduceFramesAsync`.
        scope.spawn(move || {
            let mut produce = || -> Result<()> {
                for frame in 0..frame_count {
                    if stop.load(Ordering::SeqCst) {
                        return Err(Error::Cancelled);
                    }

                    throw_if_cancellation_requested(cancellation_token)?;
                    let mut plane = match reusable_reader.try_recv() {
                        Ok(plane) => plane,
                        Err(_) => vec![0.0_f32; reader.plane_length()? as usize],
                    };

                    if !reader.try_read_into(i64::from(frame), &mut plane, cancellation_token)? {
                        return Ok(());
                    }

                    // `WriteAsync(plane, stop.Token)`: a reader that has gone is a cancellation.
                    if ready_writer.send(Ok(plane)).is_err() {
                        return Err(Error::Cancelled);
                    }
                }

                Ok(())
            };
            // `ready.Writer.TryComplete(failure)`: the failure follows the planes already queued.
            if let Err(failure) = produce() {
                let _ = ready_writer.send(Err(failure));
            }
        });

        let mut consume = || -> Result<()> {
            // `ReadAllAsync(cancellationToken)`.
            loop {
                throw_if_cancellation_requested(cancellation_token)?;
                let plane = match ready_reader.recv() {
                    Ok(plane) => plane?,
                    // The producer has completed the channel.
                    Err(mpsc::RecvError) => return Ok(()),
                };
                analysis.add_frame(&plane, cancellation_token, None)?;
                let _ = reusable_writer.send(plane);
                tracked += 1;
                if tracked < frame_count {
                    if let Some(progress) = progress.as_mut() {
                        progress(f64::from(tracked) / f64::from(frame_count));
                    }
                }
            }
        };
        let consumed = consume();
        // `finally`: stop the producer; the scope waits for it. A producer that waits for room
        // in the queue wakes when the reading end goes.
        stop.store(true, Ordering::SeqCst);
        drop(ready_reader);
        consumed
    });
    // The caller drops the RAW reader after the producer has stopped.
    consumed?;
    throw_if_cancellation_requested(cancellation_token)?;
    Ok(tracked == frame_count)
}

pub(crate) fn apply_trajectory_correction(
    raw_path: &Trajectory,
    strength: StabilizationStrength,
    cancellation_token: &CancellationToken,
    options: Option<&SmoothingOptions>,
) -> Result<StabilizationPath> {
    throw_if_cancellation_requested(cancellation_token)?;
    // Canon stores the Standard correction through a float32 CSV scan.
    // Prioritize Stability recomputes the correction from the scanned camera path.
    let corrections = if strength == StabilizationStrength::Standard {
        path_smoother::smooth(raw_path, CorrectionStrength::Standard, options)?.to_single_precision()?
    } else {
        path_smoother::smooth(&raw_path.to_single_precision()?, CorrectionStrength::PrioritizeStability, options)?
    };
    let applied = stabilization_application::build(&corrections, None)?;
    let frame_count = raw_path.frame_count();
    let mut picture = vec![Rotation::NONE; frame_count];
    let mut mask = vec![Rotation::NONE; frame_count];
    for frame in 0..frame_count {
        throw_if_cancellation_requested(cancellation_token)?;
        let correction = &applied.frames[frame];
        picture[frame] = to_rotation(
            correction.is_lambda_millidegrees,
            correction.is_psi_millidegrees,
            correction.is_roll_millidegrees,
        );
        mask[frame] = to_rotation(
            correction.mask_pan_millidegrees,
            correction.mask_tilt_millidegrees,
            correction.mask_roll_millidegrees,
        );
    }

    Ok(StabilizationPath::new(0, &picture, Some(&mask))?)
}

fn to_rotation(pan_millidegrees: f64, tilt_millidegrees: f64, roll_millidegrees: f64) -> Rotation {
    factory_eye_rotation::to_contract_angles(&factory_eye_rotation::from_camera_angles(
        pan_millidegrees / 1000.0,
        tilt_millidegrees / 1000.0,
        roll_millidegrees / 1000.0,
    ))
}

/// `TrackReducedPreviewAsync`: the camera orientation at every step of a reduced preview of the
/// clip, with the frame count, or `None`.
fn track_reduced_preview(
    source: &MediaInfo,
    native_factory_model: &FactoryLensModel,
    progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
    frame_step: Option<i32>,
    cinema_raw: &dyn CinemaRawSessions,
) -> Result<Option<(Vec<Orientation>, i32)>> {
    let frame_count = source.estimated_frame_count();
    if !(2..=i64::from(i32::MAX)).contains(&frame_count) {
        return Ok(None);
    }

    if is_cinema_raw(source) {
        let mut raw = RawAnalysisFrameReader::open(source, TRACKING_WIDTH, cancellation_token, cinema_raw)?;
        let model = native_factory_model.scale_to(raw.width(), raw.height())?;
        let raw_frame_count = raw.frame_count() as i32;
        return track_async(
            source,
            &model,
            &mut |frame, image, token| {
                *image = raw.read(frame, token)?;
                Ok(())
            },
            raw_frame_count,
            progress,
            cancellation_token,
            frame_step,
        );
    }

    {
        use crate::api::TrimRange;
        use crate::ffmpeg::video_playback::VideoPlayback;

        let mut video = VideoPlayback::open(source, None, &TrimRange::WHOLE_CLIP, TRACKING_WIDTH, cancellation_token)?;
        let (width, height) = (video.width(), video.height());
        let mut next_frame = 0_i64;
        let pixel_count = width.checked_mul(height).ok_or(Error::Overflow)?;
        let mut pixels = vec![0_u8; pixel_count.checked_mul(3).ok_or(Error::Overflow)? as usize];
        let model = native_factory_model.scale_to(width, height)?;
        // `ReadVideoLumaAsync`.
        let mut read_video_luma = |target: i64, luma: &mut Vec<f32>, token: &CancellationToken| -> Result<()> {
            while next_frame <= target {
                let wanted = next_frame == target;
                next_frame += 1;
                let read = if wanted { video.read_next_frame(&mut pixels)? } else { video.read_next_frame(&mut [])? };
                if !read {
                    return Err(Error::invalid_data(
                        "The video ended before stabilization could read the reported frame count.",
                    ));
                }
            }

            luma.resize(pixel_count as usize, 0.0);
            write_video_luma(&pixels, width, height, luma, token)
        };
        track_async(source, &model, &mut read_video_luma, frame_count as i32, progress, cancellation_token, frame_step)
    }
}

/// The luma of an RGB24 preview frame, as the frame reader of the C# `TrackReducedPreviewAsync`
/// computes it.
pub(crate) fn write_video_luma(
    pixels: &[u8],
    width: i32,
    height: i32,
    luma: &mut [f32],
    cancellation_token: &CancellationToken,
) -> Result<()> {
    let width = width.max(0) as usize;
    let shared = SharedSlice::new(luma);
    parallel::for_range(0, height, cancellation_token, |row| {
        let start = row as usize * width;
        // SAFETY: every row writes only its own `width` elements.
        let output = unsafe { shared.part(start, width) };
        for (offset, value) in output.iter_mut().enumerate() {
            let component = (start + offset) * 3;
            *value = (0.299_f32 * f32::from(pixels[component])
                + 0.587_f32 * f32::from(pixels[component + 1])
                + 0.114_f32 * f32::from(pixels[component + 2]))
                / 255.0_f32;
        }

        Ok(())
    })
}

/// `TrackAsync`: the camera orientation at every `step`-th frame of a reduced preview, or
/// `None` when too few steps could be tracked. `read_frame` fills the plane it is given with
/// the luma of a frame of `model`'s size (the C# delegate returns the plane).
pub(crate) fn track_async(
    source: &MediaInfo,
    model: &FactoryLensModel,
    read_frame: &mut dyn FnMut(i64, &mut Vec<f32>, &CancellationToken) -> Result<()>,
    frame_count: i32,
    mut progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
    frame_step: Option<i32>,
) -> Result<Option<(Vec<Orientation>, i32)>> {
    use crate::corrections::optical_rotation;

    let left_view = TrackingView::new(model, ViewerEye::Left);
    let right_view = TrackingView::new(model, ViewerEye::Right);
    let step = frame_step
        .unwrap_or_else(|| 1.max((source.frame_rate_fps() / ANALYSIS_FRAMES_PER_SECOND).round_ties_even() as i32));
    let mut pose = Quaternion::IDENTITY;
    let mut motion = vec![Orientation { frame: 0, pose }];
    let mut image: Vec<f32> = Vec::new();
    read_frame(0, &mut image, cancellation_token)?;
    let mut previous_left = left_view.render(&image);
    let mut previous_right = right_view.render(&image);
    let mut tracked = 0;
    if let Some(progress) = progress.as_mut() {
        progress(0.0);
    }

    let last_frame = i64::from(frame_count) - 1;
    let mut frame = i64::from(step).min(last_frame);
    loop {
        read_frame(frame, &mut image, cancellation_token)?;
        let current_left = left_view.render(&image);
        let current_right = right_view.render(&image);
        let mut rays = track(&left_view, &previous_left, &current_left, cancellation_token)?;
        rays.extend(track(&right_view, &previous_right, &current_right, cancellation_token)?);
        let (estimated, previous_from_current) = optical_rotation::try_estimate(&rays);
        if estimated {
            pose = Quaternion::normalize(pose * previous_from_current);
            tracked += 1;
        }

        motion.push(Orientation { frame, pose });
        if let Some(progress) = progress.as_mut() {
            progress(frame as f64 / f64::from(frame_count - 1));
        }

        if frame == last_frame {
            break;
        }

        previous_left = current_left;
        previous_right = current_right;
        frame = (frame + i64::from(step)).min(last_frame);
    }

    if f64::from(tracked) < 0.7 * (motion.len() as f64 - 1.0) {
        return Ok(None);
    }

    Ok(Some((motion, frame_count)))
}

/// `HybridSmoothing`.
pub(crate) fn hybrid_smoothing() -> SmoothingOptions {
    SmoothingOptions {
        standard_sigma_degrees: 5.0,
        zero_weight_sum: ZeroWeightBehaviour::ZeroCorrection,
        ..SmoothingOptions::default()
    }
}

/// `AnalyzeHybridVideoAsync`: the recorded gyroscope path of the clip, corrected with image
/// tracking, or `None` when the clip has no such recording.
fn analyze_hybrid_video(
    source: &MediaInfo,
    model: &FactoryLensModel,
    detection: StabilizationDetectionMode,
    mut progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
    cinema_raw: &dyn CinemaRawSessions,
) -> Result<Option<Trajectory>> {
    let Some(measured) = eos_movie_gyro::try_read_path(source, cancellation_token)? else {
        return Ok(None);
    };

    let step = hybrid_step(detection, source.frame_rate_fps());
    if let Some(full_resolution) = recorded_log_stabilization_luma::analyze_async(
        source,
        model,
        &measured,
        step,
        reborrow_progress(&mut progress),
        cancellation_token,
    )? {
        return Ok(Some(full_resolution));
    }

    if detection == StabilizationDetectionMode::PrioritizeAccuracy && eos_movie_gyro::is_r5_mark_ii_format(source) {
        let full_resolution_raw = StabilizationLuma::analyze_r5_mark_ii_accuracy(
            source,
            model,
            &measured,
            step,
            reborrow_progress(&mut progress),
            cancellation_token,
            cinema_raw,
        )?;
        if let Some(full_resolution_raw) = full_resolution_raw {
            return Ok(Some(full_resolution_raw));
        }
    }

    let tracking = track_reduced_preview(source, model, progress, cancellation_token, Some(step), cinema_raw)?;
    let visual = tracking.as_ref().map(|(motion, _)| motion.as_slice());
    Ok(Some(anchor_recorded_path(source, &measured, visual, detection, cancellation_token)?))
}

/// The number of source pictures between optical fits in the C# `AnalyzeHybridVideoAsync`.
pub(crate) fn hybrid_step(detection: StabilizationDetectionMode, frame_rate_fps: f64) -> i32 {
    let step = if detection == StabilizationDetectionMode::PrioritizeAccuracy { 1 } else { 5 };
    1.max((f64::from(step) * frame_rate_fps / 29.97).round_ties_even() as i32)
}

/// The end of the C# `AnalyzeHybridVideoAsync`: the recorded gyroscope path anchored to the
/// slow drift of the image tracking (`visual`; `None` when the tracking failed, which leaves
/// the recorded path as it is).
pub(crate) fn anchor_recorded_path(
    source: &MediaInfo,
    measured: &[Vector3],
    visual: Option<&[Orientation]>,
    detection: StabilizationDetectionMode,
    cancellation_token: &CancellationToken,
) -> Result<Trajectory> {
    fn unwrap(angle: f32, previous: f32) -> f32 {
        angle - 360.0_f32 * ((angle - previous) / 360.0_f32).round_ties_even()
    }

    let count = measured.len();
    let mut path_pan = vec![0.0_f64; count];
    let mut path_tilt = vec![0.0_f64; count];
    let mut path_roll = vec![0.0_f64; count];
    let mut drift_sum = vec![Vector3::ZERO; count + 1];
    let limit_drift = detection == StabilizationDetectionMode::PrioritizeAccuracy;
    let drift_limit =
        Vector3::splat((MAXIMUM_ACCURACY_GYRO_DRIFT_DEGREES_PER_SECOND / source.frame_rate_fps()) as f32);
    let mut optical_sample = 0_usize;
    let mut previous_visual = Vector3::ZERO;
    let mut previous_drift = Vector3::ZERO;
    let mut bounded_drift = Vector3::ZERO;
    if let Some(visual) = visual {
        for frame in 0..count {
            throw_if_cancellation_requested(cancellation_token)?;
            if frame as i64 > visual[optical_sample + 1].frame {
                optical_sample += 1;
            }

            let first = visual[optical_sample];
            let second = visual[optical_sample + 1];
            let fraction = (frame as i64 - first.frame) as f32 / (second.frame - first.frame) as f32;
            let mut anchor = to_camera_path_angles(Quaternion::slerp(first.pose, second.pose, fraction));
            anchor = Vector3::new(
                unwrap(anchor.x, previous_visual.x),
                unwrap(anchor.y, previous_visual.y),
                unwrap(anchor.z, previous_visual.z),
            );
            previous_visual = anchor;
            if limit_drift {
                // Close-spaced image matches can follow moving subjects and reflections.
                // Use their slow bias estimate while retaining the recorded rotation.
                let drift = anchor - measured[frame];
                bounded_drift += Vector3::clamp(drift - previous_drift, -drift_limit, drift_limit);
                previous_drift = drift;
                drift_sum[frame + 1] = drift_sum[frame] + bounded_drift;
            } else {
                drift_sum[frame + 1] = drift_sum[frame] + anchor - measured[frame];
            }
        }
    }

    // Image tracking supplies the slow drift anchor. Preserve gyro movement over shorter intervals.
    let half_window = (4.0 * source.frame_rate_fps()).round_ties_even() as i32;
    for frame in 0..count as i32 {
        throw_if_cancellation_requested(cancellation_token)?;
        let first = 0.max(frame - half_window);
        let last = (count as i32).min(frame + half_window + 1);
        let anchored = measured[frame as usize]
            + (drift_sum[last as usize] - drift_sum[first as usize]) / (last - first) as f32;
        path_pan[frame as usize] = f64::from(anchored.x);
        path_tilt[frame as usize] = f64::from(anchored.y);
        path_roll[frame as usize] = f64::from(anchored.z);
    }

    Ok(Trajectory::from_path(
        source.frame_rate.numerator as i32,
        source.frame_rate.denominator as i32,
        path_pan,
        path_tilt,
        path_roll,
    )?)
}

/// `Math.Clamp(float, float, float)` for bounds in order.
fn clamp_f32(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

pub(crate) fn to_camera_path_angles(pose: Quaternion) -> Vector3 {
    let forward = Vector3::transform(Vector3::UNIT_Z, pose);
    let right = Vector3::transform(Vector3::UNIT_X, pose);
    let up = Vector3::transform(Vector3::UNIT_Y, pose);
    Vector3::new(
        -(angles::to_degrees(cmath::atan2(f64::from(forward.x), f64::from(forward.z))) as f32),
        angles::to_degrees(cmath::asin(f64::from(clamp_f32(forward.y, -1.0, 1.0)))) as f32,
        -(angles::to_degrees(cmath::atan2(f64::from(right.y), f64::from(up.y))) as f32),
    )
}

fn track(
    view: &TrackingView,
    before: &[f32],
    after: &[f32],
    cancellation_token: &CancellationToken,
) -> Result<Vec<crate::corrections::optical_rotation::TrackedRay>> {
    use crate::corrections::optical_rotation::TrackedRay;
    use crate::corrections::parallax_image_matcher;

    Ok(parallax_image_matcher::r#match(
        before,
        after,
        TRACKING_VIEW_SIZE,
        TRACKING_VIEW_SIZE,
        16,
        16,
        cancellation_token,
    )?
    .iter()
    .map(|pair| {
        TrackedRay::new(
            view.ray(f64::from(pair.left_x), f64::from(pair.left_y)),
            view.ray(pair.right_x, pair.right_y),
        )
    })
    .collect())
}

pub(crate) fn smooth(
    motion: &[Orientation],
    frame_count: i32,
    fps: f64,
    strength: StabilizationStrength,
    cancellation_token: &CancellationToken,
) -> Result<StabilizationPath> {
    let sigma_frames = fps * if strength == StabilizationStrength::Standard { 0.35 } else { 0.75 };
    let maximum_degrees: f64 = if strength == StabilizationStrength::Standard { 6.0 } else { 10.0 };
    let mut corrections = vec![Quaternion::IDENTITY; motion.len()];
    for index in 0..motion.len() {
        throw_if_cancellation_requested(cancellation_token)?;
        let current = motion[index];
        let mut first = index;
        while first > 0 && (current.frame - motion[first - 1].frame) as f64 <= 3.0 * sigma_frames {
            first -= 1;
        }

        let mut sum = Vector4::ZERO;
        let mut i = first;
        while i < motion.len() && (motion[i].frame - current.frame) as f64 <= 3.0 * sigma_frames {
            let sample = motion[i];
            let distance = (sample.frame - current.frame) as f64 / sigma_frames;
            let sign: f32 = if Quaternion::dot(current.pose, sample.pose) < 0.0 { -1.0 } else { 1.0 };
            sum += Vector4::new(sample.pose.x, sample.pose.y, sample.pose.z, sample.pose.w)
                * (sign * cmath::exp(-0.5 * distance * distance) as f32);
            i += 1;
        }

        let average = Vector4::normalize(sum);
        let smooth = Quaternion::new(average.x, average.y, average.z, average.w);
        let correction = Quaternion::normalize(Quaternion::conjugate(current.pose) * smooth);
        let angle =
            angles::to_degrees(2.0 * cmath::acos(dotnet_math::clamp(f64::from(correction.w.abs()), 0.0, 1.0)));
        corrections[index] = if angle <= maximum_degrees {
            correction
        } else {
            Quaternion::slerp(Quaternion::IDENTITY, correction, (maximum_degrees / angle) as f32)
        };
    }

    let mut result = vec![Rotation::NONE; frame_count.max(0) as usize];
    let mut sample_index = 0_usize;
    for (frame, rotation) in result.iter_mut().enumerate() {
        throw_if_cancellation_requested(cancellation_token)?;
        let frame = frame as i64;
        if frame > motion[sample_index + 1].frame {
            sample_index += 1;
        }

        let first = motion[sample_index].frame;
        let last = motion[sample_index + 1].frame;
        let correction = Quaternion::slerp(
            corrections[sample_index],
            corrections[sample_index + 1],
            (frame - first) as f32 / (last - first) as f32,
        );
        let forward = Vector3::transform(Vector3::UNIT_Z, correction);
        let right = Vector3::transform(Vector3::UNIT_X, correction);
        let up = Vector3::transform(Vector3::UNIT_Y, correction);
        *rotation = Rotation::new(
            angles::to_degrees(cmath::atan2(f64::from(forward.x), f64::from(forward.z))),
            angles::to_degrees(cmath::asin(f64::from(clamp_f32(forward.y, -1.0, 1.0)))),
            angles::to_degrees(cmath::atan2(f64::from(right.y), f64::from(up.y))),
        );
    }

    Ok(StabilizationPath::new(0, &result, None)?)
}

/// The camera orientation at a source frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Orientation {
    pub(crate) frame: i64,
    pub(crate) pose: Quaternion,
}

/// A fixed rectilinear view of each eye keeps temporal matches away
/// from the variable mask while preserving through-lens geometry.
pub(crate) struct TrackingView {
    /// (Offset, X, Y)
    samples: Vec<(i32, f32, f32)>,
    source_width: i32,
}

impl TrackingView {
    const FOCAL_LENGTH: f64 = TRACKING_VIEW_SIZE as f64 / 2.4;

    pub(crate) fn new(model: &FactoryLensModel, eye: ViewerEye) -> TrackingView {
        let source_width = model.frame_width_pixels;
        let eye_rotation = factory_eye_rotation::to_matrix(model.get_eye(eye));
        let mut samples = vec![(0_i32, 0.0_f32, 0.0_f32); (TRACKING_VIEW_SIZE * TRACKING_VIEW_SIZE) as usize];
        for y in 0..TRACKING_VIEW_SIZE {
            for x in 0..TRACKING_VIEW_SIZE {
                let ray = Self::ray_of(f64::from(x), f64::from(y));
                let lens = eye_rotation.apply(ViewDirection::new(f64::from(ray.x), f64::from(ray.y), f64::from(ray.z)));
                let point = model.project_lens_direction_to_source(eye, lens.right, lens.up, lens.forward);
                let column = point.x_pixel_index();
                let row = point.y_pixel_index();
                samples[(y * TRACKING_VIEW_SIZE + x) as usize] = if column >= 0.0
                    && row >= 0.0
                    && column < f64::from(source_width - 1)
                    && row < f64::from(model.frame_height_pixels - 1)
                    && point.field_angle_degrees <= model.fov_degrees / 2.0
                {
                    (
                        row as i32 * source_width + column as i32,
                        (column - f64::from(column as i32)) as f32,
                        (row - f64::from(row as i32)) as f32,
                    )
                } else {
                    (-1, 0.0, 0.0)
                };
            }
        }

        TrackingView { samples, source_width }
    }

    fn ray_of(x: f64, y: f64) -> Vector3 {
        Vector3::normalize(Vector3::new(
            ((x + 0.5 - f64::from(TRACKING_VIEW_SIZE) / 2.0) / Self::FOCAL_LENGTH) as f32,
            ((f64::from(TRACKING_VIEW_SIZE) / 2.0 - y - 0.5) / Self::FOCAL_LENGTH) as f32,
            1.0,
        ))
    }

    pub(crate) fn ray(&self, x: f64, y: f64) -> Vector3 {
        Self::ray_of(x, y)
    }

    /// The private field `samples` of the C# class, for the comparison with the C# engine.
    #[cfg(test)]
    pub(crate) fn samples(&self) -> &[(i32, f32, f32)] {
        &self.samples
    }

    pub(crate) fn render(&self, source: &[f32]) -> Vec<f32> {
        let mut result = vec![0.0_f32; self.samples.len()];
        let source_width = self.source_width as usize;
        for (index, &(offset, x, y)) in self.samples.iter().enumerate() {
            if offset >= 0 {
                let offset = offset as usize;
                let top = source[offset] + (source[offset + 1] - source[offset]) * x;
                let bottom = source[offset + source_width]
                    + (source[offset + source_width + 1] - source[offset + source_width]) * x;
                result[index] = top + (bottom - top) * y;
            }
        }

        result
    }
}
