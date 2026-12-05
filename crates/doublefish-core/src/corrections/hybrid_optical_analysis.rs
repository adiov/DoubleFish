//! Port of src/DoubleFish.Core/Corrections/HybridOpticalAnalysis.cs.

use super::hybrid_gyro_trajectory::HybridGyroTrajectory;
use super::image_motion_fit::{fit_hybrid, frame_rate_ratio};
use super::image_stabilization_geometry::{displacement_limit, ImageStabilizationGeometry, TrackingFrame};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::FactoryLensModel;
use crate::support::dotnet_math;
use crate::CancellationToken;

/// Tracks short gyro-seeded rotations and periodic longer stereo fits.
///
/// The C# object shares the `HybridGyroTrajectory` with its caller, who reads the finished path
/// from it. Here the analysis owns the trajectory and hands it out through [`Self::motion`].
pub(crate) struct HybridOpticalAnalysis {
    geometry: ImageStabilizationGeometry,
    motion: HybridGyroTrajectory,
    fps: f64,
    short_displacement: f64,
    long_displacement: f64,
    drift_interval: i32,
    optical_step: i32,
    history: Vec<Option<TrackingFrame>>,
    previous_frame: i32,
}

impl HybridOpticalAnalysis {
    pub(crate) fn new(model: &FactoryLensModel, motion: HybridGyroTrajectory, fps: f64, step: i32) -> HybridOpticalAnalysis {
        let geometry = ImageStabilizationGeometry::new(&with_frame_based_vertical_eye_centers(model));
        let ratio = frame_rate_ratio(fps);
        let scale = dotnet_math::min(1.0, 1.0 / ratio);
        let short_displacement =
            displacement_limit(4.0 * scale * std::f64::consts::PI / 180.0, model.frame_width_pixels / 2);
        let long_displacement =
            displacement_limit(5.0 * scale * std::f64::consts::PI / 180.0, model.frame_width_pixels / 2);
        // `MidpointRounding.AwayFromZero`.
        let drift_interval = 3.max((5.0 * ratio).round() as i32);
        HybridOpticalAnalysis {
            geometry,
            motion,
            fps,
            short_displacement,
            long_displacement,
            drift_interval,
            optical_step: step,
            history: vec![None; drift_interval as usize + 1],
            previous_frame: 0,
        }
    }

    /// The trajectory the fits were added to.
    pub(crate) fn motion(&self) -> &HybridGyroTrajectory {
        &self.motion
    }

    pub(crate) fn add_frame(&mut self, luma: &[f32], frame: i32, cancellation_token: &CancellationToken) -> Result<()> {
        throw_if_cancellation_requested(cancellation_token)?;
        let current = self.geometry.extract_frame(luma, cancellation_token)?;
        let slots = self.history.len() as i32;
        self.history[(frame % slots) as usize] = Some(current.clone());
        if frame > 0 {
            // The terminal fit still uses the nominal cadence slot and gyro interval.
            let mut first = 0.max(frame - self.optical_step);
            let mut previous = self.history[(first % slots) as usize].as_ref();
            if previous.is_none() {
                first = self.previous_frame;
                previous = self.history[(first % slots) as usize].as_ref();
            }

            // `previous!.Value` in the C#.
            let previous = previous.ok_or_else(|| Error::invalid_operation("Nullable object must have a value."))?;
            let short_input =
                self.geometry.match_frames(previous, &current, self.short_displacement, cancellation_token)?.0;
            let gyro = self.motion.debiased_interval_angle(first, frame)?;
            let short_fit = if short_input.is_sufficient() {
                fit_hybrid(
                    &short_input.matches,
                    short_input.relative_count,
                    gyro,
                    self.fps,
                    false,
                    cancellation_token,
                    None,
                )?
            } else {
                gyro
            };
            self.motion.add_optical_fit(frame, short_fit)?;

            // At the Speed cadence a short fit already spans the whole drift interval.
            let long_start = frame - self.drift_interval;
            if self.optical_step < self.drift_interval && long_start >= 0 && frame % self.drift_interval == 0 {
                if let Some(anchor) = self.history[(long_start % slots) as usize].as_ref() {
                    let long_input =
                        self.geometry.match_frames(anchor, &current, self.long_displacement, cancellation_token)?.0;
                    if long_input.is_sufficient() {
                        let fused = self.motion.fused_interval_angle(long_start, frame)?;
                        let long_fit = fit_hybrid(
                            &long_input.matches,
                            long_input.relative_count,
                            fused,
                            self.fps,
                            true,
                            cancellation_token,
                            None,
                        )?;
                        self.motion.apply_long_fit(long_start, frame, long_fit)?;
                    }
                }
            }
        }

        self.previous_frame = frame;
        Ok(())
    }
}

pub(crate) fn with_frame_based_vertical_eye_centers(model: &FactoryLensModel) -> FactoryLensModel {
    // Hybrid tracking measures vertical eye offsets from the frame midpoint at the width-derived pixel pitch.
    let height_at_sensor_pitch =
        model.sensor_height_millimetres * f64::from(model.frame_width_pixels) / model.sensor_width_millimetres;
    let offset = (f64::from(model.frame_height_pixels) - height_at_sensor_pitch) / 2.0;
    let mut adjusted = model.clone();
    adjusted.left_eye.center_y_pixels = model.left_eye.center_y_pixels + offset;
    adjusted.right_eye.center_y_pixels = model.right_eye.center_y_pixels + offset;
    adjusted
}
