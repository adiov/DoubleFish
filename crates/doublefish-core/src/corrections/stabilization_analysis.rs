//! Port of src/DoubleFish.Core/Corrections/StabilizationAnalysis.cs.
//!
//! Image-only tracking and drift correction for sequential R5 C luma frames.

use super::image_motion_fit::{self, frame_rate_ratio, Angles};
use super::image_stabilization_geometry::{
    displacement_limit, ImageStabilizationGeometry, MotionInput, StereoPointPair, TrackingFrame,
};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::FactoryLensModel;
use crate::support::dotnet_math;
use crate::CancellationToken;

/// What a caller may watch of every fit (the argument of the C# `Action<Stage>`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stage {
    pub(crate) frame: i32,
    pub(crate) is_long: bool,
    pub(crate) temporal: i32,
    pub(crate) pairs: Vec<StereoPointPair>,
    pub(crate) input: MotionInput,
    pub(crate) center: Angles,
    pub(crate) estimate: Angles,
}

/// Image-only tracking and drift correction for sequential R5 C luma frames.
pub(crate) struct StabilizationAnalysis {
    fps: f64,
    geometry: ImageStabilizationGeometry,
    history: Vec<Option<TrackingFrame>>,
    path: Vec<Angles>,
    short_displacement: f64,
    long_displacement: f64,
    drift_span: i32,
}

impl StabilizationAnalysis {
    pub(crate) fn new(model: &FactoryLensModel, fps: f64) -> Result<StabilizationAnalysis> {
        Error::throw_if_less_than_or_equal(fps, 0.0, "fps")?;
        let geometry = ImageStabilizationGeometry::new(model);
        let timing = frame_rate_ratio(fps);
        // `MidpointRounding.AwayFromZero`.
        let drift_span = 3.max((5.0 * timing).round() as i32);
        let scale = dotnet_math::min(1.0, 1.0 / timing);
        Ok(StabilizationAnalysis {
            fps,
            geometry,
            history: vec![None; drift_span as usize + 1],
            path: Vec::new(),
            short_displacement: displacement_limit(
                4.0 * scale * (std::f64::consts::PI / 180.0),
                model.frame_width_pixels / 2,
            ),
            long_displacement: displacement_limit(
                5.0 * scale * (std::f64::consts::PI / 180.0),
                model.frame_width_pixels / 2,
            ),
            drift_span,
        })
    }

    pub(crate) fn path(&self) -> &[Angles] {
        &self.path
    }

    /// The frame of the history slot; the C# array holds a default `TrackingFrame` (no arrays)
    /// until a frame was stored there, and reading one fails.
    fn history_frame(&self, index: usize) -> &TrackingFrame {
        self.history[index].as_ref().expect("The frame was tracked before.")
    }

    pub(crate) fn add_frame(
        &mut self,
        luma: &[f32],
        cancellation_token: &CancellationToken,
        mut observe: Option<&mut dyn FnMut(Stage)>,
    ) -> Result<()> {
        throw_if_cancellation_requested(cancellation_token)?;
        let index = self.path.len();
        let current = self.geometry.extract_frame(luma, cancellation_token)?;
        let slots = self.history.len();
        self.history[index % slots] = Some(current.clone());
        if index == 0 {
            self.path.push(Angles::default());
            return Ok(());
        }

        let (short_input, short_temporal, short_depth) = self.geometry.match_frames(
            self.history_frame((index - 1) % slots),
            &current,
            self.short_displacement,
            cancellation_token,
        )?;
        let mut increment = Angles::default();
        let mut short_center = Angles::default();
        if short_input.is_sufficient() {
            short_center = image_motion_fit::find_short_center(
                &short_input.matches,
                short_input.relative_count,
                self.fps,
                cancellation_token,
                None,
            )?;
            increment = image_motion_fit::refine_short(
                &short_input.matches,
                short_input.relative_count,
                short_center,
                Angles::from_degrees(1.0, 1.0, 0.7),
                cancellation_token,
                None,
            )?;
        }

        if let Some(observe) = observe.as_mut() {
            observe(Stage {
                frame: index as i32,
                is_long: false,
                temporal: short_temporal,
                pairs: short_depth,
                input: short_input,
                center: short_center,
                estimate: increment,
            });
        }

        self.path.push(self.path[index - 1] + increment);

        let drift_span = self.drift_span as usize;
        if index % drift_span == 0 {
            let first = index - drift_span;
            let (long_input, long_temporal, long_depth) = self.geometry.match_frames(
                self.history_frame(first % slots),
                &current,
                self.long_displacement,
                cancellation_token,
            )?;
            let center = self.path[index] - self.path[first];
            let mut actual = center;
            if long_input.is_sufficient() {
                actual = image_motion_fit::refine_long(
                    &long_input.matches,
                    long_input.relative_count,
                    center,
                    Angles::from_degrees(1.0, 1.0, 1.0),
                    cancellation_token,
                    None,
                )?;
                let error_per_frame = (center - actual) * (1.0 / f64::from(self.drift_span));
                for frame in 1..=drift_span {
                    self.path[first + frame] = self.path[first + frame] - error_per_frame * frame as f64;
                }
            }

            if let Some(observe) = observe.as_mut() {
                observe(Stage {
                    frame: index as i32,
                    is_long: true,
                    temporal: long_temporal,
                    pairs: long_depth,
                    input: long_input,
                    center,
                    estimate: actual,
                });
            }
        }

        Ok(())
    }
}
