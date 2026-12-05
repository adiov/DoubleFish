//! Port of src/DoubleFish.Core/Corrections/HybridGyroTrajectory.cs.

use doublefish_stabilizer::Trajectory;

use super::image_motion_fit::{frame_rate_ratio, Angles};
use super::numerics::Vector3;
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::Rational;
use crate::support::{cmath, dotnet_math};
use crate::CancellationToken;

const RADIANS_PER_DEGREE: f64 = std::f64::consts::PI / 180.0;
const DEGREES_PER_RADIAN: f64 = 180.0 / std::f64::consts::PI;
const MAXIMUM_BIAS_DISTANCE: f64 = 0.5 * RADIANS_PER_DEGREE;
const FULL_OPTICAL_WEIGHT: f64 = 0.1 * RADIANS_PER_DEGREE;
const ZERO_OPTICAL_WEIGHT: f64 = 2.0 * RADIANS_PER_DEGREE;
const BIAS_AVERAGE_RADIUS: i32 = 10;

/// Combines recorded gyroscope steps with short and long optical estimates on the source frame grid.
pub(crate) struct HybridGyroTrajectory {
    frame_rate: Rational,
    optical_frame_step: i32,
    weight_history_frames: i32,
    gyro: Vec<Angles>,
    optical: Vec<Angles>,
    fused: Vec<Angles>,
    optical_weights: Vec<Angles>,
    long_adjustments: Vec<Angles>,
    optical_end: i32,
    long_end: i32,
    long_offset: Angles,
}

impl HybridGyroTrajectory {
    pub(crate) fn start_recording(
        cumulative_degrees: &[Vector3],
        frame_rate: Rational,
        optical_frame_step: i32,
        cancellation_token: &CancellationToken,
    ) -> Result<HybridGyroTrajectory> {
        // The verified recording modes start with a fixed bias and estimate later bias from the recording.
        let first_bias = Angles::from_degrees(-0.0015382033333333335, 0.0003837166666666666, -0.004989985);
        HybridGyroTrajectory::new(
            cumulative_degrees,
            frame_rate,
            optical_frame_step,
            Some(first_bias),
            None,
            None,
            cancellation_token,
        )
    }

    /// - `cumulative_degrees`: recorded cumulative pan, tilt and roll in the camera path sense.
    /// - `frame_rate`: exact rate of the recorded pictures.
    /// - `optical_frame_step`: number of source pictures between short optical fits.
    /// - `initial_bias`: optional constant bias for the first optical interval, in radians per picture.
    /// - `first_gyro_step`: optional leading rate sample for bias estimation, in radians per picture.
    /// - `trailing_gyro_step`: optional trailing rate sample for bias estimation, in radians per picture.
    /// - `cancellation_token`: cancels bias estimation and integration.
    pub(crate) fn new(
        cumulative_degrees: &[Vector3],
        frame_rate: Rational,
        optical_frame_step: i32,
        initial_bias: Option<Angles>,
        first_gyro_step: Option<Angles>,
        trailing_gyro_step: Option<Angles>,
        cancellation_token: &CancellationToken,
    ) -> Result<HybridGyroTrajectory> {
        if !frame_rate.is_valid()
            || frame_rate.numerator > i64::from(i32::MAX)
            || frame_rate.denominator > i64::from(i32::MAX)
        {
            return Err(Error::argument_out_of_range_named("frameRate"));
        }

        Error::throw_if_less_than(cumulative_degrees.len() as i64, 2, "cumulativeDegrees")?;
        Error::throw_if_negative_or_zero(i64::from(optical_frame_step), "opticalFrameStep")?;

        let fps = frame_rate.to_double();
        let weight_history_frames = round_frames(8.0 * fps)?;
        let frame_count = cumulative_degrees.len();

        // The rate list includes two boundary samples used only by the bias windows.
        let mut rate = vec![Angles::default(); frame_count + 1];
        rate[0] = first_gyro_step.unwrap_or_default();
        for frame in 1..frame_count {
            let current = cumulative_degrees[frame];
            let previous = cumulative_degrees[frame - 1];
            rate[frame] = Angles::from_degrees(
                f64::from(current.x) - f64::from(previous.x),
                f64::from(current.y) - f64::from(previous.y),
                f64::from(current.z) - f64::from(previous.z),
            );
        }

        rate[frame_count] = trailing_gyro_step.unwrap_or(rate[frame_count - 1]);

        let scale = frame_rate_ratio(fps);
        let bias_spacing = 1.max(round_frames(5.0 * scale)?);
        let bias_samples = estimate_bias(
            &rate,
            round_frames(15.0 * scale)?,
            round_frames(30.0 * scale)?,
            bias_spacing,
            round_frames(30.0 * scale)?,
            cancellation_token,
        )?;
        let mut trajectory = HybridGyroTrajectory {
            frame_rate,
            optical_frame_step,
            weight_history_frames,
            gyro: vec![Angles::default(); frame_count],
            optical: vec![Angles::default(); frame_count],
            fused: vec![Angles::default(); frame_count],
            optical_weights: vec![Angles::default(); frame_count],
            long_adjustments: vec![Angles::default(); frame_count],
            optical_end: 0,
            long_end: 0,
            long_offset: Angles::default(),
        };
        let mut bias = initial_bias.unwrap_or(bias_samples[0]);
        let mut first = 0_i32;
        while first < frame_count as i32 - 1 {
            throw_if_cancellation_requested(cancellation_token)?;
            let last = trajectory.next_frame(first);
            let mut integrated = Angles::default();
            for frame in first + 1..=last {
                integrated = integrated + (rate[frame as usize] - bias);
                trajectory.gyro[frame as usize] = trajectory.gyro[first as usize] + integrated;
            }

            let center = round_frames((f64::from(last) + f64::from(trajectory.next_frame(0))) / f64::from(bias_spacing))?;
            bias = mean_reflected(
                &bias_samples,
                center - BIAS_AVERAGE_RADIUS,
                center + BIAS_AVERAGE_RADIUS,
                bias_samples[0],
                bias_samples[bias_samples.len() - 1],
            );
            first = last;
        }

        Ok(trajectory)
    }

    /// Returns the corrected gyroscope delta to seed an optical fit, in radians.
    pub(crate) fn debiased_interval_angle(&self, first: i32, last: i32) -> Result<Angles> {
        validate_interval(first, last, self.gyro.len() as i32 - 1)?;
        Ok(self.gyro[last as usize] - self.gyro[first as usize])
    }

    /// Returns the fused delta before long-baseline adjustments, in radians.
    pub(crate) fn fused_interval_angle(&self, first: i32, last: i32) -> Result<Angles> {
        validate_interval(first, last, self.optical_end)?;
        Ok(self.fused[last as usize] - self.fused[first as usize])
    }

    /// Integrates a short optical rotation to the next anchor, from the previous anchor.
    pub(crate) fn add_optical_fit(&mut self, frame: i32, angle: Angles) -> Result<()> {
        let first = self.optical_end;
        if frame <= first || frame != self.next_frame(first) {
            return Err(Error::argument_out_of_range("A short fit must end at the next optical anchor.", "frame"));
        }

        let length = frame - first;
        let (frame_index, first_index) = (frame as usize, first as usize);
        let mean_gyro_step = (self.gyro[frame_index] - self.gyro[first_index]) * (1.0 / f64::from(length));
        let optical_step = angle * (1.0 / f64::from(length));
        for current in first + 1..=frame {
            let history = 0.max(current - self.weight_history_frames) as usize;
            let index = current as usize;
            self.optical[index] = self.optical[first_index] + angle * (f64::from(current - first) / f64::from(length));
            let disagreement =
                (self.optical[index] - self.optical[history]) - (self.gyro[index] - self.gyro[history]);
            let weight = Angles::new(
                image_weight(disagreement.pan),
                image_weight(disagreement.tilt),
                image_weight(disagreement.roll),
            );
            self.optical_weights[index] = weight;
            let predicted =
                self.fused[index - 1] + (self.gyro[index] - self.gyro[index - 1]) + (optical_step - mean_gyro_step);
            self.fused[index] = self.gyro[index] + multiply(weight, predicted - self.gyro[index]);
        }

        self.optical_end = frame;
        Ok(())
    }

    /// Applies a long fit over the given interval and carries its offset forward.
    pub(crate) fn apply_long_fit(&mut self, first: i32, last: i32, angle: Angles) -> Result<()> {
        validate_interval(first, last, self.optical_end)?;
        if first < self.long_end {
            return Err(Error::argument_out_of_range("Long fits must be added in order without overlapping.", "first"));
        }

        let correction = multiply(
            angle - (self.fused[last as usize] - self.fused[first as usize]),
            self.optical_weights[last as usize],
        );
        for frame in self.long_end + 1..=first {
            self.long_adjustments[frame as usize] = self.long_offset;
        }

        for frame in first + 1..=last {
            self.long_adjustments[frame as usize] =
                self.long_offset + correction * (f64::from(frame - first) / f64::from(last - first));
        }

        self.long_offset = self.long_offset + correction;
        self.long_end = last;
        Ok(())
    }

    /// Returns the finished camera path in degrees, ready for smoothing.
    pub(crate) fn to_trajectory(&self) -> Result<Trajectory> {
        if self.optical_end != self.gyro.len() as i32 - 1 {
            return Err(Error::invalid_operation("Optical fits have not reached the final picture."));
        }

        let count = self.gyro.len();
        let mut pan = vec![0.0_f64; count];
        let mut tilt = vec![0.0_f64; count];
        let mut roll = vec![0.0_f64; count];
        for frame in 0..count {
            let pose = self.fused[frame]
                + if frame as i32 <= self.long_end { self.long_adjustments[frame] } else { self.long_offset };
            pan[frame] = pose.pan * DEGREES_PER_RADIAN;
            tilt[frame] = pose.tilt * DEGREES_PER_RADIAN;
            roll[frame] = pose.roll * DEGREES_PER_RADIAN;
        }

        Ok(Trajectory::from_path(self.frame_rate.numerator as i32, self.frame_rate.denominator as i32, pan, tilt, roll)?)
    }

    fn next_frame(&self, frame: i32) -> i32 {
        frame + self.optical_frame_step.min(self.gyro.len() as i32 - 1 - frame)
    }
}

fn estimate_bias(
    rate: &[Angles],
    short_radius: i32,
    long_radius: i32,
    spacing: i32,
    edge: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<Angles>> {
    let last = rate.len() as i32 - 1;
    let edge = edge.min(last / 2);
    let start = mean_reflected(rate, 0, 2 * edge, Angles::default(), Angles::default());
    let end = mean_reflected(rate, last - 2 * edge, last, Angles::default(), Angles::default());
    let mut bias = vec![Angles::default(); 1.max(rate.len() as i32 / spacing) as usize];
    for (sample, value) in bias.iter_mut().enumerate() {
        throw_if_cancellation_requested(cancellation_token)?;
        let frame = sample as i32 * spacing;
        let close = mean_reflected(rate, frame - short_radius, frame + short_radius, start, end);
        let (mut pan, mut tilt, mut roll) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut pan_count, mut tilt_count, mut roll_count) = (0_i32, 0_i32, 0_i32);
        for position in frame - long_radius..=last.min(frame + long_radius) {
            let value = reflected(rate, position, start, end);
            add_near(value.pan, close.pan, &mut pan, &mut pan_count);
            add_near(value.tilt, close.tilt, &mut tilt, &mut tilt_count);
            add_near(value.roll, close.roll, &mut roll, &mut roll_count);
        }

        *value = Angles::new(
            if pan_count == 0 { close.pan } else { pan / f64::from(pan_count) },
            if tilt_count == 0 { close.tilt } else { tilt / f64::from(tilt_count) },
            if roll_count == 0 { close.roll } else { roll / f64::from(roll_count) },
        );
    }

    Ok(bias)
}

fn mean_reflected(data: &[Angles], first: i32, last: i32, start: Angles, end: Angles) -> Angles {
    let mut total = Angles::default();
    for index in first..=last {
        total = total + reflected(data, index, start, end);
    }

    total * (1.0 / f64::from(last - first + 1))
}

fn reflected(data: &[Angles], index: i32, start: Angles, end: Angles) -> Angles {
    let last = data.len() as i32 - 1;
    if index < 0 {
        return start * 2.0 - data[(-index).min(last) as usize];
    }

    if index > last {
        return end * 2.0 - data[0.max(last - (index - last)) as usize];
    }

    data[index as usize]
}

fn add_near(value: f64, target: f64, total: &mut f64, count: &mut i32) {
    if (value - target).abs() <= MAXIMUM_BIAS_DISTANCE {
        *total += value;
        *count += 1;
    }
}

fn image_weight(delta: f64) -> f64 {
    let fraction =
        dotnet_math::clamp((delta.abs() - FULL_OPTICAL_WEIGHT) / (ZERO_OPTICAL_WEIGHT - FULL_OPTICAL_WEIGHT), 0.0, 1.0);
    0.5 + 0.5 * cmath::cos(std::f64::consts::PI * fraction)
}

fn multiply(a: Angles, b: Angles) -> Angles {
    Angles::new(a.pan * b.pan, a.tilt * b.tilt, a.roll * b.roll)
}

/// `checked((int)Math.Round(frames, MidpointRounding.AwayFromZero))`.
fn round_frames(frames: f64) -> Result<i32> {
    let rounded = frames.round();
    // Not `rounded < -2147483648.0 || ...`: a not-a-number overflows too.
    if !(rounded > -2147483649.0 && rounded < 2147483648.0) {
        return Err(Error::Overflow);
    }

    Ok(rounded as i32)
}

fn validate_interval(first: i32, last: i32, available: i32) -> Result<()> {
    Error::throw_if_negative(i64::from(first), "first")?;
    if last <= first || last > available {
        return Err(Error::argument_out_of_range_named("last"));
    }

    Ok(())
}
