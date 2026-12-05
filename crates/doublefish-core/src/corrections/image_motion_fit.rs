//! Port of src/DoubleFish.Core/Corrections/ImageMotionFit.cs,
//! src/DoubleFish.Core/Corrections/ImageMotionFit.Grid.cs,
//! src/DoubleFish.Core/Corrections/ImageMotionFit.Hybrid.cs and
//! src/DoubleFish.Core/Corrections/ImageMotionFit.Objective.cs (one C# partial class).
//!
//! Image-only R5 C motion refinement on selected geometric correspondences.

use std::ops::{Add, Mul, Sub};

use super::{stabilization_math, throw_if_cancellation_requested, Error, Result};
use crate::support::dotnet_math;
use crate::CancellationToken;

const SEED_COUNT: usize = 21;
const REFINEMENT_STEPS: i32 = 79;
const RANDOM_SEED: u32 = 0x92d6_8ca2;
const LONG_BASELINE_RANDOM_SEED: u32 = 0x2c84_29c7;
const DEGREES_TO_RADIANS: f64 = std::f64::consts::PI / 180.0;
const SEED_SEPARATION: f64 = 0.05 * DEGREES_TO_RADIANS;

/// Pan, tilt and roll in radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Angles {
    pub(crate) pan: f64,
    pub(crate) tilt: f64,
    pub(crate) roll: f64,
}

impl Angles {
    pub(crate) const fn new(pan: f64, tilt: f64, roll: f64) -> Angles {
        Angles { pan, tilt, roll }
    }

    pub(crate) fn from_degrees(pan: f64, tilt: f64, roll: f64) -> Angles {
        Angles::new(pan * DEGREES_TO_RADIANS, tilt * DEGREES_TO_RADIANS, roll * DEGREES_TO_RADIANS)
    }

    pub(crate) fn max_absolute(&self) -> f64 {
        dotnet_math::max(self.pan.abs(), dotnet_math::max(self.tilt.abs(), self.roll.abs()))
    }
}

impl Add for Angles {
    type Output = Angles;

    fn add(self, right: Angles) -> Angles {
        Angles::new(self.pan + right.pan, self.tilt + right.tilt, self.roll + right.roll)
    }
}

impl Sub for Angles {
    type Output = Angles;

    fn sub(self, right: Angles) -> Angles {
        Angles::new(self.pan - right.pan, self.tilt - right.tilt, self.roll - right.roll)
    }
}

impl Mul<f64> for Angles {
    type Output = Angles;

    fn mul(self, scale: f64) -> Angles {
        Angles::new(self.pan * scale, self.tilt * scale, self.roll * scale)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Vertex {
    offset: Angles,
    cost: f64,
}

/// What a caller may watch of every evaluated candidate (the C# `Action<Angles, ObjectiveSample>`).
pub(crate) type Observe<'a> = Option<&'a mut dyn FnMut(Angles, ObjectiveSample)>;

/// Method 7 for successive images. The center and the per-axis search radius are in radians.
pub(crate) fn refine_short(
    matches: &[Match],
    relative_count: i32,
    center: Angles,
    radius: Angles,
    cancellation_token: &CancellationToken,
    observe: Observe<'_>,
) -> Result<Angles> {
    refine(matches, relative_count, center, radius, false, cancellation_token, observe, None, REFINEMENT_STEPS)
}

/// Method 1 for a long-baseline pair, including the zero-motion seed around a displaced center.
pub(crate) fn refine_long(
    matches: &[Match],
    relative_count: i32,
    center: Angles,
    radius: Angles,
    cancellation_token: &CancellationToken,
    observe: Observe<'_>,
) -> Result<Angles> {
    refine(matches, relative_count, center, radius, true, cancellation_token, observe, None, REFINEMENT_STEPS)
}

#[allow(clippy::too_many_arguments)]
fn refine(
    matches: &[Match],
    relative_count: i32,
    center: Angles,
    radius: Angles,
    long_baseline: bool,
    cancellation_token: &CancellationToken,
    mut observe: Observe<'_>,
    fraction_override: Option<f64>,
    refinement_steps: i32,
) -> Result<Angles> {
    let fraction = fraction_override.unwrap_or(if long_baseline { 0.3 } else { 0.4 });
    let mut objective = Objective::new(matches, relative_count, fraction, fraction, false)?;
    let mut seeds = [Vertex::default(); SEED_COUNT];
    let mut random = RANDOM_SEED;
    let mut first_random = 1;

    let mut evaluate = |offset: Angles| -> Result<Vertex> {
        throw_if_cancellation_requested(cancellation_token)?;
        let angles = center + offset;
        let sample = objective.evaluate(angles);
        if let Some(observe) = observe.as_mut() {
            observe(angles, sample);
        }

        Ok(Vertex { offset, cost: sample.cost })
    };

    seeds[0] = evaluate(Angles::default())?;

    if long_baseline && center.max_absolute() > SEED_SEPARATION {
        let supplied = Angles::new(-center.pan, -center.tilt, -center.roll);
        seeds[1] = evaluate(supplied)?;
        seeds[2] = evaluate(Angles::new(
            supplied.pan * -1.3262144595678462,
            supplied.tilt * 0.32585417719694165,
            supplied.roll * -0.07761535003725806,
        ))?;
        seeds[3] = evaluate(Angles::new(
            supplied.pan * -0.1298621907201274,
            supplied.tilt * 1.2897150235459476,
            supplied.roll * -1.6515789236062157,
        ))?;
        seeds[4] = evaluate(Angles::new(
            supplied.pan * -0.7421219476363905,
            supplied.tilt * -1.3563174631810555,
            supplied.roll * -1.3044333987181154,
        ))?;
        first_random = 5;
        random = LONG_BASELINE_RANDOM_SEED;
    }

    const TO_UNIT: f64 = 1.0 / (u32::MAX as f64);
    for seed in seeds.iter_mut().skip(first_random) {
        let pan = (2.0 * radius.pan) * f64::from(next_random(&mut random)) * TO_UNIT - radius.pan;
        let tilt = (2.0 * radius.tilt) * f64::from(next_random(&mut random)) * TO_UNIT - radius.tilt;
        let roll = (2.0 * radius.roll) * f64::from(next_random(&mut random)) * TO_UNIT - radius.roll;
        *seed = evaluate(Angles::new(pan, tilt, roll))?;
    }

    sort_by_cost(&mut seeds);
    Ok(center + refine_simplex(&mut seeds[..4], &mut evaluate, refinement_steps)?.offset)
}

fn refine_simplex(
    vertices: &mut [Vertex],
    evaluate: &mut dyn FnMut(Angles) -> Result<Vertex>,
    refinement_steps: i32,
) -> Result<Vertex> {
    let mut centroid = Angles::default();
    let mut reflection = Vertex::default();
    let mut step = SimplexStep::Reflect;
    let mut shrink_vertex = 1;
    for _ in 0..refinement_steps {
        // Each update evaluates one point, including each of the three shrink vertices.
        match step {
            SimplexStep::Reflect => {
                sort_by_cost(vertices);
                centroid = (vertices[0].offset + vertices[1].offset + vertices[2].offset) * (1.0 / 3.0);
                reflection = evaluate(centroid + (centroid - vertices[3].offset))?;
                if reflection.cost < vertices[0].cost {
                    step = SimplexStep::Expand;
                } else if reflection.cost >= vertices[2].cost {
                    step = SimplexStep::Contract;
                } else {
                    vertices[3] = reflection;
                }
            }
            SimplexStep::Expand => {
                let delta = reflection.offset - centroid;
                let expansion = evaluate(delta + delta + centroid)?;
                vertices[3] = if reflection.cost <= expansion.cost { reflection } else { expansion };
                step = SimplexStep::Reflect;
            }
            SimplexStep::Contract => {
                let target = if vertices[3].cost <= reflection.cost { vertices[3] } else { reflection };
                let contraction = evaluate(centroid + (target.offset - centroid) * 0.5)?;
                if contraction.cost < target.cost {
                    vertices[3] = contraction;
                    step = SimplexStep::Reflect;
                } else {
                    step = SimplexStep::Shrink;
                    shrink_vertex = 1;
                }
            }
            SimplexStep::Shrink => {
                let best = vertices[0].offset;
                vertices[shrink_vertex] = evaluate(best + (vertices[shrink_vertex].offset - best) * 0.5)?;
                shrink_vertex += 1;
                if shrink_vertex == vertices.len() {
                    step = SimplexStep::Reflect;
                }
            }
        }
    }

    sort_by_cost(vertices);
    Ok(vertices[0])
}

fn sort_by_cost(vertices: &mut [Vertex]) {
    for i in 1..vertices.len() {
        let current = vertices[i];
        let mut previous = i as isize - 1;
        while previous >= 0 && current.cost < vertices[previous as usize].cost {
            vertices[previous as usize + 1] = vertices[previous as usize];
            previous -= 1;
        }

        vertices[(previous + 1) as usize] = current;
    }
}

fn next_random(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SimplexStep {
    Reflect,
    Expand,
    Contract,
    Shrink,
}

// ---- ImageMotionFit.Grid.cs ----

const GRID_STEPS_PER_SIDE: i32 = 7;

/// What a caller may watch of the axis scans: axis, step, candidate and its score.
pub(crate) type ObserveGrid<'a> = Option<&'a mut dyn FnMut(i32, i32, Angles, ObjectiveSample)>;

/// Canon's three method-0 axis scans before method-7 refinement.
pub(crate) fn find_short_center(
    matches: &[Match],
    relative_count: i32,
    fps: f64,
    cancellation_token: &CancellationToken,
    mut observe: ObserveGrid<'_>,
) -> Result<Angles> {
    Error::throw_if_less_than_or_equal(fps, 0.0, "fps")?;
    let frame_range = dotnet_math::min(1.0, 1.0 / frame_rate_ratio(fps));
    let pan_tilt = 4.0 * frame_range * DEGREES_TO_RADIANS;
    let roll = 3.0 * frame_range * DEGREES_TO_RADIANS;
    // (Range, PlanarFraction, AzimuthFraction)
    let axes = [
        (Angles::new(0.0, pan_tilt, 0.0), 0.2, 0.0),
        (Angles::new(pan_tilt, 0.0, 0.0), 0.2, 0.0),
        (Angles::new(0.0, 0.0, roll), 0.4, 0.4),
    ];

    let mut center = Angles::default();
    for (axis, (range, planar_fraction, azimuth_fraction)) in axes.into_iter().enumerate() {
        let mut objective = Objective::new(matches, relative_count, planar_fraction, azimuth_fraction, true)?;
        center = match observe.as_mut() {
            None => scan_axis(&mut objective, center, range, cancellation_token, None)?,
            Some(observe) => {
                let mut forward =
                    |step: i32, candidate: Angles, score: ObjectiveSample| observe(axis as i32, step, candidate, score);
                scan_axis(&mut objective, center, range, cancellation_token, Some(&mut forward))?
            }
        };
    }

    Ok(center)
}

fn scan_axis(
    objective: &mut Objective<'_>,
    center: Angles,
    range: Angles,
    cancellation_token: &CancellationToken,
    mut observe: Option<&mut dyn FnMut(i32, Angles, ObjectiveSample)>,
) -> Result<Angles> {
    let mut best = f64::MAX;
    let mut chosen = center;
    for step in -GRID_STEPS_PER_SIDE..=GRID_STEPS_PER_SIDE {
        throw_if_cancellation_requested(cancellation_token)?;
        let candidate = Angles::new(
            center.pan + (range.pan * f64::from(step)) / f64::from(GRID_STEPS_PER_SIDE),
            center.tilt + (range.tilt * f64::from(step)) / f64::from(GRID_STEPS_PER_SIDE),
            center.roll + (range.roll * f64::from(step)) / f64::from(GRID_STEPS_PER_SIDE),
        );
        let score = objective.evaluate(candidate);
        if let Some(observe) = observe.as_mut() {
            observe(step + GRID_STEPS_PER_SIDE, candidate, score);
        }

        if score.cost < best {
            best = score.cost;
            chosen = candidate;
        }
    }

    Ok(chosen)
}

pub(crate) fn frame_rate_ratio(fps: f64) -> f64 {
    // `MidpointRounding.AwayFromZero`.
    fps.round() * 0.033366700033366704
}

// ---- ImageMotionFit.Hybrid.cs ----

const SHORT_HYBRID_REFINEMENT_STEPS: i32 = 59;

pub(crate) fn fit_hybrid(
    matches: &[Match],
    relative_count: i32,
    seed: Angles,
    fps: f64,
    long_interval: bool,
    cancellation_token: &CancellationToken,
    mut observe: Observe<'_>,
) -> Result<Angles> {
    let frame_scale = dotnet_math::min(1.0, 1.0 / frame_rate_ratio(fps));
    let range =
        dotnet_math::min(4.0, f64::from(if long_interval { 5 } else { 4 }) * frame_scale) * DEGREES_TO_RADIANS;

    let mut search = |grid_planar_fraction: f64,
                      grid_azimuth_fraction: f64,
                      refinement_fraction: f64,
                      grid_range: f64|
     -> Result<Angles> {
        let mut objective = Objective::new(matches, relative_count, grid_planar_fraction, grid_azimuth_fraction, true)?;
        let mut center = scan_axis(&mut objective, seed, Angles::new(0.0, grid_range, 0.0), cancellation_token, None)?;
        center = scan_axis(&mut objective, center, Angles::new(grid_range, 0.0, 0.0), cancellation_token, None)?;
        // Both intervals evaluate 21 seeds. Each short refinement has a budget of 80 evaluations.
        refine(
            matches,
            relative_count,
            center,
            Angles::from_degrees(1.0, 1.0, 1.0),
            false,
            cancellation_token,
            match observe.as_mut() {
                Some(observe) => Some(&mut **observe),
                None => None,
            },
            Some(refinement_fraction),
            if long_interval { REFINEMENT_STEPS } else { SHORT_HYBRID_REFINEMENT_STEPS },
        )
    };

    if long_interval {
        return search(0.4, 0.4, 0.3, range);
    }

    // The second short search uses the full 4° range at both verified hybrid rates.
    let second_range =
        if fps == 30000.0 / 1001.0 || fps == 60000.0 / 1001.0 { 4.0 * DEGREES_TO_RADIANS } else { range };
    let first = search(0.2, 0.0, 0.3, range)?;
    let second = search(0.5, 0.5, 0.6, second_range)?;
    let orientation = to_quaternion(seed);
    Ok(if dot(orientation, to_quaternion(first)) >= dot(orientation, to_quaternion(second)) { first } else { second })
}

/// (X, Y, Z, W)
fn to_quaternion(angles: Angles) -> (f64, f64, f64, f64) {
    let (pan, cosine_pan) = stabilization_math::sin_cos(angles.pan * 0.5);
    let (tilt, cosine_tilt) = stabilization_math::sin_cos(angles.tilt * 0.5);
    let (roll, cosine_roll) = stabilization_math::sin_cos(angles.roll * 0.5);
    (
        cosine_roll * tilt * cosine_pan - roll * cosine_tilt * pan,
        roll * tilt * cosine_pan + cosine_roll * cosine_tilt * pan,
        roll * cosine_tilt * cosine_pan + cosine_roll * tilt * pan,
        cosine_roll * cosine_tilt * cosine_pan - roll * tilt * pan,
    )
}

fn dot(left: (f64, f64, f64, f64), right: (f64, f64, f64, f64)) -> f64 {
    left.0 * right.0 + left.1 * right.1 + left.2 * right.2 + left.3 * right.3
}

// ---- ImageMotionFit.Objective.cs ----

/// A correspondence in the estimator's 3D lens coordinates, with a reference azimuth in radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Match {
    pub(crate) reference_x: f64,
    pub(crate) reference_y: f64,
    pub(crate) reference_z: f64,
    pub(crate) current_x: f64,
    pub(crate) current_y: f64,
    pub(crate) current_z: f64,
    pub(crate) confidence: f64,
    pub(crate) reference_azimuth: f64,
}

impl Match {
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn new(
        reference_x: f64,
        reference_y: f64,
        reference_z: f64,
        current_x: f64,
        current_y: f64,
        current_z: f64,
        confidence: f64,
        reference_azimuth: f64,
    ) -> Match {
        Match { reference_x, reference_y, reference_z, current_x, current_y, current_z, confidence, reference_azimuth }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ObjectiveSample {
    pub(crate) cost: f64,
    pub(crate) planar_rank_residual: f64,
    pub(crate) azimuth_rank_residual: f64,
}

struct Objective<'matches> {
    matches: &'matches [Match],
    planar_rank: i32,
    azimuth_rank: i32,
    average_depth: bool,
    use_azimuth: bool,
    planar: Vec<f64>,
    azimuth: Vec<f64>,
}

impl<'matches> Objective<'matches> {
    fn new(
        matches: &'matches [Match],
        relative_count: i32,
        planar_fraction: f64,
        azimuth_fraction: f64,
        average_depth: bool,
    ) -> Result<Objective<'matches>> {
        let length = matches.len() as i32;
        Error::throw_if_less_than(length, 2, "matches")?;
        Error::throw_if_negative(i64::from(relative_count), "relativeCount")?;
        let use_azimuth = azimuth_fraction > 0.0;
        Ok(Objective {
            matches,
            planar_rank: (length - 1).min(20.max((f64::from(relative_count) * planar_fraction) as i32)),
            azimuth_rank: (length - 1).min(40.max((f64::from(length) * azimuth_fraction) as i32)),
            average_depth,
            use_azimuth,
            planar: vec![0.0; matches.len()],
            azimuth: if use_azimuth { vec![0.0; matches.len()] } else { Vec::new() },
        })
    }

    fn evaluate(&mut self, angles: Angles) -> ObjectiveSample {
        let mut rotation = [0.0_f64; 9];
        create_rotation(angles, &mut rotation);

        for (i, r#match) in self.matches.iter().enumerate() {
            // Apply the transpose of Rz(roll) Rx(tilt) Ry(pan).
            let x = r#match.current_y * rotation[3] + r#match.current_x * rotation[0] + r#match.current_z * rotation[6];
            let y = r#match.current_x * rotation[1] + r#match.current_y * rotation[4] + r#match.current_z * rotation[7];
            let dx = r#match.reference_x - x;
            let dy = r#match.reference_y - y;
            self.planar[i] = (dy * dy + dx * dx) * r#match.confidence;
            if self.use_azimuth {
                let depth =
                    if self.average_depth { (r#match.current_z + r#match.reference_z) * 0.5 } else { r#match.reference_z };
                let length = (x * x + y * y + depth * depth).sqrt();
                let mut reference_azimuth = r#match.reference_azimuth;
                if self.average_depth {
                    let reference_length = (r#match.reference_x * r#match.reference_x
                        + r#match.reference_y * r#match.reference_y
                        + depth * depth)
                        .sqrt();
                    reference_azimuth = stabilization_math::atan2(
                        r#match.reference_y / reference_length,
                        r#match.reference_x / reference_length,
                    );
                }

                let d_azimuth = reference_azimuth - stabilization_math::atan2(y / length, x / length);
                self.azimuth[i] = d_azimuth * d_azimuth;
            }
        }

        array_sort(&mut self.planar);
        let planar_mean = mean_below_rank(&self.planar, self.planar_rank);
        if !self.use_azimuth {
            return ObjectiveSample {
                cost: planar_mean,
                planar_rank_residual: self.planar[self.planar_rank as usize],
                azimuth_rank_residual: 0.0,
            };
        }

        array_sort(&mut self.azimuth);
        let azimuth_mean = mean_below_rank(&self.azimuth, self.azimuth_rank);
        let cost = planar_mean * azimuth_mean;
        ObjectiveSample {
            cost: if cost == 0.0 { planar_mean + azimuth_mean } else { cost },
            planar_rank_residual: self.planar[self.planar_rank as usize],
            azimuth_rank_residual: self.azimuth[self.azimuth_rank as usize],
        }
    }
}

/// `Array.Sort(double[])`: ascending, with every not-a-number first.
fn array_sort(values: &mut [f64]) {
    let mut not_numbers = 0;
    for index in 0..values.len() {
        if values[index].is_nan() {
            values.swap(index, not_numbers);
            not_numbers += 1;
        }
    }

    values[not_numbers..].sort_unstable_by(|first, second| first.partial_cmp(second).expect("numbers"));
}

fn mean_below_rank(ordered: &[f64], rank: i32) -> f64 {
    let mut total = 0.0;
    for value in &ordered[..rank.max(0) as usize] {
        total += value;
    }

    total / f64::from(rank)
}

fn create_rotation(angles: Angles, result: &mut [f64; 9]) {
    let (sin_pan, cos_pan) = stabilization_math::sin_cos(angles.pan);
    let (sin_tilt, cos_tilt) = stabilization_math::sin_cos(angles.tilt);
    let (sin_roll, cos_roll) = stabilization_math::sin_cos(angles.roll);
    let pan = [cos_pan, 0.0, sin_pan, 0.0, 1.0, 0.0, -sin_pan, 0.0, cos_pan];
    let tilt = [1.0, 0.0, 0.0, 0.0, cos_tilt, -sin_tilt, 0.0, sin_tilt, cos_tilt];
    let roll = [cos_roll, -sin_roll, 0.0, sin_roll, cos_roll, 0.0, 0.0, 0.0, 1.0];
    let mut roll_tilt = [0.0_f64; 9];
    multiply(&roll, &tilt, &mut roll_tilt);
    multiply(&roll_tilt, &pan, result);
}

fn multiply(left: &[f64; 9], right: &[f64; 9], product: &mut [f64; 9]) {
    for row in (0..9).step_by(3) {
        for column in 0..3 {
            product[row + column] =
                left[row + 1] * right[column + 3] + left[row] * right[column] + left[row + 2] * right[column + 6];
        }
    }
}
