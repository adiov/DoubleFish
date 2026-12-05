//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/RotationSolver.cs.
//!
//! The C# vectorises the distance loops with `Vector<float>`; every lane computes exactly what the scalar
//! remainder loop computes, so the scalar form is used here.

use std::f64::consts::PI;

use crate::analysis_options::{AnalysisOptions, SearchStage};
use crate::conventions::{motion_model, StabilizerConventions};
use crate::dotnet::{clamp_f64, cmath, max_f64, min_f64};
use crate::mat3::Mat3;
use crate::matching::RayPairs;

const DEG: f64 = PI / 180.0;

/// Outcome of one solve. When `ok` is false the angles are zero; `matches`, `inliers` and
/// `median_residual_degrees` still describe what was measured (the residual is NaN when no solve was
/// attempted). `at_limit`: the result lies on the border of the region the refinement was confined to, so the
/// true rotation is probably larger.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SolveResult {
    pub ok: bool,
    pub pan: f64,
    pub tilt: f64,
    pub roll: f64,
    pub matches: i32,
    pub inliers: i32,
    pub median_residual_degrees: f64,
    pub at_limit: bool,
    pub residual_limit_degrees: f64,
    pub scatter_degrees: f64,
    pub scatter_limit_degrees: f64,
    pub raw_scatter_degrees: f64,
    pub agreement: f64,
    pub mixed: bool,
    /// Read by the tests only, as in the C#.
    #[allow(dead_code)]
    pub resolved: bool,
}

impl SolveResult {
    /// The C# record constructor with its defaults: only the first seven members given.
    pub fn basic(
        ok: bool,
        pan: f64,
        tilt: f64,
        roll: f64,
        matches: i32,
        inliers: i32,
        median_residual_degrees: f64,
    ) -> SolveResult {
        SolveResult {
            ok,
            pan,
            tilt,
            roll,
            matches,
            inliers,
            median_residual_degrees,
            at_limit: false,
            residual_limit_degrees: f64::NAN,
            scatter_degrees: f64::NAN,
            scatter_limit_degrees: f64::NAN,
            raw_scatter_degrees: f64::NAN,
            agreement: f64::NAN,
            mixed: false,
            resolved: false,
        }
    }
}

/// How far the area-majority solve may lie from the start of a solve, degrees per axis.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MixedRange {
    pub pan: f64,
    pub tilt: f64,
    pub roll: f64,
}

/// The optional arguments of [`RotationSolver::solve`] with the C# defaults.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SolveLimits {
    /// The solve fails when the final median residual exceeds this. Infinity = no limit.
    pub residual_limit_degrees: f64,
    /// Angle of one working pixel at the image centre (for the inlier band of the final fit).
    pub pixel_angle_radians: f64,
    /// Limit of the scatter of the matches as an angle; it is widened by `scatter_allowance_per_degree` times
    /// the solved rotation.
    pub scatter_limit_base_degrees: f64,
    pub error_limit_degrees: f64,
    pub mixed_range: Option<MixedRange>,
}

impl Default for SolveLimits {
    fn default() -> Self {
        SolveLimits {
            residual_limit_degrees: f64::INFINITY,
            pixel_angle_radians: 0.0,
            scatter_limit_base_degrees: f64::INFINITY,
            error_limit_degrees: f64::INFINITY,
            mixed_range: None,
        }
    }
}

/// Side of the grid of picture regions that vote in the area-majority solve.
const AREA_GRID: usize = 8;

/// Largest number of matches whose nearest neighbour is looked up for the scatter.
const SCATTER_SAMPLES: usize = 400;

/// Region of every match (eye * 64 + region) and which regions hold matches, per eye.
struct EyeCells {
    cell_of: Vec<usize>,
    present: Vec<bool>,
}

/// One picture region of the area-majority solve.
#[derive(Clone, Copy)]
struct Region {
    count: usize,
    cell: usize,
    cx: f64,
    cy: f64,
    cz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
}

/// Normal equations of the small rotation w that minimises sum weight * |w x c - d|^2 (c unit rays, d displacements).
#[derive(Default)]
struct Normal {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    f: f64,
    rx: f64,
    ry: f64,
    rz: f64,
    weight: f64,
}

impl Normal {
    #[allow(clippy::too_many_arguments)]
    fn add(&mut self, cx: f64, cy: f64, cz: f64, dx: f64, dy: f64, dz: f64, w: f64) {
        self.a += w * (1.0 - cx * cx);
        self.b -= w * cx * cy;
        self.c -= w * cx * cz;
        self.d += w * (1.0 - cy * cy);
        self.e -= w * cy * cz;
        self.f += w * (1.0 - cz * cz);
        self.rx += w * (cy * dz - cz * dy);
        self.ry += w * (cz * dx - cx * dz);
        self.rz += w * (cx * dy - cy * dx);
        self.weight += w;
    }

    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    fn solve(&self) -> Option<(f64, f64, f64)> {
        let (a, b, c, d, e, f) = (self.a, self.b, self.c, self.d, self.e, self.f);
        let (rx, ry, rz, weight) = (self.rx, self.ry, self.rz, self.weight);
        let (aa, ab, ac) = (d * f - e * e, c * e - b * f, b * e - c * d);
        let (ad, ae, af) = (a * f - c * c, b * c - a * e, a * d - b * b);
        let det = a * aa + b * ab + c * ac;
        if !(weight > 0.0) || !(det.abs() > 1e-6 * weight * weight * weight) {
            return None;
        }

        Some((
            (aa * rx + ab * ry + ac * rz) / det,
            (ab * rx + ad * ry + ae * rz) / det,
            (ac * rx + ae * ry + af * rz) / det,
        ))
    }
}

/// The region a refinement stage may move in (degrees).
#[derive(Clone, Copy)]
struct SearchBox {
    pan_low: f64,
    pan_high: f64,
    tilt_low: f64,
    tilt_high: f64,
    roll_low: f64,
    roll_high: f64,
}

impl SearchBox {
    const UNBOUNDED: SearchBox = SearchBox {
        pan_low: f64::NEG_INFINITY,
        pan_high: f64::INFINITY,
        tilt_low: f64::NEG_INFINITY,
        tilt_high: f64::INFINITY,
        roll_low: f64::NEG_INFINITY,
        roll_high: f64::INFINITY,
    };

    /// True when an axis with a non-empty, finite interval sits on one of its ends.
    fn on_border(&self, pan: f64, tilt: f64, roll: f64) -> bool {
        fn axis(value: f64, low: f64, high: f64) -> bool {
            high - low > 1e-9
                && !(high - low).is_infinite()
                && ((value - low).abs() < 1e-9 || (value - high).abs() < 1e-9)
        }

        axis(pan, self.pan_low, self.pan_high)
            || axis(tilt, self.tilt_low, self.tilt_high)
            || axis(roll, self.roll_low, self.roll_high)
    }

    // A hair of slack so that a point exactly on the border is not lost to rounding.
    fn contains(&self, pan: f64, tilt: f64, roll: f64) -> bool {
        pan >= self.pan_low - 1e-9
            && pan <= self.pan_high + 1e-9
            && tilt >= self.tilt_low - 1e-9
            && tilt <= self.tilt_high + 1e-9
            && roll >= self.roll_low - 1e-9
            && roll <= self.roll_high + 1e-9
    }
}

/// Staged exhaustive search for one (pan, tilt, roll) between two frames (note 05, 4.5): grid stages
/// exactly as the note describes them (every combination of centre + i * range / steps, lowest score
/// wins and becomes the next centre), followed by a refinement stage.
///
/// Not established in the note, therefore this module's own: the score of a candidate (the MEDIAN over all
/// matches of the squared distance between the rotated earlier ray and the later ray), the refinement (a 3-axis
/// pattern search, optionally finished by a least-squares fit on the inliers) and the acceptance test.
/// No randomness anywhere: the result is a pure function of the ray pairs.
pub(crate) struct RotationSolver {
    options: AnalysisOptions,
    conventions: StabilizerConventions,
}

impl RotationSolver {
    pub fn new(options: &AnalysisOptions) -> RotationSolver {
        RotationSolver {
            options: options.clone(),
            conventions: options.conventions,
        }
    }

    fn previous_to_current(&self, pan: f64, tilt: f64, roll: f64) -> Mat3 {
        motion_model::previous_to_current(pan, tilt, roll, Some(&self.conventions))
    }

    /// The solve with every optional argument at its C# default (no gates, no mixed-motion test).
    #[cfg(test)]
    pub fn solve_default(
        &self,
        pairs: &RayPairs,
        stages: &[SearchStage],
        start_pan: f64,
        start_tilt: f64,
        start_roll: f64,
    ) -> SolveResult {
        self.solve(
            pairs,
            stages,
            start_pan,
            start_tilt,
            start_roll,
            &SolveLimits::default(),
        )
    }

    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn solve(
        &self,
        pairs: &RayPairs,
        stages: &[SearchStage],
        start_pan: f64,
        start_tilt: f64,
        start_roll: f64,
        limits: &SolveLimits,
    ) -> SolveResult {
        let options = &self.options;
        let residual_limit_degrees = limits.residual_limit_degrees;
        let pixel_angle_radians = limits.pixel_angle_radians;
        let n = pairs.count;
        let minimum = 3.max(options.min_matches);
        if (n as i64) < minimum as i64 {
            return SolveResult::basic(false, 0.0, 0.0, 0.0, n as i32, 0, f64::NAN);
        }

        let mut scratch = vec![0f32; n + 8];
        let (mut pan, mut tilt, mut roll) = (start_pan, start_tilt, start_roll);
        let mut best = self.score(pairs, pan, tilt, roll, &mut scratch);
        let mut polish = false;
        let mut search_box = SearchBox::UNBOUNDED;

        for stage in stages {
            if stage.method == 0 {
                self.grid_stage(
                    pairs,
                    stage,
                    &mut pan,
                    &mut tilt,
                    &mut roll,
                    &mut best,
                    &mut scratch,
                );
            } else {
                search_box = if options.confine_refinement_to_stage_range {
                    SearchBox {
                        pan_low: pan - stage.pan_range,
                        pan_high: pan + stage.pan_range,
                        tilt_low: tilt - stage.tilt_range,
                        tilt_high: tilt + stage.tilt_range,
                        roll_low: roll - stage.roll_range,
                        roll_high: roll + stage.roll_range,
                    }
                } else {
                    SearchBox::UNBOUNDED
                };
                self.refine_stage(
                    pairs,
                    stage,
                    search_box,
                    &mut pan,
                    &mut tilt,
                    &mut roll,
                    &mut best,
                    &mut scratch,
                );
                polish = options.least_squares_polish;
            }
        }

        let threshold = max_f64(
            options.polish_inlier_factor * best.sqrt(),
            options.polish_inlier_floor_pixels * pixel_angle_radians,
        );
        let mut inliers = n as i32;
        if polish {
            let (mut p, mut t, mut r) = (pan, tilt, roll);
            let count = self.polish(pairs, &mut p, &mut t, &mut r, threshold);
            if count >= minimum && search_box.contains(p, t, r) {
                pan = p;
                tilt = t;
                roll = r;
                best = self.score(pairs, pan, tilt, roll, &mut scratch);
            }

            inliers = self.count_inliers(pairs, pan, tilt, roll, threshold);
        }

        // Three gates. The radius-relative one looks at the residual of the reported motion: everything a rotation
        // does not explain, including what is no fault of the matches (a scene with near objects seen from a moving
        // camera, a motion beyond the search range). The scatter gate and the error gate ask only whether the
        // matches are true correspondences: they look at the SCATTER, the part of the residual that differs between
        // neighbouring matches, which position noise produces and smooth effects like those do not.
        let mut residual_degrees = best.sqrt() / DEG;
        let mut raw_scatter = self.scatter(pairs, pan, tilt, roll, &mut scratch);

        // Mixed motion. A residual well above the scatter means that neighbouring matches share a displacement the
        // rotation does not explain: a part of the picture moves on its own (or is near and seen from a moving
        // camera). The median of all matches then sits between the two motions, or on the one with more keypoints.
        // Looked for instead: the rotation that the largest part of the picture AREA agrees with.
        let mut agreement = f64::NAN;
        let mut gate_residual = residual_degrees;
        let (mut mixed, mut resolved) = (false, false);
        let mut votes = n as i32;
        if limits.mixed_range.is_some()
            && !options.mixed_motion_ratio.is_infinite()
            && raw_scatter.is_finite()
            && raw_scatter > 0.0
            && n as i64 >= 4 * minimum as i64
        {
            // Two signs: the median residual is well above the scatter (the solve sits between two motions), or it
            // is not but many matches lie far outside the scatter (the solve sits on the motion with more keypoints).
            let band = max_f64(
                options.mixed_motion_band_factor * raw_scatter * DEG,
                options.polish_inlier_floor_pixels * pixel_angle_radians,
            );
            mixed = residual_degrees > options.mixed_motion_ratio * raw_scatter
                || (n as i32 - self.count_inliers(pairs, pan, tilt, roll, band)) as f64
                    > options.mixed_motion_outlier_fraction * n as f64;
        }

        if let (true, Some(range)) = (mixed, limits.mixed_range) {
            let band = max_f64(
                options.mixed_motion_band_factor * raw_scatter * DEG,
                options.polish_inlier_floor_pixels * pixel_angle_radians,
            );
            let (weights, cells) = Self::area_weights(pairs);
            agreement = Self::agreement(
                pairs,
                &weights,
                &cells,
                &self.previous_to_current(pan, tilt, roll),
                band,
                &mut scratch,
                false,
            );
            let (mut p, mut t, mut r) = (pan, tilt, roll);
            let found = self.area_majority(
                pairs,
                &weights,
                &cells,
                band,
                &mut p,
                &mut t,
                &mut r,
                &mut scratch,
            );
            if found >= agreement + options.mixed_motion_min_gain
                && (p - start_pan).abs() <= range.pan + 1e-9
                && (t - start_tilt).abs() <= range.tilt + 1e-9
                && (r - start_roll).abs() <= range.roll + 1e-9
            {
                (pan, tilt, roll) = (p, t, r);
                resolved = true;
                best = self.score(pairs, pan, tilt, roll, &mut scratch);
                residual_degrees = best.sqrt() / DEG;
                raw_scatter = self.scatter(pairs, pan, tilt, roll, &mut scratch);
                votes = self.count_inliers(pairs, pan, tilt, roll, band);
                inliers = votes;
                gate_residual = min_f64(residual_degrees, band / DEG); // the matches that agree lie within the band
                search_box = SearchBox::UNBOUNDED;
            }

            // Reported: the plain share of the picture regions whose matches lie within the band.
            agreement = Self::agreement(
                pairs,
                &weights,
                &cells,
                &self.previous_to_current(pan, tilt, roll),
                band,
                &mut scratch,
                true,
            );
        }

        // The gates never judge a solve worse by its scatter than by its residual (with few matches the nearest
        // neighbour is far away and the scatter is then no better a measure than the residual).
        let scatter_degrees = min_f64(residual_degrees, raw_scatter);
        let turned = (pan * pan + tilt * tilt + roll * roll).sqrt();
        let scatter_limit =
            limits.scatter_limit_base_degrees + options.scatter_allowance_per_degree * turned;
        let ok = inliers >= minimum
            && !(gate_residual > residual_limit_degrees)
            && !(scatter_degrees > scatter_limit)
            && !(Self::estimated_error(scatter_degrees, votes) > limits.error_limit_degrees)
            && pan.is_finite()
            && tilt.is_finite()
            && roll.is_finite();
        let mut result = SolveResult {
            ok,
            pan,
            tilt,
            roll,
            matches: n as i32,
            inliers,
            median_residual_degrees: residual_degrees,
            at_limit: search_box.on_border(pan, tilt, roll),
            residual_limit_degrees,
            scatter_degrees,
            scatter_limit_degrees: scatter_limit,
            raw_scatter_degrees: raw_scatter,
            agreement,
            mixed,
            resolved,
        };
        if !ok {
            result.pan = 0.0;
            result.tilt = 0.0;
            result.roll = 0.0;
            result.at_limit = false;
        }

        result
    }

    /// One weight per match so that every occupied region of the picture has the same total weight: the later ray
    /// is put into an 8 x 8 grid over the field of view (angle from the mean viewing direction, laid out like the
    /// fisheye picture itself; both eyes share the grid) and each match weighs 1 / (matches in its region).
    fn area_weights(pairs: &RayPairs) -> (Vec<f32>, EyeCells) {
        let n = pairs.count;
        let (mut mx, mut my, mut mz) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            mx += pairs.bx[i] as f64;
            my += pairs.by[i] as f64;
            mz += pairs.bz[i] as f64;
        }

        let length = (mx * mx + my * my + mz * mz).sqrt();
        (mx, my, mz) = if length > 1e-9 {
            (mx / length, my / length, mz / length)
        } else {
            (0.0, 0.0, 1.0)
        };

        // Any two axes perpendicular to the mean direction.
        let (mut ux, mut uy, mut uz) = if mx.abs() < 0.9 {
            (0.0, -mz, my)
        } else {
            (-mz, 0.0, mx)
        };
        let ul = (ux * ux + uy * uy + uz * uz).sqrt();
        (ux, uy, uz) = (ux / ul, uy / ul, uz / ul);
        let (vx, vy, vz) = (my * uz - mz * uy, mz * ux - mx * uz, mx * uy - my * ux);

        let mut cell_of = vec![0usize; n];
        let mut counts = vec![0i32; 2 * AREA_GRID * AREA_GRID];
        let eyes = pairs.eye.len() >= n;
        const REACH: f64 = PI / 2.0 * 1.02;
        let grid = AREA_GRID as f64;
        for i in 0..n {
            let (bx, by, bz) = (pairs.bx[i] as f64, pairs.by[i] as f64, pairs.bz[i] as f64);
            let cos = clamp_f64(bx * mx + by * my + bz * mz, -1.0, 1.0);
            let x = bx * ux + by * uy + bz * uz;
            let y = bx * vx + by * vy + bz * vz;
            let sin = (x * x + y * y).sqrt();
            let theta = cmath::acos(cos);
            let scale = if sin > 1e-9 { theta / sin } else { 1.0 };
            let cx = (((x * scale / REACH + 1.0) * 0.5 * grid) as i32)
                .clamp(0, AREA_GRID as i32 - 1) as usize;
            let cy = (((y * scale / REACH + 1.0) * 0.5 * grid) as i32)
                .clamp(0, AREA_GRID as i32 - 1) as usize;
            cell_of[i] = (if eyes && pairs.eye[i] != 0 {
                AREA_GRID * AREA_GRID
            } else {
                0
            }) + cy * AREA_GRID
                + cx;
            counts[cell_of[i]] += 1;
        }

        let present: Vec<bool> = counts.iter().map(|c| *c > 0).collect();
        let weights: Vec<f32> = (0..n).map(|i| 1f32 / counts[cell_of[i]] as f32).collect();
        (weights, EyeCells { cell_of, present })
    }

    /// Share (0..1) of the occupied picture regions whose matches agree with the rotation: sum of
    /// weight * max(0, 1 - distance^2 / band^2) over the matches, divided by the number of occupied regions
    /// (the search uses this smooth form); with `hard` every match within the band counts fully.
    fn agreement(
        pairs: &RayPairs,
        weights: &[f32],
        cells: &EyeCells,
        m: &Mat3,
        band_radians: f64,
        scratch: &mut [f32],
        hard: bool,
    ) -> f64 {
        Self::distances(pairs, m, scratch);
        let inverse = 1.0 / (band_radians * band_radians);
        const REGIONS: usize = AREA_GRID * AREA_GRID;
        let mut share = [0f64; 2 * REGIONS];
        let cell_of = &cells.cell_of;
        for i in 0..pairs.count {
            let k = 1.0 - scratch[i] as f64 * inverse;
            if k > 0.0 {
                share[cell_of[i]] += if hard {
                    weights[i] as f64
                } else {
                    weights[i] as f64 * k
                };
            }
        }

        // Per picture region, the eye that agrees less counts: the far scene lies in the same directions in both
        // eyes, so a rotation of the whole picture is agreed with by both eyes in the same regions. A rotation that
        // suits one side of the picture in one eye and the other side in the other eye (a near scene shifts in
        // opposite directions in the two eyes when the camera turns) is no rotation of the picture.
        let mut sum = 0.0;
        let mut occupied = 0;
        let present = &cells.present;
        for c in 0..REGIONS {
            let (first, second) = (present[c], present[REGIONS + c]);
            if first || second {
                occupied += 1;
                sum += if first && second {
                    min_f64(share[c], share[REGIONS + c])
                } else if first {
                    share[c]
                } else {
                    share[REGIONS + c]
                };
            }
        }

        if occupied > 0 {
            sum / occupied as f64
        } else {
            0.0
        }
    }

    /// The rotation that the largest part of the picture area agrees with (see [`Self::agreement`]), starting
    /// from the given one. Candidates: for every two picture regions the rotation that carries the median
    /// displacement of both (two directions fix a rotation); the best candidate is refined by a weighted
    /// least-squares fit on the matches within the band. Returns its agreement; the angles are changed only when a
    /// better rotation was found. Deterministic.
    #[allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]
    fn area_majority(
        &self,
        pairs: &RayPairs,
        weights: &[f32],
        cells: &EyeCells,
        band: f64,
        pan: &mut f64,
        tilt: &mut f64,
        roll: &mut f64,
        scratch: &mut [f32],
    ) -> f64 {
        let n = pairs.count;
        let cell_of = &cells.cell_of;
        let start = self.previous_to_current(*pan, *tilt, *roll);

        // Per region: mean direction (after the start rotation) and component-wise median displacement.
        const MINIMUM_PER_CELL: usize = 3;
        const MAX_REGIONS: usize = 40;
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); 2 * AREA_GRID * AREA_GRID];
        for i in 0..n {
            members[cell_of[i]].push(i);
        }

        let mut regions: Vec<Region> = Vec::new();
        let (mut ex, mut ey, mut ez) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
        for (cell, list) in members.iter().enumerate() {
            if list.len() < MINIMUM_PER_CELL {
                continue;
            }

            let (mut sx, mut sy, mut sz) = (0.0f64, 0.0f64, 0.0f64);
            for (j, &i) in list.iter().enumerate() {
                let (cx, cy, cz) =
                    start.apply(pairs.ax[i] as f64, pairs.ay[i] as f64, pairs.az[i] as f64);
                sx += cx;
                sy += cy;
                sz += cz;
                ex[j] = (pairs.bx[i] as f64 - cx) as f32;
                ey[j] = (pairs.by[i] as f64 - cy) as f32;
                ez[j] = (pairs.bz[i] as f64 - cz) as f32;
            }

            let length = (sx * sx + sy * sy + sz * sz).sqrt();
            if !(length > 1e-9) {
                continue;
            }

            let k = list.len() / 2;
            let count = list.len();
            regions.push(Region {
                count,
                cell,
                cx: sx / length,
                cy: sy / length,
                cz: sz / length,
                dx: Self::select_kth(&mut ex[..count], k) as f64,
                dy: Self::select_kth(&mut ey[..count], k) as f64,
                dz: Self::select_kth(&mut ez[..count], k) as f64,
            });
        }

        if regions.len() > MAX_REGIONS {
            // OrderByDescending(Count).ThenBy(Cell).Take(40).OrderBy(Cell): the cells are distinct, so the order is total.
            regions.sort_by(|a, b| b.count.cmp(&a.count).then(a.cell.cmp(&b.cell)));
            regions.truncate(MAX_REGIONS);
            regions.sort_by_key(|r| r.cell);
        }

        let mut best_rotation = start;
        let mut best_agreement =
            Self::agreement(pairs, weights, cells, &start, band, scratch, false);
        let mut improved = false;
        for a in 0..regions.len() {
            for b in a + 1..regions.len() {
                let mut normal = Normal::default();
                let (ra, rb) = (&regions[a], &regions[b]);
                normal.add(ra.cx, ra.cy, ra.cz, ra.dx, ra.dy, ra.dz, 1.0);
                normal.add(rb.cx, rb.cy, rb.cz, rb.dx, rb.dy, rb.dz, 1.0);
                let Some((wx, wy, wz)) = normal.solve() else {
                    continue;
                };

                let candidate = Mat3::from_rotation_vector(wx, wy, wz) * start;
                let value =
                    Self::agreement(pairs, weights, cells, &candidate, band, scratch, false);
                if value > best_agreement {
                    best_agreement = value;
                    best_rotation = candidate;
                    improved = true;
                }
            }
        }

        // Weighted least squares on the matches within the band (the weight falls to zero at its edge), a few rounds.
        let inverse = 1.0 / (band * band);
        let mut rotation = best_rotation;
        for _ in 0..6 {
            let mut normal = Normal::default();
            for i in 0..n {
                let (cx, cy, cz) =
                    rotation.apply(pairs.ax[i] as f64, pairs.ay[i] as f64, pairs.az[i] as f64);
                let (dx, dy, dz) = (
                    pairs.bx[i] as f64 - cx,
                    pairs.by[i] as f64 - cy,
                    pairs.bz[i] as f64 - cz,
                );
                let k = 1.0 - (dx * dx + dy * dy + dz * dz) * inverse;
                if k > 0.0 {
                    normal.add(cx, cy, cz, dx, dy, dz, weights[i] as f64 * k);
                }
            }

            let Some((wx, wy, wz)) = normal.solve() else {
                break;
            };

            let next = Mat3::from_rotation_vector(wx, wy, wz) * rotation;
            let value = Self::agreement(pairs, weights, cells, &next, band, scratch, false);
            if !(value > best_agreement) {
                break;
            }

            best_agreement = value;
            best_rotation = next;
            rotation = next;
            improved = true;
        }

        if improved {
            (*pan, *tilt, *roll) = motion_model::from_camera_increment(
                &best_rotation.transpose(),
                Some(&self.conventions),
            );
            best_agreement = Self::agreement(
                pairs,
                weights,
                cells,
                &self.previous_to_current(*pan, *tilt, *roll),
                band,
                scratch,
                false,
            );
        }

        best_agreement
    }

    /// Squared distance |R a - b|^2 of every pair into `scratch`.
    fn distances(pairs: &RayPairs, m: &Mat3, scratch: &mut [f32]) {
        let (m00, m01, m02) = (m.m00 as f32, m.m01 as f32, m.m02 as f32);
        let (m10, m11, m12) = (m.m10 as f32, m.m11 as f32, m.m12 as f32);
        let (m20, m21, m22) = (m.m20 as f32, m.m21 as f32, m.m22 as f32);
        for x in 0..pairs.count {
            let (ax, ay, az) = (pairs.ax[x], pairs.ay[x], pairs.az[x]);
            let ex = m00 * ax + m01 * ay + m02 * az - pairs.bx[x];
            let ey = m10 * ax + m11 * ay + m12 * az - pairs.by[x];
            let ez = m20 * ax + m21 * ay + m22 * az - pairs.bz[x];
            scratch[x] = ex * ex + ey * ey + ez * ez;
        }
    }

    /// Position noise of the matches, degrees: for (up to 400 evenly spread) matches the residual vector is compared
    /// with that of the nearest other match (nearest in direction of the later ray); the result is the median length
    /// of the difference divided by sqrt(2). For matches whose positions are disturbed independently this equals the
    /// median residual; a displacement that neighbours share drops out. Infinity for fewer than 2 matches.
    fn scatter(
        &self,
        pairs: &RayPairs,
        pan: f64,
        tilt: f64,
        roll: f64,
        scratch: &mut [f32],
    ) -> f64 {
        let n = pairs.count;
        if n < 2 {
            return f64::INFINITY;
        }

        let m = self.previous_to_current(pan, tilt, roll);
        let (mut ex, mut ey, mut ez) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
        for i in 0..n {
            let (cx, cy, cz) = m.apply(pairs.ax[i] as f64, pairs.ay[i] as f64, pairs.az[i] as f64);
            ex[i] = (cx - pairs.bx[i] as f64) as f32;
            ey[i] = (cy - pairs.by[i] as f64) as f32;
            ez[i] = (cz - pairs.bz[i] as f64) as f32;
        }

        let step = 1.max(n / SCATTER_SAMPLES);
        let mut differences = vec![0f32; n.div_ceil(step)];
        let mut count = 0;
        for i in (0..n).step_by(step) {
            let (bx, by, bz) = (pairs.bx[i], pairs.by[i], pairs.bz[i]);
            for x in 0..n {
                let (dx, dy, dz) = (pairs.bx[x] - bx, pairs.by[x] - by, pairs.bz[x] - bz);
                scratch[x] = dx * dx + dy * dy + dz * dz;
            }

            let mut nearest = f32::MAX;
            let mut at = usize::MAX;
            for j in 0..n {
                if scratch[j] < nearest && j != i {
                    nearest = scratch[j];
                    at = j;
                }
            }

            let (fx, fy, fz) = (ex[i] - ex[at], ey[i] - ey[at], ez[i] - ez[at]);
            differences[count] = fx * fx + fy * fy + fz * fz;
            count += 1;
        }

        (Self::select_kth(&mut differences[..count], count / 2) as f64 * 0.5).sqrt() / DEG
    }

    /// Expected error of a solved rotation (degrees, largest axis, one standard deviation) from the median residual
    /// (or scatter) and the number of matches: 1.7 * value / sqrt(matches). The factor is measured (README section 2), not derived.
    pub(crate) fn estimated_error(median_residual_degrees: f64, matches: i32) -> f64 {
        if matches > 0 {
            AnalysisOptions::MOTION_ERROR_FACTOR * median_residual_degrees / (matches as f64).sqrt()
        } else {
            f64::INFINITY
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn grid_stage(
        &self,
        pairs: &RayPairs,
        stage: &SearchStage,
        pan: &mut f64,
        tilt: &mut f64,
        roll: &mut f64,
        best: &mut f64,
        scratch: &mut [f32],
    ) {
        let sp = if stage.pan_range > 0.0 && stage.pan_steps > 0 {
            stage.pan_steps
        } else {
            0
        };
        let st = if stage.tilt_range > 0.0 && stage.tilt_steps > 0 {
            stage.tilt_steps
        } else {
            0
        };
        let sr = if stage.roll_range > 0.0 && stage.roll_steps > 0 {
            stage.roll_steps
        } else {
            0
        };
        let dp = if sp > 0 {
            stage.pan_range / sp as f64
        } else {
            0.0
        };
        let dt = if st > 0 {
            stage.tilt_range / st as f64
        } else {
            0.0
        };
        let dr = if sr > 0 {
            stage.roll_range / sr as f64
        } else {
            0.0
        };
        let (cp, ct, cr) = (*pan, *tilt, *roll);
        for i in -sp..=sp {
            for j in -st..=st {
                for k in -sr..=sr {
                    if i == 0 && j == 0 && k == 0 {
                        continue; // the centre is already scored
                    }

                    let (p, t, r) = (cp + i as f64 * dp, ct + j as f64 * dt, cr + k as f64 * dr);
                    let score = self.score(pairs, p, t, r, scratch);
                    if score < *best {
                        *best = score;
                        *pan = p;
                        *tilt = t;
                        *roll = r;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_stage(
        &self,
        pairs: &RayPairs,
        stage: &SearchStage,
        search_box: SearchBox,
        pan: &mut f64,
        tilt: &mut f64,
        roll: &mut f64,
        best: &mut f64,
        scratch: &mut [f32],
    ) {
        let mut dp = if stage.pan_range > 0.0 {
            stage.pan_range / 1.max(stage.pan_steps) as f64
        } else {
            0.0
        };
        let mut dt = if stage.tilt_range > 0.0 {
            stage.tilt_range / 1.max(stage.tilt_steps) as f64
        } else {
            0.0
        };
        let mut dr = if stage.roll_range > 0.0 {
            stage.roll_range / 1.max(stage.roll_steps) as f64
        } else {
            0.0
        };
        let (np, nt, nr) = (
            i32::from(dp > 0.0),
            i32::from(dt > 0.0),
            i32::from(dr > 0.0),
        );
        let budget = if stage.param > 0 { stage.param } else { 100 };
        let min_step = max_f64(1e-6, self.options.refine_min_step_degrees);
        let mut iteration = 0;
        while iteration < budget && max_f64(dp, max_f64(dt, dr)) >= min_step {
            let (cp, ct, cr) = (*pan, *tilt, *roll);
            let mut moved = false;
            for i in -np..=np {
                for j in -nt..=nt {
                    for k in -nr..=nr {
                        if i == 0 && j == 0 && k == 0 {
                            continue;
                        }

                        let (p, t, r) =
                            (cp + i as f64 * dp, ct + j as f64 * dt, cr + k as f64 * dr);
                        if !search_box.contains(p, t, r) {
                            continue;
                        }

                        let score = self.score(pairs, p, t, r, scratch);
                        if score < *best {
                            *best = score;
                            *pan = p;
                            *tilt = t;
                            *roll = r;
                            moved = true;
                        }
                    }
                }
            }

            if !moved {
                dp *= 0.5;
                dt *= 0.5;
                dr *= 0.5;
            }

            iteration += 1;
        }
    }

    fn count_inliers(
        &self,
        pairs: &RayPairs,
        pan: f64,
        tilt: f64,
        roll: f64,
        threshold: f64,
    ) -> i32 {
        let rotation = self.previous_to_current(pan, tilt, roll);
        let threshold2 = threshold * threshold;
        let mut inliers = 0;
        for i in 0..pairs.count {
            let (cx, cy, cz) =
                rotation.apply(pairs.ax[i] as f64, pairs.ay[i] as f64, pairs.az[i] as f64);
            let (dx, dy, dz) = (
                pairs.bx[i] as f64 - cx,
                pairs.by[i] as f64 - cy,
                pairs.bz[i] as f64 - cz,
            );
            if dx * dx + dy * dy + dz * dz <= threshold2 {
                inliers += 1;
            }
        }

        inliers
    }

    /// Median of |R a - b|^2 over all pairs (squared chord length, about the squared angle in radians).
    fn score(&self, pairs: &RayPairs, pan: f64, tilt: f64, roll: f64, scratch: &mut [f32]) -> f64 {
        let m = self.previous_to_current(pan, tilt, roll);
        let n = pairs.count;
        Self::distances(pairs, &m, scratch);
        Self::select_kth(&mut scratch[..n], n / 2) as f64
    }

    /// Least-squares rotation on the inliers, a few Gauss-Newton steps. Returns the inlier count.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    fn polish(
        &self,
        pairs: &RayPairs,
        pan: &mut f64,
        tilt: &mut f64,
        roll: &mut f64,
        threshold: f64,
    ) -> i32 {
        let threshold2 = threshold * threshold;
        let mut rotation = self.previous_to_current(*pan, *tilt, *roll);
        let mut inliers = 0i32;
        for _ in 0..4 {
            let (mut a, mut b, mut c, mut d, mut e, mut f) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let (mut rx, mut ry, mut rz) = (0.0f64, 0.0f64, 0.0f64);
            inliers = 0;
            for i in 0..pairs.count {
                let (cx, cy, cz) =
                    rotation.apply(pairs.ax[i] as f64, pairs.ay[i] as f64, pairs.az[i] as f64);
                let (dx, dy, dz) = (
                    pairs.bx[i] as f64 - cx,
                    pairs.by[i] as f64 - cy,
                    pairs.bz[i] as f64 - cz,
                );
                if dx * dx + dy * dy + dz * dz > threshold2 {
                    continue;
                }

                inliers += 1;
                a += 1.0 - cx * cx;
                b -= cx * cy;
                c -= cx * cz;
                d += 1.0 - cy * cy;
                e -= cy * cz;
                f += 1.0 - cz * cz;
                rx += cy * dz - cz * dy;
                ry += cz * dx - cx * dz;
                rz += cx * dy - cy * dx;
            }

            if inliers < 3.max(self.options.min_matches) {
                return inliers;
            }

            // Symmetric 3x3 solve by cofactors.
            let (aa, ab, ac) = (d * f - e * e, c * e - b * f, b * e - c * d);
            let (ad, ae, af) = (a * f - c * c, b * c - a * e, a * d - b * b);
            let det = a * aa + b * ab + c * ac;
            let count = inliers as f64;
            if !(det.abs() > 1e-9 * count * count * count) {
                return inliers;
            }

            let wx = (aa * rx + ab * ry + ac * rz) / det;
            let wy = (ab * rx + ad * ry + ae * rz) / det;
            let wz = (ac * rx + ae * ry + af * rz) / det;
            rotation = Mat3::from_rotation_vector(wx, wy, wz) * rotation;
            (*pan, *tilt, *roll) =
                motion_model::from_camera_increment(&rotation.transpose(), Some(&self.conventions));
        }

        inliers
    }

    /// k-th smallest element (0-based); reorders the slice. Deterministic (median-of-three pivot).
    pub(crate) fn select_kth(values: &mut [f32], k: usize) -> f32 {
        let (mut lo, mut hi) = (0isize, values.len() as isize - 1);
        let k = k as isize;
        while hi > lo {
            let mid = lo + ((hi - lo) >> 1);
            if values[mid as usize] < values[lo as usize] {
                values.swap(mid as usize, lo as usize);
            }

            if values[hi as usize] < values[lo as usize] {
                values.swap(hi as usize, lo as usize);
            }

            if values[hi as usize] < values[mid as usize] {
                values.swap(hi as usize, mid as usize);
            }

            let pivot = values[mid as usize];
            let (mut i, mut j) = (lo, hi);
            while i <= j {
                while values[i as usize] < pivot {
                    i += 1;
                }

                while values[j as usize] > pivot {
                    j -= 1;
                }

                if i <= j {
                    values.swap(i as usize, j as usize);
                    i += 1;
                    j -= 1;
                }
            }

            if k <= j {
                hi = j;
            } else if k >= i {
                lo = i;
            } else {
                break;
            }
        }

        values[k as usize]
    }
}
