//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/Matching.cs.

use crate::analysis_options::AnalysisOptions;
use crate::frames::ImageGeometry;
use crate::keypoints::EyeKeypoints;
use crate::lens_model::EyeProjection;
use crate::mat3::Mat3;

/// Ray pairs of matched keypoints: A in the earlier frame, B in the later frame (rig frame, unit length).
/// As in the C#, the vectors are buffers that may be longer than `count`.
#[derive(Clone, Debug, Default)]
pub(crate) struct RayPairs {
    pub count: usize,
    pub ax: Vec<f32>,
    pub ay: Vec<f32>,
    pub az: Vec<f32>,
    pub bx: Vec<f32>,
    pub by: Vec<f32>,
    pub bz: Vec<f32>,

    /// Which eye each pair comes from (0 or 1); the value of `current_eye` when the pair was added.
    pub eye: Vec<u8>,
    pub current_eye: u8,
}

impl RayPairs {
    pub fn new() -> RayPairs {
        RayPairs::default()
    }

    pub fn ensure_capacity(&mut self, capacity: usize) {
        if self.ax.len() < capacity {
            self.ax.resize(capacity, 0.0);
            self.ay.resize(capacity, 0.0);
            self.az.resize(capacity, 0.0);
            self.bx.resize(capacity, 0.0);
            self.by.resize(capacity, 0.0);
            self.bz.resize(capacity, 0.0);
            self.eye.resize(capacity, 0);
        }
    }

    pub fn add(&mut self, from: &EyeKeypoints, i: usize, to: &EyeKeypoints, j: usize) {
        if self.count == self.ax.len() {
            self.ensure_capacity(256.max(self.count * 2));
        }

        let k = self.count;
        self.ax[k] = from.rx[i];
        self.ay[k] = from.ry[i];
        self.az[k] = from.rz[i];
        self.bx[k] = to.rx[j];
        self.by[k] = to.ry[j];
        self.bz[k] = to.rz[j];
        self.eye[k] = self.current_eye;
        self.count += 1;
    }

    /// Keeps at most `limit` pairs, evenly spread over the current order (deterministic).
    pub fn thin(&mut self, limit: i32) {
        if limit <= 0 || self.count <= limit as usize {
            return;
        }

        let limit = limit as usize;
        for k in 0..limit {
            let source = (k as i64 * self.count as i64 / limit as i64) as usize;
            self.ax[k] = self.ax[source];
            self.ay[k] = self.ay[source];
            self.az[k] = self.az[source];
            self.bx[k] = self.bx[source];
            self.by[k] = self.by[source];
            self.bz[k] = self.bz[source];
            self.eye[k] = self.eye[source];
        }

        self.count = limit;
    }
}

/// Nearest-neighbour matching of binary descriptors inside a displacement window, with the
/// two-nearest ratio test and a one-to-one check (note 05, 4.4: k = 2, displacement limit, distance
/// limit). The reference matcher itself was not studied; this is this module's own.
pub(crate) mod keypoint_matcher {
    use super::*;

    /// Appends the accepted matches from `from` (earlier frame) to `to` (later frame) to `pairs`. When
    /// `prediction` is given, each earlier keypoint is searched around the position its ray takes after
    /// that rotation.
    #[allow(clippy::too_many_arguments)]
    pub fn match_keypoints(
        from: &EyeKeypoints,
        to: &EyeKeypoints,
        geometry_of_to: ImageGeometry,
        projection: &EyeProjection,
        prediction: Option<&Mat3>,
        radius_x: f64,
        radius_y: f64,
        options: &AnalysisOptions,
        pairs: &mut RayPairs,
    ) -> i32 {
        if from.count == 0 || to.count == 0 {
            return 0;
        }

        let (w, h) = (to.width, to.height);
        let (rx, ry) = (radius_x.max(1.0) as f32, radius_y.max(1.0) as f32);
        let cell = rx.max(ry);
        let (gw, gh) = ((w as f32 / cell) as i32 + 1, (h as f32 / cell) as i32 + 1);
        let cells = (gw * gh) as usize;

        // Counting sort of the later frame's keypoints into the cell grid.
        let mut start = vec![0usize; cells + 1];
        let mut cell_of = vec![0usize; to.count];
        for j in 0..to.count {
            let cx = ((to.x[j] / cell) as i32).clamp(0, gw - 1);
            let cy = ((to.y[j] / cell) as i32).clamp(0, gh - 1);
            cell_of[j] = (cy * gw + cx) as usize;
            start[cell_of[j] + 1] += 1;
        }

        for c in 0..cells {
            start[c + 1] += start[c];
        }

        let mut order = vec![0usize; to.count];
        let mut fill = vec![0usize; cells];
        for j in 0..to.count {
            let c = cell_of[j];
            order[start[c] + fill[c]] = j;
            fill[c] += 1;
        }

        let shift = options.dist_ratio_shift;
        let ratio_numerator = (1i32 << shift) - options.dist_ratio_offset;
        let max_distance = options.max_descriptor_distance;

        let mut best_from = vec![-1i64; to.count];
        let mut best_distance = vec![i32::MAX; to.count];

        for i in 0..from.count {
            let (mut px, mut py) = (from.x[i], from.y[i]);
            if let Some(rotation) = prediction {
                let (qx, qy, qz) =
                    rotation.apply(from.rx[i] as f64, from.ry[i] as f64, from.rz[i] as f64);
                let Some((sx, sy)) = projection.try_ray_to_pixel(qx, qy, qz) else {
                    continue;
                };
                px = geometry_of_to.from_source_x(sx) as f32;
                py = geometry_of_to.from_source_y(sy) as f32;
            }

            let (cx0, cx1) = (
                0.max(((px - rx) / cell) as i32),
                (gw - 1).min(((px + rx) / cell) as i32),
            );
            let (cy0, cy1) = (
                0.max(((py - ry) / cell) as i32),
                (gh - 1).min(((py + ry) / cell) as i32),
            );
            if px + rx < 0.0 || py + ry < 0.0 {
                continue;
            }

            let (d0, d1) = (from.d0[i], from.d1[i]);
            let (mut best, mut second, mut best_index) = (i32::MAX, i32::MAX, -1i64);
            for cy in cy0..=cy1 {
                for cx in cx0..=cx1 {
                    let c = (cy * gw + cx) as usize;
                    for &j in &order[start[c]..start[c + 1]] {
                        if (to.x[j] - px).abs() > rx || (to.y[j] - py).abs() > ry {
                            continue;
                        }

                        let distance =
                            ((d0 ^ to.d0[j]).count_ones() + (d1 ^ to.d1[j]).count_ones()) as i32;
                        if distance < best || (distance == best && (j as i64) < best_index) {
                            second = best;
                            best = distance;
                            best_index = j as i64;
                        } else if distance < second {
                            second = distance;
                        }
                    }
                }
            }

            if best_index < 0 || best > max_distance {
                continue;
            }

            // Ratio test in fixed point: best / second <= (2^shift - offset) / 2^shift.
            if second != i32::MAX
                && ((best as i64) << shift) > second as i64 * ratio_numerator as i64
            {
                continue;
            }

            let target = best_index as usize;
            if best < best_distance[target] {
                best_distance[target] = best;
                best_from[target] = i as i64;
            }
        }

        let mut added = 0;
        for j in 0..to.count {
            if best_from[j] >= 0 {
                pairs.add(from, best_from[j] as usize, to, j);
                added += 1;
            }
        }

        added
    }
}
