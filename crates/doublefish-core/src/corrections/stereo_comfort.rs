//! Review sparsely sampled, projected stereo hemispheres. The thresholds are editing heuristics,
//! not a guarantee of comfortable viewing. No analysis here modifies clip settings.

use super::numerics::Vector3;
use super::optical_rotation::{self, TrackedRay};
use super::parallax_image_matcher::{self, StereoMatch};
use super::{automatic_stabilization, throw_if_cancellation_requested, Error, Result};
use crate::CancellationToken;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComfortIssue {
    VerticalOffset,
    LargeDisparity,
    DepthChange,
    RapidMotion,
    CameraRoll,
}

impl ComfortIssue {
    pub fn label(self) -> &'static str {
        match self {
            Self::VerticalOffset => "Vertical offset",
            Self::LargeDisparity => "Large disparity",
            Self::DepthChange => "Depth change",
            Self::RapidMotion => "Fast movement",
            Self::CameraRoll => "Camera roll",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::VerticalOffset => "Shared details differ in height between eyes. Check stereo alignment.",
            Self::LargeDisparity => "Some details appear far apart between eyes. Check nearby subjects in the headset.",
            Self::DepthChange => "Depth changed noticeably between samples. Play through the transition.",
            Self::RapidMotion => "The view turned quickly between samples. Review the movement and stabilization.",
            Self::CameraRoll => "The view tilted sideways between samples. Check the horizon during playback.",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComfortMoment {
    /// First flagged source time, including any trim offset.
    pub seconds: f64,
    /// Last consecutive sample with this finding, equal to `seconds` for one sample.
    pub end_seconds: f64,
    pub issue: ComfortIssue,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ComfortReport {
    pub samples: usize,
    /// A stereo or temporal check lacked evidence. Other checks may still have findings.
    pub inconclusive: usize,
    /// Ordered by first occurrence. Different issues can overlap.
    pub moments: Vec<ComfortMoment>,
}

#[derive(Default)]
pub struct ComfortAnalyzer {
    report: ComfortReport,
    previous: Option<Observation>,
    active: Vec<usize>,
}

struct Observation {
    seconds: f64,
    depth: Option<f64>,
    view: Vec<f32>,
}

impl ComfortAnalyzer {
    /// Feed equally sized square eyes, packed left then right in every RGB24 row.
    /// Use projected thumbnails (ideally 320 px per eye) in increasing source time.
    pub fn push(&mut self, seconds: f64, width: usize, height: usize, rgb: &[u8]) -> Result<()> {
        self.push_with_token(seconds, width, height, rgb, &CancellationToken::none())
    }

    pub fn push_with_token(
        &mut self,
        seconds: f64,
        width: usize,
        height: usize,
        rgb: &[u8],
        token: &CancellationToken,
    ) -> Result<()> {
        throw_if_cancellation_requested(token)?;
        if !seconds.is_finite() || seconds < 0.0 || self.previous.as_ref().is_some_and(|p| p.seconds >= seconds) {
            return Err(Error::argument("Expected increasing, non-negative sample times.", "seconds"));
        }
        let (left, pairs) = match_eyes(width, height, rgb, token)?;
        let mut findings = Vec::new();
        let depth = check_geometry(&pairs, height, &mut findings);
        let view = motion_view(&left, height);
        let mut inconclusive = depth.is_none();
        if let Some(previous) = &self.previous {
            let dt = seconds - previous.seconds;
            // Do not infer a sudden change from widely separated views.
            if dt <= 2.5 {
                if let Some((before, after)) = previous.depth.zip(depth) {
                    if (before - after).abs() > 2.0 + 0.5 * dt {
                        findings.push(ComfortIssue::DepthChange);
                    }
                }
                if let Some(angles) = motion(&previous.view, &view, token)? {
                    // Minimum angle plus an allowance for smooth movement over the interval.
                    if angles.z.abs() > 3.0 + 2.5 * dt as f32 {
                        findings.push(ComfortIssue::CameraRoll);
                    }
                    if angles.x.hypot(angles.y) > 6.0 + 4.0 * dt as f32 {
                        findings.push(ComfortIssue::RapidMotion);
                    }
                } else {
                    inconclusive = true;
                }
            } else {
                inconclusive = true;
            }
        }

        throw_if_cancellation_requested(token)?;
        self.report.samples += 1;
        self.report.inconclusive += usize::from(inconclusive);
        let previous = std::mem::take(&mut self.active);
        for issue in findings {
            let moments = &mut self.report.moments;
            let index = previous.iter().copied().find(|&i| moments[i].issue == issue);
            if let Some(i) = index {
                moments[i].end_seconds = seconds;
                self.active.push(i);
            } else {
                self.active.push(moments.len());
                moments.push(ComfortMoment { seconds, end_seconds: seconds, issue });
            }
        }
        self.previous = Some(Observation { seconds, depth, view });
        Ok(())
    }

    pub fn finish(self) -> ComfortReport {
        self.report
    }
}

/// Eye-relative coordinates of the same detail, with room for a 13 × 13 colour patch.
pub(crate) struct Correspondence {
    pub left: (usize, usize),
    pub right: (usize, usize),
}

pub(crate) fn correspondences(width: usize, height: usize, rgb: &[u8]) -> Result<Vec<Correspondence>> {
    let (_, pairs) = match_eyes(width, height, rgb, &CancellationToken::none())?;
    Ok(pairs
        .into_iter()
        .map(|pair| Correspondence {
            left: (pair.left_x as usize, pair.left_y as usize),
            right: (pair.right_x.round() as usize, pair.right_y.round() as usize),
        })
        .collect())
}

/// Use the alignment solver's bidirectional normalized patch search. Restrict its
/// quadratic search radius to thumbnails, and discard the mask and distorted poles.
fn match_eyes(width: usize, side: usize, rgb: &[u8], token: &CancellationToken) -> Result<(Vec<f32>, Vec<StereoMatch>)> {
    if !(128..=640).contains(&side) || width != side * 2 || rgb.len() != width * side * 3 {
        return Err(Error::argument("Expected two square RGB24 thumbnails of 128 to 640 pixels per eye.", "rgb"));
    }
    let luma = |pixel: &[u8]| {
        (0.299 * f32::from(pixel[0]) + 0.587 * f32::from(pixel[1]) + 0.114 * f32::from(pixel[2])) / 255.0
    };
    let mut left = Vec::with_capacity(side * side);
    let mut right = Vec::with_capacity(side * side);
    for row in rgb.chunks_exact(width * 3) {
        let (l, r) = row.split_at(side * 3);
        left.extend(l.chunks_exact(3).map(luma));
        right.extend(r.chunks_exact(3).map(luma));
    }
    // At thumbnail resolution, sensor noise in dark footage and fine texture can
    // dominate the corner search. Smooth only the matching planes. Colour ratios
    // still come from the original RGB patches.
    smooth_luma(&mut left, side);
    smooth_luma(&mut right, side);
    let size = side as i32;
    let radius = size / 16; // ±11.25° including reversed eye order
    let mut pairs = parallax_image_matcher::r#match(&left, &right, size, size, radius, radius, token)?;
    let central = (side as f64 * 0.16)..(side as f64 * 0.84);
    pairs.retain(|pair| {
        pair.quality >= 0.88
            && central.contains(&f64::from(pair.left_x))
            && central.contains(&f64::from(pair.left_y))
            && central.contains(&pair.right_x)
            && central.contains(&pair.right_y)
    });
    Ok((left, pairs))
}

/// Separable [1, 2, 1] filter, with the unused outermost pixels left alone.
fn smooth_luma(plane: &mut [f32], side: usize) {
    for row in plane.chunks_exact_mut(side) {
        let mut previous = row[0];
        for i in 1..side - 1 {
            let current = row[i];
            row[i] = (previous + 2.0 * current + row[i + 1]) * 0.25;
            previous = current;
        }
    }
    for x in 0..side {
        let mut previous = plane[x];
        for y in 1..side - 1 {
            let i = y * side + x;
            let current = plane[i];
            plane[i] = (previous + 2.0 * current + plane[i + side]) * 0.25;
            previous = current;
        }
    }
}

/// Equirectangular pixel centre to camera ray, with +Y up, +Z forward.
fn ray(x: f64, y: f64, side: usize) -> Vector3 {
    let angle = |v: f64| ((v + 0.5) / side as f64 - 0.5) * std::f64::consts::PI;
    let (sin_lon, cos_lon) = angle(x).sin_cos();
    let (sin_lat, cos_lat) = (-angle(y)).sin_cos();
    Vector3::new((sin_lon * cos_lat) as f32, sin_lat as f32, (cos_lon * cos_lat) as f32)
}

fn separation(pair: &StereoMatch, side: usize) -> (f64, f64) {
    // Measure around the stereo baseline, as in the alignment inspector. Equal
    // equirectangular rows are NOT epipolar lines away from the equator. Weight
    // the residual by distance from the baseline to express true angular separation.
    let rectified = |dir: Vector3| (f64::from(dir.x).asin(), f64::from(dir.y).atan2(f64::from(dir.z)));
    let (h1, v1) = rectified(ray(f64::from(pair.left_x), f64::from(pair.left_y), side));
    let (h2, v2) = rectified(ray(pair.right_x, pair.right_y, side));
    let vertical = (v1 - v2).abs() * ((h1 + h2) * 0.5).cos();
    ((h1 - h2).abs().to_degrees(), vertical.to_degrees())
}

/// Returns a robust foreground disparity in degrees, or None for an unreliable frame.
fn check_geometry(pairs: &[StereoMatch], side: usize, findings: &mut Vec<ComfortIssue>) -> Option<f64> {
    let n = pairs.len();
    if n < 12 {
        return None;
    }
    let spread = |coordinate: fn(&StereoMatch) -> i32| {
        let min = pairs.iter().map(coordinate).min().unwrap();
        let max = pairs.iter().map(coordinate).max().unwrap();
        (max - min) as usize
    };
    if spread(|p| p.left_x) < side / 5 || spread(|p| p.left_y) < side / 6 {
        return None;
    }
    let (mut horizontal, mut vertical): (Vec<_>, Vec<_>) = pairs.iter().map(|p| separation(p, side)).unzip();
    horizontal.sort_unstable_by(f64::total_cmp);
    vertical.sort_unstable_by(f64::total_cmp);
    // Require widespread vertical error or multiple high-disparity details.
    // At low resolution allow for the uncertainty of subpixel peak interpolation.
    if vertical[n / 2] > 0.6_f64.max(0.7 * 180.0 / side as f64) {
        findings.push(ComfortIssue::VerticalOffset);
    }
    if horizontal[n - 4.max(n / 7)] > 4.0 {
        findings.push(ComfortIssue::LargeDisparity);
    }
    Some(horizontal[n * 3 / 4])
}

// Keep temporal search cost independent of the spatial scan resolution.
const TRACK_SIZE: usize = 176;

fn motion_view(left: &[f32], side: usize) -> Vec<f32> {
    let coord = |i: usize| {
        let p = ((i as f32 + 0.5) * (side as f32 / TRACK_SIZE as f32) - 0.5).clamp(0.0, (side - 1) as f32);
        let base = (p as usize).min(side - 2);
        (base, p - base as f32)
    };
    let mut view = Vec::with_capacity(TRACK_SIZE * TRACK_SIZE);
    for y in 0..TRACK_SIZE {
        let (row, t) = coord(y);
        for x in 0..TRACK_SIZE {
            let (col, s) = coord(x);
            let pixel = |i: usize| left[i] * (1.0 - s) + left[i + 1] * s;
            let i = row * side + col;
            view.push(pixel(i) * (1.0 - t) + pixel(i + side) * t);
        }
    }
    view
}

fn motion(before: &[f32], after: &[f32], token: &CancellationToken) -> Result<Option<Vector3>> {
    let size = TRACK_SIZE as i32;
    let pairs = parallax_image_matcher::r#match(before, after, size, size, 22, 22, token)?;
    let rays: Vec<_> = pairs
        .iter()
        .map(|p| {
            TrackedRay::new(
                ray(f64::from(p.left_x), f64::from(p.left_y), TRACK_SIZE),
                ray(p.right_x, p.right_y, TRACK_SIZE),
            )
        })
        .collect();
    // Require a coherent 3D rotation validated on held-out rays. A moving actor
    // or a cut should not be reported as a camera turn.
    let (reliable, rotation) = optical_rotation::try_estimate(&rays);
    Ok(reliable.then(|| automatic_stabilization::to_camera_path_angles(rotation)))
}

#[cfg(test)]
mod tests;
