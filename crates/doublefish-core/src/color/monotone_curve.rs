//! Port of src/DoubleFish.Core/Color/MonotoneCurve.cs.

/// Interpolates measured transfer points without overshooting neighboring values.
#[derive(Clone, Debug)]
pub(crate) struct MonotoneCurve {
    /// (input, output) pairs, by rising input.
    points: Vec<(f64, f64)>,
    slopes: Vec<f64>,
}

impl MonotoneCurve {
    /// `points` are (input, output) pairs by rising input; at least two.
    pub(crate) fn new(points: Vec<(f64, f64)>) -> MonotoneCurve {
        let mut slopes = vec![0.0; points.len()];
        let mut secants = vec![0.0; points.len() - 1];
        for i in 0..secants.len() {
            secants[i] = (points[i + 1].1 - points[i].1) / (points[i + 1].0 - points[i].0);
        }

        slopes[0] = secants[0];
        let last = slopes.len() - 1;
        slopes[last] = secants[secants.len() - 1];
        for i in 1..slopes.len() - 1 {
            let (before, after) = (secants[i - 1], secants[i]);
            if before * after > 0.0 {
                slopes[i] = 2.0 * before * after / (before + after);
            }
        }

        MonotoneCurve { points, slopes }
    }

    pub(crate) fn evaluate(&self, input: f64) -> f64 {
        let points = &self.points;
        let slopes = &self.slopes;
        let last = points.len() - 1;
        if input <= points[0].0 {
            return points[0].1 + (input - points[0].0) * slopes[0];
        }
        if input >= points[last].0 {
            return points[last].1 + (input - points[last].0) * slopes[last];
        }

        let (mut lo, mut hi) = (0, last);
        while hi - lo > 1 {
            let pivot = lo + (hi - lo) / 2;
            if input < points[pivot].0 {
                hi = pivot;
            } else {
                lo = pivot;
            }
        }

        let width = points[hi].0 - points[lo].0;
        let t = (input - points[lo].0) / width;
        let inverse = 1.0 - t;
        inverse * inverse * ((1.0 + 2.0 * t) * points[lo].1 + t * width * slopes[lo])
            + t * t * ((3.0 - 2.0 * t) * points[hi].1 - inverse * width * slopes[hi])
    }
}
