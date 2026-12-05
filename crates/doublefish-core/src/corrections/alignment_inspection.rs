//! A bounded image of the actual analysis frame, accompanied by the detector's correspondences.

use crate::api::SourcePixel;

#[derive(Clone, Debug, PartialEq)]
pub struct AlignmentInspection {
    pub source_frame: i64,
    /// Corresponding positions in the native factory model's frame coordinates.
    pub matches: Vec<[SourcePixel; 2]>,
    pub width: usize,
    pub height: usize,
    pub gray: Vec<u8>,
}

impl AlignmentInspection {
    pub(super) fn from_luma(
        source_frame: i64,
        matches: Vec<[SourcePixel; 2]>,
        source: &[f32],
        width: i32,
        height: i32,
        first_row: i32,
    ) -> Self {
        let w = width.min(1536) as usize;
        let h = ((i64::from(height) * w as i64 + i64::from(width / 2)) / i64::from(width)).max(1) as usize;
        let mut samples = Vec::with_capacity(w * h);
        let mut maximum = 0.0_f32;
        for y in 0..h {
            // Some RAW readers develop only the rows containing the feature detection grid.
            let sy = ((2 * y + 1) * height as usize / (2 * h)) as i32 - first_row;
            let row = usize::try_from(sy).ok().and_then(|sy| source.get(sy * width as usize..(sy + 1) * width as usize));
            for x in 0..w {
                let sx = (2 * x + 1) * width as usize / (2 * w);
                let value = row.map_or(0.0, |row| row[sx].max(0.0));
                maximum = maximum.max(value);
                samples.push(value);
            }
        }
        // The matchers use different luma ranges. Use one display gain for both eyes.
        let gain = 255.0 / maximum.max(f32::EPSILON).sqrt();
        let gray = samples.into_iter().map(|value| (value.sqrt() * gain).round() as u8).collect();
        Self { source_frame, matches, width: w, height: h, gray }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cropped_analysis_band_stays_in_its_original_frame_rows() {
        let view = AlignmentInspection::from_luma(17, Vec::new(), &[1.0, 0.25, 0.0, 1.0], 4, 3, 1);
        assert_eq!(view.gray, [0, 0, 0, 0, 255, 128, 0, 255, 0, 0, 0, 0]);
        assert_eq!(view.source_frame, 17);
    }
}
