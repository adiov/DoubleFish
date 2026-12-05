//! Port of src/DoubleFish.Core/Remap/RemapPlan.cs.

use super::remap_sample::RemapSample;
use crate::api::ViewerEye;

/// One row of a [`RemapPlan`]: the stretch of output pixels in that row that show picture. Pixels
/// to the left of `first_column` and from [`Self::end_column`] on are black and have no entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemapRow {
    /// Output column (within the eye's picture) of the first entry of `samples`.
    pub first_column: i32,

    /// One entry per output pixel from `first_column` on. The first and the last entry have a
    /// non-zero opacity; entries in between may have opacity 0 (a hole in the picture, for
    /// example where the image circle runs off the source frame).
    pub samples: Vec<RemapSample>,
}

impl RemapRow {
    /// `RemapRow.Empty`: a row that is black from end to end.
    pub const fn empty() -> RemapRow {
        RemapRow { first_column: 0, samples: Vec::new() }
    }

    /// Creates a row.
    pub fn new(first_column: i32, samples: Vec<RemapSample>) -> RemapRow {
        RemapRow { first_column, samples }
    }

    /// Output column just past the last entry.
    pub fn end_column(&self) -> i32 {
        self.first_column + self.samples.len() as i32
    }
}

/// The finished remap map of one eye: for every output pixel that shows picture, where in the
/// source frame its value comes from and how opaque it is. It depends only on the lens, the
/// rotations and the sizes, not on the frame content, so it is built once per clip
/// (`remap_map_builder::build`) and then used for every frame by a `FrameResampler`. Immutable
/// and safe to share between threads.
///
/// **Storage.** One array per output row that holds only the lit stretch of the row, 8 bytes per
/// pixel ([`RemapSample`]). A lens with a 140 degree field lights about 52 % of the 180 x 180
/// degree square; a 190 degree lens lights nearly all of it. See [`Self::memory_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemapPlan {
    eye: ViewerEye,
    output_eye_size_pixels: i32,
    source_width_pixels: i32,
    source_height_pixels: i32,
    stored_sample_count: i64,
    rows: Vec<RemapRow>,
}

impl RemapPlan {
    /// Creates a map from its rows (`internal` in the C#: the map builder and tests).
    pub fn new(
        eye: ViewerEye,
        output_eye_size_pixels: i32,
        source_width_pixels: i32,
        source_height_pixels: i32,
        rows: Vec<RemapRow>,
    ) -> RemapPlan {
        let mut count: i64 = 0;
        for row in &rows {
            count += row.samples.len() as i64;
        }

        RemapPlan { eye, output_eye_size_pixels, source_width_pixels, source_height_pixels, stored_sample_count: count, rows }
    }

    /// The viewer's eye this map is for.
    pub fn eye(&self) -> ViewerEye {
        self.eye
    }

    /// Width of the eye's output picture, in pixels.
    pub fn output_eye_size_pixels(&self) -> i32 {
        self.output_eye_size_pixels
    }

    /// Height of the eye's output picture, in pixels.
    pub fn output_eye_height_pixels(&self) -> i32 {
        self.rows.len() as i32
    }

    /// Width of the source frame the map points into, in pixels.
    pub fn source_width_pixels(&self) -> i32 {
        self.source_width_pixels
    }

    /// Height of the source frame the map points into, in pixels.
    pub fn source_height_pixels(&self) -> i32 {
        self.source_height_pixels
    }

    /// Number of output pixels that have an entry (the lit stretches of all rows).
    pub fn stored_sample_count(&self) -> i64 {
        self.stored_sample_count
    }

    /// Memory held by the map's entries, in bytes: [`Self::stored_sample_count`] x 8. (The
    /// per-row bookkeeping is not counted.) Upper bound for one eye: size x size x 8, i.e. 34 MB
    /// at 2048, 134 MB at 4096.
    pub fn memory_bytes(&self) -> i64 {
        self.stored_sample_count * std::mem::size_of::<RemapSample>() as i64
    }

    /// The lit stretch of one output row (0 = top).
    pub fn get_row(&self, row: usize) -> &RemapRow {
        &self.rows[row]
    }

    /// Looks one output pixel up (`TryGetSample`): `None` when the pixel is black (no entry, or
    /// an entry with opacity 0).
    pub fn try_get_sample(&self, column: i32, row: usize) -> Option<RemapSample> {
        let stored = &self.rows[row];
        let index = column - stored.first_column;
        if index < 0 || index as usize >= stored.samples.len() {
            return None;
        }

        let sample = stored.samples[index as usize];
        (sample.opacity_of_65535 != 0).then_some(sample)
    }

    /// The map as one entry per output pixel of the eye, row by row, with opacity 0 where the
    /// pixel is black: what the C# `CudaRgbFrameProjector` uploads for this eye.
    // GPU seam: doublefish-gpu (`RgbProjector::new` / `set_map` take the eyes side by side; see
    // `FrameResampler::dense_map` and, for the map of each frame of a stabilised clip,
    // `gpu_projectors::GpuRgbProjector::try_build_map`).
    pub fn write_dense_rows(&self, destination: &mut [RemapSample], destination_width: usize, first_column: usize) {
        for (row_index, row) in self.rows.iter().enumerate() {
            let start = (row_index * destination_width) + first_column + row.first_column as usize;
            destination[start..start + row.samples.len()].copy_from_slice(&row.samples);
        }
    }
}
