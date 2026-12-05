//! Port of src/DoubleFish.Core/Remap/FrameResampler.cs.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::bicubic_kernel::BicubicKernel;
use super::parallel::{self, read_u16, SharedFrame};
use super::plane_black_levels::PlaneBlackLevels;
use super::remap_plan::RemapPlan;
use super::remap_sample::RemapSample;
use super::{clamp_f32, float_to_u16, Error, Result};
use crate::CancellationToken;

const BYTES_PER_SAMPLE: i64 = 2;

/// Highest 16-bit code, as the upper limit of the result.
const MAX_CODE: f32 = u16::MAX as f32;

/// The C# fast path reads this many consecutive samples per source row in one go (one 128-bit
/// register of 16-bit values) although it uses only the first four, so it needs that many to exist
/// within the row. The limit decides which samples take the fast path, and the two paths add in a
/// different order, so it is kept.
const SAMPLES_PER_REGISTER_LOAD: i32 = 8;

/// `Array.MaxLength` of .NET: the largest frame buffer the C# accepts.
const ARRAY_MAX_LENGTH: i64 = 0x7FFF_FFC7;

/// Produces output frames from source frames through remap maps: for every output pixel a
/// bicubic sample of the source at the mapped position, faded towards black by the map's opacity.
/// One instance serves a whole clip; it holds no frame-sized buffers.
///
/// **Frames** are raw planar 16-bit pictures exactly as FFmpeg's `rawvideo` writes `gbrp16le` or
/// `yuv444p16le`: the planes one after another, each plane row by row from the top, each sample
/// two bytes, low byte first. Every plane has the full picture size. The same code serves RGB and
/// YUV; the only difference is what black is ([`PlaneBlackLevels`]).
///
/// **Output layout.** The eyes' pictures are placed side by side in the order the plans were
/// given (first plan = left part of the frame), so two plans of size N give a 2N x N frame.
///
/// **Interpolation.** Cubic convolution over 4 x 4 source pixels with the kernel of
/// [`BicubicKernel`] (a = -1 unless another kernel is given), in single precision floating point,
/// rounded to the nearest code and limited to 0..65535 (the kernel can overshoot at sharp edges).
///
/// **Order of the sums** (the C# uses 128-bit vectors on the fast path; this is their scalar
/// meaning, the same on every processor):
///
/// - fast path (the 4 x 4 neighbourhood and four more samples to its right lie on the frame): for
///   each of the four columns `((r0 x v0 + r1 x v1) + r2 x v2) + r3 x v3` over the four rows, then
///   `Vector128.Dot` of the four column sums c with the horizontal weights h, which adds in pairs:
///   `(c0 x h0 + c1 x h1) + (c2 x h2 + c3 x h3)`;
/// - near the border: the same column sums starting from 0, then `((0 + c0 x h0) + c1 x h1) + ..`
///   one after another.
///
/// **Edges.** A sample closer than two pixels to the border of the source frame needs pixels that
/// do not exist; the nearest existing pixel is used in their place. Positions off the frame never
/// reach the resampler: the map gives them opacity 0.
///
/// **Threads.** Output rows are distributed over the thread pool (rayon). Every output pixel
/// depends only on the source frame and its map entry, so the result is bit-identical for any
/// number of threads. Call [`Self::resample`] from one thread at a time.
pub struct FrameResampler {
    eye_plans: Vec<Arc<RemapPlan>>,
    black_levels: PlaneBlackLevels,
    kernel: BicubicKernel,
    pool: Option<rayon::ThreadPool>,
    eye_size_pixels: i32,
    source_width_pixels: i32,
    source_height_pixels: i32,
    output_width_pixels: i32,
    output_height_pixels: i32,
    source_frame_bytes: usize,
    output_frame_bytes: usize,
    source_plane_samples: usize,
    output_plane_samples: usize,

    /// Largest `RemapSample::source_column` for which the fast path may be used (smallest is 1).
    last_fast_path_column: i32,

    /// Largest `RemapSample::source_row` for which the fast path may be used (smallest is 1).
    last_fast_path_row: i32,

    call_in_progress: AtomicBool,
}

impl FrameResampler {
    /// Creates a resampler for one clip.
    ///
    /// - `eye_plans_left_to_right`: one map per picture to place in the output frame, left to
    ///   right. All must have the same output size and point into the same source frame size.
    /// - `black_levels`: black per plane; its count is the number of planes of both the source and the output frame.
    /// - `max_degree_of_parallelism`: largest number of threads to use; 0 or less = as many as the thread pool gives.
    /// - `kernel`: interpolation kernel; `None` = [`BicubicKernel::default_kernel`] (a = -1).
    ///
    /// Fails with [`Error::Argument`] when the plans do not fit together, or a frame would exceed 2 GB.
    pub fn new(
        eye_plans_left_to_right: &[Arc<RemapPlan>],
        black_levels: PlaneBlackLevels,
        max_degree_of_parallelism: i32,
        kernel: Option<&BicubicKernel>,
    ) -> Result<FrameResampler> {
        let Some(first) = eye_plans_left_to_right.first() else {
            return Err(Error::argument("At least one remap plan is needed.", "eyePlansLeftToRight"));
        };

        for plan in eye_plans_left_to_right {
            if plan.output_eye_size_pixels() != first.output_eye_size_pixels()
                || plan.output_eye_height_pixels() != first.output_eye_height_pixels()
                || plan.source_width_pixels() != first.source_width_pixels()
                || plan.source_height_pixels() != first.source_height_pixels()
            {
                return Err(Error::argument(
                    "All remap plans must share the output eye size and the source frame size.",
                    "eyePlansLeftToRight",
                ));
            }
        }

        let eye_size_pixels = first.output_eye_size_pixels();
        let source_width_pixels = first.source_width_pixels();
        let source_height_pixels = first.source_height_pixels();
        let plan_count = i32::try_from(eye_plans_left_to_right.len()).map_err(|_| Error::Overflow)?;
        let output_width_pixels = eye_size_pixels.checked_mul(plan_count).ok_or(Error::Overflow)?;
        let output_height_pixels = first.output_eye_height_pixels();
        let plane_count = black_levels.plane_count() as i64;

        let source_bytes = i64::from(source_width_pixels) * i64::from(source_height_pixels) * plane_count * BYTES_PER_SAMPLE;
        let output_bytes = i64::from(output_width_pixels) * i64::from(output_height_pixels) * plane_count * BYTES_PER_SAMPLE;
        if source_bytes > ARRAY_MAX_LENGTH || output_bytes > ARRAY_MAX_LENGTH {
            return Err(Error::argument(
                "A frame of this size and plane count exceeds the largest buffer .NET can address (2 GB).",
                "eyePlansLeftToRight",
            ));
        }

        Ok(FrameResampler {
            eye_plans: eye_plans_left_to_right.to_vec(),
            black_levels,
            kernel: kernel.unwrap_or_else(|| BicubicKernel::default_kernel()).clone(),
            pool: parallel::thread_pool(max_degree_of_parallelism)?,
            eye_size_pixels,
            source_width_pixels,
            source_height_pixels,
            output_width_pixels,
            output_height_pixels,
            source_frame_bytes: source_bytes.max(0) as usize,
            output_frame_bytes: output_bytes.max(0) as usize,
            source_plane_samples: (source_width_pixels.max(0) as usize) * (source_height_pixels.max(0) as usize),
            output_plane_samples: (output_width_pixels.max(0) as usize) * (output_height_pixels.max(0) as usize),

            // Fast path: the 4 x 4 neighbourhood (columns c-1..c+2, rows r-1..r+2)
            // lies on the frame, and 8 samples starting at column c-1 exist in each row.
            last_fast_path_column: source_width_pixels - SAMPLES_PER_REGISTER_LOAD + 1,
            last_fast_path_row: source_height_pixels - 3,
            call_in_progress: AtomicBool::new(false),
        })
    }

    // GPU seam: doublefish-gpu. The C# has `TryCreateCudaProjector` and
    // `TryCreateCudaRgb24Projector` here, which make a `CudaRgbFrameProjector` /
    // `CudaRgb24FrameProjector` from the plans and the kernel. Connected behind the cargo feature
    // `gpu`: `try_create_gpu_projector` and `try_create_gpu_rgb24_projector` in
    // `gpu_projectors.rs` make a `GpuRgbProjector` around `doublefish_gpu::RgbProjector::new(
    // context, source width, source height, source words, map, weights, yuv matrix)`; the methods
    // below give what it takes.

    /// The condition of the C# `TryCreateCudaProjector` (`mapPerFrame`, `yuvMatrix` and `packing`
    /// are the integration layer's business): three planes whose black is 0, and square eyes.
    pub fn can_project_rgb_on_gpu(&self) -> bool {
        self.output_height_pixels == self.eye_size_pixels && self.can_project_rgb24_on_gpu()
    }

    /// The condition of the C# `TryCreateCudaRgb24Projector`: three planes whose black is 0.
    pub fn can_project_rgb24_on_gpu(&self) -> bool {
        self.plane_count() == 3 && self.black_levels.as_slice().iter().all(|level| *level == 0)
    }

    /// The map of the whole output frame, one entry per output pixel, row by row, the eyes side
    /// by side, opacity 0 where there is no picture: the map a GPU projector takes
    /// (`RemapSample` has the layout of its `MapSample`; see [`RemapSample::as_bytes`]).
    pub fn dense_map(&self) -> Vec<RemapSample> {
        let mut map = vec![RemapSample::default(); self.output_plane_samples];
        for (eye_index, plan) in self.eye_plans.iter().enumerate() {
            plan.write_dense_rows(&mut map, self.output_width_pixels as usize, eye_index * self.eye_size_pixels as usize);
        }

        map
    }

    /// The interpolation kernel; its [`BicubicKernel::phase_weights`] are the weights a GPU projector takes.
    pub fn kernel(&self) -> &BicubicKernel {
        &self.kernel
    }

    /// The maps, left to right.
    pub fn eye_plans(&self) -> &[Arc<RemapPlan>] {
        &self.eye_plans
    }

    /// Width of the source frames, in pixels.
    pub fn source_width_pixels(&self) -> i32 {
        self.source_width_pixels
    }

    /// Height of the source frames, in pixels.
    pub fn source_height_pixels(&self) -> i32 {
        self.source_height_pixels
    }

    /// Width of the output frames, in pixels: eye size x number of plans.
    pub fn output_width_pixels(&self) -> i32 {
        self.output_width_pixels
    }

    /// Height of the output frames, in pixels: the height of one eye.
    pub fn output_height_pixels(&self) -> i32 {
        self.output_height_pixels
    }

    /// Number of planes in the source and in the output frame.
    pub fn plane_count(&self) -> usize {
        self.black_levels.plane_count()
    }

    /// Exact size of one source frame: width x height x planes x 2 bytes.
    pub fn source_frame_bytes(&self) -> usize {
        self.source_frame_bytes
    }

    /// Exact size of one output frame: width x height x planes x 2 bytes.
    pub fn output_frame_bytes(&self) -> usize {
        self.output_frame_bytes
    }

    /// Fills `output_frame` from `source_frame`. Every sample of the output is written, so the
    /// buffer may be reused from frame to frame without clearing.
    ///
    /// Fails with [`Error::Argument`] when a buffer has the wrong length, and with
    /// [`Error::InvalidOperation`] when another call on this instance is still running.
    pub fn resample(&self, source_frame: &[u8], output_frame: &mut [u8]) -> Result<()> {
        if source_frame.len() != self.source_frame_bytes {
            return Err(Error::argument(
                format!("The source frame must be {} bytes, not {}.", self.source_frame_bytes, source_frame.len()),
                "sourceFrame",
            ));
        }

        if output_frame.len() != self.output_frame_bytes {
            return Err(Error::argument(
                format!("The output frame must be {} bytes, not {}.", self.output_frame_bytes, output_frame.len()),
                "outputFrame",
            ));
        }

        if self.call_in_progress.swap(true, Ordering::SeqCst) {
            return Err(Error::invalid_operation("FrameResampler.Resample is already running on another thread."));
        }

        let output = SharedFrame::new(output_frame);
        let result = parallel::for_each_row(
            self.output_height_pixels.max(0) as usize,
            self.pool.as_ref(),
            &CancellationToken::none(),
            |output_row| {
                self.resample_row(source_frame, &output, output_row);
                Ok(())
            },
        );
        self.call_in_progress.store(false, Ordering::SeqCst);
        result
    }

    /// Writes one output row of every plane: all eyes, black stretches included.
    fn resample_row(&self, source: &[u8], output: &SharedFrame<'_>, output_row: usize) {
        let eye_size = self.eye_size_pixels as usize;
        for (eye_index, plan) in self.eye_plans.iter().enumerate() {
            let map_row = plan.get_row(output_row);
            let eye_row_start = (output_row * self.output_width_pixels as usize) + (eye_index * eye_size);
            let first_column = map_row.first_column as usize;
            let end_column = map_row.end_column() as usize;

            for plane in 0..self.plane_count() {
                let start = (plane * self.output_plane_samples) + eye_row_start;
                // SAFETY: the samples of output row `output_row` belong to this worker alone.
                unsafe {
                    output.fill_u16(start, first_column, self.black_levels.get(plane));
                    output.fill_u16(start + end_column, eye_size - end_column, self.black_levels.get(plane));
                }
            }

            self.resample_lit_stretch(source, output, &map_row.samples, eye_row_start + first_column);
        }
    }

    /// Resamples the lit stretch of one row of one eye. `source` and `output` are the whole
    /// frames, `samples` the map entries of the stretch (one per output pixel), and
    /// `first_output_index` the index within an output plane of the pixel the first entry belongs to.
    fn resample_lit_stretch(
        &self,
        source: &[u8],
        output: &SharedFrame<'_>,
        samples: &[RemapSample],
        first_output_index: usize,
    ) {
        const OPACITY_UNIT: f32 = 1.0 / RemapSample::FULL_OPACITY as f32;
        let phase_weights = self.kernel.phase_weights();
        let source_width = self.source_width_pixels as usize;
        let plane_count = self.plane_count();

        for (index, sample) in samples.iter().enumerate() {
            let output_index = first_output_index + index;
            if sample.opacity_of_65535 == 0 {
                for plane in 0..plane_count {
                    // SAFETY: the samples of this output row belong to this worker alone.
                    unsafe { output.write_u16((plane * self.output_plane_samples) + output_index, self.black_levels.get(plane)) };
                }

                continue;
            }

            let column = i32::from(sample.source_column);
            let row = i32::from(sample.source_row);
            let phase_x = usize::from(sample.phase_x) * BicubicKernel::TAP_COUNT;
            let phase_y = usize::from(sample.phase_y) * BicubicKernel::TAP_COUNT;
            let weights_x: &[f32; 4] = phase_weights[phase_x..phase_x + 4].try_into().expect("four weights");
            let weights_y: &[f32; 4] = phase_weights[phase_y..phase_y + 4].try_into().expect("four weights");
            let is_opaque = sample.opacity_of_65535 == RemapSample::FULL_OPACITY;
            let opacity = f32::from(sample.opacity_of_65535) * OPACITY_UNIT;

            if column >= 1 && column <= self.last_fast_path_column && row >= 1 && row <= self.last_fast_path_row {
                // Fast path. The four horizontal neighbours of each source row are
                // blended with the vertical weights first, then the four column
                // sums with the horizontal weights (see the type description for the order).
                let top_left = ((row - 1) as usize * source_width) + (column - 1) as usize;

                for plane in 0..plane_count {
                    let start = (plane * self.source_plane_samples) + top_left;
                    let mut column_sums = [0.0_f32; 4];
                    for (tap_x, column_sum) in column_sums.iter_mut().enumerate() {
                        let at = |tap_y: usize| f32::from(read_u16(source, start + (tap_y * source_width) + tap_x));
                        *column_sum = (((at(0) * weights_y[0]) + (at(1) * weights_y[1])) + (at(2) * weights_y[2]))
                            + (at(3) * weights_y[3]);
                    }

                    // Vector128.Dot: the products are added in pairs.
                    let value = ((column_sums[0] * weights_x[0]) + (column_sums[1] * weights_x[1]))
                        + ((column_sums[2] * weights_x[2]) + (column_sums[3] * weights_x[3]));

                    // SAFETY: the samples of this output row belong to this worker alone.
                    unsafe {
                        output.write_u16(
                            (plane * self.output_plane_samples) + output_index,
                            to_code(value, is_opaque, opacity, self.black_levels.get(plane)),
                        );
                    }
                }
            } else {
                for plane in 0..plane_count {
                    let plane_start = plane * self.source_plane_samples;
                    let value = self.sample_near_border(source, plane_start, column, row, weights_x, weights_y);
                    // SAFETY: the samples of this output row belong to this worker alone.
                    unsafe {
                        output.write_u16(
                            (plane * self.output_plane_samples) + output_index,
                            to_code(value, is_opaque, opacity, self.black_levels.get(plane)),
                        );
                    }
                }
            }
        }
    }

    /// The same interpolation for a position near the frame border, one sample at a time:
    /// neighbours beyond the border are replaced by the nearest pixel on the frame.
    fn sample_near_border(
        &self,
        source: &[u8],
        plane_start: usize,
        column: i32,
        row: i32,
        weights_x: &[f32; 4],
        weights_y: &[f32; 4],
    ) -> f32 {
        let last_column = self.source_width_pixels - 1;
        let last_row = self.source_height_pixels - 1;
        let mut value = 0.0_f32;
        for (tap_x, weight_x) in weights_x.iter().enumerate() {
            let source_column = (column - 1 + tap_x as i32).clamp(0, last_column);
            let mut column_sum = 0.0_f32;
            for (tap_y, weight_y) in weights_y.iter().enumerate() {
                let source_row = (row - 1 + tap_y as i32).clamp(0, last_row);
                let index = plane_start + (source_row as usize * self.source_width_pixels as usize) + source_column as usize;
                column_sum += f32::from(read_u16(source, index)) * weight_y;
            }

            value += column_sum * weight_x;
        }

        value
    }
}

/// Applies the opacity towards black, limits to the 16-bit range and rounds to the nearest code.
#[inline(always)]
fn to_code(mut value: f32, is_opaque: bool, opacity: f32, black: u16) -> u16 {
    if !is_opaque {
        let black = f32::from(black);
        value = black + ((value - black) * opacity);
    }

    float_to_u16(clamp_f32(value, 0.0, MAX_CODE) + 0.5)
}
