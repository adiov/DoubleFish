//! Port of src/DoubleFish.Core/Remap/Rgb16DpxResampler.cs.

use super::output_eye_geometry;
use super::parallel::{self, read_u16, SharedFrame};
use super::precise_remap_requests;
use super::remap_eye_mapper::RemapEyeMapper;
use super::remap_eye_request::RemapEyeRequest;
use super::remap_map_builder::longitude_tables;
use super::remap_sample::RemapSourcePosition;
use super::rgb24_preview_sampler;
use super::theater_geometry::TheaterGeometry;
use super::yuv_code::Packing444;
use super::{clamp_f32, float_to_u16, fused_multiply_add_f32, Error, Result};
use crate::api::{ConversionSettings, Rotation, StabilizationPath};
use crate::projection::view_direction::angles;
use crate::support::cmath;
use crate::CancellationToken;

/// One entry of the full-precision map (`Rgb16DpxResampler.Sample` in the C#): a source position
/// in edge coordinates (the first pixel centre is (0.5, 0.5)) and an opacity. 12 bytes, the
/// `DpxSample` of the GPU kernels (doublefish-gpu).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DpxSample {
    /// Horizontal position, in source pixels from the frame's left edge.
    pub x: f32,
    /// Vertical position, in source pixels from the frame's top edge.
    pub y: f32,
    /// 0 (black) to 1 (picture).
    pub opacity: f32,
}

const _: () = assert!(std::mem::size_of::<DpxSample>() == 12);

impl DpxSample {
    /// Creates a sample from its three values.
    pub const fn new(x: f32, y: f32, opacity: f32) -> DpxSample {
        DpxSample { x, y, opacity }
    }

    /// A stretch of map entries as raw bytes, 12 per entry, in the machine's byte order.
    pub fn as_bytes(samples: &[DpxSample]) -> &[u8] {
        // SAFETY: `DpxSample` is `repr(C)` with three `f32` and no padding; every bit pattern of
        // its bytes is initialised data.
        unsafe { std::slice::from_raw_parts(samples.as_ptr().cast::<u8>(), std::mem::size_of_val(samples)) }
    }
}

/// The lit stretch of one row of one eye.
#[derive(Clone, Debug)]
struct Row {
    start: usize,
    samples: Vec<DpxSample>,
}

// GPU seam: doublefish-gpu. Stands for the C# `CudaRgb16DpxProjector` in `Resample`. With the
// cargo feature `gpu` the implementation is `gpu_projectors::GpuDpxProjector` (around
// `doublefish_gpu::DpxProjector`): a fixed map (`Rgb16DpxResampler::dense_map`), or for moving
// rotations a map built on the device for each frame (`gpu_projectors::GpuMapBuilder`).
// `Rgb16DpxResampler::resample` falls back to the processor whenever a method answers false.
/// A device that can do the work of [`Rgb16DpxResampler::resample`].
pub trait Rgb16DpxProjector {
    /// Projects one frame with the fixed map the projector was made with (`TryProject(source, output)`).
    fn try_project(&mut self, source: &[u8], output: &mut [u8]) -> bool;

    /// Projects a packed RGB16 frame from the RAW developer into planar G, B, R.
    #[cfg(feature = "gpu")]
    fn try_project_resident(&mut self, _source: doublefish_gpu::ResidentRgb16<'_>, _output: &mut [u8]) -> bool { false }

    /// The same for a frame whose rotations change from frame to frame, from this frame's mappers.
    #[cfg(feature = "gpu")]
    fn try_project_resident_moving(
        &mut self,
        _source: doublefish_gpu::ResidentRgb16<'_>,
        _output: &mut [u8],
        _mappers: &[RemapEyeMapper],
    ) -> bool {
        false
    }

    /// Projects one frame whose rotations change from frame to frame, from the mappers of this
    /// frame, left eye first (`TryProject(source, output, mappers)`; see
    /// [`RemapEyeMapper::write_device_parameters`]).
    fn try_project_moving(&mut self, source: &[u8], output: &mut [u8], mappers: &[RemapEyeMapper]) -> bool;
}

/// Resamples full-precision coordinates for R5 C RGB16 DPX and video exports.
///
/// Frames are three planes of 16-bit samples (low byte first), one after another.
pub struct Rgb16DpxResampler {
    source_width: i32,
    source_height: i32,
    source_plane_samples: usize,
    eye_width: i32,
    output_width: i32,
    output_height: i32,
    output_plane_samples: usize,
    source_frame_bytes: usize,
    output_frame_bytes: usize,
    eyes: Option<Vec<Vec<Row>>>,
    moving: Option<(ConversionSettings, StabilizationPath)>,
    theater: Option<TheaterGeometry>,
    sin_longitude: Vec<f64>,
    cos_longitude: Vec<f64>,
    cancellation_token: CancellationToken,
    packing: Option<Packing444>,
    next_source_frame: i64,
}

impl Rgb16DpxResampler {
    /// Prepares the resampler: a fixed map, or nothing yet when the rotations change from frame to frame.
    ///
    /// The C# defaults of the trailing arguments are `first_source_frame` 0, `frame_count` 0,
    /// `packing` none and `stabilize_theater` false.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        settings: &ConversionSettings,
        theater: Option<TheaterGeometry>,
        mono: bool,
        source_width: i32,
        source_height: i32,
        cancellation_token: &CancellationToken,
        first_source_frame: i64,
        frame_count: i64,
        packing: Option<Packing444>,
        stabilize_theater: bool,
    ) -> Result<Rgb16DpxResampler> {
        let source_plane_samples = source_width.checked_mul(source_height).ok_or(Error::Overflow)?;
        let eye_width = theater.as_ref().map_or(settings.output_eye_size_pixels, TheaterGeometry::width);
        let output_height = theater.as_ref().map_or(eye_width, TheaterGeometry::height);
        let output_width = eye_width.checked_mul(if mono { 1 } else { 2 }).ok_or(Error::Overflow)?;
        let output_plane_samples = output_width.checked_mul(output_height).ok_or(Error::Overflow)?;
        let source_frame_bytes =
            source_plane_samples.checked_mul(3).and_then(|samples| samples.checked_mul(2)).ok_or(Error::Overflow)?;
        let output_frame_bytes =
            output_plane_samples.checked_mul(3).and_then(|samples| samples.checked_mul(2)).ok_or(Error::Overflow)?;
        let (sin_longitude, cos_longitude) =
            if theater.is_none() { longitude_tables(eye_width) } else { (Vec::new(), Vec::new()) };

        let mut resampler = Rgb16DpxResampler {
            source_width,
            source_height,
            source_plane_samples: source_plane_samples.max(0) as usize,
            eye_width,
            output_width,
            output_height,
            output_plane_samples: output_plane_samples.max(0) as usize,
            source_frame_bytes: source_frame_bytes.max(0) as usize,
            output_frame_bytes: output_frame_bytes.max(0) as usize,
            eyes: None,
            moving: None,
            theater,
            sin_longitude,
            cos_longitude,
            cancellation_token: cancellation_token.clone(),
            packing,
            next_source_frame: 0,
        };

        let mut correction: Option<Rotation> = None;
        let mut mask: Option<Rotation> = None;
        if let (true, Some(path)) = (resampler.theater.is_none() || stabilize_theater, settings.stabilization.as_ref()) {
            // An estimated count may exceed what the decoder emits. Validate each emitted frame
            // against the stabilization path unless the whole range can be checked here.
            let mut is_moving = false;
            if frame_count > 0
                && first_source_frame >= path.first_source_frame()
                && frame_count - 1 <= path.last_source_frame() - first_source_frame
            {
                correction = Some(path.get_correction(first_source_frame)?);
                mask = path.get_mask_correction(first_source_frame)?;
                for offset in 1..frame_count {
                    if cancellation_token.is_cancellation_requested() {
                        return Err(Error::OperationCanceled);
                    }

                    let frame = first_source_frame + offset;
                    if Some(path.get_correction(frame)?) != correction || path.get_mask_correction(frame)? != mask {
                        is_moving = true;
                        break;
                    }
                }
            } else {
                is_moving = true;
            }

            if is_moving {
                resampler.moving = Some((settings.clone(), path.clone()));
                resampler.next_source_frame = first_source_frame;
                return Ok(resampler);
            }
        }

        let requests = precise_remap_requests::create(
            settings,
            eye_width,
            source_width,
            source_height,
            correction,
            mask,
            resampler.theater.is_none(),
        )?;
        let eye_count = if mono { 1 } else { 2 };
        let mut eyes = Vec::with_capacity(eye_count);
        for request in requests.iter().take(eye_count) {
            eyes.push(resampler.build_map(request)?);
        }

        resampler.eyes = Some(eyes);
        Ok(resampler)
    }

    /// Exact size of one source frame, in bytes.
    pub fn source_frame_bytes(&self) -> usize {
        self.source_frame_bytes
    }

    /// Width of the output frames, in pixels.
    pub fn output_width_pixels(&self) -> i32 {
        self.output_width
    }

    /// Height of the output frames, in pixels.
    pub fn output_height_pixels(&self) -> i32 {
        self.output_height
    }

    /// Exact size of one output frame, in bytes.
    pub fn output_frame_bytes(&self) -> usize {
        self.output_frame_bytes
    }

    /// Memory held by the fixed map, in bytes; 0 when the rotations change from frame to frame.
    pub fn map_bytes(&self) -> i64 {
        self.eyes.as_ref().map_or(0, |eyes| {
            eyes.iter()
                .map(|eye| {
                    eye.iter().map(|row| (row.samples.len() * std::mem::size_of::<DpxSample>()) as i64).sum::<i64>()
                })
                .sum()
        })
    }

    // GPU seam: doublefish-gpu. The C# `TryCreateCudaProjector` makes: nothing for a moving
    // Theater picture; `CudaRgb16DpxProjector.TryCreateMoving(source width, source height, eye
    // width, eye count, packing)` for moving rotations; otherwise
    // `CudaRgb16DpxProjector.TryCreate(source width, source height, output plane samples,
    // UploadMap, packing)`, where `UploadMap` writes what `dense_map` returns. Connected behind the
    // cargo feature `gpu` for both without a packing: `try_create_gpu_projector` in
    // `gpu_projectors.rs`, which reads the accessors below. A packing (the kernel
    // `projectYuv444p10`) has no kernel in doublefish-gpu and stays on the processor.

    /// True when the rotations change from frame to frame, so that there is no fixed map.
    pub fn is_moving(&self) -> bool {
        self.moving.is_some()
    }

    /// Width of the source frames, in pixels.
    pub fn source_width_pixels(&self) -> i32 {
        self.source_width
    }

    /// Height of the source frames, in pixels.
    pub fn source_height_pixels(&self) -> i32 {
        self.source_height
    }

    /// True for a Theater picture.
    pub fn has_theater(&self) -> bool {
        self.theater.is_some()
    }

    /// Width of one eye's picture, in pixels.
    pub fn eye_width_pixels(&self) -> i32 {
        self.eye_width
    }

    /// The token that ends a map build early.
    pub fn cancellation_token(&self) -> &CancellationToken {
        &self.cancellation_token
    }

    /// The 4:4:4 packing of the output, when it is not RGB.
    pub fn packing(&self) -> Option<&Packing444> {
        self.packing.as_ref()
    }

    /// The fixed map as one entry per output pixel, row by row, the eyes side by side, opacity 0
    /// where there is no picture (the device map of the C#'s `UploadMap`); `None` when the
    /// rotations change from frame to frame.
    pub fn dense_map(&self) -> Option<Vec<DpxSample>> {
        let eyes = self.eyes.as_ref()?;
        let mut map = vec![DpxSample::default(); self.output_plane_samples];
        for (eye, rows) in eyes.iter().enumerate() {
            for (row, samples) in rows.iter().enumerate() {
                let first = row * self.output_width as usize + eye * self.eye_width as usize + samples.start;
                map[first..first + samples.samples.len()].copy_from_slice(&samples.samples);
            }
        }

        Some(map)
    }

    fn locate(&self, mapper: &RemapEyeMapper, column: usize, row: i32, sin_latitude: f64, cos_latitude: f64) -> RemapSourcePosition {
        match &self.theater {
            None => mapper.locate_direction(self.sin_longitude[column], self.cos_longitude[column], sin_latitude, cos_latitude),
            Some(theater) => theater.locate(mapper, column, row),
        }
    }

    fn build_map(&self, request: &RemapEyeRequest) -> Result<Vec<Row>> {
        let mapper = RemapEyeMapper::new(request)?;
        let eye_width = self.eye_width.max(0) as usize;
        parallel::map_rows(self.output_height.max(0) as usize, None, &self.cancellation_token, |row| {
            let latitude =
                angles::to_radians(output_eye_geometry::latitude_degrees(row as f64, self.output_height));
            let sin_latitude = cmath::sin(latitude);
            let cos_latitude = cmath::cos(latitude);
            let mut scratch = vec![DpxSample::default(); eye_width];
            let mut first = eye_width;
            let mut last: Option<usize> = None;
            for (column, entry) in scratch.iter_mut().enumerate() {
                let position = self.locate(&mapper, column, row as i32, sin_latitude, cos_latitude);
                if position.opacity > 0.0 {
                    *entry = Self::create_sample(&position);
                    first = first.min(column);
                    last = Some(column);
                }
            }

            Ok(match last {
                None => Row { start: 0, samples: Vec::new() },
                Some(last) => Row { start: first, samples: scratch[first..=last].to_vec() },
            })
        })
    }

    /// Fills `output` from `source`, on a device when `projector` is given and does the frame,
    /// else on the processor. Each call of a moving resampler takes the next source frame's rotations.
    pub fn resample(
        &mut self,
        source: &[u8],
        output: &mut [u8],
        mut projector: Option<&mut dyn Rgb16DpxProjector>,
    ) -> Result<()> {
        if source.len() != self.source_frame_bytes || output.len() != self.output_frame_bytes {
            return Err(Error::argument("The resampler needs one complete source and output frame.", ""));
        }

        if let Some(mappers) = self.moving_mappers()? {
            let projected = projector.as_mut().is_some_and(|projector| projector.try_project_moving(source, output, &mappers));
            if !projected {
                self.resample_moving(source, output, &mappers)?;
            }

            self.next_source_frame += 1;
            return Ok(());
        }

        if projector.as_mut().is_some_and(|projector| projector.try_project(source, output)) {
            return Ok(());
        }

        let eyes = self.eyes.as_ref().expect("a resampler that is not moving has a map");
        let output_width = self.output_width as usize;
        let eye_width = self.eye_width as usize;
        let shared = SharedFrame::new(output);
        parallel::for_each_row(self.output_height.max(0) as usize, None, &self.cancellation_token, |row| {
            let mut output_index = row * output_width;
            for eye in eyes {
                let map = &eye[row];
                let first = output_index + map.start;
                let end = first + map.samples.len();
                self.clear(output_index, first, &shared);
                self.clear(end, output_index + eye_width, &shared);
                for (column, sample) in map.samples.iter().enumerate() {
                    self.write_sample(source, &shared, first + column, *sample);
                }

                output_index += eye_width;
            }

            Ok(())
        })
    }

    /// The mappers of the next source frame of a moving resampler, left eye first; `None` for a fixed map.
    fn moving_mappers(&self) -> Result<Option<Vec<RemapEyeMapper>>> {
        let Some((settings, path)) = &self.moving else { return Ok(None) };
        let frame = self.next_source_frame;
        let requests = precise_remap_requests::create(
            settings,
            self.eye_width,
            self.source_width,
            self.source_height,
            Some(path.get_correction(frame)?),
            path.get_mask_correction(frame)?,
            self.theater.is_none(),
        )?;
        let mappers = requests
            .iter()
            .take((self.output_width / self.eye_width) as usize)
            .map(RemapEyeMapper::new)
            .collect::<Result<Vec<_>>>()?;
        if self.cancellation_token.is_cancellation_requested() {
            return Err(Error::OperationCanceled);
        }

        Ok(Some(mappers))
    }

    /// Not in the C#, whose developed frame is a device address its projector takes like any other:
    /// [`Self::resample`] for a packed RGB16 frame the RAW developer left on the device. False when
    /// the device did not take the frame; the caller then hands the frame to `resample` in system
    /// memory, and a moving resampler has not moved on to the next frame.
    #[cfg(feature = "gpu")]
    pub fn try_resample_resident(
        &mut self,
        source: doublefish_gpu::ResidentRgb16<'_>,
        output: &mut [u8],
        projector: &mut dyn Rgb16DpxProjector,
    ) -> Result<bool> {
        if output.len() != self.output_frame_bytes {
            return Ok(false);
        }

        let Some(mappers) = self.moving_mappers()? else { return Ok(projector.try_project_resident(source, output)) };
        let projected = projector.try_project_resident_moving(source, output, &mappers);
        if projected {
            self.next_source_frame += 1;
        }

        Ok(projected)
    }

    fn resample_moving(&self, source: &[u8], output: &mut [u8], mappers: &[RemapEyeMapper]) -> Result<()> {
        // Resolve and sample each output row directly. Changing rotations do not need a full coordinate buffer.
        let output_width = self.output_width as usize;
        let eye_width = self.eye_width as usize;
        let shared = SharedFrame::new(output);
        parallel::for_each_row(self.output_height.max(0) as usize, None, &self.cancellation_token, |row| {
            let latitude =
                angles::to_radians(output_eye_geometry::latitude_degrees(row as f64, self.output_height));
            let (sin_latitude, cos_latitude) = (cmath::sin(latitude), cmath::cos(latitude));
            let mut output_index = row * output_width;
            for mapper in mappers {
                for column in 0..eye_width {
                    let position = self.locate(mapper, column, row as i32, sin_latitude, cos_latitude);
                    self.write_sample(source, &shared, output_index + column, Self::create_sample(&position));
                }

                output_index += eye_width;
            }

            Ok(())
        })
    }

    /// The map entry of a computed position: edge coordinates in single precision.
    #[inline]
    pub fn create_sample(position: &RemapSourcePosition) -> DpxSample {
        DpxSample::new((position.x_pixel_index + 0.5) as f32, (position.y_pixel_index + 0.5) as f32, position.opacity as f32)
    }

    #[inline]
    fn write_sample(&self, source: &[u8], output: &SharedFrame<'_>, pixel: usize, sample: DpxSample) {
        let (first, second, third) = if let Some(yuv) = &self.packing {
            Self::interpolate_444(source, sample, self.source_width, self.source_height, self.source_plane_samples, yuv)
        } else if sample.opacity > 0.0 {
            // `vectorized` is `Sse41.IsSupported` in the C#; both bodies give the same words (see `interpolate`).
            Self::interpolate(
                source,
                sample.x,
                sample.y,
                sample.opacity,
                self.source_width,
                self.source_height,
                self.source_plane_samples,
                true,
            )
        } else {
            (0, 0, 0)
        };

        // SAFETY: `pixel` lies in the output row that belongs to this worker alone.
        unsafe {
            output.write_u16(pixel, first);
            output.write_u16(pixel + self.output_plane_samples, second);
            output.write_u16(pixel + 2 * self.output_plane_samples, third);
        }
    }

    fn clear(&self, start: usize, end: usize, destination: &SharedFrame<'_>) {
        for plane in 0..3 {
            let value = match &self.packing {
                Some(yuv) => {
                    if plane == 0 {
                        yuv.black_luma()
                    } else {
                        512
                    }
                }
                None => 0,
            };
            // SAFETY: the stretch lies in the output row that belongs to this worker alone.
            unsafe { destination.fill_u16(start + plane * self.output_plane_samples, end - start, value) };
        }
    }

    /// One pixel of the packed 4:4:4 road: the bicubic sample of the three planes (G, B, R) with
    /// the taps outside the picture left out, as 10-bit Y, Cb, Cr codes.
    pub fn interpolate_444(
        source: &[u8],
        sample: DpxSample,
        width: i32,
        height: i32,
        plane_samples: usize,
        packing: &Packing444,
    ) -> (u16, u16, u16) {
        // The C# tests are negated comparisons, which also take values that are not numbers.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(sample.opacity > 0.0)
            || !(sample.x >= 0.0 && sample.x <= width as f32 && sample.y >= 0.0 && sample.y <= height as f32)
        {
            return (packing.black_luma(), 512, 512);
        }

        let (x, y) = (sample.x - 0.5, sample.y - 0.5);
        let (floor_x, floor_y) = (x.floor(), y.floor());
        let horizontal = weights_444(x - floor_x);
        let vertical = weights_444(y - floor_y);
        let (first_x, first_y) = (floor_x as i32 - 1, floor_y as i32 - 1);
        let (start_x, end_x) = (first_x.max(0), width.min(first_x + 4));
        let end_y = height.min(first_y + 4);
        let mut total = 0.0_f32;
        let (mut green, mut blue, mut red) = (0.0_f64, 0.0_f64, 0.0_f64);
        // Omit out-of-image taps. The denominator is single precision while colour accumulates in double precision.
        for row in first_y.max(0)..end_y {
            let wy = vertical[(row - first_y) as usize];
            let offset = row as usize * width as usize;
            for column in start_x..end_x {
                let index = offset + column as usize;
                let weight = wy * horizontal[(column - first_x) as usize];
                total += weight;
                // `Math.FusedMultiplyAdd(sample, weight, sum)` in the C#. The product of a 16-bit
                // integer and a single-precision weight is exact in double precision (40 bits),
                // so multiplying and then adding rounds once, exactly like the fused operation.
                let weight = f64::from(weight);
                green += f64::from(read_u16(source, index)) * weight;
                blue += f64::from(read_u16(source, index + plane_samples)) * weight;
                red += f64::from(read_u16(source, index + 2 * plane_samples)) * weight;
            }
        }

        // Truncate the normalized RGB16 channels before applying the feather in normalized RGB.
        let channel = |sum: f64| float_to_u16(clamp_f32(sum as f32 / total, 0.0, 65535.0));
        packing.convert(channel(red), channel(green), channel(blue), sample.opacity)
    }

    /// One pixel of the RGB road: the bicubic sample of the three planes at a position in edge
    /// coordinates, normalised by the sum of the weights, limited to the 16-bit range, faded and
    /// truncated.
    ///
    /// `vectorized` selects, in the C#, an SSE4.1 body for stencils that lie on the frame. That
    /// body adds the same products in the same order as the scalar one (rows from the top, taps
    /// from the left), divides, limits and truncates the same way, and for such a stencil the
    /// scalar body's clamps do nothing; so both give the same words and one body stands for both.
    #[allow(clippy::too_many_arguments)]
    pub fn interpolate(
        source: &[u8],
        source_x: f32,
        source_y: f32,
        opacity: f32,
        width: i32,
        height: i32,
        plane_samples: usize,
        vectorized: bool,
    ) -> (u16, u16, u16) {
        let _ = vectorized;
        let (first_x, first_y, horizontal, vertical) = rgb24_preview_sampler::get_stencil(source_x, source_y);
        interpolate_scalar(source, width, height, plane_samples, first_x, first_y, &horizontal, &vertical, opacity)
    }
}

fn weights_444(fraction: f32) -> [f32; 4] {
    let opposite = 1.0 - fraction;
    let inner = |x: f32| fused_multiply_add_f32(x, x * (x - 2.0), 1.0);
    let outer = |x: f32| fused_multiply_add_f32(x, fused_multiply_add_f32(x, 5.0 - x, -8.0), 4.0);
    [outer(fraction + 1.0), inner(fraction), inner(opposite), outer(2.0 - fraction)]
}

#[allow(clippy::too_many_arguments)]
fn interpolate_scalar(
    source: &[u8],
    width: i32,
    height: i32,
    plane_samples: usize,
    first_x: i32,
    first_y: i32,
    horizontal: &[f32; 4],
    vertical: &[f32; 4],
    opacity: f32,
) -> (u16, u16, u16) {
    let (mut sum, mut first, mut second, mut third) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    let column = first_x.clamp(0, width - 1);
    for (y, vertical_weight) in vertical.iter().enumerate() {
        let mut index = first_y.wrapping_add(y as i32).clamp(0, height - 1) as usize * width as usize + column as usize;
        for (x, horizontal_weight) in horizontal.iter().enumerate() {
            let weight = vertical_weight * horizontal_weight;
            sum += weight;
            first += f32::from(read_u16(source, index)) * weight;
            second += f32::from(read_u16(source, index + plane_samples)) * weight;
            third += f32::from(read_u16(source, index + 2 * plane_samples)) * weight;
            // At the left edge the advance uses the original stencil index, like RGB24 playback.
            if (first_x.wrapping_add(x as i32).wrapping_add(1) as u32) < (width as u32) {
                index += 1;
            }
        }
    }

    let to_code = |channel: f32| float_to_u16(clamp_f32(channel / sum, 0.0, 65535.0) * opacity);
    (to_code(first), to_code(second), to_code(third))
}
