//! Not a port of one C# file: the device projectors of this engine, in the place of
//! `src/DoubleFish.Core/Remap/Cuda/CudaRgbFrameProjector.cs`, `CudaRgb24FrameProjector.cs` and
//! `CudaRgb16DpxProjector.cs`, as their callers see them. The kernels are those of the crate
//! `doublefish-gpu` on wgpu; this file hands them the maps, weights and matrices of the processor
//! road and says "no" (`None`, `false`) wherever the C# does, so that the caller falls back to the
//! processor in the same places.
//!
//! **One result.** Every projector here gives the words of the processor function it stands for
//! (`src/remap/tests/gpu_projector_tests.rs` and `src/ffmpeg/tests/gpu_projection_tests.rs`
//! compare them on a developed frame of a real clip):
//!
//! | Device | Processor |
//! | --- | --- |
//! | [`GpuRgbProjector::try_project`] | [`FrameResampler::resample`] |
//! | [`GpuRgbProjector::try_project_yuv`], matrix | `resample`, then `yuv_code::from_planar_rgb` |
//! | [`GpuRgbProjector::try_project_yuv`], packing | `resample`, then `yuv_code::from_planar_rgb_to_444` with the encoder's word alignment |
//! | [`GpuRgbProjector::try_project_packed_rgb24`] | `resample`, then `precise_preview::convert_planar_rgb16_to_rows8` |
//! | [`GpuDpxProjector`] | [`Rgb16DpxResampler::resample`]: RGB16, or with a packing Y'CbCr 4:4:4 in ten bits |
//!
//! **Where a frame lives.** Y'CbCr, RGB16, RGB24 and fixed-map DPX projection can bind the RAW
//! developer's packed device buffer directly. Projected frames go to the consumer in system memory,
//! or through a Vulkan buffer shared with CUDA for NVENC.
//!
//! **The map of a moving projection** ([`GpuMapBuilder`], the C# `CudaRemapMapBuilder`) is built on
//! the device for each rotation of a stabilised export: the packed map of a [`GpuRgbProjector`]
//! made with a map per frame, and the float map of a moving [`GpuDpxProjector`]
//! (`CudaRgb16DpxProjector.TryCreateMoving`). The kernel names the pixels it cannot decide and the
//! processor computes those, so the map is the processor's map, entry for entry.
//!
//! **Not on the device** (the kernel is not in `doublefish-gpu`, so the processor does the work):
//! the device LUT (`CudaCubeLut`).

use std::sync::Arc;

use doublefish_gpu::{DpxProjector, MapBuilder, MapSample, RgbProjector, MAP_PARAMETERS_PER_EYE};
use rayon::prelude::*;

use super::frame_resampler::FrameResampler;
use super::output_eye_geometry;
use super::remap_eye_mapper::RemapEyeMapper;
use super::remap_eye_request::RemapEyeRequest;
use super::remap_map_builder;
use super::remap_plan::RemapPlan;
use super::remap_sample::RemapSample;
use super::rgb16_dpx_resampler::{DpxSample, Rgb16DpxProjector, Rgb16DpxResampler};
use super::yuv_code::{self, Packing444};
use crate::color::eye_match::EyeMatch;
use crate::gpu::{self, GpuUse};
use crate::projection::view_direction::angles;
use crate::support::cmath;
use crate::CancellationToken;

// `RemapSample` and `DpxSample` are handed to the kernels as they lie in memory.
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<RemapSample>() == size_of::<MapSample>() && align_of::<RemapSample>() == align_of::<MapSample>());
    assert!(offset_of!(RemapSample, source_column) == offset_of!(MapSample, column));
    assert!(offset_of!(RemapSample, source_row) == offset_of!(MapSample, row));
    assert!(offset_of!(RemapSample, phase_x) == offset_of!(MapSample, phase_x));
    assert!(offset_of!(RemapSample, phase_y) == offset_of!(MapSample, phase_y));
    assert!(offset_of!(RemapSample, opacity_of_65535) == offset_of!(MapSample, opacity));
    assert!(
        size_of::<DpxSample>() == size_of::<doublefish_gpu::DpxSample>()
            && align_of::<DpxSample>() == align_of::<doublefish_gpu::DpxSample>()
    );
    assert!(offset_of!(DpxSample, x) == offset_of!(doublefish_gpu::DpxSample, x));
    assert!(offset_of!(DpxSample, y) == offset_of!(doublefish_gpu::DpxSample, y));
    assert!(offset_of!(DpxSample, opacity) == offset_of!(doublefish_gpu::DpxSample, opacity));
};

fn as_map_samples(map: &[RemapSample]) -> &[MapSample] {
    // SAFETY: both types are `repr(C)` with the same fields of the same types at the same offsets,
    // the same size and alignment (asserted above) and no padding.
    unsafe { std::slice::from_raw_parts(map.as_ptr().cast::<MapSample>(), map.len()) }
}

fn as_device_dpx_samples(map: &[DpxSample]) -> &[doublefish_gpu::DpxSample] {
    // SAFETY: both types are `repr(C)` with three `f32` at the same offsets (asserted above).
    unsafe { std::slice::from_raw_parts(map.as_ptr().cast::<doublefish_gpu::DpxSample>(), map.len()) }
}

/// The C# `CudaRemapMapBuilder`: builds the remap map of one output frame in device memory, the map
/// `remap_map_builder` builds on the processor, for a projection that changes from frame to frame.
///
/// **Same samples as the processor.** The kernel (`build_map.wgsl` of doublefish-gpu) follows the
/// processor's formulas with about 48 bits where the processor has 53, and names every pixel whose
/// result lies within a small margin of a rounding step or a comparison; those few pixels are
/// computed here by [`RemapEyeMapper::locate_direction`] and written over the kernel's. A frame
/// with more such pixels than the list holds is refused.
///
/// **The first map is checked** (not in the C#, whose kernel runs on one vendor's devices): eight
/// rows of it are read back and compared with the processor's. A device whose arithmetic does not
/// keep the kernel's exact sums (none is known) fails that check, and the builder then refuses
/// every map, so its caller takes the processor road.
pub struct GpuMapBuilder {
    builder: MapBuilder<'static>,
    size: i32,
    eye_count: usize,
    full_precision: bool,
    sin_longitude: Vec<f64>,
    cos_longitude: Vec<f64>,
    sin_latitude: Vec<f64>,
    cos_latitude: Vec<f64>,
    eye_parameters: Vec<f64>,
    last_flagged_pixel_count: usize,
    checked: bool,
    usable: bool,
}

/// Rows of the first map that [`GpuMapBuilder`] compares with the processor.
const CHECKED_ROWS: usize = 8;

impl GpuMapBuilder {
    /// The same angles, in the same way, as `remap_map_builder`: the sines and cosines are the
    /// processor's. Four tables of `size` values, as the kernel reads them.
    fn tables(size: i32) -> Vec<f64> {
        let count = size.max(0) as usize;
        let mut all = vec![0.0; 4 * count];
        for index in 0..count {
            let longitude = angles::to_radians(output_eye_geometry::longitude_degrees(index as f64, size));
            let latitude = angles::to_radians(output_eye_geometry::latitude_degrees(index as f64, size));
            all[index] = cmath::sin(longitude);
            all[count + index] = cmath::cos(longitude);
            all[2 * count + index] = cmath::sin(latitude);
            all[3 * count + index] = cmath::cos(latitude);
        }

        all
    }

    fn wrap(builder: MapBuilder<'static>, size: i32, eye_count: usize, full_precision: bool, tables: Vec<f64>) -> GpuMapBuilder {
        let count = size as usize;
        GpuMapBuilder {
            builder,
            size,
            eye_count,
            full_precision,
            sin_longitude: tables[..count].to_vec(),
            cos_longitude: tables[count..2 * count].to_vec(),
            sin_latitude: tables[2 * count..3 * count].to_vec(),
            cos_latitude: tables[3 * count..].to_vec(),
            eye_parameters: vec![0.0; eye_count * MAP_PARAMETERS_PER_EYE],
            last_flagged_pixel_count: 0,
            checked: false,
            usable: true,
        }
    }

    /// `TryCreate(size, eyeCount, fullPrecision)` with a map of its own, which [`Self::try_download`]
    /// reads: maps of `eye_count` eyes of `size` x `size` pixels, packed ([`RemapSample`]) or with
    /// `full_precision` in float coordinates ([`DpxSample`]). `None` without a usable device.
    pub fn try_create(size: i32, eye_count: usize, full_precision: bool) -> Option<GpuMapBuilder> {
        let context = gpu::context()?;
        let tables = Self::tables(size);
        let builder = MapBuilder::new(context, usize::try_from(size).ok()?, eye_count, &tables, full_precision).ok()?;
        Some(Self::wrap(builder, size, eye_count, full_precision, tables))
    }

    fn try_create_for(projector: &RgbProjector<'static>, size: i32, eye_count: usize) -> Option<GpuMapBuilder> {
        let tables = Self::tables(size);
        let builder = MapBuilder::for_projector(projector, usize::try_from(size).ok()?, eye_count, &tables).ok()?;
        Some(Self::wrap(builder, size, eye_count, false, tables))
    }

    fn try_create_for_dpx(projector: &DpxProjector<'static>, size: i32, eye_count: usize) -> Option<GpuMapBuilder> {
        let tables = Self::tables(size);
        let builder = MapBuilder::for_dpx_projector(projector, usize::try_from(size).ok()?, eye_count, &tables).ok()?;
        Some(Self::wrap(builder, size, eye_count, true, tables))
    }

    /// A builder that writes the raster map of the RAW viewing projector: two eyes of `size` x `size` pixels.
    pub(crate) fn try_create_for_preview(projector: &doublefish_gpu::PreviewProjector<'static>, size: i32) -> Option<GpuMapBuilder> {
        let tables = Self::tables(size);
        let builder = MapBuilder::for_preview_projector(projector, usize::try_from(size).ok()?, 2, &tables).ok()?;
        Some(Self::wrap(builder, size, 2, true, tables))
    }

    /// Pixels of the last built map that the processor computed itself.
    pub fn last_flagged_pixel_count(&self) -> usize {
        self.last_flagged_pixel_count
    }

    /// The processor's entry for one pixel, in the bytes of the map.
    fn processor_sample(&self, mappers: &[RemapEyeMapper], pixel: usize, sample: &mut [u8]) -> bool {
        let size = self.size as usize;
        let row_length = size * self.eye_count;
        let row = pixel / row_length;
        let eye = (pixel - row * row_length) / size;
        let column = pixel - row * row_length - eye * size;
        let position = mappers[eye].locate_direction(
            self.sin_longitude[column],
            self.cos_longitude[column],
            self.sin_latitude[row],
            self.cos_latitude[row],
        );
        if self.full_precision {
            let entry = if position.opacity > 0.0 { Rgb16DpxResampler::create_sample(&position) } else { DpxSample::default() };
            sample.copy_from_slice(DpxSample::as_bytes(std::slice::from_ref(&entry)));
        } else {
            let entry = if position.opacity > 0.0 {
                match RemapSample::pack(&position) {
                    Ok(entry) => entry,
                    Err(_) => return false,
                }
            } else {
                RemapSample::default()
            };
            sample.copy_from_slice(RemapSample::as_bytes(std::slice::from_ref(&entry)));
        }

        true
    }

    fn processor_samples(&self, mappers: &[RemapEyeMapper], pixels: &[u32], cancellation_token: &CancellationToken) -> Option<Vec<u8>> {
        let sample_bytes = self.builder.sample_bytes();
        let mut samples = vec![0_u8; pixels.len() * sample_bytes];
        // Each pixel is independent of the others, so the result does not depend on the threads.
        let complete = samples.par_chunks_mut(1024 * sample_bytes).zip(pixels.par_chunks(1024)).all(|(samples, pixels)| {
            !cancellation_token.is_cancellation_requested()
                && samples
                    .chunks_exact_mut(sample_bytes)
                    .zip(pixels)
                    .all(|(sample, &pixel)| self.processor_sample(mappers, pixel as usize, sample))
        });
        complete.then_some(samples)
    }

    /// `TryBuild`: writes the map of these eyes (left to right in the output frame) to the map this
    /// builder was made for. False when the device failed, the token was cancelled, a position
    /// cannot be packed, or the frame has too many pixels the kernel cannot decide; the map's
    /// content is then undefined.
    pub fn try_build(&mut self, mappers: &[RemapEyeMapper], cancellation_token: &CancellationToken) -> bool {
        if !self.usable || mappers.len() != self.eye_count || cancellation_token.is_cancellation_requested() {
            return false;
        }

        let mut parameters = std::mem::take(&mut self.eye_parameters);
        let written = mappers.iter().zip(parameters.chunks_exact_mut(MAP_PARAMETERS_PER_EYE)).all(|(mapper, block)| {
            mapper.output_eye_size_pixels() == self.size && mapper.write_device_parameters(block).is_ok()
        });
        let flagged = if written { self.builder.build(&parameters).ok().map(<[u32]>::to_vec) } else { None };
        self.eye_parameters = parameters;
        let Some(flagged) = flagged else { return false };

        self.last_flagged_pixel_count = flagged.len();
        let Some(samples) = self.processor_samples(mappers, &flagged, cancellation_token) else { return false };
        if self.builder.patch(&samples).is_err() {
            return false;
        }

        if !self.checked {
            self.usable = self.first_map_is_the_processors(mappers, cancellation_token);
            self.checked = self.usable || !cancellation_token.is_cancellation_requested();
        }

        self.usable
    }

    fn first_map_is_the_processors(&self, mappers: &[RemapEyeMapper], cancellation_token: &CancellationToken) -> bool {
        let size = self.size as usize;
        let row_length = size * self.eye_count;
        let sample_bytes = self.builder.sample_bytes();
        let mut device = vec![0_u8; row_length * sample_bytes];
        for index in 0..CHECKED_ROWS.min(size) {
            let row = (2 * index + 1) * size / (2 * CHECKED_ROWS.min(size));
            let pixels: Vec<u32> = (row * row_length..(row + 1) * row_length).map(|pixel| pixel as u32).collect();
            let Some(processor) = self.processor_samples(mappers, &pixels, cancellation_token) else { return false };
            if self.builder.read_map(row * row_length, &mut device).is_err()
                || !processor.chunks_exact(sample_bytes).zip(device.chunks_exact(sample_bytes)).all(|(expected, actual)| {
                    expected == actual || (self.is_transparent(expected) && self.is_transparent(actual))
                })
            {
                return false;
            }
        }

        true
    }

    /// A sample without opacity is black wherever it points.
    fn is_transparent(&self, sample: &[u8]) -> bool {
        if self.full_precision {
            let opacity = f32::from_le_bytes([sample[8], sample[9], sample[10], sample[11]]);
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            !(opacity > 0.0)
        } else {
            sample[6] == 0 && sample[7] == 0
        }
    }

    /// Downloads the packed map; false for a float map, another size or a failed device.
    pub fn try_download(&self, destination: &mut [RemapSample]) -> bool {
        // SAFETY: `RemapSample` is `repr(C)`, 8 bytes without padding, and every bit pattern is valid.
        let bytes = unsafe { std::slice::from_raw_parts_mut(destination.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(destination)) };
        !self.full_precision && self.builder.read_map(0, bytes).is_ok()
    }

    /// Downloads the float map; false for a packed map, another size or a failed device.
    pub fn try_download_dpx(&self, destination: &mut [DpxSample]) -> bool {
        // SAFETY: `DpxSample` is `repr(C)` with three `f32` and no padding; every bit pattern is valid.
        let bytes = unsafe { std::slice::from_raw_parts_mut(destination.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(destination)) };
        self.full_precision && self.builder.read_map(0, bytes).is_ok()
    }

    /// For the test that measures the device's error: per pixel the unrounded x and y (pixel
    /// indices), opacity and field angle in degrees. Eyes of at most 1024 pixels a side.
    #[cfg(test)]
    pub(crate) fn probe(&mut self, mappers: &[RemapEyeMapper]) -> Option<Vec<[f64; 4]>> {
        let mut parameters = vec![0.0; self.eye_count * MAP_PARAMETERS_PER_EYE];
        for (mapper, block) in mappers.iter().zip(parameters.chunks_exact_mut(MAP_PARAMETERS_PER_EYE)) {
            mapper.write_device_parameters(block).ok()?;
        }

        let values = self.builder.probe(&parameters).ok()?;
        let pair = |values: &[f32]| f64::from(values[0]) + f64::from(values[1]);
        Some(values.chunks_exact(8).map(|pixel| [pair(&pixel[0..2]), pair(&pixel[2..4]), pair(&pixel[4..6]), pair(&pixel[6..8])]).collect())
    }
}

/// The C# `CudaRgbFrameProjector` and `CudaRgb24FrameProjector`: the work of a [`FrameResampler`]
/// on the device, with the same map and the same weights. Made by
/// [`FrameResampler::try_create_gpu_projector`] and [`FrameResampler::try_create_gpu_rgb24_projector`].
///
/// Every `try_` method answers false when the device did not do the frame; the caller then takes
/// the processor road for it. As in the C#, a projector whose device failed once stays unusable.
pub struct GpuRgbProjector {
    projector: RgbProjector<'static>,
    source_frame_bytes: usize,
    output_frame_bytes: usize,
    output_plane_samples: usize,
    source_width_pixels: i32,
    source_height_pixels: i32,
    output_width_pixels: usize,
    eye_size_pixels: i32,
    eye_count: usize,
    packing: Option<doublefish_gpu::Packing444>,

    // `mapBuilder is not null` and `mapReady` of the C#.
    map_per_frame: bool,
    map_ready: bool,
    usable: bool,

    // `mapBuilder` of the C#: the device builder of a projector with a map per frame.
    map_builder: Option<GpuMapBuilder>,

    // The map of a frame the device builder refused: built here and uploaded.
    frame_map: Vec<RemapSample>,
    cancellation_token: CancellationToken,
    gpu_use: Option<Arc<GpuUse>>,
    projected_frames: i64,
    device_built_maps: i64,
}

impl FrameResampler {
    /// The C# `TryCreateCudaProjector(cancellationToken, mapPerFrame, yuvMatrix, packing)`: a device
    /// projector for this resampler's maps, or `None` when the frames stay on the processor: no
    /// device for an operation of this thread ([`gpu::context`]), planes that are not three with
    /// black at 0, eyes that are not square, or a device that cannot hold the frames.
    ///
    /// - `map_per_frame`: the maps of this resampler are not used (only their sizes); the projector
    ///   projects nothing until [`GpuRgbProjector::try_build_map`] has built one.
    /// - `yuv_matrix`: the matrix of [`GpuRgbProjector::try_project_yuv`] (`yuv_code::get_matrix`);
    ///   `None` for full-range BT.709.
    /// - `packing`: with it `try_project_yuv` uses the verified single-precision packing in place of
    ///   the matrix.
    pub fn try_create_gpu_projector(
        &self,
        map_per_frame: bool,
        yuv_matrix: Option<&[i64; 12]>,
        packing: Option<Packing444>,
    ) -> Option<GpuRgbProjector> {
        if !self.can_project_rgb_on_gpu() {
            return None;
        }

        GpuRgbProjector::try_create(self, map_per_frame, yuv_matrix, packing)
    }

    /// The C# `TryCreateCudaRgb24Projector`: a device projector for
    /// [`GpuRgbProjector::try_project_packed_rgb24`]; the eyes need not be square.
    pub fn try_create_gpu_rgb24_projector(&self) -> Option<GpuRgbProjector> {
        self.try_create_static_gpu_projector(None, None)
    }

    /// The uploaded dense map defines the entire output raster, including rectangular Theater crops.
    pub(crate) fn try_create_static_gpu_projector(&self, matrix: Option<&[i64; 12]>, packing: Option<Packing444>) -> Option<GpuRgbProjector> {
        if !self.can_project_rgb24_on_gpu() {
            return None;
        }

        GpuRgbProjector::try_create(self, false, matrix, packing)
    }
}

impl GpuRgbProjector {
    /// The projections to Y'CbCr match the right eye to the left; those to RGB leave it to the caller.
    pub(crate) fn set_eye_match(&mut self, eye_match: EyeMatch) {
        self.projector.set_eye_match(eye_match.gains(), self.output_width_pixels);
    }

    pub(crate) fn set_yuv444_left_aligned(&mut self, left_aligned: bool) {
        self.projector.set_yuv444_left_aligned(left_aligned);
    }

    fn try_create(
        resampler: &FrameResampler,
        map_per_frame: bool,
        yuv_matrix: Option<&[i64; 12]>,
        packing: Option<Packing444>,
    ) -> Option<GpuRgbProjector> {
        let context = gpu::context()?;
        let eye_count = resampler.eye_plans().len();
        let eye_size_pixels = resampler.eye_plans().first()?.output_eye_size_pixels();
        let output_plane_samples = resampler.output_frame_bytes() / 6;

        // Without its own map the projector starts with an empty one, which it never samples
        // (`map_ready` is false until a map was built).
        let (width, height) =
            (usize::try_from(resampler.source_width_pixels()).ok()?, usize::try_from(resampler.source_height_pixels()).ok()?);
        let (source_words, weights) = (resampler.source_frame_bytes() / 2, resampler.kernel().phase_weights());
        let matrix = yuv_matrix.unwrap_or(yuv_code::bt709_full_range_10());
        let projector = if map_per_frame {
            RgbProjector::without_map(context, width, height, source_words, output_plane_samples, weights, matrix)
        } else {
            RgbProjector::new(context, width, height, source_words, as_map_samples(&resampler.dense_map()), weights, matrix)
        }
        .ok()?;

        // The C# makes no projector without its map builder; here the processor's map stands in
        // for a builder that cannot be made (`try_build_map`).
        let map_builder = if map_per_frame { GpuMapBuilder::try_create_for(&projector, eye_size_pixels, eye_count) } else { None };

        Some(GpuRgbProjector {
            projector,
            source_frame_bytes: resampler.source_frame_bytes(),
            output_frame_bytes: resampler.output_frame_bytes(),
            output_plane_samples,
            source_width_pixels: resampler.source_width_pixels(),
            source_height_pixels: resampler.source_height_pixels(),
            output_width_pixels: usize::try_from(resampler.output_width_pixels()).ok()?,
            eye_size_pixels,
            eye_count,
            packing: packing.map(|packing| doublefish_gpu::Packing444 {
                matrix_coefficients: packing.matrix_coefficients() as u32,
                full_range: packing.full_range(),
            }),
            map_per_frame,
            map_ready: !map_per_frame,
            usable: true,
            map_builder,
            frame_map: Vec::new(),
            cancellation_token: CancellationToken::none(),
            gpu_use: None,
            projected_frames: 0,
            device_built_maps: 0,
        })
    }

    /// Maps of [`Self::try_build_map`] that the device built (the others were built on the
    /// processor and uploaded).
    pub fn device_built_maps(&self) -> i64 {
        self.device_built_maps
    }

    /// `LastMapFlaggedPixelCount`: pixels of the last device-built map that the processor computed itself.
    pub fn last_map_flagged_pixel_count(&self) -> usize {
        self.map_builder.as_ref().map_or(0, GpuMapBuilder::last_flagged_pixel_count)
    }

    /// `TryDownloadMap`: the map in use, for a projector whose maps the device builds.
    pub fn try_download_map(&self, destination: &mut [RemapSample]) -> bool {
        self.usable && self.map_ready && self.map_builder.as_ref().is_some_and(|builder| builder.try_download(destination))
    }

    /// Counts every frame this projector projects in `gpu_use` too (the report of an export).
    pub fn count_in(mut self, gpu_use: Arc<GpuUse>) -> GpuRgbProjector {
        self.gpu_use = Some(gpu_use);
        self
    }

    /// The token that ends a map build ([`Self::try_build_map`]) early.
    pub fn with_cancellation(mut self, cancellation_token: &CancellationToken) -> GpuRgbProjector {
        self.cancellation_token = cancellation_token.clone();
        self
    }

    /// Frames this projector projected.
    pub fn projected_frames(&self) -> i64 {
        self.projected_frames
    }

    fn count_frame(&mut self) {
        self.projected_frames += 1;
        if let Some(gpu_use) = &self.gpu_use {
            gpu_use.count_projected();
        }
    }

    /// Projects the RAW developer's RGB16 storage buffer into planar G, B, R.
    pub(crate) fn try_project_resident(&mut self, source: doublefish_gpu::ResidentRgb16<'_>, output: &mut [u8]) -> bool {
        if !self.usable || !self.map_ready || output.len() != self.output_frame_bytes { return false; }
        self.usable = gpu::fill_words(output, |words| self.projector.project_resident(source, words)).is_ok();
        if self.usable { self.count_frame(); }
        self.usable
    }

    /// `TryBuildMap`, for a projector created with a map per frame: replaces the map by the one of
    /// these eyes, left to right. After false nothing is projected until a later call succeeds. A
    /// projector with a fixed map answers false and keeps its map.
    ///
    /// As the C#, the map is built in device memory from the mappers ([`GpuMapBuilder`]). Not in
    /// the C#: when the device builder refuses the frame (or could not be made), the map is built
    /// on the processor by the function the processor road uses (`remap_map_builder::build`, from
    /// `requests`) and uploaded, so the sampling stays on the device. Both give the same map.
    pub fn try_build_map(&mut self, requests: &[RemapEyeRequest], mappers: &[RemapEyeMapper]) -> bool {
        if !self.map_per_frame {
            return false;
        }

        self.map_ready = false;
        if !self.usable || requests.len() != self.eye_count {
            return false;
        }

        if let Some(builder) = &mut self.map_builder {
            if builder.try_build(mappers, &self.cancellation_token) {
                self.map_ready = true;
                self.device_built_maps += 1;
                return true;
            }
        }

        self.frame_map.clear();
        self.frame_map.resize(self.output_plane_samples, RemapSample::default());
        let mut previous: Option<RemapPlan> = None;
        for (eye, request) in requests.iter().enumerate() {
            // The same request again (a single-fisheye clip shows one view twice) is the same map.
            let plan = match previous.take() {
                Some(plan) if eye > 0 && requests[eye - 1] == *request => plan,
                _ => match remap_map_builder::build(request, 0, &self.cancellation_token) {
                    Ok(plan) => plan,

                    // A refused request or a cancelled build: the processor road says why.
                    Err(_) => return false,
                },
            };
            if plan.output_eye_size_pixels() != self.eye_size_pixels
                || plan.output_eye_height_pixels() != self.eye_size_pixels
                || plan.source_width_pixels() != self.source_width_pixels
                || plan.source_height_pixels() != self.source_height_pixels
            {
                return false;
            }

            plan.write_dense_rows(&mut self.frame_map, self.output_width_pixels, eye * self.eye_size_pixels as usize);
            previous = Some(plan);
        }

        self.map_ready = self.projector.set_map(as_map_samples(&self.frame_map)).is_ok();
        self.map_ready
    }

    /// Replaces the map by this one: one entry per output pixel, row by row, the eyes side by side
    /// (the layout of [`FrameResampler::dense_map`]).
    pub fn try_set_map(&mut self, map: &[RemapSample]) -> bool {
        if !self.usable || map.len() != self.output_plane_samples {
            return false;
        }

        self.map_ready = self.projector.set_map(as_map_samples(map)).is_ok();
        self.map_ready
    }

    /// `TryProject`: three planes of 16-bit samples to the three planes of the output frame, in the
    /// same plane order (kernel `project`). The words of [`FrameResampler::resample`].
    pub fn try_project(&mut self, input: &[u8], output: &mut [u8]) -> bool {
        if !self.usable || !self.map_ready || input.len() != self.source_frame_bytes || output.len() != self.output_frame_bytes {
            return false;
        }

        let source = gpu::words(input);
        let projector = &mut self.projector;
        self.usable = gpu::fill_words(output, |words| projector.project(&source, words)).is_ok();
        if self.usable {
            self.count_frame();
        }

        self.usable
    }

    /// `TryProjectYuv`: a frame of G, B, R planes, or with `packed` of one R, G, B triple per pixel,
    /// to Y'CbCr 4:4:4 planes (kernel `project_yuv`) by the selected matrix or packing.
    /// Native encoder words use high-aligned 10-bit codes. FFmpeg yuv444p10 uses low-aligned
    /// packing. This method returns those planes in `output`.
    pub fn try_project_yuv(&mut self, input: &[u8], packed: bool, output: &mut [u8]) -> bool {
        if !self.usable || !self.map_ready || input.len() != self.source_frame_bytes || output.len() != self.output_frame_bytes {
            return false;
        }

        let source = gpu::words(input);
        let (projector, packing) = (&mut self.projector, self.packing);
        self.usable = gpu::fill_words(output, |words| projector.project_yuv(&source, packed, packing, words)).is_ok();
        if self.usable {
            self.count_frame();
        }

        self.usable
    }

    #[cfg(windows)]
    pub(crate) fn project_shared_yuv(&mut self, input: gpu::ProjectionInput<'_>, surface: &mut doublefish_gpu::SharedBuffer) -> gpu::YuvProjection {
        if !self.usable || !self.map_ready {
            return gpu::YuvProjection::Unavailable;
        }
        let ready = match input {
            gpu::ProjectionInput::Planar(frame) => {
                self.projector.project_yuv_to_shared(&gpu::words(frame), self.packing, surface)
            }
            gpu::ProjectionInput::Resident(frame) => self.projector.project_resident_yuv_to_shared(frame, self.packing, surface),
        };
        if ready.is_ok() {
            self.count_frame();
        }
        gpu::YuvProjection::Shared(ready)
    }

    pub(crate) fn try_project_resident_yuv(&mut self, source: doublefish_gpu::ResidentRgb16<'_>, output: &mut [u8]) -> bool {
        if !self.usable || !self.map_ready || output.len() != self.output_frame_bytes {
            return false;
        }
        let (projector, packing) = (&mut self.projector, self.packing);
        self.usable = gpu::fill_words(output, |words| projector.project_resident_yuv(source, packing, words)).is_ok();
        if self.usable {
            self.count_frame();
        }
        self.usable
    }

    /// `CudaRgb24FrameProjector.TryProject`: a frame of one 16-bit R, G, B triple per source pixel
    /// to rows of 8-bit R, G, B, three bytes per output pixel (kernel `project_packed_rgb24`).
    pub fn try_project_packed_rgb24(&mut self, input: &[u8], output: &mut [u8]) -> bool {
        if !self.usable || !self.map_ready || input.len() != self.source_frame_bytes || output.len() != 3 * self.output_plane_samples {
            return false;
        }

        let source = gpu::words(input);
        self.usable = self.projector.project_packed_rgb24(&source, output).is_ok();
        if self.usable {
            self.count_frame();
        }

        self.usable
    }

    pub(crate) fn try_project_resident_rgb24(&mut self, input: gpu::ProjectionInput<'_>, output: &mut [u8]) -> bool {
        let gpu::ProjectionInput::Resident(input) = input else { return false };
        if !self.usable || !self.map_ready || output.len() != 3 * self.output_plane_samples {
            return false;
        }
        self.usable = self.projector.project_resident_rgb24(input, output).is_ok();
        if self.usable {
            self.count_frame();
        }
        self.usable
    }
}

/// The C# `CudaRgb16DpxProjector` with its kernels `projectDpxRgb16` and (for a resampler with a
/// packing) `projectYuv444p10`: the work of [`Rgb16DpxResampler::resample`], for a fixed map or
/// (`TryCreateMoving`) for rotations that change from frame to frame, whose map a
/// [`GpuMapBuilder`] builds on the device.
/// Made by [`Rgb16DpxResampler::try_create_gpu_projector`].
pub struct GpuDpxProjector {
    projector: DpxProjector<'static>,
    // `mapBuilder` of the C#: present for a moving projector, which has no map of its own.
    map_builder: Option<GpuMapBuilder>,
    cancellation_token: CancellationToken,
    source_frame_bytes: usize,
    output_frame_bytes: usize,
    usable: bool,
    gpu_use: Option<Arc<GpuUse>>,
    projected_frames: i64,
}

impl Rgb16DpxResampler {
    /// The C# `TryCreateCudaProjector`: a device projector for this resampler, with its fixed map
    /// or (`TryCreateMoving`) with a map built on the device for each frame's rotations; with a
    /// `packing` its kernel is `projectYuv444p10`, else `projectDpxRgb16`. `None` when the frames
    /// stay on the processor: no device for an operation of this thread ([`gpu::context`]), a
    /// moving Theater picture, or a device that cannot hold the frames.
    pub fn try_create_gpu_projector(&self) -> Option<GpuDpxProjector> {
        if self.is_moving() && self.has_theater() {
            return None;
        }

        let context = gpu::context()?;
        let (width, height) = (usize::try_from(self.source_width_pixels()).ok()?, usize::try_from(self.source_height_pixels()).ok()?);
        let (projector, map_builder) = if self.is_moving() {
            let eye_size = self.eye_width_pixels();
            let eye_count = usize::try_from(self.output_width_pixels() / eye_size).ok()?;
            let pixels = usize::try_from(eye_size).ok()?.checked_mul(usize::try_from(eye_size).ok()?)?.checked_mul(eye_count)?;
            if pixels * 6 != self.output_frame_bytes() {
                return None;
            }

            let projector = DpxProjector::without_map(context, width, height, pixels).ok()?;
            let builder = GpuMapBuilder::try_create_for_dpx(&projector, eye_size, eye_count)?;
            (projector, Some(builder))
        } else {
            (DpxProjector::new(context, width, height, as_device_dpx_samples(&self.dense_map()?)).ok()?, None)
        };
        let projector = match self.packing() {
            Some(packing) => projector.with_packing(doublefish_gpu::Packing444 {
                matrix_coefficients: packing.matrix_coefficients() as u32,
                full_range: packing.full_range(),
            }),
            None => projector,
        };
        Some(GpuDpxProjector {
            projector,
            map_builder,
            cancellation_token: self.cancellation_token().clone(),
            source_frame_bytes: self.source_frame_bytes(),
            output_frame_bytes: self.output_frame_bytes(),
            usable: true,
            gpu_use: None,
            projected_frames: 0,
        })
    }
}

impl GpuDpxProjector {
    fn count_frame(&mut self) {
        self.projected_frames += 1;
        if let Some(gpu_use) = &self.gpu_use { gpu_use.count_projected(); }
    }
    /// Counts every frame this projector projects in `gpu_use` too (the report of an export).
    pub fn count_in(mut self, gpu_use: Arc<GpuUse>) -> GpuDpxProjector {
        self.gpu_use = Some(gpu_use);
        self
    }

    /// Frames this projector projected.
    pub fn projected_frames(&self) -> i64 {
        self.projected_frames
    }
}

impl Rgb16DpxProjector for GpuDpxProjector {
    fn try_project_resident(&mut self, source: doublefish_gpu::ResidentRgb16<'_>, output: &mut [u8]) -> bool {
        // A moving projector has no map until the frame's mappers are given (`try_project_moving`).
        if !self.usable || self.map_builder.is_some() || output.len() != self.output_frame_bytes { return false; }
        self.usable = gpu::fill_words(output, |words| self.projector.project_resident(source, words)).is_ok();
        if self.usable { self.count_frame(); }
        self.usable
    }
    fn try_project_resident_moving(
        &mut self,
        source: doublefish_gpu::ResidentRgb16<'_>,
        output: &mut [u8],
        mappers: &[RemapEyeMapper],
    ) -> bool {
        if !self.usable || output.len() != self.output_frame_bytes {
            return false;
        }

        let Some(builder) = &mut self.map_builder else { return false };
        if !builder.try_build(mappers, &self.cancellation_token) {
            return false;
        }

        self.usable = gpu::fill_words(output, |words| self.projector.project_resident(source, words)).is_ok();
        if self.usable { self.count_frame(); }
        self.usable
    }
    fn try_project(&mut self, source: &[u8], output: &mut [u8]) -> bool {
        // `mapBuilder is not null && mappers is null` of the C#.
        if self.map_builder.is_some() {
            return false;
        }

        self.project(source, output)
    }

    /// `TryProject(source, output, mappers)`: builds the map of this frame's mappers on the device,
    /// then projects through it. False (and the projector stays usable) when the map could not be
    /// built; false for a projector with a fixed map.
    fn try_project_moving(&mut self, source: &[u8], output: &mut [u8], mappers: &[RemapEyeMapper]) -> bool {
        if !self.usable || source.len() != self.source_frame_bytes || output.len() != self.output_frame_bytes {
            return false;
        }

        let Some(builder) = &mut self.map_builder else { return false };
        builder.try_build(mappers, &self.cancellation_token) && self.project(source, output)
    }
}

impl GpuDpxProjector {
    /// `LastFlaggedPixelCount` of the map builder: pixels of the last moving map that the processor computed itself.
    pub fn last_map_flagged_pixel_count(&self) -> usize {
        self.map_builder.as_ref().map_or(0, GpuMapBuilder::last_flagged_pixel_count)
    }

    fn project(&mut self, source: &[u8], output: &mut [u8]) -> bool {
        if !self.usable || source.len() != self.source_frame_bytes || output.len() != self.output_frame_bytes {
            return false;
        }

        let source = gpu::words(source);
        let projector = &mut self.projector;
        self.usable = gpu::fill_words(output, |words| projector.project(&source, words)).is_ok();
        if self.usable { self.count_frame(); }

        self.usable
    }
}
