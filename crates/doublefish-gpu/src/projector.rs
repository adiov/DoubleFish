//! Port of src/DoubleFish.Core/Remap/Cuda/CudaRgbFrameProjector.cs, CudaRgb24FrameProjector.cs and
//! CudaRgb16DpxProjector.cs (its RGB16 kernel) on wgpu.

use crate::device::{self, Grid, Kernel, STORAGE};
use crate::reference::{DpxSample, MapSample, Packing444};
use crate::{GpuContext, GpuError, ResidentRgb16};

#[path = "preview_projector.rs"]
mod preview;
pub use preview::{PreviewMap, PreviewProjector};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    width: u32,
    height: u32,
    in_plane: u32,
    out_plane: u32,
    out_elements: u32,
    row_stride: u32,
    packed: u32,
    packing_matrix: u32,
    packing_full_range: u32,
    inv_65535: f32,
    zero: u32,
    packing_shift: u32,
    eye_gains: [f32; 3],
    eye_match_width: u32,
}

/// Resamples a frame through a remap map with the bicubic phase weights of the processor path, to RGB16
/// planes ([`RgbProjector::project`]), to Y'CbCr 4:4:4 10-bit planes ([`RgbProjector::project_yuv`]) or
/// to packed RGB24 ([`RgbProjector::project_packed_rgb24`]).
pub struct RgbProjector<'a> {
    context: &'a GpuContext,
    project: Kernel,
    project_yuv: Kernel,
    project_packed_rgb24: Kernel,
    params: wgpu::Buffer,
    source: wgpu::Buffer,
    map: wgpu::Buffer,
    weights: wgpu::Buffer,
    matrix: wgpu::Buffer,
    resident_yuv: Option<(wgpu::Buffer, Kernel)>,
    resident_rgb: Option<(wgpu::Buffer, Kernel)>,
    resident_rgb24: Option<(wgpu::Buffer, Kernel)>,
    packing_shift: u32,
    eye_gains: [f32; 3],
    eye_match_width: u32,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    width: u32,
    height: u32,
    source_words: usize,
    out_plane: usize,
    grid: Grid,
}

impl<'a> RgbProjector<'a> {
    /// FFmpeg consumes low-aligned yuv444p10 words. The native encoder consumes high-aligned words.
    pub fn set_yuv444_left_aligned(&mut self, left_aligned: bool) {
        self.packing_shift = if left_aligned { 6 } else { 0 };
    }

    /// Multiplies the right half of every output row by these R, G, B gains (rounded to nearest, limited to
    /// 16 bits) before the conversion to Y'CbCr. The projections to RGB leave the gains to their caller.
    pub fn set_eye_match(&mut self, gains: [f32; 3], output_width: usize) {
        self.eye_gains = gains;
        self.eye_match_width = output_width as u32;
    }

    /// `source_words` is the number of 16-bit words of a source frame (three planes, or packed triples).
    /// `map` holds one sample per output pixel, row by row, the eyes side by side. `weights` are the
    /// kernel's phase weights, four per phase. `yuv_matrix` is the matrix of `project_yuv` (three rows of
    /// four 2^30-scaled values, the offset including the rounding half).
    pub fn new(
        context: &'a GpuContext,
        width: usize,
        height: usize,
        source_words: usize,
        map: &[MapSample],
        weights: &[f32],
        yuv_matrix: &[i64; 12],
    ) -> Result<Self, GpuError> {
        let projector = Self::without_map(context, width, height, source_words, map.len(), weights, yuv_matrix)?;
        context.queue.write_buffer(&projector.map, 0, bytemuck::cast_slice(map));
        Ok(projector)
    }

    /// The same with a map of `out_plane` transparent pixels, for a projector whose map is built on the
    /// device ([`crate::MapBuilder::for_projector`]) or set later ([`Self::set_map`]).
    pub fn without_map(
        context: &'a GpuContext,
        width: usize,
        height: usize,
        source_words: usize,
        out_plane: usize,
        weights: &[f32],
        yuv_matrix: &[i64; 12],
    ) -> Result<Self, GpuError> {
        if width == 0 || height == 0 || out_plane == 0 || weights.is_empty() || !weights.len().is_multiple_of(4) {
            return Err(GpuError::Size("the projector needs a frame size, a map and phase weights"));
        }
        if source_words != 3 * width * height {
            return Err(GpuError::Size("a source frame holds three 16-bit words per pixel"));
        }
        let out_elements = 3 * out_plane as u64;
        if out_elements > u32::MAX as u64 || source_words as u64 > u32::MAX as u64 {
            return Err(GpuError::Size("the frame is too large for 32-bit indices"));
        }

        // Three 16-bit planes, or packed RGB24 written four pixels (three words) at a time.
        let output_bytes = device::padded(out_elements * 2).max(out_plane.div_ceil(4) as u64 * 12);
        let params = device::buffer(
            context,
            "params",
            size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let source = device::buffer(context, "source", source_words as u64 * 2, STORAGE)?;
        let map_buffer = device::buffer(context, "map", out_plane as u64 * 8, STORAGE)?;
        let weight_buffer = device::buffer(context, "weights", weights.len() as u64 * 4, STORAGE)?;
        let matrix_buffer = device::buffer(context, "matrix", 12 * 8, STORAGE)?;
        let output = device::buffer(context, "output", output_bytes, STORAGE)?;
        let readback = device::read_back_buffer(context, output_bytes)?;

        context.queue.write_buffer(&weight_buffer, 0, bytemuck::cast_slice(weights));
        context.queue.write_buffer(&matrix_buffer, 0, bytemuck::cast_slice(yuv_matrix));

        let module = device::shader(context, "project.wgsl", include_str!("project.wgsl"));
        let sampled = [(0, &params), (1, &source), (2, &map_buffer), (3, &weight_buffer), (4, &output)];
        let mut with_matrix = sampled.to_vec();
        with_matrix.push((5, &matrix_buffer));
        let project = Kernel::new(context, &module, "project", &sampled);
        let project_yuv = Kernel::new(context, &module, "project_yuv", &with_matrix);
        let project_packed_rgb24 = Kernel::new(context, &module, "project_packed_rgb24", &sampled);

        // One invocation per output word (two 16-bit results), laid out over two dispatch dimensions.
        let grid = Grid::new(context, out_elements.div_ceil(2))?;

        Ok(Self {
            context,
            project,
            project_yuv,
            project_packed_rgb24,
            params,
            source,
            map: map_buffer,
            weights: weight_buffer,
            matrix: matrix_buffer,
            resident_yuv: None,
            resident_rgb: None,
            resident_rgb24: None,
            packing_shift: 6,
            eye_gains: [1.0; 3],
            eye_match_width: 0,
            output,
            readback,
            width: width as u32,
            height: height as u32,
            source_words,
            out_plane,
            grid,
        })
    }

    pub(crate) fn context(&self) -> &'a GpuContext {
        self.context
    }

    /// The map buffer, for a [`crate::MapBuilder`] that writes it on the device.
    pub(crate) fn map_buffer(&self) -> &wgpu::Buffer {
        &self.map
    }

    pub(crate) fn out_plane(&self) -> usize {
        self.out_plane
    }

    /// Replaces the map, for a stabilised clip whose map changes with the frame.
    pub fn set_map(&mut self, map: &[MapSample]) -> Result<(), GpuError> {
        if map.len() != self.out_plane {
            return Err(GpuError::Size("the new map has another number of pixels"));
        }
        self.context.queue.write_buffer(&self.map, 0, bytemuck::cast_slice(map));
        Ok(())
    }

    /// Three planes of 16-bit codes in, three planes out, in the same plane order.
    pub fn project(&mut self, source: &[u16], output: &mut [u16]) -> Result<(), GpuError> {
        if output.len() != 3 * self.out_plane {
            return Err(GpuError::Size("the frame does not have the size the projector was made for"));
        }
        self.upload(source)?;
        self.run(&self.project, (3 * self.out_plane).div_ceil(2), false, None, bytemuck::cast_slice_mut(output))
    }

    /// Projects the developer's packed RGB16 buffer into the same G, B, R planes as `project`.
    pub fn project_resident(&mut self, source: ResidentRgb16<'_>, output: &mut [u16]) -> Result<(), GpuError> {
        if source.words != self.source_words || output.len() != 3 * self.out_plane {
            return Err(GpuError::Size("the frame does not have the size the projector was made for"));
        }
        if self.resident_rgb.as_ref().is_none_or(|(buffer, _)| buffer != source.buffer) {
            let bindings = [(0, &self.params), (1, source.buffer), (2, &self.map), (3, &self.weights), (4, &self.output)];
            let kernel = self.project.with_bindings("project resident RGB16", &bindings);
            self.resident_rgb = Some((source.buffer.clone(), kernel));
        }
        let (_, kernel) = self.resident_rgb.as_ref().expect("the resident source is bound");
        self.run(kernel, (3 * self.out_plane).div_ceil(2), true, None, bytemuck::cast_slice_mut(output))
    }

    /// Y'CbCr 4:4:4 planes, the 10-bit code in the high bits of each word. The source is three planes in
    /// G, B, R order, or with `packed` one R, G, B triple per pixel. With `packing` the verified float
    /// packing is used in place of the integer matrix.
    pub fn project_yuv(
        &mut self,
        source: &[u16],
        packed: bool,
        packing: Option<Packing444>,
        output: &mut [u16],
    ) -> Result<(), GpuError> {
        if output.len() != 3 * self.out_plane {
            return Err(GpuError::Size("the frame does not have the size the projector was made for"));
        }
        self.upload(source)?;
        self.dispatch_yuv(&self.project_yuv, packed, packing);
        device::read(self.context, &self.output, &self.readback, bytemuck::cast_slice_mut(output))
    }

    /// Projects packed RGB16 in the RAW developer's storage buffer on the same device.
    pub fn project_resident_yuv(
        &mut self,
        source: ResidentRgb16<'_>,
        packing: Option<Packing444>,
        output: &mut [u16],
    ) -> Result<(), GpuError> {
        if output.len() != 3 * self.out_plane {
            return Err(GpuError::Size("the frame does not have the size the projector was made for"));
        }
        self.dispatch_resident_yuv(source, packing)?;
        device::read(self.context, &self.output, &self.readback, bytemuck::cast_slice_mut(output))
    }

    /// Projects host G, B, R planes into a Vulkan buffer shared with the CUDA encoder.
    #[cfg(windows)]
    pub fn project_yuv_to_shared(
        &mut self,
        source: &[u16],
        packing: Option<Packing444>,
        surface: &mut crate::SharedBuffer,
    ) -> Result<u64, GpuError> {
        self.upload(source)?;
        self.dispatch_yuv(&self.project_yuv, false, packing);
        self.publish_yuv(surface)
    }

    /// Both the input and the output of this projection stay on the device.
    #[cfg(windows)]
    pub fn project_resident_yuv_to_shared(
        &mut self,
        source: ResidentRgb16<'_>,
        packing: Option<Packing444>,
        surface: &mut crate::SharedBuffer,
    ) -> Result<u64, GpuError> {
        self.dispatch_resident_yuv(source, packing)?;
        self.publish_yuv(surface)
    }

    #[cfg(windows)]
    fn publish_yuv(&self, surface: &mut crate::SharedBuffer) -> Result<u64, GpuError> {
        if surface.descriptor().frame_bytes != 6 * self.out_plane as u64 {
            return Err(GpuError::Size("the shared buffer must hold three complete 16-bit planes"));
        }
        surface.copy_from(self.context, &self.output)
    }

    fn dispatch_resident_yuv(&mut self, source: ResidentRgb16<'_>, packing: Option<Packing444>) -> Result<(), GpuError> {
        if source.words != self.source_words {
            return Err(GpuError::Size("the resident RGB frame has the wrong size"));
        }
        if self.resident_yuv.as_ref().is_none_or(|(buffer, _)| buffer != source.buffer) {
            let bindings = [
                (0, &self.params),
                (1, source.buffer),
                (2, &self.map),
                (3, &self.weights),
                (4, &self.output),
                (5, &self.matrix),
            ];
            let kernel = self.project_yuv.with_bindings("project_yuv resident", &bindings);
            self.resident_yuv = Some((source.buffer.clone(), kernel));
        }
        let (_, kernel) = self.resident_yuv.as_ref().expect("the resident source has been bound");
        self.dispatch_yuv(kernel, true, packing);
        Ok(())
    }

    fn dispatch_yuv(&self, kernel: &Kernel, packed: bool, packing: Option<Packing444>) {
        let invocations = if self.out_plane.is_multiple_of(2) { self.out_plane / 2 } else { (3 * self.out_plane).div_ceil(2) };
        self.dispatch(kernel, invocations, packed, packing);
    }

    /// `CudaRgb24FrameProjector.TryProject`: packed RGB16 (one R, G, B triple per source pixel) to tightly
    /// packed RGB24, three bytes per output pixel.
    pub fn project_packed_rgb24(&mut self, source: &[u16], output: &mut [u8]) -> Result<(), GpuError> {
        if output.len() != 3 * self.out_plane {
            return Err(GpuError::Size("the frame does not have the size the projector was made for"));
        }
        self.upload(source)?;
        self.run(&self.project_packed_rgb24, self.out_plane.div_ceil(4), true, None, output)
    }

    /// The same for a picture a developer of this crate left on the device.
    pub fn project_resident_rgb24(&mut self, source: ResidentRgb16, output: &mut [u8]) -> Result<(), GpuError> {
        if source.words != self.source_words || output.len() != 3 * self.out_plane {
            return Err(GpuError::Size("the frame does not have the size the projector was made for"));
        }
        if self.resident_rgb24.as_ref().is_none_or(|(buffer, _)| buffer != source.buffer) {
            let bindings = [(0, &self.params), (1, source.buffer), (2, &self.map), (3, &self.weights), (4, &self.output)];
            let kernel = self.project_packed_rgb24.with_bindings("project_packed_rgb24 resident", &bindings);
            self.resident_rgb24 = Some((source.buffer.clone(), kernel));
        }
        let (_, kernel) = self.resident_rgb24.as_ref().expect("the resident RGB24 source is bound");
        self.run(kernel, self.out_plane.div_ceil(4), true, None, output)
    }

    fn upload(&self, source: &[u16]) -> Result<(), GpuError> {
        if source.len() != self.source_words {
            return Err(GpuError::Size("the frame does not have the size the projector was made for"));
        }
        device::write_words(&self.context.queue, &self.source, source);
        Ok(())
    }

    fn run(
        &self,
        kernel: &Kernel,
        invocations: usize,
        packed: bool,
        packing: Option<Packing444>,
        output: &mut [u8],
    ) -> Result<(), GpuError> {
        self.dispatch(kernel, invocations, packed, packing);
        device::read(self.context, &self.output, &self.readback, output)
    }

    fn dispatch(&self, kernel: &Kernel, invocations: usize, packed: bool, packing: Option<Packing444>) {
        let params = Params {
            width: self.width,
            height: self.height,
            in_plane: self.width * self.height,
            out_plane: self.out_plane as u32,
            out_elements: 3 * self.out_plane as u32,
            row_stride: self.grid.row_stride,
            packed: packed as u32,
            packing_matrix: packing.map_or(0, |p| p.matrix_coefficients),
            packing_full_range: packing.is_some_and(|p| p.full_range) as u32,
            inv_65535: 1.0f32 / 65535.0f32,
            zero: 0,
            packing_shift: self.packing_shift,
            eye_gains: self.eye_gains,
            eye_match_width: self.eye_match_width,
        };
        self.context.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        device::run(self.context, self.grid, &[(kernel, invocations as u64)]);
    }
}

/// `CudaRgb16DpxProjector` with its `projectDpxRgb16` kernel: three planes of 16-bit codes through a map of
/// float source positions, with the processor DPX sampler's arithmetic. After [`Self::with_packing`] it is
/// the projector of the kernel `projectYuv444p10`: Y'CbCr 4:4:4 planes, the 10-bit code in the low bits.
pub struct DpxProjector<'a> {
    context: &'a GpuContext,
    kernel: Kernel,
    params: wgpu::Buffer,
    values: Params,
    packing: bool,
    packed_params: wgpu::Buffer,
    resident: Option<(wgpu::Buffer, Kernel)>,
    source: wgpu::Buffer,
    map: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    source_words: usize,
    pixels: usize,
    grid: Grid,
}

impl<'a> DpxProjector<'a> {
    /// `map` holds one sample per output pixel.
    pub fn new(context: &'a GpuContext, width: usize, height: usize, map: &[DpxSample]) -> Result<Self, GpuError> {
        let projector = Self::without_map(context, width, height, map.len())?;
        context.queue.write_buffer(&projector.map, 0, bytemuck::cast_slice(map));
        Ok(projector)
    }

    /// The same with a map of `pixels` transparent pixels, for a projector whose map is built on the device
    /// ([`crate::MapBuilder::for_dpx_projector`]) or set later ([`Self::set_map`]).
    pub fn without_map(context: &'a GpuContext, width: usize, height: usize, pixels: usize) -> Result<Self, GpuError> {
        // The stencil's left-edge rule walks up to three samples from the first column.
        if width < 4 || height == 0 || pixels == 0 {
            return Err(GpuError::Size("the projector needs a frame of at least four columns and a map"));
        }
        let source_words = 3 * width * height;
        if 3 * pixels as u64 > u32::MAX as u64 || source_words as u64 > u32::MAX as u64 {
            return Err(GpuError::Size("the frame is too large for 32-bit indices"));
        }

        let params_buffer = device::buffer(
            context,
            "params",
            size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let source = device::buffer(context, "source", source_words as u64 * 2, STORAGE)?;
        let map_buffer = device::buffer(context, "map", pixels as u64 * 12, STORAGE)?;
        let output = device::buffer(context, "output", pixels as u64 * 6, STORAGE)?;
        let readback = device::read_back_buffer(context, pixels as u64 * 6)?;
        let grid = Grid::new(context, (3 * pixels as u64).div_ceil(2))?;

        let params = Params {
            width: width as u32,
            height: height as u32,
            in_plane: (width * height) as u32,
            out_plane: pixels as u32,
            out_elements: 3 * pixels as u32,
            row_stride: grid.row_stride,
            packed: 0,
            packing_matrix: 0,
            packing_full_range: 0,
            inv_65535: 1.0f32 / 65535.0f32,
            zero: 0,
            packing_shift: 0,
            eye_gains: [1.0; 3],
            eye_match_width: 0,
        };
        context.queue.write_buffer(&params_buffer, 0, bytemuck::bytes_of(&params));

        let module = device::shader(context, "project.wgsl", include_str!("project.wgsl"));
        let kernel = Kernel::new(
            context,
            &module,
            "project_dpx_rgb16",
            &[(0, &params_buffer), (1, &source), (4, &output), (6, &map_buffer)],
        );
        let packed_params = device::buffer(context, "DPX packed source params", size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)?;
        context.queue.write_buffer(&packed_params, 0, bytemuck::bytes_of(&Params { packed: 1, ..params }));
        Ok(Self {
            context,
            kernel,
            params: params_buffer,
            values: params,
            packing: false,
            packed_params,
            resident: None,
            source,
            map: map_buffer,
            output,
            readback,
            source_words,
            pixels,
            grid,
        })
    }

    /// The projector of the kernel `projectYuv444p10` for the same map: the taps outside the picture are left
    /// out, the colours are summed in double precision and packed with `packing` after the mask.
    pub fn with_packing(mut self, packing: Packing444) -> Self {
        self.values.packing_matrix = packing.matrix_coefficients;
        self.values.packing_full_range = packing.full_range as u32;
        self.context.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.values));
        self.context.queue.write_buffer(&self.packed_params, 0, bytemuck::bytes_of(&Params { packed: 1, ..self.values }));
        let module = device::shader(self.context, "project.wgsl", include_str!("project.wgsl"));
        let bindings = [(0, &self.params), (1, &self.source), (4, &self.output), (6, &self.map)];
        self.kernel = Kernel::new(self.context, &module, "project_yuv444p10", &bindings);
        self.resident = None;
        self.packing = true;
        self
    }

    /// One invocation per output word; the Y'CbCr kernel takes a pixel pair per invocation on even planes.
    fn invocations(&self) -> u64 {
        if self.packing && self.pixels.is_multiple_of(2) { self.pixels as u64 / 2 } else { (3 * self.pixels as u64).div_ceil(2) }
    }

    pub(crate) fn context(&self) -> &'a GpuContext {
        self.context
    }

    /// The map buffer, for a [`crate::MapBuilder`] that writes it on the device.
    pub(crate) fn map_buffer(&self) -> &wgpu::Buffer {
        &self.map
    }

    pub(crate) fn pixels(&self) -> usize {
        self.pixels
    }

    /// Replaces the map, for a clip whose map moves with the frame.
    pub fn set_map(&mut self, map: &[DpxSample]) -> Result<(), GpuError> {
        if map.len() != self.pixels {
            return Err(GpuError::Size("the new map has another number of pixels"));
        }
        self.context.queue.write_buffer(&self.map, 0, bytemuck::cast_slice(map));
        Ok(())
    }

    /// `TryProject`: three planes of 16-bit codes in, three planes out, in the same plane order.
    pub fn project(&mut self, source: &[u16], output: &mut [u16]) -> Result<(), GpuError> {
        if source.len() != self.source_words || output.len() != 3 * self.pixels {
            return Err(GpuError::Size("the frame does not have the size the projector was made for"));
        }
        device::write_words(&self.context.queue, &self.source, source);
        device::run(self.context, self.grid, &[(&self.kernel, self.invocations())]);
        device::read(self.context, &self.output, &self.readback, bytemuck::cast_slice_mut(output))
    }

    /// Uses the same DPX sampler directly on the RAW developer's packed RGB16 buffer.
    pub fn project_resident(&mut self, source: ResidentRgb16<'_>, output: &mut [u16]) -> Result<(), GpuError> {
        if source.words != self.source_words || output.len() != 3 * self.pixels {
            return Err(GpuError::Size("the frame does not have the size the projector was made for"));
        }
        if self.resident.as_ref().is_none_or(|(buffer, _)| buffer != source.buffer) {
            let bindings = [(0, &self.packed_params), (1, source.buffer), (4, &self.output), (6, &self.map)];
            let kernel = self.kernel.with_bindings("DPX resident RGB16", &bindings);
            self.resident = Some((source.buffer.clone(), kernel));
        }
        let (_, kernel) = self.resident.as_ref().expect("the resident source is bound");
        device::run(self.context, self.grid, &[(kernel, self.invocations())]);
        device::read(self.context, &self.output, &self.readback, bytemuck::cast_slice_mut(output))
    }
}
