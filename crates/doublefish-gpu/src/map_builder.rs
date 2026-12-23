//! Port of src/DoubleFish.Core/Remap/Cuda/CudaRemapMapBuilder.cs (its device half) on wgpu; the kernels are
//! in build_map.wgsl.
//!
//! The builder writes the map of one frame into the map buffer of a projector and names the pixels it
//! could not decide ([`MapBuilder::build`]); the caller computes those on the processor and hands them
//! back ([`MapBuilder::patch`]). `CudaRemapMapBuilder.TryBuild` does both halves in one call; here the
//! processor half lives in doublefish-core, which has the lens model.

use crate::device::{self, Grid, Kernel, STORAGE};
use crate::projector::{DpxProjector, PreviewProjector, RgbProjector};
use crate::{GpuContext, GpuError};

/// `CudaRemapMapBuilder.ParametersPerEye`: doubles per eye handed to the kernel.
pub const MAP_PARAMETERS_PER_EYE: usize = 48;

/// `CudaRemapMapBuilder.FlaggedCapacity`: most pixels per frame the processor may have to compute itself.
pub const MAP_FLAGGED_CAPACITY: usize = 1 << 18;

/// Flagged pixels fetched together with their count; a longer list costs a second read.
const FIRST_READ: usize = 1 << 14;

/// Entries of the arc table: cos and sin of k * pi / 1024.
const ARCS: usize = 1025;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    size: u32,
    eye_count: u32,
    pixels: u32,
    row_stride: u32,
    capacity: u32,
    zero: u32,
    patch_count: u32,
    padding: u32,
    degrees_per_radian: [f32; 2],
    third: [f32; 2],
}

/// A double as the sum of two f32, the first the nearest f32: 48 significant bits.
fn split(value: f64) -> [f32; 2] {
    let high = value as f32;
    [high, (value - high as f64) as f32]
}

fn split_all(values: &[f64]) -> Result<Vec<[f32; 2]>, GpuError> {
    let pairs: Vec<[f32; 2]> = values.iter().map(|&value| split(value)).collect();
    if pairs.iter().any(|pair| !pair[0].is_finite() || !pair[1].is_finite()) {
        return Err(GpuError::Size("a map parameter is not a finite single-precision number"));
    }
    Ok(pairs)
}

/// Builds remap maps in device memory: [`crate::MapSample`] entries for an [`RgbProjector`], or with
/// `full_precision` [`crate::DpxSample`] entries for a [`DpxProjector`].
pub struct MapBuilder<'a> {
    context: &'a GpuContext,
    build: Kernel,
    patch: Kernel,
    tables: wgpu::Buffer,
    arcs: wgpu::Buffer,
    params: wgpu::Buffer,
    eyes: wgpu::Buffer,
    flags: wgpu::Buffer,
    patches: wgpu::Buffer,
    map: wgpu::Buffer,
    readback: wgpu::Buffer,
    flagged: Vec<u32>,
    values: Params,
    size: usize,
    eye_count: usize,
    full_precision: bool,
    grid: Grid,
}

impl<'a> MapBuilder<'a> {
    /// A builder with a map buffer of its own, which [`Self::read_map`] downloads.
    pub fn new(
        context: &'a GpuContext,
        size: usize,
        eye_count: usize,
        tables: &[f64],
        full_precision: bool,
    ) -> Result<Self, GpuError> {
        let pixels = size as u64 * size as u64 * eye_count as u64;
        let map = device::buffer(context, "built map", pixels * if full_precision { 12 } else { 8 }, STORAGE)?;
        Self::create(context, map, size, eye_count, tables, full_precision)
    }

    /// A builder that writes the map of `projector`; the projector must hold `size * size * eye_count` pixels.
    pub fn for_projector(
        projector: &RgbProjector<'a>,
        size: usize,
        eye_count: usize,
        tables: &[f64],
    ) -> Result<Self, GpuError> {
        if projector.out_plane() as u64 != size as u64 * size as u64 * eye_count as u64 {
            return Err(GpuError::Size("the projector's map has another number of pixels"));
        }
        Self::create(projector.context(), projector.map_buffer().clone(), size, eye_count, tables, false)
    }

    /// The same for the float-coordinate map of a DPX projector.
    pub fn for_dpx_projector(
        projector: &DpxProjector<'a>,
        size: usize,
        eye_count: usize,
        tables: &[f64],
    ) -> Result<Self, GpuError> {
        if projector.pixels() as u64 != size as u64 * size as u64 * eye_count as u64 {
            return Err(GpuError::Size("the projector's map has another number of pixels"));
        }
        Self::create(projector.context(), projector.map_buffer().clone(), size, eye_count, tables, true)
    }

    /// The same for the raster map of a RAW viewing projector, whose entries are those of the DPX map.
    pub fn for_preview_projector(
        projector: &PreviewProjector<'a>,
        size: usize,
        eye_count: usize,
        tables: &[f64],
    ) -> Result<Self, GpuError> {
        let (context, map, pixels) = projector.raster_map().ok_or(GpuError::Size("the projector has no raster map"))?;
        if pixels as u64 != size as u64 * size as u64 * eye_count as u64 {
            return Err(GpuError::Size("the projector's map has another number of pixels"));
        }
        Self::create(context, map.clone(), size, eye_count, tables, true)
    }

    /// `tables` holds four tables of `size` values: the sine and the cosine of the longitude of each column,
    /// then the sine and the cosine of the latitude of each row, as the processor's map builder computes them.
    fn create(
        context: &'a GpuContext,
        map: wgpu::Buffer,
        size: usize,
        eye_count: usize,
        tables: &[f64],
        full_precision: bool,
    ) -> Result<Self, GpuError> {
        let pixels = size as u64 * size as u64 * eye_count as u64;
        if size == 0 || eye_count == 0 || tables.len() != 4 * size || pixels > u32::MAX as u64 / 12 {
            return Err(GpuError::Size("the map builder needs an eye size, eyes and four tables of that size"));
        }

        let params = device::buffer(
            context,
            "map params",
            size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let table_buffer = device::buffer(context, "map tables", tables.len() as u64 * 8, STORAGE)?;
        let eyes = device::buffer(context, "map eyes", (eye_count * MAP_PARAMETERS_PER_EYE) as u64 * 8, STORAGE)?;
        let arcs = device::buffer(context, "map arcs", ARCS as u64 * 16, STORAGE)?;
        let flag_bytes = 4 * (1 + MAP_FLAGGED_CAPACITY) as u64;
        let flags = device::buffer(context, "map flags", flag_bytes, STORAGE)?;
        let patch_bytes = MAP_FLAGGED_CAPACITY as u64 * if full_precision { 12 } else { 8 };
        let patches = device::buffer(context, "map patches", patch_bytes, STORAGE)?;
        let readback = device::read_back_buffer(context, flag_bytes)?;
        let grid = Grid::new(context, pixels)?;

        context.queue.write_buffer(&table_buffer, 0, bytemuck::cast_slice(&split_all(tables)?));
        let arc_values: Vec<[f32; 4]> = (0..ARCS)
            .map(|k| {
                let (sine, cosine) = (k as f64 * std::f64::consts::PI / 1024.0).sin_cos();
                let (cosine, sine) = (split(cosine), split(sine));
                [cosine[0], cosine[1], sine[0], sine[1]]
            })
            .collect();
        context.queue.write_buffer(&arcs, 0, bytemuck::cast_slice(&arc_values));

        let module = device::shader(context, "build_map.wgsl", include_str!("build_map.wgsl"));
        let map_binding = if full_precision { 6 } else { 5 };
        let located = [(0, &params), (1, &table_buffer), (2, &eyes), (3, &arcs), (4, &flags), (map_binding, &map)];
        let build = Kernel::new(context, &module, if full_precision { "build_dpx_map" } else { "build_map" }, &located);
        let patch = Kernel::new(
            context,
            &module,
            if full_precision { "patch_dpx_map" } else { "patch_map" },
            &[(0, &params), (4, &flags), (map_binding, &map), (7, &patches)],
        );

        let values = Params {
            size: size as u32,
            eye_count: eye_count as u32,
            pixels: pixels as u32,
            row_stride: grid.row_stride,
            capacity: MAP_FLAGGED_CAPACITY as u32,
            zero: 0,
            patch_count: 0,
            padding: 0,
            degrees_per_radian: split(180.0 / std::f64::consts::PI),
            third: split(1.0 / 3.0),
        };
        context.queue.write_buffer(&params, 0, bytemuck::bytes_of(&values));


        Ok(Self {
            context,
            build,
            patch,
            tables: table_buffer,
            arcs,
            params,
            eyes,
            flags,
            patches,
            map,
            readback,
            flagged: Vec::new(),
            values,
            size,
            eye_count,
            full_precision,
            grid,
        })
    }

    /// Pixels of one eye side.
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn eye_count(&self) -> usize {
        self.eye_count
    }

    /// Bytes of one map entry and of one patch sample: 12 for float coordinates, else 8.
    pub fn sample_bytes(&self) -> usize {
        if self.full_precision { 12 } else { 8 }
    }

    /// Writes the map of these eyes (left to right in the output frame) and returns the pixels the device
    /// could not decide, in the order [`Self::patch`] expects their samples. Until `patch` has written them
    /// the map is incomplete. `eye_parameters` holds [`MAP_PARAMETERS_PER_EYE`] values per eye
    /// (`RemapEyeMapper.WriteDeviceParameters`).
    ///
    /// An error when the device failed or the frame has more undecided pixels than
    /// [`MAP_FLAGGED_CAPACITY`]; the map's content is then undefined.
    pub fn build(&mut self, eye_parameters: &[f64]) -> Result<&[u32], GpuError> {
        self.upload(eye_parameters)?;
        self.context.queue.write_buffer(&self.flags, 0, &[0u8; 4]);
        device::run(self.context, self.grid, &[(&self.build, self.values.pixels as u64)]);

        let mut words = vec![0u32; 1 + FIRST_READ];
        device::read(self.context, &self.flags, &self.readback, bytemuck::cast_slice_mut(&mut words))?;
        let count = words[0] as usize;
        if count > MAP_FLAGGED_CAPACITY {
            return Err(GpuError::Size("the frame has more undecided pixels than the list holds"));
        }
        if count > FIRST_READ {
            words.resize(1 + count, 0);
            device::read(self.context, &self.flags, &self.readback, bytemuck::cast_slice_mut(&mut words))?;
        }
        self.flagged.clear();
        self.flagged.extend_from_slice(&words[1..1 + count]);
        Ok(&self.flagged)
    }

    /// Writes the processor's samples over the pixels the last [`Self::build`] returned: `samples` holds
    /// [`Self::sample_bytes`] bytes per pixel, in the same order.
    pub fn patch(&mut self, samples: &[u8]) -> Result<(), GpuError> {
        let count = self.flagged.len();
        if samples.len() != count * self.sample_bytes() {
            return Err(GpuError::Size("one sample is needed for every undecided pixel"));
        }
        if count == 0 {
            return Ok(());
        }
        self.context.queue.write_buffer(&self.patches, 0, samples);
        self.write_params(count as u32);
        device::run(self.context, self.grid, &[(&self.patch, count as u64)]);
        Ok(())
    }

    /// Downloads entries of the map, from pixel `first_pixel` on: `output` holds [`Self::sample_bytes`]
    /// bytes per pixel. For tests, and for the check the caller makes of the first map.
    pub fn read_map(&self, first_pixel: usize, output: &mut [u8]) -> Result<(), GpuError> {
        let sample_bytes = self.sample_bytes();
        let pixels = output.len() / sample_bytes;
        if output.len() != pixels * sample_bytes || first_pixel + pixels > self.values.pixels as usize {
            return Err(GpuError::Size("the map does not hold the pixels asked for"));
        }
        let readback = device::read_back_buffer(self.context, output.len() as u64)?;
        device::read_from(self.context, &self.map, (first_pixel * sample_bytes) as u64, &readback, output)
    }

    /// For the test that measures the device's error: eight values per pixel, the double-single pairs of
    /// x, y (pixel indices), the opacity and the field angle in degrees, before any rounding. Only for eyes
    /// of at most 1024 pixels a side.
    pub fn probe(&mut self, eye_parameters: &[f64]) -> Result<Vec<f32>, GpuError> {
        self.upload(eye_parameters)?;
        if self.size > 1024 {
            return Err(GpuError::Size("the probe is for eyes of at most 1024 pixels a side"));
        }
        let probed = device::buffer(self.context, "map probe", self.values.pixels as u64 * 32, STORAGE)?;
        let module = device::shader(self.context, "build_map.wgsl", include_str!("build_map.wgsl"));
        let bindings = [(0, &self.params), (1, &self.tables), (2, &self.eyes), (3, &self.arcs), (8, &probed)];
        let kernel = Kernel::new(self.context, &module, "probe", &bindings);
        device::run(self.context, self.grid, &[(&kernel, self.values.pixels as u64)]);
        let mut values = vec![0f32; 8 * self.values.pixels as usize];
        let readback = device::read_back_buffer(self.context, values.len() as u64 * 4)?;
        device::read(self.context, &probed, &readback, bytemuck::cast_slice_mut(&mut values))?;
        Ok(values)
    }

    fn upload(&mut self, eye_parameters: &[f64]) -> Result<(), GpuError> {
        if eye_parameters.len() != self.eye_count * MAP_PARAMETERS_PER_EYE {
            return Err(GpuError::Size("the map builder needs 48 parameters per eye"));
        }
        self.context.queue.write_buffer(&self.eyes, 0, bytemuck::cast_slice(&split_all(eye_parameters)?));
        Ok(())
    }

    fn write_params(&mut self, patch_count: u32) {
        self.values.patch_count = patch_count;
        self.context.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.values));
    }
}
