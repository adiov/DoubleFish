//! Port of src/DoubleFish.Core/Color/Cuda/CudaCubeLut.cs (its device half) on wgpu; the kernel is in
//! apply_cube.wgsl.
//!
//! A .cube table applied to a developed frame that lies on the device (packed 16-bit R, G, B), for the
//! export that projects the picture without bringing it back to system memory. The kernel names the pixel
//! pairs whose rounding it cannot decide ([`CubeLutStage::apply`]); the caller computes those on the
//! processor and hands them back ([`CubeLutStage::patch`]). Every word then equals the processor's.

use crate::device::{self, Grid, Kernel, STORAGE};
use crate::{GpuContext, GpuError, ResidentRgb16};

/// Codes of one 16-bit channel.
const CODES: usize = 1 << 16;

/// Most pixel pairs per frame the processor may have to compute itself.
pub const CUBE_FLAGGED_CAPACITY: usize = 1 << 16;

/// The kernel trusts its own value unless it lies this close (in 16-bit codes) to the middle between two
/// codes. Its values are within about 1e-8 code of the processor's for a table of this size of values.
pub const CUBE_MARGIN: f32 = 2e-6;

/// The largest table value the margin was chosen for; a table beyond it stays on the processor.
pub const CUBE_LARGEST_VALUE: f64 = 8.0;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    size: u32,
    pixels: u32,
    row_stride: u32,
    capacity: u32,
    zero: u32,
    patch_count: u32,
    margin: f32,
    padding: u32,
}

/// One pixel pair the kernel could not decide: its index (pixels `2 * pair` and `2 * pair + 1`) and the
/// source samples of both pixels (R, G, B, R, G, B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CubeFlaggedPair {
    pub pair: u32,
    pub source: [u16; 6],
}

fn split(value: f64) -> [f32; 2] {
    let high = value as f32;
    [high, (value - high as f64) as f32]
}

/// See the module text.
pub struct CubeLutStage<'a> {
    context: &'a GpuContext,
    kernel: Kernel,
    patch: Kernel,
    resident: Option<(wgpu::Buffer, Kernel)>,
    params: wgpu::Buffer,
    values: Params,
    source: wgpu::Buffer,
    output: wgpu::Buffer,
    cells: wgpu::Buffer,
    weights: wgpu::Buffer,
    table: wgpu::Buffer,
    flags: wgpu::Buffer,
    patches: wgpu::Buffer,
    readback: wgpu::Buffer,
    flagged: Vec<CubeFlaggedPair>,
    pixels: usize,
    grid: Grid,
}

impl<'a> CubeLutStage<'a> {
    /// - `size`: grid points per axis; `table` holds its `size^3` rows of R, G, B in file order (red
    ///   changes fastest).
    /// - `cells` and `weights`: for each channel (red, green, blue) and each of the 65536 codes, the grid
    ///   cell the code falls in (0 to `size - 2`) and its weight within the cell (0 to 1), as the
    ///   processor computes them.
    /// - `pixel_count`: pixels of a frame.
    ///
    /// An error when the device cannot hold the table and a frame, or the table has values the kernel was
    /// not made for (not finite, or beyond [`CUBE_LARGEST_VALUE`]).
    pub fn new(
        context: &'a GpuContext,
        size: usize,
        table: &[f64],
        cells: &[u32],
        weights: &[f64],
        pixel_count: usize,
    ) -> Result<Self, GpuError> {
        if size < 2 || size > 256 || table.len() != 3 * size * size * size || cells.len() != 3 * CODES || weights.len() != 3 * CODES {
            return Err(GpuError::Size("the table does not have the size of its grid"));
        }
        if pixel_count == 0 || pixel_count as u64 * 3 > u32::MAX as u64 {
            return Err(GpuError::Size("the frame is empty or too large for 32-bit indices"));
        }
        if table.iter().any(|value| !(value.abs() <= CUBE_LARGEST_VALUE))
            || cells.iter().any(|&cell| cell as usize > size - 2)
            || weights.iter().any(|weight| !(0.0..=1.0).contains(weight))
        {
            return Err(GpuError::Size("the table has values the device kernel was not made for"));
        }

        let pairs = pixel_count.div_ceil(2) as u64;
        let frame_bytes = pairs * 12;
        let params = device::buffer(
            context,
            "cube params",
            size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let source = device::buffer(context, "cube source", frame_bytes, STORAGE)?;
        let output = device::buffer(context, "cube output", frame_bytes, STORAGE)?;
        let cell_buffer = device::buffer(context, "cube cells", cells.len() as u64 * 4, STORAGE)?;
        let weight_buffer = device::buffer(context, "cube weights", weights.len() as u64 * 8, STORAGE)?;
        let table_buffer = device::buffer(context, "cube table", table.len() as u64 * 8, STORAGE)?;
        let flag_bytes = 4 * (1 + 4 * CUBE_FLAGGED_CAPACITY) as u64;
        let flags = device::buffer(context, "cube flags", flag_bytes, STORAGE)?;
        let patches = device::buffer(context, "cube patches", 12 * CUBE_FLAGGED_CAPACITY as u64, STORAGE)?;
        let readback = device::read_back_buffer(context, flag_bytes.max(frame_bytes))?;
        let grid = Grid::new(context, pairs)?;

        context.queue.write_buffer(&cell_buffer, 0, bytemuck::cast_slice(cells));
        let pairs_of = |values: &[f64]| values.iter().map(|&value| split(value)).collect::<Vec<[f32; 2]>>();
        context.queue.write_buffer(&weight_buffer, 0, bytemuck::cast_slice(&pairs_of(weights)));
        context.queue.write_buffer(&table_buffer, 0, bytemuck::cast_slice(&pairs_of(table)));

        let values = Params {
            size: size as u32,
            pixels: pixel_count as u32,
            row_stride: grid.row_stride,
            capacity: CUBE_FLAGGED_CAPACITY as u32,
            zero: 0,
            patch_count: 0,
            margin: CUBE_MARGIN,
            padding: 0,
        };
        context.queue.write_buffer(&params, 0, bytemuck::bytes_of(&values));

        let module = device::shader(context, "apply_cube.wgsl", include_str!("apply_cube.wgsl"));
        let kernel = Kernel::new(
            context,
            &module,
            "apply_cube",
            &[(0, &params), (1, &source), (2, &output), (3, &cell_buffer), (4, &weight_buffer), (5, &table_buffer), (6, &flags)],
        );
        let patch = Kernel::new(context, &module, "patch_cube", &[(0, &params), (2, &output), (6, &flags), (7, &patches)]);
        Ok(Self {
            context,
            kernel,
            patch,
            resident: None,
            params,
            values,
            source,
            output,
            cells: cell_buffer,
            weights: weight_buffer,
            table: table_buffer,
            flags,
            patches,
            readback,
            flagged: Vec::new(),
            pixels: pixel_count,
            grid,
        })
    }

    /// For the test that shows how far the kernel is from the processor: the margin inside which a pixel
    /// pair is left to the processor, in 16-bit codes. With 0 nothing is flagged.
    pub fn set_margin(&mut self, margin: f32) {
        self.values.margin = margin;
        self.write_params(0);
    }

    /// `TryApply`: applies the table to a frame a developer left on the device and leaves the result in
    /// [`Self::frame`]. Returns the pixel pairs the device could not decide; until [`Self::patch`] has
    /// written them the frame is incomplete. An error when the device failed or the frame has more such
    /// pairs than [`CUBE_FLAGGED_CAPACITY`].
    pub fn apply(&mut self, source: ResidentRgb16<'_>) -> Result<&[CubeFlaggedPair], GpuError> {
        if source.words != 3 * self.pixels {
            return Err(GpuError::Size("the frame does not have the size the table stage was made for"));
        }
        if self.resident.as_ref().is_none_or(|(buffer, _)| buffer != source.buffer) {
            let bindings = [
                (0, &self.params),
                (1, source.buffer),
                (2, &self.output),
                (3, &self.cells),
                (4, &self.weights),
                (5, &self.table),
                (6, &self.flags),
            ];
            let kernel = self.kernel.with_bindings("apply_cube resident", &bindings);
            self.resident = Some((source.buffer.clone(), kernel));
        }
        self.run(true)
    }

    /// The same for a frame in system memory: packed R, G, B words.
    pub fn apply_words(&mut self, source: &[u16]) -> Result<&[CubeFlaggedPair], GpuError> {
        if source.len() != 3 * self.pixels {
            return Err(GpuError::Size("the frame does not have the size the table stage was made for"));
        }
        device::write_words(&self.context.queue, &self.source, source);
        self.run(false)
    }

    /// Applies the table to a short frame of the caller's (at most the stage's size, a whole number of
    /// pixels) and returns the pairs the device could not decide; `output` receives the device's words as
    /// they are, without the processor's. For the check a caller makes of a device it has not seen.
    pub fn apply_short(&mut self, source: &[u16], output: &mut [u16]) -> Result<Vec<CubeFlaggedPair>, GpuError> {
        let pixels = source.len() / 3;
        if pixels == 0 || source.len() != 3 * pixels || pixels > self.pixels || output.len() != source.len() {
            return Err(GpuError::Size("a short frame holds whole pixels and no more than the stage"));
        }
        device::write_words(&self.context.queue, &self.source, source);
        let whole = self.values.pixels;
        self.values.pixels = pixels as u32;
        self.write_params(0);
        let flagged = self.run(false).map(<[CubeFlaggedPair]>::to_vec);
        let read = device::read(self.context, &self.output, &self.readback, bytemuck::cast_slice_mut(output));
        self.values.pixels = whole;
        self.write_params(0);
        read?;
        flagged
    }

    /// Applies the table once more to the frame [`Self::apply_words`] uploaded last: the kernel and the
    /// read of its list alone, for a time measurement.
    pub fn apply_uploaded_again(&mut self) -> Result<&[CubeFlaggedPair], GpuError> {
        self.run(false)
    }

    fn run(&mut self, resident: bool) -> Result<&[CubeFlaggedPair], GpuError> {
        self.context.queue.write_buffer(&self.flags, 0, &[0u8; 4]);
        let kernel = match (&self.resident, resident) {
            (Some((_, kernel)), true) => kernel,
            _ => &self.kernel,
        };
        device::run(self.context, self.grid, &[(kernel, self.pixels.div_ceil(2) as u64)]);

        let mut words = vec![0u32; 1 + 4 * 1024];
        device::read(self.context, &self.flags, &self.readback, bytemuck::cast_slice_mut(&mut words))?;
        let count = words[0] as usize;
        if count > CUBE_FLAGGED_CAPACITY {
            return Err(GpuError::Size("the frame has more undecided pixels than the list holds"));
        }
        if count > 1024 {
            words.resize(1 + 4 * count, 0);
            device::read(self.context, &self.flags, &self.readback, bytemuck::cast_slice_mut(&mut words))?;
        }
        self.flagged.clear();
        self.flagged.extend(words[1..1 + 4 * count].chunks_exact(4).map(|entry| CubeFlaggedPair {
            pair: entry[0],
            source: [
                entry[1] as u16,
                (entry[1] >> 16) as u16,
                entry[2] as u16,
                (entry[2] >> 16) as u16,
                entry[3] as u16,
                (entry[3] >> 16) as u16,
            ],
        }));
        Ok(&self.flagged)
    }

    /// Writes the processor's samples over the pairs the last apply returned: six words (R, G, B, R, G, B)
    /// per pair, in the same order.
    pub fn patch(&mut self, samples: &[u16]) -> Result<(), GpuError> {
        let count = self.flagged.len();
        if samples.len() != 6 * count {
            return Err(GpuError::Size("six samples are needed for every undecided pixel pair"));
        }
        if count == 0 {
            return Ok(());
        }
        self.context.queue.write_buffer(&self.patches, 0, bytemuck::cast_slice(samples));
        self.write_params(count as u32);
        device::run(self.context, self.grid, &[(&self.patch, count as u64)]);
        Ok(())
    }

    /// `Frame`: the frame the last apply (and patch) wrote, packed 16-bit R, G, B, for a projector of the
    /// same context.
    pub fn frame(&self) -> ResidentRgb16<'_> {
        ResidentRgb16 { buffer: &self.output, words: 3 * self.pixels }
    }

    /// Downloads [`Self::frame`].
    pub fn read_frame(&self, output: &mut [u16]) -> Result<(), GpuError> {
        if output.len() != 3 * self.pixels {
            return Err(GpuError::Size("the frame does not have the size the table stage was made for"));
        }
        device::read(self.context, &self.output, &self.readback, bytemuck::cast_slice_mut(output))
    }

    fn write_params(&mut self, patch_count: u32) {
        self.values.patch_count = patch_count;
        self.context.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&self.values));
    }
}
