//! Port of src/DoubleFish.Core/Color/Cuda/CudaQuickFrameDeveloper.cs on wgpu.

use crate::device::{self, Grid, Kernel, STORAGE};
use crate::hq_developer::HqCrop;
use crate::reference::develop_quick::{QuickImage, HORIZONTAL_TAP_RADIUS};
use crate::{GpuContext, GpuError};

const TRANSFER_LENGTH: usize = 65536;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    matrix: [[f32; 4]; 3],
    image: [i32; 8],
    linear_ceiling: i32,
    row_stride: u32,
    zero: u32,
    pad: u32,
}

/// Quick development with the Bayer stencils and colour arithmetic of the processor path.
pub struct QuickFrameDeveloper<'a> {
    context: &'a GpuContext,
    prepare: Kernel,
    develop: Kernel,
    grid: Grid,
    params: Params,
    params_buffer: wgpu::Buffer,
    raw: wgpu::Buffer,
    vertical: wgpu::Buffer,
    balanced_linear: wgpu::Buffer,
    transfer: wgpu::Buffer,
    result: wgpu::Buffer,
    readback: wgpu::Buffer,
    input_length: usize,
    picture_length: usize,
    vertical_items: usize,
    code_count: usize,
    recipe_set: bool,
    balanced_set: bool,
}

impl<'a> QuickFrameDeveloper<'a> {
    /// `TryCreate`: the coded mosaic, the picture inside it, the Bayer site of red (0 to 3) and the number
    /// of raw codes.
    pub fn new(
        context: &'a GpuContext,
        width: usize,
        height: usize,
        crop: HqCrop,
        red_site: u32,
        code_count: usize,
    ) -> Result<Self, GpuError> {
        if width < 2 || height < 2 || crop.width == 0 || crop.height == 0 || code_count == 0 || code_count > 65536 || red_site > 3 {
            return Err(GpuError::Size("the developer needs a mosaic, a picture inside it and a code count"));
        }
        if crop.x + crop.width > width || crop.y + crop.height > height {
            return Err(GpuError::Size("the picture does not lie inside the mosaic"));
        }
        let vertical_items = (crop.width + 2 * HORIZONTAL_TAP_RADIUS as usize) * crop.height;
        if width as u64 * height as u64 > i32::MAX as u64 / 4 || vertical_items as u64 > i32::MAX as u64 / 4 {
            return Err(GpuError::Size("the frame is too large for 32-bit indices"));
        }
        let input_length = width * height;
        let picture_length = crop.width * crop.height;

        let result_bytes = picture_length.div_ceil(2) as u64 * 12;
        let make = |label, bytes| device::buffer(context, label, bytes, STORAGE);
        let raw = make("raw", input_length as u64 * 2)?;
        let vertical = make("vertical", vertical_items as u64 * 8)?;
        let balanced_linear = make("balanced linear", 3 * code_count as u64 * 4)?;
        let transfer = make("transfer", TRANSFER_LENGTH as u64 * 2)?;
        let result = make("result", result_bytes)?;
        let params_buffer = device::buffer(
            context,
            "params",
            size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let readback = device::read_back_buffer(context, result_bytes.max(vertical_items as u64 * 8))?;

        let grid = Grid::new(context, vertical_items.max(picture_length.div_ceil(2)) as u64)?;
        let params = Params {
            matrix: [[0.0; 4]; 3],
            image: [
                width as i32,
                height as i32,
                crop.x as i32,
                crop.y as i32,
                crop.width as i32,
                crop.height as i32,
                red_site as i32,
                code_count as i32 - 1,
            ],
            linear_ceiling: 0,
            row_stride: grid.row_stride,
            zero: 0,
            pad: 0,
        };

        let module = device::shader(context, "develop_quick.wgsl", include_str!("develop_quick.wgsl"));
        let prepare = Kernel::new(context, &module, "prepare_quick", &[(0, &params_buffer), (1, &raw), (2, &vertical)]);
        let develop = Kernel::new(
            context,
            &module,
            "develop_quick",
            &[(0, &params_buffer), (2, &vertical), (3, &balanced_linear), (4, &transfer), (5, &result)],
        );
        Ok(Self {
            context,
            prepare,
            develop,
            grid,
            params,
            params_buffer,
            raw,
            vertical,
            balanced_linear,
            transfer,
            result,
            readback,
            input_length,
            picture_length,
            vertical_items,
            code_count,
            recipe_set: false,
            balanced_set: false,
        })
    }

    /// `QuickImage` as the kernels see it.
    pub fn image(&self) -> QuickImage {
        let [source_width, source_height, crop_x, crop_y, width, height, red_site, maximum_code] = self.params.image;
        QuickImage { source_width, source_height, crop_x, crop_y, width, height, red_site, maximum_code }
    }

    /// `UploadSettings`, the recipe part: `QuickColorRecipe.Transfer` (65536 entries), `CameraMatrix` and
    /// `LinearCeiling`.
    pub fn set_recipe(&mut self, transfer: &[u16], camera_matrix: &[f32; 9], linear_ceiling: i32) -> Result<(), GpuError> {
        if transfer.len() != TRANSFER_LENGTH {
            return Err(GpuError::Size("the transfer table holds 65536 entries"));
        }
        device::write_words(&self.context.queue, &self.transfer, transfer);
        let m = camera_matrix;
        self.params.matrix = [[m[0], m[1], m[2], 0.0], [m[3], m[4], m[5], 0.0], [m[6], m[7], m[8], 0.0]];
        self.params.linear_ceiling = linear_ceiling;
        self.recipe_set = true;
        Ok(())
    }

    /// `UploadSettings`, the white balance part: `QuickColorRecipe.CopyBalancedLinear`, three tables of
    /// the code count (red, green, blue).
    pub fn set_balanced_linear(&mut self, balanced_linear: &[f32]) -> Result<(), GpuError> {
        if balanced_linear.len() != 3 * self.code_count {
            return Err(GpuError::Size("the balanced tables hold three times the code count"));
        }
        self.context.queue.write_buffer(&self.balanced_linear, 0, bytemuck::cast_slice(balanced_linear));
        self.balanced_set = true;
        Ok(())
    }

    /// `TryDevelopOnDevice`: the packed RGB16 picture stays on the device until the next development.
    pub fn develop_on_device(&mut self, mosaic: &[u16]) -> Result<(), GpuError> {
        if mosaic.len() != self.input_length {
            return Err(GpuError::Size("the mosaic does not have the size the developer was made for"));
        }
        if !self.recipe_set || !self.balanced_set {
            return Err(GpuError::Size("the developer needs a recipe and balanced tables first"));
        }
        let queue = &self.context.queue;
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));
        device::write_words(queue, &self.raw, mosaic);
        device::run(
            self.context,
            self.grid,
            &[(&self.prepare, self.vertical_items as u64), (&self.develop, self.picture_length.div_ceil(2) as u64)],
        );
        Ok(())
    }

    /// `TryDevelop`: develops and copies the packed 16-bit R, G, B picture back.
    pub fn develop(&mut self, mosaic: &[u16], rgb: &mut [u16]) -> Result<(), GpuError> {
        if rgb.len() != self.picture_length * 3 {
            return Err(GpuError::Size("the picture does not have the size the developer was made for"));
        }
        self.develop_on_device(mosaic)?;
        self.read_developed(rgb)
    }

    pub fn read_developed(&self, rgb: &mut [u16]) -> Result<(), GpuError> {
        if rgb.len() != self.picture_length * 3 {
            return Err(GpuError::Size("the picture does not have the size the developer was made for"));
        }
        device::read(self.context, &self.result, &self.readback, bytemuck::cast_slice_mut(rgb))
    }

    /// The vertical values `prepareQuick` left on the device: red, green, blue and refined green for each
    /// of the `width + 10` work pixels of every picture row.
    pub fn read_vertical(&mut self, vertical: &mut [[u16; 4]]) -> Result<(), GpuError> {
        if vertical.len() != self.vertical_items {
            return Err(GpuError::Size("the vertical buffer holds width + 10 values per picture row"));
        }
        device::read(self.context, &self.vertical, &self.readback, bytemuck::cast_slice_mut(vertical))
    }

    /// The packed 16-bit R, G, B picture on the device, for a projector of this crate.
    pub fn developed_frame(&self) -> crate::ResidentRgb16<'_> {
        crate::ResidentRgb16 { buffer: &self.result, words: self.picture_length * 3 }
    }
}
