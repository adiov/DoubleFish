//! RAW viewing samples the high bytes of packed RGB16 with the preview map's floating-point coordinates.

use super::Params;
use crate::device::{self, Grid, Kernel, STORAGE};
use crate::{GpuContext, GpuError, ResidentRgb16};

/// Positions in source edge coordinates. In a separable fisheye map, NaN columns are black.
pub enum PreviewMap<'a> {
    /// One unquantized (x, y, opacity) entry per output pixel.
    Raster(&'a [[f32; 3]]),
    /// One x per output column and one y per output row.
    Separable { columns: &'a [f32], rows: &'a [f32] },
    /// Calibrated sensor preview at exactly the developed raster size, one high byte per channel.
    HighBytes,
    /// Average the 16-bit samples in each output pixel's source rectangle, then round to eight bits.
    Sensor { width: usize, height: usize },
}

/// Projects a developer's packed RGB16 picture into tightly packed RGB24 and downloads just those bytes.
pub struct PreviewProjector<'a> {
    context: &'a GpuContext,
    module: wgpu::ShaderModule,
    params: wgpu::Buffer,
    map: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    source_words: usize,
    pixels: usize,
    raster_map: bool,
    grid: Grid,
    resident: Option<(wgpu::Buffer, Kernel)>,
}

impl<'a> PreviewProjector<'a> {
    /// The sensor shader uses u32 for source coordinates, rectangle sums and rounded averages.
    pub fn supports_sensor(width: usize, height: usize, columns: usize, rows: usize) -> bool {
        if width < 4 || columns == 0 || rows == 0 || columns > width || rows > height {
            return false;
        }
        let source_fits = width.checked_mul(height).is_some_and(|pixels| pixels <= i32::MAX as usize / 3);
        let coordinates_fit = width.checked_mul(columns).is_some_and(|x| u32::try_from(x).is_ok())
            && height.checked_mul(rows).is_some_and(|y| u32::try_from(y).is_ok());
        // Max rounded sum is 65535*n + floor(n/2). Up to 65536 source pixels fit in u32.
        let sums_fit = width.div_ceil(columns).checked_mul(height.div_ceil(rows)).is_some_and(|n| n <= 65536);
        source_fits && coordinates_fit && sums_fit
    }

    /// Uploads the static map. The input binds directly to the developer's buffer on the first picture.
    pub fn new(context: &'a GpuContext, width: usize, height: usize, map: PreviewMap<'_>) -> Result<Self, GpuError> {
        let source_words = width.checked_mul(height).and_then(|n| n.checked_mul(3))
            .filter(|&n| width >= 4 && height > 0 && n <= i32::MAX as usize)
            .ok_or(GpuError::Size("invalid preview source dimensions"))?;
        let (pixels, map_bytes, output_width, kind) = match &map {
            PreviewMap::Raster(positions) => (Some(positions.len()), size_of_val(*positions), 0, 0),
            PreviewMap::Separable { columns, rows } => (
                columns.len().checked_mul(rows.len()), size_of_val(*columns) + size_of_val(*rows), columns.len(), 1),
            PreviewMap::HighBytes => (Some(source_words / 3), 0, width, 3),
            PreviewMap::Sensor { width: w, height: h } if Self::supports_sensor(width, height, *w, *h) =>
                (w.checked_mul(*h), 0, *w, 2),
            PreviewMap::Sensor { .. } => return Err(GpuError::Size("unsupported sensor preview dimensions")),
        };
        let pixels = pixels.filter(|&n| n > 0 && n <= i32::MAX as usize / 3)
            .ok_or(GpuError::Size("invalid preview output dimensions"))?;
        let groups = pixels.div_ceil(4) as u64;
        let grid = Grid::new(context, groups)?;
        let params = Params {
            width: width as u32, height: height as u32, in_plane: (width * height) as u32, out_plane: pixels as u32,
            out_elements: 3 * pixels as u32, row_stride: grid.row_stride, packed: kind, packing_matrix: output_width as u32,
            packing_full_range: 0, inv_65535: 0.0, zero: 0, packing_shift: 0,
            eye_gains: [1.0; 3], eye_match_width: 0,
        };
        let uniform = device::buffer(context, "preview parameters", size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)?;
        let positions = device::buffer(context, "preview map", map_bytes as u64, STORAGE)?;
        // The last invocation writes three complete words, including padding for the final partial quad.
        let output = device::buffer(context, "preview RGB24", groups * 12, STORAGE)?;
        let readback = device::read_back_buffer(context, groups * 12)?;
        context.queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
        match map {
            PreviewMap::Raster(entries) => context.queue.write_buffer(&positions, 0, bytemuck::cast_slice(entries)),
            PreviewMap::Separable { columns, rows } => {
                context.queue.write_buffer(&positions, 0, bytemuck::cast_slice(columns));
                context.queue.write_buffer(&positions, size_of_val(columns) as u64, bytemuck::cast_slice(rows));
            }
            PreviewMap::Sensor { .. } => {}
            PreviewMap::HighBytes => {}
        }
        let module = device::shader(context, "RAW viewing projector", concat!(include_str!("project.wgsl"), include_str!("preview.wgsl")));
        Ok(Self { context, module, params: uniform, map: positions, output, readback, source_words, pixels, raster_map: kind == 0, grid, resident: None })
    }

    /// The buffer and the entries of a raster map, for a [`crate::MapBuilder`] that writes it on the device.
    pub(crate) fn raster_map(&self) -> Option<(&'a GpuContext, &wgpu::Buffer, usize)> {
        self.raster_map.then_some((self.context, &self.map, self.pixels))
    }

    /// Reuses the framebuffer and pipeline when stabilization changes the map.
    pub fn set_map(&mut self, positions: &[[f32; 3]]) -> Result<(), GpuError> {
        if !self.raster_map || positions.len() != self.pixels {
            return Err(GpuError::Size("the replacement preview map does not match this projector"));
        }
        self.context.queue.write_buffer(&self.map, 0, bytemuck::cast_slice(positions));
        Ok(())
    }

    /// Downloads one RGB24 frame after sampling its resident source on the same queue.
    pub fn project(&mut self, source: ResidentRgb16<'_>, output: &mut [u8]) -> Result<(), GpuError> {
        if source.words != self.source_words || output.len() != 3 * self.pixels {
            return Err(GpuError::Size("the RAW viewing projector received a frame of the wrong size"));
        }
        if self.resident.as_ref().is_none_or(|(buffer, _)| buffer != source.buffer) {
            let bindings = [(0, &self.params), (1, source.buffer), (4, &self.output), (6, &self.map)];
            let kernel = match &self.resident {
                Some((_, kernel)) => kernel.with_bindings("RAW viewing source", &bindings),
                None => Kernel::new(self.context, &self.module, "project_raw_preview", &bindings),
            };
            self.resident = Some((source.buffer.clone(), kernel));
        }
        let (_, kernel) = self.resident.as_ref().expect("the developer buffer is bound");
        device::run(self.context, self.grid, &[(kernel, self.pixels.div_ceil(4) as u64)]);
        device::read(self.context, &self.output, &self.readback, output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensor_dimensions_protect_integer_coordinates_and_rounded_sums() {
        assert!(PreviewProjector::supports_sensor(8192, 4320, 901, 475));
        assert!(PreviewProjector::supports_sensor(1024, 1024, 4, 4)); // 65536 samples per box
        assert!(!PreviewProjector::supports_sensor(1025, 1024, 4, 4));
        assert!(!PreviewProjector::supports_sensor(65536, 8, 65536, 8)); // x * width would wrap
        assert!(!PreviewProjector::supports_sensor(8, 8, 9, 8));
        assert!(!PreviewProjector::supports_sensor(8, 8, 4, 0));
    }

    #[test]
    fn raw_preview_observes_high_bytes_edges_opacity_and_a_partial_final_quad() {
        let Ok(ctx) = GpuContext::new() else { return };
        let words: Vec<u16> = (0..63).flat_map(|i: u16| [i, 2 * i + 1, 255 - i])
            .map(|byte| (byte << 8) | 0xf5).collect();
        let buffer = device::buffer(&ctx, "test packed source", words.len() as u64 * 2, STORAGE).unwrap();
        device::write_words(&ctx.queue, &buffer, &words);
        let source = ResidentRgb16 { buffer: &buffer, words: words.len() };
        let mut positions = [[3.5, 2.5, 1.], [0.5, 0.5, 1.], [8.5, 6.5, 1.], [2.5, 4.5, 0.5],
            [-10., 0.5, 1.], [3., 2.5, 1.], [3.5, 2.5, 0.]];
        let mut expected = [[21, 43, 234], [1, 3, 254], [62, 125, 193], [19, 38, 108],
            [0, 1, 255], [20, 42, 234], [0, 0, 0]];
        let mut projector = PreviewProjector::new(&ctx, 9, 7, PreviewMap::Raster(&positions)).unwrap();
        let mut bytes = [0; 21];
        projector.project(source, &mut bytes).unwrap();
        assert_eq!(bytes.as_slice(), expected.as_flattened());
        positions.reverse();
        expected.reverse();
        projector.set_map(&positions).unwrap();
        projector.project(source, &mut bytes).unwrap();
        assert_eq!(bytes.as_slice(), expected.as_flattened());
    }
}
