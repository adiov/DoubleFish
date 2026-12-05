//! What the kernels of this crate share on the host side: buffers, pipelines, dispatch sizes and read-back.
//! It stands where `src/DoubleFish.Core/Remap/Cuda/CudaProgram.cs` stands in the C# engine.

use crate::{GpuContext, GpuError};
use std::collections::HashMap;
use std::sync::{mpsc, Arc, Mutex, OnceLock, PoisonError};

pub(crate) const WORKGROUP: u32 = 256;

pub(crate) const STORAGE: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST).union(wgpu::BufferUsages::COPY_SRC);

/// Buffer sizes and copies must be multiples of four bytes.
pub(crate) fn padded(bytes: u64) -> u64 {
    bytes.div_ceil(4) * 4
}

/// A zero-filled buffer of at least `bytes` bytes (never empty, so that it can always be bound).
pub(crate) fn buffer(
    context: &GpuContext,
    label: &'static str,
    bytes: u64,
    usage: wgpu::BufferUsages,
) -> Result<wgpu::Buffer, GpuError> {
    let size = padded(bytes).max(16);
    context.check_binding(size)?;
    Ok(context.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false }))
}

pub(crate) fn read_back_buffer(context: &GpuContext, bytes: u64) -> Result<wgpu::Buffer, GpuError> {
    buffer(context, "readback", bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)
}

/// An odd last word is written with a zero beside it.
pub(crate) fn write_words(queue: &wgpu::Queue, buffer: &wgpu::Buffer, words: &[u16]) {
    let even = words.len() & !1;
    queue.write_buffer(buffer, 0, bytemuck::cast_slice(&words[..even]));
    if even != words.len() {
        queue.write_buffer(buffer, even as u64 * 2, bytemuck::cast_slice(&[words[even], 0u16]));
    }
}

/// Bytes, padded with zeros to whole 32-bit words.
pub(crate) fn write_bytes(queue: &wgpu::Queue, buffer: &wgpu::Buffer, bytes: &[u8]) {
    let whole = bytes.len() & !3;
    queue.write_buffer(buffer, 0, &bytes[..whole]);
    if whole != bytes.len() {
        let mut last = [0u8; 4];
        last[..bytes.len() - whole].copy_from_slice(&bytes[whole..]);
        queue.write_buffer(buffer, whole as u64, &last);
    }
}

pub(crate) fn shader(context: &GpuContext, label: &'static str, source: &'static str) -> wgpu::ShaderModule {
    let mut shaders = context.kernels.shaders.lock().unwrap_or_else(PoisonError::into_inner);
    shaders
        .entry(source)
        .or_insert_with(|| {
            context.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        })
        .clone()
}

/// Each embedded entry point has one pipeline per device. Only the kernels selected by a frame
/// compile. Later developers and projectors reuse the pipeline with their own buffer bindings.
#[derive(Default)]
pub(crate) struct KernelCache {
    shaders: Mutex<HashMap<&'static str, wgpu::ShaderModule>>,
    pipelines: Mutex<HashMap<(wgpu::ShaderModule, &'static str), Arc<KernelPipeline>>>,
}

struct KernelPipeline {
    module: wgpu::ShaderModule,
    entry_point: &'static str,
    compiled: OnceLock<wgpu::ComputePipeline>,
}

/// One entry point with the buffers it uses. The bind group layout is derived from the entry point, so
/// `bindings` must name exactly the bindings that entry point reads or writes.
pub(crate) struct Kernel {
    pipeline: Arc<KernelPipeline>,
    label: &'static str,
    bindings: Vec<(u32, wgpu::Buffer)>,
    bind_group: OnceLock<wgpu::BindGroup>,
}

impl Kernel {
    pub(crate) fn with_bindings(&self, label: &'static str, bindings: &[(u32, &wgpu::Buffer)]) -> Self {
        Self::bind(Arc::clone(&self.pipeline), label, bindings)
    }

    pub(crate) fn new(
        context: &GpuContext,
        module: &wgpu::ShaderModule,
        entry_point: &'static str,
        bindings: &[(u32, &wgpu::Buffer)],
    ) -> Self {
        let mut pipelines = context.kernels.pipelines.lock().unwrap_or_else(PoisonError::into_inner);
        let pipeline = pipelines.entry((module.clone(), entry_point)).or_insert_with(|| {
            Arc::new(KernelPipeline { module: module.clone(), entry_point, compiled: OnceLock::new() })
        });
        Self::bind(Arc::clone(pipeline), entry_point, bindings)
    }

    fn bind(pipeline: Arc<KernelPipeline>, label: &'static str, bindings: &[(u32, &wgpu::Buffer)]) -> Self {
        let bindings = bindings.iter().map(|&(binding, buffer)| (binding, buffer.clone())).collect();
        Self { pipeline, label, bindings, bind_group: OnceLock::new() }
    }

    fn prepare(&self, device: &wgpu::Device) -> (&wgpu::ComputePipeline, &wgpu::BindGroup) {
        let pipeline = self.pipeline.compiled.get_or_init(|| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(self.pipeline.entry_point),
                layout: None,
                module: &self.pipeline.module,
                entry_point: Some(self.pipeline.entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let bind_group = self.bind_group.get_or_init(|| {
            let entries: Vec<_> = self.bindings.iter()
                .map(|(binding, buffer)| wgpu::BindGroupEntry { binding: *binding, resource: buffer.as_entire_binding() })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(self.label),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        });
        (pipeline, bind_group)
    }
}

/// Invocations laid out over two dispatch dimensions: invocation = y * row_stride + x.
#[derive(Clone, Copy)]
pub(crate) struct Grid {
    groups_x: u32,
    pub(crate) row_stride: u32,
}

impl Grid {
    /// `largest` is the largest number of invocations any kernel using this grid will ask for.
    pub(crate) fn new(context: &GpuContext, largest: u64) -> Result<Self, GpuError> {
        let limit = context.limits.max_compute_workgroups_per_dimension as u64;
        let group_count = largest.div_ceil(WORKGROUP as u64).max(1);
        let groups_x = group_count.min(limit.min(32768)).max(1);
        if group_count.div_ceil(groups_x) > limit || groups_x * WORKGROUP as u64 > u32::MAX as u64 {
            return Err(GpuError::Size("the frame needs more work groups than the GPU allows"));
        }
        Ok(Self { groups_x: groups_x as u32, row_stride: groups_x as u32 * WORKGROUP })
    }

    pub(crate) fn groups(&self, invocations: u64) -> (u32, u32) {
        let group_count = invocations.div_ceil(WORKGROUP as u64).max(1);
        let x = group_count.min(self.groups_x as u64);
        (x as u32, group_count.div_ceil(self.groups_x as u64) as u32)
    }
}

/// Runs the kernels in order, each over its own number of invocations, and submits them.
pub(crate) fn run(context: &GpuContext, grid: Grid, steps: &[(&Kernel, u64)]) {
    let mut encoder = context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    for (kernel, invocations) in steps {
        let (x, y) = grid.groups(*invocations);
        let (pipeline, bind_group) = kernel.prepare(&context.device);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
    context.queue.submit([encoder.finish()]);
}

/// Downloads the first `output.len()` bytes of `source` through `readback`.
pub(crate) fn read(
    context: &GpuContext,
    source: &wgpu::Buffer,
    readback: &wgpu::Buffer,
    output: &mut [u8],
) -> Result<(), GpuError> {
    read_from(context, source, 0, readback, output)
}

/// Downloads `output.len()` bytes of `source` from byte `offset` (a multiple of four) through `readback`.
pub(crate) fn read_from(
    context: &GpuContext,
    source: &wgpu::Buffer,
    offset: u64,
    readback: &wgpu::Buffer,
    output: &mut [u8],
) -> Result<(), GpuError> {
    let bytes = padded(output.len() as u64);
    if offset % 4 != 0 || offset + bytes > source.size() || bytes > readback.size() {
        return Err(GpuError::Size("more bytes were asked for than the buffer holds"));
    }
    if bytes == 0 {
        return Ok(());
    }
    let device = &context.device;
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(source, offset, readback, 0, bytes);
    context.queue.submit([encoder.finish()]);

    let (sender, receiver) = mpsc::channel();
    let slice = readback.slice(..bytes);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).map_err(|error| GpuError::Device(error.to_string()))?;
    receiver
        .recv()
        .map_err(|error| GpuError::Device(error.to_string()))?
        .map_err(|error| GpuError::Device(error.to_string()))?;
    {
        let view = slice.get_mapped_range().map_err(|error| GpuError::Device(error.to_string()))?;
        output.copy_from_slice(&view[..output.len()]);
    }
    readback.unmap();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_selected_pipelines_compile_and_new_sessions_bind_their_own_buffers() {
        let Ok(context) = GpuContext::new() else { return };
        const SOURCE: &str = "
            @group(0) @binding(0) var<storage, read_write> word: u32;
            @compute @workgroup_size(1) fn add_one() { word += 1u; }
            @compute @workgroup_size(1) fn unused() { word = 0u; }";
        let module = shader(&context, "test", SOURCE);
        let first = buffer(&context, "first", 4, STORAGE).unwrap();
        let second = buffer(&context, "second", 4, STORAGE).unwrap();
        context.queue.write_buffer(&first, 0, &10u32.to_le_bytes());
        context.queue.write_buffer(&second, 0, &20u32.to_le_bytes());
        let unused = Kernel::new(&context, &module, "unused", &[(0, &first)]);
        let initial = Kernel::new(&context, &module, "add_one", &[(0, &first)]);
        assert!(initial.pipeline.compiled.get().is_none());
        let grid = Grid::new(&context, 1).unwrap();
        run(&context, grid, &[(&initial, 1)]);

        let reopened = shader(&context, "test", SOURCE);
        let later = Kernel::new(&context, &reopened, "add_one", &[(0, &second)]);
        assert!(Arc::ptr_eq(&initial.pipeline, &later.pipeline));
        assert!(later.pipeline.compiled.get().is_some());
        assert!(later.bind_group.get().is_none());
        run(&context, grid, &[(&later, 1)]);
        assert!(unused.pipeline.compiled.get().is_none());

        let readback = read_back_buffer(&context, 4).unwrap();
        let mut bytes = [0; 4];
        read(&context, &first, &readback, &mut bytes).unwrap();
        assert_eq!(u32::from_le_bytes(bytes), 11);
        read(&context, &second, &readback, &mut bytes).unwrap();
        assert_eq!(u32::from_le_bytes(bytes), 21);
    }
}
