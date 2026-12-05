//! GPU kernels of DoubleFish on wgpu: Metal on macOS, Direct3D 12 or Vulkan on Windows.
//!
//! The kernels are ports of the CUDA sources of the C# engine (`src/DoubleFish.Core/**/Cuda/*.cu`). Each has a
//! scalar transliteration in [`reference`]; the tests require the device's result to equal it word for word.

pub mod reference;

mod cube_lut;
mod device;
mod hq_developer;
#[cfg(windows)]
mod interop;
mod map_builder;
mod projector;
mod quick_developer;

pub use cube_lut::{CubeFlaggedPair, CubeLutStage, CUBE_FLAGGED_CAPACITY, CUBE_LARGEST_VALUE, CUBE_MARGIN};
pub use hq_developer::{
    HqCalibratedBayer, HqComponentStream, HqCrop, HqFrameDeveloper, HqKernel, HqOptics, HqPlane, HqRecipe, HqSetup,
    HqTable, HQ_LINEAR_LENGTH, HQ_TABLE_NODE_WORDS, HQ_TRANSFER_LENGTH,
};
pub use map_builder::{MapBuilder, MAP_FLAGGED_CAPACITY, MAP_PARAMETERS_PER_EYE};
pub use projector::{DpxProjector, PreviewMap, PreviewProjector, RgbProjector};
#[cfg(windows)]
pub use interop::{CudaInteropDescriptor, SharedBuffer};
pub use quick_developer::QuickFrameDeveloper;
pub use reference::{DpxSample, MapSample, Packing444};

use std::fmt;

/// Why a GPU operation could not be done. Callers fall back to the processor.
#[derive(Debug)]
pub enum GpuError {
    /// No adapter, or the device could not be opened.
    Unavailable(String),
    /// The adapter cannot hold a buffer of this size in one binding.
    TooLarge { bytes: u64, limit: u64 },
    /// An argument does not fit the projector it was given to.
    Size(&'static str),
    /// The device failed while working (lost, out of memory, validation).
    Device(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::Unavailable(why) => write!(f, "no usable GPU: {why}"),
            GpuError::TooLarge { bytes, limit } => {
                write!(f, "a buffer of {bytes} bytes is above the GPU's limit of {limit}")
            }
            GpuError::Size(what) => write!(f, "{what}"),
            GpuError::Device(why) => write!(f, "the GPU failed: {why}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// A packed 16-bit R, G, B picture a developer left on the device (the `DevelopedFrame` address of the C#
/// developers). It must be used with the context that made it.
#[derive(Clone, Copy)]
pub struct ResidentRgb16<'a> {
    pub(crate) buffer: &'a wgpu::Buffer,
    pub(crate) words: usize,
}

/// One opened device. Cheap to share by reference; projectors borrow it.
pub struct GpuContext {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    kernels: device::KernelCache,
    info: wgpu::AdapterInfo,
    pub(crate) limits: wgpu::Limits,
}

impl GpuContext {
    /// Opens the high-performance adapter with the largest buffer limits it offers.
    pub fn new() -> Result<Self, GpuError> {
        pollster::block_on(Self::open())
    }

    async fn open() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|error| GpuError::Unavailable(error.to_string()))?;
        let info = adapter.get_info();
        // 8K frames need bindings far above the 128 MiB default.
        let limits = adapter.limits();
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("doublefish"),
            required_limits: limits.clone(),
            ..Default::default()
        };
        #[cfg(windows)]
        let shared = interop::open_device(&adapter, &info, &descriptor);
        #[cfg(not(windows))]
        let shared = None;
        let (device, queue) = match shared {
            Some(pair) => pair,
            None => adapter.request_device(&descriptor).await.map_err(|error| GpuError::Unavailable(error.to_string()))?,
        };
        Ok(Self { device, queue, info, limits, kernels: Default::default() })
    }

    /// Adapter name, for the processor choice in the app and for logs.
    pub fn adapter_name(&self) -> &str {
        &self.info.name
    }

    /// The graphics API in use ("Metal", "Dx12", "Vulkan").
    pub fn backend(&self) -> String {
        format!("{:?}", self.info.backend)
    }

    pub(crate) fn check_binding(&self, bytes: u64) -> Result<(), GpuError> {
        let limit = self.limits.max_storage_buffer_binding_size.min(self.limits.max_buffer_size);
        if bytes > limit {
            return Err(GpuError::TooLarge { bytes, limit });
        }
        Ok(())
    }
}
