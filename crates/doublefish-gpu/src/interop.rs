//! An exportable Vulkan allocation on the same queue as the projector. CUDA imports the two NT
//! handles once and copies each picture into an encoder-owned slot. Timeline values alternate:
//! Vulkan signals an odd value when a picture is ready; CUDA signals the next even value after
//! its read completes. The corresponding buffer barriers transfer queue-family ownership.

use std::ffi::CStr;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

use ash::{khr, vk};
use wgpu::hal::api::Vulkan;

use crate::{GpuContext, GpuError};

const MEMORY_HANDLE: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
const SEMAPHORE_HANDLE: vk::ExternalSemaphoreHandleTypeFlags = vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32;
const EXTENSIONS: [&CStr; 2] = [khr::external_memory_win32::NAME, khr::external_semaphore_win32::NAME];

fn vk_error(result: vk::Result) -> GpuError {
    GpuError::Device(format!("Vulkan CUDA interop: {result:?}"))
}

/// Requests the two optional Win32 handle extensions in addition to everything wgpu selected.
pub(super) fn open_device(
    adapter: &wgpu::Adapter,
    info: &wgpu::AdapterInfo,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Option<(wgpu::Device, wgpu::Queue)> {
    if info.backend != wgpu::Backend::Vulkan || info.vendor != 0x10de {
        return None;
    }
    // SAFETY: the extended device uses this adapter and the same descriptor passed to wgpu.
    // wgpu-hal constructs the feature chain itself, including the adapter's timeline feature.
    let opened = unsafe {
        let hal = adapter.as_hal::<Vulkan>()?;
        let instance = hal.shared_instance();
        if instance.instance_api_version() < vk::API_VERSION_1_2
            || !EXTENSIONS
                .iter()
                .all(|extension| hal.physical_device_capabilities().supports_extension(extension))
        {
            return None;
        }
        let physical = hal.raw_physical_device();
        if instance
            .raw_instance()
            .get_physical_device_properties(physical)
            .api_version
            < vk::API_VERSION_1_2
        {
            return None;
        }
        let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut timeline);
        instance
            .raw_instance()
            .get_physical_device_features2(physical, &mut features);
        if timeline.timeline_semaphore == vk::FALSE {
            return None;
        }
        hal.open_with_callback(
            desc.required_features,
            &desc.required_limits,
            &desc.memory_hints,
            Some(Box::new(|args| {
                for extension in EXTENSIONS {
                    if !args.extensions.contains(&extension) {
                        args.extensions.push(extension);
                    }
                }
            })),
        )
        .ok()?
    };
    unsafe { adapter.create_device_from_hal::<Vulkan>(opened, desc).ok() }
}

/// Borrowed handle values, valid while the exporting buffer is alive. CUDA imports this
/// allocation with its dedicated flag and maps `frame_bytes` at offset zero.
#[derive(Clone, Copy, Debug)]
pub struct CudaInteropDescriptor {
    pub memory_handle: usize,
    pub semaphore_handle: usize,
    pub allocation_size: u64,
    pub frame_bytes: u64,
    pub device_uuid: [u8; 16],
}

struct Allocation {
    raw_device: ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    timeline: vk::Semaphore,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: all are owned handles (null is allowed for partial construction). The
        // enclosing SharedBuffer waits for its last Vulkan submission before reaching here.
        unsafe {
            self.raw_device.destroy_semaphore(self.timeline, None);
            self.raw_device.destroy_buffer(self.buffer, None);
            self.raw_device.free_memory(self.memory, None);
        }
    }
}

pub struct SharedBuffer {
    descriptor: CudaInteropDescriptor,
    _memory_handle: OwnedHandle,
    _semaphore_handle: OwnedHandle,
    allocation: Allocation,
    // Keeps the Vulkan device alive through Allocation's drop.
    device: wgpu::Device,
    family: u32,
    last_ready: u64,
    last_submit: Option<wgpu::SubmissionIndex>,
}

impl SharedBuffer {
    pub fn new(context: &GpuContext, bytes: u64) -> Result<Self, GpuError> {
        if bytes == 0 || bytes % wgpu::COPY_BUFFER_ALIGNMENT != 0 {
            return Err(GpuError::Size(
                "Vulkan CUDA interop needs a nonempty, word-aligned frame",
            ));
        }
        // SAFETY: the owned wgpu device outlives the raw handles. All extension calls follow
        // the handle-type capability checks and objects use the selected physical device.
        unsafe {
            let hal = context
                .device
                .as_hal::<Vulkan>()
                .ok_or_else(|| GpuError::Unavailable("CUDA sharing requires Vulkan".into()))?;
            if !EXTENSIONS
                .iter()
                .all(|extension| hal.enabled_device_extensions().contains(extension))
            {
                return Err(GpuError::Unavailable(
                    "the Vulkan device has no Win32 external memory or semaphore support".into(),
                ));
            }
            let instance = hal.shared_instance().raw_instance();
            let physical = hal.raw_physical_device();
            let raw = hal.raw_device();
            let mut buffer_properties = vk::ExternalBufferProperties::default();
            let usage = vk::BufferUsageFlags::TRANSFER_DST;
            instance.get_physical_device_external_buffer_properties(
                physical,
                &vk::PhysicalDeviceExternalBufferInfo::default()
                    .usage(usage)
                    .handle_type(MEMORY_HANDLE),
                &mut buffer_properties,
            );
            let mut timeline_type = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let mut semaphore_properties = vk::ExternalSemaphoreProperties::default();
            instance.get_physical_device_external_semaphore_properties(
                physical,
                &vk::PhysicalDeviceExternalSemaphoreInfo::default()
                    .handle_type(SEMAPHORE_HANDLE)
                    .push_next(&mut timeline_type),
                &mut semaphore_properties,
            );
            if !buffer_properties
                .external_memory_properties
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
                || !semaphore_properties
                    .external_semaphore_features
                    .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
            {
                return Err(GpuError::Unavailable(
                    "the Vulkan adapter cannot export a buffer and a timeline semaphore to CUDA".into(),
                ));
            }

            let mut export_buffer = vk::ExternalMemoryBufferCreateInfo::default().handle_types(MEMORY_HANDLE);
            let buffer = raw
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(bytes)
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .push_next(&mut export_buffer),
                    None,
                )
                .map_err(vk_error)?;
            let mut allocation = Allocation {
                raw_device: raw.clone(),
                buffer,
                memory: vk::DeviceMemory::null(),
                timeline: vk::Semaphore::null(),
            };
            let requirements = raw.get_buffer_memory_requirements(buffer);
            let types = instance.get_physical_device_memory_properties(physical);
            let memory_type = (0..types.memory_type_count)
                .find(|&i| {
                    requirements.memory_type_bits & (1 << i) != 0
                        && types.memory_types[i as usize]
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .ok_or_else(|| {
                    GpuError::Unavailable("the CUDA export buffer has no device-local memory type".into())
                })?;
            let mut export_memory = vk::ExportMemoryAllocateInfo::default().handle_types(MEMORY_HANDLE);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            allocation.memory = raw
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(requirements.size)
                        .memory_type_index(memory_type)
                        .push_next(&mut export_memory)
                        .push_next(&mut dedicated),
                    None,
                )
                .map_err(vk_error)?;
            raw.bind_buffer_memory(buffer, allocation.memory, 0).map_err(vk_error)?;

            let mut export_sem = vk::ExportSemaphoreCreateInfo::default().handle_types(SEMAPHORE_HANDLE);
            allocation.timeline = raw
                .create_semaphore(
                    &vk::SemaphoreCreateInfo::default()
                        .push_next(&mut timeline_type)
                        .push_next(&mut export_sem),
                    None,
                )
                .map_err(vk_error)?;
            let memory_handle = khr::external_memory_win32::Device::new(instance, raw)
                .get_memory_win32_handle(
                    &vk::MemoryGetWin32HandleInfoKHR::default()
                        .memory(allocation.memory)
                        .handle_type(MEMORY_HANDLE),
                )
                .map_err(vk_error)?;
            let memory_handle = OwnedHandle::from_raw_handle(memory_handle as _);
            let semaphore_handle = khr::external_semaphore_win32::Device::new(instance, raw)
                .get_semaphore_win32_handle(
                    &vk::SemaphoreGetWin32HandleInfoKHR::default()
                        .semaphore(allocation.timeline)
                        .handle_type(SEMAPHORE_HANDLE),
                )
                .map_err(vk_error)?;
            let semaphore_handle = OwnedHandle::from_raw_handle(semaphore_handle as _);
            let mut identity = vk::PhysicalDeviceIDProperties::default();
            instance.get_physical_device_properties2(
                physical,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut identity),
            );
            let descriptor = CudaInteropDescriptor {
                memory_handle: memory_handle.as_raw_handle() as usize,
                semaphore_handle: semaphore_handle.as_raw_handle() as usize,
                allocation_size: requirements.size,
                frame_bytes: bytes,
                device_uuid: identity.device_uuid,
            };
            Ok(Self {
                descriptor,
                _memory_handle: memory_handle,
                _semaphore_handle: semaphore_handle,
                allocation,
                device: context.device.clone(),
                family: hal.queue_family_index(),
                last_ready: 0,
                last_submit: None,
            })
        }
    }

    pub fn descriptor(&self) -> CudaInteropDescriptor {
        self.descriptor
    }

    /// The projector supplies its output and its owning context. Publish only after the CUDA
    /// consumer has imported both handles. A failed consumer must retire this buffer.
    pub(crate) fn copy_from(&mut self, context: &GpuContext, source: &wgpu::Buffer) -> Result<u64, GpuError> {
        if context.device != self.device || source.size() < self.descriptor.frame_bytes {
            return Err(GpuError::Size(
                "the CUDA export buffer and projected frame do not match",
            ));
        }
        let ready = if self.last_ready == 0 {
            1
        } else {
            // The consumer synchronizes its CUDA stream before returning the NVENC slot.
            // A failed/cancelled consumer may never signal done. Do not enqueue a wait
            // for that value, which would otherwise also block unrelated jobs on this queue.
            // SAFETY: this is the live timeline owned by this Vulkan device.
            let completed = unsafe {
                self.allocation
                    .raw_device
                    .get_semaphore_counter_value(self.allocation.timeline)
            }
            .map_err(vk_error)?;
            if completed <= self.last_ready {
                return Err(GpuError::Device(
                    "CUDA has not released the previous projected frame".into(),
                ));
            }
            self.last_ready
                .checked_add(2)
                .filter(|v| *v < u64::MAX)
                .ok_or(GpuError::Size("CUDA frame timeline exhausted"))?
        };
        let mut transition = self.device.create_command_encoder(&Default::default());
        transition.transition_resources(
            std::iter::once(wgpu::BufferTransition {
                buffer: source,
                state: wgpu::BufferUses::COPY_SRC,
            }),
            std::iter::empty(),
        );
        let mut copy = self.device.create_command_encoder(&Default::default());
        // SAFETY: both encoders are submitted as a single ordered batch. The first sets and
        // tracks the projector buffer's transfer-read use and lifetime with wgpu. The second
        // records directly into the same Vulkan device for the external allocation we own.
        unsafe {
            let source_guard = source
                .as_hal::<Vulkan>()
                .ok_or_else(|| GpuError::Device("projector buffer is not on Vulkan".into()))?;
            let src = source_guard.raw_handle();
            drop(source_guard);
            copy.as_hal_mut::<Vulkan, _, _>(|encoder| {
                let cmd = encoder
                    .ok_or_else(|| GpuError::Device("cannot record the CUDA frame transfer".into()))?
                    .raw_handle();
                let raw = &self.allocation.raw_device;
                let barrier = vk::BufferMemoryBarrier::default()
                    .buffer(self.allocation.buffer)
                    .size(vk::WHOLE_SIZE);
                if self.last_ready != 0 {
                    let acquire = barrier
                        .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                        .dst_queue_family_index(self.family)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                    raw.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[acquire],
                        &[],
                    );
                }
                raw.cmd_copy_buffer(
                    cmd,
                    src,
                    self.allocation.buffer,
                    &[vk::BufferCopy::default().size(self.descriptor.frame_bytes)],
                );
                let release = barrier
                    .src_queue_family_index(self.family)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE);
                raw.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[release],
                    &[],
                );
                Ok::<_, GpuError>(())
            })?;
        }
        let commands = [transition.finish(), copy.finish()];
        // The HAL hooks apply to the next queue submission. A concurrent submit is allowed
        // to absorb a wait (it still gates subsequent work), but a ready signal must never
        // precede the copy. Stage it only after submitting the release, then flush it.
        // SAFETY: the queue belongs to this context; semaphore lives through last_submit.
        if self.last_ready != 0 {
            let queue = unsafe { context.queue.as_hal::<Vulkan>() }.expect("the shared buffer was created on Vulkan");
            queue.add_wait_semaphore(
                self.allocation.timeline,
                Some(ready - 1),
                vk::PipelineStageFlags::ALL_COMMANDS,
            );
        }
        self.last_submit = Some(context.queue.submit(commands));
        {
            let queue = unsafe { context.queue.as_hal::<Vulkan>() }.expect("the shared buffer was created on Vulkan");
            queue.add_signal_semaphore(self.allocation.timeline, Some(ready));
        }
        self.last_submit = Some(context.queue.submit([]));
        self.last_ready = ready;
        Ok(ready)
    }
}

impl Drop for SharedBuffer {
    fn drop(&mut self) {
        if let Some(index) = self.last_submit.take() {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            });
        }
    }
}
