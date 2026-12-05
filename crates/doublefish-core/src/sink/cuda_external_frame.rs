//! A Vulkan projector's single dedicated buffer imported into the NVENC primary CUDA context.
//! Win32 NT handles remain owned by the Vulkan exporter. CUDA holds independent references after
//! import. The shared buffer is only a transfer source; the encoder owns its registered input slots.

use std::sync::OnceLock;

use doublefish_gpu::CudaInteropDescriptor;

use super::nvenc_native::{cuda_address, CudaDriver, CudaScope};
use super::video_sink::VideoSinkError;

// Windows x64 CUDA driver ABI (cuda.h). Only the Win32 handle and timeline fence variants are used.
#[repr(C)]
#[derive(Default)]
struct MemoryHandle {
    handle_type: u32,
    handle: usize,
    name: usize,
    size: u64,
    flags: u32,
    reserved: [u32; 16],
}

#[repr(C)]
#[derive(Default)]
struct BufferMapping {
    offset: u64,
    size: u64,
    flags: u32,
    reserved: [u32; 16],
}

#[repr(C)]
#[derive(Default)]
struct SemaphoreHandle {
    handle_type: u32,
    handle: usize,
    name: usize,
    flags: u32,
    reserved: [u32; 16],
}

// CUDA_EXTERNAL_SEMAPHORE_{WAIT,SIGNAL}_PARAMS both reserve 72 bytes for their inner params.
// For a timeline semaphore the only active field, params.fence.value, starts at offset zero.
#[repr(C)]
#[derive(Default)]
struct FenceParams {
    value: u64,
    unused_params: [u32; 16],
    flags: u32,
    reserved: [u32; 16],
}

const _: () = {
    assert!(size_of::<MemoryHandle>() == 104 && std::mem::offset_of!(MemoryHandle, size) == 24);
    assert!(size_of::<BufferMapping>() == 88);
    assert!(size_of::<SemaphoreHandle>() == 96 && std::mem::offset_of!(SemaphoreHandle, flags) == 24);
    assert!(size_of::<FenceParams>() == 144 && std::mem::offset_of!(FenceParams, flags) == 72);
};

type SemaphoreOp = unsafe extern "system" fn(*const usize, *const FenceParams, u32, usize) -> i32;

struct ExternalApi {
    device_uuid: unsafe extern "system" fn(*mut [u8; 16], i32) -> i32,
    import_memory: unsafe extern "system" fn(*mut usize, *const MemoryHandle) -> i32,
    map_buffer: unsafe extern "system" fn(*mut u64, usize, *const BufferMapping) -> i32,
    destroy_memory: unsafe extern "system" fn(usize) -> i32,
    import_semaphore: unsafe extern "system" fn(*mut usize, *const SemaphoreHandle) -> i32,
    destroy_semaphore: unsafe extern "system" fn(usize) -> i32,
    wait: SemaphoreOp,
    signal: SemaphoreOp,
    create_stream: unsafe extern "system" fn(*mut usize, u32) -> i32,
    synchronize: unsafe extern "system" fn(usize) -> i32,
    destroy_stream: unsafe extern "system" fn(usize) -> i32,
    copy: unsafe extern "system" fn(u64, u64, usize, usize) -> i32,
}

impl ExternalApi {
    fn load() -> Result<&'static Self, VideoSinkError> {
        // An older display driver can still open the ordinary NVENC sink without any of these symbols.
        static API: OnceLock<Result<ExternalApi, String>> = OnceLock::new();
        macro_rules! entry {
            ($name:literal) => {
                // SAFETY: the named CUDA driver entry point has the field's signature.
                unsafe { std::mem::transmute::<usize, _>(cuda_address($name)?) }
            };
        }
        API.get_or_init(|| {
            Ok(Self {
                device_uuid: entry!(c"cuDeviceGetUuid_v2"),
                import_memory: entry!(c"cuImportExternalMemory"),
                map_buffer: entry!(c"cuExternalMemoryGetMappedBuffer"),
                destroy_memory: entry!(c"cuDestroyExternalMemory"),
                import_semaphore: entry!(c"cuImportExternalSemaphore"),
                destroy_semaphore: entry!(c"cuDestroyExternalSemaphore"),
                wait: entry!(c"cuWaitExternalSemaphoresAsync"),
                signal: entry!(c"cuSignalExternalSemaphoresAsync"),
                create_stream: entry!(c"cuStreamCreate"),
                synchronize: entry!(c"cuStreamSynchronize"),
                destroy_stream: entry!(c"cuStreamDestroy_v2"),
                copy: entry!(c"cuMemcpyDtoDAsync_v2"),
            })
        })
        .as_ref()
        .map_err(|message| VideoSinkError::NotSupported(message.clone()))
    }
}

pub(super) struct CudaExternalFrame {
    driver: &'static CudaDriver,
    api: &'static ExternalApi,
    context: usize,
    stream: usize,
    memory: usize,
    pointer: u64,
    semaphore: usize,
    frame_bytes: usize,
    next_ready: u64,
}

impl CudaExternalFrame {
    pub(super) fn import(
        driver: &'static CudaDriver,
        context: usize,
        device: i32,
        frame_bytes: usize,
        surface: &CudaInteropDescriptor,
    ) -> Result<Self, VideoSinkError> {
        if surface.frame_bytes != frame_bytes as u64
            || surface.frame_bytes > surface.allocation_size
            || surface.memory_handle == 0
            || surface.semaphore_handle == 0
        {
            return Err(VideoSinkError::Argument(
                "The Vulkan surface does not describe this encoder's frame.".into(),
            ));
        }
        let api = ExternalApi::load()?;
        let _scope = CudaScope::new(driver, context)?;
        let mut uuid = [0; 16];
        // SAFETY: uuid is a writable CUuuid and device is the one retained by the sink.
        CudaDriver::check(unsafe { (api.device_uuid)(&mut uuid, device) }, "cuDeviceGetUuid_v2")?;
        if uuid != surface.device_uuid {
            return Err(VideoSinkError::NotSupported(
                "Vulkan projection and NVENC use different physical GPUs.".into(),
            ));
        }
        let mut input = Self {
            api,
            driver,
            context,
            stream: 0,
            memory: 0,
            pointer: 0,
            semaphore: 0,
            frame_bytes,
            next_ready: 1,
        };
        let memory = MemoryHandle {
            handle_type: 2, // CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32
            handle: surface.memory_handle,
            size: surface.allocation_size,
            flags: 1, // CUDA_EXTERNAL_MEMORY_DEDICATED
            ..Default::default()
        };
        let mapping = BufferMapping {
            size: surface.frame_bytes,
            ..Default::default()
        };
        let semaphore = SemaphoreHandle {
            handle_type: 10, // CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_WIN32
            handle: surface.semaphore_handle,
            ..Default::default()
        };
        // SAFETY: both handles were exported by the matching Vulkan device, the buffer is bound at offset
        // zero, and all driver resource handles below are owned by input as soon as each call succeeds.
        unsafe {
            let mut memory_object = 0;
            CudaDriver::check(
                (api.import_memory)(&mut memory_object, &memory),
                "cuImportExternalMemory",
            )?;
            input.memory = memory_object;
            let mut pointer = 0;
            CudaDriver::check(
                (api.map_buffer)(&mut pointer, input.memory, &mapping),
                "cuExternalMemoryGetMappedBuffer",
            )?;
            input.pointer = pointer;
            let mut semaphore_object = 0;
            CudaDriver::check(
                (api.import_semaphore)(&mut semaphore_object, &semaphore),
                "cuImportExternalSemaphore",
            )?;
            input.semaphore = semaphore_object;
            let mut stream = 0;
            CudaDriver::check((api.create_stream)(&mut stream, 1), "cuStreamCreate(non-blocking)")?;
            input.stream = stream;
        }
        Ok(input)
    }

    /// The sink calls this with its primary context current and a free, registered NVENC slot. GPU-side
    /// wait, copy and release are ordered on a private stream. Synchronizing before NVENC maps the slot
    /// also guarantees the producer can reacquire the shared buffer when submission succeeds.
    pub(super) fn copy_to(&mut self, destination: u64, ready: u64) -> Result<(), VideoSinkError> {
        if ready != self.next_ready || ready > u64::MAX - 2 {
            return Err(VideoSinkError::InvalidOperation(
                "Unexpected Vulkan frame timeline value.".into(),
            ));
        }
        let wait = FenceParams {
            value: ready,
            ..Default::default()
        };
        let release = FenceParams {
            value: ready + 1,
            ..Default::default()
        };
        // SAFETY: both ranges are in this context and contain frame_bytes; the producer has submitted a
        // signal for ready, and will not write again until ready+1. No driver operation uses host pixels.
        unsafe {
            CudaDriver::check(
                (self.api.wait)(&self.semaphore, &wait, 1, self.stream),
                "cuWaitExternalSemaphoresAsync",
            )?;
            let transfer = CudaDriver::check(
                (self.api.copy)(destination, self.pointer, self.frame_bytes, self.stream),
                "cuMemcpyDtoDAsync",
            )
            .and_then(|()| {
                CudaDriver::check(
                    (self.api.signal)(&self.semaphore, &release, 1, self.stream),
                    "cuSignalExternalSemaphoresAsync",
                )
            });
            // Drain even on a failure after the wait was queued, before either owner starts teardown.
            let drained = CudaDriver::check((self.api.synchronize)(self.stream), "cuStreamSynchronize");
            transfer.and(drained)?;
        }
        self.next_ready = ready + 2;
        Ok(())
    }
}

impl Drop for CudaExternalFrame {
    fn drop(&mut self) {
        let Ok(_scope) = CudaScope::new(self.driver, self.context) else {
            return;
        };
        // SAFETY: also used to roll back partial imports. Drain pending operations before releasing
        // their semaphores, mapped pointer and allocation. The sink still retains this primary context.
        unsafe {
            if self.stream != 0 {
                (self.api.synchronize)(self.stream);
                (self.api.destroy_stream)(self.stream);
            }
            if self.semaphore != 0 {
                (self.api.destroy_semaphore)(self.semaphore);
            }
            if self.pointer != 0 {
                (self.driver.cuMemFree_v2)(self.pointer);
            }
            if self.memory != 0 {
                (self.api.destroy_memory)(self.memory);
            }
        }
    }
}
