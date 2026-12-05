//! The compiled CUDA program and device allocations used by the Windows NVDEC preview decoder.
//!
//! The decoded pictures of NVDEC are surfaces of a CUDA context, so the preview kernel that reads
//! them runs in that context. To regenerate `nvdec_preview_rgb24.ptx`, compile `PreviewRgb24.cu`
//! with NVRTC from CUDA 12.8.93 using `--gpu-architecture=compute_52` and `--fmad=false`. Use
//! `PreviewRgb24.cu` as the NVRTC program name and save `nvrtcGetPTX` output without its trailing NUL.
//!
//! The CUDA driver (`nvcuda.dll`, part of the NVIDIA display driver) is loaded at run time from
//! the system folder, as `sink/nvenc_native.rs` loads it for the encoder; that file's driver table
//! is private to the sink and has no module entry points, so this file binds the few it needs.

use std::ffi::{c_void, CStr};
use std::sync::OnceLock;

use super::nvdec_native::Library;

/// `BlockSize`.
const BLOCK_SIZE: u32 = 256;

/// The compiled preview program with the terminating NUL required by the CUDA driver loader.
pub(super) const PREVIEW_RGB24: &CStr = match CStr::from_bytes_with_nul(concat!(include_str!("nvdec_preview_rgb24.ptx"), "\0").as_bytes()) {
    Ok(image) => image,
    Err(_) => panic!("the program text holds a zero byte"),
};

/// The entry points of the CUDA driver API that the C# `Driver` class imports and this file calls.
#[allow(non_snake_case)]
struct Driver {
    cuInit: unsafe extern "system" fn(flags: u32) -> i32,
    cuDeviceGet: unsafe extern "system" fn(device: *mut i32, ordinal: i32) -> i32,
    cuDevicePrimaryCtxRetain: unsafe extern "system" fn(context: *mut usize, device: i32) -> i32,
    cuDevicePrimaryCtxRelease_v2: unsafe extern "system" fn(device: i32) -> i32,
    cuCtxPushCurrent_v2: unsafe extern "system" fn(context: usize) -> i32,
    cuCtxPopCurrent_v2: unsafe extern "system" fn(context: *mut usize) -> i32,
    cuModuleLoadData: unsafe extern "system" fn(module: *mut usize, image: *const u8) -> i32,
    cuModuleUnload: unsafe extern "system" fn(module: usize) -> i32,
    cuModuleGetFunction: unsafe extern "system" fn(function: *mut usize, module: usize, name: *const u8) -> i32,
    cuMemAlloc_v2: unsafe extern "system" fn(address: *mut u64, bytes: usize) -> i32,
    cuMemFree_v2: unsafe extern "system" fn(address: u64) -> i32,
    cuMemcpyHtoD_v2: unsafe extern "system" fn(destination: u64, source: *const c_void, bytes: usize) -> i32,
    cuMemcpyDtoH_v2: unsafe extern "system" fn(destination: *mut c_void, source: u64, bytes: usize) -> i32,
    #[allow(clippy::type_complexity)]
    cuLaunchKernel: unsafe extern "system" fn(
        function: usize,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_memory: u32,
        stream: usize,
        arguments: *mut *mut c_void,
        extra: usize,
    ) -> i32,
}

impl Driver {
    /// The driver, loaded on first use; `None` where the C# catches `IsDriverUnavailable`.
    ///
    /// .NET binds each imported function at its first call; here they are bound together, so a
    /// driver that lacks one of them is unavailable as a whole.
    fn get() -> Option<&'static Driver> {
        static LIBRARY: Library = Library::new(c"nvcuda.dll");
        static DRIVER: OnceLock<Result<Driver, String>> = OnceLock::new();
        macro_rules! entry {
            ($name:literal) => {
                // SAFETY: the address of the function of this name, which has the signature of the field it fills.
                unsafe { std::mem::transmute::<usize, _>(LIBRARY.address($name)?) }
            };
        }

        DRIVER
            .get_or_init(|| {
                Ok(Driver {
                    cuInit: entry!(c"cuInit"),
                    cuDeviceGet: entry!(c"cuDeviceGet"),
                    cuDevicePrimaryCtxRetain: entry!(c"cuDevicePrimaryCtxRetain"),
                    cuDevicePrimaryCtxRelease_v2: entry!(c"cuDevicePrimaryCtxRelease_v2"),
                    cuCtxPushCurrent_v2: entry!(c"cuCtxPushCurrent_v2"),
                    cuCtxPopCurrent_v2: entry!(c"cuCtxPopCurrent_v2"),
                    cuModuleLoadData: entry!(c"cuModuleLoadData"),
                    cuModuleUnload: entry!(c"cuModuleUnload"),
                    cuModuleGetFunction: entry!(c"cuModuleGetFunction"),
                    cuMemAlloc_v2: entry!(c"cuMemAlloc_v2"),
                    cuMemFree_v2: entry!(c"cuMemFree_v2"),
                    cuMemcpyHtoD_v2: entry!(c"cuMemcpyHtoD_v2"),
                    cuMemcpyDtoH_v2: entry!(c"cuMemcpyDtoH_v2"),
                    cuLaunchKernel: entry!(c"cuLaunchKernel"),
                })
            })
            .as_ref()
            .ok()
    }
}

/// `CanUseDriver`: the processor choice of the calling thread (`crate::gpu`), which the C# keeps
/// in `CudaProgram.Processor`, and this engine's switch `DOUBLEFISH_GPU=0`. (The C# also asks for
/// Windows and a 64-bit process; this file is compiled for nothing else.)
fn can_use_driver() -> bool {
    !crate::gpu::processor_selection().use_cpu && std::env::var(crate::gpu::SWITCH_VARIABLE).ok().as_deref() != Some("0")
}

/// A compiled CUDA program and its device allocations. Use a context scope for each synchronous
/// operation. Dropping it is `Dispose`.
pub(super) struct CudaProgram {
    driver: &'static Driver,
    device: i32,
    context: usize,
    buffers: Vec<u64>,
    module: usize,
}

impl CudaProgram {
    /// `TryLoad(resourceName)`: the program of `image` on the device, or `None` without a usable
    /// driver or device. (The C# selects a device ordinal with the processor choice; this engine's
    /// choice has none, so it is the first device, the C#'s default.)
    pub(super) fn try_load(image: &CStr) -> Option<CudaProgram> {
        if !can_use_driver() {
            return None;
        }

        let driver = Driver::get()?;
        let (mut device, mut context) = (0_i32, 0_usize);
        // SAFETY: places for the device and the context; the three calls are the documented start of the driver API.
        unsafe {
            if (driver.cuInit)(0) != 0
                || (driver.cuDeviceGet)(&raw mut device, 0) != 0
                || (driver.cuDevicePrimaryCtxRetain)(&raw mut context, device) != 0
            {
                return None;
            }
        }

        // Dropping the candidate releases the context, as the C# `finally` does.
        let mut candidate = CudaProgram { driver, device, context, buffers: Vec::new(), module: 0 };
        {
            let scope = candidate.activate();
            let mut module = 0_usize;
            // SAFETY: the context is current; the image is a NUL-terminated program text.
            if !scope.active() || unsafe { (driver.cuModuleLoadData)(&raw mut module, image.as_ptr().cast()) } != 0 {
                return None;
            }

            candidate.module = module;
        }

        Some(candidate)
    }

    /// `Activate()`: makes the context current for the calling thread until the scope is dropped.
    pub(super) fn activate(&self) -> ContextScope {
        // SAFETY: the context retained in `try_load`.
        ContextScope { driver: self.driver, active: unsafe { (self.driver.cuCtxPushCurrent_v2)(self.context) } == 0 }
    }

    /// `TryKernel(name, out function)`.
    pub(super) fn try_kernel(&self, name: &CStr) -> Option<usize> {
        let mut function = 0_usize;
        // SAFETY: the loaded module, a NUL-terminated name and a place for the function.
        (unsafe { (self.driver.cuModuleGetFunction)(&raw mut function, self.module, name.as_ptr().cast()) } == 0).then_some(function)
    }

    /// `TryAllocate(byteCount, out buffer)`; the buffer is freed with the program.
    pub(super) fn try_allocate(&mut self, byte_count: i32) -> Option<u64> {
        let mut buffer = 0_u64;
        // `(nuint)byteCount` of the C#.
        // SAFETY: a place for the address; the context is current (the caller holds a scope).
        if unsafe { (self.driver.cuMemAlloc_v2)(&raw mut buffer, byte_count as isize as usize) } != 0 {
            return None;
        }

        self.buffers.push(buffer);
        Some(buffer)
    }

    /// `TryUpload(destination, data, 0, byteCount)` for the whole of `data`.
    pub(super) fn try_upload<T: Copy>(&self, destination: u64, data: &[T]) -> bool {
        // SAFETY: `data` is readable for its size; the destination was allocated for at least as much.
        unsafe { (self.driver.cuMemcpyHtoD_v2)(destination, data.as_ptr().cast(), std::mem::size_of_val(data)) == 0 }
    }

    /// `TryDownload(data, 0, data.Length, source)`.
    pub(super) fn try_download(&self, data: &mut [u8], source: u64) -> bool {
        // The synchronous copy waits for the program's kernels in the same driver stream.
        // SAFETY: `data` is writable for its length; the source was allocated for at least as much.
        unsafe { (self.driver.cuMemcpyDtoH_v2)(data.as_mut_ptr().cast(), source, data.len()) == 0 }
    }

    /// `TryLaunch(function, items, arguments)`.
    ///
    /// # Safety
    /// Every argument must point to a value of the type the kernel declares at that position, and
    /// the device addresses among them must be valid for what the kernel reads and writes.
    pub(super) unsafe fn try_launch(&self, function: usize, items: i32, arguments: &mut [*mut c_void]) -> bool {
        let blocks = (items as u32).wrapping_add(BLOCK_SIZE - 1) / BLOCK_SIZE;
        // SAFETY: the caller's promise; a function of the loaded module.
        unsafe { (self.driver.cuLaunchKernel)(function, blocks, 1, 1, BLOCK_SIZE, 1, 1, 0, 0, arguments.as_mut_ptr(), 0) == 0 }
    }
}

impl Drop for CudaProgram {
    fn drop(&mut self) {
        {
            let scope = self.activate();
            if scope.active() {
                for &buffer in &self.buffers {
                    // SAFETY: an address `cuMemAlloc_v2` returned, freed once.
                    unsafe { (self.driver.cuMemFree_v2)(buffer) };
                }

                if self.module != 0 {
                    // SAFETY: the module loaded in `try_load`, unloaded once.
                    unsafe { (self.driver.cuModuleUnload)(self.module) };
                }
            }
        }

        // SAFETY: the device whose primary context was retained in `try_load`.
        unsafe { (self.driver.cuDevicePrimaryCtxRelease_v2)(self.device) };
    }
}

/// `CudaProgram.ContextScope`.
pub(super) struct ContextScope {
    driver: &'static Driver,
    active: bool,
}

impl ContextScope {
    /// `Active`.
    pub(super) fn active(&self) -> bool {
        self.active
    }
}

impl Drop for ContextScope {
    fn drop(&mut self) {
        if self.active {
            let mut popped = 0_usize;
            // SAFETY: pops the context pushed in `activate` on this thread.
            unsafe { (self.driver.cuCtxPopCurrent_v2)(&raw mut popped) };
        }
    }
}
