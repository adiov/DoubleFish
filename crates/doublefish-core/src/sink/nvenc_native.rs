//! Port of `src/DoubleFish.Core/Sink/NvencNative.cs`. Windows only.
//!
//! Notice: the names, numeric values and structure field offsets declared in this file follow two public
//! NVIDIA interfaces: the Video Codec SDK header nvEncodeAPI.h (API version 12.1) for the encoder, and the
//! CUDA driver API (cuda.h) for the nvcuda.dll entry points. Both libraries are installed with the NVIDIA
//! display driver. The declarations were written for this project against those interfaces; no NVIDIA source
//! file or binary is included here.
//!
//! Both libraries are loaded at run time from the system folder (`LoadLibraryExA`, `GetProcAddress`), where the
//! C# has `DllImport` with `DllImportSearchPath.System32`; see `support/cmath.rs` for why nothing is imported
//! at link time. A library or an entry point that is missing is an error text, which the sink turns into its
//! "not available on this machine" failure.
//!
//! As in the C#, the SDK's structures are zero-filled blocks, larger than the SDK's, written at field offsets;
//! only the fields this sink uses are named. Layouts follow the public SDK header nvEncodeAPI.h (12.1).

// Declared as the C# declares them; not every constant is used by the sink.
#![allow(dead_code)]

use std::ffi::{c_void, CStr};
use std::sync::OnceLock;

use super::video_sink::VideoSinkError;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExA(name: *const u8, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
}

const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
static CUDA_LIBRARY: Library = Library::new(c"nvcuda.dll");

pub(super) fn cuda_address(name: &CStr) -> Result<usize, String> {
    CUDA_LIBRARY.address(name)
}

/// A library of the display driver, loaded once and kept.
struct Library {
    name: &'static CStr,
    module: OnceLock<usize>,
}

impl Library {
    const fn new(name: &'static CStr) -> Library {
        Library { name, module: OnceLock::new() }
    }

    /// The address of an entry point; the error is what .NET's `DllNotFoundException` or
    /// `EntryPointNotFoundException` would say.
    fn address(&self, entry_point: &CStr) -> Result<usize, String> {
        // SAFETY: a NUL-terminated name; the library stays loaded for the life of the process.
        let module = *self.module.get_or_init(|| unsafe { LoadLibraryExA(self.name.as_ptr().cast(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) } as usize);
        if module == 0 {
            return Err(format!("Unable to load DLL '{}' or one of its dependencies.", self.name.to_string_lossy()));
        }

        // SAFETY: a valid module handle and a NUL-terminated name.
        let address = unsafe { GetProcAddress(module as *mut c_void, entry_point.as_ptr().cast()) } as usize;
        if address == 0 {
            return Err(format!("Unable to find an entry point named '{}' in DLL '{}'.", entry_point.to_string_lossy(), self.name.to_string_lossy()));
        }

        Ok(address)
    }
}

/// The few entry points of the CUDA driver API (nvcuda.dll, part of the display driver) the sink needs: a context
/// for the encoder, device buffers, page-locked host buffers and host-to-device copies.
///
/// Not ported: `cuModuleLoadData`, `cuModuleUnload`, `cuModuleGetFunction` and `cuLaunchKernel`, which the C#
/// declares for the producers of frames on the device (its tests and bench); the Rust engine's kernels run on wgpu.
#[allow(non_snake_case)]
pub(crate) struct CudaDriver {
    pub(crate) cuInit: unsafe extern "system" fn(flags: u32) -> i32,
    pub(crate) cuDeviceGet: unsafe extern "system" fn(device: *mut i32, ordinal: i32) -> i32,
    pub(crate) cuDevicePrimaryCtxRetain: unsafe extern "system" fn(context: *mut usize, device: i32) -> i32,
    pub(crate) cuDevicePrimaryCtxRelease_v2: unsafe extern "system" fn(device: i32) -> i32,
    pub(crate) cuCtxPushCurrent_v2: unsafe extern "system" fn(context: usize) -> i32,
    pub(crate) cuCtxPopCurrent_v2: unsafe extern "system" fn(context: *mut usize) -> i32,
    pub(crate) cuMemAlloc_v2: unsafe extern "system" fn(address: *mut u64, bytes: usize) -> i32,
    pub(crate) cuMemFree_v2: unsafe extern "system" fn(address: u64) -> i32,
    pub(crate) cuMemAllocHost_v2: unsafe extern "system" fn(address: *mut usize, bytes: usize) -> i32,
    pub(crate) cuMemFreeHost: unsafe extern "system" fn(address: usize) -> i32,
    pub(crate) cuMemcpyHtoD_v2: unsafe extern "system" fn(destination: u64, source: *const c_void, bytes: usize) -> i32,
    pub(crate) cuMemcpyDtoD_v2: unsafe extern "system" fn(destination: u64, source: u64, bytes: usize) -> i32,
    pub(crate) cuCtxSynchronize: unsafe extern "system" fn() -> i32,
    pub(crate) cuMemcpyDtoH_v2: unsafe extern "system" fn(destination: *mut c_void, source: u64, bytes: usize) -> i32,
}

impl CudaDriver {
    /// The driver, loaded on first use. The error is the text of the .NET exception the C# catches.
    pub(crate) fn get() -> Result<&'static CudaDriver, String> {
        static DRIVER: OnceLock<Result<CudaDriver, String>> = OnceLock::new();
        macro_rules! entry {
            ($name:literal) => {
                // SAFETY: the address of the function of this name, which has the signature of the field it fills.
                unsafe { std::mem::transmute::<usize, _>(cuda_address($name)?) }
            };
        }

        DRIVER
            .get_or_init(|| {
                Ok(CudaDriver {
                    cuInit: entry!(c"cuInit"),
                    cuDeviceGet: entry!(c"cuDeviceGet"),
                    cuDevicePrimaryCtxRetain: entry!(c"cuDevicePrimaryCtxRetain"),
                    cuDevicePrimaryCtxRelease_v2: entry!(c"cuDevicePrimaryCtxRelease_v2"),
                    cuCtxPushCurrent_v2: entry!(c"cuCtxPushCurrent_v2"),
                    cuCtxPopCurrent_v2: entry!(c"cuCtxPopCurrent_v2"),
                    cuMemAlloc_v2: entry!(c"cuMemAlloc_v2"),
                    cuMemFree_v2: entry!(c"cuMemFree_v2"),
                    cuMemAllocHost_v2: entry!(c"cuMemAllocHost_v2"),
                    cuMemFreeHost: entry!(c"cuMemFreeHost"),
                    cuMemcpyHtoD_v2: entry!(c"cuMemcpyHtoD_v2"),
                    cuMemcpyDtoD_v2: entry!(c"cuMemcpyDtoD_v2"),
                    cuCtxSynchronize: entry!(c"cuCtxSynchronize"),
                    cuMemcpyDtoH_v2: entry!(c"cuMemcpyDtoH_v2"),
                })
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    pub(crate) fn check(status: i32, what: &str) -> Result<(), VideoSinkError> {
        if status != 0 {
            return Err(VideoSinkError::Sink(format!("CUDA: {what} failed with error {status}.")));
        }

        Ok(())
    }
}

/// Makes a context current for the calling thread until dropped (`CudaDriver.Scope`).
pub(crate) struct CudaScope {
    driver: &'static CudaDriver,
}

impl CudaScope {
    pub(crate) fn new(driver: &'static CudaDriver, context: usize) -> Result<CudaScope, VideoSinkError> {
        // SAFETY: a context retained by the caller.
        CudaDriver::check(unsafe { (driver.cuCtxPushCurrent_v2)(context) }, "cuCtxPushCurrent")?;
        Ok(CudaScope { driver })
    }
}

impl Drop for CudaScope {
    fn drop(&mut self) {
        let mut popped = 0_usize;
        // SAFETY: pops the context pushed in `new` on this thread.
        unsafe { (self.driver.cuCtxPopCurrent_v2)(&raw mut popped) };
    }
}

/// `System.Guid`: the layout of a Windows GUID.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Guid {
    pub(crate) data1: u32,
    pub(crate) data2: u16,
    pub(crate) data3: u16,
    pub(crate) data4: [u8; 8],
}

impl Guid {
    /// `new Guid("790CDC88-4522-4d7b-9425-BDA9975F7603")`.
    pub(crate) const fn parse(text: &str) -> Guid {
        const fn digit(byte: u8) -> u64 {
            match byte {
                b'0'..=b'9' => (byte - b'0') as u64,
                b'a'..=b'f' => (byte - b'a' + 10) as u64,
                b'A'..=b'F' => (byte - b'A' + 10) as u64,
                _ => panic!("not a hexadecimal digit"),
            }
        }

        let bytes = text.as_bytes();
        assert!(bytes.len() == 36, "a GUID has 36 characters");
        let (mut high, mut low) = (0_u64, 0_u64);
        let (mut index, mut digits) = (0, 0);
        while index < bytes.len() {
            if bytes[index] != b'-' {
                if digits < 16 {
                    high = (high << 4) | digit(bytes[index]);
                } else {
                    low = (low << 4) | digit(bytes[index]);
                }

                digits += 1;
            }

            index += 1;
        }

        assert!(digits == 32, "a GUID has 32 digits");
        Guid { data1: (high >> 32) as u32, data2: (high >> 16) as u16, data3: high as u16, data4: low.to_be_bytes() }
    }
}

/// The NVIDIA Video Codec SDK encoder interface (nvEncodeAPI64.dll, part of the display driver), declared against
/// API version 12.1.
pub(crate) mod nv_enc {
    use super::*;

    pub(crate) const API_MAJOR: u32 = 12;
    pub(crate) const API_MINOR: u32 = 1;
    pub(crate) const API_VERSION: u32 = API_MAJOR | (API_MINOR << 24);

    pub(crate) const fn struct_version(version: u32, high_bit: bool) -> u32 {
        API_VERSION | (version << 16) | (0x7 << 28) | if high_bit { 1 << 31 } else { 0 }
    }

    // NVENCSTATUS
    pub(crate) const SUCCESS: i32 = 0;
    pub(crate) const NEED_MORE_INPUT: i32 = 17;

    pub(crate) const CODEC_HEVC: Guid = Guid::parse("790CDC88-4522-4d7b-9425-BDA9975F7603");
    pub(crate) const PROFILE_HEVC_MAIN: Guid = Guid::parse("B514C39A-B55B-40FA-878F-F1253B4DFDEC");
    pub(crate) const PROFILE_HEVC_MAIN10: Guid = Guid::parse("FA4D2B6C-3A5B-411A-8018-0A3F5E3C9BE5");
    pub(crate) const PROFILE_HEVC_FREXT: Guid = Guid::parse("51EC32B5-1B4C-453C-9CBD-B616BD621341");

    /// The GUID of preset p1 .. p7. A number outside that range is a panic (the settings are validated first).
    pub(crate) fn preset(number: i32) -> Guid {
        match number {
            1 => Guid::parse("FC0A8D3E-45F8-4CF8-80C7-298871590EBF"),
            2 => Guid::parse("F581CFB8-88D6-4381-93F0-DF13F9C27DAB"),
            3 => Guid::parse("36850110-3A07-441F-94D5-3670631F91F6"),
            4 => Guid::parse("90A7B826-DF06-4862-B9D2-CD6D73A08681"),
            5 => Guid::parse("21C6E6B4-297A-4CBA-998F-B6CBDE72ADE3"),
            6 => Guid::parse("8E75C279-6299-4AB6-8302-0B215A335CF5"),
            7 => Guid::parse("84848C12-6F71-4C13-931B-53E283F57974"),
            _ => panic!("NVENC presets are p1 .. p7."),
        }
    }

    pub(crate) const BUFFER_FORMAT_YUV444_TEN_BIT: u32 = 0x0010_0000; // three planes of 16-bit words, the 10 bits in the high end
    pub(crate) const BUFFER_FORMAT_YUV444: u32 = 0x0000_1000; // three planes of bytes
    pub(crate) const PIC_STRUCT_FRAME: u32 = 1;
    pub(crate) const PIC_FLAG_FORCE_IDR: u32 = 0x2;
    pub(crate) const PIC_FLAG_OUTPUT_SPS_PPS: u32 = 0x4;
    pub(crate) const PIC_FLAG_EOS: u32 = 0x8;
    pub(crate) const DEVICE_TYPE_CUDA: u32 = 1;
    pub(crate) const RESOURCE_TYPE_CUDA_DEVICE_POINTER: u32 = 1;
    pub(crate) const TUNING_HIGH_QUALITY: i32 = 1;
    pub(crate) const TUNING_LOSSLESS: i32 = 4;
    pub(crate) const RATE_CONTROL_CONST_QP: u32 = 0;
    pub(crate) const RATE_CONTROL_VBR: u32 = 1;
    pub(crate) const RATE_CONTROL_CBR: u32 = 2;

    pub(crate) const CAPS_NUM_ENCODER_ENGINES: i32 = 49;
    pub(crate) const CAPS_SUPPORT_YUV444: i32 = 33;
    pub(crate) const CAPS_SUPPORT_TEN_BIT: i32 = 39;
    pub(crate) const CAPS_WIDTH_MAX: i32 = 16;
    pub(crate) const CAPS_HEIGHT_MAX: i32 = 17;

    type Handle = usize;
    type WithParameters = unsafe extern "system" fn(Handle, *mut c_void) -> i32;
    type WithHandle = unsafe extern "system" fn(Handle, Handle) -> i32;

    /// The driver's function table; slots as in NV_ENCODE_API_FUNCTION_LIST (one reserved pointer after slot 32).
    pub(crate) struct Api {
        /// 4096 zero-filled bytes that the driver wrote its functions into.
        table: Box<[u64; 512]>,
        max_supported_version: u32,
    }

    impl Api {
        pub(crate) fn max_supported_version(&self) -> u32 {
            self.max_supported_version
        }

        pub(crate) fn load() -> Result<Api, VideoSinkError> {
            static LIBRARY: Library = Library::new(c"nvEncodeAPI64.dll");
            let unavailable =
                |message: String| VideoSinkError::Sink(format!("The NVIDIA encoder library (nvEncodeAPI64.dll) is not available on this machine: {message}"));
            let get_max_supported_version = LIBRARY.address(c"NvEncodeAPIGetMaxSupportedVersion").map_err(unavailable)?;
            let create_instance = LIBRARY.address(c"NvEncodeAPICreateInstance").map_err(unavailable)?;
            // SAFETY: the addresses of the two exported functions of these names and signatures.
            let (get_max_supported_version, create_instance) = unsafe {
                (
                    std::mem::transmute::<usize, unsafe extern "system" fn(*mut u32) -> i32>(get_max_supported_version),
                    std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void) -> i32>(create_instance),
                )
            };

            let mut max = 0_u32;
            // SAFETY: a place for the version.
            let status = unsafe { get_max_supported_version(&raw mut max) };
            if status != SUCCESS {
                return Err(VideoSinkError::Sink(format!("NVENC: the supported version could not be read (status {status}).")));
            }

            if max < ((API_MAJOR << 4) | API_MINOR) {
                return Err(VideoSinkError::Sink(format!(
                    "NVENC: the display driver supports encoder API {}.{}; {API_MAJOR}.{API_MINOR} is needed.",
                    max >> 4,
                    max & 15
                )));
            }

            let mut table = Box::new([0_u64; 512]);
            table[0] = u64::from(struct_version(2, false));
            // SAFETY: a zero-filled block larger than NV_ENCODE_API_FUNCTION_LIST, with its version set.
            let status = unsafe { create_instance(table.as_mut_ptr().cast()) };
            if status != SUCCESS {
                return Err(VideoSinkError::Sink(format!("NVENC: NvEncodeAPICreateInstance failed (status {status}).")));
            }

            Ok(Api { table, max_supported_version: max })
        }

        /// The function pointer in a slot of the table.
        fn slot(&self, index: usize) -> usize {
            // Byte offset 8 + 8 x slot: word 1 + slot.
            self.table[1 + if index <= 32 { index } else { index + 1 }] as usize
        }

        /// # Safety
        /// The slot must hold a function taking the encoder and a parameter block.
        unsafe fn with_parameters(&self, index: usize, encoder: Handle, parameters: *mut c_void) -> i32 {
            // SAFETY: the caller's promise; the table was filled by the driver.
            unsafe { std::mem::transmute::<usize, WithParameters>(self.slot(index))(encoder, parameters) }
        }

        /// # Safety
        /// The slot must hold a function taking the encoder and one handle.
        unsafe fn with_handle(&self, index: usize, encoder: Handle, handle: Handle) -> i32 {
            // SAFETY: the caller's promise; the table was filled by the driver.
            unsafe { std::mem::transmute::<usize, WithHandle>(self.slot(index))(encoder, handle) }
        }

        pub(crate) fn open_session_ex(&self, parameters: &mut Block, encoder: &mut Handle) -> i32 {
            let mut handle: Handle = 0;
            // SAFETY: slot 29 is nvEncOpenEncodeSessionEx(parameters, encoder*).
            let status = unsafe {
                std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void, *mut Handle) -> i32>(self.slot(29))(parameters.pointer(), &raw mut handle)
            };
            *encoder = handle;
            status
        }

        pub(crate) fn get_encode_caps(&self, encoder: Handle, codec: Guid, caps_param: &mut Block, value: &mut i32) -> i32 {
            let mut v = 0_i32;
            // SAFETY: slot 7 is nvEncGetEncodeCaps(encoder, GUID, parameters*, value*).
            let status = unsafe {
                std::mem::transmute::<usize, unsafe extern "system" fn(Handle, Guid, *mut c_void, *mut i32) -> i32>(self.slot(7))(
                    encoder,
                    codec,
                    caps_param.pointer(),
                    &raw mut v,
                )
            };
            *value = v;
            status
        }

        pub(crate) fn get_preset_config_ex(&self, encoder: Handle, codec: Guid, preset: Guid, tuning: i32, preset_config: &mut Block) -> i32 {
            // SAFETY: slot 38 is nvEncGetEncodePresetConfigEx(encoder, GUID, GUID, tuning, config*).
            unsafe {
                std::mem::transmute::<usize, unsafe extern "system" fn(Handle, Guid, Guid, i32, *mut c_void) -> i32>(self.slot(38))(
                    encoder,
                    codec,
                    preset,
                    tuning,
                    preset_config.pointer(),
                )
            }
        }

        pub(crate) fn initialize_encoder(&self, encoder: Handle, parameters: &mut Block) -> i32 {
            // SAFETY: slot 11 is nvEncInitializeEncoder.
            unsafe { self.with_parameters(11, encoder, parameters.pointer()) }
        }

        pub(crate) fn create_input_buffer(&self, encoder: Handle, parameters: &mut Block) -> i32 {
            // SAFETY: slot 12 is nvEncCreateInputBuffer.
            unsafe { self.with_parameters(12, encoder, parameters.pointer()) }
        }

        pub(crate) fn destroy_input_buffer(&self, encoder: Handle, buffer: Handle) -> i32 {
            // SAFETY: slot 13 is nvEncDestroyInputBuffer.
            unsafe { self.with_handle(13, encoder, buffer) }
        }

        pub(crate) fn create_bitstream_buffer(&self, encoder: Handle, parameters: &mut Block) -> i32 {
            // SAFETY: slot 14 is nvEncCreateBitstreamBuffer.
            unsafe { self.with_parameters(14, encoder, parameters.pointer()) }
        }

        pub(crate) fn destroy_bitstream_buffer(&self, encoder: Handle, buffer: Handle) -> i32 {
            // SAFETY: slot 15 is nvEncDestroyBitstreamBuffer.
            unsafe { self.with_handle(15, encoder, buffer) }
        }

        pub(crate) fn encode_picture(&self, encoder: Handle, parameters: &mut Block) -> i32 {
            // SAFETY: slot 16 is nvEncEncodePicture.
            unsafe { self.with_parameters(16, encoder, parameters.pointer()) }
        }

        pub(crate) fn lock_bitstream(&self, encoder: Handle, parameters: &mut Block) -> i32 {
            // SAFETY: slot 17 is nvEncLockBitstream.
            unsafe { self.with_parameters(17, encoder, parameters.pointer()) }
        }

        pub(crate) fn unlock_bitstream(&self, encoder: Handle, buffer: Handle) -> i32 {
            // SAFETY: slot 18 is nvEncUnlockBitstream.
            unsafe { self.with_handle(18, encoder, buffer) }
        }

        pub(crate) fn lock_input_buffer(&self, encoder: Handle, parameters: &mut Block) -> i32 {
            // SAFETY: slot 19 is nvEncLockInputBuffer.
            unsafe { self.with_parameters(19, encoder, parameters.pointer()) }
        }

        pub(crate) fn unlock_input_buffer(&self, encoder: Handle, buffer: Handle) -> i32 {
            // SAFETY: slot 20 is nvEncUnlockInputBuffer.
            unsafe { self.with_handle(20, encoder, buffer) }
        }

        pub(crate) fn map_input_resource(&self, encoder: Handle, parameters: &mut Block) -> i32 {
            // SAFETY: slot 25 is nvEncMapInputResource.
            unsafe { self.with_parameters(25, encoder, parameters.pointer()) }
        }

        pub(crate) fn unmap_input_resource(&self, encoder: Handle, mapped: Handle) -> i32 {
            // SAFETY: slot 26 is nvEncUnmapInputResource.
            unsafe { self.with_handle(26, encoder, mapped) }
        }

        pub(crate) fn destroy_encoder(&self, encoder: Handle) -> i32 {
            // SAFETY: slot 27 is nvEncDestroyEncoder(encoder).
            unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(Handle) -> i32>(self.slot(27))(encoder) }
        }

        pub(crate) fn register_resource(&self, encoder: Handle, parameters: &mut Block) -> i32 {
            // SAFETY: slot 30 is nvEncRegisterResource.
            unsafe { self.with_parameters(30, encoder, parameters.pointer()) }
        }

        pub(crate) fn unregister_resource(&self, encoder: Handle, registered: Handle) -> i32 {
            // SAFETY: slot 31 is nvEncUnregisterResource.
            unsafe { self.with_handle(31, encoder, registered) }
        }

        pub(crate) fn last_error(&self, encoder: Handle) -> String {
            if encoder == 0 {
                return String::new();
            }

            // SAFETY: slot 36 is nvEncGetLastErrorString(encoder), which returns a NUL-terminated text or null.
            unsafe {
                let text = std::mem::transmute::<usize, unsafe extern "system" fn(Handle) -> *const std::ffi::c_char>(self.slot(36))(encoder);
                if text.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(text).to_string_lossy().into_owned()
                }
            }
        }
    }

    pub(crate) fn status_name(status: i32) -> String {
        match status {
            0 => "success",
            1 => "no encode device",
            2 => "unsupported device",
            3 => "invalid encoder device",
            4 => "invalid device",
            5 => "device does not exist",
            6 => "invalid pointer",
            7 => "invalid event",
            8 => "invalid parameter",
            9 => "invalid call",
            10 => "out of memory (also: no free encoder session)",
            11 => "encoder not initialised",
            12 => "unsupported parameter",
            13 => "lock busy",
            14 => "not enough buffer",
            15 => "invalid version",
            16 => "map failed",
            17 => "need more input",
            18 => "encoder busy",
            19 => "event not registered",
            20 => "generic error",
            21 => "incompatible client key (also: session limit reached)",
            22 => "unimplemented",
            23 => "resource register failed",
            24 => "resource not registered",
            25 => "resource not mapped",
            _ => return format!("status {status}"),
        }
        .to_string()
    }

    /// A zero-filled block that stands for one SDK structure. Aligned to 8 bytes.
    pub(crate) struct Block {
        words: Box<[u64]>,
    }

    impl Block {
        pub(crate) fn new(bytes: usize, version: u32) -> Block {
            let mut block = Block { words: vec![0_u64; bytes.div_ceil(8)].into_boxed_slice() };
            block.set_u32(0, version);
            block
        }

        pub(crate) fn bytes(&self) -> usize {
            self.words.len() * 8
        }

        pub(crate) fn pointer(&mut self) -> *mut c_void {
            self.words.as_mut_ptr().cast()
        }

        /// The address of a field, for a structure that points into this block.
        pub(crate) fn pointer_at(&mut self, offset: usize) -> usize {
            assert!(offset < self.bytes());
            self.words.as_mut_ptr() as usize + offset
        }

        fn read<T: Copy>(&self, offset: usize) -> T {
            assert!(offset + std::mem::size_of::<T>() <= self.bytes());
            // SAFETY: inside the block (checked above); any bit pattern is a valid value of the types used here.
            unsafe { self.words.as_ptr().cast::<u8>().add(offset).cast::<T>().read_unaligned() }
        }

        fn write<T: Copy>(&mut self, offset: usize, value: T) {
            assert!(offset + std::mem::size_of::<T>() <= self.bytes());
            // SAFETY: inside the block (checked above).
            unsafe { self.words.as_mut_ptr().cast::<u8>().add(offset).cast::<T>().write_unaligned(value) };
        }

        pub(crate) fn u32(&self, offset: usize) -> u32 {
            self.read(offset)
        }

        pub(crate) fn set_u32(&mut self, offset: usize, value: u32) {
            self.write(offset, value);
        }

        pub(crate) fn set_i32(&mut self, offset: usize, value: i32) {
            self.write(offset, value);
        }

        pub(crate) fn set_u16(&mut self, offset: usize, value: u16) {
            self.write(offset, value);
        }

        pub(crate) fn set_u64(&mut self, offset: usize, value: u64) {
            self.write(offset, value);
        }

        /// A pointer-sized field (`nint` in the C#).
        pub(crate) fn ptr(&self, offset: usize) -> usize {
            self.read(offset)
        }

        pub(crate) fn set_ptr(&mut self, offset: usize, value: usize) {
            self.write(offset, value);
        }

        pub(crate) fn set_id(&mut self, offset: usize, value: Guid) {
            self.write(offset, value);
        }

        pub(crate) fn clear(&mut self, version: u32) {
            self.words.fill(0);
            self.set_u32(0, version);
        }
    }

    // Field offsets (bytes), x64, from nvEncodeAPI.h 12.1.

    /// NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, version 1.
    pub(crate) mod open {
        pub(crate) const DEVICE_TYPE: usize = 4;
        pub(crate) const DEVICE: usize = 8;
        pub(crate) const API_VERSION: usize = 24;
    }

    /// NV_ENC_INITIALIZE_PARAMS, version 6 | high bit.
    pub(crate) mod init {
        pub(crate) const ENCODE_GUID: usize = 4;
        pub(crate) const PRESET_GUID: usize = 20;
        pub(crate) const WIDTH: usize = 36;
        pub(crate) const HEIGHT: usize = 40;
        pub(crate) const DAR_WIDTH: usize = 44;
        pub(crate) const DAR_HEIGHT: usize = 48;
        pub(crate) const FRAME_RATE_NUM: usize = 52;
        pub(crate) const FRAME_RATE_DEN: usize = 56;
        pub(crate) const ENABLE_ASYNC: usize = 60;
        pub(crate) const ENABLE_PTD: usize = 64;
        pub(crate) const BIT_FIELDS: usize = 68;
        pub(crate) const ENCODE_CONFIG: usize = 88;
        pub(crate) const MAX_WIDTH: usize = 96;
        pub(crate) const MAX_HEIGHT: usize = 100;
        pub(crate) const TUNING_INFO: usize = 136;

        /// splitEncodeMode : 4, after five one-bit fields.
        pub(crate) const SPLIT_ENCODE_SHIFT: u32 = 5;
    }

    /// NV_ENC_PRESET_CONFIG, version 4 | high bit; NV_ENC_CONFIG at 8.
    pub(crate) mod preset_config {
        pub(crate) const CONFIG: usize = 8;
    }

    /// NV_ENC_CONFIG, version 8 | high bit.
    pub(crate) mod config {
        pub(crate) const PROFILE_GUID: usize = 4;
        pub(crate) const GOP_LENGTH: usize = 20;
        pub(crate) const FRAME_INTERVAL_P: usize = 24;

        // NV_ENC_RC_PARAMS at 40 (128 bytes)
        pub(crate) const RC_VERSION: usize = 40;
        pub(crate) const RC_MODE: usize = 44;
        pub(crate) const CONST_QP_P: usize = 48;
        pub(crate) const CONST_QP_B: usize = 52;
        pub(crate) const CONST_QP_I: usize = 56;
        pub(crate) const AVERAGE_BIT_RATE: usize = 60;
        pub(crate) const MAX_BIT_RATE: usize = 64;
        pub(crate) const VBV_BUFFER_SIZE: usize = 68;
        pub(crate) const VBV_INITIAL_DELAY: usize = 72;
        pub(crate) const RC_BIT_FIELDS: usize = 76;
        pub(crate) const LOOKAHEAD_DEPTH: usize = 130;
        pub(crate) const MULTI_PASS: usize = 140;

        // NV_ENC_CONFIG_HEVC at 168
        pub(crate) const HEVC_LEVEL: usize = 168;
        pub(crate) const HEVC_TIER: usize = 172;
        pub(crate) const HEVC_BIT_FIELDS: usize = 184;
        pub(crate) const HEVC_IDR_PERIOD: usize = 188;
        /// NV_ENC_CONFIG_HEVC_VUI_PARAMETERS.
        pub(crate) const HEVC_VUI: usize = 232;
        pub(crate) const VUI_VIDEO_SIGNAL_TYPE_PRESENT: usize = HEVC_VUI + 8;
        pub(crate) const VUI_VIDEO_FORMAT: usize = HEVC_VUI + 12;
        pub(crate) const VUI_FULL_RANGE: usize = HEVC_VUI + 16;
        pub(crate) const VUI_COLOUR_DESCRIPTION_PRESENT: usize = HEVC_VUI + 20;
        pub(crate) const VUI_PRIMARIES: usize = HEVC_VUI + 24;
        pub(crate) const VUI_TRANSFER: usize = HEVC_VUI + 28;
        pub(crate) const VUI_MATRIX: usize = HEVC_VUI + 32;
        pub(crate) const VUI_TIMING_INFO_PRESENT: usize = HEVC_VUI + 52;
        pub(crate) const VUI_NUM_UNITS_IN_TICK: usize = HEVC_VUI + 56;
        pub(crate) const VUI_TIME_SCALE: usize = HEVC_VUI + 60;

        // bits of HEVC_BIT_FIELDS
        pub(crate) const OUTPUT_AUD: u32 = 1 << 4;
        pub(crate) const DISABLE_SPS_PPS: u32 = 1 << 6;
        pub(crate) const REPEAT_SPS_PPS: u32 = 1 << 7;
        pub(crate) const CHROMA_FORMAT_SHIFT: u32 = 9;
        pub(crate) const BIT_DEPTH_MINUS8_SHIFT: u32 = 11;

        // bits of RC_BIT_FIELDS
        pub(crate) const ENABLE_AQ: u32 = 1 << 3;
        pub(crate) const ENABLE_LOOKAHEAD: u32 = 1 << 5;
        pub(crate) const ENABLE_TEMPORAL_AQ: u32 = 1 << 8;
    }

    /// NV_ENC_CREATE_INPUT_BUFFER, version 1.
    pub(crate) mod create_input {
        pub(crate) const WIDTH: usize = 4;
        pub(crate) const HEIGHT: usize = 8;
        pub(crate) const BUFFER_FORMAT: usize = 16;
        pub(crate) const INPUT_BUFFER: usize = 24;
    }

    /// NV_ENC_CREATE_BITSTREAM_BUFFER, version 1.
    pub(crate) mod create_bitstream {
        pub(crate) const BITSTREAM_BUFFER: usize = 16;
    }

    /// NV_ENC_LOCK_INPUT_BUFFER, version 1.
    pub(crate) mod lock_input {
        pub(crate) const INPUT_BUFFER: usize = 8;
        pub(crate) const DATA_POINTER: usize = 16;
        pub(crate) const PITCH: usize = 24;
    }

    /// NV_ENC_LOCK_BITSTREAM, version 1 | high bit (12.1).
    pub(crate) mod lock_output {
        pub(crate) const OUTPUT_BITSTREAM: usize = 8;
        pub(crate) const FRAME_INDEX: usize = 24;
        pub(crate) const SIZE_IN_BYTES: usize = 36;
        pub(crate) const OUTPUT_TIME_STAMP: usize = 40;
        pub(crate) const DATA_POINTER: usize = 56;
        pub(crate) const PICTURE_TYPE: usize = 64;
        pub(crate) const FRAME_AVERAGE_QP: usize = 72;
    }

    /// NV_ENC_REGISTER_RESOURCE, version 4.
    pub(crate) mod register {
        pub(crate) const RESOURCE_TYPE: usize = 4;
        pub(crate) const WIDTH: usize = 8;
        pub(crate) const HEIGHT: usize = 12;
        pub(crate) const PITCH: usize = 16;
        pub(crate) const RESOURCE_TO_REGISTER: usize = 24;
        pub(crate) const REGISTERED_RESOURCE: usize = 32;
        pub(crate) const BUFFER_FORMAT: usize = 40;
        pub(crate) const BUFFER_USAGE: usize = 44;
    }

    /// NV_ENC_MAP_INPUT_RESOURCE, version 4.
    pub(crate) mod map {
        pub(crate) const REGISTERED_RESOURCE: usize = 16;
        pub(crate) const MAPPED_RESOURCE: usize = 24;
        pub(crate) const MAPPED_BUFFER_FORMAT: usize = 32;
    }

    /// NV_ENC_PIC_PARAMS, version 6 | high bit.
    pub(crate) mod pic {
        pub(crate) const INPUT_WIDTH: usize = 4;
        pub(crate) const INPUT_HEIGHT: usize = 8;
        pub(crate) const INPUT_PITCH: usize = 12;
        pub(crate) const ENCODE_PIC_FLAGS: usize = 16;
        pub(crate) const FRAME_INDEX: usize = 20;
        pub(crate) const INPUT_TIME_STAMP: usize = 24;
        pub(crate) const INPUT_DURATION: usize = 32;
        pub(crate) const INPUT_BUFFER: usize = 40;
        pub(crate) const OUTPUT_BITSTREAM: usize = 48;
        pub(crate) const BUFFER_FORMAT: usize = 64;
        pub(crate) const PICTURE_STRUCT: usize = 68;
        pub(crate) const PICTURE_TYPE: usize = 72;
    }

    /// NV_ENC_CAPS_PARAM, version 1.
    pub(crate) mod caps {
        pub(crate) const CAPS_TO_QUERY: usize = 4;
    }
}
