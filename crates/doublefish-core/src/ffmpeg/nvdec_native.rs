//! Port of src/DoubleFish.Core/FFmpeg/NvdecNative.cs. Windows only.
//!
//! Windows x64 bindings for the NVDECODE 13 public interface. Adapted from the
//! MIT-licensed dynlink_cuviddec.h and dynlink_nvcuvid.h in FFmpeg/nv-codec-headers.
//! Copyright (c) 2010-2024 NVIDIA Corporation
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in
//! all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
//! THE SOFTWARE.
//!
//! The library (`nvcuvid.dll`, part of the NVIDIA display driver) is loaded at run time from the
//! system folder (`LoadLibraryExA`, `GetProcAddress`), where the C# has `DllImport` with
//! `DllImportSearchPath.System32`, as `sink/nvenc_native.rs` loads the encoder. A library or an
//! entry point that is missing is an error text (what .NET's `DllNotFoundException` or
//! `EntryPointNotFoundException` would say), which the callers turn into "not available".
//!
//! The structures are the sequential structures of the C#, field for field.

// Declared as the C# declares them; not every field is read.
#![allow(dead_code)]

use std::ffi::{c_void, CStr};
use std::sync::OnceLock;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExA(name: *const u8, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
}

const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

/// A library of the display driver, loaded once and kept.
pub(super) struct Library {
    name: &'static CStr,
    module: OnceLock<usize>,
}

impl Library {
    pub(super) const fn new(name: &'static CStr) -> Library {
        Library { name, module: OnceLock::new() }
    }

    /// The address of an entry point; the error is what .NET's `DllNotFoundException` or
    /// `EntryPointNotFoundException` would say.
    pub(super) fn address(&self, entry_point: &CStr) -> Result<usize, String> {
        // SAFETY: a NUL-terminated name; the library stays loaded for the life of the process.
        let module = *self
            .module
            .get_or_init(|| unsafe { LoadLibraryExA(self.name.as_ptr().cast(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) } as usize);
        if module == 0 {
            return Err(format!("Unable to load DLL '{}' or one of its dependencies.", self.name.to_string_lossy()));
        }

        // SAFETY: a valid module handle and a NUL-terminated name.
        let address = unsafe { GetProcAddress(module as *mut c_void, entry_point.as_ptr().cast()) } as usize;
        if address == 0 {
            return Err(format!(
                "Unable to find an entry point named '{}' in DLL '{}'.",
                entry_point.to_string_lossy(),
                self.name.to_string_lossy()
            ));
        }

        Ok(address)
    }
}

pub(super) const HEVC: i32 = 8;
pub(super) const CHROMA_420: i32 = 1;
pub(super) const CHROMA_422: i32 = 2;
pub(super) const P016: i32 = 1;
pub(super) const P216: i32 = 5;
pub(super) const TEN_BIT_MINUS_EIGHT: i32 = 2;
pub(super) const END_OF_STREAM: u32 = 1;
pub(super) const HAS_TIMESTAMP: u32 = 2;
pub(super) const END_OF_PICTURE: u32 = 8;
pub(super) const DECODE_SUCCESS: i32 = 2;

/// `ParserCallback`: `int (nint userData, nint payload)`, `CallingConvention.Winapi`.
pub(super) type ParserCallback = unsafe extern "system" fn(user_data: *mut c_void, payload: *mut c_void) -> i32;

#[repr(C)]
pub(super) struct ParserParameters {
    pub(super) codec: i32,
    pub(super) num_decode_surfaces: u32,
    pub(super) clock_rate: u32,
    pub(super) error_threshold: u32,
    pub(super) max_display_delay: u32,
    pub(super) flags: u32,
    pub(super) reserved: [u32; 4],
    /// Private and never set in the C#, whose callbacks are delegates bound to the decoder; here
    /// it carries the decoder's state to the three functions.
    pub(super) user_data: *mut c_void,
    pub(super) sequence_callback: Option<ParserCallback>,
    pub(super) decode_callback: Option<ParserCallback>,
    pub(super) display_callback: Option<ParserCallback>,
    pub(super) operating_point_callback: usize,
    pub(super) sei_callback: usize,
    pub(super) reserved_pointers: [u64; 5],
    pub(super) extended_video_info: usize,
}

#[repr(C)]
pub(super) struct Packet {
    pub(super) flags: u32,
    pub(super) length: u32,
    pub(super) payload: *const u8,
    pub(super) timestamp: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct VideoFormat {
    pub(super) codec: i32,
    pub(super) frame_rate_numerator: u32,
    pub(super) frame_rate_denominator: u32,
    pub(super) progressive: u8,
    pub(super) luma_bit_depth_minus_eight: u8,
    pub(super) chroma_bit_depth_minus_eight: u8,
    pub(super) min_decode_surfaces: u8,
    pub(super) coded_width: u32,
    pub(super) coded_height: u32,
    pub(super) display_left: i32,
    pub(super) display_top: i32,
    pub(super) display_right: i32,
    pub(super) display_bottom: i32,
    pub(super) chroma_format: i32,
    pub(super) bit_rate: u32,
    pub(super) aspect_x: i32,
    pub(super) aspect_y: i32,
    pub(super) video_signal_description: u32,
    pub(super) sequence_header_length: u32,
}

#[repr(C)]
pub(super) struct DecoderCapabilities {
    pub(super) codec: i32,
    pub(super) chroma_format: i32,
    pub(super) bit_depth_minus_eight: u32,
    pub(super) reserved1: [u32; 3],
    pub(super) supported: u8,
    pub(super) decoder_count: u8,
    pub(super) output_format_mask: u16,
    pub(super) max_width: u32,
    pub(super) max_height: u32,
    pub(super) max_macroblocks: u32,
    pub(super) min_width: u16,
    pub(super) min_height: u16,
    pub(super) histogram_supported: u8,
    pub(super) counter_bit_depth: u8,
    pub(super) max_histogram_bins: u16,
    pub(super) reserved2: [u32; 10],
}

#[repr(C)]
pub(super) struct DecoderParameters {
    pub(super) coded_width: u32,
    pub(super) coded_height: u32,
    pub(super) num_decode_surfaces: u32,
    pub(super) codec: i32,
    pub(super) chroma_format: i32,
    pub(super) creation_flags: u32,
    pub(super) bit_depth_minus_eight: u32,
    pub(super) intra_only: u32,
    pub(super) max_width: u32,
    pub(super) max_height: u32,
    pub(super) reserved1: u32,
    pub(super) display_left: i16,
    pub(super) display_top: i16,
    pub(super) display_right: i16,
    pub(super) display_bottom: i16,
    pub(super) output_format: i32,
    pub(super) deinterlace_mode: i32,
    pub(super) target_width: u32,
    pub(super) target_height: u32,
    pub(super) num_output_surfaces: u32,
    pub(super) context_lock: usize,
    pub(super) target_rectangle: [i16; 4],
    pub(super) histogram: u32,
    pub(super) reserved2: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct DisplayInfo {
    pub(super) index: i32,
    pub(super) progressive: i32,
    pub(super) top_field_first: i32,
    pub(super) repeat_first_field: i32,
    pub(super) timestamp: i64,
}

#[repr(C)]
pub(super) struct ProcessParameters {
    pub(super) progressive: i32,
    pub(super) second_field: i32,
    pub(super) top_field_first: i32,
    pub(super) unpaired_field: i32,
    pub(super) flags: u32,
    pub(super) zero: u32,
    pub(super) raw_input: u64,
    pub(super) raw_input_pitch: u32,
    pub(super) raw_input_format: u32,
    pub(super) raw_output: u64,
    pub(super) raw_output_pitch: u32,
    pub(super) reserved1: u32,
    pub(super) stream: usize,
    pub(super) reserved2: [u32; 46],
    pub(super) histogram: usize,
    pub(super) reserved3: usize,
}

#[repr(C)]
pub(super) struct DecodeStatus {
    pub(super) status: i32,
    pub(super) reserved: [u32; 31],
    pub(super) reserved_pointers: [u64; 8],
}

/// `new T()` of the C#: every field zero.
macro_rules! zeroed_default {
    ($($name:ident),+) => {
        $(impl Default for $name {
            fn default() -> $name {
                // SAFETY: a structure of integers, null pointers and absent function pointers, for
                // which all zero bytes is a valid value.
                unsafe { std::mem::zeroed() }
            }
        })+
    };
}

zeroed_default!(ParserParameters, Packet, DecoderCapabilities, DecoderParameters, ProcessParameters, DecodeStatus);

/// The entry points of `nvcuvid.dll` that the C# imports.
#[allow(non_snake_case)]
pub(super) struct Cuvid {
    pub(super) cuvidGetDecoderCaps: unsafe extern "system" fn(capabilities: *mut DecoderCapabilities) -> i32,
    pub(super) cuvidCreateVideoParser: unsafe extern "system" fn(parser: *mut usize, parameters: *mut ParserParameters) -> i32,
    pub(super) cuvidParseVideoData: unsafe extern "system" fn(parser: usize, packet: *mut Packet) -> i32,
    pub(super) cuvidDestroyVideoParser: unsafe extern "system" fn(parser: usize) -> i32,
    pub(super) cuvidCreateDecoder: unsafe extern "system" fn(decoder: *mut usize, parameters: *mut DecoderParameters) -> i32,
    pub(super) cuvidDecodePicture: unsafe extern "system" fn(decoder: usize, parameters: *mut c_void) -> i32,
    pub(super) cuvidMapVideoFrame64: unsafe extern "system" fn(
        decoder: usize,
        index: i32,
        device_pointer: *mut u64,
        pitch: *mut u32,
        parameters: *mut ProcessParameters,
    ) -> i32,
    pub(super) cuvidGetDecodeStatus: unsafe extern "system" fn(decoder: usize, index: i32, status: *mut DecodeStatus) -> i32,
    pub(super) cuvidUnmapVideoFrame64: unsafe extern "system" fn(decoder: usize, device_pointer: u64) -> i32,
    pub(super) cuvidDestroyDecoder: unsafe extern "system" fn(decoder: usize) -> i32,
}

impl Cuvid {
    /// The library, loaded on first use. The error is the text of the .NET exception the C# catches.
    ///
    /// .NET binds each imported function at its first call; here all ten are bound together, so a
    /// driver that lacks one of them is "not available" as a whole.
    pub(super) fn get() -> Result<&'static Cuvid, String> {
        static LIBRARY: Library = Library::new(c"nvcuvid.dll");
        static CUVID: OnceLock<Result<Cuvid, String>> = OnceLock::new();
        macro_rules! entry {
            ($name:literal) => {
                // SAFETY: the address of the function of this name, which has the signature of the field it fills.
                unsafe { std::mem::transmute::<usize, _>(LIBRARY.address($name)?) }
            };
        }

        CUVID
            .get_or_init(|| {
                Ok(Cuvid {
                    cuvidGetDecoderCaps: entry!(c"cuvidGetDecoderCaps"),
                    cuvidCreateVideoParser: entry!(c"cuvidCreateVideoParser"),
                    cuvidParseVideoData: entry!(c"cuvidParseVideoData"),
                    cuvidDestroyVideoParser: entry!(c"cuvidDestroyVideoParser"),
                    cuvidCreateDecoder: entry!(c"cuvidCreateDecoder"),
                    cuvidDecodePicture: entry!(c"cuvidDecodePicture"),
                    cuvidMapVideoFrame64: entry!(c"cuvidMapVideoFrame64"),
                    cuvidGetDecodeStatus: entry!(c"cuvidGetDecodeStatus"),
                    cuvidUnmapVideoFrame64: entry!(c"cuvidUnmapVideoFrame64"),
                    cuvidDestroyDecoder: entry!(c"cuvidDestroyDecoder"),
                })
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Not a port: the sizes and offsets of `Marshal.SizeOf` / `Marshal.OffsetOf` for the C#
    /// structures on x64, which are those of the SDK's headers.
    #[test]
    fn the_structures_have_the_layout_of_the_sdk_on_x64() {
        use std::mem::{offset_of, size_of};
        assert_eq!(136, size_of::<ParserParameters>());
        assert_eq!(40, offset_of!(ParserParameters, user_data));
        assert_eq!(48, offset_of!(ParserParameters, sequence_callback));
        assert_eq!(64, offset_of!(ParserParameters, display_callback));
        assert_eq!(24, size_of::<Packet>());
        assert_eq!(16, offset_of!(Packet, timestamp));
        assert_eq!(64, size_of::<VideoFormat>());
        assert_eq!(15, offset_of!(VideoFormat, min_decode_surfaces));
        assert_eq!(16, offset_of!(VideoFormat, coded_width));
        assert_eq!(40, offset_of!(VideoFormat, chroma_format));
        assert_eq!(88, size_of::<DecoderCapabilities>());
        assert_eq!(24, offset_of!(DecoderCapabilities, supported));
        assert_eq!(26, offset_of!(DecoderCapabilities, output_format_mask));
        assert_eq!(36, offset_of!(DecoderCapabilities, max_macroblocks));
        assert_eq!(40, offset_of!(DecoderCapabilities, min_width));
        assert_eq!(112, size_of::<DecoderParameters>());
        assert_eq!(44, offset_of!(DecoderParameters, display_left));
        assert_eq!(52, offset_of!(DecoderParameters, output_format));
        assert_eq!(68, offset_of!(DecoderParameters, num_output_surfaces));
        assert_eq!(24, size_of::<DisplayInfo>());
        assert_eq!(16, offset_of!(DisplayInfo, timestamp));
        assert_eq!(264, size_of::<ProcessParameters>());
        assert_eq!(192, size_of::<DecodeStatus>());
    }
}
