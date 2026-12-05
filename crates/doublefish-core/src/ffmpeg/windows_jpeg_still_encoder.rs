//! Port of src/DoubleFish.Core/FFmpeg/WindowsJpegStillEncoder.cs.
//!
//! Encodes the largest square JPEG through Windows Imaging Component.
//!
//! The C# reaches Windows Imaging Component through .NET's COM interop. Here the COM interfaces
//! are declared by hand (their method tables, in the order of the Windows headers), and the few
//! functions of `ole32.dll` and `shlwapi.dll` are looked up at run time: the import libraries of
//! those two are not part of every toolchain this workspace builds with (see PORTING.md), and
//! `kernel32`'s is.
//!
//! Differences from the C#:
//! - .NET starts COM on its threads by itself. Here the calling thread joins the multithreaded
//!   apartment for the length of the call (or stays in the apartment it is already in).
//! - `Marshal.ThrowExceptionForHR` and the interop turn a few failure codes into exceptions that
//!   are not `COMException` (out of memory, access denied, ...), which the C#'s
//!   `catch (COMException)` lets through. Here every failure code of a COM call is treated as a
//!   `COMException`.
//!
//! Off Windows the caller refuses before it gets here (`jpeg_still_encoder::encode_largest_360`),
//! and [`encode_360`] is the same refusal.

use super::{throw_if_cancellation_requested, Error, Result};
use crate::CancellationToken;

/// The message of the C#'s `PlatformNotSupportedException`.
pub(crate) const NOT_SUPPORTED_MESSAGE: &str = "Exporting a 16,384-square JPEG requires the Windows JPEG encoder.";

const HORIZONTAL_CHROMA_SUBSAMPLING: u8 = 2;
const COMPONENTS: usize = 3;
const BAND_ROWS: i32 = 32;
const THUMBNAIL_WIDTH: i32 = 160;
const THUMBNAIL_EYE_SIZE: i32 = THUMBNAIL_WIDTH / 2;

/// Writes the two eyes of `stereo_rgb` (RGB24 rows, `width` x `eye_size`, the eyes side by side)
/// to `path` as a square 360-degree JPEG: the left eye above the right one, each centred in a
/// black row twice its width. Returns a small JPEG of the picture as it came in (the
/// thumbnail), or nothing when that could not be made.
///
/// Fails with [`Error::Io`] when Windows could not save the picture and with
/// [`Error::Cancelled`].
#[cfg(windows)]
pub(crate) fn encode_360(
    path: &str,
    stereo_rgb: &[u8],
    width: i32,
    eye_size: i32,
    quality: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    use windows_imaging::{ComApartment, Failure};

    let save = || -> std::result::Result<(), Failure> {
        throw_if_cancellation_requested(cancellation_token)?;
        let _apartment = ComApartment::enter();
        let output = windows_imaging::create_stream_on_file(path)?;
        windows_imaging::encode_packed_stream(&output, stereo_rgb, width, eye_size, quality, cancellation_token)
    };
    match save() {
        Ok(()) => {}
        Err(Failure::Com(_)) => {
            return Err(Error::Io(std::io::Error::other("The Windows JPEG encoder could not save this 360° image.")));
        }
        Err(Failure::Other(error)) => return Err(error),
    }

    create_thumbnail(stereo_rgb, width, eye_size, cancellation_token)
}

/// Off Windows: the refusal of the C# (`PlatformNotSupportedException`).
#[cfg(not(windows))]
pub(crate) fn encode_360(
    _path: &str,
    _stereo_rgb: &[u8],
    _width: i32,
    _eye_size: i32,
    _quality: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    throw_if_cancellation_requested(cancellation_token)?;
    Err(Error::not_supported(NOT_SUPPORTED_MESSAGE))
}

#[cfg(windows)]
fn create_thumbnail(stereo_rgb: &[u8], width: i32, eye_size: i32, cancellation_token: &CancellationToken) -> Result<Vec<u8>> {
    use windows_imaging::{ComApartment, Failure};

    let small = reduce_for_thumbnail(stereo_rgb, width, eye_size);
    let encode = || -> std::result::Result<Vec<u8>, Failure> {
        let _apartment = ComApartment::enter();
        let stream = windows_imaging::create_stream_in_memory()?;
        windows_imaging::encode_packed_stream(&stream, &small, THUMBNAIL_WIDTH, THUMBNAIL_EYE_SIZE, 8, cancellation_token)?;
        windows_imaging::read_whole_stream(&stream)
    };
    match encode() {
        Ok(thumbnail) => Ok(thumbnail),
        Err(Failure::Com(_)) => Ok(Vec::new()),
        Err(Failure::Other(error)) => Err(error),
    }
}

/// The picture at 160 x 80: the nearest source pixel of each thumbnail pixel's centre.
fn reduce_for_thumbnail(stereo_rgb: &[u8], width: i32, eye_size: i32) -> Vec<u8> {
    let mut small = vec![0_u8; THUMBNAIL_WIDTH as usize * THUMBNAIL_EYE_SIZE as usize * COMPONENTS];
    for row in 0..THUMBNAIL_EYE_SIZE {
        let source_row = ((2 * row + 1).wrapping_mul(eye_size)) / (2 * THUMBNAIL_EYE_SIZE);
        for column in 0..THUMBNAIL_WIDTH {
            let source_column = ((2 * column + 1).wrapping_mul(width)) / (2 * THUMBNAIL_WIDTH);
            let source = (source_row.wrapping_mul(width).wrapping_add(source_column) as usize) * COMPONENTS;
            let target = (row * THUMBNAIL_WIDTH + column) as usize * COMPONENTS;
            small[target..target + COMPONENTS].copy_from_slice(&stereo_rgb[source..source + COMPONENTS]);
        }
    }

    small
}

/// Fills `band` with the output rows `first_row .. first_row + rows` of the square picture, as
/// blue, green, red: output row r shows row `r % eye_size` of eye `r / eye_size`, centred. The
/// bytes beside the eye are left as they are (black in a new band).
fn fill_band(band: &mut [u8], stereo_rgb: &[u8], width: i32, eye_size: i32, first_row: i32, rows: i32) {
    let stride = width as usize * COMPONENTS;
    let x_padding_bytes = (eye_size / 2) as usize * COMPONENTS;
    let eye_width_bytes = eye_size as usize * COMPONENTS;
    for row in 0..rows {
        let output_row = first_row + row;
        let eye = (output_row / eye_size) as usize;
        let source_row = (output_row % eye_size) as usize;
        let source = source_row * stride + eye * eye_width_bytes;
        let target = row as usize * stride + x_padding_bytes;
        let source_pixels = stereo_rgb[source..source + eye_width_bytes].chunks_exact(COMPONENTS);
        let target_pixels = band[target..target + eye_width_bytes].chunks_exact_mut(COMPONENTS);
        for (source_pixel, target_pixel) in source_pixels.zip(target_pixels) {
            target_pixel[0] = source_pixel[2];
            target_pixel[1] = source_pixel[1];
            target_pixel[2] = source_pixel[0];
        }
    }
}

/// The length of one band and of one row of it, as the C#'s `checked` products.
fn band_layout(width: i32) -> Result<(i32, i32)> {
    let stride = width.checked_mul(COMPONENTS as i32).ok_or(Error::Overflow)?;
    let band_bytes = stride.checked_mul(BAND_ROWS).ok_or(Error::Overflow)?;
    Ok((stride, band_bytes))
}

#[cfg(windows)]
mod windows_imaging {
    use std::ffi::{c_void, CStr};
    use std::os::windows::ffi::OsStrExt;

    use super::{band_layout, fill_band, BAND_ROWS, HORIZONTAL_CHROMA_SUBSAMPLING};
    use crate::ffmpeg::{throw_if_cancellation_requested, Error};
    use crate::CancellationToken;

    /// What a step of the encoding fails with.
    pub(super) enum Failure {
        /// A COM call returned this failure code (`COMException` in the C#).
        Com(i32),
        /// Anything else: a cancellation, an overflow, pixels Windows did not accept.
        Other(Error),
    }

    impl From<Error> for Failure {
        fn from(error: Error) -> Failure {
            Failure::Other(error)
        }
    }

    type HResult = i32;

    #[repr(C)]
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    /// `1a34f5c1-4a5a-46dc-b644-1f4567e7a676`: the JPEG encoder of Windows Imaging Component.
    const ENCODER_CLASS: Guid =
        Guid { data1: 0x1a34_f5c1, data2: 0x4a5a, data3: 0x46dc, data4: [0xb6, 0x44, 0x1f, 0x45, 0x67, 0xe7, 0xa6, 0x76] };
    /// `6fddc324-4e03-4bfe-b185-3d77768dc90c`: 24 bits per pixel, blue, green, red.
    const BGR24: Guid =
        Guid { data1: 0x6fdd_c324, data2: 0x4e03, data3: 0x4bfe, data4: [0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0c] };
    /// `00000103-a8f2-4877-ba0a-fd2b6645fb94`: `IWICBitmapEncoder`.
    const BITMAP_ENCODER: Guid =
        Guid { data1: 0x0000_0103, data2: 0xa8f2, data3: 0x4877, data4: [0xba, 0x0a, 0xfd, 0x2b, 0x66, 0x45, 0xfb, 0x94] };

    /// `STGM_WRITE | STGM_SHARE_EXCLUSIVE`.
    const STREAM_WRITE_EXCLUSIVE: u32 = 0x11;
    /// `WICBitmapEncoderNoCache`.
    const NO_CACHE: i32 = 2;
    /// `CLSCTX_INPROC_SERVER | CLSCTX_LOCAL_SERVER | CLSCTX_REMOTE_SERVER`, as .NET activates a class.
    const CLSCTX_SERVER: u32 = 0x1 | 0x4 | 0x10;
    const COINIT_MULTITHREADED: u32 = 0;
    /// `VT_R4` and `VT_UI1`.
    const VARIANT_FLOAT: u16 = 4;
    const VARIANT_BYTE: u16 = 17;
    /// `STATFLAG_NONAME`.
    const STAT_WITHOUT_NAME: u32 = 1;
    /// `HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND)`: a system library lacks a function.
    const PROCEDURE_NOT_FOUND: HResult = 0x8007_007F_u32 as i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }

    /// The address of a function of a system library.
    fn system_function(library: &CStr, name: &CStr) -> Result<usize, Failure> {
        // SAFETY: both names are NUL-terminated; the library is a system library that stays loaded.
        let address = unsafe {
            let module = LoadLibraryA(library.as_ptr().cast());
            if module.is_null() { std::ptr::null_mut() } else { GetProcAddress(module, name.as_ptr().cast()) }
        };
        if address.is_null() { Err(Failure::Com(PROCEDURE_NOT_FOUND)) } else { Ok(address as usize) }
    }

    fn check(result: HResult) -> Result<(), Failure> {
        if result < 0 { Err(Failure::Com(result)) } else { Ok(()) }
    }

    /// The calling thread's membership of a COM apartment for the length of a call.
    pub(super) struct ComApartment {
        leave: Option<usize>,
    }

    impl ComApartment {
        pub(super) fn enter() -> ComApartment {
            let enter = system_function(c"ole32.dll", c"CoInitializeEx").ok();
            let leave = system_function(c"ole32.dll", c"CoUninitialize").ok();
            let (Some(enter), Some(leave)) = (enter, leave) else {
                return ComApartment { leave: None };
            };
            // SAFETY: `CoInitializeEx(void*, DWORD) -> HRESULT`, called with its reserved argument null.
            let result = unsafe {
                let enter: unsafe extern "system" fn(*mut c_void, u32) -> HResult = std::mem::transmute(enter);
                enter(std::ptr::null_mut(), COINIT_MULTITHREADED)
            };
            // A failure means the thread already lives in an apartment of the other kind; that
            // one serves as well, and is not ours to leave.
            ComApartment { leave: (result >= 0).then_some(leave) }
        }
    }

    impl Drop for ComApartment {
        fn drop(&mut self) {
            if let Some(leave) = self.leave {
                // SAFETY: `CoUninitialize() -> void`, balancing the successful `CoInitializeEx`
                // of this thread; every COM object of the call has been released before
                // (the guard is declared first, so it is dropped last).
                unsafe {
                    let leave: unsafe extern "system" fn() = std::mem::transmute(leave);
                    leave();
                }
            }
        }
    }

    /// A COM interface pointer; released when dropped (`Marshal.ReleaseComObject`).
    pub(super) struct ComPointer(*mut c_void);

    impl ComPointer {
        /// The entry `index` of the object's method table.
        ///
        /// # Safety
        /// The pointer must be a live COM interface pointer whose table has that entry.
        unsafe fn method(&self, index: usize) -> *const c_void {
            // SAFETY: a COM interface pointer points to a pointer to the method table.
            unsafe { *(*self.0.cast::<*const *const c_void>()).add(index) }
        }
    }

    impl Drop for ComPointer {
        fn drop(&mut self) {
            // SAFETY: entry 2 of every COM method table is `IUnknown::Release(this) -> ULONG`.
            unsafe {
                let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(self.method(2));
                release(self.0);
            }
        }
    }

    /// Positions in the method tables, counted from `IUnknown`'s three entries on.
    mod stream_methods {
        pub(super) const READ: usize = 3;
        pub(super) const SEEK: usize = 5;
        pub(super) const STAT: usize = 12;
    }

    mod encoder_methods {
        pub(super) const INITIALIZE: usize = 3;
        pub(super) const CREATE_NEW_FRAME: usize = 10;
        pub(super) const COMMIT: usize = 11;
    }

    mod frame_methods {
        pub(super) const INITIALIZE: usize = 3;
        pub(super) const SET_SIZE: usize = 4;
        pub(super) const SET_PIXEL_FORMAT: usize = 6;
        pub(super) const WRITE_PIXELS: usize = 10;
        pub(super) const COMMIT: usize = 12;
    }

    mod property_bag_methods {
        pub(super) const WRITE: usize = 4;
    }

    /// `PROPBAG2`.
    #[repr(C)]
    struct Property {
        kind: u32,
        variant_type: u16,
        clipboard_format: u16,
        hint: u32,
        name: *const u16,
        class: Guid,
    }

    /// `VARIANT`: 24 bytes, the type first and the value at byte 8.
    #[repr(C, align(8))]
    struct Variant {
        variant_type: u16,
        reserved: [u16; 3],
        value: [u8; 16],
    }

    /// `STATSTG`.
    #[repr(C)]
    struct StreamStatistics {
        name: *mut u16,
        kind: u32,
        size: u64,
        modified: u64,
        created: u64,
        accessed: u64,
        mode: u32,
        locks_supported: u32,
        class: Guid,
        state_bits: u32,
        reserved: u32,
    }

    fn wide(text: &str) -> Vec<u16> {
        std::ffi::OsStr::new(text).encode_wide().chain(std::iter::once(0)).collect()
    }

    /// `SHCreateStreamOnFileEx(path, StreamWriteExclusive, 0, true, 0, out output)`.
    pub(super) fn create_stream_on_file(path: &str) -> Result<ComPointer, Failure> {
        let create = system_function(c"shlwapi.dll", c"SHCreateStreamOnFileEx")?;
        let path = wide(path);
        let mut stream: *mut c_void = std::ptr::null_mut();
        // SAFETY: `SHCreateStreamOnFileEx(LPCWSTR, DWORD, DWORD, BOOL, IStream*, IStream**) -> HRESULT`
        // with a NUL-terminated path, no template and a place for the result.
        let result = unsafe {
            let create: unsafe extern "system" fn(*const u16, u32, u32, i32, *mut c_void, *mut *mut c_void) -> HResult =
                std::mem::transmute(create);
            create(path.as_ptr(), STREAM_WRITE_EXCLUSIVE, 0, 1, std::ptr::null_mut(), &mut stream)
        };
        check(result)?;
        if stream.is_null() { Err(Failure::Com(PROCEDURE_NOT_FOUND)) } else { Ok(ComPointer(stream)) }
    }

    /// `CreateStreamOnHGlobal(0, true, out stream)`.
    pub(super) fn create_stream_in_memory() -> Result<ComPointer, Failure> {
        let create = system_function(c"ole32.dll", c"CreateStreamOnHGlobal")?;
        let mut stream: *mut c_void = std::ptr::null_mut();
        // SAFETY: `CreateStreamOnHGlobal(HGLOBAL, BOOL, IStream**) -> HRESULT`; a null handle
        // makes the stream allocate its own memory, which it frees with its last release.
        let result = unsafe {
            let create: unsafe extern "system" fn(*mut c_void, i32, *mut *mut c_void) -> HResult = std::mem::transmute(create);
            create(std::ptr::null_mut(), 1, &mut stream)
        };
        check(result)?;
        if stream.is_null() { Err(Failure::Com(PROCEDURE_NOT_FOUND)) } else { Ok(ComPointer(stream)) }
    }

    /// The thumbnail's bytes: `Stat`, `Seek(0, 0, 0)`, `Read`.
    pub(super) fn read_whole_stream(stream: &ComPointer) -> Result<Vec<u8>, Failure> {
        // SAFETY: the calls below follow `IStream`'s method table: `Stat(STATSTG*, DWORD)`,
        // `Seek(LARGE_INTEGER, DWORD, ULARGE_INTEGER*)` and `Read(void*, ULONG, ULONG*)`, each
        // with buffers that live through the call.
        unsafe {
            let mut statistics: StreamStatistics = std::mem::zeroed();
            let stat: unsafe extern "system" fn(*mut c_void, *mut StreamStatistics, u32) -> HResult =
                std::mem::transmute(stream.method(stream_methods::STAT));
            check(stat(stream.0, &mut statistics, STAT_WITHOUT_NAME))?;
            // `checked((int)stat.cbSize)`.
            let length = i32::try_from(statistics.size).map_err(|_| Failure::Other(Error::Overflow))?;
            let mut thumbnail = vec![0_u8; length as usize];

            let seek: unsafe extern "system" fn(*mut c_void, i64, u32, *mut u64) -> HResult =
                std::mem::transmute(stream.method(stream_methods::SEEK));
            check(seek(stream.0, 0, 0, std::ptr::null_mut()))?;

            let read: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *mut u32) -> HResult =
                std::mem::transmute(stream.method(stream_methods::READ));
            check(read(stream.0, thumbnail.as_mut_ptr().cast(), length as u32, std::ptr::null_mut()))?;
            Ok(thumbnail)
        }
    }

    /// `EncodePackedStream`: one JPEG frame of `width` x `width` pixels into the stream.
    pub(super) fn encode_packed_stream(
        output: &ComPointer,
        stereo_rgb: &[u8],
        width: i32,
        eye_size: i32,
        quality: i32,
        cancellation_token: &CancellationToken,
    ) -> Result<(), Failure> {
        let create_instance = system_function(c"ole32.dll", c"CoCreateInstance")?;
        // SAFETY: every call below follows the method tables of `IWICBitmapEncoder`,
        // `IWICBitmapFrameEncode` and `IPropertyBag2` as the Windows headers declare them (the
        // C# interfaces list the same methods in the same order); all pointers handed over live
        // through their call, and each returned interface pointer is owned by a `ComPointer`.
        // The pointers are released in the order of the C#'s `finally`: options, frame, encoder
        // (locals are dropped in the reverse order of their declaration).
        unsafe {
            let create_instance: unsafe extern "system" fn(*const Guid, *mut c_void, u32, *const Guid, *mut *mut c_void) -> HResult =
                std::mem::transmute(create_instance);
            let mut encoder_pointer: *mut c_void = std::ptr::null_mut();
            check(create_instance(&ENCODER_CLASS, std::ptr::null_mut(), CLSCTX_SERVER, &BITMAP_ENCODER, &mut encoder_pointer))?;
            let encoder = ComPointer(encoder_pointer);

            let initialize: unsafe extern "system" fn(*mut c_void, *mut c_void, i32) -> HResult =
                std::mem::transmute(encoder.method(encoder_methods::INITIALIZE));
            check(initialize(encoder.0, output.0, NO_CACHE))?;

            let create_new_frame: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut *mut c_void) -> HResult =
                std::mem::transmute(encoder.method(encoder_methods::CREATE_NEW_FRAME));
            let mut frame_pointer: *mut c_void = std::ptr::null_mut();
            let mut settings_pointer: *mut c_void = std::ptr::null_mut();
            let created = create_new_frame(encoder.0, &mut frame_pointer, &mut settings_pointer);
            let frame = (!frame_pointer.is_null()).then(|| ComPointer(frame_pointer));
            let settings = (!settings_pointer.is_null()).then(|| ComPointer(settings_pointer));
            check(created)?;
            let (Some(frame), Some(settings)) = (frame.as_ref(), settings.as_ref()) else {
                return Err(Failure::Com(PROCEDURE_NOT_FOUND));
            };

            let write: unsafe extern "system" fn(*mut c_void, u32, *const Property, *const Variant) -> HResult =
                std::mem::transmute(settings.method(property_bag_methods::WRITE));
            let zero_class = Guid { data1: 0, data2: 0, data3: 0, data4: [0; 8] };

            let quality_name = wide("ImageQuality");
            let quality_option = Property {
                kind: 0,
                variant_type: VARIANT_FLOAT,
                clipboard_format: 0,
                hint: 0,
                name: quality_name.as_ptr(),
                class: zero_class,
            };
            let mut quality_value = Variant { variant_type: VARIANT_FLOAT, reserved: [0; 3], value: [0; 16] };
            quality_value.value[..4].copy_from_slice(&(quality as f32 / 10.0_f32).to_le_bytes());
            check(write(settings.0, 1, &quality_option, &quality_value))?;

            let sampling_name = wide("JpegYCrCbSubsampling");
            let sampling_option = Property {
                kind: 0,
                variant_type: VARIANT_BYTE,
                clipboard_format: 0,
                hint: 0,
                name: sampling_name.as_ptr(),
                class: zero_class,
            };
            let mut sampling_value = Variant { variant_type: VARIANT_BYTE, reserved: [0; 3], value: [0; 16] };
            sampling_value.value[0] = HORIZONTAL_CHROMA_SUBSAMPLING;
            check(write(settings.0, 1, &sampling_option, &sampling_value))?;

            let initialize_frame: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HResult =
                std::mem::transmute(frame.method(frame_methods::INITIALIZE));
            check(initialize_frame(frame.0, settings.0))?;

            let set_size: unsafe extern "system" fn(*mut c_void, u32, u32) -> HResult =
                std::mem::transmute(frame.method(frame_methods::SET_SIZE));
            check(set_size(frame.0, width as u32, width as u32))?;

            let set_pixel_format: unsafe extern "system" fn(*mut c_void, *mut Guid) -> HResult =
                std::mem::transmute(frame.method(frame_methods::SET_PIXEL_FORMAT));
            let mut format = BGR24;
            check(set_pixel_format(frame.0, &mut format))?;
            if format != BGR24 {
                return Err(Failure::Other(Error::Io(std::io::Error::other(
                    "Windows did not accept 24-bit pixels for the JPEG export.",
                ))));
            }

            // `WritePackedRows`.
            let write_pixels: unsafe extern "system" fn(*mut c_void, u32, u32, u32, *const u8) -> HResult =
                std::mem::transmute(frame.method(frame_methods::WRITE_PIXELS));
            let (stride, band_bytes) = band_layout(width)?;
            let mut band = vec![0_u8; band_bytes as usize];
            let mut first_row = 0;
            while first_row < width {
                throw_if_cancellation_requested(cancellation_token)?;
                let rows = BAND_ROWS.min(width - first_row);
                fill_band(&mut band, stereo_rgb, width, eye_size, first_row, rows);
                check(write_pixels(frame.0, rows as u32, stride as u32, (rows * stride) as u32, band.as_ptr()))?;
                first_row += BAND_ROWS;
            }

            throw_if_cancellation_requested(cancellation_token)?;
            let commit_frame: unsafe extern "system" fn(*mut c_void) -> HResult =
                std::mem::transmute(frame.method(frame_methods::COMMIT));
            check(commit_frame(frame.0))?;
            let commit: unsafe extern "system" fn(*mut c_void) -> HResult = std::mem::transmute(encoder.method(encoder_methods::COMMIT));
            check(commit(encoder.0))?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Not a C# test (the C# has none for this class): the band of a 4 x 2 stereo picture.
    #[test]
    fn a_band_holds_each_eye_centred_in_its_own_rows_as_blue_green_red() {
        // Two eyes of 2 x 2 pixels side by side; pixel (eye, row, column) has red = 10 * eye + 2 * row + column + 1.
        let (width, eye_size) = (4, 2);
        let mut stereo_rgb = Vec::new();
        for row in 0..2_u8 {
            for eye in 0..2_u8 {
                for column in 0..2_u8 {
                    let red = 10 * eye + 2 * row + column + 1;
                    stereo_rgb.extend([red, 100 + red, 200 + red]);
                }
            }
        }

        let (stride, band_bytes) = band_layout(width).unwrap();
        assert_eq!((12, 12 * 32), (stride, band_bytes));
        let mut band = vec![0_u8; band_bytes as usize];
        fill_band(&mut band, &stereo_rgb, width, eye_size, 0, 4);

        let row = |index: usize| &band[index * 12..index * 12 + 12];
        // Left eye, its two rows: one black pixel, the eye's two pixels (blue, green, red), one black pixel.
        assert_eq!([0, 0, 0, 201, 101, 1, 202, 102, 2, 0, 0, 0], row(0));
        assert_eq!([0, 0, 0, 203, 103, 3, 204, 104, 4, 0, 0, 0], row(1));
        // Right eye below it.
        assert_eq!([0, 0, 0, 211, 111, 11, 212, 112, 12, 0, 0, 0], row(2));
        assert_eq!([0, 0, 0, 213, 113, 13, 214, 114, 14, 0, 0, 0], row(3));
    }

    /// Not a C# test: the thumbnail takes the pixel under each of its pixels' centres.
    #[test]
    fn the_thumbnail_samples_the_centres_of_its_pixels() {
        let (width, eye_size) = (320, 160);
        let mut stereo_rgb = vec![0_u8; (width * eye_size * 3) as usize];
        for row in 0..eye_size {
            for column in 0..width {
                let index = ((row * width + column) * 3) as usize;
                stereo_rgb[index] = (column % 251) as u8;
                stereo_rgb[index + 1] = (row % 251) as u8;
            }
        }

        let small = reduce_for_thumbnail(&stereo_rgb, width, eye_size);
        assert_eq!(160 * 80 * 3, small.len());
        // Thumbnail pixel (row 3, column 5) shows source pixel (row 7, column 11).
        let pixel = &small[(3 * 160 + 5) * 3..][..3];
        assert_eq!([11, 7, 0], pixel);
    }

    /// Not a C# test: a real encode through Windows Imaging Component of a small picture. (The
    /// product only uses the 16,384 pixel size, which needs 800 MB; the code path is the same.)
    #[cfg(windows)]
    #[test]
    fn windows_writes_a_square_jpeg_and_a_thumbnail() {
        use crate::support::test_support::ScratchFolder;

        let (width, eye_size) = (64, 32);
        let mut stereo_rgb = vec![0_u8; (width * eye_size * 3) as usize];
        for (index, pixel) in stereo_rgb.chunks_exact_mut(3).enumerate() {
            pixel.copy_from_slice(&[(index % 64 * 4) as u8, (index / 64 * 8) as u8, 128]);
        }

        let folder = ScratchFolder::new("windows_writes_a_square_jpeg_and_a_thumbnail");
        let path = folder.path_text_of("square.jpg");
        let thumbnail = encode_360(&path, &stereo_rgb, width, eye_size, 9, &CancellationToken::none()).unwrap();

        let jpeg = std::fs::read(&path).unwrap();
        assert_eq!([0xFF, 0xD8], jpeg[..2], "a JPEG file starts with the start-of-image marker");
        assert_eq!((64, 64), read_jpeg_size(&jpeg));
        assert_eq!([0xFF, 0xD8], thumbnail[..2]);
        assert_eq!((160, 160), read_jpeg_size(&thumbnail));

        // The file exists now: the stream is opened for creating only.
        let again = encode_360(&path, &stereo_rgb, width, eye_size, 9, &CancellationToken::none());
        assert!(matches!(again, Err(Error::Io(_))), "{again:?}");

        let cancelled = crate::CancellationTokenSource::new();
        cancelled.cancel();
        let other_path = folder.path_text_of("cancelled.jpg");
        assert!(matches!(encode_360(&other_path, &stereo_rgb, width, eye_size, 9, &cancelled.token()), Err(Error::Cancelled)));
        assert!(!std::path::Path::new(&other_path).exists());
    }

    /// Width and height from the first start-of-frame segment of a JPEG file.
    #[cfg(windows)]
    fn read_jpeg_size(jpeg: &[u8]) -> (i32, i32) {
        let mut position = 2;
        while position + 9 < jpeg.len() {
            assert_eq!(0xFF, jpeg[position], "a marker is expected at byte {position}");
            let marker = jpeg[position + 1];
            let length = usize::from(u16::from_be_bytes([jpeg[position + 2], jpeg[position + 3]]));
            if (0xC0..=0xC2).contains(&marker) {
                let height = i32::from(u16::from_be_bytes([jpeg[position + 5], jpeg[position + 6]]));
                let width = i32::from(u16::from_be_bytes([jpeg[position + 7], jpeg[position + 8]]));
                return (width, height);
            }

            position += 2 + length;
        }

        panic!("the JPEG has no start-of-frame segment");
    }
}
