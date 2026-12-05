//! Port of src/DoubleFish.Core/FFmpeg/CinemaRawNativeDecoder.cs.
//!
//! Optional in-process LibRaw decoder (`DoubleFish.CrmDecoder.dll`, built from
//! `src/DoubleFish.RawNative`). Its module is kept loaded while native worker threads exist. The
//! library exists for Windows only; on other systems it is "not available", as in the C#
//! (`FindBindings` is null outside Windows).
//!
//! The C# reads are tasks (`Task.Run`); here they block the caller. Dropping the decoder is `Dispose`.

/// Name of the environment variable that names the library.
pub(crate) const ENVIRONMENT_VARIABLE_NAME: &str = "DOUBLEFISH_CRM_NATIVE_PATH";
const LIBRARY_NAME: &str = "DoubleFish.CrmDecoder.dll";

/// The file `FindBindings` looks for: the one the environment variable names (`configured`), or
/// `raw-tools/DoubleFish.CrmDecoder.dll` in the application's folder. `None` when the configured
/// text is no path (`ArgumentException` in the C#) or the file is not there.
fn find_library(configured: Option<&str>, base_directory: Option<&std::path::Path>) -> Option<String> {
    use crate::support::{dotnet_path, dotnet_text};

    let library = match configured.filter(|text| !dotnet_text::is_null_or_white_space(Some(text))) {
        Some(configured) => dotnet_path::get_full_path(dotnet_text::trim(configured).trim_matches('"')).ok()?,
        None => base_directory?.join("raw-tools").join(LIBRARY_NAME).to_string_lossy().into_owned(),
    };
    dotnet_path::file_exists(&library).then_some(library)
}

/// The file the C# would load on this machine now.
fn configured_library() -> Option<String> {
    let configured = std::env::var(ENVIRONMENT_VARIABLE_NAME).ok();
    // `AppContext.BaseDirectory`: the folder of the program.
    let base_directory = std::env::current_exe().ok().and_then(|path| path.parent().map(std::path::Path::to_path_buf));
    find_library(configured.as_deref(), base_directory.as_deref())
}

#[cfg(windows)]
pub(crate) use library::CinemaRawNativeDecoder;
#[cfg(not(windows))]
pub(crate) use unavailable::CinemaRawNativeDecoder;

#[cfg(windows)]
mod library {
    use std::ffi::{c_char, c_void, CStr};
    use std::os::windows::ffi::OsStrExt;
    use std::sync::Mutex;

    use super::super::{ffmpeg_errors, ffmpeg_process, throw_if_cancellation_requested, Error, Result};
    use super::configured_library;
    use crate::api::MediaInfo;
    use crate::CancellationToken;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
        fn SetThreadErrorMode(mode: u32, old_mode: *mut u32) -> i32;
    }

    /// No message box from Windows for a file that is not a library ("Bad Image"): the load just fails.
    /// The .NET runtime sets this for its whole process, which is why `NativeLibrary.TryLoad` shows none.
    const SEM_FAILCRITICALERRORS: u32 = 0x0001;

    /// What `NativeLibrary.TryLoad(path)` passes for a full path: the library's own folder is
    /// searched for what it depends on.
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

    // The delegates of the C#, `CallingConvention.Cdecl`.
    type CreateDecoder = unsafe extern "C" fn(path: *const u16) -> usize;
    type DestroyDecoder = unsafe extern "C" fn(decoder: usize);
    type CancelDecoder = unsafe extern "C" fn(decoder: usize, cancelled: i32);
    type ReadFrame = unsafe extern "C" fn(
        decoder: usize,
        frame: u32,
        width: i32,
        height: i32,
        left: i32,
        top: i32,
        bit_depth: i32,
        quick: i32,
        half_size: i32,
        rgb48: *mut u8,
        buffer_size: usize,
    ) -> i32;
    type NativeReadGreen = unsafe extern "C" fn(
        decoder: usize,
        frame: u32,
        full_width: i32,
        full_height: i32,
        left: i32,
        top: i32,
        width: i32,
        height: i32,
        samples: *mut u16,
        sample_count: usize,
    ) -> i32;
    type DescribeError = unsafe extern "C" fn(status: i32) -> *const c_char;

    /// `Bindings`: the entry points of one loaded library.
    pub(super) struct Bindings {
        create: CreateDecoder,
        destroy: DestroyDecoder,
        set_cancelled: CancelDecoder,
        read: ReadFrame,
        read_green: Option<NativeReadGreen>,
        error: DescribeError,
    }

    /// `Modules`: the libraries loaded so far, by path (compared without regard to case). A
    /// loaded library stays loaded for the life of the process.
    static MODULES: Mutex<Vec<(String, &'static Bindings)>> = Mutex::new(Vec::new());

    /// `NativeLibrary.GetExport` / `TryGetExport`.
    fn export(module: *mut c_void, name: &CStr) -> Option<usize> {
        // SAFETY: a module handle of a loaded library and a NUL-terminated name.
        let address = unsafe { GetProcAddress(module, name.as_ptr().cast()) } as usize;
        (address != 0).then_some(address)
    }

    /// The part of `FindBindings` after the file was found: the entry points of the library,
    /// loading it the first time. `None` when it cannot be loaded or lacks a required entry point.
    pub(super) fn bindings_of(library: &str) -> Option<&'static Bindings> {
        let mut modules = MODULES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, loaded)) = modules.iter().find(|(path, _)| crate::support::dotnet_text::equals_ordinal_ignore_case(path, library)) {
            return Some(loaded);
        }

        let wide: Vec<u16> = std::ffi::OsStr::new(library).encode_wide().chain(std::iter::once(0)).collect();
        let mut previous_mode = 0_u32;
        // SAFETY: a NUL-terminated path; the error mode is this thread's and is put back.
        let module = unsafe {
            let changed = SetThreadErrorMode(SEM_FAILCRITICALERRORS, &raw mut previous_mode) != 0;
            let module = LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH);
            if changed {
                SetThreadErrorMode(previous_mode, std::ptr::null_mut());
            }
            module
        };
        if module.is_null() {
            return None;
        }

        macro_rules! entry {
            ($name:literal) => {
                // SAFETY: the address of the exported function of this name, which has the
                // signature `src/DoubleFish.RawNative/CrmDecoder.cpp` declares for it.
                export(module, $name).map(|address| unsafe { std::mem::transmute::<usize, _>(address) })
            };
        }

        let bindings = (|| {
            Some(Bindings {
                create: entry!(c"CrmDecoderCreate")?,
                destroy: entry!(c"CrmDecoderDestroy")?,
                set_cancelled: entry!(c"CrmDecoderSetCancelled")?,
                read: entry!(c"CrmDecoderRead")?,
                read_green: entry!(c"CrmDecoderReadBayerGreen"),
                error: entry!(c"CrmDecoderError")?,
            })
        })();
        let Some(bindings) = bindings else {
            // `catch (EntryPointNotFoundException)`.
            // SAFETY: the module loaded above, of which nothing is kept.
            unsafe { FreeLibrary(module) };
            return None;
        };

        let bindings: &'static Bindings = Box::leak(Box::new(bindings));
        modules.push((library.to_string(), bindings));
        Some(bindings)
    }

    /// `FindBindings`.
    fn find_bindings() -> Option<&'static Bindings> {
        bindings_of(&configured_library()?)
    }

    /// Optional in-process LibRaw decoder. Its module is kept loaded while native worker threads exist.
    pub(crate) struct CinemaRawNativeDecoder {
        bindings: &'static Bindings,
        /// The library's decoder; 0 once disposed.
        decoder: usize,
        source: MediaInfo,
    }

    impl std::fmt::Debug for CinemaRawNativeDecoder {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.debug_struct("CinemaRawNativeDecoder").field("decoder", &self.decoder).field("source", &self.source.path).finish_non_exhaustive()
        }
    }

    impl CinemaRawNativeDecoder {
        /// `IsAvailable`: true when the library is there and has the entry points (it is loaded to see).
        pub(crate) fn is_available() -> bool {
            find_bindings().is_some()
        }

        /// `SupportsBayerAnalysis`.
        pub(crate) fn supports_bayer_analysis(&self) -> bool {
            self.bindings.read_green.is_some()
        }

        /// `CacheIdentity`: the same number for every decoder of one loaded library.
        pub(crate) fn cache_identity(&self) -> usize {
            std::ptr::from_ref(self.bindings) as usize
        }

        /// `TryOpen`: a decoder of the clip, or `None` without the library or when the library
        /// cannot open the clip.
        pub(crate) fn try_open(source: &MediaInfo) -> Option<CinemaRawNativeDecoder> {
            Self::open_with(find_bindings()?, source)
        }

        pub(super) fn open_with(bindings: &'static Bindings, source: &MediaInfo) -> Option<CinemaRawNativeDecoder> {
            // `[MarshalAs(UnmanagedType.LPWStr)] string path`.
            let path: Vec<u16> = source.path.encode_utf16().chain(std::iter::once(0)).collect();
            // SAFETY: a NUL-terminated UTF-16 path, which the library reads during the call.
            let decoder = unsafe { (bindings.create)(path.as_ptr()) };
            (decoder != 0).then(|| CinemaRawNativeDecoder { bindings, decoder, source: source.clone() })
        }

        /// `DecodeFrameAsync`: develops one frame into a packed RGB48 little-endian buffer. (The
        /// library's decoder does one read at a time, hence `&mut self`.)
        pub(crate) fn decode_frame(
            &mut self,
            frame_index: i64,
            rgb48: &mut [u8],
            quick_development: bool,
            half_size: bool,
            cancellation_token: &CancellationToken,
        ) -> Result<()> {
            // `Task.Run(..., cancellationToken)` does not start its work under a cancelled token.
            throw_if_cancellation_requested(cancellation_token)?;
            // `checked((uint)frameIndex)`.
            let frame = u32::try_from(frame_index).map_err(|_| Error::Overflow)?;
            let (left, top) = self.get_crop_origin();
            let (decoder, read, source) = (self.decoder, self.bindings.read, &self.source);
            let (target, length) = (rgb48.as_mut_ptr(), rgb48.len());
            self.read_into(
                // SAFETY: a live decoder (checked by `read_into`) and a buffer of `length` bytes.
                || unsafe {
                    read(
                        decoder,
                        frame,
                        source.width,
                        source.height,
                        left,
                        top,
                        source.bit_depth,
                        i32::from(quick_development),
                        i32::from(half_size),
                        target,
                        length,
                    )
                },
                cancellation_token,
            )
        }

        /// `ReadBayerGreenAsync`: an area-averaged green plane of `width` x `height` samples from
        /// the original cropped Bayer samples. Fails with [`Error::NotSupported`] when the library
        /// has no such entry point.
        pub(crate) fn read_bayer_green(
            &mut self,
            frame_index: i64,
            values: &mut [u16],
            width: i32,
            height: i32,
            cancellation_token: &CancellationToken,
        ) -> Result<()> {
            let Some(reader) = self.bindings.read_green else {
                return Err(Error::not_supported("This library does not support Bayer analysis."));
            };
            let frame = u32::try_from(frame_index).map_err(|_| Error::Overflow)?;
            let (left, top) = self.get_crop_origin();
            throw_if_cancellation_requested(cancellation_token)?;
            let (decoder, source) = (self.decoder, &self.source);
            let (target, length) = (values.as_mut_ptr(), values.len());
            self.read_into(
                // SAFETY: a live decoder (checked by `read_into`) and a buffer of `length` samples.
                || unsafe { reader(decoder, frame, source.width, source.height, left, top, width, height, target, length) },
                cancellation_token,
            )
        }

        /// `ReadInto`: runs one read of the library, which the token can interrupt.
        fn read_into(&self, read: impl FnOnce() -> i32, cancellation_token: &CancellationToken) -> Result<()> {
            if self.decoder == 0 {
                return Err(Error::invalid_operation("Cannot access a disposed object."));
            }

            let (decoder, set_cancelled) = (self.decoder, self.bindings.set_cancelled);
            // SAFETY: a live decoder; the library's flag may be set from any thread.
            unsafe { set_cancelled(decoder, 0) };
            // `cancellationToken.Register(() => _bindings.SetCancelled(_decoder, 1))`.
            // SAFETY: as above; the registration is finished before this function returns.
            let registration = ffmpeg_process::register_cancellation_kill(cancellation_token, move || unsafe { set_cancelled(decoder, 1) });
            let outcome = (|| {
                throw_if_cancellation_requested(cancellation_token)?;
                let status = read();
                throw_if_cancellation_requested(cancellation_token)?;
                if status != 0 {
                    // SAFETY: the library answers with a static NUL-terminated text, or null.
                    let text = unsafe { (self.bindings.error)(status) };
                    // `Marshal.PtrToStringAnsi`; the library's texts are ASCII.
                    let message = if text.is_null() {
                        "Unknown decoder error.".to_string()
                    } else {
                        // SAFETY: a NUL-terminated text that lives as long as the library.
                        unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
                    };
                    return Err(ffmpeg_errors::failed(format!("LibRaw could not develop the Cinema RAW frame: {message}"), status, message));
                }

                Ok(())
            })();
            registration.finish();
            outcome
        }

        /// `GetCropOrigin`: the corner of the active picture, or (-1, -1) when the library is to
        /// find it.
        fn get_crop_origin(&self) -> (i32, i32) {
            match &self.source.raw_active_crop {
                Some(crop) if crop.width == self.source.width && crop.height == self.source.height => (crop.left, crop.top),
                _ => (-1, -1),
            }
        }
    }

    impl Drop for CinemaRawNativeDecoder {
        fn drop(&mut self) {
            let decoder = std::mem::take(&mut self.decoder);
            if decoder != 0 {
                // SAFETY: the decoder `create` returned, destroyed once.
                unsafe { (self.bindings.destroy)(decoder) };
            }
        }
    }
}

#[cfg(not(windows))]
mod unavailable {
    use super::super::Result;
    use crate::api::MediaInfo;
    use crate::CancellationToken;

    /// The decoder of a system the library does not exist for: no value of it can exist.
    #[derive(Debug)]
    pub(crate) struct CinemaRawNativeDecoder {
        never: std::convert::Infallible,
    }

    impl CinemaRawNativeDecoder {
        /// `IsAvailable`: false, as `FindBindings` is null outside Windows.
        pub(crate) fn is_available() -> bool {
            false
        }

        /// `TryOpen`: `None`, as the C# answers without the library.
        pub(crate) fn try_open(_source: &MediaInfo) -> Option<CinemaRawNativeDecoder> {
            None
        }

        pub(crate) fn supports_bayer_analysis(&self) -> bool {
            match self.never {}
        }

        pub(crate) fn cache_identity(&self) -> usize {
            match self.never {}
        }

        pub(crate) fn decode_frame(
            &mut self,
            _frame_index: i64,
            _rgb48: &mut [u8],
            _quick_development: bool,
            _half_size: bool,
            _cancellation_token: &CancellationToken,
        ) -> Result<()> {
            match self.never {}
        }

        pub(crate) fn read_bayer_green(
            &mut self,
            _frame_index: i64,
            _values: &mut [u16],
            _width: i32,
            _height: i32,
            _cancellation_token: &CancellationToken,
        ) -> Result<()> {
            match self.never {}
        }
    }
}

#[cfg(test)]
#[path = "tests/cinema_raw_native_decoder_tests.rs"]
mod cinema_raw_native_decoder_tests;
