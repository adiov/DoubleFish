//! Port of `FFmpegLocator` in `src/DoubleFish.Core/Sink/VideoSink.cs`: finds the program that really is ffmpeg,
//! and checks an output path, before anything is started.

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::support::dotnet_path::{directory_exists, file_exists, get_directory_name, get_full_path};

use super::video_sink::VideoSinkError;

pub(crate) struct FFmpegLocator;

impl FFmpegLocator {
    /// The executable to start for `path`. A bare name is looked up where Windows would find it; a
    /// launcher that only starts the real program as its child and waits (the Chocolatey shim is one) is replaced by
    /// the program it starts, so that the process this sink holds, writes to and kills IS ffmpeg. Anything that cannot
    /// be resolved is returned unchanged (starting it then fails with the system's own message).
    pub(crate) fn resolve(path: &str) -> String {
        #[cfg(windows)]
        {
            use std::collections::HashMap;
            use std::sync::{Mutex, OnceLock};

            // StringComparer.OrdinalIgnoreCase.
            static RESOLVED: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
            let key = path.to_uppercase();
            let cache = RESOLVED.get_or_init(|| Mutex::new(HashMap::new()));
            if let Some(found) = super::threading::lock(cache).get(&key) {
                return found.clone();
            }

            let resolved = windows::resolve_core(path);
            super::threading::lock(cache).entry(key).or_insert(resolved).clone()
        }

        #[cfg(not(windows))]
        {
            path.to_string()
        }
    }

    /// `FileVersionInfo.ProductName` and `.FileDescription` of a program file (empty when it has none).
    #[cfg(windows)]
    pub(crate) fn version_names(file: &str) -> (String, String) {
        windows::version_names(file)
    }

    /// Refuses an output path nothing can be written to, before a frame is encoded: the folder must exist, the path
    /// must not be a folder, and the file must be creatable (a file that exists must be open for writing; it is not
    /// changed). A file created for the check is removed again.
    ///
    /// Fails with [`VideoSinkError::Sink`] when the path cannot be written; the message says why.
    pub(crate) fn check_output_writable(output_path: &str) -> Result<(), VideoSinkError> {
        let full = get_full_path(output_path)
            .map_err(|message| VideoSinkError::Sink(format!("The output path \"{output_path}\" is not a valid path: {message}")))?;

        if directory_exists(&full) {
            return Err(VideoSinkError::Sink(format!("The output path \"{full}\" is a folder.")));
        }

        let folder = get_directory_name(&full);
        if !folder.as_deref().is_some_and(directory_exists) {
            return Err(VideoSinkError::Sink(format!(
                "The output file \"{full}\" cannot be written: the folder \"{}\" does not exist.",
                folder.unwrap_or_default()
            )));
        }

        let attempt = if file_exists(&full) {
            std::fs::OpenOptions::new().write(true).open(&full).map(drop)
        } else {
            std::fs::OpenOptions::new().write(true).create_new(true).open(&full).map(drop).and_then(|()| std::fs::remove_file(&full))
        };
        attempt.map_err(|error| VideoSinkError::Sink(format!("The output file \"{full}\" cannot be written: {error}")))
    }
}

/// What a finished helper process left: its exit code, and what it wrote to its two output streams.
pub(crate) struct ProcessOutput {
    pub(crate) exit_code: i32,
    pub(crate) output: String,
    pub(crate) errors: String,
}

/// Runs a program to its end with nothing on its standard input and collects what it writes. `Ok(None)` when it
/// had to be ended because it took longer than `limit`.
pub(crate) fn run_to_end(program: &str, arguments: &[String], limit: Duration) -> std::io::Result<Option<ProcessOutput>> {
    let mut command = Command::new(program);
    command.args(arguments).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }

    let mut child = command.spawn()?;
    let mut output_pipe = child.stdout.take();
    let mut error_pipe = child.stderr.take();
    let output_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        if let Some(pipe) = output_pipe.as_mut() {
            let _ = pipe.read_to_end(&mut bytes);
        }

        String::from_utf8_lossy(&bytes).into_owned()
    });
    let error_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        if let Some(pipe) = error_pipe.as_mut() {
            let _ = pipe.read_to_end(&mut bytes);
        }

        String::from_utf8_lossy(&bytes).into_owned()
    });

    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }

        if start.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }

        std::thread::sleep(Duration::from_millis(5));
    };

    Ok(Some(ProcessOutput {
        exit_code: status.code().unwrap_or(-1),
        output: output_reader.join().unwrap_or_default(),
        errors: error_reader.join().unwrap_or_default(),
    }))
}

#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::time::Duration;

    use crate::support::dotnet_path::{file_exists, get_extension, get_full_path};
    use crate::support::dotnet_text::equals_ordinal_ignore_case;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        fn GetSystemDirectoryW(buffer: *mut u16, size: u32) -> u32;
        fn GetWindowsDirectoryW(buffer: *mut u16, size: u32) -> u32;
    }

    pub(super) fn resolve_core(path: &str) -> String {
        let Some(file) = find(path) else {
            return path.to_string();
        };

        let (product_name, file_description) = version_names(&file);
        let shim = product_name.to_lowercase().contains("shim") || file_description.to_lowercase().contains("shim");
        match shim.then(|| shim_target(&file)).flatten() {
            Some(target) => target,
            None => file,
        }
    }

    fn existing(candidate: &str) -> Option<String> {
        if file_exists(candidate) {
            return get_full_path(candidate).ok();
        }

        let with_extension = format!("{candidate}.exe");
        if get_extension(candidate).is_empty() && file_exists(&with_extension) {
            return get_full_path(&with_extension).ok();
        }

        None
    }

    fn find(path: &str) -> Option<String> {
        if path.contains('\\') || path.contains('/') || std::path::Path::new(path).has_root() || path.as_bytes().get(1) == Some(&b':') {
            return existing(path);
        }

        // The order in which CreateProcess looks for a bare name.
        let mut folders: Vec<String> = Vec::new();
        if let Some(folder) = std::env::current_exe().ok().and_then(|program| program.parent().map(|folder| folder.to_string_lossy().into_owned())) {
            folders.push(folder);
        }

        if let Ok(folder) = std::env::current_dir() {
            folders.push(folder.to_string_lossy().into_owned());
        }

        folders.extend(system_folder(true));
        folders.extend(system_folder(false));
        let path_variable = std::env::var("PATH").unwrap_or_default();
        folders.extend(path_variable.split(';').map(str::trim).filter(|folder| !folder.is_empty()).map(str::to_string));
        folders.iter().find_map(|folder| {
            let folder = folder.trim_matches('"');
            if folder.is_empty() || folder.contains('\0') {
                return None;
            }

            existing(&std::path::Path::new(folder).join(path).to_string_lossy())
        })
    }

    /// `Environment.SystemDirectory` or the Windows folder.
    fn system_folder(system32: bool) -> Option<String> {
        let mut buffer = [0_u16; 520];
        // SAFETY: a buffer of the length named.
        let length = unsafe {
            if system32 {
                GetSystemDirectoryW(buffer.as_mut_ptr(), buffer.len() as u32)
            } else {
                GetWindowsDirectoryW(buffer.as_mut_ptr(), buffer.len() as u32)
            }
        } as usize;
        (length > 0 && length < buffer.len()).then(|| String::from_utf16_lossy(&buffer[..length]))
    }

    fn wide(text: &str) -> Vec<u16> {
        std::ffi::OsStr::new(text).encode_wide().chain(std::iter::once(0)).collect()
    }

    /// `FileVersionInfo.ProductName` and `.FileDescription` (empty when the file has none), read through
    /// version.dll, which is loaded at run time (see `support/cmath.rs` for why nothing is imported at link time).
    pub(super) fn version_names(file: &str) -> (String, String) {
        type GetSize = unsafe extern "system" fn(*const u16, *mut u32) -> u32;
        type GetInfo = unsafe extern "system" fn(*const u16, u32, u32, *mut c_void) -> i32;
        type Query = unsafe extern "system" fn(*const c_void, *const u16, *mut *mut c_void, *mut u32) -> i32;

        let nothing = (String::new(), String::new());
        // SAFETY: NUL-terminated names; version.dll is a system library that stays loaded.
        let (get_size, get_info, query) = unsafe {
            let module = LoadLibraryA(c"version.dll".as_ptr().cast());
            if module.is_null() {
                return nothing;
            }

            let get_size = GetProcAddress(module, c"GetFileVersionInfoSizeW".as_ptr().cast());
            let get_info = GetProcAddress(module, c"GetFileVersionInfoW".as_ptr().cast());
            let query = GetProcAddress(module, c"VerQueryValueW".as_ptr().cast());
            if get_size.is_null() || get_info.is_null() || query.is_null() {
                return nothing;
            }

            (
                std::mem::transmute::<*mut c_void, GetSize>(get_size),
                std::mem::transmute::<*mut c_void, GetInfo>(get_info),
                std::mem::transmute::<*mut c_void, Query>(query),
            )
        };

        let file_name = wide(file);
        let mut ignored = 0_u32;
        // SAFETY: a NUL-terminated path.
        let size = unsafe { get_size(file_name.as_ptr(), &raw mut ignored) };
        if size == 0 {
            return nothing;
        }

        let mut block = vec![0_u8; size as usize];
        // SAFETY: a block of the size the system asked for.
        if unsafe { get_info(file_name.as_ptr(), 0, size, block.as_mut_ptr().cast()) } == 0 {
            return nothing;
        }

        let value = |sub_block: &str| -> Option<(*mut c_void, u32)> {
            let name = wide(sub_block);
            let mut pointer: *mut c_void = std::ptr::null_mut();
            let mut length = 0_u32;
            // SAFETY: the block read above; the pointer returned points into it.
            let found = unsafe { query(block.as_ptr().cast(), name.as_ptr(), &raw mut pointer, &raw mut length) };
            (found != 0 && !pointer.is_null() && length > 0).then_some((pointer, length))
        };

        // The languages the file names first, then the ones .NET tries: U.S. English in Unicode, in the Windows
        // code page, and without one.
        let mut languages: Vec<String> = Vec::new();
        if let Some((pointer, length)) = value("\\VarFileInfo\\Translation") {
            for index in 0..(length as usize / 4) {
                // SAFETY: `length` bytes of pairs of 16-bit words inside the block.
                let (language, code_page) = unsafe {
                    let pair = pointer.cast::<u16>().add(index * 2);
                    (pair.read_unaligned(), pair.add(1).read_unaligned())
                };
                languages.push(format!("{language:04X}{code_page:04X}"));
            }
        }

        languages.extend(["040904B0", "040904E4", "04090000"].map(str::to_string));
        let text = |name: &str| -> String {
            languages
                .iter()
                .find_map(|language| value(&format!("\\StringFileInfo\\{language}\\{name}")))
                .map(|(pointer, length)| {
                    // SAFETY: `length` 16-bit characters inside the block.
                    let characters = unsafe { std::slice::from_raw_parts(pointer.cast::<u16>(), length as usize) };
                    let end = characters.iter().position(|&character| character == 0).unwrap_or(characters.len());
                    String::from_utf16_lossy(&characters[..end])
                })
                .unwrap_or_default()
        };

        (text("ProductName"), text("FileDescription"))
    }

    /// What a ShimGen launcher starts: it says so when asked with `--shimgen-noop` (and starts nothing).
    fn shim_target(shim: &str) -> Option<String> {
        let output = super::run_to_end(shim, &["--shimgen-noop".to_string()], Duration::from_secs(10)).ok()??;
        const LABEL: &str = "path to executable:";
        for line in output.output.split('\n') {
            if let Some(at) = line.to_ascii_lowercase().find(LABEL) {
                let target = line[at + LABEL.len()..].trim();
                let full = get_full_path(target).ok()?;
                return (file_exists(target) && !equals_ordinal_ignore_case(&full, shim)).then_some(full);
            }
        }

        None
    }
}
