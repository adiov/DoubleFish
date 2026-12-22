//! Load the packaged .ofx itself and run the same scan and render as the Rust tests.
//! Usage: cargo run --release -p doublefish-ofx --example smoke -- path/to/DoubleFish.ofx
#[allow(dead_code)]
#[path = "../tests/host/mod.rs"]
mod host;

use doublefish_ofx::sys::Plugin;
use std::ffi::{c_void, CStr};
use std::path::Path;

#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::c_char;
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(path: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
    }

    // Only the two OpenFX functions may be exported. Read the PE32+ export directory
    // directly so testing a gnullvm package does not require the Visual Studio tools.
    fn check_export_count(path: &Path) {
        let bytes = std::fs::read(path).expect("read plugin");
        let u16_at = |i: usize| u16::from_le_bytes(bytes[i..i + 2].try_into().unwrap()) as usize;
        let u32_at = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        let pe = u32_at(0x3c);
        assert_eq!(&bytes[pe..pe + 4], b"PE\0\0");
        let optional = pe + 24;
        assert_eq!(u16_at(optional), 0x20b);
        let export_rva = u32_at(optional + 112);
        let sections = optional + u16_at(pe + 20);
        for index in 0..u16_at(pe + 6) {
            let section = sections + index * 40;
            let address = u32_at(section + 12);
            if (address..address + u32_at(section + 16)).contains(&export_rva) {
                let directory = u32_at(section + 20) + export_rva - address;
                assert_eq!(u32_at(directory + 20), 2, "export address table");
                assert_eq!(u32_at(directory + 24), 2, "export name table");
                return;
            }
        }
        panic!("no export directory");
    }

    pub struct Library(*mut c_void);

    impl Library {
        pub fn load(path: &Path) -> Self {
            check_export_count(path);
            let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
            // SAFETY: this test is given the absolute path of our packaged library.
            let module = unsafe { LoadLibraryW(wide.as_ptr()) };
            assert!(!module.is_null(), "LoadLibraryW: {}", std::io::Error::last_os_error());
            Self(module)
        }

        pub fn symbol(&self, name: &CStr) -> *mut c_void {
            // SAFETY: self owns a live library, name is NUL-terminated.
            let symbol = unsafe { GetProcAddress(self.0, name.as_ptr()) };
            assert!(!symbol.is_null(), "missing {name:?}");
            symbol
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: called after the smoke session has destroyed instances and unloaded the plugin.
            let result = unsafe { FreeLibrary(self.0) };
            if !std::thread::panicking() {
                assert_ne!(result, 0);
            }
        }
    }
}

#[cfg(unix)]
mod platform {
    use super::*;
    use std::ffi::{c_char, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::process::Command;

    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(module: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(module: *mut c_void) -> i32;
    }

    pub struct Library(*mut c_void);

    impl Library {
        pub fn load(path: &Path) -> Self {
            let mut command = Command::new("nm");
            #[cfg(target_os = "macos")]
            command.arg("-gjU");
            #[cfg(not(target_os = "macos"))]
            command.args(["-D", "--defined-only", "--extern-only"]);
            let output = command.arg(path).output().expect("list exported symbols");
            assert!(output.status.success());
            let symbols = String::from_utf8_lossy(&output.stdout);
            assert_eq!(
                symbols.lines().filter(|line| !line.trim().is_empty()).count(),
                2,
                "{symbols}"
            );
            let path = CString::new(path.as_os_str().as_bytes()).unwrap();
            // SAFETY: load the packaged library with RTLD_NOW.
            let module = unsafe { dlopen(path.as_ptr(), 2) };
            assert!(!module.is_null(), "dlopen failed");
            Self(module)
        }

        pub fn symbol(&self, name: &CStr) -> *mut c_void {
            // SAFETY: self owns a live library, name is NUL-terminated.
            let symbol = unsafe { dlsym(self.0, name.as_ptr()) };
            assert!(!symbol.is_null(), "missing {name:?}");
            symbol
        }
    }

    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: called after the smoke session has destroyed instances and unloaded the plugin.
            let result = unsafe { dlclose(self.0) };
            if !std::thread::panicking() {
                assert_eq!(result, 0);
            }
        }
    }
}

fn main() {
    let path = std::env::args_os().nth(1).expect("expected the packaged .ofx path");
    let path = std::fs::canonicalize(path).expect("find plugin");
    let library = platform::Library::load(&path);
    // SAFETY: these are the two documented C entry points of the just-built library.
    // The returned descriptor and all callbacks are used only while library is loaded.
    unsafe {
        let count: unsafe extern "C" fn() -> i32 = std::mem::transmute(library.symbol(c"OfxGetNumberOfPlugins"));
        let get: unsafe extern "C" fn(i32) -> *const Plugin = std::mem::transmute(library.symbol(c"OfxGetPlugin"));
        assert_eq!(count(), 1);
        assert!(get(-1).is_null() && get(1).is_null());
        host::smoke(get(0).as_ref().expect("plugin descriptor"));
    }
    drop(library);
    println!("DoubleFish OpenFX smoke passed (exports, reload, describe, create, render, destroy, unload).");
}
