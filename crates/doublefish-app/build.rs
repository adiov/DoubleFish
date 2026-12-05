use std::{env, path::PathBuf};

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if cfg!(all(windows, target_arch = "x86_64")) && env::var("TARGET").as_deref() == Ok("x86_64-pc-windows-gnullvm") {
        // The self-contained Rust toolchain lacks some Win32 import libraries used by
        // the clipboard backend. LLD can import from the system DLLs directly. Search
        // them last so the toolchain's own C runtime libraries still take precedence.
        println!("cargo::rerun-if-env-changed=SystemRoot");
        let system = PathBuf::from(env::var_os("SystemRoot").expect("Windows system directory")).join("System32");
        println!("cargo::rustc-link-arg=-L{}", system.display());
    }
}
