fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // ld otherwise records the absolute Cargo output path in LC_ID_DYLIB.
        // rustc's source path remapping does not cover this Mach-O load command.
        println!("cargo::rustc-link-arg-cdylib=-Wl,-install_name,@rpath/DoubleFish.ofx");
    }
}
