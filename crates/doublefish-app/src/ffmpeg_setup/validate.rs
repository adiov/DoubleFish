//! Check the verified download in its staging folder before activating it.
//! Query the build's capabilities without requiring a GPU on this machine.

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use doublefish_core::api::FFmpegToolPaths;

/// External packages own their version number. Verify that both tools run.
pub(super) fn external(tools: &FFmpegToolPaths, cancel: &AtomicBool) -> Result<(), String> {
    for path in [&tools.ffmpeg_path, &tools.ffprobe_path] {
        let mut check = Command::new(path);
        check.arg("-version").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        super::run(&mut check, cancel, Duration::from_secs(15), || {}).map_err(|e| format!("Couldn’t run {path}. {e}"))?;
    }
    Ok(())
}

pub(super) fn pair(dir: &Path, version: &str, cancel: &AtomicBool) -> Result<(), String> {
    for tool in ["ffmpeg", "ffprobe"] {
        let banner = probe(dir, tool, &["-version"], cancel)?;
        check_version(&banner, tool, version)?;
    }

    // Codecs and filters list flags, the exact name, then a description.
    let ffmpeg = |args: &[&str]| probe(dir, "ffmpeg", args, cancel);
    let encoders = ffmpeg(&["-encoders"])?;
    require(&encoders, 1, &["libx264", "libx265", "aac", "png", "mjpeg", "dpx", "rawvideo"])?;
    #[cfg(windows)]
    require(&encoders, 1, &["h264_nvenc", "hevc_nvenc", "prores_ks"])?;
    #[cfg(target_os = "macos")]
    require(&encoders, 1, &["h264_videotoolbox", "hevc_videotoolbox", "prores_videotoolbox"])?;

    require(&ffmpeg(&["-decoders"])?, 1, &["h264", "hevc", "aac", "mjpeg", "rawvideo", "pam"])?;
    require(&ffmpeg(&["-filters"])?, 1, &["v360", "lut3d", "scale", "hstack"])?;
    #[cfg(windows)]
    {
        // Upscaling needs the custom shader option in Gyan's full build.
        require(&ffmpeg(&["-hwaccels"])?, 0, &["vulkan"])?;
        require(&ffmpeg(&["-h", "filter=libplacebo"])?, 0, &["custom_shader_path"])?;
    }
    Ok(())
}

fn check_version(banner: &str, tool: &str, version: &str) -> Result<(), String> {
    let mut fields = banner.lines().next().unwrap_or_default().split_ascii_whitespace();
    if fields.next() != Some(tool)
        || fields.next() != Some("version")
        || fields.next().and_then(|v| v.split('-').next()) != Some(version)
    {
        return Err(format!("Expected {tool} version {version} in the download."));
    }
    Ok(())
}

fn require(list: &str, column: usize, names: &[&str]) -> Result<(), String> {
    for &name in names {
        if !list.lines().any(|line| line.split_ascii_whitespace().nth(column) == Some(name)) {
            return Err(format!("The downloaded FFmpeg build lacks {name} support."));
        }
    }
    Ok(())
}

fn probe(dir: &Path, tool: &str, args: &[&str], cancel: &AtomicBool) -> Result<String, String> {
    // These lists can fill a pipe while the installer polls for cancellation.
    let path = dir.join("verify.txt");
    let file = File::create_new(&path).map_err(|e| format!("Could not prepare the {tool} check. {e}"))?;
    let mut command = Command::new(dir.join(format!("{tool}{}", std::env::consts::EXE_SUFFIX)));
    command.arg("-hide_banner").args(args).stdin(Stdio::null()).stderr(Stdio::null()).stdout(file);
    let status = super::run(&mut command, cancel, Duration::from_secs(20), || {});
    drop(command);
    let result = status.and_then(|_| {
        let mut output = String::new();
        File::open(&path)
            .and_then(|file| file.take(256 * 1024).read_to_string(&mut output))
            .map_err(|e| format!("Could not read the {tool} check. {e}"))?;
        Ok(output)
    });
    let _ = fs::remove_file(path);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_the_tool_and_full_release_number_before_the_vendor_suffix() {
        assert!(check_version("ffmpeg version 9.1-full_build-www.gyan.dev Copyright", "ffmpeg", "9.1").is_ok());
        assert!(check_version("ffprobe version 9.1-https://www.martin-riedl.de", "ffprobe", "9.1").is_ok());
        for banner in ["ffprobe version 9.1", "ffmpeg version 9.10", "ffmpeg version 9.1.1", "ffmpeg version 9.0.2", ""] {
            assert!(check_version(banner, "ffmpeg", "9.1").is_err());
        }
    }

    #[test]
    fn descriptions_and_longer_names_cannot_satisfy_a_missing_capability() {
        let codecs = " V....D libx264rgb  libx264 H.264\r\n V....D libx265  H.265\r\n";
        assert!(require(codecs, 1, &["libx265"]).is_ok());
        assert!(require(codecs, 1, &["libx265", "libx264"]).unwrap_err().contains("libx264"));
        assert!(require(" TS v360 V->V\n .S lut3d V->V", 1, &["v360", "lut3d"]).is_ok());
        assert!(require("  custom_shader_path <string>  Path", 0, &["custom_shader_path"]).is_ok());
        assert!(require("  custom_shader_bin <binary>  Shader", 0, &["custom_shader_path"]).is_err());
    }
}
