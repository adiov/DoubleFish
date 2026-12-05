//! Port of src/DoubleFish.Core/Color/LutProvider.cs.
//!
//! Supplies the 3D LUT file that implements a [`ColorTransform`]. Built-in conversions are
//! generated from published formulas into a cache folder the first time they are needed; no LUT
//! files ship with the engine.
//!
//! WHAT THE LUT EXPECTS AS INPUT (important for whoever builds the FFmpeg filter graph). The
//! built-in Canon Log LUTs are indexed by FULL-RANGE code values: LUT input 0.0 = 10-bit code 0,
//! input 1.0 = code 1023. That is how the log curves are defined (0% black is code 128, not the
//! video black level 64). FFmpeg's lut3d filter works on RGB, so FFmpeg converts the YUV video to
//! RGB first, and how it does that depends on the clip's colour range tag. Measured with FFmpeg
//! 7.1.1 on a 10-bit luma ramp through an identity LUT:
//!
//! - Clip tagged full range ("pc"): the LUT receives code / 1023 exactly. This is what the
//!   built-in LUTs want. (The one camera-original clip available during development, from an
//!   RF-S 3.9mm lens, is tagged full range; whether every camera body tags its log recordings
//!   this way is not verified.)
//! - Clip tagged limited range ("tv") or untagged: FFmpeg stretches 64..940 to 0..1 first, so the
//!   LUT receives about (code - 64) / 876, clipped below code 64 and above code 940. A built-in
//!   LUT would then render too dark and too contrasty.
//! - Putting `setrange=pc` (or `setparams=range=pc`) in front of lut3d makes FFmpeg treat the
//!   code values as full range whatever the tag says; the LUT then receives code / 1023 again.
//!
//! [`expects_full_range_code_values`] tells the filter graph builder when that override is
//! wanted. Also measured: after lut3d, FFmpeg converts back to YUV in the range the frame is
//! tagged with at that point (full range if the override was used), so the exporter has to
//! convert or tag the output range deliberately.
//!
//! The output of a built-in LUT is full-range Rec.709 R'G'B' (0..1) with BT.709 primaries; the
//! output video should be tagged BT.709. The HDR view-assist LUTs use the input stream's declared
//! range when decoding to RGB.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::SystemTime;

use super::cube_lut::throw_if_null_or_white_space;
use super::{built_in_luts, cube_lut_reader, cube_lut_writer, log_to_rec709_lut_generator, lut_cache, Error, Result};
use crate::api::{BuiltInColorTransform, CanonLog3Mp4Gamut, ColorTransform, ColorTransformKind, MediaInfo};
use crate::support::{dotnet_path, dotnet_text};

/// Paths of built-in LUTs this process has already generated, so that repeated preview renders do
/// not regenerate and re-hash the table. Key: conversion, grid size and cache folder.
static KNOWN_BUILT_IN_PATHS: Mutex<Option<HashMap<BuiltInKey, String>>> = Mutex::new(None);

/// (conversion, grid size, full path of the cache folder).
type BuiltInKey = (BuiltInColorTransform, i32, String);

/// Custom LUT files that have passed [`cube_lut_reader::read`], by full path (Windows paths:
/// compared without regard to case, so the key is the path in upper case), with the file version
/// that was checked.
static VALIDATED_CUSTOM_LUTS: Mutex<Option<HashMap<String, CustomLutVersion>>> = Mutex::new(None);

/// What identifies one state of a file on disk: its size and when it was last written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CustomLutVersion {
    length_bytes: u64,
    last_write_time: Option<SystemTime>,
}

/// A cache is still good after a panic in another thread: every entry is written whole.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Returns the .cube file to hand to `projection::filter_graph_builder::build` for a colour transform.
///
/// `None` for [`ColorTransformKind::None`]. For a built-in conversion, the full path of the
/// generated file in the cache folder (generated now if it is not there yet). For a custom LUT,
/// the full path of the user's file.
///
/// # Errors
/// [`Error::FileNotFound`] when the custom LUT file does not exist; [`Error::InvalidData`] when
/// it is not a valid 3D .cube file.
pub(crate) fn get_lut_path(transform: &ColorTransform) -> Result<Option<String>> {
    let size = if transform.kind == ColorTransformKind::BuiltIn && built_in_luts::is_view_assist(transform.built_in) {
        log_to_rec709_lut_generator::HIGH_PRECISION_SIZE
    } else {
        log_to_rec709_lut_generator::DEFAULT_SIZE
    };
    get_lut_path_using_cache(transform, &lut_cache::default_directory(), size)
}

/// Same as [`get_lut_path`], with the cache folder and the grid size of built-in LUTs chosen by
/// the caller (used by tests, and available for a future "high precision" option).
///
/// `cache_directory`: folder where built-in LUTs are generated; created if missing.
/// `built_in_lut_size`: grid points per axis for built-in LUTs; ignored for custom LUTs.
///
/// # Errors
/// As [`get_lut_path`], and [`Error::Io`] when a built-in LUT could not be written to the cache folder.
pub(crate) fn get_lut_path_using_cache(
    transform: &ColorTransform,
    cache_directory: &str,
    built_in_lut_size: i32,
) -> Result<Option<String>> {
    match transform.kind {
        ColorTransformKind::None => Ok(None),
        ColorTransformKind::BuiltIn => {
            get_built_in_lut_path(transform.built_in, cache_directory, built_in_lut_size).map(Some)
        }
        ColorTransformKind::CustomCubeLut => {
            get_validated_custom_lut_path(transform.custom_cube_lut_path.as_deref()).map(Some)
        }
    }
}

/// True when the LUT for this transform must be fed full-range code values (code / maximum code)
/// regardless of the clip's range tag, i.e. when the filter graph should force `setrange=pc` in
/// front of lut3d. That is the case for every built-in log conversion. Custom LUTs get FFmpeg's
/// normal, tag-driven conversion, which is what a LUT written for ordinary video expects.
pub(crate) fn expects_full_range_code_values(transform: &ColorTransform) -> bool {
    transform.kind == ColorTransformKind::BuiltIn && !built_in_luts::is_hdr_view_assist(transform.built_in)
}

/// These display assists emit Rec.709 RGB. Mark those samples before FFmpeg encodes a preview PNG
/// so it does not write a cHRM chunk from the input video's primaries.
pub(crate) fn preview_output_color_filter(transform: &ColorTransform) -> &'static str {
    if transform.kind == ColorTransformKind::BuiltIn
        && matches!(
            transform.built_in,
            BuiltInColorTransform::CanonLog3Rec709ViewAssist | BuiltInColorTransform::CanonLog3Rec2020ViewAssist
        )
    {
        ",setparams=range=full:color_primaries=bt709:color_trc=bt709:colorspace=gbr"
    } else {
        ""
    }
}

/// Whether this display transform uses one chroma sample for each horizontal pixel pair.
pub(crate) fn shares_input_chroma_pairs(source: &MediaInfo, transform: &ColorTransform) -> bool {
    if source.video_codec != "hevc"
        || !matches!(source.pixel_format.as_str(), "yuv420p10le" | "yuv422p10le")
        || transform.kind != ColorTransformKind::BuiltIn
    {
        return false;
    }

    let color_transfer = source.color_transfer.as_deref();
    let color_matrix = source.color_matrix.as_deref();
    let color_range = source.color_range.as_deref();
    match transform.built_in {
        BuiltInColorTransform::Bt2020PqToRec709 => {
            color_transfer == Some("smpte2084") && color_matrix == Some("bt2020nc") && color_range == Some("tv")
        }
        BuiltInColorTransform::Bt2020HlgToRec709 => {
            color_transfer == Some("arib-std-b67") && color_matrix == Some("bt2020nc") && color_range == Some("tv")
        }
        BuiltInColorTransform::CanonLog3CinemaGamutViewAssist => {
            source.has_recorded_canon_log3 && color_matrix == Some("bt709") && color_range == Some("pc")
        }
        BuiltInColorTransform::CanonLog3Rec709ViewAssist => {
            source.recorded_canon_log3_mp4_gamut == Some(CanonLog3Mp4Gamut::Bt709)
        }
        BuiltInColorTransform::CanonLog3Rec2020ViewAssist => {
            source.recorded_canon_log3_mp4_gamut == Some(CanonLog3Mp4Gamut::Bt2020)
        }
        _ => false,
    }
}

fn get_built_in_lut_path(built_in: BuiltInColorTransform, cache_directory: &str, size: i32) -> Result<String> {
    throw_if_null_or_white_space(cache_directory, "cacheDirectory")?;
    let key = (built_in, size, dotnet_path::get_full_path(cache_directory).map_err(Error::Argument)?);

    // The file may have been deleted since we last handed it out (the cache folder is the user's
    // to clear), so check before trusting it.
    let known_path = lock(&KNOWN_BUILT_IN_PATHS).as_ref().and_then(|paths| paths.get(&key).cloned());
    if let Some(known_path) = known_path {
        if dotnet_path::file_exists(&known_path) {
            return Ok(known_path);
        }
    }

    let cube_text = cube_lut_writer::to_text(&built_in_luts::generate(built_in, size)?);
    let file_name_stem = format!("{}-{size}", built_in_luts::get_file_name_stem(built_in));

    let path = lut_cache::get_or_create_file(cache_directory, &file_name_stem, &cube_text)?;
    lock(&KNOWN_BUILT_IN_PATHS).get_or_insert_with(HashMap::new).insert(key, path.clone());
    Ok(path)
}

fn get_validated_custom_lut_path(custom_cube_lut_path: Option<&str>) -> Result<String> {
    let Some(custom_cube_lut_path) = custom_cube_lut_path.filter(|path| !dotnet_text::is_null_or_white_space(Some(path)))
    else {
        return Err(Error::FileNotFound {
            message: "No .cube file was chosen for the custom LUT.".to_string(),
            path: PathBuf::new(),
        });
    };

    let full_path = dotnet_path::get_full_path(custom_cube_lut_path).map_err(Error::Argument)?;

    // `StringComparer.OrdinalIgnoreCase` compares the upper case forms.
    let key: String = full_path.chars().flat_map(char::to_uppercase).collect();

    // A file that was already read and has not changed since needs no second look. Parsing a
    // 65-point LUT takes about a tenth of a second, and the preview asks for the same file once
    // per slider movement.
    let version = std::fs::metadata(&full_path)
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map(|file| CustomLutVersion { length_bytes: file.len(), last_write_time: file.modified().ok() });
    if let Some(version) = version {
        let validated_version = lock(&VALIDATED_CUSTOM_LUTS).as_ref().and_then(|versions| versions.get(&key).copied());
        if validated_version == Some(version) {
            return Ok(full_path);
        }
    }

    // `read` fails with FileNotFound / InvalidData and a message fit to show to the user. The
    // parsed table is not needed: FFmpeg reads the user's file itself, untouched.
    cube_lut_reader::read(&full_path)?;
    if let Some(version) = version {
        lock(&VALIDATED_CUSTOM_LUTS).get_or_insert_with(HashMap::new).insert(key, version);
    }

    Ok(full_path)
}
