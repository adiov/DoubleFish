//! Port of src/DoubleFish.Cli/Commands/InspectCommand.cs.
//!
//! `doublefish inspect <file>`: prints the VR metadata (Spherical Video V2 boxes `st3d` and
//! `sv3d`) of an MP4 or MOV file, read directly from the file without FFmpeg. The exit code says
//! whether players will treat the file as side-by-side VR180.

use doublefish_core::api::VideoOutputLayout;

use crate::command_line::value_parsers::get_full_path;
use crate::command_line::ParsedArguments;
use crate::commands::describe;
use crate::console::out_write_line;
use crate::core_access::{self, SphericalVideoMetadata};
use crate::exit_codes;
use crate::Result;

const ANY_LAYOUT: &str = "--any-layout";

/// Runs the command.
pub fn run<Argument: AsRef<str>>(command_arguments: &[Argument]) -> Result<i32> {
    let arguments = ParsedArguments::parse(command_arguments, &[], &[ANY_LAYOUT], &[])?;
    let path = get_full_path(&arguments.require_positionals(&["MP4 or MOV file"])?[0])?;

    let metadata = core_access::read_spherical_video_metadata(&path)?;

    out_write_line(&format!("file:              {path}"));
    out_write_line(&format!("video sample type: {}", metadata.sample_entry_type));
    out_write_line(&format!("st3d (stereo):     {}", describe_stereo(&metadata)));
    out_write_line(&format!("sv3d (spherical):  {}", if metadata.has_spherical_box { "present" } else { "absent" }));

    if metadata.has_spherical_box {
        out_write_line(&format!("  written by:      {}", metadata.metadata_source.as_deref().unwrap_or("(not stated)")));
        out_write_line(&format!("  projection:      {}", metadata.projection_type.as_deref().unwrap_or("(none)")));
        out_write_line(&format!(
            "  pose:            yaw {}, pitch {}, roll {} degrees",
            describe::number2(metadata.pose_yaw_degrees),
            describe::number2(metadata.pose_pitch_degrees),
            describe::number2(metadata.pose_roll_degrees)
        ));
        out_write_line(&format!(
            "  bounds:          left {}, right {}, top {}, bottom {} (fraction of the full sphere cut away on each side)",
            describe_fraction(metadata.bounds_left_fraction),
            describe_fraction(metadata.bounds_right_fraction),
            describe_fraction(metadata.bounds_top_fraction),
            describe_fraction(metadata.bounds_bottom_fraction)
        ));
    }

    out_write_line(&format!("VR180 side by side: {}", if metadata.is_vr180_side_by_side { "yes" } else { "no" }));
    if arguments.has_flag(ANY_LAYOUT) {
        let layout = match metadata.detected_layout {
            Some(VideoOutputLayout::Stereo180) => "3D 180° (side by side)",
            Some(VideoOutputLayout::Stereo360) => "3D 360° (top to bottom)",
            Some(VideoOutputLayout::Mono180) => "2D 180°",
            Some(VideoOutputLayout::Mono360) => "2D 360°",
            _ => "(unrecognized)",
        };
        out_write_line(&format!("VR layout:         {layout}"));
        return Ok(if metadata.detected_layout.is_some() { exit_codes::SUCCESS } else { exit_codes::FAILED });
    }

    Ok(if metadata.is_vr180_side_by_side { exit_codes::SUCCESS } else { exit_codes::FAILED })
}

fn describe_stereo(metadata: &SphericalVideoMetadata) -> String {
    match (metadata.stereo_mode_code, &metadata.stereo) {
        (None, _) => "absent".to_string(),
        (Some(code), Some(layout)) => format!("present, mode {code} ({layout})"),
        (Some(code), None) => format!("present, unknown mode {code}"),
    }
}

fn describe_fraction(fraction: Option<f64>) -> String {
    match fraction {
        Some(value) => describe::number(value, 4),
        None => "(none)".to_string(),
    }
}
