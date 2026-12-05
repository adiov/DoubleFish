//! Port of src/DoubleFish.Cli/Commands/PresetsCommand.cs.
//!
//! `doublefish presets`: lists the lens presets `--lens` accepts.

use doublefish_core::api::NormalizedEyeCircle;
use doublefish_core::lenses::lens_presets;

use crate::command_line::ParsedArguments;
use crate::commands::describe;
use crate::console::out_write_line;
use crate::exit_codes;
use crate::Result;

/// Runs the command.
pub fn run<Argument: AsRef<str>>(command_arguments: &[Argument]) -> Result<i32> {
    ParsedArguments::parse(command_arguments, &[], &[], &[])?.require_positionals(&[])?;

    let mut is_first = true;
    for preset in lens_presets::all() {
        out_write_line(&format!("{}{}", preset.id, if is_first { "   (default)" } else { "" }));
        out_write_line(&format!("    {}", preset.name));
        out_write_line(&format!(
            "    {} degrees per circle, eyes {}",
            describe::number2(preset.fov_degrees),
            if preset.swap_eyes { "swapped" } else { "as recorded" }
        ));
        out_write_line(&format!(
            "    circles as fractions of the frame: left {}, right {}",
            describe_circle(&preset.left_circle),
            describe_circle(&preset.right_circle)
        ));
        if !preset.notes.is_empty() {
            out_write_line(&format!("    {}", preset.notes));
        }

        is_first = false;
    }

    Ok(exit_codes::SUCCESS)
}

fn describe_circle(circle: &NormalizedEyeCircle) -> String {
    format!(
        "centre {},{} radius {} of the width",
        describe::number(circle.center_x_fraction, 4),
        describe::number(circle.center_y_fraction, 4),
        describe::number(circle.radius_fraction_of_width, 4)
    )
}
