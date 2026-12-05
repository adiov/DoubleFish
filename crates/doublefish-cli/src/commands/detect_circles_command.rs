//! Port of src/DoubleFish.Cli/Commands/DetectCirclesCommand.cs.
//!
//! `doublefish detect-circles <in> [--time t]`: finds the two image circles in one frame and
//! prints them in the form `--left-circle` and `--right-circle` accept. Works best on a bright,
//! evenly lit frame.

use doublefish_core::lenses::circle_detector;
use doublefish_core::{CancellationToken, TimeSpan};

use crate::command_line::value_parsers::{self, get_full_path};
use crate::command_line::ParsedArguments;
use crate::commands::{describe, global_options};
use crate::console::out_write_line;
use crate::exit_codes;
use crate::Result;

const TIME: &str = "--time";

/// Runs the command.
pub fn run<Argument: AsRef<str>>(command_arguments: &[Argument], cancellation_token: &CancellationToken) -> Result<i32> {
    let arguments = ParsedArguments::parse(command_arguments, &[TIME, global_options::FFMPEG_DIRECTORY], &[], &[])?;
    let input_path = get_full_path(&arguments.require_positionals(&["input clip"])?[0])?;
    global_options::apply(&arguments)?;

    let time = match arguments.get_value(TIME) {
        Some(time_text) => value_parsers::parse_time(TIME, time_text)?,
        None => TimeSpan::ZERO,
    };
    let circles = circle_detector::detect(&input_path, time, cancellation_token)?;

    out_write_line(&format!("left:  {}", describe::circle(&circles.left)));
    out_write_line(&format!("right: {}", describe::circle(&circles.right)));
    out_write_line("(centreX,centreY,radius in source pixels; 'left' is the circle in the left half of the frame)");
    Ok(exit_codes::SUCCESS)
}
