//! Port of src/DoubleFish.Cli/Program.cs.
//!
//! Entry point of the command-line converter. It picks the command named by the first argument,
//! runs it, and turns every expected kind of failure into one line on standard error and a
//! non-zero exit code (see [`crate::exit_codes`]).

use doublefish_core::support::dotnet_text;
use doublefish_core::CancellationToken;

use crate::cancel_key;
use crate::commands::{
    convert_command, detect_circles_command, inspect_command, link_command, presets_command, preview_command, probe_command,
};
use crate::console;
use crate::exit_codes;
use crate::help_text;
use crate::{CliError, Result};

/// `Program.Main`: runs the command line and returns the exit code of the process.
pub fn main<Argument: AsRef<str>>(arguments: &[Argument]) -> i32 {
    // The MCP client's pipe and process lifetime control this mode. Keep the default
    // signal handlers so the host can terminate an unresponsive subprocess.
    if arguments.first().map(AsRef::as_ref) == Some("mcp") {
        return main_with_token(arguments, &CancellationToken::none());
    }
    // Ctrl+C: keep the process alive so that the engine can stop FFmpeg and delete the incomplete
    // output file.
    let cancellation_token = cancel_key::install();
    main_with_token(arguments, &cancellation_token)
}

/// The body of `Program.Main` after the Ctrl+C handler is in place.
pub fn main_with_token<Argument: AsRef<str>>(arguments: &[Argument], cancellation_token: &CancellationToken) -> i32 {
    match run(arguments, cancellation_token) {
        Ok(exit_code) => exit_code,
        Err(CliError::Usage(message)) => {
            console::error_write_line(&format!("error: {message}"));
            console::error_write_line("Run 'doublefish --help' for the list of commands and options.");
            exit_codes::USAGE_ERROR
        }
        Err(CliError::Cancelled) => {
            console::error_write_line("Cancelled.");
            exit_codes::CANCELLED
        }
        Err(CliError::InvalidSettings(problems)) => {
            for problem in problems.iter().filter(|problem| problem.is_error()) {
                console::error_write_line(&format!("error: {}: {}", problem.field, problem.message));
            }

            exit_codes::FAILED
        }
        Err(CliError::FFmpegFailed { message, error_output }) => {
            console::error_write_line(&format!("error: {message}"));
            if !dotnet_text::is_null_or_white_space(Some(&error_output)) {
                console::error_write_line(dotnet_text::trim(&error_output));
            }

            exit_codes::FAILED
        }
        Err(CliError::Failed(message)) => {
            console::error_write_line(&format!("error: {message}"));
            exit_codes::FAILED
        }
        Err(CliError::Unhandled { exception, message }) => {
            // The C# leaves these to crash: .NET prints the exception and ends the process.
            console::error_write_line(&format!("Unhandled exception. {exception}: {message}"));
            exit_codes::UNHANDLED_EXCEPTION
        }
    }
}

fn run<Argument: AsRef<str>>(arguments: &[Argument], cancellation_token: &CancellationToken) -> Result<i32> {
    let first = arguments.first().map(AsRef::as_ref);
    if matches!(first, None | Some("--help" | "-h" | "help" | "/?")) {
        console::out_write(help_text::FULL);
        return Ok(if first.is_none() { exit_codes::USAGE_ERROR } else { exit_codes::SUCCESS });
    }

    let command_name = first.unwrap_or_default();
    let command_arguments = &arguments[1..];
    match command_name {
        "mcp" if command_arguments.is_empty() => {
            crate::mcp::serve_stdio(None).map_err(|error| CliError::Failed(format!("MCP transport: {error}")))?;
            Ok(exit_codes::SUCCESS)
        }
        "mcp" => Err(CliError::usage("Usage: doublefish mcp")),
        "convert" => convert_command::run(command_arguments, cancellation_token),
        "link" => link_command::run(command_arguments, cancellation_token),
        "preview" => preview_command::run(command_arguments, cancellation_token),
        "probe" => probe_command::run(command_arguments, cancellation_token),
        "detect-circles" => detect_circles_command::run(command_arguments, cancellation_token),
        "inspect" => inspect_command::run(command_arguments),
        "presets" => presets_command::run(command_arguments),
        _ => Err(CliError::usage(format!("Unknown command '{command_name}'."))),
    }
}
