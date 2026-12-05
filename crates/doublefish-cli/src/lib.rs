//! Port of `src/DoubleFish.Cli`: the command-line converter `doublefish`.
//!
//! One file per C# file: [`program`] is `Program.cs`, [`help_text`] is `HelpText.cs`,
//! [`command_line`] is the `CommandLine` folder (the hand-rolled argument parsing) and
//! [`commands`] the `Commands` folder (one module per command). The C# is asynchronous (`Task`);
//! here every command blocks until it is done, like the engine.
//!
//! Four modules have no C# file:
//!
//! - [`error`]: the exceptions `Program.Main` tells apart, as one error enum;
//! - [`console`]: `Console.Out` and `Console.Error` (line ends and, on Windows, the text encoding
//!   of redirected output);
//! - [`cancel_key`]: `Console.CancelKeyPress`;
//! - [`core_access`]: the calls into items of `doublefish-core` that are not public yet (the cargo
//!   feature `full`).

pub mod cancel_key;
pub mod command_line;
pub mod commands;
pub mod console;
pub mod core_access;
pub mod error;
pub mod exit_codes;
pub mod help_text;
pub mod mcp;
pub mod program;

pub use error::{CliError, Result};

#[cfg(test)]
mod tests;
