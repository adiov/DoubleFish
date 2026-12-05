//! Port of `src/DoubleFish.Cli/CommandLine`: the hand-rolled argument parsing.
//!
//! `UsageException.cs` is the case [`crate::CliError::Usage`].

pub mod parsed_arguments;
pub mod value_parsers;

pub use parsed_arguments::{CanBeItsValue, ParsedArguments};
