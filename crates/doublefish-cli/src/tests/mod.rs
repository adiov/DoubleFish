//! Ports of the tests of `DoubleFish.Cli`: tests/DoubleFish.Core.Tests/Cli and the tests of other
//! folders that call the command line.
//!
//! Tests that reach an item of `doublefish-core` that is not public yet are behind the cargo
//! feature `full`, like the code they test.

mod synthetic_clip;
mod test_support;

// tests/DoubleFish.Core.Tests/Cli.
mod command_line_tests;
mod precise_options_tests;

// Tests other folders left for this crate.
mod describe_settings_tests;
mod parallax_sidecar_cli_tests;
mod raw_color_tables_cli_tests;
mod video_parallax_cli_tests;

// Not ports: what the port added (console text forms, the values of .NET formats).
mod port_tests;
mod link_command_tests;
