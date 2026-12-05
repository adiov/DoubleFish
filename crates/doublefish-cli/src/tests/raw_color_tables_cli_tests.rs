//! Port of the command-line tests of the RAW colour choice:
//! `RawColorTablesTests.TheCommandLineChoosesTheSource` (tests/DoubleFish.Core.Tests/Color/RawColorTablesTests.cs)
//! and `ColourModelTests.TheCommandLineChoosesTheColourModelAndItsFile`
//! (tests/DoubleFish.Core.Tests/Color/ColourModelTests.cs).
//!
//! The choice is one per process, so the tests take a lock and put back what they found. The C#
//! sends `Console.Error` to nowhere meanwhile; here the lines of `--raw-tables` go to the test's
//! standard error.

use doublefish_core::color::raw_color_tables::{self, RawColorTableSource};
use doublefish_core::support::dotnet_path;

use super::test_support::{raw_color_choice_lock, TemporaryDirectory};
use crate::command_line::ParsedArguments;
use crate::commands::{conversion_options, global_options};
use crate::CliError;

/// `GlobalOptions.Apply(ParsedArguments.Parse(["--raw-tables=" + value], ConversionOptions.ValueOptionNames, []))`.
fn apply(value: &str) -> Result<(), CliError> {
    let argument = format!("{}={value}", global_options::RAW_TABLES);
    global_options::apply(&ParsedArguments::parse(&[argument], &conversion_options::VALUE_OPTION_NAMES, &[], &[])?)
}

/// Puts the process-wide choice back when the test ends, also when it fails.
struct SavedChoice {
    source: RawColorTableSource,
    directory: Option<String>,
    colour_model_path: Option<String>,
}

impl SavedChoice {
    fn save() -> SavedChoice {
        SavedChoice {
            source: raw_color_tables::source(),
            directory: raw_color_tables::explicit_directory(),
            colour_model_path: raw_color_tables::explicit_colour_model_path(),
        }
    }
}

impl Drop for SavedChoice {
    fn drop(&mut self) {
        raw_color_tables::set_explicit_directory(self.directory.as_deref());
        let _ = raw_color_tables::set_explicit_colour_model_path(self.colour_model_path.as_deref());
        raw_color_tables::set_source(self.source);
    }
}

#[test]
fn the_command_line_chooses_the_source() {
    let _lock = raw_color_choice_lock();
    let _saved = SavedChoice::save();
    let directory = TemporaryDirectory::new();

    apply("formulas").unwrap();
    assert_eq!(RawColorTableSource::Formulas, raw_color_tables::source());

    apply(&directory.path_text()).unwrap();
    assert_eq!(RawColorTableSource::VerifiedTables, raw_color_tables::source());
    assert_eq!(Some(directory.path_text()), raw_color_tables::explicit_directory());

    apply("canon").unwrap();
    assert_eq!(RawColorTableSource::VerifiedTables, raw_color_tables::source());
    assert_eq!(None, raw_color_tables::explicit_directory());

    apply("doublefish").unwrap();
    apply("auto").unwrap();
    assert_eq!(RawColorTableSource::VerifiedTables, raw_color_tables::source());
    assert_eq!(None, raw_color_tables::explicit_directory());

    assert!(apply(&directory.file("missing")).is_err_and(|error| error.is_usage()));
    assert!(apply("").is_err_and(|error| error.is_usage()));
}

#[test]
fn the_command_line_chooses_the_colour_model_and_its_file() {
    let _lock = raw_color_choice_lock();
    let _saved = SavedChoice::save();
    let directory = TemporaryDirectory::new();
    // `WithSource(null, ...)`.
    raw_color_tables::set_explicit_colour_model_path(None).unwrap();
    raw_color_tables::set_source(RawColorTableSource::ColourModel);

    raw_color_tables::set_source(RawColorTableSource::Formulas);
    apply("model").unwrap();
    assert_eq!(RawColorTableSource::ColourModel, raw_color_tables::source());
    assert_eq!(None, raw_color_tables::explicit_colour_model_path());
    assert_eq!(
        raw_color_tables::COLOUR_MODEL_FILE_NAME,
        dotnet_path::get_file_name(&raw_color_tables::colour_model_path())
    );

    let mine = directory.file("mine.bin");
    apply(&format!("model={mine}")).unwrap();
    assert_eq!(RawColorTableSource::ColourModel, raw_color_tables::source());
    assert_eq!(Some(mine.clone()), raw_color_tables::explicit_colour_model_path());
    assert_eq!(mine, raw_color_tables::colour_model_path());
    // The colour model uses DoubleFish's own data.
    assert_eq!(None, raw_color_tables::active_directory());

    apply("doublefish").unwrap();
    assert_eq!(RawColorTableSource::ColourModel, raw_color_tables::source());
    assert_eq!(None, raw_color_tables::explicit_colour_model_path());
}
