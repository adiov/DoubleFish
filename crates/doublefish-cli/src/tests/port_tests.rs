//! Not ports of C# tests: checks of what the port had to write itself where the C# calls .NET
//! (number and time formats, number parsing), against values produced by the C# CLI on .NET 10.
//! The values are in `dotnet_values.txt`.

use doublefish_core::api::{ExportProgress, ExportStage};
use doublefish_core::TimeSpan;

use crate::command_line::value_parsers;
use crate::commands::console_progress_line::ConsoleProgressLine;
use crate::commands::describe;
use crate::CliError;

const DOTNET_VALUES: &str = include_str!("dotnet_values.txt");

/// The lines of one section of the values file (from `// name` to the next `// ` line).
fn section(name: &str) -> Vec<&'static str> {
    let lines: Vec<&str> = DOTNET_VALUES
        .lines()
        .skip_while(|line| *line != format!("// {name}"))
        .skip(1)
        .take_while(|line| !line.starts_with("// "))
        .collect();
    assert!(!lines.is_empty(), "section {name}");
    lines
}

/// The fields of a line `(a, b, "c"),`: split at `, ` outside quotes, quotes and JSON escapes removed.
fn fields(line: &str) -> Vec<String> {
    let inner = line.strip_prefix('(').and_then(|line| line.strip_suffix("),")).unwrap_or_else(|| panic!("{line}"));
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut characters = inner.chars();
    while let Some(character) = characters.next() {
        match character {
            '"' => in_quotes = !in_quotes,
            '\\' if in_quotes => match characters.next().unwrap() {
                'u' => {
                    let code: String = characters.by_ref().take(4).collect();
                    field.push(char::from_u32(u32::from_str_radix(&code, 16).unwrap()).unwrap());
                }
                't' => field.push('\t'),
                'n' => field.push('\n'),
                other => field.push(other),
            },
            ',' if !in_quotes => {
                fields.push(std::mem::take(&mut field));
                assert_eq!(Some(' '), characters.next());
            }
            other => field.push(other),
        }
    }

    fields.push(field);
    fields
}

fn bits(field: &str) -> f64 {
    let hexadecimal = field.strip_prefix("f64::from_bits(0x").and_then(|field| field.strip_suffix(')')).unwrap();
    f64::from_bits(u64::from_str_radix(hexadecimal, 16).unwrap())
}

#[test]
fn number_writes_what_dotnet_writes() {
    let lines = section("number");
    assert_eq!(175, lines.len());
    for line in lines {
        let fields = fields(line);
        let (value, decimals) = (bits(&fields[0]), fields[1].parse::<usize>().unwrap());
        assert_eq!(fields[2], describe::number(value, decimals), "{value:e} with {decimals} decimals");
    }
}

#[test]
fn the_percent_and_the_speed_of_a_progress_line_are_written_as_dotnet_writes_them() {
    for line in section("fixed one decimal") {
        let fields = fields(line);
        let value = bits(&fields[0]);
        let mut progress = ExportProgress::default();
        progress.stage = ExportStage::Encoding;
        progress.fps = value;
        let text = ConsoleProgressLine::format(&progress);
        assert!(text.ends_with(&format!("  {} fps", fields[1])), "{value:e}: {text}");
    }
}

#[test]
fn times_are_written_as_dotnet_writes_them() {
    for line in section("time") {
        let fields = fields(line);
        let time = TimeSpan::from_ticks(fields[0].parse().unwrap());
        assert_eq!(fields[1], describe::time(time), "{}", fields[0]);
        assert_eq!(fields[2], describe::time_without_fraction(time), "{}", fields[0]);
    }
}

#[test]
fn progress_lines_are_the_csharp_lines() {
    let progress = |stage, fraction, frames_done, total_frames, fps, eta: Option<f64>| {
        let mut progress = ExportProgress::default();
        progress.stage = stage;
        progress.fraction = fraction;
        progress.frames_done = frames_done;
        progress.total_frames = total_frames;
        progress.fps = fps;
        progress.elapsed = TimeSpan::from_seconds(1.0);
        progress.eta = eta.map(TimeSpan::from_seconds);
        progress
    };
    let lines = [
        progress(ExportStage::Encoding, 25.0 / 60.0, 25, 60, 31.5, Some(1.2)),
        progress(ExportStage::Encoding, 0.0, 0, 0, 0.0, None),
        progress(ExportStage::WritingMetadata, 1.0, 60, 60, 30.0, None),
        progress(ExportStage::Done, 1.0, 60, 60, 30.0, Some(3700.0)),
        progress(ExportStage::Encoding, 0.9995, 7, 0, 123.456, Some(86400.0 + 3661.0)),
    ]
    .map(|progress| ConsoleProgressLine::format(&progress));

    assert_eq!(section("progress"), lines);
}

/// What a parser answered, in the words of the values file.
fn outcome<T>(result: Result<T, CliError>, text: impl Fn(T) -> String) -> String {
    match result {
        Ok(value) => text(value),
        Err(CliError::Usage(_)) => "usage".to_string(),
        Err(CliError::Unhandled { exception: "System.OverflowException", .. }) => "overflow".to_string(),
        Err(other) => panic!("{other:?}"),
    }
}

#[test]
fn numbers_whole_numbers_and_times_are_read_as_dotnet_reads_them() {
    for line in section("parse number") {
        let fields = fields(line);
        let text = &fields[0];
        assert_eq!(
            fields[1],
            outcome(value_parsers::parse_number("o", text), |value| format!("{:016x}", value.to_bits())),
            "number {text:?}"
        );
        assert_eq!(fields[2], outcome(value_parsers::parse_integer("o", text), |value| value.to_string()), "integer {text:?}");
        assert_eq!(fields[3], outcome(value_parsers::parse_time("o", text), |time| time.ticks().to_string()), "time {text:?}");
    }

    for line in section("parse time") {
        let fields = fields(line);
        let text = &fields[0];
        assert_eq!(fields[1], outcome(value_parsers::parse_time("o", text), |time| time.ticks().to_string()), "time {text:?}");
        assert_eq!(fields[2], outcome(value_parsers::parse_integer("o", text), |value| value.to_string()), "integer {text:?}");
    }
}

#[test]
fn an_error_that_names_a_missing_engine_piece_is_an_expected_failure() {
    let error = CliError::unimplemented_in_port("The thing");
    assert!(matches!(&error, CliError::Failed(message) if message.contains("unimplemented_in_port")), "{error:?}");
}
