//! Port of tests/DoubleFish.Core.Tests/Color/CubeLutFileTests.cs: checks writing, reading and
//! validating .cube files.
//!
//! The `oracle_*` tests compare the port with optional reference LUTs.

use std::path::{Path, PathBuf};

use crate::color::cube_lut::CubeLut;
use crate::color::log_curves::LogCurve;
use crate::color::log_to_rec709_look::LogSourceFormat;
use crate::color::matrix3x3::Vector3;
use crate::color::rgb_color_space::RgbColorSpace;
use crate::color::{cube_lut_reader, cube_lut_writer, log_to_rec709_lut_generator, lut_cache, Error};
use crate::support::dotnet_text;

/// Builds .cube text with the given header lines followed by an identity table of the given size
/// (`row_count`: the C# default, null, writes every row).
fn cube_text(size: i32, header_lines: &[&str], row_count: Option<i32>) -> String {
    let mut lines: Vec<String> = header_lines.iter().map(|line| line.to_string()).collect();
    let rows_wanted = row_count.unwrap_or(size * size * size);
    let mut rows_written = 0;
    'table: for blue in 0..size {
        for green in 0..size {
            for red in 0..size {
                if rows_written >= rows_wanted {
                    break 'table;
                }

                let last = f64::from(size - 1);
                lines.push(format!(
                    "{:.6} {:.6} {:.6}",
                    f64::from(red) / last,
                    f64::from(green) / last,
                    f64::from(blue) / last
                ));
                rows_written += 1;
            }
        }
    }

    lines.join("\n") + "\n"
}

#[track_caller]
fn message_of_rejected(cube_text: &str) -> String {
    match cube_lut_reader::parse(cube_text, "test.cube") {
        Err(Error::InvalidData(message)) => message,
        other => panic!("expected InvalidData, got {other:?}"),
    }
}

#[track_caller]
fn assert_contains(expected_part: &str, text: &str) {
    assert!(text.contains(expected_part), "'{expected_part}' not found in '{text}'");
}

// ---- Writer ----

#[test]
fn writer_puts_size_before_domain_and_red_changes_fastest() {
    let mut lut = CubeLut::new(2, Some("My \"quoted\" title")).unwrap();
    lut.set_entry(1, 0, 0, Vector3::new(0.25, 0.5, 0.75)).unwrap();

    let text = cube_lut_writer::to_text(&lut);
    let lines: Vec<&str> = text.split('\n').collect();

    assert_eq!("TITLE \"My 'quoted' title\"", lines[0]);
    assert_eq!("LUT_3D_SIZE 2", lines[1]);
    assert_eq!("DOMAIN_MIN 0.0 0.0 0.0", lines[2]);
    assert_eq!("DOMAIN_MAX 1.000000 1.000000 1.000000", lines[3]);
    assert_eq!("0.000000 0.000000 0.000000", lines[4]);
    assert_eq!("0.250000 0.500000 0.750000", lines[5]); // second row = red index 1
    assert_eq!(4 + 8 + 1, lines.len()); // header, 2*2*2 rows, empty string after the final line feed
}

#[test]
fn writer_uses_a_dot_as_decimal_separator_whatever_the_current_culture() {
    // The C# test switches the current culture to de-DE first; Rust formatting has no culture.
    let mut lut = CubeLut::new(2, None).unwrap();
    lut.set_entry_at(0, Vector3::new(0.5, 0.5, 0.5));

    assert_contains("0.500000 0.500000 0.500000", &cube_lut_writer::to_text(&lut));
}

#[test]
fn written_text_reads_back_to_the_same_table() {
    let original = log_to_rec709_lut_generator::generate(
        &LogSourceFormat::new(LogCurve::CanonLog3, RgbColorSpace::CINEMA_GAMUT),
        9,
    )
    .unwrap();

    let read_back = cube_lut_reader::parse(&cube_lut_writer::to_text(&original), "LUT").unwrap();

    assert_eq!(original.size(), read_back.size());
    assert_eq!(original.title(), read_back.title());
    for row in 0..original.entry_count() {
        assert!((original.get_entry_at(row).x - read_back.get_entry_at(row).x).abs() <= 1e-6);
        assert!((original.get_entry_at(row).y - read_back.get_entry_at(row).y).abs() <= 1e-6);
        assert!((original.get_entry_at(row).z - read_back.get_entry_at(row).z).abs() <= 1e-6);
    }
}

#[test]
fn cube_lut_rejects_sizes_ffmpeg_cannot_load() {
    for size in [1, 257] {
        assert!(matches!(CubeLut::new(size, None), Err(Error::ArgumentOutOfRange(_))));
    }
}

// ---- Reader: files that must be accepted ----

#[test]
fn reader_accepts_comments_blank_lines_title_cr_lf_and_tabs() {
    let text = cube_text(
        3,
        &[
            "# made by some grading tool",
            "TITLE \"Warm look\"",
            "",
            "LUT_3D_SIZE\t3",
            "DOMAIN_MIN 0.0 0.0 0.0",
            "DOMAIN_MAX 1.0 1.0 1.0",
        ],
        None,
    )
    .replace('\n', "\r\n");

    let lut = cube_lut_reader::parse(&text, "LUT").unwrap();

    assert_eq!(3, lut.size());
    assert_eq!(Some("Warm look"), lut.title());
    assert_eq!(Vector3::new(1.0, 0.5, 0.0), lut.get_entry(2, 1, 0).unwrap());
}

#[test]
fn reader_accepts_a_domain_max_above_one_when_it_follows_the_size_line() {
    let lut = cube_lut_reader::parse(&cube_text(2, &["LUT_3D_SIZE 2", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 2 2 2"], None), "LUT")
        .unwrap();
    assert_eq!(Vector3::new(2.0, 2.0, 2.0), lut.domain_max());
}

#[test]
fn reader_accepts_the_default_input_range_line_before_the_size_line() {
    let lut =
        cube_lut_reader::parse(&cube_text(2, &["LUT_3D_INPUT_RANGE 0.0 1.0", "LUT_3D_SIZE 2"], None), "LUT").unwrap();
    assert_eq!(2, lut.size());
}

#[test]
fn reader_accepts_a_byte_order_mark_when_the_first_line_is_not_the_size_line() {
    // The reader sees files as Latin-1, where the UTF-8 BOM is these three characters.
    let text = "\u{ef}\u{bb}\u{bf}# comment\n".to_string() + &cube_text(2, &["LUT_3D_SIZE 2"], None);
    assert_eq!(2, cube_lut_reader::parse(&text, "LUT").unwrap().size());
}

// ---- Reader: files that must be rejected, with a useful message ----

#[test]
fn reader_rejects_too_few_rows_and_says_how_many_were_expected() {
    let message = message_of_rejected(&cube_text(3, &["LUT_3D_SIZE 3"], Some(20)));
    assert_contains("ends after 20 data rows", &message);
    assert_contains("needs 27", &message);
}

#[test]
fn reader_rejects_too_many_rows_with_the_line_number() {
    let text = cube_text(2, &["LUT_3D_SIZE 2"], None) + "0.5 0.5 0.5\n";
    let message = message_of_rejected(&text);
    assert_contains("test.cube, line 10", &message);
    assert_contains("more data rows", &message);
}

#[test]
fn reader_rejects_a_file_without_size_line() {
    assert_contains("no LUT_3D_SIZE line", &message_of_rejected("TITLE \"x\"\n# nothing else\n"));
}

#[test]
fn reader_rejects_data_before_the_size_line() {
    assert_contains("before the LUT_3D_SIZE line", &message_of_rejected("0 0 0\nLUT_3D_SIZE 2\n"));
}

#[test]
fn reader_rejects_a_bad_size_line() {
    for size_line in ["LUT_3D_SIZE 1", "LUT_3D_SIZE 257", "LUT_3D_SIZE abc", "LUT_3D_SIZE 33 33", "LUT_3D_SIZE"] {
        assert_contains("whole number from 2 to 256", &message_of_rejected(&format!("{size_line}\n0 0 0\n")));
    }
}

#[test]
fn reader_rejects_a_repeated_size_line() {
    assert_contains("more than once", &message_of_rejected("LUT_3D_SIZE 2\nLUT_3D_SIZE 2\n"));
}

#[test]
fn reader_rejects_one_dimensional_luts() {
    assert_contains("1D LUT", &message_of_rejected("LUT_1D_SIZE 4\n0 0 0\n"));
}

#[test]
fn reader_rejects_rows_that_do_not_have_three_numbers() {
    for row in ["0.1 0.2", "0.1 0.2 0.3 0.4"] {
        let message = message_of_rejected(&format!("LUT_3D_SIZE 2\n{row}\n"));
        assert_contains("line 2", &message);
        assert_contains("expected three numbers", &message);
    }
}

#[test]
fn reader_rejects_rows_with_values_that_are_not_numbers() {
    for row in [
        "0,5 0,5 0,5",   // decimal commas
        "0.1 0.2 1e999", // overflows to infinity
    ] {
        assert_contains("is not a number", &message_of_rejected(&format!("LUT_3D_SIZE 2\n{row}\n")));
    }
}

#[test]
fn reader_rejects_a_non_zero_domain_min_because_ffmpeg_ignores_it() {
    assert_contains("DOMAIN_MIN must be 0 0 0", &message_of_rejected("LUT_3D_SIZE 2\nDOMAIN_MIN 0.1 0.1 0.1\n"));
}

#[test]
fn reader_rejects_a_domain_max_below_one_because_ffmpeg_ignores_it() {
    assert_contains("DOMAIN_MAX must be 1 or more", &message_of_rejected("LUT_3D_SIZE 2\nDOMAIN_MAX 0.5 0.5 0.5\n"));
}

#[test]
fn reader_rejects_a_non_default_domain_max_before_the_size_line_because_ffmpeg_ignores_it() {
    assert_contains("must come after the LUT_3D_SIZE line", &message_of_rejected("DOMAIN_MAX 2 2 2\nLUT_3D_SIZE 2\n"));
}

#[test]
fn reader_rejects_unknown_keywords_and_names_them() {
    assert_contains("unknown keyword 'LUT_3D_FANCY'", &message_of_rejected("LUT_3D_SIZE 2\nLUT_3D_FANCY 1\n"));
}

#[test]
fn reader_rejects_an_input_range_line_after_the_size_line_because_ffmpeg_fails_on_it() {
    assert_contains("LUT_3D_INPUT_RANGE", &message_of_rejected("LUT_3D_SIZE 2\nLUT_3D_INPUT_RANGE 0 1\n"));
}

#[test]
fn reader_rejects_a_byte_order_mark_directly_before_the_size_line_because_ffmpeg_fails_on_it() {
    let text = "\u{ef}\u{bb}\u{bf}".to_string() + &cube_text(2, &["LUT_3D_SIZE 2"], None);
    assert_contains("byte-order mark", &message_of_rejected(&text));
}

#[test]
fn read_of_a_missing_file_throws_file_not_found() {
    let missing = std::env::temp_dir().join(format!("doublefish-does-not-exist-{:032x}.cube", std::process::id()));
    assert!(matches!(cube_lut_reader::read(&missing.to_string_lossy()), Err(Error::FileNotFound { .. })));
}

// ---- Comparison with the C# (not in the C# tests) ----

/// The folder the oracle project wrote its output to, or `None` (after a note) when it has not
/// been run on this machine.
pub(super) fn oracle_folder(_test_name: &str) -> Option<PathBuf> {
    crate::support::test_support::reference_folder("color-luts/out")
}

/// Reads the oracle's hex text ("-" for an empty text) back.
pub(super) fn text_of_hex(hex: &str) -> String {
    String::from_utf8(bytes_of_hex(hex)).expect("the oracle writes UTF-8")
}

pub(super) fn bytes_of_hex(hex: &str) -> Vec<u8> {
    if hex == "-" {
        return Vec::new();
    }

    (0..hex.len()).step_by(2).map(|index| u8::from_str_radix(&hex[index..index + 2], 16).expect("hex digits")).collect()
}

fn double_of_bits(bits: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(bits, 16).expect("hex digits"))
}

/// What the oracle prints for a parse result.
fn describe_parse_result(text: &str) -> String {
    match cube_lut_reader::parse(text, "case.cube") {
        Ok(lut) => {
            let title = match lut.title() {
                None => "null".to_string(),
                Some("") => "-".to_string(),
                Some(title) => title.bytes().map(|byte| format!("{byte:02X}")).collect(),
            };
            let domain_max = lut.domain_max();
            let mut result = format!(
                "OK {} {title} {} {} {}",
                lut.size(),
                dotnet_text::format_double(domain_max.x),
                dotnet_text::format_double(domain_max.y),
                dotnet_text::format_double(domain_max.z)
            );
            for value in lut.values() {
                result.push(' ');
                result.push_str(&dotnet_text::format_double(*value));
            }

            result
        }
        Err(Error::InvalidData(message)) => format!("ERR {message}"),
        Err(other) => format!("unexpected error {other:?}"),
    }
}

#[test]
fn oracle_reader_accepts_and_rejects_what_the_csharp_reader_does() {
    let Some(folder) = oracle_folder("oracle_reader_accepts_and_rejects_what_the_csharp_reader_does") else {
        return;
    };
    let cases = std::fs::read_to_string(folder.join("reader-cases.txt")).unwrap();
    let lines: Vec<&str> = cases.lines().collect();
    assert_eq!(0, lines.len() % 2);
    assert!(lines.len() >= 2 * 284);

    let mut differences = Vec::new();
    for case in lines.chunks(2) {
        let text = text_of_hex(case[0]);
        let expected = match case[1].strip_prefix("ERR ") {
            Some(message) => format!("ERR {}", text_of_hex(message)),
            None => case[1].to_string(),
        };
        let actual = describe_parse_result(&text);
        if expected != actual {
            differences.push(format!("input {text:?}\n  C#:   {expected}\n  Rust: {actual}"));
        }
    }

    assert!(differences.is_empty(), "{} of {} cases differ:\n{}", differences.len(), lines.len() / 2, differences.join("\n"));
}

#[test]
fn oracle_writer_gives_the_bytes_and_cache_names_of_the_csharp_writer() {
    let Some(folder) = oracle_folder("oracle_writer_gives_the_bytes_and_cache_names_of_the_csharp_writer") else {
        return;
    };
    let cases = std::fs::read_to_string(folder.join("writer-cases.txt")).unwrap();
    let lines: Vec<&str> = cases.lines().collect();
    assert_eq!(0, lines.len() % 5);
    assert!(lines.len() >= 5 * 164);
    let work = super::temporary_directory::TemporaryDirectory::new();

    for (number, case) in lines.chunks(5).enumerate() {
        let title = (case[0] != "null").then(|| text_of_hex(case[0]));
        let values: Vec<f64> = case[1].split(' ').map(double_of_bits).collect();
        assert_eq!(27, values.len());
        let expected_file_bytes = bytes_of_hex(case[2]);
        let expected_text = text_of_hex(case[3]);
        let expected_cache_name = case[4];

        let mut lut = CubeLut::new(2, title.as_deref()).unwrap();
        lut.set_domain_max(Vector3::new(values[0], values[1], values[2]));
        for row in 0..8 {
            let offset = 3 + row * 3;
            lut.set_entry_at(row as i32, Vector3::new(values[offset], values[offset + 1], values[offset + 2]));
        }

        let text = cube_lut_writer::to_text(&lut);
        assert_eq!(expected_text, text, "text of case {number}");

        let path = work.file_text("writer-case.cube");
        cube_lut_writer::write(&path, &lut).unwrap();
        assert!(expected_file_bytes == std::fs::read(&path).unwrap(), "file bytes of case {number}");

        let cache_path = lut_cache::get_file_path(&work.path_text(), "stem", &text).unwrap();
        assert_eq!(
            Some(expected_cache_name),
            Path::new(&cache_path).file_name().and_then(|name| name.to_str()),
            "cache name of case {number}"
        );
    }
}

#[test]
fn oracle_tetrahedral_sampling_gives_the_bits_of_the_csharp() {
    use crate::api::BuiltInColorTransform;
    use crate::color::built_in_luts;

    let Some(folder) = oracle_folder("oracle_tetrahedral_sampling_gives_the_bits_of_the_csharp") else {
        return;
    };
    let mut luts = [
        built_in_luts::generate(BuiltInColorTransform::CanonLog3CinemaGamutToRec709, 9).unwrap(),
        built_in_luts::generate(BuiltInColorTransform::Bt2020PqToRec709, 5).unwrap(),
        built_in_luts::generate(BuiltInColorTransform::CanonLog3Rec2020ViewAssist, 2).unwrap(),
    ];
    luts[1].set_domain_max(Vector3::new(2.0, 1.5, 1.0));

    let cases = std::fs::read_to_string(folder.join("tetrahedral.txt")).unwrap();
    assert_eq!(600, cases.lines().count());
    for (number, line) in cases.lines().enumerate() {
        let fields: Vec<&str> = line.split(' ').collect();
        let lut = &luts[fields[0].parse::<usize>().unwrap()];
        let input = Vector3::new(double_of_bits(fields[1]), double_of_bits(fields[2]), double_of_bits(fields[3]));
        let output = lut.sample_tetrahedral(input);
        let actual = format!("{:016x} {:016x} {:016x}", output.x.to_bits(), output.y.to_bits(), output.z.to_bits());
        assert_eq!(fields[4..].join(" "), actual, "case {number}: {input:?}");
    }
}
