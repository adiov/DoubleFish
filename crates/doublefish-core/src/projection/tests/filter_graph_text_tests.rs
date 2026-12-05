//! Port of tests/DoubleFish.Core.Tests/Projection/FilterGraphTextTests.cs.

use super::support::marker_frames;
use crate::api::{ConversionSettings, EyeCalibration};
use crate::projection::filter_graph_builder::{self, OUTPUT_LABEL};
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::projection::filter_graph_text;
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};

#[test]
fn number_has_at_most_six_decimals_no_exponent_no_negative_zero() {
    for (value, expected) in
        [(190.0, "190"), (-7.5, "-7.5"), (0.1234567891, "0.123457"), (-0.0000001, "0"), (1e-15, "0")]
    {
        assert_eq!(expected, filter_graph_text::number(value));
    }
}

#[test]
fn quote_path_replaces_backslashes_escapes_the_drive_colon_and_quotes() {
    let quoted = filter_graph_text::quote_path_for_filter_option(r"C:\Fixtures\My LUTs\look.cube").unwrap();

    assert_eq!(r"'C\:/Fixtures/My LUTs/look.cube'", quoted);
}

#[test]
fn quote_path_writes_an_apostrophe_outside_the_quotes() {
    let quoted = filter_graph_text::quote_path_for_filter_option(r"D:\Bob's looks\a.cube").unwrap();

    assert_eq!(r"'D\:/Bob'\\\''s looks/a.cube'", quoted);
}

#[test]
fn quoted_path_with_colon_spaces_apostrophe_and_punctuation_is_opened_by_ffmpeg() {
    if ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing(
        "quoted_path_with_colon_spaces_apostrophe_and_punctuation_is_opened_by_ffmpeg",
    ) {
        return;
    }

    let scratch = ScratchFolder::new("FilterGraphTextTests");
    let awkward_folder = scratch.folder_path().join("Bob's LUTs, [new]; 100% = fun");
    std::fs::create_dir_all(&awkward_folder).unwrap();
    let lut_path = awkward_folder.join("swap red and blue.cube").to_string_lossy().into_owned();
    if cfg!(windows) {
        // On Windows the path has a drive colon and backslashes, the two things that need care.
        assert!(lut_path.contains(':'));
        assert!(lut_path.contains('\\'));
    }

    std::fs::write(&lut_path, create_red_blue_swap_cube()).unwrap();

    // An all-red dual fisheye frame, so every output pixel inside the
    // picture must come out blue if (and only if) the LUT was applied.
    const FRAME_WIDTH: i32 = 256;
    const FRAME_HEIGHT: i32 = 128;
    let settings = ConversionSettings {
        left_eye: EyeCalibration::new(64.0, 64.0, 64.0, 200.0),
        right_eye: EyeCalibration::new(192.0, 64.0, 64.0, 200.0),
        output_eye_size_pixels: 64,
        ..ConversionSettings::default()
    };
    let graph = filter_graph_builder::build(
        &marker_frames::create_source(FRAME_WIDTH, FRAME_HEIGHT, "rgb24", 8, None),
        &settings,
        FilterGraphPurpose::EXPORT,
        Some(&lut_path),
        false,
    )
    .unwrap();
    let output_path = scratch.path_text_of("out.rgb");

    ffmpeg_for_geometry_tests::run(&[
        "-f",
        "lavfi",
        "-i",
        &format!("color=c=red:s={FRAME_WIDTH}x{FRAME_HEIGHT},format=rgb24"),
        "-filter_complex",
        &graph,
        "-map",
        OUTPUT_LABEL,
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        &output_path,
    ]);

    let rgb = std::fs::read(&output_path).unwrap();
    assert_eq!(128 * 64 * 3, rgb.len());
    let centre_of_left_eye = ((32 * 128) + 32) * 3;
    assert!(rgb[centre_of_left_eye] <= 5, "red gone");
    assert!(rgb[centre_of_left_eye + 2] >= 250, "blue instead");
}

fn create_red_blue_swap_cube() -> String {
    let mut lines = vec!["LUT_3D_SIZE 2".to_string()];

    // .cube order: red changes fastest, then green, then blue.
    for blue in 0..=1 {
        for green in 0..=1 {
            for red in 0..=1 {
                lines.push(format!("{blue} {green} {red}"));
            }
        }
    }

    lines.join("\n") + "\n"
}
