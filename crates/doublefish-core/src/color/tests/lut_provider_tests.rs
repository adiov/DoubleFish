//! Port of tests/DoubleFish.Core.Tests/Color/LutProviderTests.cs: checks LUT generation, the
//! cache on disk and the provider's handling of the three transform kinds.
//!
//! The `oracle_*` tests at the end are not in the C#: they compare the port with output of the
//! C# classes (see `cube_lut_file_tests`).

use std::collections::HashSet;
use std::path::Path;

use sha2::{Digest, Sha256};

use super::cube_lut_file_tests::{oracle_folder, text_of_hex};
use super::temporary_directory::TemporaryDirectory;
use crate::api::{BuiltInColorTransform, ColorTransform, ColorTransformKind, MediaInfo, Rational};
use crate::color::log_curves::LogCurve;
use crate::color::log_to_rec709_look::{LogSourceFormat, LogToRec709Look};
use crate::color::matrix3x3::Vector3;
use crate::color::rgb_color_space::RgbColorSpace;
use crate::color::{
    built_in_luts, cube_lut::CubeLut, cube_lut_reader, cube_lut_writer, hdr_view_assist_lut_generator,
    log3_view_assist_lut_generator, log_to_rec709_lut_generator, lut_cache, lut_provider, Error,
};
use crate::support::dotnet_path;
use crate::TimeSpan;

/// `Enum.GetValues<BuiltInColorTransform>()`.
pub(super) const ALL_BUILT_INS: [BuiltInColorTransform; 10] = [
    BuiltInColorTransform::CanonLog3CinemaGamutToRec709,
    BuiltInColorTransform::CanonLog3Rec2020ToRec709,
    BuiltInColorTransform::CanonLog3Rec709ToRec709,
    BuiltInColorTransform::CanonLogRec709ToRec709,
    BuiltInColorTransform::CanonLog2CinemaGamutToRec709,
    BuiltInColorTransform::Bt2020PqToRec709,
    BuiltInColorTransform::Bt2020HlgToRec709,
    BuiltInColorTransform::CanonLog3CinemaGamutViewAssist,
    BuiltInColorTransform::CanonLog3Rec709ViewAssist,
    BuiltInColorTransform::CanonLog3Rec2020ViewAssist,
];

const SMALL_SIZE: i32 = 5; // keeps the files tiny; the logic does not depend on the size

const CANON_LOG3_CINEMA_GAMUT: LogSourceFormat = LogSourceFormat::new(LogCurve::CanonLog3, RgbColorSpace::CINEMA_GAMUT);

fn file_name_of(path: &str) -> &str {
    dotnet_path::get_file_name(path)
}

fn files_in(folder: &Path) -> Vec<std::path::PathBuf> {
    std::fs::read_dir(folder).unwrap().map(|entry| entry.unwrap().path()).filter(|path| path.is_file()).collect()
}

fn full_path(path: &str) -> String {
    dotnet_path::get_full_path(path).unwrap()
}

// ---- Generator ----

#[test]
fn generator_samples_the_look_at_every_grid_point() {
    let lut = log_to_rec709_lut_generator::generate(&CANON_LOG3_CINEMA_GAMUT, 5).unwrap();
    let look = LogToRec709Look::new(&CANON_LOG3_CINEMA_GAMUT);

    assert_eq!(125, lut.entry_count());
    assert_eq!(look.convert(Vector3::new(0.25, 0.75, 1.0)), lut.get_entry(1, 3, 4).unwrap());
    assert_eq!(look.convert(Vector3::new(0.0, 0.0, 0.0)), lut.get_entry(0, 0, 0).unwrap());
    assert_eq!(look.convert(Vector3::new(1.0, 1.0, 1.0)), lut.get_entry(4, 4, 4).unwrap());
}

#[test]
fn generator_grey_diagonal_is_monotonic_and_neutral_at_both_supported_sizes() {
    for size in [log_to_rec709_lut_generator::DEFAULT_SIZE, log_to_rec709_lut_generator::HIGH_PRECISION_SIZE] {
        for built_in in ALL_BUILT_INS {
            let lut = built_in_luts::generate(built_in, size).unwrap();
            let mut previous = -1.0;

            for index in 0..size {
                let entry = lut.get_entry(index, index, index).unwrap();
                assert!((entry.x - entry.y).abs() <= 1e-9);
                assert!((entry.x - entry.z).abs() <= 1e-9);
                assert!((0.0..=1.0).contains(&entry.y));
                assert!(
                    entry.y >= previous,
                    "{built_in:?}: grey diagonal must not decrease at grid index {index}."
                );
                previous = entry.y;
            }
        }
    }
}

#[test]
fn generator_default_size_is_33_and_high_precision_is_65() {
    assert_eq!(33, log_to_rec709_lut_generator::DEFAULT_SIZE);
    assert_eq!(65, log_to_rec709_lut_generator::HIGH_PRECISION_SIZE);

    // The C# leaves the size out here; the default of the parameter is `DefaultSize`.
    assert_eq!(
        33,
        log_to_rec709_lut_generator::generate(&CANON_LOG3_CINEMA_GAMUT, log_to_rec709_lut_generator::DEFAULT_SIZE)
            .unwrap()
            .size()
    );
}

#[test]
fn r5c_log3_view_assist_matches_held_neutral_levels() {
    let lut = log3_view_assist_lut_generator::generate(log_to_rec709_lut_generator::HIGH_PRECISION_SIZE).unwrap();
    for (code, level) in [(112, 0), (351, 101), (512, 165), (940, 255)] {
        let signal = f64::from(code) / 1023.0;
        let display = lut.sample_tetrahedral(Vector3::new(signal, signal, signal));
        let low = f64::max(0.0, f64::from(level) - 1.5);
        let high = f64::min(255.0, f64::from(level) + 1.5);
        assert!(low <= display.x * 255.0 && display.x * 255.0 <= high, "code {code}: {}", display.x * 255.0);
    }
}

#[test]
fn full_range_log3_assist_shares_horizontal_chroma_at_the_original_source_depth() {
    for (pixel_format, needs_vertical_upsampling) in [("yuv420p10le", true), ("yuv422p10le", false)] {
        let source = MediaInfo {
            path: "camera.mp4".to_string(),
            width: 3840,
            height: 2160,
            frame_rate: Rational::new(30, 1),
            duration: TimeSpan::from_seconds(1.0),
            video_codec: "hevc".to_string(),
            pixel_format: pixel_format.to_string(),
            bit_depth: 10,
            has_audio: false,
            color_range: Some("pc".to_string()),
            color_matrix: Some("bt709".to_string()),
            has_recorded_canon_log3: true,
            ..MediaInfo::default()
        };
        let assist = ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3CinemaGamutViewAssist);
        assert!(lut_provider::shares_input_chroma_pairs(&source, &assist));
        assert!(!lut_provider::shares_input_chroma_pairs(
            &MediaInfo { has_recorded_canon_log3: false, ..source.clone() },
            &assist
        ));
        assert!(!lut_provider::shares_input_chroma_pairs(&source, &ColorTransform::none()));

        let pq = MediaInfo {
            has_recorded_canon_log3: false,
            color_range: Some("tv".to_string()),
            color_transfer: Some("smpte2084".to_string()),
            color_matrix: Some("bt2020nc".to_string()),
            ..source.clone()
        };
        let pq_assist = ColorTransform::from_built_in(BuiltInColorTransform::Bt2020PqToRec709);
        assert!(lut_provider::shares_input_chroma_pairs(&pq, &pq_assist));
        assert!(!lut_provider::shares_input_chroma_pairs(
            &MediaInfo {
                video_codec: "h264".to_string(),
                pixel_format: "yuv420p".to_string(),
                bit_depth: 8,
                ..pq.clone()
            },
            &pq_assist
        ));

        // The filter graph is built by the FFmpeg folder (the `color` feature alone does not have it).
        #[cfg(feature = "ffmpeg")]
        {
            use crate::ffmpeg::precise_decode_command;
            use crate::ffmpeg::precise_frame_format::PreciseFrameFormat;

            let graph = precise_decode_command::build_conversion_to_raw_frames(
                &source,
                PreciseFrameFormat::Rgb,
                Some(r"C:\luts\assist.cube"),
                true,
                source.width,
                source.height,
                true,
            )
            .unwrap();

            assert_eq!(needs_vertical_upsampling, graph.contains(",format=yuv422p10le,"));
            assert!(graph.contains(
                "scale=in_range=pc:in_chroma_loc=center:flags=neighbor+accurate_rnd+full_chroma_int:in_color_matrix=bt709"
            ));
        }
        #[cfg(not(feature = "ffmpeg"))]
        let _ = needs_vertical_upsampling;
    }
}

#[test]
fn every_built_in_transform_has_a_generator_and_a_distinct_file_name() {
    let stems: Vec<&str> = ALL_BUILT_INS.into_iter().map(built_in_luts::get_file_name_stem).collect();
    for built_in in ALL_BUILT_INS {
        assert_eq!(SMALL_SIZE, built_in_luts::generate(built_in, SMALL_SIZE).unwrap().size());
        assert_eq!(
            !built_in_luts::is_hdr_view_assist(built_in),
            lut_provider::expects_full_range_code_values(&ColorTransform::from_built_in(built_in))
        );
    }

    assert_eq!(stems.len(), stems.iter().collect::<HashSet<_>>().len());

    // Not ported: the C# also casts 999 to BuiltInColorTransform and expects
    // ArgumentOutOfRangeException from GetSourceFormat and GetFileNameStem; a Rust
    // `BuiltInColorTransform` is always a member of the enum.
}

// ---- Provider ----

#[test]
fn none_gives_no_lut() {
    assert_eq!(None, lut_provider::get_lut_path(&ColorTransform::none()).unwrap());
    assert!(!lut_provider::expects_full_range_code_values(&ColorTransform::none()));
}

#[test]
fn built_in_is_generated_into_the_cache_folder_as_a_valid_cube_file() {
    let cache = TemporaryDirectory::new();
    let transform = ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3Rec2020ToRec709);

    let path = lut_provider::get_lut_path_using_cache(&transform, &cache.path_text(), SMALL_SIZE).unwrap();

    let path = path.expect("a path");
    assert!(Path::new(&path).is_absolute());
    assert_eq!(Some(full_path(&cache.path_text())), dotnet_path::get_directory_name(&path));
    assert!(file_name_of(&path).starts_with("clog3-bt2020-to-rec709-5-"));
    assert!(path.ends_with(".cube"));
    assert_eq!(SMALL_SIZE, cube_lut_reader::read(&path).unwrap().size());
    assert!(lut_provider::expects_full_range_code_values(&transform));
}

#[test]
fn built_in_through_the_contract_method_lands_in_the_default_cache_folder_at_the_default_size() {
    // This is the one test that writes to the real per-user cache
    // (about 1 MB), because that is exactly what the engine does in use.
    let path = lut_provider::get_lut_path(&ColorTransform::from_built_in(
        BuiltInColorTransform::CanonLog3CinemaGamutToRec709,
    ))
    .unwrap();

    let path = path.expect("a path");
    assert_eq!(Some(lut_cache::default_directory()), dotnet_path::get_directory_name(&path));
    assert!(file_name_of(&path).starts_with("clog3-cinemagamut-to-rec709-33-"));
    assert_eq!(log_to_rec709_lut_generator::DEFAULT_SIZE, cube_lut_reader::read(&path).unwrap().size());
}

#[test]
fn built_in_asked_twice_returns_the_same_file_without_rewriting_it() {
    let cache = TemporaryDirectory::new();
    let transform = ColorTransform::from_built_in(BuiltInColorTransform::CanonLogRec709ToRec709);

    let first = lut_provider::get_lut_path_using_cache(&transform, &cache.path_text(), SMALL_SIZE).unwrap().unwrap();
    let written_at = std::fs::metadata(&first).unwrap().modified().unwrap();
    let second = lut_provider::get_lut_path_using_cache(&transform, &cache.path_text(), SMALL_SIZE).unwrap().unwrap();

    assert_eq!(first, second);
    assert_eq!(written_at, std::fs::metadata(&second).unwrap().modified().unwrap());
    assert_eq!(1, files_in(cache.path()).len());
}

#[test]
fn built_in_is_regenerated_when_the_cache_file_was_deleted() {
    let cache = TemporaryDirectory::new();
    let transform = ColorTransform::from_built_in(BuiltInColorTransform::CanonLog3Rec709ToRec709);

    let first = lut_provider::get_lut_path_using_cache(&transform, &cache.path_text(), SMALL_SIZE).unwrap().unwrap();
    std::fs::remove_file(&first).unwrap();
    let second = lut_provider::get_lut_path_using_cache(&transform, &cache.path_text(), SMALL_SIZE).unwrap().unwrap();

    assert_eq!(first, second);
    assert!(Path::new(&second).is_file());
}

#[test]
fn built_in_different_transforms_and_sizes_get_different_files() {
    let cache = TemporaryDirectory::new();

    // The C# set compares without regard to case.
    let mut paths = HashSet::new();
    for built_in in ALL_BUILT_INS {
        for size in [5, 7] {
            let path = lut_provider::get_lut_path_using_cache(
                &ColorTransform::from_built_in(built_in),
                &cache.path_text(),
                size,
            )
            .unwrap()
            .unwrap();
            paths.insert(path.to_uppercase());
        }
    }

    assert_eq!(ALL_BUILT_INS.len() * 2, paths.len());
}

#[test]
fn default_cache_folder_is_under_local_app_data_double_fish_luts() {
    let expected_ending = Path::new("DoubleFish").join("luts");
    let default_directory = lut_cache::default_directory();
    assert!(default_directory.ends_with(&*expected_ending.to_string_lossy()));
    assert!(Path::new(&default_directory).is_absolute());
}

#[test]
fn custom_valid_file_is_returned_as_its_full_path_untouched() {
    let folder = TemporaryDirectory::new();
    let user_lut = folder.file_text("my look.cube");
    cube_lut_writer::write(
        &user_lut,
        &log_to_rec709_lut_generator::generate(&CANON_LOG3_CINEMA_GAMUT, SMALL_SIZE).unwrap(),
    )
    .unwrap();
    let before = std::fs::read(&user_lut).unwrap();
    let transform = ColorTransform::from_cube_lut(&user_lut).unwrap();

    let path = lut_provider::get_lut_path(&transform).unwrap();

    assert_eq!(Some(full_path(&user_lut)), path);
    assert_eq!(before, std::fs::read(&user_lut).unwrap());
    assert!(!lut_provider::expects_full_range_code_values(&transform));
}

#[test]
fn custom_file_is_parsed_once_and_again_only_after_it_changed() {
    // The preview asks for the LUT once per slider movement; parsing a
    // large file every time made the slider stutter. A changed file must
    // still be checked again.
    let folder = TemporaryDirectory::new();
    let user_lut = folder.file_text("edited.cube");
    cube_lut_writer::write(
        &user_lut,
        &log_to_rec709_lut_generator::generate(&CANON_LOG3_CINEMA_GAMUT, SMALL_SIZE).unwrap(),
    )
    .unwrap();
    let transform = ColorTransform::from_cube_lut(&user_lut).unwrap();
    assert_eq!(Some(full_path(&user_lut)), lut_provider::get_lut_path(&transform).unwrap());

    // While the file is unchanged it is not opened again: an exclusive
    // lock by "another program" does not get in the way.
    // (`FileShare.None` exists on Windows only; elsewhere the C# lock is advisory and proves nothing.)
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;

        let locked = std::fs::OpenOptions::new().read(true).share_mode(0).open(&user_lut).unwrap();
        assert!(std::fs::read(&user_lut).is_err(), "the lock keeps other readers out");
        assert_eq!(Some(full_path(&user_lut)), lut_provider::get_lut_path(&transform).unwrap());
        drop(locked);
    }

    // Now the user saves a broken version over it.
    std::fs::write(&user_lut, "LUT_3D_SIZE 3\n0 0 0\n1 1 1\n").unwrap();
    assert!(matches!(lut_provider::get_lut_path(&transform), Err(Error::InvalidData(_))));

    std::fs::remove_file(&user_lut).unwrap();
    assert!(matches!(lut_provider::get_lut_path(&transform), Err(Error::FileNotFound { .. })));
}

#[test]
fn custom_missing_file_throws_file_not_found() {
    let folder = TemporaryDirectory::new();
    let transform = ColorTransform::from_cube_lut(&folder.file_text("gone.cube")).unwrap();

    assert!(matches!(lut_provider::get_lut_path(&transform), Err(Error::FileNotFound { .. })));
}

#[test]
fn custom_no_path_throws_file_not_found() {
    let transform = ColorTransform {
        kind: ColorTransformKind::CustomCubeLut,
        custom_cube_lut_path: None,
        ..ColorTransform::default()
    };
    assert!(matches!(lut_provider::get_lut_path(&transform), Err(Error::FileNotFound { .. })));
}

#[test]
fn custom_broken_file_throws_invalid_data_naming_the_file() {
    let folder = TemporaryDirectory::new();
    let user_lut = folder.file_text("broken.cube");
    std::fs::write(&user_lut, "LUT_3D_SIZE 3\n0 0 0\n1 1 1\n").unwrap();

    let error = lut_provider::get_lut_path(&ColorTransform::from_cube_lut(&user_lut).unwrap());

    match error {
        Err(Error::InvalidData(message)) => assert!(message.contains("broken.cube"), "{message}"),
        other => panic!("expected InvalidData, got {other:?}"),
    }
}

// ---- Cache ----

#[test]
fn cache_file_name_changes_with_the_content_so_stale_files_are_never_reused() {
    let first = lut_cache::get_file_path(r"C:\cache", "stem", "LUT_3D_SIZE 2\ncontent A\n").unwrap();
    let second = lut_cache::get_file_path(r"C:\cache", "stem", "LUT_3D_SIZE 2\ncontent B\n").unwrap();
    let first_again = lut_cache::get_file_path(r"C:\cache", "stem", "LUT_3D_SIZE 2\ncontent A\n").unwrap();

    assert_ne!(first, second);
    assert_eq!(first, first_again);

    // The C# pattern: stem-[0-9a-f]{16}\.cube at the end.
    let name_start = first.rfind("stem-").expect("the stem");
    let hash = first[name_start + "stem-".len()..].strip_suffix(".cube").expect("the extension");
    assert_eq!(16, hash.len());
    assert!(hash.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)), "{hash}");
}

#[test]
fn cache_repairs_a_truncated_file() {
    let cache = TemporaryDirectory::new();
    const TEXT: &str = "LUT_3D_SIZE 2\nsome content\n";
    let path = lut_cache::get_or_create_file(&cache.path_text(), "stem", TEXT).unwrap();
    std::fs::write(&path, "LUT_3D").unwrap();

    let again = lut_cache::get_or_create_file(&cache.path_text(), "stem", TEXT).unwrap();

    assert_eq!(path, again);
    assert_eq!(TEXT, std::fs::read_to_string(&again).unwrap());
}

#[test]
fn cache_many_writers_at_once_all_get_the_same_complete_file_and_leave_no_temporary_files() {
    let cache = TemporaryDirectory::new();
    let text = cube_lut_writer::to_text(&log_to_rec709_lut_generator::generate(&CANON_LOG3_CINEMA_GAMUT, 9).unwrap());
    let cache_path = cache.path_text();

    // `Parallel.For(0, 16, ...)` in the C#.
    let paths: Vec<String> = std::thread::scope(|scope| {
        let writers: Vec<_> = (0..16)
            .map(|_| scope.spawn(|| lut_cache::get_or_create_file(&cache_path, "race", &text).unwrap()))
            .collect();
        writers.into_iter().map(|writer| writer.join().unwrap()).collect()
    });

    assert_eq!(1, paths.iter().collect::<HashSet<_>>().len());
    assert_eq!(text, std::fs::read_to_string(&paths[0]).unwrap());
    assert_eq!(1, files_in(cache.path()).len());
}

// ---- Comparison with the C# (not in the C# tests) ----

fn value_hash(lut: &CubeLut) -> String {
    let mut hasher = Sha256::new();
    for value in lut.values() {
        hasher.update(value.to_le_bytes());
    }

    hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Every built-in LUT at the sizes 5, 33 and 65: the same doubles (hash of the table), the same
/// cache file name and the same file bytes as the C# `LutProvider` gives.
#[test]
fn oracle_built_in_luts_have_the_file_names_and_bytes_of_the_csharp() {
    let Some(folder) = oracle_folder("oracle_built_in_luts_have_the_file_names_and_bytes_of_the_csharp") else {
        return;
    };
    let index = std::fs::read_to_string(folder.join("luts-index.txt")).unwrap();
    assert_eq!(ALL_BUILT_INS.len() * 3, index.lines().count());
    let cache = TemporaryDirectory::new();

    let mut failures = Vec::new();
    for line in index.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let built_in = ALL_BUILT_INS[fields[0].parse::<usize>().unwrap()];
        assert_eq!(fields[1], format!("{built_in:?}"));
        let size: i32 = fields[2].parse().unwrap();
        let (expected_name, expected_length, expected_value_hash) = (fields[3], fields[4], fields[5]);

        let values_match = value_hash(&built_in_luts::generate(built_in, size).unwrap()) == expected_value_hash;
        let path =
            lut_provider::get_lut_path_using_cache(&ColorTransform::from_built_in(built_in), &cache.path_text(), size)
                .unwrap()
                .unwrap();
        let name_matches = file_name_of(&path) == expected_name;
        let actual_bytes = std::fs::read(&path).unwrap();
        let expected_bytes = std::fs::read(folder.join("luts").join(expected_name)).unwrap();
        let bytes_match = actual_bytes == expected_bytes && expected_length.parse::<usize>().unwrap() == actual_bytes.len();

        println!(
            "{built_in:?} size {size}: values {}, file name {} ({}), {} bytes {}",
            if values_match { "identical" } else { "DIFFER" },
            if name_matches { "identical" } else { "DIFFERS" },
            file_name_of(&path),
            actual_bytes.len(),
            if bytes_match { "identical" } else { "DIFFER" },
        );
        if !(values_match && name_matches && bytes_match) {
            failures.push(format!("{built_in:?} size {size}"));
        }
    }

    assert!(failures.is_empty(), "differ from the C#: {failures:?}");
}

#[test]
fn oracle_error_messages_are_those_of_the_csharp() {
    let Some(folder) = oracle_folder("oracle_error_messages_are_those_of_the_csharp") else {
        return;
    };
    let out_folder = std::fs::read_to_string(folder.join("out-folder.txt")).unwrap();
    let small = || CubeLut::new(3, None).unwrap();
    let custom = |path: Option<&str>| ColorTransform {
        kind: ColorTransformKind::CustomCubeLut,
        custom_cube_lut_path: path.map(str::to_string),
        ..ColorTransform::default()
    };

    fn describe<T>(result: Result<T, Error>) -> String {
        match result {
            Ok(_) => "NONE".to_string(),
            Err(Error::ArgumentOutOfRange(message)) => format!("ArgumentOutOfRangeException {message}"),
            Err(Error::Argument(message)) => format!("ArgumentException {message}"),
            Err(Error::FileNotFound { message, .. }) => format!("FileNotFoundException {message}"),
            Err(other) => format!("{other:?}"),
        }
    }

    let actual: Vec<(&str, String)> = vec![
        ("cube_lut_size_1", describe(CubeLut::new(1, None))),
        ("cube_lut_size_257", describe(CubeLut::new(257, Some("t")))),
        ("get_entry_red", describe(small().get_entry(3, 0, 0))),
        ("get_entry_green", describe(small().get_entry(0, -1, 0))),
        ("set_entry_blue", describe(small().set_entry(0, 0, 7, Vector3::new(0.0, 0.0, 0.0)))),
        (
            "hdr_wrong_transform",
            describe(hdr_view_assist_lut_generator::generate(BuiltInColorTransform::CanonLog3Rec2020ToRec709, 33)),
        ),
        ("hdr_size_1", describe(hdr_view_assist_lut_generator::generate(BuiltInColorTransform::Bt2020PqToRec709, 1))),
        ("source_format_of_assist", describe(built_in_luts::get_source_format(BuiltInColorTransform::Bt2020HlgToRec709))),
        ("generate_size_0", describe(built_in_luts::generate(BuiltInColorTransform::CanonLogRec709ToRec709, 0))),
        ("log3_size_300", describe(log3_view_assist_lut_generator::generate(300))),
        ("read_empty_path", describe(cube_lut_reader::read(""))),
        ("read_blank_path", describe(cube_lut_reader::read("  "))),
        (
            "read_missing",
            describe(cube_lut_reader::read(&format!("{out_folder}{}missing file.cube", std::path::MAIN_SEPARATOR))),
        ),
        ("write_blank_path", describe(cube_lut_writer::write(" ", &CubeLut::new(2, None).unwrap()))),
        ("cache_empty_directory", describe(lut_cache::get_file_path("", "stem", "x"))),
        ("cache_blank_stem", describe(lut_cache::get_file_path(&out_folder, " ", "x"))),
        (
            "provider_blank_cache",
            describe(lut_provider::get_lut_path_using_cache(
                &ColorTransform::from_built_in(BuiltInColorTransform::Bt2020PqToRec709),
                " ",
                5,
            )),
        ),
        ("provider_no_custom_path", describe(lut_provider::get_lut_path(&custom(None)))),
        ("provider_blank_custom_path", describe(lut_provider::get_lut_path(&custom(Some("  "))))),
    ];

    let expected = std::fs::read_to_string(folder.join("messages.txt")).unwrap();
    assert_eq!(actual.len(), expected.lines().count());
    for (line, (key, actual)) in expected.lines().zip(actual) {
        let fields: Vec<&str> = line.split(' ').collect();
        assert_eq!(fields[0], key);
        let expected = if fields.len() == 3 { format!("{} {}", fields[1], text_of_hex(fields[2])) } else { fields[1].to_string() };
        assert_eq!(expected, actual, "{key}");
    }
}
