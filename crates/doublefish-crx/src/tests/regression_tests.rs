//! Port of modules/DoubleFish.Crx/tests/DoubleFish.Crx.Tests/RegressionTests.cs.
//!
//! One test (or group) per defect of the independent test report; none of them needs the clip.
//! The clip-based counterparts are in `clip_regression_tests`.

use super::allocation::allocated_bytes_for_current_thread;
use super::dotnet_random::DotnetRandom;
use super::synthetic_tests::{
    build_moov, build_moov_with, make_box, synthetic_cmp1, synthetic_info, write_u32,
};
use super::{assert_equal_precision, assert_in_range, temp_file};
use crate::crm_file::parse_moov;
use crate::internal::entropy_decoder::{decode_qp_table, DecodeError};
use crate::*;

// ---- defect: malformed container fields threw OverflowException ---------------------------------

#[test]
fn box_with_huge_64_bit_size_is_a_format_error() {
    // 00 00 00 01 'mdat' 80 00 00 00 00 00 00 00 01 02 03 04
    let mut bytes: Vec<u8> = vec![
        0, 0, 0, 1, b'm', b'd', b'a', b't', 0x80, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4,
    ];
    let path = temp_file();
    std::fs::write(&path, &bytes).unwrap();
    let first = CrmFile::open(&path);
    bytes[8] = 0x7F; // the largest positive 64-bit size: beyond the file, no overflow either
    for b in &mut bytes[9..16] {
        *b = 0xFF;
    }
    std::fs::write(&path, &bytes).unwrap();
    let second = CrmFile::open(&path);
    let _ = std::fs::remove_file(&path);
    assert!(first.unwrap_err().is_format());
    assert!(second.unwrap_err().is_format());
}

#[test]
fn chunk_offset_beyond_any_file_is_a_format_error() {
    for offset in [
        0x8000000000000000u64,
        0xFFFFFFFFFFFFFFFF,
        0x7FFFFFFFFFFFFFFF,
    ] {
        let moov = build_moov(&[1000, 1100], &[offset], 2);
        assert!(parse_moov(&moov, 1_000_000, true).unwrap_err().is_format());
        assert!(parse_moov(&moov, 1_000_000, false).unwrap_err().is_format());

        // The same bad offset in a later chunk: the frames before it stay readable.
        let later = build_moov(&[1000, 1100, 1200], &[10000, offset], 2);
        let (video, frames) = parse_moov(&later, 1_000_000, false).unwrap();
        assert_eq!(2, frames.len());
        assert_eq!(3, video.declared_frame_count);
        assert!(parse_moov(&later, 1_000_000, true).unwrap_err().is_format());
    }
}

#[test]
fn stream_size_fields_of_2_to_31_and_more_are_a_format_error() {
    for field_offset in [8usize, 12, 16, 20] {
        for value in [0x80000000u32, 0xFFFFFFFF, 0x7FFFFFFF, 0x10001] {
            let mut cmp1 = synthetic_cmp1();
            write_u32(&mut cmp1, field_offset, value);
            assert!(CrxStreamInfo::parse(&cmp1).unwrap_err().is_format());
            let moov = build_moov_with(&[1000], &[10000], 1, 0, 1, &cmp1);
            assert!(parse_moov(&moov, 1_000_000, false).unwrap_err().is_format());
        }
    }
}

/// Random damage to a valid index never produces another failure than the two documented ones (the
/// report found OverflowException in about 0.5 % of such cases). In Rust "another failure" would be
/// a panic or an error of another kind.
#[test]
fn mutated_movie_boxes_only_throw_the_documented_exceptions() {
    let good = build_moov(&[1000, 1100, 1200, 1300, 1400], &[10000, 50000, 90000], 2);
    let mut random = DotnetRandom::new(20261121);
    let (mut opened, mut rejected) = (0, 0);
    for trial in 0..200_000 {
        let mut moov = good.clone();
        let changes = 1 + random.next(4);
        for _ in 0..changes {
            let at = random.next(moov.len() as i32) as usize;
            match random.next(4) {
                0 => moov[at] = random.next(256) as u8,
                1 => moov[at] = 0xFF,
                2 => moov[at] = 0x80,
                _ => moov[at] ^= (1u32 << random.next(8)) as u8,
            }
        }
        match parse_moov(
            &moov,
            if trial % 2 == 0 { 1_000_000 } else { 60_000 },
            false,
        ) {
            Ok(_) => opened += 1,
            Err(CrxError::Format(_)) | Err(CrxError::NotSupported(_)) => rejected += 1,
            Err(other) => panic!("trial {trial}: unexpected failure {other:?}"),
        }
    }
    assert!(
        opened > 0 && rejected > 0,
        "opened {opened}, rejected {rejected}"
    );
}

#[test]
fn decoder_rejects_pictures_too_large_for_its_buffers() {
    let info = synthetic_info();
    let huge = CrxStreamInfo {
        coded_width: 65534,
        coded_height: 65534,
        tile_width: 65534,
        tile_height: 65534,
        ..info
    };
    assert!(CrxDecoder::new(&huge, 1).unwrap_err().is_not_supported());
}

// ---- defect: a false sample count made Open allocate 244 MiB before rejecting -------------------

#[test]
fn false_sample_count_is_rejected_without_a_large_allocation() {
    // Fixed sample size 1, sixteen million samples: what the report used.
    let tiny = build_moov_with(&[], &[10000], 16_000_000, 1, 16_000_000, &synthetic_cmp1());
    // A plausible fixed size, the same false count, a file that holds three such frames.
    let plausible = build_moov_with(
        &[],
        &[10000],
        16_000_000,
        1000,
        16_000_000,
        &synthetic_cmp1(),
    );

    // Warm up (statics), then measure the allocation of this thread.
    assert!(parse_moov(&tiny, 1_000_000, false).unwrap_err().is_format());
    parse_moov(&plausible, 13_500, false).unwrap();

    let before = allocated_bytes_for_current_thread();
    let e = parse_moov(&tiny, 1_000_000, false).unwrap_err();
    let rejected_bytes = allocated_bytes_for_current_thread() - before;
    assert!(e.is_format());
    assert!(e.message().contains("invalid size"));
    assert!(
        rejected_bytes < 64 * 1024,
        "rejecting the file allocated {rejected_bytes} bytes"
    );

    let before = allocated_bytes_for_current_thread();
    let (video, frames) = parse_moov(&plausible, 13_500, false).unwrap();
    let opened_bytes = allocated_bytes_for_current_thread() - before;
    assert_eq!(3, frames.len()); // 10000 + 3 * 1000 <= 13500
    assert_eq!(16_000_000, video.declared_frame_count);
    assert!(
        opened_bytes < 256 * 1024,
        "opening the file allocated {opened_bytes} bytes"
    );

    // More declared samples than the limit is still an error.
    let too_many = build_moov_with(&[], &[10000], 1, 1000, 16_000_001, &synthetic_cmp1());
    assert!(parse_moov(&too_many, 1_000_000, false)
        .unwrap_err()
        .is_format());
}

// ---- defect: a clip cut inside the frame data could not be opened at all ------------------------

#[test]
fn file_cut_inside_the_frame_data_opens_with_its_complete_frames() {
    // moov first (as in the camera's files), then five frames of 1000 bytes; the file is cut in frame 3.
    let sizes = [1000u32; 5];
    let probe = make_box("moov", &[&build_moov(&sizes, &[0], 5)]);
    let data_start = probe.len() as u64 + 8;
    let moov = make_box("moov", &[&build_moov(&sizes, &[data_start], 5)]);
    let data: Vec<u8> = (0..5000).map(|i| (i / 1000 + 1) as u8).collect();
    let mut whole = moov.clone();
    whole.extend_from_slice(&[0, 0, 0x13, 0x90, b'm', b'd', b'a', b't']);
    whole.extend_from_slice(&data);
    let path = temp_file();
    let run = || {
        std::fs::write(&path, &whole).unwrap();
        {
            let complete = CrmFile::open_with(&path, true).unwrap();
            assert_eq!(5, complete.frame_count());
            assert!(!complete.is_truncated());
        }

        // Cut 300 bytes into frame 3. The mdat box now claims more bytes than the file has.
        std::fs::write(&path, &whole[..data_start as usize + 3300]).unwrap();
        {
            let cut = CrmFile::open(&path).unwrap();
            assert!(cut.is_truncated());
            assert_eq!(3, cut.frame_count());
            assert_eq!(3, cut.frames().len());
            assert_eq!(3, cut.video().frame_count);
            assert_eq!(5, cut.declared_frame_count());
            assert_eq!(1000, cut.max_frame_size());
            let mut frame = vec![0u8; 1000];
            assert_eq!(1000, cut.read_frame(2, &mut frame).unwrap());
            assert!(frame.iter().all(|&b| b == 3));
            assert!(cut
                .read_frame(3, &mut frame)
                .unwrap_err()
                .is_argument_out_of_range());
        }
        let strict = CrmFile::open_with(&path, true).unwrap_err();
        assert!(strict.is_format());
        assert!(strict.message().contains("Frame 3"));
        assert!(strict.message().contains("truncated"));

        // Cut inside frame 0: nothing is readable, so the file is rejected in both modes.
        std::fs::write(&path, &whole[..data_start as usize + 999]).unwrap();
        assert!(CrmFile::open(&path).unwrap_err().is_format());
    };
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
    let _ = std::fs::remove_file(&path);
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

// ---- defect: linearisation between the sample points ---------------------------------------------

#[test]
fn linearisation_curve_is_cut_off_at_16383_not_bent_towards_it() {
    let table = CrxLinearization::default_table();
    // The report: code 4074 is 16358 in the reference table; the previous construction gave 16341
    // because it used (4076, 16383) as a point of the curve. One count is the accepted tolerance.
    assert_in_range(table.get(4074), 16357, 16359);
    assert_in_range(table.get(4075), 16370, 16383);
    assert_eq!(16383, table.get(4076));
    // The report: the reference leaves the straight line at code 905 (675, the line gives 674).
    assert_eq!(674, table.get(904));
    assert_in_range(table.get(905), 674, 675);

    // Above the toe the curve is an exponential: its steps never shrink by more than rounding.
    let mut c = 1100;
    while c + 64 <= 4075 {
        let first = table.get(c + 32) - table.get(c);
        let second = table.get(c + 64) - table.get(c + 32);
        assert!(
            second >= first - 1,
            "the curve flattens at code {}: steps {first}, {second}",
            c + 32
        );
        c += 32;
    }
    // Smoothness: the step between neighbouring codes changes by at most 2 counts (rounding).
    for c in 906..4075 {
        let change = table.get(c + 1) - 2 * table.get(c) + table.get(c - 1);
        assert_in_range(change, -2, 2);
    }
}

// ---- defect: scale names read as picture sizes --------------------------------------------------

#[test]
fn scale_divisor_and_picture_sizes_are_stated_separately() {
    let info = synthetic_info();
    // Interleaved output of decode_bayer ...
    assert_eq!(
        CrxSize::new(1376, 784),
        info.get_mosaic_size(CrxScale::Full)
    );
    assert_eq!(
        CrxSize::new(688, 392),
        info.get_mosaic_size(CrxScale::Half)
    );
    // ... and the colour picture it stands for: one pixel per cell.
    assert_eq!(CrxSize::new(688, 392), info.get_rgb_size(CrxScale::Full));
    assert_eq!(CrxSize::new(344, 196), info.get_rgb_size(CrxScale::Half));
    assert_eq!(
        CrxSize::new(172, 98),
        info.get_rgb_size(CrxScale::Quarter)
    );
    assert_eq!(CrxSize::new(86, 49), info.get_rgb_size(CrxScale::Eighth));
    for scale in CrxScale::ALL {
        assert_eq!(info.get_plane_size(scale), info.get_rgb_size(scale));
        let mosaic = info.get_mosaic_size(scale);
        assert_eq!(
            CrxPreview::get_size(mosaic.width, mosaic.height),
            info.get_rgb_size(scale)
        );
    }
}

// ---- defect: cancellation was not checked before the file read and in the quantiser table --------

#[test]
fn cancelled_token_stops_every_entry_point_before_any_work() {
    let info = synthetic_info();
    let mut decoder = CrxDecoder::new(&info, 1).unwrap();
    let token = CancellationToken::cancellable();
    token.cancel();
    // Garbage input: without the early check these calls would fail with a format error.
    // The C# also passes a null file to every file-reading entry point; a `&CrmFile` cannot be
    // null, so those four calls have no counterpart here. Their early check is the same line as in
    // the calls below and is exercised with a real file in `cancellation_is_prompt`.
    let garbage = [0u8; 100];
    let mut u = [0u16; 16];
    let (mut u1, mut u2, mut u3) = ([0u16; 16], [0u16; 16], [0u16; 16]);
    let mut s = [0i16; 16];
    assert!(decoder
        .decode_bayer(&garbage, CrxScale::Eighth, &mut u, &token)
        .unwrap_err()
        .is_canceled());
    assert!(decoder
        .decode_bayer_planes(
            &garbage,
            CrxScale::Eighth,
            &mut u,
            &mut u1,
            &mut u2,
            &mut u3,
            &token
        )
        .unwrap_err()
        .is_canceled());
    assert!(decoder
        .decode_components(&garbage, CrxScale::Eighth, &mut s, &token)
        .unwrap_err()
        .is_canceled());
    assert!(decoder
        .measure_reduced_scale_correction(&garbage, &token)
        .unwrap_err()
        .is_canceled());
    // Not cancelled: the same garbage is a format error.
    let mut mosaic = vec![0u16; 172 * 98];
    assert!(decoder
        .decode_bayer(
            &garbage,
            CrxScale::Eighth,
            &mut mosaic,
            &CancellationToken::none()
        )
        .unwrap_err()
        .is_format());
}

#[test]
fn quantiser_table_decode_checks_cancellation() {
    const WIDTH: usize = 8;
    const HEIGHT: usize = 200;
    let stream = [0xFFu8; 4096]; // one bits decode as zero codes: a valid, flat table
    let mut lines = vec![0i32; 2 * (WIDTH + 2)];
    let mut table = vec![0i32; WIDTH * HEIGHT];
    let source = CancellationToken::cancellable();
    decode_qp_table(
        &stream,
        stream.len() - 64,
        WIDTH,
        HEIGHT,
        &mut lines,
        &mut table,
        &source,
    )
    .unwrap();
    source.cancel();
    let cancelled = decode_qp_table(
        &stream,
        stream.len() - 64,
        WIDTH,
        HEIGHT,
        &mut lines,
        &mut table,
        &source,
    );
    assert_eq!(
        Err(DecodeError::Canceled),
        cancelled,
        "the quantiser table decode ignored the cancellation"
    );
}

// ---- defect: reduced-scale level offset (the arithmetic; the levels are tested on the clip) ------

#[test]
fn reduced_scale_correction_holds_twelve_offsets() {
    assert!(CrxReducedScaleCorrection::none().is_none());
    assert!(CrxReducedScaleCorrection::default().is_none());
    assert_eq!(12, CrxReducedScaleCorrection::default().offsets().len());
    let values: Vec<f64> = (1..=12).map(|i| i as f64 / 8.0).collect();
    let c = CrxReducedScaleCorrection::new(&values).unwrap();
    for plane in 0..4 {
        assert_eq!(0.0, c.get_offset(CrxScale::Full, plane).unwrap());
        assert_eq!(
            values[plane as usize],
            c.get_offset(CrxScale::Half, plane).unwrap()
        );
        assert_eq!(
            values[4 + plane as usize],
            c.get_offset(CrxScale::Quarter, plane).unwrap()
        );
        assert_eq!(
            values[8 + plane as usize],
            c.get_offset(CrxScale::Eighth, plane).unwrap()
        );
    }
    let wrong_count = CrxReducedScaleCorrection::new(&[0.0; 11]).unwrap_err();
    assert!(wrong_count.is_argument() && !wrong_count.is_argument_out_of_range());
    assert!(CrxReducedScaleCorrection::new(&[f64::NAN; 12])
        .unwrap_err()
        .is_argument_out_of_range());
    assert!(CrxReducedScaleCorrection::new(&[100.0; 12])
        .unwrap_err()
        .is_argument_out_of_range());
    assert!(c
        .get_offset(CrxScale::Half, 4)
        .unwrap_err()
        .is_argument_out_of_range());
    let mean = CrxReducedScaleCorrection::average(&[c.clone(), CrxReducedScaleCorrection::none()])
        .unwrap();
    assert_equal_precision(
        values[5] / 2.0,
        mean.get_offset(CrxScale::Quarter, 1).unwrap(),
        12,
    );

    // The C# compares references (`Assert.Same`); the Rust decoder holds the value.
    let mut decoder = CrxDecoder::new(&synthetic_info(), 1).unwrap();
    assert_eq!(
        &CrxReducedScaleCorrection::default(),
        decoder.reduced_scale_correction()
    );
    decoder.set_reduced_scale_correction(Some(c.clone()));
    assert_eq!(&c, decoder.reduced_scale_correction());
    decoder.set_reduced_scale_correction(None);
    assert_eq!(
        &CrxReducedScaleCorrection::none(),
        decoder.reduced_scale_correction()
    );
}

// ---- defect: README and test source named the private clip and with it a camera product ----------

fn is_word(byte: Option<u8>) -> bool {
    byte.is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Every position where `needle` occurs in `line`.
fn occurrences<'a>(line: &'a str, needle: &'a str) -> impl Iterator<Item = usize> + 'a {
    line.match_indices(needle).map(|(at, _)| at)
}

/// `\bneedle\b`.
fn has_whole_word(line: &str, needle: &str) -> bool {
    let bytes = line.as_bytes();
    occurrences(line, needle).any(|at| {
        !is_word(at.checked_sub(1).map(|i| bytes[i]))
            && !is_word(bytes.get(at + needle.len()).copied())
    })
}

/// The C# check is the regular expression (case-insensitive, built from pieces there too)
/// a camera model, a recording identifier, a vendor name other than its log curve, or an SDK name.
/// Stated here without a regular-expression library. One adaptation to Rust naming: the curve's
/// name is written with underscores in identifiers, so the vendor name may also be followed by
/// "_log", and "_VENDOR" is allowed in front of "log" in the same way.
fn names_clip_or_product(line: &str) -> bool {
    let line = line.to_ascii_lowercase();
    let vendor = ["can", "on"].concat();
    let followed_by_log = |at: usize| {
        let rest = &line[at + vendor.len()..];
        let rest = rest.strip_prefix([' ', '_']).unwrap_or(rest);
        rest.starts_with("log")
    };
    has_whole_word(&line, &["e", "os"].concat())
        || has_whole_word(&line, &["r5", "c"].concat())
        || has_whole_word(&line, &["r5", " c"].concat())
        || line.as_bytes().windows(5).any(|s| s[0] == b'a' && s[1..4].iter().all(u8::is_ascii_digit) && s[4] == b'c')
        || occurrences(&line, &vendor).any(|at| !followed_by_log(at))
        || line.contains(&["vr", "util"].concat())
        || line.contains(&["vr", " util"].concat())
        || line.contains(&["crm", "sdk"].concat())
        || line.contains(&["cvr", "flts"].concat())
}

fn collect_text_files(folder: &std::path::Path, files: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if path.is_dir() {
            if !(name == "target" || name.starts_with("target-") || name == "bin-out") {
                collect_text_files(&path, files);
            }
        } else if [".rs", ".md", ".toml", ".json"]
            .iter()
            .any(|ending| name.ends_with(ending))
        {
            files.push(path);
        }
    }
}

#[test]
fn module_text_names_no_clip_and_no_product() {
    // The checker itself: what it must find and what it must let pass.
    assert!(names_clip_or_product(&["shot on an E", "OS body"].concat()));
    assert!(names_clip_or_product(&["A12", "3C456 clip"].concat()));
    assert!(names_clip_or_product(&["made by Can", "on"].concat()));
    assert!(!names_clip_or_product(
        &["Can", "on Log 2, build_can", "on_log2_table, Can", "onLog2"].concat()
    ));

    let module = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    if !(module.join("README.md").is_file() && module.join("src").is_dir()) {
        return; // the crate was moved away from its sources: nothing to check
    }
    let mut files = Vec::new();
    collect_text_files(module, &mut files);
    let mut hits = Vec::new();
    for file in files {
        let Ok(text) = std::fs::read_to_string(&file) else {
            continue;
        };
        for (number, line) in text.lines().enumerate() {
            if names_clip_or_product(line) {
                let relative = file.strip_prefix(module).unwrap_or(&file);
                hits.push(format!("{}:{}", relative.display(), number + 1));
            }
        }
    }
    assert!(
        hits.is_empty(),
        "product or clip names in: {}",
        hits.join(", ")
    );
}
