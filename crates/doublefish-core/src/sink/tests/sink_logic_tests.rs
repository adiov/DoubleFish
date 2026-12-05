//! Ports of the tests that need no encoder: `SinkLogicTests` (SinkTests.cs), `SinkHardeningLogicTests`
//! (SinkHardeningTests.cs) and `SinkStallLogicTests.TheStallTimeoutHasADefaultAndIsChecked` (SinkStallTests.cs).
//!
//! Not ported, because they test the RawPipeline tool and its converter and not the sink:
//! `HevcNvencGoesThroughTheSinkUnlessTheOldPipeIsAskedFor`, `EveryRouteOfTheHandOverIsSaidWithItsReason`,
//! `TheOldPipeNamesAPeakAndABufferThatFfmpegTakesAtTwoThousandMegabits`,
//! `TheOldPipeEncodesAtTwoThousandMegabitsAndTheToolSaysWhichHandOverItTook`.

use std::time::Instant;

use super::sink_test_support::{self as support, TestRandom};
use crate::sink::video_sink::{ffmpeg_nvenc_arguments, megabits};
use crate::sink::{open, FFmpegLocator, FrameLayout, FrameLayouts, HevcAccessUnitSplitter, SubmissionOrder, VideoSinkError, VideoSinkKind, VideoSinkSettings};
use crate::{CancellationToken, CancellationTokenSource};

fn open_error(settings: &VideoSinkSettings) -> VideoSinkError {
    match open(settings, &CancellationToken::none()) {
        Ok(_) => panic!("the sink opened"),
        Err(error) => error,
    }
}

fn assert_out_of_range(settings: &VideoSinkSettings) {
    let error = open_error(settings);
    assert!(matches!(error, VideoSinkError::ArgumentOutOfRange(_)), "{error:?}");
}

#[test]
fn interleaved_gop_order_is_a_permutation_that_feeds_every_encoder_in_rising_order() {
    for (frames, gop, encoders) in [(180, 15, 2), (50, 15, 2), (47, 15, 3), (7, 15, 2), (1, 1, 4)] {
        let order = SubmissionOrder::interleaved_gops(frames, gop, encoders);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!((0..frames).collect::<Vec<i64>>(), sorted);
        for e in 0..i64::from(encoders) {
            let own: Vec<i64> = order.iter().copied().filter(|f| f / i64::from(gop) % i64::from(encoders) == e).collect();
            assert!(own.is_sorted(), "encoder {e} of {frames}/{gop}/{encoders}");
        }

        // No encoder waits for more than one group: a frame is never submitted more than encoders x gop positions late or early.
        for (p, frame) in order.iter().enumerate() {
            assert!((frame - p as i64).abs() <= i64::from(encoders) * i64::from(gop));
        }
    }
}

#[test]
fn interleaved_run_order_is_a_permutation_with_rising_frames_inside_each_run() {
    for (frames, run) in [(180_i64, 90_i64), (100, 45), (10, 15)] {
        let order = SubmissionOrder::interleaved_runs(frames, run);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!((0..frames).collect::<Vec<i64>>(), sorted);
        for group in 0..=(frames / run) {
            let own: Vec<i64> = order.iter().copied().filter(|f| f / run == group).collect();
            assert!(own.is_sorted(), "run {group} of {frames}/{run}");
        }
    }
}

#[test]
fn every_layout_becomes_the_same_encoder_planes() {
    for (width, height, pitch) in [(70_i32, 66_i32, 140_i32), (70, 66, 192), (256, 200, 512)] {
        let mut random = TestRandom::new(5);
        let plane = (width * height) as usize;
        let codes: Vec<u16> = (0..plane * 3).map(|_| random.next(0, 1024) as u16).collect();
        let planar10 = support::words_as_bytes(&codes);
        let planar16 = support::words_as_bytes(&codes.iter().map(|code| code << 6).collect::<Vec<u16>>());
        let packed: Vec<u8> = (0..plane)
            // the two spare bits must not leak
            .flat_map(|i| (u32::from(codes[plane + i]) | (u32::from(codes[i]) << 10) | (u32::from(codes[(2 * plane) + i]) << 20) | 0xC000_0000).to_le_bytes())
            .collect();
        for (source, layout) in [(&planar10, FrameLayout::Planar10), (&planar16, FrameLayout::Planar16), (&packed, FrameLayout::PackedXv30)] {
            for threads in [1, 4] {
                let mut target = vec![0xEE_u8; (pitch * height * 3) as usize];
                // SAFETY: the target has pitch x height x 3 bytes.
                unsafe { FrameLayouts::to_planar16(source, layout, width, height, target.as_mut_ptr(), pitch, threads) }.expect("the conversion");
                for p in 0..3_usize {
                    for y in 0..height as usize {
                        let row_start = ((p * height as usize) + y) * pitch as usize;
                        let row = &target[row_start..row_start + (width as usize * 2)];
                        for x in 0..width as usize {
                            let word = u16::from_le_bytes([row[x * 2], row[(x * 2) + 1]]);
                            assert_eq!(codes[(p * plane) + (y * width as usize) + x] << 6, word, "{layout:?}, plane {p}, row {y}, column {x}");
                        }

                        // Bytes between the end of a row and the pitch are not touched.
                        assert!(target[row_start + (width as usize * 2)..row_start + pitch as usize].iter().all(|&byte| byte == 0xEE));
                    }
                }

                let read = FrameLayouts::read(source, layout, width, height, 3, 2);
                let at = (2 * width as usize) + 3;
                assert_eq!((i32::from(codes[at]), i32::from(codes[plane + at]), i32::from(codes[(2 * plane) + at])), read);
            }
        }

        let mut target = vec![0_u8; (pitch * height * 3) as usize];
        // SAFETY: the target has pitch x height x 3 bytes.
        let error = unsafe { FrameLayouts::to_planar16(&planar10[1..], FrameLayout::Planar10, width, height, target.as_mut_ptr(), pitch, 1) };
        assert!(matches!(error, Err(VideoSinkError::Argument(_))), "{error:?}");
    }
}

#[test]
fn settings_outside_their_range_are_refused_before_anything_opens() {
    let good = support::settings("x.mp4", VideoSinkKind::FFmpegPipe, 0, None);
    assert_out_of_range(&VideoSinkSettings { width: 0, ..good.clone() });
    assert_out_of_range(&VideoSinkSettings { preset: 9, ..good.clone() });
    assert_out_of_range(&VideoSinkSettings { gop_frames: 0, ..good.clone() });
    assert_out_of_range(&VideoSinkSettings { bitrate_mbps: Some(-1.0), ..good.clone() });
    assert_out_of_range(&VideoSinkSettings { bitrate_mbps: Some(100.0), max_bitrate_mbps: Some(50.0), ..good.clone() });
    assert_out_of_range(&VideoSinkSettings { output_path: " ".to_string(), ..good.clone() });

    // no frame count
    let error = open_error(&VideoSinkSettings { kind: VideoSinkKind::FFmpegChunked, ..good.clone() });
    assert!(matches!(error, VideoSinkError::Sink(_)), "{error:?}");
    let cancelled = CancellationTokenSource::new();
    cancelled.cancel();
    assert!(matches!(open(&good, &cancelled.token()), Err(VideoSinkError::Canceled)));
}

// The ffmpeg pipe with hevc_nvenc is not a kind macOS has (Open refuses it there).
#[cfg(not(target_os = "macos"))]
#[test]
fn a_missing_ffmpeg_surfaces_as_a_sink_error_on_the_first_frame_of_the_pipe_sink() {
    let output = support::temp_file("missing.mp4");
    let settings = VideoSinkSettings { ffmpeg_path: "no-such-ffmpeg-binary".to_string(), ..support::settings(&output, VideoSinkKind::FFmpegPipe, 0, None) };
    let mut sink = open(&settings, &CancellationToken::none()).expect("the pipe sink opens without ffmpeg");
    let error = sink.submit(0, &support::frame(0, FrameLayout::PackedXv30), FrameLayout::PackedXv30).expect_err("no ffmpeg");
    assert!(matches!(error, VideoSinkError::Sink(_)), "{error:?}");
    assert!(error.message().contains("no-such-ffmpeg-binary"), "{error}");
    assert!(!std::path::Path::new(&output).exists());
}

fn unit(unit_type: u8, four_byte_start_code: bool, first_slice: bool, payload: usize, seed: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    if four_byte_start_code {
        bytes.push(0);
    }

    bytes.extend([0, 0, 1, unit_type << 1, 1]);
    let mut random = TestRandom::new(seed);
    for i in 0..payload {
        // No zero bytes in the payload (the stream's own escaping keeps start codes out of it); bit 7 of the first byte = first slice of a picture.
        let b = random.next(1, 128) as u8;
        bytes.push(if i == 0 { if first_slice { b | 0x80 } else { b & 0x7F } } else { b });
    }

    bytes
}

#[test]
fn the_splitter_cuts_a_stream_into_its_pictures_whatever_the_pieces_it_arrives_in() {
    // Picture 0: parameter sets, a prefix SEI, a picture of two slices. 1: one slice. 2: delimiter, slice, suffix SEI.
    // 3: a prefix SEI and a slice. 4: one slice at the very end.
    let pictures: Vec<Vec<Vec<u8>>> = vec![
        vec![unit(32, true, false, 20, 1), unit(33, true, false, 40, 2), unit(34, true, false, 9, 3), unit(39, false, false, 30, 4), unit(19, false, true, 5000, 5), unit(19, false, false, 3000, 6)],
        vec![unit(1, true, true, 2000, 7)],
        vec![unit(35, true, false, 1, 8), unit(1, false, true, 1500, 9), unit(40, false, false, 12, 10)],
        vec![unit(39, true, false, 16, 11), unit(1, false, true, 1, 12)],
        vec![unit(1, false, true, 700, 13)],
    ];
    let expected: Vec<Vec<u8>> = pictures.iter().map(|picture| picture.concat()).collect();
    let stream: Vec<u8> = expected.concat();
    for piece in [1, 2, 3, 5, 7, 64, 4096, stream.len()] {
        let mut splitter = HevcAccessUnitSplitter::new();
        let mut found: Vec<Vec<u8>> = Vec::new();
        let mut take = |bytes: &[u8]| -> Result<(), VideoSinkError> {
            found.push(bytes.to_vec());
            Ok(())
        };
        for part in stream.chunks(piece) {
            splitter.add(part, &mut take).expect("the splitter");
        }

        splitter.finish(&mut take).expect("the splitter");

        // A second stream through the same splitter (the next run of the chunked sink) starts clean.
        splitter.add(&expected[1], &mut take).expect("the splitter");
        splitter.finish(&mut take).expect("the splitter");

        assert_eq!(expected.len() + 1, found.len(), "pieces of {piece} bytes");
        for (i, picture) in expected.iter().enumerate() {
            assert!(*picture == found[i], "picture {i}, pieces of {piece} bytes");
        }

        assert!(expected[1] == found[expected.len()], "the second stream, pieces of {piece} bytes");
    }
}

#[test]
fn an_output_path_that_cannot_be_written_is_refused_by_open_before_anything_starts() {
    for kind in [VideoSinkKind::Auto, VideoSinkKind::NvencCuda, VideoSinkKind::NvencSystemMemory, VideoSinkKind::FFmpegPipe, VideoSinkKind::FFmpegChunked, VideoSinkKind::VideoToolboxPipe] {
        let folder = std::path::PathBuf::from(support::temp_file("folder"));
        std::fs::create_dir_all(&folder).expect("the folder");
        let read_only = folder.join("readonly.mp4");
        std::fs::write(&read_only, "keep me").expect("the file");
        let mut permissions = std::fs::metadata(&read_only).expect("the file").permissions();
        permissions.set_readonly(true);
        std::fs::set_permissions(&read_only, permissions).expect("read-only");
        let sub_folder = folder.join("a-folder.mp4");
        std::fs::create_dir_all(&sub_folder).expect("the folder");
        for bad in [folder.join("no-such-folder").join("x.mp4"), read_only.clone(), sub_folder.clone()] {
            let start = Instant::now();
            let error = open_error(&support::hardening_settings(&bad.to_string_lossy(), kind, 1280, 720, Some(30)));
            assert!(matches!(error, VideoSinkError::Sink(_)), "{kind:?}: {error:?}");
            assert!(error.message().contains(&*bad.file_name().expect("a name").to_string_lossy()), "{kind:?}: {error}");
            assert!(start.elapsed().as_millis() < 2000, "the refusal must not wait for an encoder");
        }

        assert_eq!("keep me", std::fs::read_to_string(&read_only).expect("the file"));
        let mut entries: Vec<String> = std::fs::read_dir(&folder).expect("the folder").map(|entry| entry.expect("an entry").file_name().to_string_lossy().into_owned()).collect();
        entries.sort();
        assert_eq!(vec!["a-folder.mp4", "readonly.mp4"], entries);

        // The check itself leaves nothing behind for a path that can be written.
        let good = folder.join("good.mp4");
        FFmpegLocator::check_output_writable(&good.to_string_lossy()).expect("a path that can be written");
        assert!(!good.exists());

        support::delete_all(&[&read_only.to_string_lossy()]);
        std::fs::remove_dir_all(&folder).expect("the folder can be removed");
    }
}

#[cfg(windows)]
#[test]
fn the_program_started_is_the_real_ffmpeg_not_a_launcher() {
    use crate::support::dotnet_text::equals_ordinal_ignore_case;

    if crate::support::test_support::ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("the_program_started_is_the_real_ffmpeg_not_a_launcher") {
        return;
    }

    let resolved = FFmpegLocator::resolve(&support::program("ffmpeg"));
    assert!(std::path::Path::new(&resolved).is_file(), "ffmpeg must be on PATH for the sink tests: {resolved}");
    let (product_name, file_description) = FFmpegLocator::version_names(&resolved);
    assert!(!product_name.to_lowercase().contains("shim"), "{product_name}");
    assert!(!file_description.to_lowercase().contains("shim"), "{file_description}");
    assert!(support::run(&resolved, &["-hide_banner", "-version"]).contains("ffmpeg version"));

    // What cannot be found stays as it was given; a full path is taken as it is.
    assert_eq!("no-such-ffmpeg-binary", FFmpegLocator::resolve("no-such-ffmpeg-binary"));
    assert!(equals_ordinal_ignore_case(&resolved, &FFmpegLocator::resolve(&resolved)));
}

#[test]
fn the_new_settings_are_checked_like_the_others() {
    let good = support::settings("x.mp4", VideoSinkKind::FFmpegPipe, 0, None);
    assert_eq!(256, good.max_queued_megabytes);
    assert_out_of_range(&VideoSinkSettings { max_queued_megabytes: 0, ..good.clone() });

    assert_out_of_range(&VideoSinkSettings { vbv_initial_fullness: Some(0.5), ..good.clone() }); // needs a buffer size
    assert_out_of_range(&VideoSinkSettings { vbv_buffer_megabits: Some(100.0), vbv_initial_fullness: Some(1.5), ..good.clone() });
}

#[test]
fn the_stall_timeout_has_a_default_and_is_checked() {
    let good = support::settings("x.mp4", VideoSinkKind::FFmpegPipe, 0, None);
    assert_eq!(Some(60.0), good.writer_stall_timeout_seconds);
    VideoSinkSettings { writer_stall_timeout_seconds: None, ..good.clone() }.validate().expect("no timeout is valid");
    VideoSinkSettings { writer_stall_timeout_seconds: Some(0.1), ..good.clone() }.validate().expect("0.1 s is valid");
    assert_out_of_range(&VideoSinkSettings { writer_stall_timeout_seconds: Some(0.0), ..good.clone() });
    assert_out_of_range(&VideoSinkSettings { writer_stall_timeout_seconds: Some(-5.0), ..good.clone() });
    assert_out_of_range(&VideoSinkSettings { writer_stall_timeout_seconds: Some(f64::NAN), ..good.clone() });
    assert_out_of_range(&VideoSinkSettings { writer_stall_timeout_seconds: Some(f64::INFINITY), ..good.clone() });
}

/// Not a port of one C# test: the defaults of the settings record, which the C# tests rely on throughout.
#[test]
fn the_settings_have_the_defaults_of_the_record() {
    let settings = VideoSinkSettings::default();
    assert_eq!(VideoSinkKind::Auto, settings.kind);
    assert_eq!((15, 4, 14), (settings.gop_frames, settings.preset, settings.constant_qp));
    assert_eq!((true, 1, 2, 2), (settings.full_range, settings.matrix_coefficients, settings.colour_primaries, settings.transfer_characteristics));
    assert_eq!((0, 4, 256), (settings.parallelism, settings.buffers_per_session, settings.max_queued_megabytes));
    assert_eq!(("ffmpeg", "mp4"), (settings.ffmpeg_path.as_str(), settings.container_format.as_str()));
    assert_eq!(Some(60.0), settings.writer_stall_timeout_seconds);
    assert_eq!(1280 * 720 * 6, support::settings("x.mp4", VideoSinkKind::Auto, 0, None).bytes_per_frame(FrameLayout::Planar16));
    assert_eq!(1280 * 720 * 4, support::settings("x.mp4", VideoSinkKind::Auto, 0, None).bytes_per_frame(FrameLayout::PackedXv30));
    assert_eq!("60000/1001", support::settings("x.mp4", VideoSinkKind::Auto, 0, None).frame_rate_text());
}

/// Not a port of one C# test: the hevc_nvenc command line of the two ffmpeg kinds, which the C# checks only
/// through the encodes. The numbers are those of the comment in `FFmpegNvencArguments` and of
/// `EncodeRoundingBitrateTests.NvencBitrate_ComesWithABufferTheLevelsAllow` (a named buffer that fits 31 bits).
#[test]
fn the_hevc_nvenc_command_names_a_peak_and_a_buffer() {
    fn after<'a>(arguments: &'a [String], option: &str) -> Option<&'a str> {
        arguments.iter().position(|argument| argument == option).map(|at| arguments[at + 1].as_str())
    }

    let good = support::settings("x.mp4", VideoSinkKind::FFmpegPipe, 0, None);
    let constant = ffmpeg_nvenc_arguments(&good);
    assert_eq!(Some("constqp"), after(&constant, "-rc"));
    assert_eq!(Some("20"), after(&constant, "-qp"));
    assert_eq!(Some("p1"), after(&constant, "-preset"));
    assert_eq!(Some("yuv444p16le"), after(&constant, "-pix_fmt"));
    assert_eq!(Some("pc"), after(&constant, "-color_range"));
    assert_eq!(Some("bt709"), after(&constant, "-colorspace"));
    assert_eq!(None, after(&constant, "-bufsize"));
    assert_eq!(None, after(&constant, "-level"));

    let high = ffmpeg_nvenc_arguments(&VideoSinkSettings { bitrate_mbps: Some(2000.0), hevc_level_idc: Some(186), full_range: false, matrix_coefficients: 9, ..good.clone() });
    assert_eq!(Some("vbr"), after(&high, "-rc"));
    assert_eq!(Some("2000M"), after(&high, "-b:v"));
    assert_eq!(Some("2147M"), after(&high, "-maxrate"));
    assert_eq!(Some("2147M"), after(&high, "-bufsize"));
    assert_eq!(Some("6.2"), after(&high, "-level"));
    assert_eq!(Some("tv"), after(&high, "-color_range"));
    assert_eq!(Some("bt2020nc"), after(&high, "-colorspace"));

    let usual = ffmpeg_nvenc_arguments(&VideoSinkSettings { bitrate_mbps: Some(800.0), vbv_buffer_megabits: Some(400.5), hevc_level_idc: Some(183), ..good.clone() });
    assert_eq!(Some("1000M"), after(&usual, "-maxrate"));
    assert_eq!(Some("400.5M"), after(&usual, "-bufsize"));
    assert_eq!(Some("6.1"), after(&usual, "-level"));

    let lossless = ffmpeg_nvenc_arguments(&VideoSinkSettings { lossless: true, bitrate_mbps: Some(100.0), ..good });
    assert_eq!(Some("lossless"), after(&lossless, "-tune"));
    assert_eq!(None, after(&lossless, "-rc"));
    assert_eq!("0.125M", megabits(0.125));
    assert_eq!("12.346M", megabits(12.3456));
}
