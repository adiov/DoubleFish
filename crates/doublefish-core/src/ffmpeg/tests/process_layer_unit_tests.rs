//! Port of tests/DoubleFish.Core.Tests/FFmpeg/ProcessLayerUnitTests.cs.
//!
//! Tests of the small text-handling helpers; none of them runs FFmpeg. One module per C# test
//! class of the file.

mod bounded_text_tail_tests {
    use crate::ffmpeg::bounded_text_tail::{BoundedTextTail, NEW_LINE};

    #[test]
    fn keeps_everything_while_under_the_limit() {
        let mut tail = BoundedTextTail::new(100).unwrap();
        tail.add_line("first");
        tail.add_line("second");

        assert_eq!(format!("first{NEW_LINE}second"), tail.to_string());
    }

    #[test]
    fn drops_the_oldest_lines_when_over_the_limit() {
        let mut tail = BoundedTextTail::new(10).unwrap();
        tail.add_line("aaaaa");
        tail.add_line("bbbbb");
        tail.add_line("ccccc");

        assert_eq!(format!("bbbbb{NEW_LINE}ccccc"), tail.to_string());
    }

    #[test]
    fn cuts_a_single_overlong_line_to_its_end() {
        let mut tail = BoundedTextTail::new(4).unwrap();
        tail.add_line("0123456789");

        assert_eq!("6789", tail.to_string());
    }

    #[test]
    fn stays_bounded_over_many_lines() {
        let mut tail = BoundedTextTail::new(1000).unwrap();
        for index in 0..100_000 {
            tail.add_line(&format!("line number {index}"));
        }

        let text = tail.to_string();
        assert!(text.encode_utf16().count() <= 1000 + (100 * NEW_LINE.len()));
        assert!(text.ends_with("line number 99999"));
    }
}

mod ffmpeg_progress_parser_tests {
    use crate::ffmpeg::ffmpeg_progress_parser::FFmpegProgressParser;
    use crate::support::test_support::assert_equal_precision;
    use crate::TimeSpan;

    #[test]
    fn emits_one_snapshot_per_block() {
        // A block exactly as FFmpeg 7.1.1 prints it.
        let block = [
            "frame=120",
            "fps=57.30",
            "stream_0_0_q=-1.0",
            "bitrate=  11.3kbits/s",
            "total_size=5563",
            "out_time_us=3933333",
            "out_time_ms=3933333",
            "out_time=00:00:03.933333",
            "dup_frames=0",
            "drop_frames=0",
            "speed=100x",
        ];
        let mut parser = FFmpegProgressParser::new();

        for line in block {
            assert_eq!(None, parser.add_line(Some(line)));
        }

        let snapshot = parser.add_line(Some("progress=continue"));

        let snapshot = snapshot.expect("a snapshot");
        assert_eq!(120, snapshot.frame);
        assert_equal_precision(57.3, snapshot.fps, 6);
        assert_eq!(TimeSpan::from_ticks(39_333_330), snapshot.out_time);
        assert!(!snapshot.is_end);
    }

    #[test]
    fn marks_the_last_block() {
        let mut parser = FFmpegProgressParser::new();
        parser.add_line(Some("frame=5"));

        let snapshot = parser.add_line(Some("progress=end"));

        let snapshot = snapshot.expect("a snapshot");
        assert!(snapshot.is_end);
        assert_eq!(5, snapshot.frame);
    }

    #[test]
    fn treats_not_available_values_as_zero() {
        let mut parser = FFmpegProgressParser::new();
        parser.add_line(Some("frame=0"));
        parser.add_line(Some("fps=0.00"));
        parser.add_line(Some("out_time_us=N/A"));

        let snapshot = parser.add_line(Some("progress=continue"));

        let snapshot = snapshot.expect("a snapshot");
        assert_eq!(TimeSpan::ZERO, snapshot.out_time);
    }

    #[test]
    fn ignores_lines_that_are_not_key_value_pairs() {
        for line in [None, Some(""), Some("no separator here"), Some("=value without key")] {
            assert_eq!(None, FFmpegProgressParser::new().add_line(line), "{line:?}");
        }
    }
}

mod ffmpeg_errors_tests {
    use crate::ffmpeg::ffmpeg_errors;

    #[test]
    fn headline_quotes_the_last_log_line() {
        let log = "[AVFilterGraph @ 0001] No such filter: 'nosuchfilter'\r\nError parsing global options: Invalid argument\r\n\r\n";

        let exception = ffmpeg_errors::create("FFmpeg could not convert the clip", -22, log);

        let (message, exit_code, error_output) = exception.as_ffmpeg_failed().expect("an FFmpegFailed error");
        assert_eq!(
            "FFmpeg could not convert the clip (exit code -22): Error parsing global options: Invalid argument",
            message
        );
        assert_eq!(message, exception.to_string());
        assert_eq!(-22, exit_code);
        assert_eq!(log, error_output);
    }

    #[test]
    fn headline_works_with_an_empty_log() {
        let exception = ffmpeg_errors::create("FFmpeg could not convert the clip", 1, "");

        assert_eq!("FFmpeg could not convert the clip (exit code 1).", exception.to_string());
    }
}

mod ffmpeg_argument_format_tests {
    use crate::ffmpeg::ffmpeg_argument_format;
    use crate::TimeSpan;

    /// `TimeSpan.FromMilliseconds` for a whole number of milliseconds.
    fn from_milliseconds(milliseconds: i64) -> TimeSpan {
        TimeSpan::from_ticks(milliseconds * 10_000)
    }

    #[test]
    fn seconds_uses_plain_decimal_notation() {
        for (milliseconds, expected) in [(0, "0"), (1500, "1.5"), (2001, "2.001"), (3_600_000, "3600")] {
            assert_eq!(expected, ffmpeg_argument_format::seconds(from_milliseconds(milliseconds)));
        }
    }

    #[test]
    fn seconds_keeps_microseconds() {
        // One frame at 30000/1001 fps is 0.033366... seconds.
        assert_eq!("0.033367", ffmpeg_argument_format::seconds(TimeSpan::from_ticks(333_667)));
    }
}

mod ffmpeg_locator_tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    use crate::api::FFmpegSource;
    use crate::ffmpeg::ffmpeg_locator;
    use crate::ffmpeg::tests::ffmpeg_test_support;
    use crate::support::dotnet_path;

    /// The folder of one test (the C# class makes one per test and deletes it in `Dispose`).
    struct TestFolder {
        folder: PathBuf,
    }

    impl TestFolder {
        fn new() -> TestFolder {
            static COUNTER: AtomicU32 = AtomicU32::new(0);
            // Stands in for `Guid.NewGuid().ToString("N")`.
            let nanoseconds = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.subsec_nanos());
            let name = format!("locator-{}-{nanoseconds:08x}-{}", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed));
            let folder = std::env::temp_dir().join("DoubleFish.Tests").join(name);
            std::fs::create_dir_all(&folder).expect("the test folder can be created");
            TestFolder { folder }
        }

        fn text(&self) -> String {
            self.folder.to_string_lossy().into_owned()
        }

        fn path_of(&self, file_name: &str) -> String {
            self.folder.join(file_name).to_string_lossy().into_owned()
        }
    }

    impl Drop for TestFolder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.folder);
        }
    }

    #[test]
    fn explicit_directory_with_both_tools_wins_over_everything_else() {
        let folder = TestFolder::new();
        for name in [ffmpeg_locator::FFMPEG_FILE_NAME, ffmpeg_locator::FFPROBE_FILE_NAME] {
            std::fs::write(folder.path_of(name), "").unwrap();
            #[cfg(target_os = "macos")]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(folder.path_of(name), std::fs::Permissions::from_mode(0o755)).unwrap();
            }
        }

        let tools = ffmpeg_locator::try_locate(Some(&folder.text()));

        let tools = tools.expect("the tools of the explicit folder");
        assert_eq!(FFmpegSource::ExplicitDirectory, tools.source);
        assert_eq!(folder.path_of(ffmpeg_locator::FFMPEG_FILE_NAME), tools.ffmpeg_path);
        assert_eq!(folder.path_of(ffmpeg_locator::FFPROBE_FILE_NAME), tools.ffprobe_path);
    }

    #[test]
    fn explicit_directory_with_only_one_tool_is_skipped() {
        let folder = TestFolder::new();
        std::fs::write(folder.path_of(ffmpeg_locator::FFMPEG_FILE_NAME), "").unwrap();

        let tools = ffmpeg_locator::try_locate(Some(&folder.text()));

        // Either nothing is found, or a complete installation elsewhere is; the half-filled
        // folder must never be the answer.
        assert!(tools.is_none_or(|tools| tools.source != FFmpegSource::ExplicitDirectory));
    }

    #[test]
    fn malformed_explicit_directory_is_skipped_without_throwing() {
        let tools = ffmpeg_locator::try_locate(Some("this|is<not>a*path?\0"));

        assert!(tools.is_none_or(|tools| tools.source != FFmpegSource::ExplicitDirectory));
    }

    #[test]
    fn finds_the_installed_tools_and_both_come_from_one_folder() {
        if ffmpeg_test_support::skip_because_ffmpeg_is_missing("finds_the_installed_tools_and_both_come_from_one_folder") {
            return;
        }

        let tools = ffmpeg_locator::locate(None).unwrap();

        assert!(Path::new(&tools.ffmpeg_path).is_file());
        assert!(Path::new(&tools.ffprobe_path).is_file());
        assert_eq!(dotnet_path::get_directory_name(&tools.ffmpeg_path), dotnet_path::get_directory_name(&tools.ffprobe_path));
    }
}

mod export_progress_calculator_tests {
    use crate::api::{ExportStage, MediaInfo, Rational, TrimRange};
    use crate::ffmpeg::export_progress_calculator::ExportProgressCalculator;
    use crate::ffmpeg::ffmpeg_process::FFmpegProgressSnapshot;
    use crate::support::test_support::assert_equal_precision;
    use crate::TimeSpan;

    /// The C# helper has the default `fps = 30.0`; [`snapshot`] is that case.
    fn snapshot_at(frame: i64, out_seconds: f64, fps: f64) -> FFmpegProgressSnapshot {
        FFmpegProgressSnapshot { frame, fps, out_time: TimeSpan::from_seconds(out_seconds), is_end: false }
    }

    fn snapshot(frame: i64, out_seconds: f64) -> FFmpegProgressSnapshot {
        snapshot_at(frame, out_seconds, 30.0)
    }

    #[test]
    fn fraction_is_output_time_over_expected_duration() {
        let mut calculator = ExportProgressCalculator::new(TimeSpan::from_seconds(10.0), 30.0, None);

        let progress = calculator.on_encoding_progress(&snapshot_at(75, 2.5, 12.5), TimeSpan::from_seconds(5.0));

        assert_eq!(ExportStage::Encoding, progress.stage);
        assert_equal_precision(0.25, progress.fraction, 6);
        assert_eq!(75, progress.frames_done);
        assert_eq!(300, progress.total_frames);
        assert_eq!(12.5, progress.fps);
        assert_eq!(TimeSpan::from_seconds(5.0), progress.elapsed);

        // A quarter took 5 s, so the remaining three quarters need 15 s.
        let eta = progress.eta.expect("an estimate");
        assert_equal_precision(15.0, eta.total_seconds(), 6);
    }

    #[test]
    fn fraction_never_decreases_and_stays_below_one_while_encoding() {
        let mut calculator = ExportProgressCalculator::new(TimeSpan::from_seconds(10.0), 30.0, None);

        let first = calculator.on_encoding_progress(&snapshot(150, 5.0), TimeSpan::from_seconds(1.0)).fraction;
        let second = calculator.on_encoding_progress(&snapshot(140, 4.0), TimeSpan::from_seconds(2.0)).fraction;
        let overshoot = calculator.on_encoding_progress(&snapshot(400, 12.0), TimeSpan::from_seconds(3.0));

        assert_equal_precision(0.5, first, 6);
        assert_equal_precision(0.5, second, 6);
        assert_eq!(ExportProgressCalculator::ENCODING_FRACTION_LIMIT, overshoot.fraction);
        assert_eq!(400, overshoot.frames_done);
    }

    #[test]
    fn no_eta_at_the_very_start() {
        let mut calculator = ExportProgressCalculator::new(TimeSpan::from_seconds(100.0), 30.0, None);

        let progress = calculator.on_encoding_progress(&snapshot(1, 0.03), TimeSpan::from_seconds(1.0));

        assert_eq!(None, progress.eta);
    }

    #[test]
    fn unknown_duration_gives_zero_fraction_but_still_counts_frames() {
        let mut calculator = ExportProgressCalculator::new(TimeSpan::ZERO, 30.0, None);

        let progress = calculator.on_encoding_progress(&snapshot(90, 3.0), TimeSpan::from_seconds(1.0));

        assert_eq!(0.0, progress.fraction);
        assert_eq!(0, progress.total_frames);
        assert_eq!(90, progress.frames_done);
        assert_eq!(None, progress.eta);
    }

    #[test]
    fn metadata_then_done_finish_at_exactly_one() {
        let mut calculator = ExportProgressCalculator::new(TimeSpan::from_seconds(10.0), 30.0, None);
        calculator.on_encoding_progress(&snapshot(300, 10.0), TimeSpan::from_seconds(4.0));

        let metadata = calculator.on_writing_metadata(TimeSpan::from_seconds(5.0));
        let done = calculator.on_done(TimeSpan::from_seconds(6.0));

        assert_eq!(ExportStage::WritingMetadata, metadata.stage);
        assert!(metadata.fraction < 1.0);
        assert_eq!(ExportStage::Done, done.stage);
        assert_eq!(1.0, done.fraction);
        assert_eq!(300, done.frames_done);
        assert_eq!(Some(TimeSpan::ZERO), done.eta);
    }

    #[test]
    fn expected_duration_follows_the_trim_range() {
        let ten_seconds = create_source(TimeSpan::from_seconds(10.0));
        let unknown_length = create_source(TimeSpan::ZERO);
        let middle = TrimRange::new(Some(TimeSpan::from_seconds(2.0)), Some(TimeSpan::from_seconds(6.0)));
        let past_the_end = TrimRange::new(Some(TimeSpan::from_seconds(8.0)), Some(TimeSpan::from_seconds(60.0)));

        assert_eq!(TimeSpan::from_seconds(10.0), ExportProgressCalculator::get_expected_duration(&ten_seconds, TrimRange::WHOLE_CLIP));
        assert_eq!(TimeSpan::from_seconds(4.0), ExportProgressCalculator::get_expected_duration(&ten_seconds, middle));
        assert_eq!(TimeSpan::from_seconds(2.0), ExportProgressCalculator::get_expected_duration(&ten_seconds, past_the_end));
        assert_eq!(TimeSpan::from_seconds(4.0), ExportProgressCalculator::get_expected_duration(&unknown_length, middle));
        assert_eq!(TimeSpan::ZERO, ExportProgressCalculator::get_expected_duration(&unknown_length, TrimRange::WHOLE_CLIP));
    }

    fn create_source(duration: TimeSpan) -> MediaInfo {
        MediaInfo {
            path: r"C:\clips\example.mp4".to_string(),
            width: 640,
            height: 320,
            frame_rate: Rational::new(30, 1),
            duration,
            video_codec: "h264".to_string(),
            pixel_format: "yuv420p".to_string(),
            bit_depth: 8,
            has_audio: false,
            ..MediaInfo::default()
        }
    }
}
