//! Port of `SinkHardeningEncodeTests` (SinkHardeningTests.cs). These encode with the NVIDIA encoder and ffmpeg;
//! without them each test prints why it is skipped and returns.
//!
//! Not ported: `FramesComputedByAKernelOnTheGpuAreEncodedExactlyAndInOrder`, whose producer is a compiled CUDA
//! kernel (the Rust engine's kernels run on wgpu; see the GPU seam of the sink).

use std::sync::atomic::{AtomicI64, Ordering};
use std::time::{Duration, Instant};

use super::sink_test_support::{self as support, processes, skip_because_nvenc_is_missing};
use crate::sink::{open, FFmpegChunkedSink, FFmpegPipeSink, FrameLayout, NvencSink, VideoSink, VideoSinkError, VideoSinkKind, VideoSinkResult, VideoSinkSettings};
use crate::{CancellationToken, CancellationTokenSource};

const WIDTH: i32 = 1280;
const HEIGHT: i32 = 720;

fn open_sink(settings: &VideoSinkSettings) -> Box<dyn VideoSink> {
    open(settings, &CancellationToken::none()).unwrap_or_else(|error| panic!("the sink did not open: {error}"))
}

fn nvenc(sink: &dyn VideoSink) -> &NvencSink {
    sink.as_any().downcast_ref::<NvencSink>().expect("an NvencSink")
}

/// `cancel.CancelAfter(milliseconds)`.
fn cancel_after(cancel: &CancellationTokenSource, milliseconds: u64) {
    let cancel = cancel.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(milliseconds));
        cancel.cancel();
    });
}

/// A muxing writer that takes nothing: the queue of encoded video fills to its limit, then Submit stands still
/// (it used to return for ever while the memory grew), and cancelling frees it.
#[test]
fn a_writer_that_does_not_read_holds_submit_back_at_the_queue_limit() {
    if skip_because_nvenc_is_missing("a_writer_that_does_not_read_holds_submit_back_at_the_queue_limit") {
        return;
    }

    let _gpu = support::gpu();
    for kind in [VideoSinkKind::NvencCuda, VideoSinkKind::NvencSystemMemory] {
        let output = support::temp_file("stalled.mp4");
        let deaf = support::script("deaf", "ping -n 600 127.0.0.1 >nul");
        let frame = support::noise(WIDTH, HEIGHT, 1);
        const LIMIT_MEGABYTES: i64 = 16;
        const BUFFERS: i64 = 4;
        let cancel = CancellationTokenSource::new();
        {
            let settings = VideoSinkSettings {
                lossless: true,
                max_queued_megabytes: LIMIT_MEGABYTES as i32,
                buffers_per_session: BUFFERS as i32,
                ffmpeg_path: deaf.clone(),
                ..support::hardening_settings(&output, kind, WIDTH, HEIGHT, None)
            };
            let mut sink = open(&settings, &cancel.token()).unwrap_or_else(|error| panic!("{kind:?}: {error}"));
            let queued_bytes = nvenc(sink.as_ref()).queued_bytes_watch();
            let submitted = AtomicI64::new(0);
            let mut peak = 0_i64;
            std::thread::scope(|scope| {
                let submitter = scope.spawn(|| -> Option<VideoSinkError> {
                    for n in 0..2000 {
                        if let Err(error) = sink.submit(n, &frame, FrameLayout::Planar16) {
                            return Some(error);
                        }

                        submitted.fetch_add(1, Ordering::SeqCst);
                    }

                    None
                });

                // It comes to rest: no submit for a whole second.
                let mut last = -1_i64;
                assert!(
                    support::wait_for(
                        || {
                            peak = peak.max(queued_bytes());
                            let now = submitted.load(Ordering::SeqCst);
                            let still = now == last && now > 0;
                            last = now;
                            std::thread::sleep(Duration::from_millis(1000));
                            still
                        },
                        60000
                    ),
                    "{kind:?}: Submit never stood still"
                );
                let at_rest = submitted.load(Ordering::SeqCst);
                assert!(!submitter.is_finished(), "{kind:?}");

                // One lossless noise picture is 3.5 to 4.5 MB and is counted as the pooled array it lies in (a power of two,
                // at most 8 MiB): the limit, the picture that crossed it, and the pictures that were inside the encoder when
                // the submitter was stopped.
                let queued = queued_bytes();
                peak = peak.max(queued);
                let bound = (LIMIT_MEGABYTES << 20) + ((BUFFERS + 1) * (8 << 20));
                assert!((LIMIT_MEGABYTES << 20..=bound).contains(&peak), "{kind:?}: peak {peak}");
                assert!((2..=(bound / (3 << 20)) + BUFFERS + 2).contains(&at_rest), "{kind:?}: {at_rest} frames");

                std::thread::sleep(Duration::from_millis(1500));
                assert_eq!(at_rest, submitted.load(Ordering::SeqCst), "{kind:?}");
                assert_eq!(queued, queued_bytes(), "{kind:?}");

                cancel.cancel();
                let start = Instant::now();
                while !submitter.is_finished() && start.elapsed() < Duration::from_millis(10000) {
                    std::thread::sleep(Duration::from_millis(10));
                }

                assert!(submitter.is_finished(), "{kind:?}: cancelling did not free the submitter");
                assert_eq!(Some(VideoSinkError::Canceled), submitter.join().expect("the submitter"), "{kind:?}");
            });
        }

        support::delete_all(&[&output, &deaf]);
    }
}

/// The real ffmpeg as a reader with a clock: it takes standard input as raw pictures of 1 MiB at ten per second
/// (-readrate 1) and throws them away. It ignores the arguments the sink gives it.
pub(super) fn slow_writer() -> String {
    support::script(
        "slow",
        &format!("\"{}\" -hide_banner -loglevel error -readrate 1 -f rawvideo -pixel_format gray -video_size 1024x1024 -framerate 10 -i pipe:0 -f null -", support::real_ffmpeg()),
    )
}

/// A writer that is slower than the encoder: everything arrives, and the memory never passed the bound.
#[test]
fn a_slow_writer_gets_every_picture_while_the_queue_stays_bounded() {
    if skip_because_nvenc_is_missing("a_slow_writer_gets_every_picture_while_the_queue_stays_bounded") {
        return;
    }

    let _gpu = support::gpu();
    const FRAMES: i64 = 60;
    const LIMIT_MEGABYTES: i64 = 8;
    let (width, height) = (640, 360);
    let output = support::temp_file("slow.mp4");
    let slow = slow_writer();
    let noise: Vec<Vec<u8>> = (0..4).map(|i| support::noise(width, height, i)).collect();
    let result: VideoSinkResult = {
        let settings = VideoSinkSettings {
            lossless: true,
            max_queued_megabytes: LIMIT_MEGABYTES as i32,
            ffmpeg_path: slow.clone(),
            ..support::hardening_settings(&output, VideoSinkKind::NvencCuda, width, height, Some(FRAMES))
        };
        let mut sink = open_sink(&settings);
        for n in 0..FRAMES {
            sink.submit(n, &noise[n as usize % noise.len()], FrameLayout::Planar16).expect("a frame");
        }

        sink.finish().expect("the run")
    };

    assert_eq!(FRAMES, result.frames);
    assert!(result.video_bytes > 30 << 20, "the stream must be much larger than the limit to test anything: {}", result.video_bytes);
    // Every picture is counted as the pooled array it lies in (a power of two): the limit, the picture that
    // crossed it, four inside the encoder.
    let array = ((result.video_bytes / FRAMES) as u64).next_power_of_two() as i64;
    assert!((LIMIT_MEGABYTES << 20..=(LIMIT_MEGABYTES << 20) + (5 * array)).contains(&result.peak_queued_bytes), "peak {}", result.peak_queued_bytes);
    assert!(result.back_pressure_seconds > 0.2, "Submit was held back for {} s only", result.back_pressure_seconds);
    assert!(result.back_pressure_seconds <= result.submit_seconds);
    assert!(result.notes.iter().any(|note| note.contains("waiting for the muxing writer")));

    // The writer set the pace: about 10 MiB per second for all but its first second.
    assert!(result.seconds > (result.video_bytes as f64 / 1_048_576.0 / 10.0) - 2.5, "{} bytes went through in {} s", result.video_bytes, result.seconds);
    support::delete_all(&[&output, &slow]);
}

fn packet_positions(file: &str, stream: &str) -> Vec<(f64, i64)> {
    let text = support::run("ffprobe", &["-v", "error", "-select_streams", stream, "-show_entries", "packet=pts_time,pos", "-of", "csv=p=0", file]);
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| {
            let parts: Vec<&str> = line.split(',').collect();
            (parts[0].parse::<f64>().expect("a time"), parts[1].parse::<i64>().expect("a position"))
        })
        .collect()
}

/// The file is written while the frames come, sound and picture side by side, although the muxing ffmpeg has a
/// second input: the picture carries its time stamps into ffmpeg. (As a bare stream it did not, and ffmpeg held
/// ten seconds of video in memory before it wrote any.)
#[test]
fn the_mux_writes_as_it_goes_with_sound_as_a_second_input() {
    if skip_because_nvenc_is_missing("the_mux_writes_as_it_goes_with_sound_as_a_second_input") {
        return;
    }

    let _gpu = support::gpu();
    const FRAMES: i64 = 420; // 7 s: less than the ten the old mux kept back
    let (width, height) = (320, 240);
    let output = support::temp_file("streaming.mp4");
    let noise: Vec<Vec<u8>> = (0..5).map(|i| support::noise(width, height, 10 + i)).collect();
    let file_length = || std::fs::metadata(&output).map_or(0, |file| file.len() as i64);
    let size_before_finish;
    let result = {
        let seconds = crate::support::dotnet_text::format_double_custom(FRAMES as f64 * 1001.0 / 60000.0, 6);
        let settings = VideoSinkSettings {
            lossless: true,
            mux_input_arguments: ["-f", "lavfi", "-t", &seconds, "-i", "sine=frequency=440:sample_rate=48000"].map(str::to_string).to_vec(),
            mux_map_arguments: ["-map", "1:a:0", "-c:a", "aac", "-b:a", "128k"].map(str::to_string).to_vec(),
            mux_output_arguments: ["-tag:v", "hvc1", "-brand", "mp42", "-video_track_timescale", "60000", "-timecode", "00:27:57;10"].map(str::to_string).to_vec(),
            ..support::hardening_settings(&output, VideoSinkKind::NvencCuda, width, height, Some(FRAMES))
        };
        let mut sink = open_sink(&settings);
        for n in 0..FRAMES - 30 {
            sink.submit(n, &noise[n as usize % noise.len()], FrameLayout::Planar16).expect("a frame");
        }

        // 390 pictures of about 0.28 MB are with the sink; most of them must reach the file without Finish.
        support::wait_for(|| file_length() > 60 << 20, 8000);
        size_before_finish = file_length();
        for n in FRAMES - 30..FRAMES {
            sink.submit(n, &noise[n as usize % noise.len()], FrameLayout::Planar16).expect("a frame");
        }

        sink.finish().expect("the file")
    };

    assert!(result.video_bytes > 90 << 20, "stream of {} bytes", result.video_bytes);
    assert!(size_before_finish > 60 << 20, "only {size_before_finish} bytes of {} were in the file before Finish", result.video_bytes);

    // Exact time stamps, the timecode, and the sound over the whole length.
    let (pts, keys, time_base) = support::packets(&output);
    assert_eq!("1/60000", time_base);
    assert_eq!((0..FRAMES).map(|i| i * 1001).collect::<Vec<i64>>(), pts);
    assert_eq!((FRAMES / 15) as usize, keys);
    let streams = support::run("ffprobe", &["-v", "error", "-show_entries", "stream=codec_type,codec_name,codec_tag_string,avg_frame_rate:stream_tags=timecode", "-of", "default=nw=1", &output]);
    for expected in ["codec_name=aac", "codec_tag_string=tmcd", "TAG:timecode=00:27:57;10", "avg_frame_rate=60000/1001"] {
        assert!(streams.contains(expected), "{expected} is missing in\n{streams}");
    }

    // Sound and picture lie side by side: every sound packet sits in the file near the pictures of its own time.
    let video = packet_positions(&output, "v:0");
    let audio = packet_positions(&output, "a:0");
    let sound_packets = (FRAMES as f64 * 1001.0 / 60000.0 * 48000.0 / 1024.0) as usize;
    assert!((sound_packets - 2..=sound_packets + 3).contains(&audio.len()), "{} sound packets", audio.len());
    let mut worst = 0.0_f64;
    for (time, position) in &audio {
        let video_time = video.iter().rev().find(|(_, video_position)| video_position < position).map_or(0.0, |(video_time, _)| *video_time);
        worst = worst.max((video_time - time).abs());
    }

    assert!(worst < 0.5, "a sound packet lies {worst:.3} s of video away from its own time");
    support::delete_all(&[&output]);
}

/// The time stamps are exact for every frame rate (the bare stream needed a rate that divides ffmpeg's clock).
#[test]
fn time_stamps_are_exact_at_every_frame_rate() {
    if skip_because_nvenc_is_missing("time_stamps_are_exact_at_every_frame_rate") {
        return;
    }

    let _gpu = support::gpu();
    for (numerator, denominator) in [(24000, 1001), (25, 1), (30000, 1001), (50, 1), (48000, 1001), (120, 7)] {
        const FRAMES: i64 = 40;
        let output = support::temp_file(&format!("rate-{numerator}-{denominator}.mp4"));
        {
            let settings = VideoSinkSettings {
                frame_rate_numerator: numerator,
                frame_rate_denominator: denominator,
                mux_output_arguments: ["-tag:v", "hvc1", "-video_track_timescale", &numerator.to_string()].map(str::to_string).to_vec(),
                ..support::settings(&output, VideoSinkKind::NvencCuda, 0, Some(FRAMES))
            };
            let mut sink = open_sink(&settings);
            for n in 0..FRAMES {
                sink.submit(n, &support::frame(n, FrameLayout::Planar16), FrameLayout::Planar16).expect("a frame");
            }

            sink.finish().expect("the file");
        }

        let (pts, _, time_base) = support::packets(&output);
        assert_eq!(format!("1/{numerator}"), time_base);
        assert_eq!((0..FRAMES).map(|i| i * i64::from(denominator)).collect::<Vec<i64>>(), pts, "{numerator}/{denominator}");
        let durations = support::run("ffprobe", &["-v", "error", "-select_streams", "v:0", "-show_entries", "packet=dts,duration", "-of", "csv=p=0", &output]);
        let lines: Vec<&str> = durations.lines().map(str::trim).filter(|line| !line.is_empty()).collect();
        assert_eq!((0..FRAMES).map(|i| format!("{},{denominator}", i * i64::from(denominator))).collect::<Vec<String>>(), lines, "{numerator}/{denominator}");
        support::delete_all(&[&output]);
    }
}

/// "ffmpeg" is a launcher that starts the real program and waits. Killing the launcher alone used to go unnoticed
/// until Finish, with the real ffmpeg left running on the file. Now the sink fails at once and nothing is left.
#[test]
fn killing_only_a_launcher_of_ffmpeg_is_noticed_at_once_and_leaves_nothing_running() {
    if skip_because_nvenc_is_missing("killing_only_a_launcher_of_ffmpeg_is_noticed_at_once_and_leaves_nothing_running") {
        return;
    }

    let _gpu = support::gpu();
    for kind in [VideoSinkKind::NvencCuda, VideoSinkKind::FFmpegChunked, VideoSinkKind::FFmpegPipe] {
        const FRAMES: i64 = 3000;
        let output = support::temp_file("launcher.mp4");
        let launcher = support::script("launcher", &format!("\"{}\" %*", support::real_ffmpeg()));
        {
            let settings = VideoSinkSettings { ffmpeg_path: launcher.clone(), ..support::settings(&output, kind, 0, Some(FRAMES)) };
            let mut sink = open_sink(&settings);
            let frame = support::frame(3, FrameLayout::Planar16);
            let mut position = 0_i64;
            while position < 30 {
                let n = sink.frame_at_position(position);
                sink.submit(n, &frame, FrameLayout::Planar16).unwrap_or_else(|error| panic!("{kind:?}: {error}"));
                position += 1;
            }

            let any = sink.as_any();
            let launchers: Vec<u32> = if let Some(nvenc) = any.downcast_ref::<NvencSink>() {
                vec![nvenc.mux_process_id()]
            } else if let Some(chunked) = any.downcast_ref::<FFmpegChunkedSink>() {
                chunked.process_ids()
            } else {
                vec![any.downcast_ref::<FFmpegPipeSink>().expect("one of the three kinds").process_id()]
            };
            assert!(!launchers.is_empty(), "{kind:?}");
            assert_eq!(Some("cmd".to_string()), processes::name(launchers[0]).map(|name| name.to_lowercase()), "{kind:?}"); // the launcher, not ffmpeg
            processes::kill(launchers[0]); // only it: its ffmpeg child stays, as with a killed shim

            let start = Instant::now();
            let mut run = || -> Result<(), VideoSinkError> {
                while position < FRAMES {
                    let n = sink.frame_at_position(position);
                    sink.submit(n, &frame, FrameLayout::Planar16)?;
                    position += 1;
                }

                sink.finish().map(drop)
            };
            let error = run().expect_err("the launcher was killed");
            assert!(matches!(error, VideoSinkError::Sink(_)), "{kind:?}: {error:?}");
            assert!(position < FRAMES, "{kind:?}: the failure came only from Finish");
            assert!(start.elapsed().as_millis() < 5000, "{kind:?}: noticed after {} ms", start.elapsed().as_millis());
            assert!(error.message().to_lowercase().contains("ffmpeg"), "{kind:?}: {error}");
            sink.dispose();

            // Nothing holds the output or a run file any more: all of it can be removed at once.
            for left in support::files_beginning_with(&output, "") {
                std::fs::remove_file(&left).unwrap_or_else(|error| panic!("{kind:?}: {} is still held: {error}", left.display()));
            }

            assert!(support::files_beginning_with(&output, "").is_empty(), "{kind:?}");
        }

        support::delete_all(&[&output, &launcher]);
    }
}

/// ffmpeg that ends by itself in the middle (here: it is killed) is an error of the next Submit, with every kind.
#[test]
fn a_mux_that_dies_is_an_error_of_the_next_submits_not_of_finish() {
    if skip_because_nvenc_is_missing("a_mux_that_dies_is_an_error_of_the_next_submits_not_of_finish") {
        return;
    }

    let _gpu = support::gpu();
    for kind in [VideoSinkKind::NvencCuda, VideoSinkKind::NvencSystemMemory] {
        let output = support::temp_file("dies.mp4");
        {
            let mut sink = open_sink(&support::settings(&output, kind, 0, None));
            let mux_program = nvenc(sink.as_ref()).mux_program();
            assert!(!mux_program.to_lowercase().contains("chocolatey\\bin"), "{mux_program}");
            let frame = support::frame(1, FrameLayout::Planar16);
            let mut n = 0_i64;
            while n < 20 {
                sink.submit(n, &frame, FrameLayout::Planar16).unwrap_or_else(|error| panic!("{kind:?}: {error}"));
                n += 1;
            }

            let mux = nvenc(sink.as_ref()).mux_process_id();
            assert_eq!(Some("ffmpeg".to_string()), processes::name(mux).map(|name| name.to_lowercase()), "{kind:?}");
            processes::kill(mux);

            let mut failure = None;
            while n < 2000 {
                if let Err(error) = sink.submit(n, &frame, FrameLayout::Planar16) {
                    failure = Some(error);
                    break;
                }

                n += 1;
            }

            assert!(matches!(failure, Some(VideoSinkError::Sink(_))), "{kind:?}: {failure:?}");
            assert!((20..=400).contains(&n), "{kind:?}: {n}");
        }

        support::delete_all(&[&output]);
    }
}

#[test]
fn the_frame_count_is_held_to_and_a_second_finish_is_an_error() {
    if skip_because_nvenc_is_missing("the_frame_count_is_held_to_and_a_second_finish_is_an_error") {
        return;
    }

    let _gpu = support::gpu();
    for kind in [VideoSinkKind::NvencCuda, VideoSinkKind::NvencSystemMemory, VideoSinkKind::FFmpegPipe, VideoSinkKind::FFmpegChunked] {
        let output = support::temp_file("count.mp4");
        let layout = FrameLayout::Planar16;

        // Fewer than announced: Finish refuses (it used to write a shorter file without a word).
        {
            let mut sink = open_sink(&support::settings(&output, kind, 0, Some(30)));
            for p in 0..20 {
                let n = sink.frame_at_position(p);
                sink.submit(n, &support::frame(n, layout), layout).unwrap_or_else(|error| panic!("{kind:?}: {error}"));
            }

            let error = sink.finish().expect_err("20 of 30 frames");
            assert!(matches!(error, VideoSinkError::Sink(_)), "{kind:?}: {error:?}");
            assert!(error.message().contains("20 of 30"), "{kind:?}: {error}");
        }

        // Exactly as announced: one more frame is refused, the file is complete, a second Finish is an error.
        {
            let mut sink = open_sink(&support::settings(&output, kind, 0, Some(30)));
            for p in 0..30 {
                let n = sink.frame_at_position(p);
                sink.submit(n, &support::frame(n, layout), layout).unwrap_or_else(|error| panic!("{kind:?}: {error}"));
            }

            let error = sink.submit(30, &support::frame(30, layout), layout).expect_err("one frame too many");
            assert!(matches!(error, VideoSinkError::InvalidOperation(_)), "{kind:?}: {error:?}");
            assert_eq!(30, sink.finish().unwrap_or_else(|error| panic!("{kind:?}: {error}")).frames);
            assert!(sink.finish().expect_err("a second finish").is_invalid_operation(), "{kind:?}");
            assert!(sink.submit(30, &support::frame(30, layout), layout).expect_err("a frame after the end").is_invalid_operation(), "{kind:?}");
        }

        assert_eq!(30, support::packets(&output).0.len(), "{kind:?}");
        support::delete_all(&[&output]);
    }
}

/// A cancel that arrives from another thread in the middle of the work is reported as a cancel, by every kind.
#[test]
fn a_cancel_from_another_thread_is_a_cancel_not_a_sink_error() {
    if skip_because_nvenc_is_missing("a_cancel_from_another_thread_is_a_cancel_not_a_sink_error") {
        return;
    }

    let _gpu = support::gpu();
    let (width, height) = (3840, 2160);
    const FRAMES: i64 = 60;
    let frame = support::noise(width, height, 3);
    for (kind, during_finish) in [
        (VideoSinkKind::NvencCuda, false),
        (VideoSinkKind::FFmpegPipe, false),
        (VideoSinkKind::FFmpegChunked, false),
        (VideoSinkKind::FFmpegChunked, true),
        (VideoSinkKind::NvencCuda, true),
    ] {
        let output = support::temp_file("cancelled.mp4");
        for round in 0..3_u64 {
            let cancel = CancellationTokenSource::new();
            let settings = VideoSinkSettings { constant_qp: 1, ..support::hardening_settings(&output, kind, width, height, Some(FRAMES)) };
            let mut sink = open(&settings, &cancel.token()).unwrap_or_else(|error| panic!("{kind:?}: {error}"));
            let mut run = || -> Result<(), VideoSinkError> {
                for p in 0..FRAMES {
                    if !during_finish && p == 12 {
                        cancel_after(&cancel, 10 + (25 * round));
                    }

                    let n = sink.frame_at_position(p);
                    sink.submit(n, &frame, FrameLayout::Planar16)?;
                }

                if during_finish {
                    cancel_after(&cancel, 5 + (40 * round));
                }

                sink.finish().map(drop)
            };
            match run() {
                Err(error) => assert_eq!(VideoSinkError::Canceled, error, "{kind:?}, during finish {during_finish}, round {round}"),
                Ok(()) => assert!(during_finish, "{kind:?}, round {round}: the run ended before the cancel"), // Finish may win the race; then the file is whole
            }

            sink.dispose();
            for left in support::files_beginning_with(&output, "") {
                std::fs::remove_file(&left).unwrap_or_else(|error| panic!("{kind:?}: {} is still held: {error}", left.display()));
            }

            // The cancel of this round may still be on its way; it must not reach the next one (each has its own source).
            drop(sink);
        }

        support::delete_all(&[&output]);
    }
}

/// What the encoder does with the six bits below the 10-bit code of its 16-bit input, measured without loss:
/// it drops them (truncation, never rounding), from CUDA memory, from system memory and through ffmpeg alike.
/// A producer therefore has to round to 10 bits itself (add 32 before the shift, clamp at 1023).
#[test]
fn the_encoder_drops_the_six_bits_below_the_ten_bit_code() {
    if skip_because_nvenc_is_missing("the_encoder_drops_the_six_bits_below_the_ten_bit_code") {
        return;
    }

    let _gpu = support::gpu();
    for kind in [VideoSinkKind::NvencCuda, VideoSinkKind::NvencSystemMemory, VideoSinkKind::FFmpegPipe] {
        let low_bits = [0, 1, 31, 32, 33, 63];
        let output = support::temp_file("lowbits.mp4");
        let mut frames: Vec<Vec<u16>> = Vec::new();
        {
            let settings = VideoSinkSettings { lossless: true, ..support::hardening_settings(&output, kind, WIDTH, HEIGHT, Some(low_bits.len() as i64)) };
            let mut sink = open_sink(&settings);
            for (n, &low) in low_bits.iter().enumerate() {
                let mut words = vec![0_u16; (WIDTH * HEIGHT * 3) as usize];
                support::expected(&mut words, WIDTH, HEIGHT, n as i32, 0, low); // codes 100..611 in luma, each with the same low bits
                sink.submit(n as i64, &support::words_as_bytes(&words), FrameLayout::Planar16).unwrap_or_else(|error| panic!("{kind:?}: {error}"));
                frames.push(words);
            }

            sink.finish().unwrap_or_else(|error| panic!("{kind:?}: {error}"));
        }

        let pictures = support::decode(&output, WIDTH, HEIGHT);
        assert_eq!(low_bits.len(), pictures.len(), "{kind:?}");
        for (n, &low) in low_bits.iter().enumerate() {
            let truncated = frames[n].iter().zip(&pictures[n]).filter(|(sent, decoded)| **decoded == **sent >> 6).count();
            let rounded = frames[n].iter().zip(&pictures[n]).filter(|(sent, decoded)| u32::from(**decoded) == (u32::from(**sent) + 32) >> 6).count();
            assert!(
                truncated == frames[n].len(),
                "{kind:?}, low bits {low}: {truncated} of {} samples are the truncated code, {rounded} the rounded one",
                frames[n].len()
            );
        }

        support::delete_all(&[&output]);
    }
}
