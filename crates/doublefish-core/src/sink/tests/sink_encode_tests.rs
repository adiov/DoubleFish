//! Port of `SinkEncodeTests` (SinkTests.cs). These encode with the NVIDIA encoder and ffmpeg; without them
//! each test prints why it is skipped and returns.
//!
//! Not ported: `TheConverterWritesTheSamePicturesThroughTheSinkAsThroughThePipe` (the whole RawPipeline converter).

use std::collections::HashSet;

use super::sink_test_support::{self as support, skip_because_nvenc_is_missing};
use crate::sink::nvenc_native::{CudaDriver, CudaScope};
use crate::sink::{open, FrameLayout, VideoSink, VideoSinkError, VideoSinkKind, VideoSinkSettings};
use crate::{CancellationToken, CancellationTokenSource};

fn open_sink(settings: &VideoSinkSettings) -> Box<dyn VideoSink> {
    open(settings, &CancellationToken::none()).unwrap_or_else(|error| panic!("the sink did not open: {error}"))
}

/// Every kind writes every frame once, in frame order, with exact time stamps and a key frame every 15 frames.
#[test]
fn every_frame_arrives_once_in_order_with_exact_time_stamps() {
    if skip_because_nvenc_is_missing("every_frame_arrives_once_in_order_with_exact_time_stamps") {
        return;
    }

    let _gpu = support::gpu();
    for (kind, parallelism, layout, frames) in [
        (VideoSinkKind::Auto, 0, FrameLayout::Planar16, 45_i64),
        (VideoSinkKind::NvencCuda, 0, FrameLayout::PackedXv30, 31),
        (VideoSinkKind::NvencCuda, 2, FrameLayout::Planar16, 50),
        (VideoSinkKind::NvencCuda, 3, FrameLayout::Planar10, 47),
        (VideoSinkKind::NvencSystemMemory, 0, FrameLayout::Planar16, 45),
        (VideoSinkKind::NvencSystemMemory, 2, FrameLayout::PackedXv30, 50),
        (VideoSinkKind::FFmpegPipe, 0, FrameLayout::PackedXv30, 45),
        (VideoSinkKind::FFmpegPipe, 0, FrameLayout::Planar16, 20),
        (VideoSinkKind::FFmpegChunked, 2, FrameLayout::PackedXv30, 50),
        (VideoSinkKind::FFmpegChunked, 3, FrameLayout::Planar10, 47),
    ] {
        let row = format!("{kind:?}, {parallelism}, {layout:?}, {frames}");
        let output = support::temp_file(&format!("{kind:?}-{parallelism}.mp4"));
        let result = {
            let mut sink = open_sink(&support::settings(&output, kind, parallelism, Some(frames)));
            let mut positions = HashSet::new();
            for p in 0..frames {
                let n = sink.frame_at_position(p);
                assert!(positions.insert(n), "{row}");
                sink.submit(n, &support::frame(n, layout), layout).unwrap_or_else(|error| panic!("{row}: {error}"));
            }

            sink.finish().unwrap_or_else(|error| panic!("{row}: {error}"))
        };

        assert_eq!(frames, result.frames, "{row}");
        assert_eq!(None, result.substitution, "{row}");
        let (pts, keys, time_base) = support::packets(&output);
        assert_eq!("1/60000", time_base, "{row}");
        assert_eq!((0..frames).map(|i| i * 1001).collect::<Vec<i64>>(), pts, "{row}");
        assert_eq!(((frames + 14) / 15) as usize, keys, "{row}");

        let means = support::mean_luma_per_picture(&output);
        assert_eq!(frames as usize, means.len(), "{row}");
        for (n, mean) in means.iter().enumerate() {
            // The ramp adds 1.5 on average; the encoder may move a flat picture by a code or two, never by the 8 between frames.
            let expected = f64::from(support::level(n as i64)) + 1.5;
            assert!((expected - 2.5..=expected + 2.5).contains(mean), "{row}: picture {n} has mean {mean}");
        }

        let stream = support::run(
            "ffprobe",
            &["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,profile,pix_fmt,color_range,color_space,codec_tag_string,has_b_frames", "-of", "default=nw=1", &output],
        );
        for expected in ["codec_name=hevc", "profile=Rext", "pix_fmt=yuv444p10le", "color_range=pc", "color_space=bt709", "codec_tag_string=hvc1", "has_b_frames=0"] {
            assert!(stream.contains(expected), "{row}: {expected} is missing in\n{stream}");
        }

        assert!(support::files_beginning_with(&output, ".run").is_empty(), "{row}");
        println!("{row}: {} | {}", result.description, stream.split_whitespace().collect::<Vec<&str>>().join(" "));
        support::delete(&output);
    }
}

#[test]
fn auto_opens_the_encoder_inside_the_process_on_cuda_memory() {
    if skip_because_nvenc_is_missing("auto_opens_the_encoder_inside_the_process_on_cuda_memory") {
        return;
    }

    let _gpu = support::gpu();
    let output = support::temp_file("auto.mp4");
    {
        let sink = open_sink(&support::settings(&output, VideoSinkKind::Auto, 0, None));
        assert!(sink.description().contains("NVENC API in process"));
        assert!(sink.description().contains("CUDA"));
        assert!(sink.accepts_cuda_frames());
        assert_eq!(7, sink.frame_at_position(7));
    }

    support::delete(&output);
}

/// The GPU seam of the sink: frames that lie in CUDA device memory already, uploaded there by the test.
#[test]
fn frames_already_in_cuda_memory_are_encoded_without_coming_back() {
    if skip_because_nvenc_is_missing("frames_already_in_cuda_memory_are_encoded_without_coming_back") {
        return;
    }

    let _gpu = support::gpu();
    const FRAMES: usize = 20;
    let output = support::temp_file("device.mp4");
    let driver = CudaDriver::get().expect("the CUDA driver");
    let mut device = [0_u64; FRAMES];
    let (mut device_index, mut context) = (0_i32, 0_usize);
    // SAFETY: the documented start of the driver API, with places for the results.
    unsafe {
        assert_eq!(0, (driver.cuInit)(0));
        assert_eq!(0, (driver.cuDeviceGet)(&raw mut device_index, 0));
        assert_eq!(0, (driver.cuDevicePrimaryCtxRetain)(&raw mut context, device_index));
    }

    {
        let _scope = CudaScope::new(driver, context).expect("the context");
        for (n, address) in device.iter_mut().enumerate() {
            let frame = support::frame(n as i64, FrameLayout::Planar16);
            // SAFETY: a device buffer of the size of the frame, filled from the frame.
            unsafe {
                assert_eq!(0, (driver.cuMemAlloc_v2)(address, frame.len()));
                assert_eq!(0, (driver.cuMemcpyHtoD_v2)(*address, frame.as_ptr().cast(), frame.len()));
            }
        }
    }

    {
        let mut sink = open_sink(&support::settings(&output, VideoSinkKind::NvencCuda, 0, None));
        for (n, address) in device.iter().enumerate() {
            sink.submit_cuda_frame(n as i64, *address).expect("a frame on the device");
        }

        assert_eq!(FRAMES as i64, sink.finish().expect("the file").frames);
    }

    let means = support::mean_luma_per_picture(&output);
    assert_eq!(FRAMES, means.len());
    for (n, mean) in means.iter().enumerate() {
        let level = f64::from(support::level(n as i64));
        assert!((level - 1.0..=level + 4.0).contains(mean), "picture {n} has mean {mean}");
    }

    {
        let unused = support::temp_file("unused.mp4");
        let mut system = open_sink(&support::settings(&unused, VideoSinkKind::NvencSystemMemory, 0, None));
        assert!(!system.accepts_cuda_frames());
        assert!(matches!(system.submit_cuda_frame(0, device[0]), Err(VideoSinkError::NotSupported(_))));
    }

    {
        let _scope = CudaScope::new(driver, context).expect("the context");
        for address in device {
            // SAFETY: a buffer allocated above, freed once.
            unsafe { (driver.cuMemFree_v2)(address) };
        }
    }

    // SAFETY: the context retained above.
    unsafe { (driver.cuDevicePrimaryCtxRelease_v2)(device_index) };
    support::delete(&output);
}

#[test]
fn a_frame_out_of_order_or_of_the_wrong_size_is_refused_and_the_sink_stays_usable() {
    if skip_because_nvenc_is_missing("a_frame_out_of_order_or_of_the_wrong_size_is_refused_and_the_sink_stays_usable") {
        return;
    }

    let _gpu = support::gpu();
    for (kind, parallelism) in [(VideoSinkKind::NvencCuda, 0), (VideoSinkKind::NvencCuda, 2), (VideoSinkKind::FFmpegPipe, 0), (VideoSinkKind::FFmpegChunked, 2)] {
        let row = format!("{kind:?}, {parallelism}");
        const FRAMES: i64 = 30;
        let output = support::temp_file("order.mp4");
        let layout = FrameLayout::PackedXv30;
        {
            let mut sink = open_sink(&support::settings(&output, kind, parallelism, Some(FRAMES)));
            let (first, second) = (sink.frame_at_position(0), sink.frame_at_position(1));
            let error = sink.submit(first + 2, &support::frame(2, layout), layout).expect_err("out of order");
            assert!(error.is_invalid_operation(), "{row}: {error:?}");
            let error = sink.submit(first, &[0_u8; 100], layout).expect_err("the wrong size");
            assert!(matches!(error, VideoSinkError::Argument(_)), "{row}: {error:?}");
            sink.submit(first, &support::frame(first, layout), layout).unwrap_or_else(|error| panic!("{row}: {error}"));
            let error = sink.submit(first, &support::frame(first, layout), layout).expect_err("twice");
            assert!(error.is_invalid_operation(), "{row}: {error:?}");
            sink.submit(second, &support::frame(second, layout), layout).unwrap_or_else(|error| panic!("{row}: {error}"));
            for p in 2..FRAMES {
                let n = sink.frame_at_position(p);
                sink.submit(n, &support::frame(n, layout), layout).unwrap_or_else(|error| panic!("{row}: {error}"));
            }

            assert_eq!(FRAMES, sink.finish().unwrap_or_else(|error| panic!("{row}: {error}")).frames);
            assert_eq!(FRAMES as usize, support::packets(&output).0.len(), "{row}");
        }

        support::delete(&output);
    }
}

#[test]
fn cancelling_stops_the_sink_and_leaves_no_running_encoder() {
    if skip_because_nvenc_is_missing("cancelling_stops_the_sink_and_leaves_no_running_encoder") {
        return;
    }

    let _gpu = support::gpu();
    for kind in [VideoSinkKind::NvencCuda, VideoSinkKind::NvencSystemMemory, VideoSinkKind::FFmpegPipe, VideoSinkKind::FFmpegChunked] {
        let output = support::temp_file("cancel.mp4");
        let layout = FrameLayout::Planar16;
        let cancel = CancellationTokenSource::new();
        {
            let mut sink = open(&support::settings(&output, kind, 0, Some(400)), &cancel.token()).unwrap_or_else(|error| panic!("{kind:?}: {error}"));
            for p in 0..20 {
                let n = sink.frame_at_position(p);
                sink.submit(n, &support::frame(n % 40, layout), layout).unwrap_or_else(|error| panic!("{kind:?}: {error}"));
            }

            cancel.cancel();
            let n = sink.frame_at_position(20);
            let error = sink.submit(n, &support::frame(20, layout), layout).expect_err("cancelled");
            assert_eq!(VideoSinkError::Canceled, error, "{kind:?}");
            assert_eq!(Some(VideoSinkError::Canceled), sink.finish().err(), "{kind:?}");
        }

        // Nothing holds the file any more: it can be removed (or was never created).
        let _ = std::fs::remove_file(&output);
        assert!(!std::path::Path::new(&output).exists(), "{kind:?}");
        assert!(support::files_beginning_with(&output, ".run").is_empty(), "{kind:?}");
    }
}

#[test]
fn a_mux_that_cannot_start_or_write_surfaces_as_a_sink_error() {
    if skip_because_nvenc_is_missing("a_mux_that_cannot_start_or_write_surfaces_as_a_sink_error") {
        return;
    }

    let _gpu = support::gpu();
    let output = support::temp_file("x.mp4");
    let missing = VideoSinkSettings { ffmpeg_path: "no-such-ffmpeg-binary".to_string(), ..support::settings(&output, VideoSinkKind::NvencCuda, 0, None) };
    assert!(matches!(open(&missing, &CancellationToken::none()).err(), Some(VideoSinkError::Sink(_))));

    // An output folder that does not exist is refused by Open (the hardening tests). An ffmpeg that fails for a reason
    // nobody can check beforehand (here: a sound input that does not exist) ends at once; the error reaches Submit
    // or Finish with ffmpeg's words.
    let no_sound = VideoSinkSettings {
        mux_input_arguments: vec!["-i".to_string(), support::temp_file("no-such-sound.wav")],
        mux_map_arguments: vec!["-map".to_string(), "1:a:0".to_string()],
        ..support::settings(&output, VideoSinkKind::NvencCuda, 0, None)
    };
    let mut sink = open_sink(&no_sound);
    let mut run = || -> Result<(), VideoSinkError> {
        for n in 0..200 {
            sink.submit(n, &support::frame(n % 40, FrameLayout::Planar16), FrameLayout::Planar16)?;
        }

        sink.finish().map(drop)
    };
    let error = run().expect_err("ffmpeg has no sound to read");
    assert!(matches!(error, VideoSinkError::Sink(_)), "{error:?}");
    assert!(error.message().to_lowercase().contains("ffmpeg"), "{error}");
    drop(sink);
    support::delete(&output);
}

#[test]
fn finish_without_a_frame_is_an_error_and_dispose_without_finish_is_quiet() {
    if skip_because_nvenc_is_missing("finish_without_a_frame_is_an_error_and_dispose_without_finish_is_quiet") {
        return;
    }

    let _gpu = support::gpu();
    let output = support::temp_file("empty.mp4");
    {
        let mut sink = open_sink(&support::settings(&output, VideoSinkKind::NvencCuda, 0, None));
        assert!(matches!(sink.finish(), Err(VideoSinkError::Sink(_))));
    }

    {
        let mut sink = open_sink(&support::settings(&output, VideoSinkKind::NvencCuda, 2, Some(60)));
        let first = sink.frame_at_position(0);
        sink.submit(first, &support::frame(0, FrameLayout::Planar16), FrameLayout::Planar16).expect("the first frame");
        assert!(matches!(sink.finish(), Err(VideoSinkError::Sink(_)))); // 1 of 60 frames
    }

    {
        let mut sink = open_sink(&support::settings(&output, VideoSinkKind::NvencSystemMemory, 0, None));
        sink.submit(0, &support::frame(0, FrameLayout::Planar16), FrameLayout::Planar16).expect("the first frame");
    }

    // An unfinished NVENC sink removes what it wrote.
    assert!(!std::path::Path::new(&output).exists());
    support::delete(&output);
}

/// Not a port of one C# test: one run at the size and rate of a real export (8192 x 4096 at 59.94 fps, VBR at
/// 2000 Mbit/s, level 6.2, the settings `VideoSinkSettings` documents), through `Auto`. The pictures are noise
/// that changes from frame to frame, so the encoder spends what it is given.
#[test]
fn a_run_at_the_size_and_rate_of_a_real_export_keeps_to_its_bit_rate() {
    if skip_because_nvenc_is_missing("a_run_at_the_size_and_rate_of_a_real_export_keeps_to_its_bit_rate") {
        return;
    }

    let _gpu = support::gpu();
    const FRAMES: i64 = 45;
    let (width, height) = (8192, 4096);
    let output = support::temp_file("export-size.mp4");
    let mut frame = support::noise(width, height, 40);
    let result = {
        let settings = VideoSinkSettings {
            preset: 4,
            bitrate_mbps: Some(2000.0),
            max_bitrate_mbps: Some(2000.0),
            hevc_level_idc: Some(186),
            mux_output_arguments: ["-tag:v", "hvc1", "-brand", "mp42", "-video_track_timescale", "60000"].map(str::to_string).to_vec(),
            ..support::hardening_settings(&output, VideoSinkKind::Auto, width, height, Some(FRAMES))
        };
        let mut sink = open_sink(&settings);
        for n in 0..FRAMES {
            sink.submit(n, &frame, FrameLayout::Planar16).expect("a frame");
            frame.rotate_left(2 * 12_347); // other noise for the next picture, without making it anew
        }

        sink.finish().expect("the file")
    };

    assert_eq!(FRAMES, result.frames);
    assert!(result.description.contains("CUDA device memory"), "{}", result.description);
    let megabits_per_second = result.video_bytes as f64 * 8.0 / 1e6 / (FRAMES as f64 * 1001.0 / 60000.0);
    // Three quarters of a second is short for a rate control that looks at whole seconds: a wide band.
    assert!((1200.0..=2400.0).contains(&megabits_per_second), "{megabits_per_second} Mbit/s");
    let (pts, keys, _) = support::packets(&output);
    assert_eq!((0..FRAMES).map(|i| i * 1001).collect::<Vec<i64>>(), pts);
    assert_eq!(3, keys);
    let stream = support::run(
        "ffprobe",
        &["-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=codec_name,profile,level,pix_fmt,width,height,color_range,color_space,codec_tag_string,nb_read_frames", "-of", "default=nw=1", &output],
    );
    for expected in ["codec_name=hevc", "profile=Rext", "level=186", "pix_fmt=yuv444p10le", "width=8192", "height=4096", "color_range=pc", "color_space=bt709", "codec_tag_string=hvc1", "nb_read_frames=45"] {
        assert!(stream.contains(expected), "{expected} is missing in\n{stream}");
    }

    println!(
        "8192 x 4096: {} | {megabits_per_second:.0} Mbit/s, {:.1} s for {FRAMES} frames | {} | {}",
        result.description,
        result.seconds,
        stream.split_whitespace().collect::<Vec<&str>>().join(" "),
        result.notes.join(" | ")
    );
    support::delete(&output);
}

/// Not a port of one C# test; what `PreciseNvencColourTagTests` (tests/DoubleFish.Core.Tests/FFmpeg) rests on in
/// the sink: the range, matrix, primaries and transfer codes of the settings are the tags of the stream. (The
/// tests of that file themselves are about `PreciseNvencExport` in the `ffmpeg` folder, not about the sink.)
#[test]
fn the_nvenc_sink_writes_the_colour_tags_of_the_settings() {
    if skip_because_nvenc_is_missing("the_nvenc_sink_writes_the_colour_tags_of_the_settings") {
        return;
    }

    let _gpu = support::gpu();
    for (kind, full_range, matrix, primaries, transfer, expected) in [
        (VideoSinkKind::NvencCuda, false, 9, 9, 16, ["color_range=tv", "color_space=bt2020nc", "color_primaries=bt2020", "color_transfer=smpte2084"]),
        (VideoSinkKind::NvencSystemMemory, true, 1, 11, 17, ["color_range=pc", "color_space=bt709", "color_primaries=smpte431", "color_transfer=smpte428"]),
        (VideoSinkKind::NvencCuda, true, 1, 2, 2, ["color_range=pc", "color_space=bt709", "color_primaries=unknown", "color_transfer=unknown"]),
    ] {
        let output = support::temp_file("colour.mp4");
        {
            let settings = VideoSinkSettings {
                full_range,
                matrix_coefficients: matrix,
                colour_primaries: primaries,
                transfer_characteristics: transfer,
                bitrate_mbps: Some(20.0),
                ..support::settings(&output, kind, 0, Some(5))
            };
            let mut sink = open_sink(&settings);
            for n in 0..5 {
                sink.submit(n, &support::frame(n, FrameLayout::Planar16), FrameLayout::Planar16).expect("a frame");
            }

            sink.finish().expect("the file");
        }

        let stream = support::run(
            "ffprobe",
            &["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_range,color_space,color_primaries,color_transfer", "-of", "default=nw=1", &output],
        );
        for tag in expected {
            assert!(stream.contains(tag), "{kind:?}: {tag} is missing in\n{stream}");
        }

        support::delete(&output);
    }
}
