//! Port of tests/DoubleFish.Core.Tests/FFmpeg/VideoPlaybackTests.cs.
//!
//! The C# tests cancel through a `CancellationTokenSource` with a time limit of 20 seconds; here
//! [`Timeout`] is that source.

use std::sync::mpsc::{RecvTimeoutError, Sender};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::api::{
    CalibrationSource, ConversionSettings, FactoryLensModel, LensMaskMode, MediaInfo, ProjectionMode, Rotation, StabilizationPath,
    TheaterCrop, TrimRange, VideoOutputLayout,
};
use crate::calibration::{calibrated_settings, factory_lens_defaults};
use crate::ffmpeg::tests::ffmpeg_test_support::{self, SyntheticClipFixture};
use crate::ffmpeg::video_playback::VideoPlayback;
use crate::ffmpeg::{ffmpeg_process, media_probe, preview_renderer, Error};
use crate::{CancellationToken, CancellationTokenSource, TimeSpan};

/// `new CancellationTokenSource(TimeSpan.FromSeconds(seconds))`: cancels itself after the time,
/// unless it is dropped before.
struct Timeout {
    source: CancellationTokenSource,
    stop: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Timeout {
    fn after_seconds(seconds: u64) -> Timeout {
        let source = CancellationTokenSource::new();
        let (stop, stopped) = std::sync::mpsc::channel::<()>();
        let cancel = source.clone();
        let thread = std::thread::spawn(move || {
            if stopped.recv_timeout(Duration::from_secs(seconds)) == Err(RecvTimeoutError::Timeout) {
                cancel.cancel();
            }
        });
        Timeout { source, stop: Some(stop), thread: Some(thread) }
    }

    fn token(&self) -> CancellationToken {
        self.source.token()
    }

    fn cancel(&self) {
        self.source.cancel();
    }
}

impl Drop for Timeout {
    fn drop(&mut self) {
        drop(self.stop.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn probe(path: &str) -> MediaInfo {
    media_probe::probe(path, &CancellationToken::none()).unwrap()
}

/// Decodes a PNG with ffmpeg to packed RGB24.
fn decode_png(clips: &SyntheticClipFixture, png: &[u8], token: &CancellationToken) -> Vec<u8> {
    let png_path = clips.new_output_path(".png");
    std::fs::write(&png_path, png).unwrap();
    let arguments: Vec<String> =
        ["-hide_banner", "-loglevel", "error", "-i", &png_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads:v", "1", "pipe:1"]
            .map(str::to_string)
            .to_vec();
    let reference =
        ffmpeg_process::run_and_capture_output(&ffmpeg_test_support::tools().unwrap().ffmpeg_path, &arguments, token).unwrap();
    assert_eq!(0, reference.exit_code);
    reference.standard_output
}

#[test]
fn streaming_preview_matches_paused_preview_and_honors_exclusive_end() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("streaming_preview_matches_paused_preview_and_honors_exclusive_end") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let source = probe(&clips.ten_bit_clip_with_audio_path);
    let lens =
        factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), source.width, source.height, None, None)
            .unwrap();
    let precise = ConversionSettings {
        lens_mask: LensMaskMode::Feathered,
        ..calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap()
    };

    const WIDTH: i32 = 240;
    let at_frame = |index: f64| TimeSpan::from_seconds(index / source.frame_rate_fps());
    let stabilized = ConversionSettings {
        stabilization: Some(
            StabilizationPath::new(
                32,
                &[Rotation::new(2.75, -1.5, 0.2), Rotation::new(4.0, 0.0, 1.3), Rotation::new(-1.5, 0.7, -0.4), Rotation::NONE],
                None,
            )
            .unwrap(),
        ),
        ..precise.clone()
    };
    for settings in
        [None, Some(ConversionSettings { projection: ProjectionMode::Fast, ..precise.clone() }), Some(precise.clone()), Some(stabilized)]
    {
        let trim = TrimRange::new(Some(at_frame(31.25)), Some(at_frame(36.0)));
        let timeout = Timeout::after_seconds(20);
        let token = timeout.token();
        let mut playback = match &settings {
            None => VideoPlayback::open_source(&source, Some(&lens), &trim, WIDTH, &token, None, false),
            Some(settings) => VideoPlayback::open(&source, Some(settings), &trim, WIDTH, &token),
        }
        .unwrap();
        assert_eq!(32, playback.first_frame_index());
        assert_eq!((WIDTH, 120), (playback.width(), playback.height()));
        let mut pixels = vec![0_u8; (WIDTH * playback.height() * 3) as usize];

        for frame in 32..36 {
            if frame == 33 {
                assert!(playback.read_next_frame(&mut []).unwrap());
                continue;
            }

            assert!(playback.read_next_frame(&mut pixels).unwrap());
            // Request a time between two frames so the PNG path's microsecond
            // rounding cannot move a seek to the other side of the frame boundary.
            let seek = at_frame(f64::from(frame) - 0.25);
            let png = match &settings {
                None => preview_renderer::render_source_frame_of_path(&source.path, seek, WIDTH, &token),
                Some(settings) => preview_renderer::render_frame(&source, settings, seek, WIDTH, &token),
            }
            .unwrap();
            if settings.is_none() {
                assert_eq!(
                    png,
                    preview_renderer::render_source_frame_with_lens(&source, seek, WIDTH, Some(&lens), &token, None, false).unwrap()
                );
            }
            let reference = decode_png(clips, &png, &token);
            assert!(reference == pixels, "frame {frame} differs from the paused preview (settings: {})", settings.is_some());
        }

        assert!(!playback.read_next_frame(&mut pixels).unwrap());
    }
}

#[test]
fn eye_match_is_applied_once_to_the_viewers_right_eye_in_paused_and_streaming_previews() {
    use crate::color::eye_match::EyeMatch;

    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("eye_match_in_paused_and_streaming_previews") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let source = probe(&clips.ten_bit_clip_with_audio_path);
    let lens = factory_lens_defaults::create_model(
        factory_lens_defaults::rf_s_39mm_dual_fisheye(), source.width, source.height, None, None,
    ).unwrap();
    let token = CancellationToken::none();
    let correction = EyeMatch::new([0.8, 0.9, 0.75]).unwrap();
    const WIDTH: i32 = 240;
    let range = TrimRange::new(None, Some(TimeSpan::from_seconds(0.03)));
    for (mode, layout) in [
        (ProjectionMode::Fast, None),
        (ProjectionMode::Precise, None),
        // Theater uses Precise internally regardless of the selected VR mode.
        (ProjectionMode::Fast, Some(VideoOutputLayout::StereoTheater)),
        (ProjectionMode::Fast, Some(VideoOutputLayout::MonoTheater)),
    ] {
        let mut settings = calibrated_settings::create(&source, &lens, mode).unwrap();
        let paused = |settings: &ConversionSettings| {
            let frame = preview_renderer::render_preview(
                &source, settings, TimeSpan::ZERO, WIDTH, layout.map(|l| (l, TheaterCrop::Wide)), &token,
            ).unwrap();
            match frame {
                preview_renderer::PreviewFrame::Rgb24 { rows, .. } => rows,
                preview_renderer::PreviewFrame::Png(bytes) => decode_png(clips, &bytes, &token),
            }
        };
        let mut expected = paused(&settings);
        settings.eye_match = Some(correction);
        let actual = paused(&settings);
        if layout != Some(VideoOutputLayout::MonoTheater) {
            correction.apply_stereo_rgb24(&mut expected, WIDTH as usize);
        }
        assert_eq!(expected.len(), actual.len());
        assert!(actual == expected, "{mode:?} {layout:?} preview differs from the matched reference");

        let mut playback = match layout {
            Some(layout) => VideoPlayback::open_theater(&source, &settings, &range, WIDTH, layout, TheaterCrop::Wide, &token),
            None => VideoPlayback::open(&source, Some(&settings), &range, WIDTH, &token),
        }.unwrap();
        let mut pixels = vec![0; actual.len()];
        assert!(playback.read_next_frame(&mut pixels).unwrap());
        assert!(actual == pixels, "{mode:?} {layout:?} playback differs from the paused preview");
    }
}

#[test]
fn r5c_avc_precise_preview_uses_the_emitted_frame_for_picture_and_mask_corrections() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing(
        "r5c_avc_precise_preview_uses_the_emitted_frame_for_picture_and_mask_corrections",
    ) {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let path = clips.new_output_path(".mp4");
    ffmpeg_test_support::run_ffmpeg(&[
        "-hide_banner", "-loglevel", "error", "-f", "lavfi",
        "-i", "testsrc2=size=3840x2160:rate=24", "-frames:v", "4", "-c:v", "libx264", "-preset", "ultrafast",
        "-threads:v", "2", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_range", "tv",
        "-color_primaries", "bt709", "-color_trc", "bt709", &path,
    ]);
    let source = probe(&path);
    let lens = FactoryLensModel {
        is_eos_r5c: true,
        source: CalibrationSource::ClipMetadata,
        ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), source.width, source.height, None, None)
            .unwrap()
    };
    let settings = ConversionSettings {
        lens_mask: LensMaskMode::Feathered,
        stabilization: Some(
            StabilizationPath::new(
                0,
                &[Rotation::NONE, Rotation::new(-3.0, 1.0, 0.0), Rotation::new(4.0, -2.0, 0.0), Rotation::NONE],
                Some(&[Rotation::NONE, Rotation::new(2.0, 0.0, 1.0), Rotation::new(-2.0, 0.0, -1.0), Rotation::NONE]),
            )
            .unwrap(),
        ),
        ..calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap()
    };

    const WIDTH: i32 = 240;
    let at_frame = |frame: f64| TimeSpan::from_seconds(frame / source.frame_rate_fps());
    let timeout = Timeout::after_seconds(20);
    let token = timeout.token();
    let mut playback =
        VideoPlayback::open(&source, Some(&settings), &TrimRange::new(Some(TimeSpan::ZERO), Some(at_frame(3.0))), WIDTH, &token).unwrap();
    assert_eq!(0, playback.first_frame_index());
    let mut pixels = vec![0_u8; (playback.width() * playback.height() * 3) as usize];
    assert!(playback.read_next_frame(&mut pixels).unwrap());
    assert!(playback.read_next_frame(&mut []).unwrap());
    assert!(playback.read_next_frame(&mut pixels).unwrap());
    assert!(!playback.read_next_frame(&mut pixels).unwrap());

    // A seek shortly after frame one must decode frame two and also use frame two's correction.
    let png = preview_renderer::render_frame(&source, &settings, at_frame(1.25), WIDTH, &token).unwrap();
    let decoded = decode_png(clips, &png, &token);
    assert!(pixels == decoded, "the streamed frame two differs from the paused preview");

    // Seek again without an explicit end, so the final read-ahead observes the actual EOF.
    {
        let mut tail =
            VideoPlayback::open(&source, Some(&settings), &TrimRange::new(Some(at_frame(1.75)), None), WIDTH, &token).unwrap();
        assert_eq!(2, tail.first_frame_index());
        assert!(tail.read_next_frame(&mut []).unwrap());
        assert!(tail.read_next_frame(&mut []).unwrap());
        assert!(!tail.read_next_frame(&mut []).unwrap());
        assert!(!tail.read_next_frame(&mut []).unwrap());
    }

    // Advancing the first frame starts read-ahead. Cancelling must also release that read.
    // (`CreateLinkedTokenSource(timeout.Token)` in the C#; a source of its own with the same limit here.)
    let cancelled = Timeout::after_seconds(20);
    let mut interrupted = VideoPlayback::open(&source, Some(&settings), &TrimRange::WHOLE_CLIP, WIDTH, &cancelled.token()).unwrap();
    assert!(interrupted.read_next_frame(&mut []).unwrap());
    cancelled.cancel();
    let outcome = interrupted.read_next_frame(&mut []);
    assert!(matches!(outcome, Err(Error::Cancelled)), "{outcome:?}");
    // `DisposeAsync`, which must come back (twice in the C#; a value is dropped once).
    drop(interrupted);
    assert!(!token.is_cancellation_requested(), "the session did not end within the time limit");
}

#[test]
fn theater_playback_matches_paused_frame_and_keeps_circular_crop_separate() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("theater_playback_matches_paused_frame_and_keeps_circular_crop_separate")
    {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let source = probe(&clips.ten_bit_clip_with_audio_path);
    let lens =
        factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), source.width, source.height, None, None)
            .unwrap();
    let settings = calibrated_settings::create(&source, &lens, ProjectionMode::Fast).unwrap();
    const LAYOUT: VideoOutputLayout = VideoOutputLayout::StereoTheater;
    const WIDTH: i32 = 256;
    let timeout = Timeout::after_seconds(20);
    let token = timeout.token();

    let circular =
        preview_renderer::render_theater_frame(&source, &settings, TimeSpan::ZERO, WIDTH, LAYOUT, TheaterCrop::Uncropped, &token).unwrap();
    let tall = preview_renderer::render_theater_frame(&source, &settings, TimeSpan::ZERO, WIDTH, LAYOUT, TheaterCrop::Tall, &token).unwrap();
    assert_eq!((WIDTH, 144), ffmpeg_test_support::read_png_size(&circular));
    assert_eq!((WIDTH, 144), ffmpeg_test_support::read_png_size(&tall));
    assert!(circular != tall);

    let mut playback =
        VideoPlayback::open_theater(&source, &settings, &TrimRange::WHOLE_CLIP, WIDTH, LAYOUT, TheaterCrop::Uncropped, &token).unwrap();
    assert_eq!((WIDTH, 144), (playback.width(), playback.height()));
    let mut pixels = vec![0_u8; (playback.width() * playback.height() * 3) as usize];
    assert!(playback.read_next_frame(&mut pixels).unwrap());

    let reference = decode_png(clips, &circular, &token);
    assert!(reference == pixels, "the streamed Theater frame differs from the paused one");
}

#[test]
fn cancellation_ends_decoder_before_playback_range_finishes() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("cancellation_ends_decoder_before_playback_range_finishes") {
        return;
    }
    let clips = SyntheticClipFixture::shared();
    let source = probe(&clips.silent_clip_path);
    let cancellation = Timeout::after_seconds(20);
    let mut playback = VideoPlayback::open(&source, None, &TrimRange::WHOLE_CLIP, source.width, &cancellation.token()).unwrap();
    assert!(playback.read_next_frame(&mut []).unwrap());
    cancellation.cancel();
    let outcome = playback.read_next_frame(&mut []);
    assert!(matches!(outcome, Err(Error::Cancelled)), "{outcome:?}");
}

#[test]
fn conventional_precise_export_applies_adjustment_to_the_correct_source_frame() {
    use crate::api::{AudioMode, EncoderOptions, EncoderSpeed, ExportRequest, VideoCodec};
    use crate::ffmpeg::exporter;

    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("conventional_precise_export_applies_adjustment_to_the_correct_source_frame") {
        return;
    }

    let clips = SyntheticClipFixture::shared();
    let source = probe(&clips.silent_clip_path);
    let lens =
        factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), source.width, source.height, None, None)
            .unwrap();
    let settings = ConversionSettings {
        trim: TrimRange::new(Some(TimeSpan::from_seconds(0.8)), Some(TimeSpan::from_seconds(0.96))),
        output_eye_size_pixels: 256,
        ..calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap()
    };
    let export_frame_hashes = |conversion: ConversionSettings| -> Vec<String> {
        let output_path = clips.new_output_path(".mp4");
        exporter::run(
            &ExportRequest::new(
                source.path.clone(),
                output_path.clone(),
                conversion,
                EncoderOptions {
                    codec: VideoCodec::H264,
                    speed: EncoderSpeed::Fast,
                    bit_depth: 8,
                    quality: 0,
                    audio: AudioMode::None,
                    inject_vr180_metadata: false,
                    ..EncoderOptions::default()
                },
            ),
            None,
            &CancellationToken::none(),
        )
        .unwrap();
        let hashes = clips.new_output_path(".md5");
        ffmpeg_test_support::run_ffmpeg(&[
            "-hide_banner", "-loglevel", "error", "-i", &output_path, "-map", "0:v:0", "-f", "framemd5", &hashes,
        ]);
        std::fs::read_to_string(hashes)
            .unwrap()
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| line.split(',').next_back().unwrap().trim().to_string())
            .collect()
    };

    let baseline = export_frame_hashes(settings.clone());
    let corrected = export_frame_hashes(ConversionSettings {
        stabilization: Some(
            StabilizationPath::new(20, &[Rotation::NONE, Rotation::new(5.0, 2.0, 0.1), Rotation::NONE, Rotation::NONE], None).unwrap(),
        ),
        ..settings
    });
    assert_eq!(4, baseline.len());
    assert_eq!(4, corrected.len());
    assert_eq!(
        vec![true, false, true, true],
        baseline.iter().zip(&corrected).map(|(before, after)| before == after).collect::<Vec<bool>>()
    );
}
