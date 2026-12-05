//! Port of tests/DoubleFish.Core.Tests/FFmpeg/PreciseTimingTests.cs.
//!
//! Picture and sound stay together in a precise export of clips whose frames are not evenly
//! spaced from time 0. The frames lose their time stamps on the way through the remap engine, so
//! the decoder has to deliver an evenly spaced stream; before that was done, each of these clips
//! came out with its picture early against its sound, without any error.
//!
//! All three tests run whole precise-projection exports.

use super::ffmpeg_test_support::{probe_stream_fields, skip_because_ffmpeg_is_missing};
use crate::api::{
    AudioMode, ConversionSettings, EncoderOptions, EncoderSpeed, ExportRequest, LensMaskMode, MediaInfo, ProjectionMode, VideoCodec,
};
use crate::calibration::{calibrated_settings, factory_lens_defaults};
use crate::ffmpeg::{exporter, media_probe};
use crate::lenses::dotnet_random::DotNetRandom;
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};
use crate::CancellationToken;

const EYE_SIZE: i32 = 256;

fn precise_settings(clip: &MediaInfo) -> ConversionSettings {
    ConversionSettings {
        output_eye_size_pixels: EYE_SIZE,
        ..calibrated_settings::create(
            clip,
            &factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), clip.width, clip.height, None, None)
                .unwrap(),
            ProjectionMode::Precise,
        )
        .unwrap()
    }
}

fn probe_seconds(path: &str, stream_selector: &str, field: &str) -> f64 {
    probe_stream_fields(path, stream_selector, field)[field].parse().unwrap()
}

#[track_caller]
fn assert_in_range<T: PartialOrd + std::fmt::Debug>(actual: T, low: T, high: T) {
    assert!(actual >= low && actual <= high, "{actual:?} is not in the range {low:?} to {high:?}");
}

#[test]
fn picture_that_starts_later_than_the_sound_is_held_from_time_zero_so_both_stay_in_step() {
    if skip_because_ffmpeg_is_missing("picture_that_starts_later_than_the_sound_is_held_from_time_zero_so_both_stay_in_step") {
        return;
    }

    let scratch = ScratchFolder::new("PictureThatStartsLaterThanTheSound_IsHeldFromTimeZero_SoBothStayInStep");

    // 2 s of picture at 25 fps that starts 0.52 s (13 frames) after 2.52 s of sound.
    let clip_path = scratch.path_text_of("late picture.mkv");
    ffmpeg_for_geometry_tests::run(&[
        "-itsoffset", "0.52", "-f", "lavfi", "-i", "testsrc2=size=640x320:rate=25:duration=2,format=yuv420p",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.52",
        "-c:v", "libx264", "-preset", "ultrafast", "-g", "25", "-c:a", "aac", "-b:a", "96k", &clip_path,
    ]);
    let clip = media_probe::probe(&clip_path, &CancellationToken::none()).unwrap();
    assert_in_range(probe_seconds(&clip_path, "v:0", "start_time"), 0.5, 0.54);

    let output_path = scratch.path_text_of("out.mp4");
    let encoder = EncoderOptions {
        codec: VideoCodec::H264,
        bit_depth: 8,
        speed: EncoderSpeed::Fast,
        audio: AudioMode::Copy,
        inject_vr180_metadata: false,
        ..EncoderOptions::default()
    };
    let result = exporter::run(
        &ExportRequest::new(&clip_path, &output_path, precise_settings(&clip), encoder),
        None,
        &CancellationToken::none(),
    )
    .unwrap();

    // 13 repeats of the first picture fill the time before it, then the 50 pictures: the video is
    // as long as the sound. Without the filling it was 50 frames, 0.52 s short and early.
    assert_in_range(result.frames_written, 62, 64);
    let video_seconds = probe_seconds(&output_path, "v:0", "duration");
    let audio_seconds = probe_seconds(&output_path, "a:0", "duration");
    assert_in_range(video_seconds - audio_seconds, -0.06, 0.06);
    assert_in_range(probe_seconds(&output_path, "v:0", "start_time"), 0.0, 0.001);
}

/// Mean stored luma (8 bit) of a 32 x 32 block in the middle of the left eye of one frame of an export.
fn centre_luma_of_frame(scratch: &ScratchFolder, video_path: &str, frame_index: i32) -> f64 {
    const BLOCK: i32 = 32;
    let offset = (EYE_SIZE - BLOCK) / 2;
    let raw_path = scratch.path_text_of(&format!("frame-{frame_index}.gray"));
    ffmpeg_for_geometry_tests::run(&[
        "-i", video_path,
        "-vf", &format!("select=eq(n\\,{frame_index}),extractplanes=y,crop={BLOCK}:{BLOCK}:{offset}:{offset}"),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", &raw_path,
    ]);
    let bytes = std::fs::read(raw_path).unwrap();
    bytes.iter().map(|value| f64::from(*value)).sum::<f64>() / bytes.len() as f64
}

#[test]
fn clip_with_a_variable_frame_rate_shows_each_moment_at_its_own_time() {
    if skip_because_ffmpeg_is_missing("clip_with_a_variable_frame_rate_shows_each_moment_at_its_own_time") {
        return;
    }

    let scratch = ScratchFolder::new("ClipWithAVariableFrameRate_ShowsEachMomentAtItsOwnTime");

    // A picture that gets brighter with time (luma 40 + 50 x seconds), recorded for 1 s at 30 fps
    // and then for 2 s at 10 fps: 50 frames in 3 s, an average of about 16.7 fps. The brightness
    // of a frame tells which moment of the clip it shows. In the slow part a picture is up to
    // 0.1 s old (5 luma steps) before the next one replaces it.
    let clip_path = scratch.path_text_of("variable.mp4");
    ffmpeg_for_geometry_tests::run(&[
        "-f", "lavfi", "-i", "color=c=gray:s=640x320:r=30:d=3,format=yuv420p,geq=lum='40+50*T':cb=128:cr=128",
        "-vf", "select='lt(t,1)+not(mod(n,3))'", "-fps_mode", "vfr",
        "-c:v", "libx264", "-preset", "ultrafast", "-qp", "10", "-g", "30", &clip_path,
    ]);
    let clip = media_probe::probe(&clip_path, &CancellationToken::none()).unwrap();
    assert_in_range(clip.frame_rate_fps(), 15.0, 18.5);

    let output_path = scratch.path_text_of("out.mp4");
    let encoder = EncoderOptions {
        codec: VideoCodec::H264,
        bit_depth: 8,
        quality: 10,
        speed: EncoderSpeed::Fast,
        audio: AudioMode::None,
        inject_vr180_metadata: false,
        ..EncoderOptions::default()
    };
    exporter::run(
        &ExportRequest::new(
            &clip_path,
            &output_path,
            ConversionSettings { lens_mask: LensMaskMode::Off, ..precise_settings(&clip) },
            encoder,
        ),
        None,
        &CancellationToken::none(),
    )
    .unwrap();

    // The output is evenly spaced at the average rate, so output frame k is at k / rate seconds
    // and must show the clip at that time. Written frame for frame instead, output frame 15
    // (0.9 s) would show the clip's frame 15 (0.5 s, luma 65) and the picture would run ahead.
    let seconds_per_frame = 1.0 / clip.frame_rate_fps();
    for frame_index in [15, 40] {
        let expected_luma = 40.0 + (50.0 * f64::from(frame_index) * seconds_per_frame);
        let luma = centre_luma_of_frame(&scratch, &output_path, frame_index);
        assert!(
            (luma - expected_luma).abs() < 7.0,
            "Output frame {frame_index} ({:.2} s) has luma {luma:.1}; the clip at that time has {expected_luma:.1}.",
            f64::from(frame_index) * seconds_per_frame
        );
    }
}

#[test]
fn clip_with_undecodable_frames_is_still_as_long_as_its_frame_count_says() {
    if skip_because_ffmpeg_is_missing("clip_with_undecodable_frames_is_still_as_long_as_its_frame_count_says") {
        return;
    }

    let scratch = ScratchFolder::new("ClipWithUndecodableFrames_IsStillAsLongAsItsFrameCountSays");

    // 4 s at 25 fps with a key frame every 10 frames, then a stretch in the middle of the picture
    // data is overwritten with fixed pseudo-random bytes. MP4 keeps its index at the end of the
    // file, so the clip still opens; the decoder loses the frames up to the next key frame.
    let clip_path = scratch.path_text_of("damaged.mp4");
    ffmpeg_for_geometry_tests::run(&[
        "-f", "lavfi", "-i", "testsrc2=size=640x320:rate=25:duration=4,format=yuv420p",
        "-c:v", "libx264", "-preset", "ultrafast", "-g", "10", "-bf", "0", &clip_path,
    ]);
    let mut bytes = std::fs::read(&clip_path).unwrap();
    // `new Random(20261120).NextBytes(noise)`: each byte is the low byte of the generator's next
    // whole number, which is its next fraction times `int.MaxValue`.
    let mut random = DotNetRandom::new(20261120);
    let noise: Vec<u8> = (0..bytes.len() / 12).map(|_| (random.next_double() * f64::from(i32::MAX)).round() as i32 as u8).collect();
    let start = bytes.len() * 4 / 10;
    bytes[start..start + noise.len()].copy_from_slice(&noise);
    std::fs::write(&clip_path, bytes).unwrap();
    let clip = media_probe::probe(&clip_path, &CancellationToken::none()).unwrap();

    let output_path = scratch.path_text_of("out.mp4");
    let encoder = EncoderOptions {
        codec: VideoCodec::H264,
        bit_depth: 8,
        speed: EncoderSpeed::Fast,
        audio: AudioMode::None,
        inject_vr180_metadata: false,
        ..EncoderOptions::default()
    };
    let result = exporter::run(
        &ExportRequest::new(&clip_path, &output_path, precise_settings(&clip), encoder),
        None,
        &CancellationToken::none(),
    )
    .unwrap();

    // Every lost frame is replaced by a repeat of the one before it, so everything after the
    // damage is still at its own time: 100 frames, 4 s.
    assert_in_range(result.frames_written, 99, 100);
    assert_in_range(probe_seconds(&output_path, "v:0", "duration"), 3.95, 4.01);
}
