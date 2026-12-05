//! Port of tests/DoubleFish.Core.Tests/FFmpeg/TimecodeEndToEndTests.cs.
//!
//! The timecode of real exports, read back with ffprobe.
//!
//! The source clips are flat grey pictures whose brightness is the frame number (`marker_clip`),
//! with a start timecode chosen so that a short trim crosses a drop-frame minute. A test can
//! therefore read which source frame an export really starts on from the first output picture,
//! work out by hand which timecode that frame has, and compare it with what the file says. That
//! checks the whole chain: which frame each projection mode starts on, the counting, and the
//! writing.
//!
//! Every helper below takes the projection mode, so a precise row is one more entry in the list
//! of a test's rows.

use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};

use crate::api::{
    AudioMode, CalibrationSource, ConversionSettings, EncoderOptions, EncoderSpeed, ExportRequest, ExportResult, FactoryLensModel,
    LensMaskMode, MediaInfo, ProjectionMode, Rational, Timecode, TrimRange, VideoCodec, VideoOutputLayout,
};
use crate::calibration::{calibrated_settings, factory_lens_defaults};
use crate::ffmpeg::tests::ffmpeg_test_support::{probe_stream_fields, skip_because_ffmpeg_is_missing, tools};
use crate::ffmpeg::{export_start_timecode, exporter, ffmpeg_argument_format, media_probe};
use crate::lenses::dotnet_random::DotNetRandom;
use crate::metadata::{dpx_wave_audio, vr180_metadata_reader};
use crate::support::test_support::{ffmpeg_for_geometry_tests, ScratchFolder};
use crate::{CancellationToken, TimeSpan};

const EYE_SIZE: i32 = 256;

/// A clip whose frame n has the luma `30 + 4 x (n mod 48)` everywhere.
mod marker_clip {
    use super::*;

    const FIRST_LUMA: i32 = 30;
    const LUMA_STEP_PER_FRAME: i32 = 4;
    const FRAMES_BEFORE_THE_MARKER_REPEATS: i32 = 48;

    /// Writes the clip with FFmpeg. `extra_arguments` go before the output file (timecode,
    /// container options).
    pub(super) fn create(path: &str, frame_rate: &str, seconds: f64, with_sound: bool, extra_arguments: &[&str]) {
        let length = format!("{seconds}");
        let picture = format!(
            "color=c=gray:s=640x320:r={frame_rate}:d={length},format=yuv420p,\
             geq=lum='{FIRST_LUMA}+{LUMA_STEP_PER_FRAME}*mod(N,{FRAMES_BEFORE_THE_MARKER_REPEATS})':cb=128:cr=128"
        );
        let sound = format!("sine=frequency=440:sample_rate=48000:duration={length}");
        let mut arguments: Vec<&str> = vec!["-f", "lavfi", "-i", &picture];
        if with_sound {
            arguments.extend(["-f", "lavfi", "-i", &sound, "-c:a", "aac", "-b:a", "96k"]);
        }

        arguments.extend(["-c:v", "libx264", "-preset", "ultrafast", "-qp", "4", "-g", "12", "-bf", "2"]);
        arguments.extend(extra_arguments);
        arguments.push(path);
        ffmpeg_for_geometry_tests::run(&arguments);
    }

    /// The source frame number shown by frame `frame_index` of a video, read from the luma at
    /// `x`, `y` (a 32 x 32 block).
    pub(super) fn read_frame_number(
        scratch: &ScratchFolder,
        video_path: &str,
        frame_index: i32,
        x: i32,
        y: i32,
        seek: Option<&str>,
    ) -> i32 {
        const BLOCK: i32 = 32;
        // Stands in for the eight characters of a GUID in the C#.
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let raw_path = scratch.path_text_of(&format!("marker-{:08x}.gray", COUNTER.fetch_add(1, Ordering::Relaxed)));
        let graph =
            format!("[0:v]select=eq(n\\,{frame_index}),extractplanes=y,crop={BLOCK}:{BLOCK}:{x}:{y},format=gray[marker]");
        let mut arguments: Vec<&str> = vec!["-noautorotate"];
        if let Some(seek) = seek {
            arguments.extend(["-ss", seek]);
        }

        arguments.extend([
            "-i", video_path, "-filter_complex", &graph, "-map", "[marker]", "-frames:v", "1", "-f", "rawvideo", &raw_path,
        ]);
        ffmpeg_for_geometry_tests::run(&arguments);

        let bytes = std::fs::read(&raw_path).unwrap();
        let luma = bytes.iter().map(|value| f64::from(*value)).sum::<f64>() / bytes.len() as f64;
        let frame_number = (luma - f64::from(FIRST_LUMA)) / f64::from(LUMA_STEP_PER_FRAME);
        let rounded = frame_number.round_ties_even() as i32;
        assert!(
            (frame_number - f64::from(rounded)).abs() < 0.35 && rounded >= 0,
            "Luma {luma:.1} of frame {frame_index} of '{}' is not the marker of a frame.",
            crate::support::dotnet_path::get_file_name(video_path)
        );
        rounded
    }
}

/// The source frame an export's output frame shows: the marker in the middle of the left eye.
fn source_frame_shown(scratch: &ScratchFolder, export_path: &str, output_frame_index: i32) -> i32 {
    marker_clip::read_frame_number(scratch, export_path, output_frame_index, (EYE_SIZE - 32) / 2, (EYE_SIZE - 32) / 2, None)
}

fn settings(clip: &MediaInfo, projection: ProjectionMode, trim: TrimRange) -> ConversionSettings {
    let model =
        factory_lens_defaults::create_model(factory_lens_defaults::rf_s_39mm_dual_fisheye(), clip.width, clip.height, None, None)
            .unwrap();
    ConversionSettings {
        output_eye_size_pixels: EYE_SIZE,
        lens_mask: LensMaskMode::Off,
        trim,
        ..calibrated_settings::create(clip, &model, projection).unwrap()
    }
}

fn encoder(container: &str, audio: AudioMode, inject_metadata: bool) -> EncoderOptions {
    if container == ".mov" {
        EncoderOptions {
            codec: VideoCodec::ProRes422HQ,
            bit_depth: 10,
            audio,
            inject_vr180_metadata: inject_metadata,
            ..EncoderOptions::default()
        }
    } else {
        EncoderOptions {
            codec: VideoCodec::H264,
            bit_depth: 8,
            quality: 10,
            speed: EncoderSpeed::Fast,
            audio,
            inject_vr180_metadata: inject_metadata,
            ..EncoderOptions::default()
        }
    }
}

fn probe(path: &str) -> MediaInfo {
    media_probe::probe(path, &CancellationToken::none()).unwrap()
}

fn export(clip_path: &str, output_path: &str, settings: ConversionSettings, encoder: EncoderOptions) -> ExportResult {
    exporter::run(&ExportRequest::new(clip_path, output_path, settings, encoder), None, &CancellationToken::none()).unwrap()
}

fn start_timecode_text(clip: &MediaInfo) -> Option<String> {
    clip.start_timecode.map(|timecode| timecode.to_string())
}

/// What ffprobe reports about timecode in a file: on the video stream, on a timecode track, on the file.
#[derive(Debug, PartialEq, Eq)]
struct TimecodeReport {
    video_stream_tag: Option<String>,
    timecode_track_tag: Option<String>,
    file_tag: Option<String>,
    timecode_track_count: usize,
}

impl TimecodeReport {
    const NONE: TimecodeReport =
        TimecodeReport { video_stream_tag: None, timecode_track_tag: None, file_tag: None, timecode_track_count: 0 };
}

fn read_timecodes(path: &str) -> TimecodeReport {
    let tag = |selector: &str| probe_stream_fields(path, selector, "codec_tag_string:stream_tags=timecode").remove("TAG:timecode");

    let json = run_ffprobe(&["-v", "error", "-of", "json", "-show_format", "-show_streams", path]);
    let document: serde_json::Value = serde_json::from_str(&json).unwrap();
    let mut file_tag = None;
    if let Some(tags) = document["format"].get("tags").and_then(serde_json::Value::as_object) {
        for (name, value) in tags {
            if name.eq_ignore_ascii_case("timecode") {
                file_tag = value.as_str().map(str::to_string);
            }
        }
    }

    let track_count = document["streams"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|stream| stream.get("codec_tag_string").and_then(serde_json::Value::as_str) == Some("tmcd"))
        .count();

    TimecodeReport {
        video_stream_tag: tag("v:0"),
        timecode_track_tag: if track_count > 0 { tag("d:0") } else { None },
        file_tag,
        timecode_track_count: track_count,
    }
}

fn run_ffprobe(arguments: &[&str]) -> String {
    let mut command = Command::new(&tools().unwrap().ffprobe_path);
    command.args(arguments).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // `ProcessStartInfo.CreateNoWindow`.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }

    let output = command.output().expect("ffprobe could not be started");
    assert!(output.status.success(), "ffprobe failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// Decodes the whole file and fails on the first error FFmpeg reports.
fn assert_decodes_cleanly(path: &str) {
    let errors = ffmpeg_for_geometry_tests::run(&["-v", "error", "-xerror", "-i", path, "-f", "null", "-"]);
    assert_eq!("", errors.trim());
}

fn frame_time(frame_index: i32, rate_numerator: i32, rate_denominator: i32) -> TimeSpan {
    TimeSpan::from_seconds(f64::from(frame_index) * f64::from(rate_denominator) / f64::from(rate_numerator))
}

// ---- probing ------------------------------------------------------------------

#[test]
fn probe_reads_the_start_timecode_wherever_the_container_keeps_it() {
    if skip_because_ffmpeg_is_missing("probe_reads_the_start_timecode_wherever_the_container_keeps_it") {
        return;
    }

    for (container, timecode, frame_rate) in [
        (".mp4", "00:00:58;20", "30000/1001"), // video stream tag and timecode track
        (".mov", "00:00:58;20", "30000/1001"),
        (".mkv", "00:00:58;20", "30000/1001"), // only a file tag, spelt TIMECODE
        (".mp4", "10:00:00:00", "25"),
        (".mp4", "23:59:59;58", "60000/1001"),
    ] {
        let scratch = ScratchFolder::new(&format!(
            "Probe_ReadsTheStartTimecode_WhereverTheContainerKeepsIt{}{}",
            container.trim_start_matches('.'),
            frame_rate.replace('/', "_")
        ));
        let clip_path = scratch.path_text_of(&format!("clip{container}"));
        marker_clip::create(&clip_path, frame_rate, 0.5, false, &["-timecode", timecode]);

        let clip = probe(&clip_path);

        assert_eq!(Some(timecode.to_string()), start_timecode_text(&clip), "{container} {frame_rate}");
        assert!(clip.start_timecode.unwrap().can_count_at(clip.frame_rate));
    }
}

#[test]
fn probe_of_a_clip_without_timecode_reports_none() {
    if skip_because_ffmpeg_is_missing("probe_of_a_clip_without_timecode_reports_none") {
        return;
    }

    let scratch = ScratchFolder::new("Probe_OfAClipWithoutTimecode_ReportsNone");
    let clip_path = scratch.path_text_of("clip.mp4");
    marker_clip::create(&clip_path, "25", 0.5, true, &[]);

    let clip = probe(&clip_path);

    assert_eq!(None, clip.start_timecode);
    assert_eq!(TimeSpan::ZERO, clip.video_start_time);
    assert!(clip.video_time_base.is_valid());
}

// ---- the first-frame rule of the fast export against FFmpeg itself ----------------

#[test]
fn fast_first_frame_rule_names_the_frame_ffmpeg_really_starts_on() {
    if skip_because_ffmpeg_is_missing("fast_first_frame_rule_names_the_frame_ffmpeg_really_starts_on") {
        return;
    }

    for (frame_rate, container) in [
        ("24000/1001", ".mp4"),
        ("30000/1001", ".mp4"),
        ("60000/1001", ".mp4"),
        ("25", ".mp4"),
        ("30000/1001", ".mov"),
        ("30000/1001", ".mkv"), // millisecond time stamps
        ("24000/1001", ".mkv"),
    ] {
        let scratch = ScratchFolder::new(&format!(
            "FastFirstFrameRule_NamesTheFrameFFmpegReallyStartsOn{}{}",
            frame_rate.replace('/', "_"),
            container.trim_start_matches('.')
        ));
        let clip_path = scratch.path_text_of(&format!("clip{container}"));
        marker_clip::create(&clip_path, frame_rate, 0.75, true, &[]);
        let clip = probe(&clip_path);
        let seconds_per_frame = 1.0 / clip.frame_rate_fps();

        // Trim starts on frames, just before and after them (by 0.2 and 0.7 microseconds-per-tick
        // amounts that land on both sides of FFmpeg's rounding), and in between.
        let mut trim_starts_seconds: Vec<f64> = vec![0.01, 0.1, 0.2, 0.3003, 0.4, 0.5005];
        for frame in [1, 5, 12] {
            let on_frame = f64::from(frame) * seconds_per_frame;
            trim_starts_seconds.extend([
                on_frame,
                on_frame - 0.000030,
                on_frame + 0.000008,
                on_frame + 0.000012,
                on_frame + 0.000030,
                on_frame + 0.0006,
            ]);
        }

        for trim_start_seconds in trim_starts_seconds {
            let trim = TrimRange::new(Some(TimeSpan::from_seconds(trim_start_seconds)), None);
            let seek = ffmpeg_argument_format::seconds(trim.r#in.unwrap());

            let predicted = export_start_timecode::get_fast_first_frame_index(&clip, &trim);
            let actual = marker_clip::read_frame_number(&scratch, &clip_path, 0, 100, 100, Some(&seek));

            assert!(
                predicted == i64::from(actual),
                "-ss {seek} at {frame_rate} in {container}: FFmpeg starts on frame {actual}, the rule says {predicted}."
            );
        }
    }
}

// ---- exports --------------------------------------------------------------------

/// 29.97 fps, 2 s, starting at 00:00:58;20 (the default `timecode` of the C#). By hand: frame 9
/// is 00:00:58;29, frame 10 is 00:00:59;00, frame 39 is 00:00:59;29, and frame 40 is 00:01:00;02
/// because minute 1 has no ;00 and ;01.
fn create_drop_frame_clip(scratch: &ScratchFolder, with_sound: bool, timecode: &str) -> MediaInfo {
    let clip_path = scratch.path_text_of("source.mp4");
    marker_clip::create(&clip_path, "30000/1001", 2.0, with_sound, &["-timecode", timecode]);
    probe(&clip_path)
}

const DROP_FRAME_START: &str = "00:00:58;20";

/// Both projection modes (the rows `Fast` and `Precise` of the C# theories).
fn projection_modes() -> Vec<ProjectionMode> {
    let mut modes = vec![ProjectionMode::Fast];
    modes.push(ProjectionMode::Precise);
    modes
}

/// `ModesSoundAndContainers` of the C#.
fn modes_sound_and_containers() -> Vec<(ProjectionMode, AudioMode, &'static str)> {
    let mut rows = Vec::new();
    for projection in projection_modes() {
        rows.push((projection, AudioMode::Copy, ".mp4"));
        rows.push((projection, AudioMode::None, ".mp4"));
        rows.push((projection, AudioMode::Aac, ".mov"));
        rows.push((projection, AudioMode::None, ".mov"));
    }

    rows
}

#[test]
fn trim_across_a_drop_frame_minute_writes_the_timecode_of_the_first_frame_and_the_vr180_marking_survives() {
    if skip_because_ffmpeg_is_missing(
        "trim_across_a_drop_frame_minute_writes_the_timecode_of_the_first_frame_and_the_vr180_marking_survives",
    ) {
        return;
    }

    for (projection, audio, container) in modes_sound_and_containers() {
        let scratch = ScratchFolder::new(&format!(
            "TrimAcrossADropFrameMinute_WritesTheTimecodeOfTheFirstFrame_AndTheVr180MarkingSurvives{projection:?}{audio:?}{}",
            container.trim_start_matches('.')
        ));
        let clip = create_drop_frame_clip(&scratch, true, DROP_FRAME_START);
        let trim = TrimRange::new(Some(frame_time(40, 30000, 1001)), Some(frame_time(44, 30000, 1001)));
        let output_path = scratch.path_text_of(&format!("out{container}"));

        let result = export(&clip.path, &output_path, settings(&clip, projection, trim), encoder(container, audio, true));

        assert_eq!(4, result.frames_written, "{projection:?} {audio:?} {container}");
        assert_eq!(40, source_frame_shown(&scratch, &output_path, 0));
        let timecodes = read_timecodes(&output_path);
        assert_eq!(Some("00:01:00;02"), timecodes.timecode_track_tag.as_deref());
        assert_eq!(Some("00:01:00;02"), timecodes.video_stream_tag.as_deref());
        assert_eq!(1, timecodes.timecode_track_count);
        assert_timecode_samples(&output_path, 1800, 1001, 4);

        // The extra track must not disturb the VR180 marking, the sound, or decoding.
        assert!(result.vr180_metadata_written);
        assert!(vr180_metadata_reader::read(Path::new(&output_path)).unwrap().is_vr180_side_by_side());
        let video_side_data = run_ffprobe(&[
            "-v", "error", "-select_streams", "v:0", "-show_entries", "stream_side_data=side_data_type", "-of", "csv=p=0",
            &output_path,
        ]);
        assert!(video_side_data.contains("Stereo 3D"));
        assert!(video_side_data.contains("Spherical Mapping"));
        let has_sound = probe_stream_fields(&output_path, "a:0", "codec_name").contains_key("codec_name");
        assert_eq!(audio != AudioMode::None, has_sound);
        assert_decodes_cleanly(&output_path);

        // What we wrote reads back through our own probe.
        assert_eq!(Some("00:01:00;02".to_string()), start_timecode_text(&probe(&output_path)));
    }
}

fn assert_timecode_samples(path: &str, first_count: i32, frame_step: i32, frame_count: usize) {
    let json = run_ffprobe(&[
        "-v", "error", "-select_streams", "d:0", "-show_packets", "-show_entries", "packet=pts,duration,pos,size", "-of", "json",
        path,
    ]);
    let document: serde_json::Value = serde_json::from_str(&json).unwrap();
    let samples = document["packets"].as_array().unwrap();
    assert_eq!(frame_count, samples.len());
    let file = std::fs::read(path).unwrap();
    for (index, sample) in samples.iter().enumerate() {
        assert_eq!(Some(index as i64 * i64::from(frame_step)), sample["pts"].as_i64());
        assert_eq!(Some(i64::from(frame_step)), sample["duration"].as_i64());
        assert_eq!(Some("4"), sample["size"].as_str());
        let position: usize = sample["pos"].as_str().unwrap().parse().unwrap();
        let counter = i32::from_be_bytes(file[position..position + 4].try_into().unwrap());
        assert_eq!(first_count + index as i32, counter);
    }
}

#[test]
fn trim_caps_audio_presentation_and_preserves_packets_and_picture() {
    if skip_because_ffmpeg_is_missing("trim_caps_audio_presentation_and_preserves_packets_and_picture") {
        return;
    }

    let mut rows = vec![
        (ProjectionMode::Fast, AudioMode::Copy, ".mp4", "0", "1.6"),
        (ProjectionMode::Fast, AudioMode::Copy, ".mp4", "0", "0.48"),
        (ProjectionMode::Fast, AudioMode::Copy, ".mp4", "0.3", "1.6"),
    ];
    rows.extend([
        (ProjectionMode::Precise, AudioMode::Copy, ".mp4", "0", "1.6"),
        (ProjectionMode::Precise, AudioMode::Aac, ".mov", "0", "1.6"),
    ]);
    for (projection, audio, container, audio_delay, audio_length) in rows {
        let scratch = ScratchFolder::new(&format!(
            "TrimCapsAudioPresentationAndPreservesPacketsAndPicture{projection:?}{audio:?}{audio_delay}{audio_length}"
        ));
        let source_path = scratch.path_text_of("source.mp4");
        ffmpeg_for_geometry_tests::run(&[
            "-f", "lavfi", "-i", "testsrc2=s=640x320:r=30000/1001:d=1.6",
            "-itsoffset", audio_delay, "-f", "lavfi", "-i", &format!("sine=frequency=440:sample_rate=48000:duration={audio_length}"),
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-timecode", "00:48:50;01", &source_path,
        ]);

        let clip = probe(&source_path);
        let trim = TrimRange::new(None, Some(frame_time(32, 30000, 1001)));
        let output_path = scratch.path_text_of(&format!("trimmed{container}"));
        let result = export(&clip.path, &output_path, settings(&clip, projection, trim), encoder(container, audio, true));

        assert_eq!(32, result.frames_written, "{audio_delay} {audio_length}");
        assert_timecode_samples(&output_path, 87813, 1001, 32);
        let duration = run_ffprobe(&["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", &output_path]);
        assert_eq!("1.067733", duration.trim());

        let output_audio = probe_stream_fields(&output_path, "a:0", "codec_name,start_pts,duration_ts");
        assert_eq!("aac", output_audio["codec_name"]);
        let source_audio = probe_stream_fields(&source_path, "a:0", "start_pts");
        assert_eq!(source_audio["start_pts"], output_audio["start_pts"]);
        let mut expected_audio_duration = if audio_length == "0.48" { 23040 } else { 51250 };
        if audio_delay != "0" {
            // FFmpeg versions use different AAC priming delays. Keep the
            // actual start and compare the endpoint in audio sample ticks.
            let audio_start: i32 = source_audio["start_pts"].parse().unwrap();
            const PICTURE_END_IN_AUDIO_SAMPLES: i32 = (32 * 1001 * 48000_i64 / 30000) as i32;
            expected_audio_duration = PICTURE_END_IN_AUDIO_SAMPLES - audio_start;
        }

        assert_eq!(expected_audio_duration, output_audio["duration_ts"].parse::<i32>().unwrap(), "{audio_delay} {audio_length}");

        if audio == AudioMode::Copy {
            let output_packets = read_audio_packet_hashes(&output_path);
            assert!(!output_packets.is_empty());
            let source_packets = read_audio_packet_hashes(&source_path);
            assert_eq!(source_packets.iter().take(output_packets.len()).collect::<Vec<_>>(), output_packets.iter().collect::<Vec<_>>());
        }

        assert_decodes_cleanly(&output_path);
    }
}

fn read_audio_packet_hashes(path: &str) -> Vec<String> {
    let json = run_ffprobe(&[
        "-v", "error", "-select_streams", "a:0", "-show_packets", "-show_data_hash", "sha256", "-show_entries", "packet=data_hash",
        "-of", "json", path,
    ]);
    let document: serde_json::Value = serde_json::from_str(&json).unwrap();
    document["packets"].as_array().unwrap().iter().map(|packet| packet["data_hash"].as_str().unwrap().to_string()).collect()
}

#[test]
fn dpx_r5c_raw_pcm24_wave_keeps_the_first_sample_when_limiting_the_tail() {
    if skip_because_ffmpeg_is_missing("dpx_r5c_raw_pcm24_wave_keeps_the_first_sample_when_limiting_the_tail") {
        return;
    }

    let scratch = ScratchFolder::new("r5c-pcm24-dpx-window");
    const SAMPLES: usize = 1800;
    const BYTES_PER_SAMPLE: usize = 3;
    const EXPECTED_SAMPLES: usize = 1602;
    // The C# fills the samples with `new Random(21).NextBytes`. Which bytes they are does not
    // matter: the expected payload is the start of the same bytes.
    let mut state = 21_u32;
    let source_pcm: Vec<u8> = (0..SAMPLES * BYTES_PER_SAMPLE)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect();
    let raw_path = scratch.path_text_of("source.s24le");
    let wave_path = scratch.path_text_of("track.wav");
    std::fs::write(&raw_path, &source_pcm).unwrap();
    ffmpeg_for_geometry_tests::run(&["-f", "s24le", "-ar", "48000", "-ac", "1", "-i", &raw_path, "-c:a", "pcm_s24le", &wave_path]);

    dpx_wave_audio::limit_sequence_duration(scratch.folder_path(), Rational::new(60000, 1001), 2, &CancellationToken::none(), Some(687))
        .unwrap();

    let wave = std::fs::read(&wave_path).unwrap();
    assert_eq!(wave.len() as u32 - 8, u32::from_le_bytes(wave[4..8].try_into().unwrap()));
    assert_eq!(&source_pcm[..EXPECTED_SAMPLES * BYTES_PER_SAMPLE], read_final_wave_payload(&wave));
    assert_decodes_cleanly(&wave_path);
}

fn read_final_wave_payload(wave: &[u8]) -> &[u8] {
    let mut offset = 12;
    while offset + 8 <= wave.len() {
        let length = i32::from_le_bytes(wave[offset + 4..offset + 8].try_into().unwrap()) as usize;
        let end = offset + 8 + length + (length & 1);
        if &wave[offset..offset + 4] == b"data" {
            assert_eq!(wave.len(), end);
            if length & 1 != 0 {
                assert_eq!(0, wave[wave.len() - 1]);
            }

            return &wave[offset + 8..offset + 8 + length];
        }

        offset = end;
    }

    panic!("Missing final WAVE data chunk.");
}

#[test]
fn trim_starts_on_and_between_frames_the_timecode_names_the_picture_that_comes_first() {
    if skip_because_ffmpeg_is_missing("trim_starts_on_and_between_frames_the_timecode_names_the_picture_that_comes_first") {
        return;
    }

    let mut rows = Vec::new();
    for projection in projection_modes() {
        rows.extend([
            (projection, None, 0, "00:00:58;20"),        // untrimmed: the source's own
            (projection, Some(0.3), 9, "00:00:58;29"),   // 0.3 s lies between frames 8 and 9
            (projection, Some(1.3), 39, "00:00:59;29"),  // the last frame before the minute
            (projection, Some(1.32), 40, "00:01:00;02"), // between 39 and 40
        ]);
    }

    for (projection, trim_in_seconds, expected_first_frame, expected_timecode) in rows {
        let scratch = ScratchFolder::new(&format!(
            "TrimStartsOnAndBetweenFrames_TheTimecodeNamesThePictureThatComesFirst{projection:?}{expected_first_frame}"
        ));
        let clip = create_drop_frame_clip(&scratch, true, DROP_FRAME_START);
        let trim_in: Option<TimeSpan> = trim_in_seconds.map(TimeSpan::from_seconds);
        let trim = TrimRange::new(trim_in, Some(trim_in.unwrap_or(TimeSpan::ZERO) + TimeSpan::from_seconds(0.2)));
        let output_path = scratch.path_text_of("out.mp4");

        export(&clip.path, &output_path, settings(&clip, projection, trim), encoder(".mp4", AudioMode::Copy, false));

        assert_eq!(expected_first_frame, source_frame_shown(&scratch, &output_path, 0));
        assert_eq!(Some(expected_timecode), read_timecodes(&output_path).timecode_track_tag.as_deref());
    }
}

#[test]
fn at_5994_ten_frames_in_crosses_the_minute_by_the_drop_frame_rule() {
    if skip_because_ffmpeg_is_missing("at_5994_ten_frames_in_crosses_the_minute_by_the_drop_frame_rule") {
        return;
    }

    let mut rows = Vec::new();
    for projection in projection_modes() {
        rows.extend([
            (projection, "00:00:59;50", "00:01:00;04"), // 59.94 fps: four labels skipped
            (projection, "00:09:59;50", "00:10:00;00"), // but none in a minute divisible by ten
            (projection, "23:59:59;50", "00:00:00;00"), // and midnight wraps
        ]);
    }

    for (projection, source_timecode, expected_timecode) in rows {
        let scratch = ScratchFolder::new(&format!(
            "At5994_TenFramesIn_CrossesTheMinuteByTheDropFrameRule{projection:?}{}",
            source_timecode[..5].replace(':', "")
        ));
        let clip_path = scratch.path_text_of("source.mp4");
        marker_clip::create(&clip_path, "60000/1001", 0.5, true, &["-timecode", source_timecode]);
        let clip = probe(&clip_path);
        let trim = TrimRange::new(Some(frame_time(10, 60000, 1001)), Some(frame_time(14, 60000, 1001)));
        let output_path = scratch.path_text_of("out.mp4");

        export(&clip_path, &output_path, settings(&clip, projection, trim), encoder(".mp4", AudioMode::Copy, true));

        assert_eq!(10, source_frame_shown(&scratch, &output_path, 0));
        assert_eq!(Some(expected_timecode), read_timecodes(&output_path).timecode_track_tag.as_deref());
    }
}

#[test]
fn a_non_drop_source_at_2997_stays_non_drop() {
    if skip_because_ffmpeg_is_missing("a_non_drop_source_at_2997_stays_non_drop") {
        return;
    }

    for projection in projection_modes() {
        let scratch = ScratchFolder::new(&format!("ANonDropSourceAt2997_StaysNonDrop{projection:?}"));
        let clip = create_drop_frame_clip(&scratch, true, "00:00:59:20");
        let trim = TrimRange::new(Some(frame_time(30, 30000, 1001)), Some(frame_time(33, 30000, 1001)));
        let output_path = scratch.path_text_of("out.mp4");

        export(&clip.path, &output_path, settings(&clip, projection, trim), encoder(".mp4", AudioMode::None, true));

        // 30 frames after 00:00:59:20, counting all 30 labels of every second: no labels are skipped.
        assert_eq!(30, source_frame_shown(&scratch, &output_path, 0));
        assert_eq!(Some("00:01:00:20"), read_timecodes(&output_path).timecode_track_tag.as_deref());
    }
}

#[test]
fn a_source_without_timecode_gives_an_output_without() {
    if skip_because_ffmpeg_is_missing("a_source_without_timecode_gives_an_output_without") {
        return;
    }

    let mut rows = Vec::new();
    for projection in projection_modes() {
        rows.extend([(projection, true, ".mp4"), (projection, false, ".mov")]);
    }

    for (projection, with_sound, container) in rows {
        let scratch = ScratchFolder::new(&format!(
            "ASourceWithoutTimecode_GivesAnOutputWithout{projection:?}{}",
            container.trim_start_matches('.')
        ));
        let clip_path = scratch.path_text_of("source.mp4");
        marker_clip::create(&clip_path, "30000/1001", 1.0, with_sound, &[]);
        let clip = probe(&clip_path);
        let output_path = scratch.path_text_of(&format!("out{container}"));
        let trim = TrimRange::new(Some(TimeSpan::from_seconds(0.2)), Some(TimeSpan::from_seconds(0.4)));
        let audio = if !with_sound {
            AudioMode::None
        } else if container == ".mov" {
            AudioMode::Aac
        } else {
            AudioMode::Copy
        };

        export(&clip_path, &output_path, settings(&clip, projection, trim), encoder(container, audio, true));

        assert_eq!(TimecodeReport::NONE, read_timecodes(&output_path));
        assert!(vr180_metadata_reader::read(Path::new(&output_path)).unwrap().is_vr180_side_by_side());
    }
}

#[test]
fn a_source_timecode_that_cannot_be_counted_is_not_copied_by_ffmpeg_behind_our_back() {
    if skip_because_ffmpeg_is_missing("a_source_timecode_that_cannot_be_counted_is_not_copied_by_ffmpeg_behind_our_back") {
        return;
    }

    for projection in projection_modes() {
        let scratch =
            ScratchFolder::new(&format!("ASourceTimecodeThatCannotBeCounted_IsNotCopiedByFFmpegBehindOurBack{projection:?}"));

        // A Matroska file keeps any text as its timecode tag; frame 40 does not exist at 29.97 fps.
        let clip_path = scratch.path_text_of("source.mkv");
        marker_clip::create(&clip_path, "30000/1001", 1.0, true, &["-metadata", "timecode=00:00:10:40"]);
        let clip = probe(&clip_path);
        assert_eq!(Some("00:00:10:40".to_string()), start_timecode_text(&clip));
        let output_path = scratch.path_text_of("out.mp4");

        export(&clip_path, &output_path, settings(&clip, projection, TrimRange::WHOLE_CLIP), encoder(".mp4", AudioMode::Aac, true));

        assert_eq!(TimecodeReport::NONE, read_timecodes(&output_path));
    }
}

// ---- a clip whose time unit is one whole frame (MXF) ---------------------------------

/// A marker clip in an MXF file, where FFmpeg counts video time in units of one frame (time base
/// 1001/30000 at 29.97 fps). A time that lies half a frame from a picture is then half a unit
/// away, exactly where FFmpeg's rounding of `-ss` and `-t` can go either way.
fn create_one_frame_time_unit_clip(scratch: &ScratchFolder, frame_rate: &str, timecode: &str) -> MediaInfo {
    let clip_path = scratch.path_text_of("source.mxf");
    ffmpeg_for_geometry_tests::run(&[
        "-f", "lavfi", "-i", &format!("color=c=gray:s=640x320:r={frame_rate}:d=2,format=yuv420p,geq=lum='30+4*mod(N,48)':cb=128:cr=128"),
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
        "-c:v", "mpeg2video", "-q:v", "2", "-c:a", "pcm_s16le", "-timecode", timecode, &clip_path,
    ]);

    let clip = probe(&clip_path);
    assert_eq!(Rational::new(clip.frame_rate.denominator, clip.frame_rate.numerator), clip.video_time_base);
    assert_eq!(Some(timecode.to_string()), start_timecode_text(&clip));
    clip
}

#[test]
fn one_frame_time_unit_trim_start_on_each_of_twelve_frames_shows_that_frame_and_its_timecode() {
    if skip_because_ffmpeg_is_missing("one_frame_time_unit_trim_start_on_each_of_twelve_frames_shows_that_frame_and_its_timecode") {
        return;
    }

    let mut rows = vec![(ProjectionMode::Fast, "30000/1001", "00:00:59;10")];
    rows.extend([(ProjectionMode::Precise, "30000/1001", "00:00:59;10"), (ProjectionMode::Precise, "60000/1001", "00:00:59;40")]);
    for (projection, frame_rate, source_timecode) in rows {
        let scratch = ScratchFolder::new(&format!(
            "OneFrameTimeUnit_TrimStartOnEachOfTwelveFrames_ShowsThatFrameAndItsTimecode{projection:?}{}",
            &frame_rate[..2]
        ));
        let clip = create_one_frame_time_unit_clip(&scratch, frame_rate, source_timecode);
        let (rate_numerator, rate_denominator) = (clip.frame_rate.numerator as i32, clip.frame_rate.denominator as i32);
        let source_start = Timecode::try_parse(source_timecode).unwrap();

        for first_frame in 1..=12 {
            let trim = TrimRange::new(
                Some(frame_time(first_frame, rate_numerator, rate_denominator)),
                Some(frame_time(first_frame + 3, rate_numerator, rate_denominator)),
            );
            let output_path = scratch.path_text_of(&format!("out{first_frame}.mp4"));

            let result = export(&clip.path, &output_path, settings(&clip, projection, trim), encoder(".mp4", AudioMode::Aac, false));

            // The labels stay inside second 59 (no minute is crossed), so each is the start plus the frame index.
            let expected_timecode = format!("00:00:59;{:02}", source_start.frames() + first_frame);
            assert_eq!(3, result.frames_written, "Trim start on frame {first_frame}");
            for output_frame in 0..3 {
                let shown = source_frame_shown(&scratch, &output_path, output_frame);
                assert!(
                    shown == first_frame + output_frame,
                    "Trim start on frame {first_frame}: output frame {output_frame} shows source frame {shown}."
                );
            }

            assert_eq!(Some(expected_timecode), read_timecodes(&output_path).timecode_track_tag);
        }
    }
}

#[test]
fn one_frame_time_unit_fast_first_frame_rule_holds_for_trim_starts_half_way_between_frames() {
    if skip_because_ffmpeg_is_missing("one_frame_time_unit_fast_first_frame_rule_holds_for_trim_starts_half_way_between_frames") {
        return;
    }

    let scratch = ScratchFolder::new("OneFrameTimeUnit_FastFirstFrameRule_HoldsForTrimStartsHalfWayBetweenFrames");
    let clip = create_one_frame_time_unit_clip(&scratch, "30000/1001", "00:00:59;10");

    // (n + 0.5) frames is a whole number of microseconds only for some n (19.5 frames = 0.650650 s);
    // the others round to just below or just above the half, so all three cases occur.
    for frame in 0..=21 {
        for frames in [f64::from(frame) + 0.5, f64::from(frame) + 1.0] {
            // `Math.Round(value, 6)`.
            let seconds = (frames * 1001.0 / 30000.0 * 1e6).round_ties_even() / 1e6;
            let trim = TrimRange::new(Some(TimeSpan::from_seconds(seconds)), None);
            let seek = ffmpeg_argument_format::seconds(trim.r#in.unwrap());

            let predicted = export_start_timecode::get_fast_first_frame_index(&clip, &trim);
            let actual = marker_clip::read_frame_number(&scratch, &clip.path, 0, 100, 100, Some(&seek));

            assert!(predicted == i64::from(actual), "-ss {seek}: FFmpeg starts on frame {actual}, the rule says {predicted}.");
        }
    }
}

// ---- a picture that starts later than the sound -------------------------------------

/// 25 fps picture, start timecode 01:00:00:00, that begins 0.52 s (13 frame durations) after the sound.
fn create_late_picture_clip(scratch: &ScratchFolder) -> MediaInfo {
    let picture_path = scratch.path_text_of("picture.mp4");
    marker_clip::create(&picture_path, "25", 1.6, false, &[]);
    let clip_path = scratch.path_text_of("late picture.mp4");
    ffmpeg_for_geometry_tests::run(&[
        "-itsoffset", "0.52", "-i", &picture_path,
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2.12",
        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "96k",
        "-timecode", "01:00:00:00", &clip_path,
    ]);

    let clip = probe(&clip_path);
    let video_start_seconds = clip.video_start_time.total_seconds();
    assert!((0.515..=0.525).contains(&video_start_seconds), "{video_start_seconds}");
    assert_eq!(Some("01:00:00:00".to_string()), start_timecode_text(&clip));
    clip
}

#[test]
fn late_picture_fast_export_starts_at_the_timecode_of_the_picture_it_writes_first() {
    if skip_because_ffmpeg_is_missing("late_picture_fast_export_starts_at_the_timecode_of_the_picture_it_writes_first") {
        return;
    }

    let scratch = ScratchFolder::new("LatePicture_FastExport_StartsAtTheTimecodeOfThePictureItWritesFirst");
    let clip = create_late_picture_clip(&scratch);
    let encoder = encoder(".mp4", AudioMode::Copy, false);

    let untrimmed_path = scratch.path_text_of("untrimmed.mp4");
    export(
        &clip.path,
        &untrimmed_path,
        settings(&clip, ProjectionMode::Fast, TrimRange::new(None, Some(TimeSpan::from_seconds(1.0)))),
        encoder.clone(),
    );
    assert_eq!(0, source_frame_shown(&scratch, &untrimmed_path, 0));
    assert_eq!(Some("01:00:00:00"), read_timecodes(&untrimmed_path).timecode_track_tag.as_deref());

    // 0.6 s is 0.08 s into the picture: its frame 2.
    let trimmed_path = scratch.path_text_of("trimmed.mp4");
    export(
        &clip.path,
        &trimmed_path,
        settings(
            &clip,
            ProjectionMode::Fast,
            TrimRange::new(Some(TimeSpan::from_seconds(0.6)), Some(TimeSpan::from_seconds(1.0))),
        ),
        encoder,
    );
    assert_eq!(2, source_frame_shown(&scratch, &trimmed_path, 0));
    assert_eq!(Some("01:00:00:02"), read_timecodes(&trimmed_path).timecode_track_tag.as_deref());
}

// ---- tests of precise projection alone ------------------------------------------------

/// `new Random(seed).NextBytes(bytes)`: each byte is the low byte of the generator's next
/// whole number, which is its next fraction times `int.MaxValue`.
fn random_bytes(seed: i32, count: usize) -> Vec<u8> {
    let mut random = DotNetRandom::new(seed);
    (0..count).map(|_| (random.next_double() * f64::from(i32::MAX)).round() as i32 as u8).collect()
}

/// `FactoryLensDefaults.CreateModel(Rf52mmDualFisheye, ...) with { Source = ClipMetadata, IsEosR5C = true }`.
fn r5c_lens(clip: &MediaInfo) -> FactoryLensModel {
    FactoryLensModel {
        source: CalibrationSource::ClipMetadata,
        is_eos_r5c: true,
        ..factory_lens_defaults::create_model(factory_lens_defaults::rf_52mm_dual_fisheye(), clip.width, clip.height, None, None)
            .unwrap()
    }
}

fn run_export(request: &ExportRequest) -> ExportResult {
    exporter::run(request, None, &CancellationToken::none()).unwrap()
}

/// The files of a folder whose extension is `extension` in any case (`Directory.EnumerateFiles`
/// with a pattern on Windows), in ordinal order of their names.
fn files_with_extension(folder: &str, extension: &str) -> Vec<String> {
    let mut files: Vec<String> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|found| found.to_string_lossy().eq_ignore_ascii_case(extension)))
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    files.sort();
    files
}

fn file_name(path: &str) -> &str {
    crate::support::dotnet_path::get_file_name(path)
}

fn dpx_encoder() -> EncoderOptions {
    EncoderOptions { codec: VideoCodec::DpxSequence, bit_depth: 10, audio: AudioMode::Copy, ..EncoderOptions::default() }
}

#[test]
fn dpx_carries_sequence_information_picture_layout_timecode_and_separate_audio() {
    if skip_because_ffmpeg_is_missing("dpx_carries_sequence_information_picture_layout_timecode_and_separate_audio") {
        return;
    }

    for (layout, width, height, with_timecode, r5c_dual_fisheye) in [
        (VideoOutputLayout::Stereo360, 512, 512, true, false),
        (VideoOutputLayout::MonoTheater, 256, 144, true, false),
        (VideoOutputLayout::Stereo360, 512, 512, false, false),
        (VideoOutputLayout::Stereo180, 512, 256, true, true),
        (VideoOutputLayout::Stereo180, 512, 256, false, true),
    ] {
        let row = format!("{layout:?} {with_timecode}");
        let scratch = ScratchFolder::new(&format!(
            "Dpx_CarriesSequenceInformationPictureLayoutTimecodeAndSeparateAudio{layout:?}{with_timecode}"
        ));
        let clip = if with_timecode {
            create_drop_frame_clip(&scratch, true, DROP_FRAME_START)
        } else {
            let input_path = scratch.path_text_of("source.mp4");
            marker_clip::create(&input_path, "30000/1001", 2.0, true, &[]);
            probe(&input_path)
        };
        let trim = TrimRange::new(Some(frame_time(40, 30000, 1001)), Some(frame_time(44, 30000, 1001)));
        let output_path = scratch.path_text_of("sequence");
        let mut settings = settings(&clip, ProjectionMode::Precise, trim);
        if r5c_dual_fisheye {
            settings.lens_model = Some(r5c_lens(&clip));
        }

        let request = ExportRequest { layout, ..ExportRequest::new(clip.path.clone(), output_path.clone(), settings, dpx_encoder()) };
        let result = run_export(&request);

        assert_eq!(4, result.frames_written, "{row}");
        let waves = files_with_extension(&output_path, "wav");
        assert_eq!(1, waves.len(), "{row}");
        assert_eq!("sequence_00000001.wav", file_name(&waves[0]), "{row}");
        let frames = files_with_extension(&output_path, "dpx");
        assert_eq!(4, frames.len(), "{row}");
        let first_picture: u32 = if r5c_dual_fisheye && with_timecode { 41 } else { 1 };
        for (frame, path) in frames.iter().enumerate() {
            let picture = first_picture + frame as u32;
            assert_eq!(format!("sequence_{picture:08}.dpx"), file_name(path), "{row}");
            assert_dpx_fields(
                path,
                picture,
                frames.len() as u32,
                if with_timecode { 0x0001_0042 + frame as u32 } else { u32::MAX },
            );
        }

        let stream = probe_stream_fields(&frames[0], "v:0", "width,height,bits_per_raw_sample");
        assert_eq!(width.to_string(), stream["width"], "{row}");
        assert_eq!(height.to_string(), stream["height"], "{row}");
        assert_eq!("10", stream["bits_per_raw_sample"], "{row}");
        assert_decodes_cleanly(&frames[0]);
    }
}

fn assert_dpx_fields(path: &str, position: u32, length: u32, timecode: u32) {
    let file = std::fs::read(path).unwrap();
    let header = &file[..2048];
    let little_endian = &header[..4] == b"XPDS";
    let read = |offset: usize| {
        let bytes: [u8; 4] = header[offset..offset + 4].try_into().unwrap();
        if little_endian { u32::from_le_bytes(bytes) } else { u32::from_be_bytes(bytes) }
    };
    assert_eq!(position, read(1712));
    assert_eq!(length, read(1716));
    assert_eq!(1, read(1720));
    assert_eq!((30000_f32 / 1001_f32).to_bits(), read(1724));
    assert_eq!(timecode, read(1920));
}

#[test]
fn dpx_wave_audio_uses_the_whole_sample_span_and_keeps_the_source_samples() {
    if skip_because_ffmpeg_is_missing("dpx_wave_audio_uses_the_whole_sample_span_and_keeps_the_source_samples") {
        return;
    }

    for (first_frame, source_samples, expected_samples) in [(0, 10000_usize, 1601_usize), (5, 10000, 1601), (5, 4804, 800)] {
        let scratch = ScratchFolder::new(&format!(
            "Dpx_WaveAudioUsesTheWholeSampleSpanAndKeepsTheSourceSamples{first_frame}-{source_samples}"
        ));
        let sample_path = scratch.path_text_of("raw-audio.pcm");
        const SAMPLE_BYTES: usize = 3;
        let source_pcm = random_bytes(42, source_samples * SAMPLE_BYTES);
        std::fs::write(&sample_path, &source_pcm).unwrap();
        let input_path = scratch.path_text_of("source.mov");
        ffmpeg_for_geometry_tests::run(&[
            "-f", "lavfi", "-i", "testsrc2=s=640x320:r=60000/1001:d=0.4",
            "-f", "s24le", "-ar", "48000", "-ac", "1", "-i", &sample_path,
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "pcm_s24le", &input_path,
        ]);
        let clip = probe(&input_path);

        let trim = TrimRange::new(Some(frame_time(first_frame, 60000, 1001)), Some(frame_time(first_frame + 2, 60000, 1001)));
        let output_path = scratch.path_text_of("sequence");
        let result = run_export(&ExportRequest::new(
            input_path.clone(),
            output_path.clone(),
            settings(&clip, ProjectionMode::Precise, trim),
            dpx_encoder(),
        ));

        assert_eq!(2, result.frames_written, "{first_frame} {source_samples}");
        let waves = files_with_extension(&output_path, "wav");
        assert_eq!(1, waves.len());
        let wave = std::fs::read(&waves[0]).unwrap();
        assert_eq!(wave.len() as u32 - 8, u32::from_le_bytes(wave[4..8].try_into().unwrap()));
        let payload = read_final_wave_payload(&wave);
        assert_eq!(expected_samples * SAMPLE_BYTES, payload.len(), "{first_frame} {source_samples}");
        let start_sample = (first_frame * 1001 * 48000 / 60000) as usize;
        assert!(
            &source_pcm[start_sample * SAMPLE_BYTES..start_sample * SAMPLE_BYTES + payload.len()] == payload,
            "{first_frame} {source_samples}: the samples are not the source's"
        );
        assert_decodes_cleanly(&waves[0]);
    }
}

/// The clip, the lens and the samples of its four tracks. (`big_endian` defaults to false in the C#.)
fn create_four_mono_pcm_clip(scratch: &ScratchFolder, big_endian: bool) -> (MediaInfo, FactoryLensModel, Vec<Vec<u8>>) {
    const SOURCE_SAMPLES: usize = 16000;
    let mut audio_tracks: Vec<Vec<u8>> = Vec::new();
    let mut arguments: Vec<String> = ["-f", "lavfi", "-i", "testsrc2=s=640x320:r=60000/1001:d=0.3"].map(str::to_string).to_vec();
    for channel in 0..4 {
        let source = scratch.path_text_of(&format!("channel-{channel}.s16le"));
        let audio = random_bytes(16 + channel, SOURCE_SAMPLES * 2);
        std::fs::write(&source, &audio).unwrap();
        audio_tracks.push(audio);
        arguments.extend(["-f", "s16le", "-ar", "48000", "-ac", "1", "-i"].map(str::to_string));
        arguments.push(source);
    }

    let input_path = scratch.path_text_of("source.mp4");
    arguments.extend(
        [
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0", "-map", "3:a:0", "-map", "4:a:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", if big_endian { "pcm_s16be" } else { "pcm_s16le" },
        ]
        .map(str::to_string),
    );
    arguments.push(input_path.clone());
    ffmpeg_for_geometry_tests::run(&arguments.iter().map(String::as_str).collect::<Vec<&str>>());
    let clip = probe(&input_path);
    assert!(clip.has_four_mono_pcm_48k_tracks);
    let lens = r5c_lens(&clip);
    (clip, lens, audio_tracks)
}

#[test]
fn dpx_r5c_four_mono_pcm_tracks_keep_their_source_order_and_absolute_frame_boundaries() {
    if skip_because_ffmpeg_is_missing("dpx_r5c_four_mono_pcm_tracks_keep_their_source_order_and_absolute_frame_boundaries") {
        return;
    }

    let scratch = ScratchFolder::new("r5c-four-mono-dpx");
    const FIRST_SAMPLE: usize = 9609;
    const EXPECTED_SAMPLES: usize = 1602;
    let (clip, lens, audio_tracks) = create_four_mono_pcm_clip(&scratch, false);
    // The out point is inside the second included picture's presentation interval.
    let two_milliseconds = TimeSpan::from_ticks(20_000);
    let trim = TrimRange::new(
        Some(frame_time(12, 60000, 1001)),
        Some(TimeSpan::from_ticks(frame_time(14, 60000, 1001).ticks() - two_milliseconds.ticks())),
    );
    let output_path = scratch.path_text_of("sequence");
    let settings = ConversionSettings { lens_model: Some(lens), ..settings(&clip, ProjectionMode::Precise, trim) };
    let result = run_export(&ExportRequest::new(clip.path.clone(), output_path.clone(), settings, dpx_encoder()));

    assert_eq!(2, result.frames_written);
    let files = files_with_extension(&output_path, "WAV");
    assert_eq!(4, files.len());
    for (channel, file) in files.iter().enumerate() {
        assert_eq!(format!("sequence_{:08}.WAV", channel + 1), file_name(file));
        let stream = probe_stream_fields(file, "a:0", "codec_name,channels,sample_rate");
        assert_eq!("pcm_s16le", stream["codec_name"]);
        assert_eq!("1", stream["channels"]);
        assert_eq!("48000", stream["sample_rate"]);
        let wave = std::fs::read(file).unwrap();
        let payload = read_final_wave_payload(&wave);
        assert!(
            &audio_tracks[channel][FIRST_SAMPLE * 2..(FIRST_SAMPLE + EXPECTED_SAMPLES) * 2] == payload,
            "channel {channel}: the samples are not the source's"
        );
    }
}

#[test]
fn dpx_r5c_sdr_stereo_aac_writes_plain_pcm16_wave() {
    if skip_because_ffmpeg_is_missing("dpx_r5c_sdr_stereo_aac_writes_plain_pcm16_wave") {
        return;
    }

    for (first_frame, after_last_frame, samples) in [(0, 2, 1601_usize), (1, 3, 1602)] {
        let scratch = ScratchFolder::new("r5c-stereo-aac-dpx");
        let input = scratch.path_text_of("source.mp4");
        ffmpeg_for_geometry_tests::run(&[
            "-f", "lavfi", "-i", "color=c=blue:s=3840x2160:r=60000/1001:d=0.067",
            "-f", "lavfi", "-i", "sine=frequency=415:sample_rate=48000:duration=0.067",
            "-c:v", "libx264", "-preset", "ultrafast", "-threads:v", "2",
            "-vf", "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
            "-c:a", "aac", "-ac", "2", &input,
        ]);
        let clip = probe(&input);
        let lens = r5c_lens(&clip);
        let trim = TrimRange::new(
            if first_frame == 0 { None } else { Some(frame_time(first_frame, 60000, 1001)) },
            Some(frame_time(after_last_frame, 60000, 1001)),
        );
        let output = scratch.path_text_of("sequence");
        let settings = ConversionSettings { lens_model: Some(lens), ..settings(&clip, ProjectionMode::Precise, trim) };

        let result = run_export(&ExportRequest::new(input.clone(), output.clone(), settings, dpx_encoder()));

        assert_eq!(2, result.frames_written, "{first_frame}");
        let waves = files_with_extension(&output, "WAV");
        assert_eq!(1, waves.len(), "{first_frame}");
        assert_eq!("sequence_00000001.WAV", file_name(&waves[0]));
        let wave = std::fs::read(&waves[0]).unwrap();
        assert_eq!(b"WAVEfmt ", &wave[8..16]);
        assert_eq!(16, u32::from_le_bytes(wave[16..20].try_into().unwrap()));
        assert_eq!(1, u16::from_le_bytes(wave[20..22].try_into().unwrap()));
        assert_eq!(2, u16::from_le_bytes(wave[22..24].try_into().unwrap()));
        assert_eq!(48000, u32::from_le_bytes(wave[24..28].try_into().unwrap()));
        assert_eq!(16, u16::from_le_bytes(wave[34..36].try_into().unwrap()));
        assert_eq!(b"data", &wave[36..40]);
        assert_eq!(samples * 2 * 2, read_final_wave_payload(&wave).len(), "{first_frame}");
    }
}

#[test]
fn aac_r5c_four_mono_pcm_follows_absolute_frame_sample_bounds() {
    if skip_because_ffmpeg_is_missing("aac_r5c_four_mono_pcm_follows_absolute_frame_sample_bounds") {
        return;
    }

    for (first_frame, after_last_frame, first_sample, sample_count, frames, extension) in
        [(12, Some(16), 9609_usize, 3203_usize, 4, ".mp4"), (17, None, 13613, 801, 1, ".mov")]
    {
        let scratch = ScratchFolder::new(&format!("r5c-four-mono-aac-{first_frame}"));
        let (clip, lens, audio_tracks) = create_four_mono_pcm_clip(&scratch, false);
        let trim =
            TrimRange::new(Some(frame_time(first_frame, 60000, 1001)), after_last_frame.map(|end| frame_time(end, 60000, 1001)));
        let output = scratch.path_text_of(&format!("output{extension}"));
        let encoder = EncoderOptions { codec: VideoCodec::H264, audio: AudioMode::Aac, ..EncoderOptions::default() };
        let settings = ConversionSettings { lens_model: Some(lens), ..settings(&clip, ProjectionMode::Precise, trim) };

        let result = run_export(&ExportRequest::new(clip.path.clone(), output.clone(), settings, encoder.clone()));

        assert_eq!(i64::from(frames), result.frames_written, "{first_frame}");
        let video = probe_stream_fields(&output, "v:0", "duration_ts,time_base");
        assert_eq!("1/60000", video["time_base"]);
        assert_eq!(ffmpeg_argument_format::integer(frames * 1001), video["duration_ts"]);
        let stream = probe_stream_fields(&output, "a:0", "codec_name,channels,duration_ts");
        assert_eq!("aac", stream["codec_name"]);
        assert_eq!("2", stream["channels"]);
        assert_eq!(ffmpeg_argument_format::integer(sample_count as i32), stream["duration_ts"]);

        // Independently interleave the two PCM source segments, then encode
        // them with the same AAC encoder to check the actual packet contents.
        let mut stereo = vec![0_u8; sample_count * 2 * 2];
        for sample in 0..sample_count {
            let source_offset = (first_sample + sample) * 2;
            for channel in 0..2 {
                let target = (sample * 2 + channel) * 2;
                stereo[target..target + 2].copy_from_slice(&audio_tracks[channel][source_offset..source_offset + 2]);
            }
        }

        let samples = scratch.path_text_of("expected.s16le");
        std::fs::write(&samples, &stereo).unwrap();
        let reference = scratch.path_text_of("expected.m4a");
        ffmpeg_for_geometry_tests::run(&[
            "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", &samples,
            "-c:a", "aac", "-b:a", &ffmpeg_argument_format::kilobits(encoder.audio_bitrate_kbps), "-movie_timescale", "240000",
            &reference,
        ]);
        assert_eq!(read_audio_packet_hashes(&reference), read_audio_packet_hashes(&output), "{first_frame}");
    }
}

#[test]
fn copy_r5c_four_big_endian_mono_tracks_keep_all_samples_at_the_picture_cut() {
    if skip_because_ffmpeg_is_missing("copy_r5c_four_big_endian_mono_tracks_keep_all_samples_at_the_picture_cut") {
        return;
    }

    for extension in [".mp4", ".mov"] {
        let scratch = ScratchFolder::new("r5c-four-mono-copy");
        let (clip, lens, audio_tracks) = create_four_mono_pcm_clip(&scratch, true);
        let trim = TrimRange::new(Some(frame_time(12, 60000, 1001)), Some(frame_time(15, 60000, 1001)));
        let encoder = EncoderOptions { codec: VideoCodec::H264, audio: AudioMode::Copy, ..EncoderOptions::default() };
        let settings = ConversionSettings { lens_model: Some(lens), ..settings(&clip, ProjectionMode::Precise, trim) };
        let output = scratch.path_text_of(&format!("output{extension}"));

        let result = run_export(&ExportRequest::new(clip.path.clone(), output.clone(), settings, encoder));

        assert_eq!(3, result.frames_written, "{extension}");
        for (channel, track) in audio_tracks.iter().enumerate() {
            let decoded = scratch.path_text_of(&format!("decoded-{channel}.s16le"));
            ffmpeg_for_geometry_tests::run(&[
                "-i", &output, "-map", &format!("0:a:{channel}"), "-c:a", "pcm_s16le", "-f", "s16le", &decoded,
            ]);
            let expected = &track[9609 * 2..(9609 + 2403) * 2];
            assert!(expected == std::fs::read(&decoded).unwrap(), "{extension}, channel {channel}: the samples differ");
        }
    }
}

#[test]
fn one_frame_time_unit_precise_export_with_only_a_trim_end_writes_every_frame_before_it() {
    if skip_because_ffmpeg_is_missing("one_frame_time_unit_precise_export_with_only_a_trim_end_writes_every_frame_before_it") {
        return;
    }

    let scratch = ScratchFolder::new("OneFrameTimeUnit_PreciseExportWithOnlyATrimEnd_WritesEveryFrameBeforeIt");
    let clip = create_one_frame_time_unit_clip(&scratch, "30000/1001", "00:00:59;10");

    for frame_count in 1..=8 {
        let trim = TrimRange::new(None, Some(frame_time(frame_count, 30000, 1001)));
        let output_path = scratch.path_text_of(&format!("out{frame_count}.mp4"));

        let result =
            export(&clip.path, &output_path, settings(&clip, ProjectionMode::Precise, trim), encoder(".mp4", AudioMode::None, false));

        assert!(
            i64::from(frame_count) == result.frames_written,
            "Trim end on frame {frame_count}: {} frames written.",
            result.frames_written
        );
        assert_eq!(frame_count - 1, source_frame_shown(&scratch, &output_path, frame_count - 1));
        assert_eq!(Some("00:00:59;10"), read_timecodes(&output_path).timecode_track_tag.as_deref());
    }
}

// ---- a picture that starts half a frame later than the file -------------------------

/// A 23.976 fps Matroska clip with a picture start 0.021 s after the audio. Start timecode
/// 00:00:59:20. PCM keeps the audio start at zero across FFmpeg versions with different AAC
/// priming behaviour.
fn create_half_frame_late_picture_clip(scratch: &ScratchFolder) -> MediaInfo {
    let clip_path = scratch.path_text_of("source.mkv");
    marker_clip::create(
        &clip_path,
        "24000/1001",
        2.0,
        true,
        &[
            "-vf", "settb=1/24000,setpts=PTS+504", "-enc_time_base:v", "1:24000",
            "-fps_mode:v", "passthrough", "-c:a", "pcm_s16le", "-avoid_negative_ts", "disabled",
            "-metadata", "timecode=00:00:59:20",
        ],
    );
    let clip = probe(&clip_path);
    let late_frames = clip.video_start_time.total_seconds() * clip.frame_rate_fps();
    assert!((0.4..=0.6).contains(&late_frames), "{late_frames}");
    clip
}

#[test]
fn half_frame_late_picture_precise_export_shows_every_picture_once_and_their_timecodes() {
    if skip_because_ffmpeg_is_missing("half_frame_late_picture_precise_export_shows_every_picture_once_and_their_timecodes") {
        return;
    }

    let scratch = ScratchFolder::new("HalfFrameLatePicture_PreciseExport_ShowsEveryPictureOnce_AndTheirTimecodes");
    let clip = create_half_frame_late_picture_clip(&scratch);
    let encoder = encoder(".mp4", AudioMode::Aac, false);

    // Untrimmed: half a frame rounds to one slot before the first picture, filled with a repeat of it.
    // Output frame n >= 1 shows picture n - 1, and the track starts one label before 00:00:59:20.
    let untrimmed_path = scratch.path_text_of("untrimmed.mp4");
    let untrimmed = export(
        &clip.path,
        &untrimmed_path,
        settings(&clip, ProjectionMode::Precise, TrimRange::new(None, Some(frame_time(24, 24000, 1001)))),
        encoder.clone(),
    );
    assert_eq!(24, untrimmed.frames_written);
    assert_eq!(0, source_frame_shown(&scratch, &untrimmed_path, 0));
    for output_frame in 1..24 {
        let shown = source_frame_shown(&scratch, &untrimmed_path, output_frame);
        assert!(shown == output_frame - 1, "Untrimmed: output frame {output_frame} shows source frame {shown}.");
    }

    assert_eq!(Some("00:00:59:19"), read_timecodes(&untrimmed_path).timecode_track_tag.as_deref());

    // Trimmed from slot k: pictures k - 1, k, k + 1, k + 2. At 24 labels a second, 00:00:59:20 plus
    // 7 .. 11 pictures is 00:01:00:03 .. 00:01:00:07.
    for first_slot in 8..=12 {
        let trim = TrimRange::new(Some(frame_time(first_slot, 24000, 1001)), Some(frame_time(first_slot + 4, 24000, 1001)));
        let trimmed_path = scratch.path_text_of(&format!("trimmed{first_slot}.mp4"));

        let trimmed = export(&clip.path, &trimmed_path, settings(&clip, ProjectionMode::Precise, trim), encoder.clone());

        assert_eq!(4, trimmed.frames_written);
        for output_frame in 0..4 {
            let shown = source_frame_shown(&scratch, &trimmed_path, output_frame);
            assert!(
                shown == first_slot - 1 + output_frame,
                "Trim from slot {first_slot}: output frame {output_frame} shows source frame {shown}."
            );
        }

        assert_eq!(Some(format!("00:01:00:{:02}", first_slot - 5)), read_timecodes(&trimmed_path).timecode_track_tag);
    }
}

#[test]
fn late_picture_precise_export_counts_back_over_the_repeats_so_every_real_picture_keeps_its_timecode() {
    if skip_because_ffmpeg_is_missing(
        "late_picture_precise_export_counts_back_over_the_repeats_so_every_real_picture_keeps_its_timecode",
    ) {
        return;
    }

    let scratch = ScratchFolder::new("LatePicture_PreciseExport_CountsBackOverTheRepeats_SoEveryRealPictureKeepsItsTimecode");
    let clip = create_late_picture_clip(&scratch);
    let encoder = encoder(".mp4", AudioMode::Copy, false);

    // Untrimmed: 13 repeats of picture 0 fill the time before it, so output frame 13 is picture 0
    // and output frame 16 is picture 3. The track starts 13 frames before 01:00:00:00, which
    // gives output frame 16 the timecode 01:00:00:03: picture 3's own.
    let untrimmed_path = scratch.path_text_of("untrimmed.mp4");
    export(
        &clip.path,
        &untrimmed_path,
        settings(&clip, ProjectionMode::Precise, TrimRange::new(None, Some(TimeSpan::from_seconds(1.0)))),
        encoder.clone(),
    );
    assert_eq!(0, source_frame_shown(&scratch, &untrimmed_path, 0));
    assert_eq!(0, source_frame_shown(&scratch, &untrimmed_path, 13));
    assert_eq!(3, source_frame_shown(&scratch, &untrimmed_path, 16));
    assert_eq!(Some("00:59:59:12"), read_timecodes(&untrimmed_path).timecode_track_tag.as_deref());

    let trimmed_path = scratch.path_text_of("trimmed.mp4");
    export(
        &clip.path,
        &trimmed_path,
        settings(
            &clip,
            ProjectionMode::Precise,
            TrimRange::new(Some(TimeSpan::from_seconds(0.6)), Some(TimeSpan::from_seconds(1.0))),
        ),
        encoder,
    );
    assert_eq!(2, source_frame_shown(&scratch, &trimmed_path, 0));
    assert_eq!(Some("01:00:00:02"), read_timecodes(&trimmed_path).timecode_track_tag.as_deref());
}
