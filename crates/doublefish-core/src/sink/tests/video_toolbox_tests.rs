//! Not ports: the command lines of the macOS kind (`video_toolbox.rs`) and what a machine without VideoToolbox
//! is told. These check what the port writes, not that ffmpeg or VideoToolbox accept it: no test here has
//! encoded anything with VideoToolbox (see `README.md`).

use super::sink_test_support as support;
use crate::sink::video_toolbox::{candidate_formats, check_settings, chosen, probe_arguments, quality_for, video_toolbox_arguments, REQUESTED_FORMAT};
use crate::sink::{FFmpegPipeSink, FrameLayout, VideoSink, VideoSinkError, VideoSinkKind, VideoSinkSettings, VideoToolboxCodec};
use crate::CancellationToken;

fn after<'a>(arguments: &'a [String], option: &str) -> Option<&'a str> {
    arguments.iter().position(|argument| argument == option).map(|at| arguments[at + 1].as_str())
}

fn settings(codec: VideoToolboxCodec) -> VideoSinkSettings {
    VideoSinkSettings { video_toolbox_codec: codec, ..support::settings("x.mp4", VideoSinkKind::VideoToolboxPipe, 0, None) }
}

#[test]
fn hevc_asks_for_the_hardware_encoder_in_422_then_420_ten_bit() {
    let formats = candidate_formats(VideoToolboxCodec::Hevc);
    assert_eq!(vec![("p210le", "main42210"), ("p010le", "main10")], formats.iter().map(|format| (format.pixel_format, format.profile)).collect::<Vec<_>>());
    assert!(formats.iter().all(|format| format.encoder == "hevc_videotoolbox" && !format.full_chroma_ten_bit));

    let s = VideoSinkSettings { mux_output_arguments: Vec::new(), ..settings(VideoToolboxCodec::Hevc) };
    let a = video_toolbox_arguments(&s, &formats[0]);
    assert_eq!(Some("hevc_videotoolbox"), after(&a, "-c:v"));
    assert_eq!(Some("0"), after(&a, "-allow_sw"));
    assert_eq!(Some("main42210"), after(&a, "-profile:v"));
    assert_eq!(Some("p210le"), after(&a, "-pix_fmt"));
    assert_eq!(Some("15"), after(&a, "-g"));
    assert_eq!(Some("0"), after(&a, "-bf"));
    assert_eq!(Some("pc"), after(&a, "-color_range"));
    assert_eq!(Some("bt709"), after(&a, "-colorspace"));
    assert_eq!(Some("hvc1"), after(&a, "-tag:v"));
    assert_eq!(None, after(&a, "-color_primaries"));
    assert_eq!(None, after(&a, "-color_trc"));

    // Constant QP 20 has no VideoToolbox counterpart: a constant quality stands for it; a named quality wins.
    assert_eq!(None, after(&a, "-b:v"));
    assert_eq!(Some(quality_for(&s).to_string().as_str()), after(&a, "-q:v"));
    assert_eq!((97, 25), (quality_for(&VideoSinkSettings { constant_qp: 0, ..s.clone() }), quality_for(&VideoSinkSettings { constant_qp: 51, ..s.clone() })));
    assert_eq!(64, quality_for(&VideoSinkSettings { video_toolbox_quality: Some(64), ..s.clone() }));

    // The tag is not said twice when the caller says it (the C# callers pass "-tag:v hvc1" themselves).
    let tagged = video_toolbox_arguments(&settings(VideoToolboxCodec::Hevc), &formats[1]);
    assert_eq!(None, after(&tagged, "-tag:v"));
    assert_eq!(Some("main10"), after(&tagged, "-profile:v"));
    assert_eq!(Some("p010le"), after(&tagged, "-pix_fmt"));
}

#[test]
fn a_bit_rate_and_the_colour_tags_reach_the_command() {
    let s = VideoSinkSettings {
        bitrate_mbps: Some(150.0),
        max_bitrate_mbps: Some(200.0),
        full_range: false,
        matrix_coefficients: 9,
        colour_primaries: 9,
        transfer_characteristics: 16,
        gop_frames: 30,
        ..settings(VideoToolboxCodec::Hevc)
    };
    let hevc = video_toolbox_arguments(&s, &candidate_formats(VideoToolboxCodec::Hevc)[0]);
    assert_eq!(Some("150M"), after(&hevc, "-b:v"));
    assert_eq!(None, after(&hevc, "-q:v"));
    assert_eq!(None, after(&hevc, "-maxrate")); // measured on a Mac: it cut a 50 Mbit/s request to 3.9
    assert_eq!(Some("30"), after(&hevc, "-g"));
    assert_eq!(Some("tv"), after(&hevc, "-color_range"));
    assert_eq!(Some("bt2020nc"), after(&hevc, "-colorspace"));
    assert_eq!(Some("bt2020"), after(&hevc, "-color_primaries"));
    assert_eq!(Some("smpte2084"), after(&hevc, "-color_trc"));

    let h264_format = candidate_formats(VideoToolboxCodec::H264)[0];
    let h264 = video_toolbox_arguments(&VideoSinkSettings { video_toolbox_codec: VideoToolboxCodec::H264, ..s.clone() }, &h264_format);
    assert_eq!(Some("h264_videotoolbox"), after(&h264, "-c:v"));
    assert_eq!(Some("nv12"), after(&h264, "-pix_fmt"));
    assert_eq!(Some("high"), after(&h264, "-profile:v"));
    assert_eq!(Some("150M"), after(&h264, "-b:v"));
    assert_eq!(None, after(&h264, "-maxrate")); // measured on a Mac: it cut a 50 Mbit/s request to 6.9
    assert_eq!(Some("0"), after(&h264, "-allow_sw"));
    assert_eq!(None, after(&h264, "-tag:v"));

    let p3 = video_toolbox_arguments(&VideoSinkSettings { colour_primaries: 11, transfer_characteristics: 17, ..s }, &candidate_formats(VideoToolboxCodec::Hevc)[0]);
    assert_eq!(Some("smpte431"), after(&p3, "-color_primaries"));
    assert_eq!(Some("smpte428"), after(&p3, "-color_trc"));
}

/// The line of `quality_from_constant_qp` at the measured levels, and its ends.
#[test]
fn the_quality_follows_the_measured_line() {
    for (constant_qp, quality) in [(10, 83), (14, 77), (18, 71), (22, 66), (26, 60), (30, 55), (34, 49), (0, 97), (51, 25)] {
        assert_eq!(quality, crate::sink::video_toolbox::quality_from_constant_qp(constant_qp), "QP {constant_qp}");
    }
}

#[test]
fn prores_keeps_the_chroma_and_needs_a_quicktime_file() {
    let formats = candidate_formats(VideoToolboxCodec::ProRes4444);
    assert!(formats.iter().all(|format| format.encoder == "prores_videotoolbox" && format.profile == "4444" && format.full_chroma_ten_bit));
    assert_eq!("p410le", formats[0].pixel_format);
    let hq = candidate_formats(VideoToolboxCodec::ProRes422Hq);
    assert!(hq.iter().all(|format| format.profile == "hq" && !format.full_chroma_ten_bit));

    let mov = VideoSinkSettings { container_format: "mov".to_string(), bitrate_mbps: Some(100.0), ..settings(VideoToolboxCodec::ProRes4444) };
    check_settings(&mov).expect("ProRes in a QuickTime file");
    let a = video_toolbox_arguments(&mov, &formats[0]);
    assert_eq!(Some("prores_videotoolbox"), after(&a, "-c:v"));
    assert_eq!(Some("4444"), after(&a, "-profile:v"));
    assert_eq!(Some("0"), after(&a, "-allow_sw"));
    assert_eq!(Some("bt709"), after(&a, "-colorspace"));

    // ProRes is all key frames at the rate of its profile: nothing about GOPs, B-frames or rates.
    for option in ["-g", "-bf", "-b:v", "-q:v", "-maxrate", "-tag:v"] {
        assert_eq!(None, after(&a, option), "{option}");
    }

    let in_mp4 = check_settings(&settings(VideoToolboxCodec::ProRes4444)).expect_err("ProRes in an MP4");
    assert!(matches!(&in_mp4, VideoSinkError::Sink(message) if message.contains("mov")), "{in_mp4:?}");
    let lossless = check_settings(&VideoSinkSettings { lossless: true, ..settings(VideoToolboxCodec::Hevc) }).expect_err("lossless");
    assert!(matches!(&lossless, VideoSinkError::Sink(message) if message.contains("lossless")), "{lossless:?}");
}

#[test]
fn the_substitution_is_reported_in_words() {
    let s = VideoSinkSettings { hevc_level_idc: Some(186), ..settings(VideoToolboxCodec::Hevc) };
    let formats = candidate_formats(VideoToolboxCodec::Hevc);
    let second = chosen(&s, formats[1], vec!["HEVC 4:2:2 10-bit (hevc_videotoolbox, p210le): refused".to_string()]);
    let substitution = second.substitution.expect("4:2:0 is not what was asked for");
    assert_eq!(REQUESTED_FORMAT, substitution.requested);
    assert_eq!("HEVC 4:2:0 10-bit (hevc_videotoolbox, p010le)", substitution.used);
    assert!(substitution.reason.contains("4:4:4"), "{}", substitution.reason);
    assert!(second.notes[0].starts_with("not used: HEVC 4:2:2 10-bit"), "{:?}", second.notes);
    assert!(second.notes.iter().any(|note| note.contains("HEVC 4:4:4 10-bit was asked for, HEVC 4:2:0 10-bit")), "{:?}", second.notes);
    assert!(second.notes.iter().any(|note| note.contains("no counterpart for: the preset, the HEVC level")), "{:?}", second.notes);
    assert!(second.notes.iter().any(|note| note.contains("constant quality 69 of 100 stands for constant QP 20")), "{:?}", second.notes);

    assert!(chosen(&s, formats[0], Vec::new()).substitution.is_some_and(|substitution| substitution.used.starts_with("HEVC 4:2:2 10-bit")));
    let mov = VideoSinkSettings { container_format: "mov".to_string(), ..settings(VideoToolboxCodec::ProRes4444) };
    assert_eq!(None, chosen(&mov, candidate_formats(VideoToolboxCodec::ProRes4444)[0], Vec::new()).substitution);
    assert!(chosen(&mov, candidate_formats(VideoToolboxCodec::ProRes422Hq)[0], Vec::new()).substitution.is_some());
    assert!(chosen(&s, candidate_formats(VideoToolboxCodec::H264)[0], Vec::new()).substitution.is_some_and(|substitution| substitution.used.contains("8-bit")));
}

#[test]
fn the_trial_encode_is_one_picture_of_the_real_size_with_the_real_options() {
    let s = settings(VideoToolboxCodec::Hevc);
    let format = candidate_formats(VideoToolboxCodec::Hevc)[0];
    let a = probe_arguments(&s, &format);
    assert_eq!(Some("lavfi"), after(&a, "-f"));
    assert_eq!(Some("color=c=gray:s=1280x720:r=60000/1001"), after(&a, "-i"));
    assert_eq!(Some("1"), after(&a, "-frames:v"));
    assert_eq!(Some("hevc_videotoolbox"), after(&a, "-c:v"));
    assert_eq!(Some("0"), after(&a, "-allow_sw"));
    assert_eq!(["-f", "null", "-"], a[a.len() - 3..]);
    let encoder = video_toolbox_arguments(&s, &format);
    assert!(a.windows(encoder.len()).any(|window| window == encoder.as_slice()));
}

/// The whole command of the pipe sink with a VideoToolbox encoder (the sink is built here without the trial
/// encode, which only a Mac can run).
#[test]
fn the_pipe_command_with_a_videotoolbox_encoder_is_the_pipe_command_of_the_c_sharp_with_another_encoder() {
    let s = VideoSinkSettings { container_format: "mov".to_string(), output_path: "out.mov".to_string(), ..settings(VideoToolboxCodec::Hevc) };
    let format = candidate_formats(VideoToolboxCodec::Hevc)[0];
    let sink = FFmpegPipeSink::with_video_toolbox_format(&s, &CancellationToken::none(), chosen(&s, format, Vec::new()));
    assert_eq!("one ffmpeg process (hevc_videotoolbox), raw frames through standard input", sink.description());
    assert!(sink.format_substitution().is_some_and(|substitution| substitution.used.contains("p210le")));
    let a = sink.arguments(FrameLayout::PackedXv30);
    let text = a.join(" ");
    assert!(
        text.starts_with("-hide_banner -loglevel error -nostats -y -f rawvideo -pixel_format xv30le -video_size 1280x720 -framerate 60000/1001 -color_range pc -colorspace bt709 -i pipe:0 -map 0:v -an -sn -dn -c:v hevc_videotoolbox -allow_sw 0 -profile:v main42210 -pix_fmt p210le -g 15 -bf 0 -q:v "),
        "{text}"
    );
    assert!(text.ends_with("-color_range pc -colorspace bt709 -tag:v hvc1 -video_track_timescale 60000 -f mov out.mov"), "{text}");

    let nvenc = FFmpegPipeSink::new(&s, &CancellationToken::none());
    assert_eq!("one ffmpeg process (hevc_nvenc), raw frames through standard input", nvenc.description());
    assert_eq!(None, nvenc.format_substitution());
    assert!(nvenc.arguments(FrameLayout::Planar16).join(" ").contains("-c:v hevc_nvenc -profile:v rext -pix_fmt yuv444p16le"));
}

/// On a system that is not macOS the kind is refused by Open, in words; `Auto` does not lead to it.
#[cfg(not(target_os = "macos"))]
#[test]
fn the_videotoolbox_kind_is_refused_where_there_is_no_videotoolbox() {
    let output = support::temp_file("vt.mp4");
    let error = match crate::sink::open(&support::settings(&output, VideoSinkKind::VideoToolboxPipe, 0, None), &CancellationToken::none()) {
        Ok(_) => panic!("the sink opened"),
        Err(error) => error,
    };
    assert!(matches!(&error, VideoSinkError::Sink(message) if message.contains("macOS")), "{error:?}");
    assert!(!std::path::Path::new(&output).exists());
}

/// The trial encode against the ffmpeg of this machine: where ffmpeg has no VideoToolbox encoder (every system
/// but macOS), every format is refused with ffmpeg's words and nothing is opened.
#[cfg(not(target_os = "macos"))]
#[test]
fn an_ffmpeg_without_videotoolbox_refuses_every_format() {
    if crate::support::test_support::ffmpeg_for_geometry_tests::skip_because_ffmpeg_is_missing("an_ffmpeg_without_videotoolbox_refuses_every_format") {
        return;
    }

    let output = support::temp_file("vt-probe.mp4");
    let error = match FFmpegPipeSink::new_video_toolbox(&support::settings(&output, VideoSinkKind::VideoToolboxPipe, 0, None), &CancellationToken::none()) {
        Ok(_) => panic!("this ffmpeg encoded with VideoToolbox"),
        Err(error) => error,
    };
    let VideoSinkError::Sink(message) = &error else {
        panic!("{error:?}");
    };
    assert!(message.starts_with("No VideoToolbox hardware encoder took the frames."), "{message}");
    assert!(message.contains("p210le") && message.contains("p010le"), "{message}");
    assert!(message.contains("hevc_videotoolbox"), "{message}");
}
