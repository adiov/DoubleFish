//! Not a port: the macOS counterpart of the hevc_nvenc pipe. One ffmpeg process encodes with a VideoToolbox
//! encoder (`hevc_videotoolbox`, `h264_videotoolbox`, `prores_videotoolbox`) and muxes; the frames go through
//! its standard input (`ffmpeg_sinks::FFmpegPipeSink` does the piping).
//!
//! Checked on one Mac (Apple M4 Pro, macOS 27.2, FFmpeg 9.0.2 and 9.1, 2026-11-30): the names below are those of
//! that ffmpeg's encoder help, the exports run, and the quality line and the rate options are set from
//! measurements there (see `quality_from_constant_qp` and `video_toolbox_arguments`).
//!
//! VideoToolbox has no hardware HEVC 4:4:4 encoder, so a 4:4:4 frame is encoded as HEVC 4:2:2 10-bit (`p210le`,
//! profile `main42210`) where the encoder takes that, else as 4:2:0 10-bit (`p010le`, `main10`). Which one is
//! found by a one-picture trial encode when the sink is opened, and reported as a [`FormatSubstitution`].
//! ProRes 4444 is the full-chroma alternative. `-allow_sw 0` makes a missing hardware encoder an error instead
//! of a silent software encode.
//!
//! The code is compiled on every system (so that it is type-checked and its command lines are tested on
//! Windows); only `video_sink::open` on macOS leads to the sink part.
//!
//! The names (encoders, options, profiles, pixel formats) are constants below, and `command_format`,
//! `encoder_arguments` and `quality_from_constant_qp` hand them to the export command builders of the `ffmpeg`
//! module, which write the commands of the exports that do not go through a sink. This file is the one place
//! where a VideoToolbox name is written.

use std::time::Duration;

use super::ffmpeg_locator::{run_to_end, FFmpegLocator};
use super::video_sink::{matrix_name, megabits, FormatSubstitution, VideoSinkError, VideoSinkSettings};

/// Which VideoToolbox encoder [`super::VideoSinkKind::VideoToolboxPipe`] uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum VideoToolboxCodec {
    /// `hevc_videotoolbox`, 10-bit, 4:2:2 where the hardware takes it, else 4:2:0.
    #[default]
    Hevc,

    /// `h264_videotoolbox`: 8-bit 4:2:0 only.
    H264,

    /// `prores_videotoolbox`, profile 4444: full chroma. Needs the "mov" container.
    ProRes4444,

    /// `prores_videotoolbox`, profile 422 HQ: 4:2:2 10-bit. Needs the "mov" container.
    ProRes422Hq,
}

/// One encoder input format the sink can ask ffmpeg for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VideoToolboxFormat {
    /// ffmpeg's name of the encoder.
    pub(crate) encoder: &'static str,

    /// ffmpeg's name of the pixel format handed to the encoder.
    pub(crate) pixel_format: &'static str,

    /// The value of `-profile:v`.
    pub(crate) profile: &'static str,

    /// In words: "HEVC 4:2:2 10-bit".
    pub(crate) name: &'static str,

    /// True when the format keeps what the frames have: full chroma and ten bits.
    pub(crate) full_chroma_ten_bit: bool,
}

/// What the frames are, in the words of [`VideoToolboxFormat::name`].
pub(crate) const REQUESTED_FORMAT: &str = "HEVC 4:4:4 10-bit";

// ---- The names, as in the encoder help of FFmpeg 9.0.2 on a Mac. ----
//
// This is the one place for ffmpeg's names of the VideoToolbox encoders, their options, profiles and pixel
// formats. The sink below and the command builders of the `ffmpeg` module
// (`export_command_builder::add_video_encoder_arguments_for` with `EncoderPlatform::VideoToolbox`) take them from
// here, so a name that turns out wrong on a Mac is corrected here and nowhere else.

/// ffmpeg's name of the HEVC encoder of VideoToolbox.
pub(crate) const HEVC_ENCODER: &str = "hevc_videotoolbox";

/// ffmpeg's name of the H.264 encoder of VideoToolbox.
pub(crate) const H264_ENCODER: &str = "h264_videotoolbox";

/// ffmpeg's name of the ProRes encoder of VideoToolbox.
pub(crate) const PRORES_ENCODER: &str = "prores_videotoolbox";

/// The encoder option that allows (1) or forbids (0) Apple's software encoder.
pub(crate) const ALLOW_SOFTWARE_OPTION: &str = "-allow_sw";

/// The option of the constant quality, 1..100 (100 best).
pub(crate) const QUALITY_OPTION: &str = "-q:v";

/// `-profile:v` of 8-bit 4:2:0 HEVC.
pub(crate) const HEVC_PROFILE_MAIN: &str = "main";

/// `-profile:v` of 10-bit 4:2:0 HEVC.
pub(crate) const HEVC_PROFILE_MAIN_10: &str = "main10";

/// `-profile:v` of 10-bit 4:2:2 HEVC.
pub(crate) const HEVC_PROFILE_MAIN_422_10: &str = "main42210";

/// `-profile:v` of H.264.
pub(crate) const H264_PROFILE_HIGH: &str = "high";

/// `-profile:v` of ProRes 4444.
pub(crate) const PRORES_PROFILE_4444: &str = "4444";

/// `-profile:v` of ProRes 422 HQ.
pub(crate) const PRORES_PROFILE_422_HQ: &str = "hq";

/// 8-bit 4:2:0, three planes (what the command builders hand the HEVC encoder for an 8-bit export, as on Windows).
pub(crate) const PIXEL_FORMAT_420_8_PLANAR: &str = "yuv420p";

/// 8-bit 4:2:0, two planes.
pub(crate) const PIXEL_FORMAT_420_8: &str = "nv12";

/// 10-bit 4:2:0, two planes of 16-bit words.
pub(crate) const PIXEL_FORMAT_420_10: &str = "p010le";

/// 10-bit 4:2:2, two planes of 16-bit words.
pub(crate) const PIXEL_FORMAT_422_10: &str = "p210le";

/// 16-bit 4:2:2, two planes.
pub(crate) const PIXEL_FORMAT_422_16: &str = "p216le";

/// 10-bit 4:4:4, two planes of 16-bit words.
pub(crate) const PIXEL_FORMAT_444_10: &str = "p410le";

/// 16-bit 4:4:4, two planes.
pub(crate) const PIXEL_FORMAT_444_16: &str = "p416le";

/// The formats to try for a codec, the closest to 4:4:4 10-bit first.
pub(crate) fn candidate_formats(codec: VideoToolboxCodec) -> Vec<VideoToolboxFormat> {
    let format = |encoder, pixel_format, profile, name, full_chroma_ten_bit| VideoToolboxFormat { encoder, pixel_format, profile, name, full_chroma_ten_bit };
    match codec {
        VideoToolboxCodec::Hevc => vec![
            format(HEVC_ENCODER, PIXEL_FORMAT_422_10, HEVC_PROFILE_MAIN_422_10, "HEVC 4:2:2 10-bit", false),
            format(HEVC_ENCODER, PIXEL_FORMAT_420_10, HEVC_PROFILE_MAIN_10, "HEVC 4:2:0 10-bit", false),
        ],
        VideoToolboxCodec::H264 => vec![format(H264_ENCODER, PIXEL_FORMAT_420_8, H264_PROFILE_HIGH, "H.264 4:2:0 8-bit", false)],
        VideoToolboxCodec::ProRes4444 => vec![
            format(PRORES_ENCODER, PIXEL_FORMAT_444_10, PRORES_PROFILE_4444, "ProRes 4444 (4:4:4, from 10-bit)", true),
            format(PRORES_ENCODER, PIXEL_FORMAT_444_16, PRORES_PROFILE_4444, "ProRes 4444 (4:4:4, from 16-bit)", true),
        ],
        VideoToolboxCodec::ProRes422Hq => vec![
            format(PRORES_ENCODER, PIXEL_FORMAT_422_10, PRORES_PROFILE_422_HQ, "ProRes 422 HQ (4:2:2 10-bit)", false),
            format(PRORES_ENCODER, PIXEL_FORMAT_422_16, PRORES_PROFILE_422_HQ, "ProRes 422 HQ (4:2:2, from 16-bit)", false),
        ],
    }
}

/// The one format a command builder of the `ffmpeg` module asks for (those commands have no trial encode, so
/// there is no second choice).
///
/// - `ten_bit`: the export's bit depth is 10 (HEVC only; ProRes 422 HQ is always 10-bit, H.264 always 8-bit here).
/// - `full_chroma`: the export asks for 4:4:4 (HEVC only). VideoToolbox has no hardware HEVC 4:4:4 encoder, so
///   this is the first candidate of the sink: HEVC 4:2:2 10-bit.
pub(crate) fn command_format(codec: VideoToolboxCodec, ten_bit: bool, full_chroma: bool) -> VideoToolboxFormat {
    match codec {
        VideoToolboxCodec::Hevc if full_chroma => candidate_formats(codec)[0],
        VideoToolboxCodec::Hevc if ten_bit => candidate_formats(codec)[1],
        VideoToolboxCodec::Hevc => VideoToolboxFormat {
            encoder: HEVC_ENCODER,
            pixel_format: PIXEL_FORMAT_420_8_PLANAR,
            profile: HEVC_PROFILE_MAIN,
            name: "HEVC 4:2:0 8-bit",
            full_chroma_ten_bit: false,
        },
        VideoToolboxCodec::H264 | VideoToolboxCodec::ProRes4444 | VideoToolboxCodec::ProRes422Hq => candidate_formats(codec)[0],
    }
}

/// `-c:v ENCODER -allow_sw 0|1 -profile:v PROFILE`: the encoder of a format. With `allow_software` false it is
/// the hardware encoder or an error, never Apple's software encoder.
pub(crate) fn encoder_arguments(format: &VideoToolboxFormat, allow_software: bool) -> Vec<String> {
    ["-c:v", format.encoder, ALLOW_SOFTWARE_OPTION, if allow_software { "1" } else { "0" }, "-profile:v", format.profile]
        .iter()
        .map(|text| text.to_string())
        .collect()
}

/// VideoToolbox's constant quality (1..100, 100 best) for a run without a bit rate:
/// [`VideoSinkSettings::video_toolbox_quality`], else [`quality_from_constant_qp`].
pub(crate) fn quality_for(s: &VideoSinkSettings) -> i32 {
    s.video_toolbox_quality.unwrap_or_else(|| quality_from_constant_qp(s.constant_qp))
}

/// VideoToolbox's constant quality that gives the picture hevc_nvenc gives at a constant QP (or at the level of
/// `EncoderOptions::quality`, the same 0..51 scale where lower is better): 96.6 - 1.4 QP, rounded.
///
/// Measured 2026-11-30 (Apple M4 Pro, FFmpeg 9.1, against an RTX 5080, FFmpeg 7.1.1): the same two 10-bit
/// 4:2:0 clips were encoded by hevc_nvenc at constant QP 10..34 (the options of `ffmpeg_nvenc_arguments`) and by
/// hevc_videotoolbox at `-q:v` 30..90, and each QP was given the `-q:v` of equal PSNR against the lossless clip.
///
/// | QP | 10 | 14 | 18 | 22 | 26 | 30 | 34 |
/// | --- | --- | --- | --- | --- | --- | --- | --- |
/// | a camera MP4, 4096 x 2048 | 81.5 | 76.5 | 70.5 | 65.8 | 61.7 | 57.1 | 51.7 |
/// | a Cinema RAW export, 8192 x 4096 | 83.6 | 78.0 | 71.6 | 64.8 | 58.0 | 52.3 | 44.0 |
/// | this line | 83 | 77 | 71 | 66 | 60 | 55 | 49 |
///
/// The line is within 1.5 of both clips up to QP 22 and between them above. Not measured: QP below 10 and above
/// 34, and other Apple chips. For the same picture VideoToolbox wrote 1.3 to 1.7 times the bits of hevc_nvenc.
/// hevc_nvenc's `-cq` (the fast exports on Windows) is a little better than the constant QP of the same number:
/// on the MP4 clip `-cq` 18..30 matched `-q:v` 75..57, where this line says 71..55.
pub(crate) fn quality_from_constant_qp(constant_qp: i32) -> i32 {
    (966 - 14 * constant_qp + 5).div_euclid(10).clamp(1, 100)
}

/// ffmpeg's name of an H.273 colour primaries code, where it has one this sink writes.
fn primaries_name(code: i32) -> Option<&'static str> {
    match code {
        1 => Some("bt709"),
        5 => Some("bt470bg"),
        6 => Some("smpte170m"),
        9 => Some("bt2020"),
        11 => Some("smpte431"),
        12 => Some("smpte432"),
        _ => None,
    }
}

/// ffmpeg's name of an H.273 transfer characteristics code, where it has one this sink writes.
fn transfer_name(code: i32) -> Option<&'static str> {
    match code {
        1 => Some("bt709"),
        6 => Some("smpte170m"),
        13 => Some("iec61966-2-1"),
        14 => Some("bt2020-10"),
        16 => Some("smpte2084"),
        17 => Some("smpte428"),
        18 => Some("arib-std-b67"),
        _ => None,
    }
}

/// Refuses what no VideoToolbox encoder can do, before ffmpeg is asked.
pub(crate) fn check_settings(s: &VideoSinkSettings) -> Result<(), VideoSinkError> {
    if s.lossless {
        return Err(VideoSinkError::Sink(
            "VideoToolbox has no lossless encoder; ProRes 4444 (VideoSinkSettings.VideoToolboxCodec) is the closest it has.".to_string(),
        ));
    }

    let prores = matches!(s.video_toolbox_codec, VideoToolboxCodec::ProRes4444 | VideoToolboxCodec::ProRes422Hq);
    if prores && s.container_format != "mov" {
        return Err(VideoSinkError::Sink(format!(
            "ProRes needs a QuickTime file: the container format is \"{}\", \"mov\" is needed (VideoSinkSettings.ContainerFormat).",
            s.container_format
        )));
    }

    Ok(())
}

/// ffmpeg options for a VideoToolbox encoder that say what the settings say, as far as the encoder has a word for it.
pub(crate) fn video_toolbox_arguments(s: &VideoSinkSettings, format: &VideoToolboxFormat) -> Vec<String> {
    // -allow_sw 0: the hardware encoder or an error, never the software one.
    let mut a: Vec<String> = encoder_arguments(format, false);
    let mut add = |arguments: &[&str]| a.extend(arguments.iter().map(|text| text.to_string()));

    add(&["-pix_fmt", format.pixel_format]);
    let prores = format.encoder == PRORES_ENCODER;
    if !prores {
        // No B-frames: decode order = presentation order, as with the NVIDIA encoder.
        add(&["-g", &s.gop_frames.to_string(), "-bf", "0"]);
        if let Some(mbps) = s.bitrate_mbps {
            // The average bit rate and nothing else. Measured 2026-11-30 (Apple M4 Pro, FFmpeg 9.1):
            // - HEVC 8192 x 4096 4:2:2 at 200, 1000 and 2000 Mbit/s came out at 203.6, 1003 and 2013 over 5 s;
            //   the first half second alone is about 1.3 times the rate (the key frame), which is what a very
            //   short export shows.
            // - `-maxrate` cut a 50 Mbit/s request to 3.9 (HEVC) and 6.9 (H.264) Mbit/s, so it is not given.
            // - `-constant_bit_rate 1` hit the number more closely on an easy picture (47.6 against 34.9 of 50)
            //   but with a worse picture (PSNR 53.9 against 56.1 dB), so it is not used.
            add(&["-b:v", &megabits(mbps)]);
        } else {
            // Constant quality (Apple silicon has it; ffmpeg refuses it on Intel Macs, which are not a target).
            add(&[QUALITY_OPTION, &quality_for(s).to_string()]);
        }
    }

    add(&["-color_range", if s.full_range { "pc" } else { "tv" }, "-colorspace", matrix_name(s.matrix_coefficients)]);
    if let Some(name) = primaries_name(s.colour_primaries) {
        add(&["-color_primaries", name]);
    }

    if let Some(name) = transfer_name(s.transfer_characteristics) {
        add(&["-color_trc", name]);
    }

    // QuickTime and Apple's players want HEVC as "hvc1"; ffmpeg's own choice is "hev1".
    if format.encoder == HEVC_ENCODER && !s.mux_output_arguments.iter().any(|argument| argument == "-tag:v" || argument == "-vtag") {
        add(&["-tag:v", "hvc1"]);
    }

    a
}

/// The command of the trial encode: one grey picture of the real size through the encoder with the real options,
/// thrown away.
pub(crate) fn probe_arguments(s: &VideoSinkSettings, format: &VideoToolboxFormat) -> Vec<String> {
    let mut a: Vec<String> = ["-hide_banner", "-loglevel", "error", "-nostats", "-nostdin", "-f", "lavfi", "-i"].iter().map(|text| text.to_string()).collect();
    a.push(format!("color=c=gray:s={}x{}:r={}", s.width, s.height, s.frame_rate_text()));
    a.extend(["-frames:v".to_string(), "1".to_string(), "-an".to_string()]);
    a.extend(video_toolbox_arguments(s, format));
    a.extend(["-f".to_string(), "null".to_string(), "-".to_string()]);
    a
}

/// What [`choose_format`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ChosenFormat {
    pub(crate) format: VideoToolboxFormat,

    /// `Some` unless the format keeps full chroma and ten bits.
    pub(crate) substitution: Option<FormatSubstitution>,

    /// Which formats were tried before and what ffmpeg said to them; which settings have no VideoToolbox counterpart.
    pub(crate) notes: Vec<String>,
}

/// Tries the formats of the codec with a one-picture encode each and takes the first the hardware encoder accepts.
///
/// Fails with [`VideoSinkError::Sink`] when none is accepted (no VideoToolbox in this ffmpeg, no hardware
/// encoder for the size, ...), with ffmpeg's words.
pub(crate) fn choose_format(s: &VideoSinkSettings) -> Result<ChosenFormat, VideoSinkError> {
    check_settings(s)?;
    let program = FFmpegLocator::resolve(&s.ffmpeg_path);
    let mut refused: Vec<String> = Vec::new();
    for format in candidate_formats(s.video_toolbox_codec) {
        match run_to_end(&program, &probe_arguments(s, &format), Duration::from_secs(30)) {
            Err(error) => return Err(VideoSinkError::Sink(format!("ffmpeg (\"{}\") could not be started: {error}", s.ffmpeg_path))),
            Ok(None) => refused.push(format!("{} ({}, {}): the trial encode did not end within 30 s", format.name, format.encoder, format.pixel_format)),
            Ok(Some(run)) if run.exit_code != 0 => {
                refused.push(format!("{} ({}, {}): {}", format.name, format.encoder, format.pixel_format, run.errors.trim()));
            }
            Ok(Some(_)) => return Ok(chosen(s, format, refused)),
        }
    }

    Err(VideoSinkError::Sink(format!("No VideoToolbox hardware encoder took the frames. {}", refused.join(" | "))))
}

/// The result of a successful trial: the substitution in words, and the notes.
pub(crate) fn chosen(s: &VideoSinkSettings, format: VideoToolboxFormat, refused: Vec<String>) -> ChosenFormat {
    let substitution = (!format.full_chroma_ten_bit).then(|| FormatSubstitution {
        requested: REQUESTED_FORMAT.to_string(),
        used: format!("{} ({}, {})", format.name, format.encoder, format.pixel_format),
        reason: match s.video_toolbox_codec {
            VideoToolboxCodec::Hevc => {
                "VideoToolbox has no hardware HEVC 4:4:4 encoder; the chroma is reduced by ffmpeg's scaler. ProRes 4444 keeps it.".to_string()
            }
            VideoToolboxCodec::H264 => "the H.264 encoder of VideoToolbox is 8-bit 4:2:0.".to_string(),
            VideoToolboxCodec::ProRes4444 | VideoToolboxCodec::ProRes422Hq => "ProRes 422 HQ was asked for; it is a 4:2:2 format.".to_string(),
        },
    });
    let mut notes: Vec<String> = refused.into_iter().map(|reason| format!("not used: {reason}")).collect();
    if let Some(substitution) = &substitution {
        notes.push(format!("{} was asked for, {} is written: {}", substitution.requested, substitution.used, substitution.reason));
    }

    let prores = format.encoder == PRORES_ENCODER;
    let mut ignored: Vec<&str> = vec!["the preset"];
    if s.hevc_level_idc.is_some() {
        ignored.push("the HEVC level");
    }

    if s.vbv_buffer_megabits.is_some() {
        ignored.push("the rate-control buffer");
    }

    if s.max_bitrate_mbps.is_some() {
        ignored.push("the peak bit rate");
    }

    if prores {
        ignored.extend(["the key-frame distance", "the bit rate and the constant QP (the ProRes profile sets the rate)"]);
    } else if s.bitrate_mbps.is_none() {
        notes.push(format!("constant quality {} of 100 stands for constant QP {}", quality_for(s), s.constant_qp));
    }

    notes.push(format!("VideoToolbox has no counterpart for: {}", ignored.join(", ")));
    ChosenFormat { format, substitution, notes }
}
