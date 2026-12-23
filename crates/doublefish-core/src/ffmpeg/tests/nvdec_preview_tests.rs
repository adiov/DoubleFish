//! Not a port: the C# has no test of its in-process NVIDIA preview decode (`NvdecMp4Preview`,
//! `NvdecPreviewDecoder`) beyond `HevcPreviewPacketsTests`. These tests run the device preview on
//! an EOS R5 C dual-fisheye HEVC clip (`DOUBLEFISH_TEST_R5C_MP4_CLIP`) when the machine has an
//! NVIDIA decoder, and are skipped with a printed note otherwise.
//!
//! What they hold the device preview to is the software session: the kernel of the device
//! preview (`PreviewRgb24.cu`) repeats the integer colour conversion and the sampling of the
//! processor road, so the two give the same bytes. That was measured on the C# as well: its device
//! and software sessions gave equal frames, and both equal the frames of this port, on twelve clips
//! (compared with the independent decoder through [`sweep_of_a_folder`]).

use sha2::{Digest, Sha256};

use crate::api::{BuiltInColorTransform, ColorTransform, ConversionSettings, FactoryLensModel, MediaInfo, ProjectionMode, TrimRange};
use crate::calibration::{calibrated_settings, clip_calibration};
use crate::ffmpeg::nvdec_mp4_preview::FAIL_AT_FRAME;
use crate::ffmpeg::tests::ffmpeg_test_support;
use crate::ffmpeg::video_playback::VideoPlayback;
use crate::ffmpeg::{media_probe, Error};
use crate::gpu::ProcessorScope;
use crate::sink::tests::sink_test_support;
use crate::{CancellationToken, CancellationTokenSource, TimeSpan};

const MP4_CLIP_VARIABLE: &str = "DOUBLEFISH_TEST_R5C_MP4_CLIP";

/// The clip and its lens model, or `None` when it is not an EOS R5 C dual-fisheye HEVC clip.
fn probe_clip(clip: &str) -> Option<(MediaInfo, FactoryLensModel)> {
    let none = CancellationToken::none();
    let source = media_probe::probe(clip, &none).unwrap();
    let lens = clip_calibration::read(clip, &source, &none).unwrap().model?;
    (source.is_r5c_dual_fisheye_mp4(Some(&lens)) && source.video_codec == "hevc").then_some((source, lens))
}

/// The clip of the tests and its lens model, or `None` (with a printed note) when a test cannot run.
fn clip_or_skip(name: &str) -> Option<(MediaInfo, FactoryLensModel)> {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing(name) {
        return None;
    }

    let clip = crate::support::test_support::file_text(MP4_CLIP_VARIABLE);
    let Some(clip) = clip else {
        println!("{name} skipped: {MP4_CLIP_VARIABLE} names no clip.");
        return None;
    };
    let found = probe_clip(&clip);
    if found.is_none() {
        println!("{name} skipped: the configured clip is not an EOS R5 C dual-fisheye HEVC clip with a lens model.");
    }

    found
}

/// What a session shows.
#[derive(Clone)]
enum View {
    /// `VideoPlayback::open` with precise settings of this colour.
    Precise(ColorTransform),
    /// `VideoPlayback::open_source` as the two physical fisheye halves.
    NativeFisheye,
}

fn at_frame(source: &MediaInfo, index: f64) -> TimeSpan {
    TimeSpan::from_seconds(index / source.frame_rate_fps())
}

fn open(source: &MediaInfo, lens: &FactoryLensModel, view: &View, width: i32, range: &TrimRange, token: &CancellationToken) -> VideoPlayback {
    match view {
        View::Precise(color) => {
            let settings = ConversionSettings { color: color.clone(), ..calibrated_settings::create(source, lens, ProjectionMode::Precise).unwrap() };
            VideoPlayback::open(source, Some(&settings), range, width, token)
        }
        View::NativeFisheye => VideoPlayback::open_source(source, Some(lens), range, width, token, None, true),
    }
    .unwrap()
}

/// One session over the `count` frames from the time of frame `first`.
struct Session {
    /// `is_using_device_preview` before the first read.
    opened_on_device: bool,
    /// `is_using_device_preview` after the last read.
    ended_on_device: bool,
    width: i32,
    height: i32,
    /// The RGB24 bytes of each frame; empty for the frames listed as skipped, which are advanced
    /// over with an empty buffer.
    frames: Vec<Vec<u8>>,
}

fn read_session(source: &MediaInfo, lens: &FactoryLensModel, view: &View, width: i32, first: f64, count: usize, skipped: &[usize]) -> Session {
    let range = TrimRange::new(Some(at_frame(source, first)), Some(at_frame(source, first.ceil() + count as f64)));
    let mut playback = open(source, lens, view, width, &range, &CancellationToken::none());
    assert_eq!(first.ceil() as i64, playback.first_frame_index());
    let opened_on_device = playback.is_using_device_preview();
    let mut frames = Vec::new();
    for index in 0..count {
        let mut pixels = if skipped.contains(&index) { Vec::new() } else { vec![0_u8; (playback.width() * playback.height() * 3) as usize] };
        assert!(playback.read_next_frame(&mut pixels).unwrap(), "frame {index}");
        frames.push(pixels);
    }
    assert!(!playback.read_next_frame(&mut []).unwrap());
    assert!(!playback.read_next_frame(&mut []).unwrap());
    Session { opened_on_device, ended_on_device: playback.is_using_device_preview(), width: playback.width(), height: playback.height(), frames }
}

/// The same session on the processor (`CudaProgram.ProcessorScope(useCpu: true)` in the C#).
fn read_software_session(source: &MediaInfo, lens: &FactoryLensModel, view: &View, width: i32, first: f64, count: usize, skipped: &[usize]) -> Session {
    let _processor = ProcessorScope::new(true);
    let session = read_session(source, lens, view, width, first, count, skipped);
    assert!(!session.opened_on_device && !session.ended_on_device, "a session with the processor selected used the device");
    session
}

fn assert_same_frames(what: &str, actual: &[Vec<u8>], expected: &[Vec<u8>]) {
    assert_eq!(expected.len(), actual.len(), "{what}");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let different = actual.iter().zip(expected).filter(|(a, b)| a != b).count();
        assert!(actual.len() == expected.len() && different == 0, "{what}: frame {index} differs in {different} bytes");
    }
}

fn the_views() -> Vec<(&'static str, View, i32)> {
    let assist = |built_in| View::Precise(ColorTransform::from_built_in(built_in));
    vec![
        ("precise", View::Precise(ColorTransform::none()), 2048),
        ("precise4096", View::Precise(ColorTransform::none()), 4096),
        ("precise512", View::Precise(ColorTransform::none()), 512),
        ("fisheye", View::NativeFisheye, 1920),
        ("assistcinema", assist(BuiltInColorTransform::CanonLog3CinemaGamutViewAssist), 1024),
        ("assist709", assist(BuiltInColorTransform::CanonLog3Rec709ViewAssist), 1024),
        ("assist2020", assist(BuiltInColorTransform::CanonLog3Rec2020ViewAssist), 1024),
        ("assistpq", assist(BuiltInColorTransform::Bt2020PqToRec709), 1024),
        ("assisthlg", assist(BuiltInColorTransform::Bt2020HlgToRec709), 1024),
    ]
}

/// The device preview gives the frames of the software session, from the start of the clip and
/// after a seek between two frames, with a frame that is advanced over, for the precise projection
/// (plain and with each display assist), and for the physical fisheye view.
#[test]
fn device_preview_gives_the_frames_of_the_software_session() {
    let name = "device_preview_gives_the_frames_of_the_software_session";
    let Some((source, lens)) = clip_or_skip(name) else {
        return;
    };
    let _one_at_a_time = sink_test_support::gpu();
    let mut device_sessions = 0;
    for (label, view, width) in the_views() {
        for first in [0.0, 100.25] {
            let device = read_session(&source, &lens, &view, width, first, 4, &[1]);
            assert_eq!(device.opened_on_device, device.ended_on_device, "{label} at {first}: the device preview fell back");
            let software = read_software_session(&source, &lens, &view, width, first, 4, &[1]);
            assert_eq!((software.width, software.height), (device.width, device.height));
            assert_same_frames(&format!("{label} at {first} (device {})", device.opened_on_device), &device.frames, &software.frames);
            device_sessions += usize::from(device.opened_on_device);
            println!("{name}: {label} at {first}: {} x {}, on the device: {}", device.width, device.height, device.opened_on_device);
        }
    }

    if device_sessions == 0 {
        println!("{name}: no session used the device (no NVIDIA decoder for this clip here); only the software road ran.");
    }
}

/// Unlike the C#, which stops at 2048 pixels, wider pictures use the device too. A selected processor does not.
#[test]
fn device_preview_is_for_wide_pictures_too_and_an_unselected_processor() {
    let name = "device_preview_is_for_wide_pictures_too_and_an_unselected_processor";
    let Some((source, lens)) = clip_or_skip(name) else {
        return;
    };
    let _one_at_a_time = sink_test_support::gpu();
    let view = View::Precise(ColorTransform::none());
    let range = TrimRange::new(None, Some(at_frame(&source, 2.0)));
    let none = CancellationToken::none();
    let wide = open(&source, &lens, &view, 4096, &range, &none);
    assert!(wide.width() > 2048, "{}", wide.width());
    let wide_on_device = wide.is_using_device_preview();
    drop(wide);
    {
        let _processor = ProcessorScope::new(true);
        assert!(!open(&source, &lens, &view, 1024, &range, &none).is_using_device_preview());
    }
    let narrow_on_device = open(&source, &lens, &view, 1024, &range, &none).is_using_device_preview();
    assert_eq!(narrow_on_device, wide_on_device);
    println!("{name}: on the device: {narrow_on_device}");
}

/// When the device fails on the way, the session goes on in software at the frame the device
/// stopped at, and the caller sees the frames of an undisturbed session.
#[test]
fn a_failing_device_preview_resumes_in_software_at_the_same_frame() {
    let name = "a_failing_device_preview_resumes_in_software_at_the_same_frame";
    let Some((source, lens)) = clip_or_skip(name) else {
        return;
    };
    let _one_at_a_time = sink_test_support::gpu();
    for (label, view, width) in [("precise", View::Precise(ColorTransform::none()), 1024), ("fisheye", View::NativeFisheye, 1024)] {
        for first in [0.0_f64, 100.25] {
            let first_frame = first.ceil() as i64;
            let software = read_software_session(&source, &lens, &view, width, first, 5, &[3]);
            // At the first frame the software session takes the window of the device; later it gets
            // a window that starts at the frame.
            for failing in [0, 2, 3] {
                FAIL_AT_FRAME.with(|frame| frame.set(Some(first_frame + failing)));
                let session = read_session(&source, &lens, &view, width, first, 5, &[3]);
                FAIL_AT_FRAME.with(|frame| frame.set(None));
                if !session.opened_on_device {
                    println!("{name} skipped: no NVIDIA decoder for this clip here.");
                    return;
                }

                assert!(!session.ended_on_device, "{label} at {first}: the device preview did not fail at frame {failing}");
                assert_same_frames(&format!("{label} at {first}, failing at frame {failing}"), &session.frames, &software.frames);
            }
        }
    }
}

/// Cancelling the session's token ends a device session as it ends a software session.
#[test]
fn cancellation_ends_a_device_preview() {
    let name = "cancellation_ends_a_device_preview";
    let Some((source, lens)) = clip_or_skip(name) else {
        return;
    };
    let _one_at_a_time = sink_test_support::gpu();
    let cancellation = CancellationTokenSource::new();
    let mut playback = open(&source, &lens, &View::Precise(ColorTransform::none()), 1024, &TrimRange::WHOLE_CLIP, &cancellation.token());
    println!("{name}: on the device: {}", playback.is_using_device_preview());
    let mut pixels = vec![0_u8; (playback.width() * playback.height() * 3) as usize];
    assert!(playback.read_next_frame(&mut pixels).unwrap());
    assert!(playback.read_next_frame(&mut []).unwrap());
    cancellation.cancel();
    let outcome = playback.read_next_frame(&mut pixels);
    assert!(matches!(outcome, Err(Error::Cancelled)), "{outcome:?}");
    drop(playback);
}

/// Not run by default: the comparison of [`device_preview_gives_the_frames_of_the_software_session`]
/// for every EOS R5 C HEVC clip of the folder `DOUBLEFISH_TEST_R5C_MP4_FOLDER`. With
/// `DOUBLEFISH_NVDEC_HASHES` naming a file, it also writes one line per frame there (clip, view,
/// start, frame, road, SHA-256), for comparison with the C# reference.
#[test]
fn sweep_of_a_folder() {
    let name = "sweep_of_a_folder";
    let Some(folder) = std::env::var("DOUBLEFISH_TEST_R5C_MP4_FOLDER").ok().filter(|folder| !folder.is_empty()) else {
        println!("{name} skipped: runs with DOUBLEFISH_TEST_R5C_MP4_FOLDER naming a folder of clips.");
        return;
    };
    assert!(std::path::Path::new(&folder).is_dir(), "DOUBLEFISH_TEST_R5C_MP4_FOLDER must point to a fixture directory");
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing(name) {
        return;
    }

    let _one_at_a_time = sink_test_support::gpu();
    let mut clips: Vec<std::path::PathBuf> = std::fs::read_dir(&folder)
        .unwrap()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("mp4")))
        .collect();
    clips.sort();
    let mut lines = Vec::new();
    let hash = |bytes: &[u8]| -> String { Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect() };
    for (index, clip) in clips.into_iter().enumerate() {
        let case = index + 1;
        let file = clip.file_name().unwrap().to_string_lossy().into_owned();
        let Some((source, lens)) = probe_clip(&clip.to_string_lossy()) else {
            println!("{name}: case {case} is not an EOS R5 C dual-fisheye HEVC clip with a lens model.");
            continue;
        };
        for (label, view, width) in the_views() {
            for first in [0.0, 100.25] {
                let device = read_session(&source, &lens, &view, width, first, 4, &[1]);
                assert_eq!(device.opened_on_device, device.ended_on_device, "case {case} {label} at {first}: the device preview fell back");
                let software = read_software_session(&source, &lens, &view, width, first, 4, &[1]);
                assert_same_frames(&format!("case {case} {label} at {first}"), &device.frames, &software.frames);
                println!(
                    "{name}: case {case} {} x {} {} {:?}: {label} at {first}: {} x {}, on the device: {}",
                    source.width, source.height, source.pixel_format, source.color_range, device.width, device.height, device.opened_on_device
                );
                for (road, session) in [("device", &device), ("software", &software)] {
                    for (index, frame) in session.frames.iter().enumerate().filter(|(_, frame)| !frame.is_empty()) {
                        let on_device = road == "device" && session.opened_on_device;
                        lines.push(format!("{file} {label} {first} {index} {road} {on_device} {}", hash(frame)));
                    }
                }
            }
        }
    }

    if let Ok(path) = std::env::var("DOUBLEFISH_NVDEC_HASHES") {
        std::fs::write(path, lines.join("\n") + "\n").unwrap();
    }
}
