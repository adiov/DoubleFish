//! Not a port of a C# test file: the members of the stabilization that read a Cinema RAW Light
//! clip (`AutomaticStabilization.AnalyzeBothAsync` with `AnalyzeR5CAsync`, `TrackR5CFramesAsync`
//! and `TrackReducedPreviewAsync`, `StabilizationLuma`, `RawAnalysisFrameReader`), run against
//! in-memory stand-ins for the decoder and compared with the C# engine bit for bit.
//!
//! The C# classes behind the seams cannot be replaced in the C#, so its side
//! (command `stab-seams`) composes each member
//! from the members it calls, on the same synthetic frames: `StabilizationLuma.WriteLuma` on an
//! object without a decoder, `StabilizationAnalysis`, `HybridOpticalAnalysis`,
//! `RawAnalysisFrameReader.BuildProxy`, the private `TrackAsync`, `Smooth` and
//! `ApplyTrajectoryCorrection` through reflection, and the loop of `AnalyzeR5MarkIIAccuracyAsync`
//! copied word for word.
//!
//! The branches of `RawAnalysisFrameReader.ReadAsync` that have no session are checked against
//! `BuildProxy` (itself compared with the C# in `automatic_parallax`).

use std::path::PathBuf;
use std::sync::Arc;

use rayon::prelude::*;

use super::seam_fakes::{Calls, FakeDecoder, FakeFullDevelopment, FakeSessions};
use super::stabilization_chain_oracle_tests::{generate, gyro, model};
use super::stabilization_oracle::{hash, Comparison};
use crate::api::{FactoryLensModel, MediaInfo, Rational, StabilizationPath};
use crate::corrections::raw_analysis_frame_reader::{build_proxy, RawAnalysisFrameReader, LOG_SCALE};
use crate::corrections::stabilization_analysis::StabilizationAnalysis;
use crate::corrections::stabilization_luma::StabilizationLuma;
use crate::corrections::automatic_stabilization::{self, StabilizationDetectionMode, StabilizationStrength};
use crate::corrections::Error;
use crate::{CancellationToken, TimeSpan};

const WIDTH: i32 = 8192;
const HEIGHT: i32 = 4320;

fn data_file(test_name: &str) -> Option<PathBuf> {
    let path = crate::support::test_support::reference_dir()?.join("corrections/ffmpeg-pass/data/stab_seams.bin");
    if path.is_file() {
        Some(path)
    } else {
        println!("{test_name} skipped: stabilization seam reference missing.");
        None
    }
}

/// A developed frame: the synthetic luma of the chain oracle with another gain in each channel.
fn developed(frame: i32, disparity: i32) -> Vec<u16> {
    let luma = generate(frame, disparity);
    let mut rgb = vec![0_u16; 3 * luma.len()];
    rgb.par_chunks_mut(3).zip(luma.par_iter()).for_each(|(pixel, &luma)| {
        pixel[0] = (luma * 30000.0_f32) as i32 as u16;
        pixel[1] = (luma * 40000.0_f32) as i32 as u16;
        pixel[2] = (luma * 20000.0_f32) as i32 as u16;
    });
    rgb
}

/// A reduced developed frame: block noise that moves a little from frame to frame, another gain
/// in each channel.
fn reduced_frame(frame: i32, width: i32, height: i32) -> Vec<u16> {
    let mut rgb = Vec::with_capacity((3 * width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let u = (x + 50000 + 3 * frame) as u32;
            let v = (y + 50000 + frame / 2) as u32;
            let code = 3 * (hash(u / 9, v / 9) & 255) as i32 + (hash(u / 3 + 555, v / 3) & 255) as i32;
            rgb.extend_from_slice(&[(code * 8) as u16, (code * 16) as u16, (code * 4) as u16]);
        }
    }

    rgb
}

/// `AnalyzeBothAsync` without a detection mode, on the stand-ins.
fn analyze_both(
    source: &MediaInfo,
    lens: &crate::api::FactoryLensModel,
    progress: Option<&mut dyn FnMut(f64)>,
    cancellation_token: &CancellationToken,
    sessions: &FakeSessions<'_>,
) -> crate::corrections::Result<(Option<StabilizationPath>, Option<StabilizationPath>)> {
    automatic_stabilization::analyze_both_with_sessions(
        source,
        lens,
        StabilizationDetectionMode::PrioritizeSpeed,
        progress,
        cancellation_token,
        sessions,
    )
}

fn path(c: &mut Comparison, path: &StabilizationPath, what: &str) {
    c.integer(path.first_source_frame(), what);
    c.integer(i64::from(path.frame_count()), what);
    for frame in path.first_source_frame()..=path.last_source_frame() {
        let picture = path.get_correction(frame).unwrap();
        c.number(picture.yaw_degrees, what);
        c.number(picture.pitch_degrees, what);
        c.number(picture.roll_degrees, what);
        let mask = path.get_mask_correction(frame).unwrap();
        c.integer(i64::from(mask.is_some()), what);
        if let Some(mask) = mask {
            c.number(mask.yaw_degrees, what);
            c.number(mask.pitch_degrees, what);
            c.number(mask.roll_degrees, what);
        }
    }
}

#[test]
fn the_raw_members_of_the_stabilization_match_the_csharp_engine() {
    const TEST: &str = "the_raw_members_of_the_stabilization_match_the_csharp_engine";
    let Some(file) = data_file(TEST) else {
        return;
    };
    let mut c = Comparison::open(&file);
    let none = CancellationToken::none();
    let lens = model();

    // ---- AnalyzeBothAsync on an R5 C RAW clip ----
    {
        const FRAMES: i32 = 12;
        let source = MediaInfo {
            path: "seam.CRM".to_string(),
            width: WIDTH,
            height: HEIGHT,
            frame_rate: Rational::new(1, 1),
            duration: TimeSpan::from_seconds(f64::from(FRAMES)),
            video_codec: "craw".to_string(),
            bit_depth: 12,
            ..MediaInfo::default()
        };
        let calls = Calls::default();
        let mut sessions = FakeSessions::new(&calls);
        sessions.open_full = Box::new(|_, _, _| {
            Some(FakeFullDevelopment::new(WIDTH, HEIGHT, FRAMES, &calls, Box::new(|frame| Some(Arc::new(developed(frame as i32, 8))))))
        });
        let mut progress: Vec<f64> = Vec::new();
        let (standard, stability) =
            analyze_both(&source, &lens, Some(&mut |value| progress.push(value)), &none, &sessions)
                .unwrap();

        // The options of the C# for an RF 5.2mm lens on a clip without a recorded camera profile, except
        // `fuse`: this port takes the processor's arithmetic on the device too.
        assert_eq!(
            vec!["quick=false lens=false fuse=false r5c=true rendering=false bands=false forward=false".to_string()],
            calls.starting_with("full full ")
        );
        assert_eq!((0..i64::from(FRAMES)).map(|frame| frame.to_string()).collect::<Vec<_>>(), calls.starting_with("develop "));
        let mut expected_progress = vec![0.0];
        expected_progress.extend((1..FRAMES).map(|tracked| f64::from(tracked) / f64::from(FRAMES)));
        expected_progress.push(1.0);
        assert_eq!(expected_progress, progress);

        // The tracked path is not a result of the entry point: `TrackR5CFramesAsync` and the end
        // of `AnalyzeR5CAsync` once more, by themselves.
        {
            let mut reader = StabilizationLuma::try_open(&source, &none, Some(&lens), &sessions).unwrap().expect("a reader");
            let mut analysis = StabilizationAnalysis::new(&lens, source.frame_rate_fps()).unwrap();
            assert!(automatic_stabilization::track_r5c_frames(&mut reader, &mut analysis, None, &none).unwrap());
            let trajectory = automatic_stabilization::r5c_trajectory(&analysis, &source).unwrap();
            c.integer(trajectory.frame_count() as i64, "frames of the tracked path");
            for frame in 0..trajectory.frame_count() {
                c.number(trajectory.path_pan()[frame], "tracked pan");
                c.number(trajectory.path_tilt()[frame], "tracked tilt");
                c.number(trajectory.path_roll()[frame], "tracked roll");
            }
        }

        path(&mut c, &standard.expect("a Standard path"), "R5 C RAW, Standard");
        path(&mut c, &stability.expect("a Prioritize Stability path"), "R5 C RAW, Prioritize Stability");
    }

    // ---- StabilizationLuma.AnalyzeR5MarkIIAccuracyAsync ----
    {
        const FRAMES: i32 = 7;
        const STEP: i32 = 2;
        let source = MediaInfo {
            path: "seam.CRM".to_string(),
            width: WIDTH,
            height: HEIGHT,
            frame_rate: Rational::new(24000, 1001),
            duration: TimeSpan::from_seconds(1.0),
            video_codec: "craw".to_string(),
            bit_depth: 14,
            ..MediaInfo::default()
        };
        let measured: Vec<_> = (0..FRAMES).map(gyro).collect();
        let calls = Calls::default();
        let mut sessions = FakeSessions::new(&calls);
        sessions.open_full = Box::new(|_, _, _| {
            Some(FakeFullDevelopment::new(WIDTH, HEIGHT, FRAMES, &calls, Box::new(|frame| Some(Arc::new(developed(frame as i32, 8))))))
        });
        let mut progress: Vec<f64> = Vec::new();
        let trajectory = StabilizationLuma::analyze_r5_mark_ii_accuracy(
            &source,
            &lens,
            &measured,
            STEP,
            Some(&mut |value| progress.push(value)),
            &none,
            &sessions,
        )
        .unwrap()
        .expect("a trajectory");
        assert_eq!(
            vec!["quick=false lens=false fuse=true r5c=false rendering=false bands=false forward=false".to_string()],
            calls.starting_with("full full ")
        );
        assert_eq!(vec!["0", "2", "4", "6"], calls.starting_with("develop "));
        c.integer(trajectory.frame_count() as i64, "frames of the R5 Mark II trajectory");
        for frame in 0..trajectory.frame_count() {
            c.number(trajectory.path_pan()[frame], "R5 Mark II pan");
            c.number(trajectory.path_tilt()[frame], "R5 Mark II tilt");
            c.number(trajectory.path_roll()[frame], "R5 Mark II roll");
        }

        c.integer(progress.len() as i64, "R5 Mark II progress reports");
        for &value in &progress {
            c.number(value, "R5 Mark II progress");
        }

        // A clip whose frame count is not that of the recorded path, and one the decoder refuses.
        sessions.open_full = Box::new(|_, _, _| Some(FakeFullDevelopment::new(WIDTH, HEIGHT, FRAMES + 1, &calls, Box::new(|_| None))));
        assert!(StabilizationLuma::analyze_r5_mark_ii_accuracy(&source, &lens, &measured, STEP, None, &none, &sessions)
            .unwrap()
            .is_none());
        sessions.can_consider = false;
        assert!(StabilizationLuma::analyze_r5_mark_ii_accuracy(&source, &lens, &measured, STEP, None, &none, &sessions)
            .unwrap()
            .is_none());
    }

    // ---- AnalyzeBothAsync on another RAW clip: a reduced preview through RawAnalysisFrameReader ----
    {
        const REDUCED_WIDTH: i32 = 1024;
        const REDUCED_HEIGHT: i32 = 540;
        const FRAMES: i32 = 12;
        let native = lens.scale_to(4096, 2160).unwrap();
        let source = MediaInfo {
            path: "seam.CRM".to_string(),
            width: 4096,
            height: 2160,
            frame_rate: Rational::new(1, 1),
            duration: TimeSpan::from_seconds(f64::from(FRAMES)),
            video_codec: "craw".to_string(),
            bit_depth: 12,
            has_audio: false,
            ..MediaInfo::default()
        };
        let calls = Calls::default();
        let mut sessions = FakeSessions::new(&calls);
        sessions.open_full = Box::new(|_, settings, options| {
            assert!(settings.quick_development);
            (options.processing_scale == doublefish_crx::CrxScale::Quarter).then(|| {
                FakeFullDevelopment::new(
                    REDUCED_WIDTH,
                    REDUCED_HEIGHT,
                    FRAMES,
                    &calls,
                    Box::new(|frame| Some(Arc::new(reduced_frame(frame as i32, REDUCED_WIDTH, REDUCED_HEIGHT)))),
                )
            })
        });
        let mut progress: Vec<f64> = Vec::new();
        let (standard, stability) =
            analyze_both(&source, &native, Some(&mut |value| progress.push(value)), &none, &sessions)
                .unwrap();
        assert_eq!(
            vec!["full quarter quick=true lens=false fuse=false r5c=false rendering=false bands=false forward=false".to_string()],
            calls.all().into_iter().filter(|call| call.starts_with("full ")).collect::<Vec<_>>()
        );
        assert_eq!((0..i64::from(FRAMES)).map(|frame| frame.to_string()).collect::<Vec<_>>(), calls.starting_with("develop "));
        c.integer(i64::from(standard.is_some()), "the reduced preview has a result");
        c.integer(progress.len() as i64, "progress reports of the reduced preview");
        for &value in &progress {
            c.number(value, "progress of the reduced preview");
        }

        assert_eq!(standard.is_some(), stability.is_some());
        // `AnalyzeAsync` gives each of the two paths by itself.
        for (strength, both) in
            [(StabilizationStrength::Standard, &standard), (StabilizationStrength::PrioritizeStability, &stability)]
        {
            let mut single_progress: Vec<f64> = Vec::new();
            let single = automatic_stabilization::analyze_with_sessions(
                &source,
                &native,
                strength,
                Some(&mut |value| single_progress.push(value)),
                &none,
                &sessions,
            )
            .unwrap();
            assert_eq!(*both, single);
            assert_eq!(progress, single_progress);
        }

        if let (Some(standard), Some(stability)) = (standard, stability) {
            path(&mut c, &standard, "reduced preview, Standard");
            path(&mut c, &stability, "reduced preview, Prioritize Stability");
        }
    }

    c.finish(TEST);
}

#[test]
fn a_raw_clip_the_decoder_cannot_consider_has_no_path() {
    let none = CancellationToken::none();
    let lens = FactoryLensModel {
        source: crate::api::CalibrationSource::ClipMetadata,
        ..super::parallax_test_support::design_52mm()
    };
    let source = MediaInfo {
        path: "seam.CRM".to_string(),
        width: WIDTH,
        height: HEIGHT,
        frame_rate: Rational::new(1, 1),
        duration: TimeSpan::from_seconds(12.0),
        video_codec: "craw".to_string(),
        bit_depth: 12,
        ..MediaInfo::default()
    };
    // A clip `CanConsider` refuses, a session that does not open, a clip of one frame.
    let calls = Calls::default();
    let mut sessions = FakeSessions::new(&calls);
    sessions.can_consider = false;
    assert_eq!((None, None), analyze_both(&source, &lens, None, &none, &sessions).unwrap());
    assert_eq!(vec!["consider".to_string()], calls.all());
    sessions.can_consider = true;
    assert_eq!((None, None), analyze_both(&source, &lens, None, &none, &sessions).unwrap());
    sessions.open_full = Box::new(|_, _, _| Some(FakeFullDevelopment::new(WIDTH, HEIGHT, 1, &calls, Box::new(|_| None))));
    assert_eq!((None, None), analyze_both(&source, &lens, None, &none, &sessions).unwrap());
    assert!(calls.starting_with("develop ").is_empty());

    // A frame that cannot be developed ends the tracking quietly: no path.
    sessions.open_full = Box::new(|_, _, _| Some(FakeFullDevelopment::new(WIDTH, HEIGHT, 12, &calls, Box::new(|_| None))));
    let mut progress: Vec<f64> = Vec::new();
    let paths =
        analyze_both(&source, &lens, Some(&mut |value| progress.push(value)), &none, &sessions)
            .unwrap();
    assert_eq!((None, None), paths);
    assert_eq!(vec!["0".to_string()], calls.starting_with("develop "));
    assert_eq!(vec![0.0], progress);

    // A cancelled token.
    let cancelled = crate::CancellationTokenSource::new();
    cancelled.cancel();
    let error = analyze_both(&source, &lens, None, &cancelled.token(), &sessions).unwrap_err();
    assert!(error.is_cancelled());
}

#[test]
fn the_luma_reader_checks_its_plane_and_keeps_one_for_diagnostics() {
    const SMALL_WIDTH: i32 = 256;
    const SMALL_HEIGHT: i32 = 16;
    let none = CancellationToken::none();
    let source = MediaInfo {
        path: "seam.CRM".to_string(),
        width: SMALL_WIDTH,
        height: SMALL_HEIGHT,
        video_codec: "craw".to_string(),
        bit_depth: 12,
        ..MediaInfo::default()
    };
    let color =
        crate::color::raw_profile_lut::RawProfileLut::for_output(crate::api::RawColorSpace::Bt709, crate::api::RawGamma::CanonLog2)
            .unwrap();
    let luma_of = |frame: &[u16], fuse_luma: bool| {
        let mut luma = vec![0.0_f32; (SMALL_WIDTH * SMALL_HEIGHT) as usize];
        crate::corrections::stabilization_luma::write_luma(
            &color,
            crate::corrections::stabilization_luma::linear_bt709(),
            SMALL_WIDTH,
            SMALL_HEIGHT,
            frame,
            &mut luma,
            fuse_luma,
            &none,
        )
        .unwrap();
        luma
    };
    // The first of some random frames whose luma depends on the arithmetic (few samples do).
    let frame: Arc<Vec<u16>> = (0..1000_u32)
        .map(|salt| (0..3 * SMALL_WIDTH * SMALL_HEIGHT).map(|index| hash(index as u32, 77 + salt) as u16).collect::<Vec<u16>>())
        .find(|frame| luma_of(frame, false) != luma_of(frame, true))
        .map(Arc::new)
        .expect("a frame whose fused luma differs");
    let calls = Calls::default();
    // The luma weights are fused only for a session that fuses the camera matrix and only when the device
    // developed the frame.
    for (fuses, used_cuda) in [(false, true), (true, false), (true, true)] {
        let mut sessions = FakeSessions::new(&calls);
        let frames = Arc::clone(&frame);
        sessions.open_full = Box::new(move |_, _, _| {
            let frames = Arc::clone(&frames);
            let mut session = FakeFullDevelopment::new(
                SMALL_WIDTH,
                SMALL_HEIGHT,
                3,
                &Calls::default(),
                Box::new(move |index| (index != 2).then(|| Arc::clone(&frames))),
            );
            session.used_cuda = used_cuda;
            Some(session)
        });
        let mut reader = StabilizationLuma::try_open_with(&source, None, &none, false, false, fuses, &sessions).unwrap().expect("a reader");
        assert_eq!(3, reader.frame_count());
        assert_eq!(SMALL_WIDTH * SMALL_HEIGHT, reader.plane_length().unwrap());
        let mut short = vec![0.0_f32; (SMALL_WIDTH * SMALL_HEIGHT - 1) as usize];
        match reader.try_read_into(0, &mut short, &none) {
            Err(Error::Argument { message, parameter_name }) => {
                assert_eq!("The destination must hold one full luma plane.", message);
                assert_eq!("destination", parameter_name);
            }
            other => panic!("unexpected {other:?}"),
        }

        // The luma of the processor path, with the arithmetic of the developed frame.
        let expected = luma_of(&frame, fuses && used_cuda);
        let mut plane = vec![0.0_f32; expected.len()];
        assert!(reader.try_read_into(1, &mut plane, &none).unwrap());
        assert_eq!(expected, plane);
        assert_eq!(Some(expected.as_slice()), reader.try_read(0, &none).unwrap());
        assert_eq!(None, reader.try_read(2, &none).unwrap());
        assert!(!reader.try_read_into(2, &mut plane, &none).unwrap());
    }
}

#[test]
fn the_analysis_reader_falls_back_from_the_native_green_plane_to_the_developed_frame() {
    const WIDTH: i32 = 1600;
    const HEIGHT: i32 = 900;
    const DESIRED: i32 = 1280;
    let none = CancellationToken::none();
    let source = MediaInfo {
        path: "seam.CRM".to_string(),
        width: WIDTH,
        height: HEIGHT,
        frame_rate: Rational::new(25, 1),
        duration: TimeSpan::from_seconds(4.0),
        video_codec: "craw".to_string(),
        bit_depth: 12,
        ..MediaInfo::default()
    };
    // The reader of a clip without a session: 1280 x 720 from the whole frame (the clip is not
    // twice as wide as the analysis).
    let green: Arc<Vec<u16>> = Arc::new((0..1280 * 720).map(|index| hash(index as u32, 5) as u16).collect());
    let rgb: Arc<Vec<u16>> = Arc::new((0..3 * WIDTH * HEIGHT).map(|index| hash(index as u32, 6) as u16).collect());
    let rgb48: Arc<Vec<u8>> = Arc::new(rgb.iter().flat_map(|word| word.to_le_bytes()).collect());
    let decoder = |calls: &Calls, native: bool, dng: bool, green_fails: bool| {
        let (green, rgb48) = (Arc::clone(&green), Arc::clone(&rgb48));
        FakeDecoder {
            supports_native_bayer_analysis: native,
            supports_analysis_dng: dng,
            bayer_green_fails: green_fails,
            green: Box::new(move |_| Some(Arc::clone(&green))),
            // Its size is checked before the file is opened: the analysis is larger than half the frame.
            analysis_dng: "no-such-file.dng".to_string(),
            rgb48: Box::new(move |_| Some(Arc::clone(&rgb48))),
            calls: calls.clone(),
        }
    };
    let from_green = build_proxy(&green, 1280, 720, 1280, 720, 1, 0, &none, 16.0).unwrap();
    let from_rgb = build_proxy(&rgb, WIDTH, HEIGHT, 1280, 720, 3, 1, &none, LOG_SCALE).unwrap();
    assert_ne!(from_green, from_rgb);

    // The native green plane.
    let calls = Calls::default();
    let mut sessions = FakeSessions::new(&calls);
    sessions.open_decoder = Box::new(|| Some(decoder(&calls, true, true, false)));
    let mut reader = RawAnalysisFrameReader::open(&source, DESIRED, &none, &sessions).unwrap();
    assert_eq!((1280, 720, 100), (reader.width(), reader.height(), reader.frame_count()));
    assert_eq!(from_green, reader.read(7, &none).unwrap());
    assert_eq!(
        vec![
            "full quarter quick=true lens=false fuse=false r5c=false rendering=false bands=false forward=false",
            "full half quick=true lens=false fuse=false r5c=false rendering=false bands=false forward=false",
            "full full quick=true lens=false fuse=false r5c=false rendering=false bands=false forward=false",
            "decoder",
            "green 7 1280x720",
        ],
        calls.all()
    );

    // A green plane that fails once is not asked for again; the DNG is refused for its size, so
    // the frame is developed.
    let calls = Calls::default();
    let mut sessions = FakeSessions::new(&calls);
    sessions.open_decoder = Box::new(|| Some(decoder(&calls, true, true, true)));
    let mut reader = RawAnalysisFrameReader::open(&source, DESIRED, &none, &sessions).unwrap();
    assert_eq!(from_rgb, reader.read(7, &none).unwrap());
    assert_eq!(from_rgb, reader.read(8, &none).unwrap());
    assert_eq!(
        vec!["green 7 1280x720", "dng 7", "decode 7 quick=false half=false", "dng 8", "decode 8 quick=false half=false"],
        calls.all()[4..]
    );

    // Without the DNG tool the failure of the green plane is the caller's.
    let calls = Calls::default();
    let mut sessions = FakeSessions::new(&calls);
    sessions.open_decoder = Box::new(|| Some(decoder(&calls, true, false, true)));
    let mut reader = RawAnalysisFrameReader::open(&source, DESIRED, &none, &sessions).unwrap();
    assert!(matches!(reader.read(7, &none), Err(Error::Api(crate::api::Error::FFmpegFailed { .. }))));

    // Neither the green plane nor the DNG tool.
    let calls = Calls::default();
    let mut sessions = FakeSessions::new(&calls);
    sessions.open_decoder = Box::new(|| Some(decoder(&calls, false, false, false)));
    let mut reader = RawAnalysisFrameReader::open(&source, DESIRED, &none, &sessions).unwrap();
    assert_eq!(from_rgb, reader.read(3, &none).unwrap());
    assert_eq!(vec!["decode 3 quick=false half=false"], calls.all()[4..]);

    // A clip twice as wide as the analysis is developed at half its size.
    let wide = MediaInfo { width: 2 * WIDTH, height: 2 * HEIGHT, ..source.clone() };
    let calls = Calls::default();
    let mut sessions = FakeSessions::new(&calls);
    sessions.open_decoder = Box::new(|| Some(decoder(&calls, false, false, false)));
    let mut reader = RawAnalysisFrameReader::open(&wide, DESIRED, &none, &sessions).unwrap();
    assert_eq!((1280, 720), (reader.width(), reader.height()));
    assert_eq!(from_rgb, reader.read(3, &none).unwrap());
    assert_eq!(vec!["decode 3 quick=true half=true"], calls.all()[4..]);

    // No decoder on the machine.
    let calls = Calls::default();
    let sessions = FakeSessions::new(&calls);
    assert!(matches!(
        RawAnalysisFrameReader::open(&source, DESIRED, &none, &sessions),
        Err(Error::Api(crate::api::Error::FFmpegNotFound { .. }))
    ));

    // A session that cannot develop a frame.
    let calls = Calls::default();
    let mut sessions = FakeSessions::new(&calls);
    sessions.open_full = Box::new(|_, _, options| {
        (options.processing_scale == doublefish_crx::CrxScale::Half)
            .then(|| FakeFullDevelopment::new(800, 450, 90, &calls, Box::new(|_| None)))
    });
    let mut reader = RawAnalysisFrameReader::open(&source, DESIRED, &none, &sessions).unwrap();
    assert_eq!((800, 450, 90), (reader.width(), reader.height(), reader.frame_count()));
    match reader.read(0, &none) {
        Err(Error::InvalidData(message)) => assert_eq!("The RAW clip could not develop a frame for motion analysis.", message),
        other => panic!("unexpected {other:?}"),
    }
}
