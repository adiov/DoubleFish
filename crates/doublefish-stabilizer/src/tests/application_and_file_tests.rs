//! Port of modules/DoubleFish.Stabilizer/tests/DoubleFish.Stabilizer.Tests/ApplicationAndFileTests.cs.

use std::f64::consts::PI;

use super::dotnet_random::DotNetRandom;
use super::support::assert_equal_precision;
use crate::dotnet::cmath;
use crate::{
    motion_model, path_smoother, reference_cache_reader, stabilization_application,
    trajectory_comparison, trajectory_file, AppliedStabilization, AxisSigns, CorrectionStrength,
    FrameCorrection, FrameStatus, Mat3, SmoothingOptions, StabilizerConventions, StabilizerError,
    Trajectory,
};

const DEG: f64 = PI / 180.0;

fn sample(n: usize) -> Trajectory {
    let mut random = DotNetRandom::new(3);
    let mut v = || -> Vec<f64> { (0..n).map(|_| (random.next_double() - 0.5) * 4.0).collect() };
    let mut status = vec![FrameStatus::OK; n];
    status[5] = FrameStatus::FAILED;
    status[n - 1] = FrameStatus::DRIFT_ANCHOR | FrameStatus::LARGE_MOTION;
    // C# argument order: path pan, tilt, roll, then correction pan, tilt, roll.
    let (pp, pt, pr) = (v(), v(), v());
    let (cp, ct, cr) = (v(), v(), v());
    Trajectory::new(
        60000,
        1001,
        pp,
        pt,
        pr,
        Some(cp),
        Some(ct),
        Some(cr),
        CorrectionStrength::Standard,
        Some(status),
    )
    .unwrap()
}

/// A unique name in the temporary folder (C#: a GUID).
fn temp_path(name: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!(
        "doublefish-stab-tests-{}-{nanos}-{name}",
        std::process::id()
    ))
}

// ------------------------------------------------------------ application (note 06)

#[test]
fn correction_matrix_is_rz_minus_d2_rx_d1_ry_d0() {
    // note 06 2.2: S = Rz(-d2) * Rx(d1) * Ry(d0), angles in degrees; is = (d0, d1, -d2) * 1000 millidegrees.
    let t = Trajectory::new(
        60000,
        1001,
        vec![0.0],
        vec![0.0],
        vec![0.0],
        Some(vec![1.5]),
        Some(vec![-0.7]),
        Some(vec![2.2]),
        CorrectionStrength::Standard,
        None,
    )
    .unwrap();
    let c = stabilization_application::build(&t, None).unwrap().frames[0];
    assert_equal_precision(1500.0, c.is_lambda_millidegrees, 9);
    assert_equal_precision(-700.0, c.is_psi_millidegrees, 9);
    assert_equal_precision(-2200.0, c.is_roll_millidegrees, 9);
    let expected = Mat3::rz(-2.2 * DEG) * Mat3::rx(-0.7 * DEG) * Mat3::ry(1.5 * DEG);
    assert!((expected.transpose() * c.s).angle() < 1e-7);
    assert!(
        (expected.transpose() * stabilization_application::correction_matrix(1.5, -0.7, 2.2, None))
            .angle()
            < 1e-7
    );
}

#[test]
fn mask_is_the49_frame_mean_divided_by49_with_the_roll_sign_flip() {
    let n = 100usize;
    let (pan, tilt, roll) = (vec![2.0; n], vec![-1.0; n], vec![0.5; n]);
    let t = Trajectory::new(
        60000,
        1001,
        vec![0.0; n],
        vec![0.0; n],
        vec![0.0; n],
        Some(pan),
        Some(tilt),
        Some(roll),
        CorrectionStrength::Standard,
        None,
    )
    .unwrap();
    let applied = stabilization_application::build(&t, None).unwrap();
    let middle = applied.frames[50];
    assert_equal_precision(2000.0, middle.mask_pan_millidegrees, 9);
    assert_equal_precision(-1000.0, middle.mask_tilt_millidegrees, 9);
    // is_roll = -500; the mask averages MINUS is_roll -> +500 (note 06 3.2)
    assert_equal_precision(-500.0, middle.is_roll_millidegrees, 9);
    assert_equal_precision(500.0, middle.mask_roll_millidegrees, 9);
    // frame 0: only frames 0..24 exist (25 of 49): pulled towards zero
    assert_equal_precision(
        2000.0 * 25.0 / 49.0,
        applied.frames[0].mask_pan_millidegrees,
        9,
    );
    assert_equal_precision(
        2000.0 * 30.0 / 49.0,
        applied.frames[5].mask_pan_millidegrees,
        9,
    );
    assert_equal_precision(
        2000.0 * 25.0 / 49.0,
        applied.frames[n - 1].mask_pan_millidegrees,
        9,
    );
    let expected = Mat3::rz(0.5 * DEG) * Mat3::rx(-1.0 * DEG) * Mat3::ry(2.0 * DEG);
    assert!((expected.transpose() * middle.mk).angle() < 1e-7);
    // maxdev = max 2 * sqrt((a - mask_pan)^2 + (b - mask_tilt)^2): largest at the ends
    let (a, b): (f64, f64) = (
        2000.0 - 2000.0 * 25.0 / 49.0,
        -1000.0 + 1000.0 * 25.0 / 49.0,
    );
    assert_equal_precision(
        2.0 * (a * a + b * b).sqrt(),
        applied.maximum_deviation_millidegrees,
        6,
    );
    assert_eq!(
        FrameCorrection::IDENTITY,
        applied.for_source_frame(n as i64)
    );
    assert_eq!(FrameCorrection::IDENTITY, applied.for_source_frame(-1));
}

#[test]
fn mask_matches_reference_millidegree_bits_at_both_edges_and_in_the_interior() {
    const FRAMES: usize = 73;
    let (mut pan, mut tilt, mut roll) = (vec![0.0; FRAMES], vec![0.0; FRAMES], vec![0.0; FRAMES]);
    for i in 0..FRAMES as i32 {
        pan[i as usize] = (i % 5 - 2) as f64 * 0.087 * (i + 1) as f64 / 7.0;
        tilt[i as usize] = (i % 7 - 3) as f64 * -0.041 * (i + 3) as f64 / 11.0;
        roll[i as usize] = (i % 11 - 5) as f64 * 0.053 * (i + 2) as f64 / 13.0;
    }

    let trajectory = Trajectory::new(
        60000,
        1001,
        vec![0.0; FRAMES],
        vec![0.0; FRAMES],
        vec![0.0; FRAMES],
        Some(pan),
        Some(tilt),
        Some(roll),
        CorrectionStrength::None,
        None,
    )
    .unwrap();
    let result = stabilization_application::build(&trajectory, None).unwrap();
    // Recorded from EVUOptraDLL 1.11.0.5 at 0x18003bea0. The near-zero pan at frame 24
    // checks the floating-point summation order as well as the 49-frame bounds.
    let expected: [(usize, u64, u64, u64); 4] = [
        (
            0,
            0x40295D4B61C5C8C4,
            0x4013791CF8E02D9A,
            0xC019F58D0FAC687D,
        ),
        (
            24,
            0xBCF4E5E0A72F0539,
            0xC02DD1745D1745D2,
            0xC03676F5262DD096,
        ),
        (
            35,
            0x403EF1D1B9D7B25E,
            0x401DD1745D1745D4,
            0xC04218B7424F92B0,
        ),
        (
            72,
            0xC0195D4B61C5C8C9,
            0x402F2FF86697090A,
            0xC01C9F25600CDC25,
        ),
    ];
    for (index, pan_bits, tilt_bits, roll_bits) in expected {
        let frame = result.frames[index];
        assert_eq!(
            pan_bits,
            frame.mask_pan_millidegrees.to_bits(),
            "pan of frame {index}"
        );
        assert_eq!(
            tilt_bits,
            frame.mask_tilt_millidegrees.to_bits(),
            "tilt of frame {index}"
        );
        assert_eq!(
            roll_bits,
            frame.mask_roll_millidegrees.to_bits(),
            "roll of frame {index}"
        );
    }

    assert_eq!(
        0x40AE93462A4A1317u64,
        result.maximum_deviation_millidegrees.to_bits()
    );
}

fn jittery_camera(n: usize) -> (Vec<Mat3>, Trajectory) {
    let mut camera = vec![Mat3::IDENTITY; n];
    let (mut pan, mut tilt, mut roll) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for f in 0..n {
        let x = f as f64;
        let yaw = 0.9 * cmath::sin(x * 0.9) + 0.4 * cmath::sin(x * 2.1 + 1.0);
        let pitch = 0.7 * cmath::sin(x * 1.3 + 2.0) + 0.3 * cmath::sin(x * 2.9);
        let r = 0.8 * cmath::sin(x * 1.1 + 0.5);
        camera[f] = Mat3::ry(yaw * DEG) * Mat3::rx(pitch * DEG) * Mat3::rz(r * DEG);
        if f > 0 {
            let (p, t, rr) =
                motion_model::from_camera_increment(&(camera[f - 1].transpose() * camera[f]), None);
            pan[f] = pan[f - 1] + p;
            tilt[f] = tilt[f - 1] + t;
            roll[f] = roll[f - 1] + rr;
        }
    }

    (
        camera,
        Trajectory::from_path(60000, 1001, pan, tilt, roll).unwrap(),
    )
}

fn mean_frame_to_frame_angle(camera: &[Mat3], applied: Option<&AppliedStabilization>) -> f64 {
    let mut sum = 0.0;
    for f in 41..camera.len() - 40 {
        // world direction shown at output ray v: C_f * S_f * v (note 06: d = ... * S * v samples the camera)
        let a = applied.map_or(camera[f - 1], |applied| {
            camera[f - 1] * applied.frames[f - 1].s
        });
        let b = applied.map_or(camera[f], |applied| camera[f] * applied.frames[f].s);
        sum += (a.transpose() * b).angle() / DEG;
    }

    sum / (camera.len() - 81) as f64
}

fn stability_window_40() -> SmoothingOptions {
    SmoothingOptions {
        stability_half_window: Some(40),
        ..SmoothingOptions::default()
    }
}

#[test]
fn default_conventions_are_self_consistent_the_correction_steadies_the_view() {
    let (camera, path) = jittery_camera(400);
    let corrected = path_smoother::smooth(
        &path,
        CorrectionStrength::PrioritizeStability,
        Some(&stability_window_40()),
    )
    .unwrap();
    let raw = mean_frame_to_frame_angle(&camera, None);
    let stabilised = mean_frame_to_frame_angle(
        &camera,
        Some(&stabilization_application::build(&corrected, None).unwrap()),
    );
    assert!(raw > 0.5, "raw shake {raw}");
    assert!(
        stabilised < 0.06 * raw,
        "raw {raw} deg/frame, stabilised {stabilised} deg/frame"
    );
}

#[test]
fn a_wrong_sign_on_any_axis_makes_it_worse() {
    for (pan, tilt, roll) in [(-1.0, 1.0, -1.0), (1.0, -1.0, -1.0), (1.0, 1.0, 1.0)] {
        let (camera, path) = jittery_camera(400);
        let corrected = path_smoother::smooth(
            &path,
            CorrectionStrength::PrioritizeStability,
            Some(&stability_window_40()),
        )
        .unwrap();
        let wrong = StabilizerConventions {
            correction_to_is: AxisSigns::new(pan, tilt, roll),
            ..StabilizerConventions::DEFAULT
        };
        let raw = mean_frame_to_frame_angle(&camera, None);
        let stabilised = mean_frame_to_frame_angle(
            &camera,
            Some(&stabilization_application::build(&corrected, Some(&wrong)).unwrap()),
        );
        assert!(
            stabilised > 0.5 * raw,
            "raw {raw}, with a wrong sign {stabilised}"
        );
    }
}

// ------------------------------------------------------------ own cache format

#[test]
fn own_format_round_trips_exactly() {
    let t = sample(120);
    let mut bytes: Vec<u8> = Vec::new();
    trajectory_file::write_to(&mut bytes, &t).unwrap();
    assert_eq!(64 + 48 * t.frame_count() + t.frame_count(), bytes.len());
    assert_eq!(b"OV180STB", &bytes[..8]);
    let back = trajectory_file::from_bytes(&bytes).unwrap();
    assert_eq!(t.path_pan(), back.path_pan());
    assert_eq!(t.path_tilt(), back.path_tilt());
    assert_eq!(t.path_roll(), back.path_roll());
    assert_eq!(t.correction_pan(), back.correction_pan());
    assert_eq!(t.correction_tilt(), back.correction_tilt());
    assert_eq!(t.correction_roll(), back.correction_roll());
    assert_eq!(t.status(), back.status());
    assert_eq!(CorrectionStrength::Standard, back.strength());
    assert_eq!(60000, back.fps_numerator());
    assert_eq!(1001, back.fps_denominator());
}

#[test]
fn own_format_rejects_garbage() {
    assert!(matches!(
        trajectory_file::from_bytes(&[0u8; 100]),
        Err(StabilizerError::InvalidData(_))
    ));
    let mut bytes: Vec<u8> = Vec::new();
    trajectory_file::write_to(&mut bytes, &sample(120)).unwrap();
    assert!(matches!(
        trajectory_file::from_bytes(&bytes[..bytes.len() - 200]),
        Err(StabilizerError::InvalidData(_))
    ));
    bytes[8] = 9;
    assert!(matches!(
        trajectory_file::from_bytes(&bytes),
        Err(StabilizerError::InvalidData(_))
    ));
}

#[test]
fn csv_round_trips_and_six_column_files_are_read() {
    let t = sample(20);
    let folder = temp_path("csv");
    std::fs::create_dir_all(&folder).unwrap();
    let outcome = std::panic::catch_unwind(|| {
        let (own, six) = (folder.join("own.csv"), folder.join("six.csv"));
        trajectory_file::write_csv_file(&own, &t).unwrap();
        let back = trajectory_file::read_csv_file(&own, Some(60000), Some(1001)).unwrap();
        assert_eq!(t.path_roll(), back.path_roll());
        assert_eq!(t.correction_pan(), back.correction_pan());

        // the layout of the reference's temporary CSV: "{}, {}, {}, {}, {}, {}" per frame
        let new_line = if cfg!(windows) { "\r\n" } else { "\n" }; // File.WriteAllLines
        std::fs::write(
            &six,
            format!(
                "0.5, -0.25, 0.125, 10, 20, 30{new_line}1.5, -1.25, 1.125, 11, 21, 31{new_line}"
            ),
        )
        .unwrap();
        let from_six = trajectory_file::read_csv_file(&six, Some(60000), Some(1001)).unwrap();
        assert_eq!(2, from_six.frame_count());
        assert_eq!([0.5, 1.5], from_six.correction_pan());
        assert_eq!([0.125, 1.125], from_six.correction_roll());
        assert_eq!([10.0, 11.0], from_six.path_pan());
        assert_eq!([30.0, 31.0], from_six.path_roll());
    });
    std::fs::remove_dir_all(&folder).unwrap();
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

#[test]
fn single_precision_rounding_matches_float() {
    let t = sample(10).to_single_precision().unwrap();
    for v in t.path_pan() {
        assert_eq!(*v as f32 as f64, *v);
    }

    for v in t.correction_roll() {
        assert_eq!(*v as f32 as f64, *v);
    }
}

// ------------------------------------------------------------ reference cache reader (SYNTHESISED files only)

/// Payload exactly as note 05 section 6 describes it: int64 N, then N x 6 float64 (correction, then path), degrees.
fn synthesise_payload(t: &Trajectory) -> Vec<u8> {
    let n = t.frame_count();
    let mut payload = vec![0u8; 8 + 48 * n];
    payload[..8].copy_from_slice(&(n as i64).to_le_bytes());
    for i in 0..n {
        let six = [
            t.correction_pan()[i],
            t.correction_tilt()[i],
            t.correction_roll()[i],
            t.path_pan()[i],
            t.path_tilt()[i],
            t.path_roll()[i],
        ];
        for (k, value) in six.iter().enumerate() {
            let at = 8 + 48 * i + 8 * k;
            payload[at..at + 8].copy_from_slice(&(*value as f32 as f64).to_le_bytes());
            // float32 precision, note 05 4.1
        }
    }

    payload
}

#[test]
fn reference_payload_is_parsed() {
    let t = sample(1050).to_single_precision().unwrap();
    let payload = synthesise_payload(&t);
    assert_eq!(50408, payload.len()); // note 05 section 6: 8 + 48 x 1050
    let back =
        reference_cache_reader::read_payload(&payload, 60000, 1001, Some(0x10003), Some("Stab"))
            .unwrap();
    assert_eq!(t.correction_pan(), back.correction_pan());
    assert_eq!(t.correction_roll(), back.correction_roll());
    assert_eq!(t.path_tilt(), back.path_tilt());
    assert_eq!(CorrectionStrength::Standard, back.strength());
    assert_eq!(
        CorrectionStrength::PrioritizeStability,
        reference_cache_reader::read_payload(&payload, 60000, 1001, Some(0x10001), Some("Stab"))
            .unwrap()
            .strength()
    );
    assert!(matches!(
        reference_cache_reader::read_payload(
            &payload[..payload.len() - 1],
            60000,
            1001,
            None,
            Some("Stab")
        ),
        Err(StabilizerError::InvalidData(_))
    ));
}

#[test]
fn scan_finds_a_plain_tagged_payload_in_a_made_up_container() {
    for reversed_tag in [false, true] {
        // The real container layout is NOT known (obfuscated, not studied). This container is invented for the
        // test: junk, tag, version, payload, junk. It only proves the scanner, not compatibility with real files.
        let t = sample(300).to_single_precision().unwrap();
        let payload = synthesise_payload(&t);
        let mut file: Vec<u8> = Vec::new();
        let mut random = DotNetRandom::new(5);
        let mut junk = vec![0u8; 777];
        random.next_bytes(&mut junk);
        file.extend_from_slice(&junk);
        let mut tag = *b"Stab";
        if reversed_tag {
            tag.reverse();
        }

        file.extend_from_slice(&tag);
        file.extend_from_slice(&0x10003u32.to_le_bytes());
        file.extend_from_slice(&payload);
        file.extend_from_slice(&junk);

        let chunks = reference_cache_reader::scan(
            &file,
            60000,
            1001,
            Some(300),
            reference_cache_reader::DEFAULT_MINIMUM_UNTAGGED_FRAMES,
        )
        .unwrap();
        assert_eq!(1, chunks.len());
        let chunk = &chunks[0];
        assert_eq!(Some("Stab"), chunk.tag);
        assert_eq!(Some(0x10003u32), chunk.version);
        assert_eq!(777 + 8, chunk.payload_offset);
        assert_eq!(CorrectionStrength::Standard, chunk.native_strength);
        assert_eq!(t.path_pan(), chunk.trajectory.path_pan());
        assert_eq!(t.correction_tilt(), chunk.trajectory.correction_tilt());
    }
}

#[test]
fn an_obfuscated_looking_file_is_reported_not_guessed() {
    let mut noise = vec![0u8; 60000];
    DotNetRandom::new(9).next_bytes(&mut noise);
    assert!(reference_cache_reader::scan(
        &noise,
        60000,
        1001,
        None,
        reference_cache_reader::DEFAULT_MINIMUM_UNTAGGED_FRAMES
    )
    .unwrap()
    .is_empty());
    let file = temp_path("noise.EVUL");
    std::fs::write(&file, &noise).unwrap();
    let outcome = reference_cache_reader::read_file(
        &file,
        60000,
        1001,
        None,
        reference_cache_reader::DEFAULT_MINIMUM_UNTAGGED_FRAMES,
    );
    std::fs::remove_file(&file).unwrap();
    match outcome {
        Err(StabilizerError::InvalidData(message)) => {
            assert!(message.contains("obfuscated"), "{message}")
        }
        other => panic!("expected InvalidData, got {other:?}"),
    }
}

// ------------------------------------------------------------ comparison helper

#[test]
fn comparison_names_a_sign_error_and_measures_differences() {
    let n = 500usize;
    let pan: Vec<f64> = (0..n).map(|i| 5.0 * cmath::sin(i as f64 * 0.05)).collect();
    let tilt: Vec<f64> = (0..n).map(|i| 2.0 * cmath::cos(i as f64 * 0.03)).collect();
    let roll: Vec<f64> = (0..n)
        .map(|i| 1.5 * cmath::sin(i as f64 * 0.11 + 1.0))
        .collect();
    // b: roll sign flipped, tilt offset by a constant 0.3, pan with a known small error
    let pan_b: Vec<f64> = pan
        .iter()
        .enumerate()
        .map(|(i, v)| v + if i % 2 == 0 { 0.01 } else { -0.01 })
        .collect();
    let tilt_b: Vec<f64> = tilt.iter().map(|v| v + 0.3).collect();
    let roll_b: Vec<f64> = roll.iter().map(|v| -v).collect();
    let a = path_smoother::smooth(
        &Trajectory::from_path(60000, 1001, pan, tilt, roll).unwrap(),
        CorrectionStrength::PrioritizeStability,
        None,
    )
    .unwrap();
    let b = path_smoother::smooth(
        &Trajectory::from_path(60000, 1001, pan_b, tilt_b, roll_b).unwrap(),
        CorrectionStrength::PrioritizeStability,
        None,
    )
    .unwrap();

    let r = trajectory_comparison::compare(&a, &b).unwrap();
    assert_eq!(n as i32, r.frame_count);
    assert_equal_precision(0.01, r.path.pan.rms, 9);
    assert_equal_precision(0.01, r.path.pan.max, 9);
    assert_eq!(1, r.path.pan.best_sign);
    assert!(r.path.pan.correlation > 0.99999);
    assert_equal_precision(0.3, r.path.tilt.rms, 9);
    assert!(r.path.tilt.rms_offset_removed < 1e-6);
    assert_eq!(-1, r.path.roll.best_sign);
    assert!(r.path.roll.rms_with_best_sign < 1e-12);
    assert_equal_precision(-1.0, r.path.roll.correlation, 9);
    assert_equal_precision(-1.0, r.path.roll.gain, 9);
    assert_eq!(-1, r.correction.roll.best_sign);
    assert_eq!(-1, r.motion.roll.best_sign);
    assert_eq!(AxisSigns::new(1.0, 1.0, -1.0), r.best_path_signs());
    assert!(r
        .to_string()
        .contains("best-fit path signs (pan, tilt, roll): (+1, +1, -1)"));

    // applying the named signs to b makes it agree
    let fixed_up =
        trajectory_comparison::compare(&a, &b.with_path_signs(r.best_path_signs()).unwrap())
            .unwrap();
    assert!(fixed_up.path.roll.rms < 1e-12);
    assert!(fixed_up.correction.roll.rms < 1e-5);
}
