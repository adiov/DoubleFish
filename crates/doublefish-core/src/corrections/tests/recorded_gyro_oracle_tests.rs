//! Not a port of a C# test file: `EosMovieGyro` on recorded clips, `HybridGyroTrajectory` over
//! the recorded paths and `AutomaticStabilization.ApplyTrajectoryCorrection` of the results,
//! compared with the C# engine bit for bit.
//!
//! The external cases include an EOS R50 V movie with a
//! `cndm` track and an EOS R5 Mark II Cinema RAW Light clip with a `CTMD` track. The C# side
//! (`Gyro.cs` of the oracle project, see `stabilization_oracle`) probed each clip, wrote what the
//! probe found as text and the values as 64-bit words. Each entry in the external gyro-cases.json
//! list requires its recording and both reference files.

use std::collections::HashMap;

use super::stabilization_oracle::{self, hash, Comparison};
use crate::api::{MediaInfo, Rational};
use crate::corrections::automatic_stabilization::{
    apply_trajectory_correction, hybrid_smoothing, hybrid_step, StabilizationDetectionMode, StabilizationStrength,
};
use crate::corrections::eos_movie_gyro;
use crate::corrections::hybrid_gyro_trajectory::HybridGyroTrajectory;
use crate::corrections::image_motion_fit::Angles;
use crate::{CancellationToken, TimeSpan};

/// A small deterministic angle offset in radians, standing in for the difference an optical fit finds.
fn offset(frame: i32, salt: u32) -> Angles {
    let part = |salt: u32| f64::from((hash(frame as u32, salt) & 255) as i32 - 128);
    Angles::from_degrees(part(salt) / 25600.0, part(salt + 1) / 25600.0, part(salt + 2) / 51200.0)
}

fn compare_clip(case: &std::path::Path, index: usize) {
    let info_path = case.with_extension("txt");
    let data_path = case.with_extension("bin");
    let text = std::fs::read_to_string(info_path).expect("the oracle file can be read");
    let info: HashMap<&str, &str> = text.lines().filter_map(|line| line.split_once('=')).collect();
    let number = |key: &str| info[key].parse::<i64>().expect("a number");
    let path = info["path"];
    assert_eq!(std::fs::metadata(path).expect("read configured gyro recording").len() as i64, number("length"));

    let source = MediaInfo {
        path: path.to_string(),
        width: number("width") as i32,
        height: number("height") as i32,
        frame_rate: Rational::new(number("rate_numerator"), number("rate_denominator")),
        duration: TimeSpan::from_ticks(number("duration_ticks")),
        video_codec: info["video_codec"].to_string(),
        pixel_format: info["pixel_format"].to_string(),
        bit_depth: number("bit_depth") as i32,
        ..MediaInfo::default()
    };
    let none = CancellationToken::none();
    assert_eq!(
        number("has_samples") == 1,
        eos_movie_gyro::has_samples(&source, Some(info["camera"]), &none).unwrap(),
        "HasSamplesAsync of case {index}"
    );
    assert!(!eos_movie_gyro::has_samples(&source, Some("EOS R5 C"), &none).unwrap());
    assert!(!eos_movie_gyro::has_samples(&source, None, &none).unwrap());

    let measured = eos_movie_gyro::try_read_path(&source, &none).unwrap().expect("a recorded path");
    let mut c = Comparison::open(&data_path);
    c.integer(measured.len() as i64, "frames");
    assert_eq!(number("frames"), measured.len() as i64);
    for value in &measured {
        c.single(value.x, "recorded pan");
        c.single(value.y, "recorded tilt");
        c.single(value.z, "recorded roll");
    }

    for detection in [StabilizationDetectionMode::PrioritizeSpeed, StabilizationDetectionMode::PrioritizeAccuracy] {
        let step = hybrid_step(detection, source.frame_rate_fps());
        c.integer(i64::from(step), "step");
        let mut motion = HybridGyroTrajectory::start_recording(&measured, source.frame_rate, step, &none).unwrap();
        let r#final = measured.len() as i32 - 1;
        let drift = 4 * step;
        let mut first = 0;
        while first < r#final {
            let last = first + step.min(r#final - first);
            let gyro = motion.debiased_interval_angle(first, last).unwrap();
            c.angles(gyro, "debiased interval");
            motion.add_optical_fit(last, gyro + offset(last, 10)).unwrap();
            c.angles(motion.fused_interval_angle(first, last).unwrap(), "fused interval");
            if last % drift == 0 {
                let fused = motion.fused_interval_angle(last - drift, last).unwrap();
                c.angles(fused, "fused long interval");
                motion.apply_long_fit(last - drift, last, fused + offset(last, 20)).unwrap();
            }

            first = last;
        }

        let trajectory = motion.to_trajectory().unwrap();
        c.integer(trajectory.frame_count() as i64, "trajectory frames");
        for frame in 0..trajectory.frame_count() {
            c.number(trajectory.path_pan()[frame], "trajectory pan");
            c.number(trajectory.path_tilt()[frame], "trajectory tilt");
            c.number(trajectory.path_roll()[frame], "trajectory roll");
        }

        for strength in [StabilizationStrength::Standard, StabilizationStrength::PrioritizeStability] {
            let path = apply_trajectory_correction(&trajectory, strength, &none, Some(&hybrid_smoothing())).unwrap();
            c.integer(i64::from(path.frame_count()), "path frames");
            for frame in 0..i64::from(path.frame_count()) {
                let picture = path.get_correction(frame).unwrap();
                let mask = path.get_mask_correction(frame).unwrap().expect("a mask rotation");
                c.number(picture.yaw_degrees, "picture yaw");
                c.number(picture.pitch_degrees, "picture pitch");
                c.number(picture.roll_degrees, "picture roll");
                c.number(mask.yaw_degrees, "mask yaw");
                c.number(mask.pitch_degrees, "mask pitch");
                c.number(mask.roll_degrees, "mask roll");
            }
        }
    }

    c.finish(&format!("recorded gyro case {index} ({} frames)", measured.len()));
}

#[test]
fn recorded_gyro_paths_and_their_trajectories_match_the_csharp_engine() {
    const TEST: &str = "recorded_gyro_paths_and_their_trajectories_match_the_csharp_engine";
    let Some(cases) = stabilization_oracle::data_file(TEST, "gyro-cases.json") else {
        return;
    };
    let names: Vec<String> = serde_json::from_slice(&std::fs::read(&cases).expect("read gyro case list")).expect("list of gyro references");
    assert!(!names.is_empty(), "expected at least one gyro reference");
    for (index, name) in names.iter().enumerate() {
        compare_clip(&cases.parent().unwrap().join(name), index + 1);
    }
}
