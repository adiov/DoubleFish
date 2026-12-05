//! Port of tests/DoubleFish.Core.Tests/Calibration/StabilizationPathTests.cs.

use crate::api::{Error, Rotation, StabilizationPath};

#[test]
fn stabilization_gates_ten_seconds_at_the_nominal_frame_rate() {
    use crate::api::{MediaInfo, Rational};
    use crate::corrections::automatic_stabilization;
    use crate::TimeSpan;

    // (numerator, denominator, boundary)
    for (numerator, denominator, boundary) in [(30_000, 1001, 300), (60_000, 1001, 600), (25, 1, 250)] {
        let media = MediaInfo {
            path: "sample.mp4".to_string(),
            width: 3840,
            height: 2160,
            frame_rate: Rational::new(numerator, denominator),
            duration: TimeSpan::from_seconds(f64::from(boundary) * denominator as f64 / numerator as f64),
            video_codec: "hevc".to_string(),
            pixel_format: "yuv420p10le".to_string(),
            bit_depth: 10,
            has_audio: false,
            ..MediaInfo::default()
        };
        assert!(!automatic_stabilization::has_enough_footage(&media));
        assert!(automatic_stabilization::has_enough_footage(&MediaInfo {
            duration: TimeSpan::from_seconds(f64::from(boundary + 1) * denominator as f64 / numerator as f64),
            ..media.clone()
        }));
    }
}

#[test]
#[allow(unused_assignments)] // the C# changes its array to show that the path holds a copy
fn keeps_corrections_indexed_by_source_frame() {
    let second = Rotation::new(1.0, 0.0, 0.0);
    let mut analyzed = [Rotation::NONE, second, Rotation::new(4.0, -2.0, 0.0)];
    let path = StabilizationPath::new(410, &analyzed, None).unwrap();
    analyzed[1] = Rotation::NONE;

    assert_eq!(410, path.first_source_frame());
    assert_eq!(412, path.last_source_frame());
    assert_eq!(3, path.frame_count());
    assert_eq!(second, path.get_correction(411).unwrap());
    assert_eq!(None, path.get_mask_correction(411).unwrap());
    assert!(matches!(path.get_correction(409), Err(Error::ArgumentOutOfRange { .. })));
    assert!(matches!(path.get_correction(413), Err(Error::ArgumentOutOfRange { .. })));
}

#[test]
#[allow(unused_assignments)]
fn keeps_separate_mask_rotations_indexed_by_source_frame() {
    let picture = Rotation::new(1.0, 0.0, 0.0);
    let mask = Rotation::new(0.0, 2.0, 0.0);
    let mut masks = [Rotation::NONE, mask];
    let path = StabilizationPath::new(410, &[Rotation::NONE, picture], Some(&masks)).unwrap();
    masks[1] = Rotation::NONE;

    assert_eq!(picture, path.get_correction(411).unwrap());
    assert_eq!(Some(mask), path.get_mask_correction(411).unwrap());
    assert!(matches!(path.get_mask_correction(412), Err(Error::ArgumentOutOfRange { .. })));
    assert!(matches!(StabilizationPath::new(0, &[Rotation::NONE], Some(&masks)), Err(Error::Argument { .. })));
}

#[test]
fn refuses_invalid_analysis_results() {
    assert!(matches!(StabilizationPath::new(0, &[], None), Err(Error::Argument { .. })));
    assert!(matches!(
        StabilizationPath::new(0, &[Rotation::new(0.0, f64::NAN, 0.0)], None),
        Err(Error::Argument { .. })
    ));
    assert!(matches!(
        StabilizationPath::new(i64::MAX, &[Rotation::NONE, Rotation::NONE], None),
        Err(Error::Argument { .. })
    ));
    assert!(matches!(StabilizationPath::new(-1, &[Rotation::NONE], None), Err(Error::ArgumentOutOfRange { .. })));
}
