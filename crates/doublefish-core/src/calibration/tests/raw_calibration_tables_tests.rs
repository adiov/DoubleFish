//! Port of tests/DoubleFish.Core.Tests/Calibration/RawCalibrationTablesTests.cs.
//!
//! Compiled with the `color` feature only, like the tables themselves.

use crate::calibration::raw_calibration_tables::RawCalibrationTables;
use crate::color::hq_noise_reduction;

#[test]
fn r5c_stabilization_with_local_table_uses_the_rendering_forward_map() {
    let reference = RawCalibrationTables::for_r5c_stabilization_with_rendering_forward();
    let rendering = RawCalibrationTables::for_r5c_rendering_response();
    let analysis = RawCalibrationTables::for_r5c_measured_response();

    assert_eq!(reference.forward(), rendering.forward());
    assert_eq!(reference.hq_bayer_working(), rendering.hq_bayer_working());
    assert_eq!(reference.inverse(), analysis.inverse());
    assert_eq!(reference.hq_working_to_linear(), analysis.hq_working_to_linear());
}

#[test]
fn requires_a_recognized_camera() {
    for bit_depth in [10, 12] {
        assert!(RawCalibrationTables::for_camera(None, bit_depth, false).is_none());
    }
}

#[test]
fn r5c_rendering_matches_measured_levels_independently_of_analysis() {
    let rendering = RawCalibrationTables::for_r5c_rendering_response();
    let analysis = RawCalibrationTables::for_r5c_measured_response();
    let forward = rendering.forward();
    for code in 0..=904_usize {
        assert_eq!((448 + (code + 2) / 4) as u16, forward[code]);
    }
    assert_eq!(675, forward[905]);
    assert_eq!(764, forward[1171]);
    assert_eq!(1340, forward[1941]);
    assert_eq!(8155, forward[3533]);
    assert_eq!(15029, forward[4009]);
    assert_eq!(16383, forward[4076]);
    let inverse = rendering.inverse();
    assert_eq!(904, inverse[674] >> 2);
    assert_eq!(954, inverse[690] >> 2);
    assert_eq!(4076, inverse[inverse.len() - 1] >> 2);
    assert_eq!(674, analysis.forward()[901]);
    assert_eq!(analysis.hq_working_to_linear(), rendering.hq_working_to_linear());

    let rendering_detail = RawCalibrationTables::for_r5c_rendering_detail();
    let detail = RawCalibrationTables::for_r5c_detail();
    assert!(rendering_detail.uses_r5c_detail_calibration());
    assert_eq!(rendering_detail.forward(), forward);
    assert_eq!(rendering_detail.hq_working_to_linear(), detail.hq_working_to_linear());
    let threshold = rendering_detail.hq_sharpening_threshold();
    assert_eq!(4, threshold[0]);
    assert_eq!(134, threshold[threshold.len() - 1]);
    for level in 1..threshold.len() {
        assert!(threshold[level - 1] <= threshold[level]);
    }
}

#[test]
fn generates_r5c_noise_retention_across_shadow_and_highlight_transitions() {
    let retention = hq_noise_reduction::create_r5c_retention();

    assert_eq!(178, retention[0][0]);
    assert_eq!(784, retention[0][32]);
    assert_eq!(1024, retention[0][512]);
    assert_eq!(925, retention[1][129]);
    assert_eq!(575, retention[1][256]);
    assert_eq!(831, retention[1][1023]);
    assert_eq!(523, retention[2][256]);
    assert_eq!(755, retention[2][1023]);
}
