//! Port of tests/DoubleFish.Core.Tests/Color/LinearHqBayerTests.cs.

use crate::calibration::raw_calibration_tables::RawCalibrationTables;
use crate::color::linear_hq_bayer::LinearHqBayer;

fn identity_calibration() -> RawCalibrationTables {
    let identity: Vec<u16> = (0..16384).map(|code| code as u16).collect();
    RawCalibrationTables::new(identity.clone(), identity.clone(), identity.clone(), identity, Vec::new())
}

#[test]
fn applies_recorded_range_and_spatial_rounding_at_absolute_sensor_coordinates() {
    let source: [u16; 12] = [0, 743, 1024, 1056, 1056, 1056, 1300, 2000, 2048, 8192, 9709, 16383];
    let calibration = identity_calibration();
    let mut prepared = [0_u16; 12];

    let regular = LinearHqBayer::new(&calibration, 8000, 2162, 1353, false, false);
    regular.prepare_row(&source, &mut prepared, 23, 119);
    assert_eq!([0, 112, 511, 557, 559, 558, 907, 1906, 1973, 10749, 12921, 16383], prepared);

    let extended = LinearHqBayer::new(&calibration, 20478, 2162, 1353, false, false);
    extended.prepare_row(&source, &mut prepared, 23, 120);
    assert_eq!([0, 2, 512, 568, 569, 574, 1016, 2295, 2381, 13609, 16383, 16383], prepared);

    let mut slice = [0_u16; 7];
    extended.prepare_row(&source[2..2 + slice.len()], &mut slice, 25, 120);
    assert_eq!(prepared[2..9], slice);
}

#[test]
fn r6v_cpu_truncates_with_working_black_and_cuda_truncates_before_it() {
    let calibration = identity_calibration();
    let prepared = LinearHqBayer::new(&calibration, 20478, 1336, 2738, true, false);

    let codes: [u16; 8] = [1019, 1022, 1023, 1024, 1026, 1072, 9400, 16383];
    let mut cpu = [0_u16; 8];
    prepared.prepare_row(&codes, &mut cpu, 12, 119);
    assert_eq!([504, 512, 510, 515, 515, 600, 15823, 16383], cpu);
    assert_eq!(505, prepared.cuda_working_codes()[4 * 16384 + 1019]);
    assert_eq!(511, prepared.cuda_working_codes()[3 * 16384 + 1023]);
}

#[test]
fn original_r5_rounds_decoded_codes_before_selecting_nominal_dither() {
    let calibration = identity_calibration();
    let prepared = LinearHqBayer::new(&calibration, 10239, 1942, 1928, false, true);

    let codes: [u16; 12] = [0, 743, 1022, 1024, 1026, 1055, 1056, 1057, 1058, 2048, 8192, 16383];
    let mut cpu = [0_u16; 12];
    prepared.prepare_row(&codes, &mut cpu, 23, 119);
    assert_eq!([0, 231, 513, 515, 515, 543, 566, 546, 585, 1533, 14002, 15867], cpu);
    assert_eq!(3 * 7 * 4096, prepared.cuda_working_codes().len());
    assert_eq!(231, prepared.cuda_working_codes()[(7 + 2) * 4096 + 186]);
}
