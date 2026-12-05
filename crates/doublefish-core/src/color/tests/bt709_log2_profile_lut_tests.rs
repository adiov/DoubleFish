//! Port of tests/DoubleFish.Core.Tests/Color/Bt709Log2ProfileLutTests.cs.

use std::sync::Arc;

use super::temporary_directory::TemporaryDirectory;
use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state;
use crate::color::raw_profile_lut::test_support::{assert_distances, r5c_output, sample, sha256_hex};
use crate::color::raw_profile_lut::RawProfileLut;

#[test]
fn local_r5c_analysis_table_validates_the_file_and_reads_little_endian_words() {
    let directory = TemporaryDirectory::new();
    let path = directory.file_text("analysis.bin");
    let expected = RawProfileLut::LOCAL_R5C_STABILIZATION_TABLE_SHA256;
    assert!(RawProfileLut::read_local_r5c_table(&path, expected, false, None).is_none());

    std::fs::write(&path, [0_u8]).unwrap();
    assert!(RawProfileLut::read_local_r5c_table(&path, expected, false, None).is_none());

    let mut bytes = vec![0_u8; RawProfileLut::NODE_WORDS * size_of::<u16>()];
    let length = bytes.len();
    bytes[0] = 0x34;
    bytes[1] = 0x12;
    bytes[length - 2] = 0x78;
    bytes[length - 1] = 0x56;
    std::fs::write(&path, &bytes).unwrap();
    assert!(RawProfileLut::read_local_r5c_table(&path, expected, false, None).is_none());

    let hash = sha256_hex(&bytes);
    let table = RawProfileLut::read_local_r5c_table(&path, &hash, false, None).expect("the file verifies");
    assert_eq!(0x1234, table.worker_tables().0[0]);
    assert_eq!(0x5678, *table.worker_tables().0.last().unwrap());
}

#[test]
fn r5c_rendering_approximates_held_shadow_colors() {
    let _state = test_state::shared();
    for (red, green, blue, measured_red, measured_green, measured_blue, tolerance) in
        [(1755_u16, 6080_u16, 1441_u16, 5910, 6244, 5915, 70), (3563, 6080, 4111, 5890, 6112, 6015, 24)]
    {
        let output = sample(&r5c_output(RawColorSpace::Bt709, RawGamma::CanonLog2), red, green, blue);

        assert_distances(output, [measured_red, measured_green, measured_blue], tolerance);
    }
}

#[test]
fn r5c_rendering_preserves_the_neutral_axis_and_keeps_a_separate_analysis_transform() {
    let _state = test_state::shared();
    let rendering = r5c_output(RawColorSpace::Bt709, RawGamma::CanonLog2);
    let generic = RawProfileLut::for_output(RawColorSpace::Bt709, RawGamma::CanonLog2).unwrap();
    let analysis = RawProfileLut::for_r5c_stabilization();

    assert!(!Arc::ptr_eq(&generic, &rendering));
    assert!(!Arc::ptr_eq(&analysis, &rendering));
    assert!(Arc::ptr_eq(&RawProfileLut::for_r5_mark_ii_accuracy(), &analysis));
    assert!(!rendering.worker_tables().1);
    assert!(rendering.worker_tables().2.is_none());

    for i in (0..=i32::from(u16::MAX)).step_by(31) {
        let input = i as u16;
        let expected = sample(&generic, input, input, input);
        let actual = sample(&rendering, input, input, input);
        assert!(expected == actual, "Neutral input {i} changed.");
    }
}