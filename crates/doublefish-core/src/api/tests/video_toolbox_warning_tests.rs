//! Not a port: the warning that the hardware H.265 encoder of a Mac has no 4:4:4 (first seen as a silent
//! 4:2:2 file in the macOS check of 2026-11-30).

use crate::api::{EncoderOptions, VideoCodec};

fn hardware_444() -> EncoderOptions {
    EncoderOptions { codec: VideoCodec::H265Nvenc, bit_depth: 10, hevc444: true, ..EncoderOptions::default() }
}

#[test]
fn a_444_request_to_the_hardware_encoder_is_warned_about_on_a_mac_only() {
    let on_mac = hardware_444().validate_for(true);
    assert_eq!(1, on_mac.len(), "{on_mac:?}");
    assert!(!on_mac[0].is_error());
    assert_eq!("Hevc444", on_mac[0].field);
    assert!(on_mac[0].message.contains("4:2:2 10 bit"), "{}", on_mac[0].message);

    assert!(hardware_444().validate_for(false).is_empty());
}

#[test]
fn other_requests_get_no_such_warning() {
    let software = EncoderOptions { codec: VideoCodec::H265, ..hardware_444() };
    assert!(software.validate_for(true).is_empty());

    let subsampled = EncoderOptions { hevc444: false, ..hardware_444() };
    assert!(subsampled.validate_for(true).is_empty());

    // An invalid 4:4:4 request keeps its error and gets no second line.
    let eight_bit = EncoderOptions { bit_depth: 8, ..hardware_444() };
    let problems = eight_bit.validate_for(true);
    assert_eq!(1, problems.len(), "{problems:?}");
    assert!(problems[0].is_error());
}

#[test]
fn validate_is_validate_for_this_system() {
    assert_eq!(hardware_444().validate_for(cfg!(target_os = "macos")), hardware_444().validate());
}
