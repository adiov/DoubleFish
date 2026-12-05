//! Port of tests/DoubleFish.Core.Tests/Calibration/RawLensProfileTests.cs.

use crate::calibration::raw_lens_profile::RawLensProfile;
use crate::support::test_support::assert_equal_precision;

fn put_word(packet: &mut [u8], offset: usize, value: u16) {
    packet[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

#[test]
fn reads_the_wider_lens_packet_and_checks_its_profile_bounds() {
    let mut packet = vec![0_u8; 0x442];
    put_word(&mut packet, 0, 0x5002);
    put_word(&mut packet, 0x184, 4400);
    put_word(&mut packet, 0x1e6, 2);
    put_word(&mut packet, 0x1ec, 8191);
    put_word(&mut packet, 0x1ee, 7000);
    put_word(&mut packet, 0x2d4, 850);
    put_word(&mut packet, 0x3b8, 0x4000);
    put_word(&mut packet, 0x3ba, 0x4010);
    put_word(&mut packet, 0x3e6, 0x4000);
    put_word(&mut packet, 0x3e8, 0x3fe0);
    put_word(&mut packet, 0x416, 850);

    let profile = RawLensProfile::try_read(&packet).expect("a lens profile");
    let radius = 850.0 * 21.635 / (4095.0 * profile.pitch_millimetres());
    assert_equal_precision(8191.0 / 7000.0, profile.get_illumination_gain(radius), 9);
    let (red, blue) = profile.get_chromatic_shifts_pixels(radius);
    assert!(red > 0.0);
    assert_equal_precision(-2.0 * red, blue, 9);
    assert!(RawLensProfile::try_read(&packet[..0x300]).is_none());
}

#[test]
fn parses_packet_and_interpolates_in_the_physical_lens_radius() {
    let mut packet = vec![0_u8; 1500];
    put_word(&mut packet, 0, 0x3061);
    put_word(&mut packet, 0x20, 4400);
    put_word(&mut packet, 0x80, 2);
    put_word(&mut packet, 0x82, 2);
    put_word(&mut packet, 0x86, 8191);
    put_word(&mut packet, 0x88, 4096);
    put_word(&mut packet, 0x16e, 1600);
    put_word(&mut packet, 0x252, 0x1000);
    put_word(&mut packet, 0x254, 0x4100);
    put_word(&mut packet, 0x280, 0x4000);
    put_word(&mut packet, 0x282, 0x3f00);
    put_word(&mut packet, 0x2b0, 1600);
    put_word(&mut packet, 0x3d8, 0x0042);

    let profile = RawLensProfile::try_read(&packet).expect("a lens profile");
    assert!(profile.has_peripheral_illumination());
    assert!(profile.has_chromatic_aberration());
    assert_eq!(0.0044, profile.pitch_millimetres());
    assert_eq!(1.0, profile.get_illumination_gain(0.0));
    let half_node_radius = 800.0 * 21.635 / (4095.0 * profile.pitch_millimetres());
    assert_equal_precision(8191.0 / ((8191.0 + 4096.0) / 2.0), profile.get_illumination_gain(half_node_radius), 10);
    let (red, blue) = profile.get_chromatic_shifts_pixels(half_node_radius);
    assert_equal_precision(0.2 * 128.0 / (16384.0 * 0.0044), red, 10);
    assert_equal_precision(-red, blue, 10);

    let linear: Vec<u16> = (0..4096).map(|code| (512 + code - 256) as u16).collect();
    let inverse: Vec<u16> = (0..16384_i32).map(|code| (4 * (256 + code - 512).clamp(0, 4095)) as u16).collect();
    assert_eq!(256, profile.correct_illumination_code(256, half_node_radius, &linear, &inverse).unwrap());
    let expected = (300.0_f32 * profile.get_illumination_gain(half_node_radius) as f32 + 512.0_f32) as i32 - 512 + 256;
    assert_eq!(expected, i32::from(profile.correct_illumination_code(556, half_node_radius, &linear, &inverse).unwrap()));

    const STRIDE: usize = 7;
    let channel: Vec<u16> = (0..STRIDE * STRIDE).map(|index| (100 * (index % STRIDE)) as u16).collect();
    let green = vec![512_u16; STRIDE * STRIDE];
    let corrected = profile.correct_chromatic_site(&channel, &green, STRIDE as i32, 3, 3, 3.0 - half_node_radius, 3.0, true, 1, 0).unwrap();
    assert!((334..=336).contains(&corrected), "{corrected}");
}
