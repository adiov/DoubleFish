//! Port of tests/DoubleFish.Core.Tests/Calibration/EosMovieGyroTests.cs.

use crate::corrections::eos_movie_gyro::{self, PacketRates, DEFAULT_SAMPLES_PER_FRAME};
use crate::corrections::numerics::Vector3;
use crate::support::test_support::assert_equal_precision;

#[test]
fn rates_use_camera_axis_signs_and_split_before_sample_seven() {
    let mut packet = create_packet();
    write_rate(&mut packet[59 + 6 * 6..], 2.0, -4.0, 7.0);
    write_rate(&mut packet[59 + 7 * 6..], -1.0, 5.0, -3.0);
    let rates = eos_movie_gyro::parse_packet(&packet).expect("rates");
    assert_eq!(Vector3::new(4.0, 2.0, -7.0), rates.early);
    assert_eq!(Vector3::new(-5.0, -1.0, 3.0), rates.late);

    let path = eos_movie_gyro::integrate(
        &[
            PacketRates::new(Vector3::splat(500.0), Vector3::splat(500.0), Vector3::ZERO),
            PacketRates::new(Vector3::splat(500.0), Vector3::new(76.0, 152.0, -76.0), Vector3::ZERO),
            PacketRates::new(Vector3::new(304.0, 228.0, 456.0), Vector3::ZERO, Vector3::ZERO),
        ],
        20.0,
        DEFAULT_SAMPLES_PER_FRAME,
        false,
    );
    assert_eq!(Vector3::ZERO, path[0]);
    assert_eq!(Vector3::new(1.0, 1.0, 1.0), path[1]);
}

#[test]
fn the_last_picture_extends_the_final_gyro_sample_to_the_end_of_its_interval() {
    let mut packet = create_packet();
    write_rate(&mut packet[59..], 76.0, 0.0, 0.0);
    write_rate(&mut packet[59 + 18 * 6..], 19.0, 0.0, 0.0);
    let rates = eos_movie_gyro::parse_packet(&packet).expect("rates");

    let path = eos_movie_gyro::integrate(&[PacketRates::default(), rates, rates], 20.0, DEFAULT_SAMPLES_PER_FRAME, false);

    assert_eq!(0.25_f32, path[1].y);
    assert_equal_precision(f64::from(0.65_f32), f64::from(path[2].y), 6);
}

#[test]
fn invalid_packet_lengths_and_nonfinite_rates_are_rejected() {
    let mut packet = create_packet();
    assert_eq!(None, eos_movie_gyro::parse_packet(&packet[..packet.len() - 1]));
    write_rate(&mut packet[59..], f32::NAN, 0.0, 0.0);
    assert_eq!(None, eos_movie_gyro::parse_packet(&packet));
}

#[test]
fn crm_gyro_uses_the_ctmd_motion_record_and_splits_before_sample_two() {
    let mut movie_packet = create_packet();
    write_rate(&mut movie_packet[59 + 6..], 1.0, 2.0, 3.0);
    write_rate(&mut movie_packet[59 + 2 * 6..], 4.0, 5.0, 6.0);
    let crm_packet = create_crm_packet(&movie_packet);
    let rates = eos_movie_gyro::parse_crm_packet(&crm_packet).expect("rates");
    assert_eq!(Vector3::new(-2.0, 1.0, -3.0), rates.early);
    assert_eq!(Vector3::new(-5.0, 4.0, -6.0), rates.late);
    assert_eq!(None, eos_movie_gyro::parse_crm_packet(&crm_packet[..crm_packet.len() - 1]));
}

#[test]
fn cinema_raw_reads_twenty_vectors_and_uses_the_recording_phase() {
    // (frameRate, phase, split)
    for (frame_rate, phase, split) in [(25, 2, 2_usize), (25, 4, 4), (25, -2, 18), (25, -1, 19), (50, 5, 5)] {
        let mut movie_packet = create_packet();
        movie_packet[52] = 20;
        write_rate(&mut movie_packet[59 + (split - 1) * 6..], 250.0, 0.0, 0.0);
        write_rate(&mut movie_packet[59 + split * 6..], 500.0, 0.0, 0.0);
        let crm_packet = create_crm_packet(&movie_packet);
        let rates = eos_movie_gyro::parse_crm_packet_with(&crm_packet, 20, phase).expect("rates");
        assert_eq!(Vector3::new(0.0, 250.0, 0.0), rates.early);
        assert_eq!(Vector3::new(0.0, 500.0, 0.0), rates.late);
        assert_eq!(None, eos_movie_gyro::parse_crm_packet(&crm_packet));

        let path = eos_movie_gyro::integrate(
            &[PacketRates::default(), PacketRates::default(), rates, PacketRates::default()],
            f64::from(frame_rate),
            20,
            phase < 0,
        );
        let quantum: f32 = if frame_rate == 25 { 0.5 } else { 0.25 };
        assert_eq!(if phase < 0 { 0.0 } else { quantum }, path[1].y);
        assert_eq!(if phase < 0 { quantum } else { 3.0 * quantum }, path[2].y);
        assert_eq!(3.0 * quantum, path[3].y);
    }
}

fn create_crm_packet(movie_packet: &[u8]) -> Vec<u8> {
    let mut crm_packet = vec![0_u8; 16 + 12 + movie_packet.len() - 28];
    crm_packet[0..4].copy_from_slice(&16_u32.to_le_bytes());
    crm_packet[4..8].copy_from_slice(&2_u32.to_le_bytes());
    let length = crm_packet.len() as u32 - 16;
    crm_packet[16..20].copy_from_slice(&length.to_le_bytes());
    crm_packet[20..24].copy_from_slice(&0x0D_u32.to_le_bytes());
    crm_packet[28..].copy_from_slice(&movie_packet[28..]);
    crm_packet
}

fn create_packet() -> Vec<u8> {
    const PAYLOAD_LENGTH: u8 = 4 + 3 + 4 + 126;
    let mut packet = vec![0_u8; 28 + 20 + usize::from(PAYLOAD_LENGTH)];
    packet[28..32].copy_from_slice(&0x060E_2B34_u32.to_be_bytes());
    packet[44] = 0x83;
    packet[47] = PAYLOAD_LENGTH;
    packet[48..50].copy_from_slice(&0xE21E_u16.to_be_bytes());
    packet[50..52].copy_from_slice(&3_u16.to_be_bytes());
    packet[52] = 19;
    packet[53] = 16;
    packet[55..57].copy_from_slice(&0xE21F_u16.to_be_bytes());
    packet[57..59].copy_from_slice(&126_u16.to_be_bytes());
    packet
}

fn write_rate(destination: &mut [u8], x: f32, y: f32, z: f32) {
    destination[0..2].copy_from_slice(&to_half(x).to_be_bytes());
    destination[2..4].copy_from_slice(&to_half(y).to_be_bytes());
    destination[4..6].copy_from_slice(&to_half(z).to_be_bytes());
}

/// `(Half)value` for the values these tests write: numbers a half holds exactly, and not-a-number.
fn to_half(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7e00;
    }

    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    if value == 0.0 {
        return sign;
    }

    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x007f_ffff;
    assert!((1..31).contains(&exponent) && mantissa & 0x1fff == 0, "{value} is not exact in half precision");
    sign | ((exponent as u16) << 10) | (mantissa >> 13) as u16
}

#[test]
fn the_test_halves_read_back() {
    for value in [0.0_f32, 1.0, -1.0, 2.0, -4.0, 7.0, 19.0, 76.0, 250.0, 500.0, 0.5, -0.25] {
        let mut bytes = [0_u8; 6];
        write_rate(&mut bytes, value, value, value);
        let mut packet = create_packet();
        packet[59..65].copy_from_slice(&bytes);
        let rates = eos_movie_gyro::parse_packet(&packet).expect("rates");
        // The camera axes are (-y, x, -z); sample 0 is an early sample.
        assert_eq!(Vector3::new(0.0 - value, value, 0.0 - value) + Vector3::ZERO, rates.early);
    }
}
