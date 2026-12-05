//! Port of tests/DoubleFish.Core.Tests/FFmpeg/HevcPreviewPacketsTests.cs.

use crate::api::Rational;
use crate::ffmpeg::hevc_preview_packets::{self, Packet, PacketTimeline};
use crate::ffmpeg::Error;

fn timeline(frames: u32, requested: i64) -> PacketTimeline {
    let clock = Rational::new(1, 60000);
    let mut timeline = PacketTimeline::new(Rational::new(60000, 1001), clock, frames, requested);
    timeline.set_clock(clock).unwrap();
    timeline
}

fn packet(dts: i64, pts: i64) -> Packet {
    Packet::new(dts * 1001, pts * 1001, 1001, 24)
}

/// `Assert.Throws<InvalidDataException>`.
fn assert_invalid_data<T: std::fmt::Debug>(outcome: Result<T, Error>) {
    assert!(matches!(outcome, Err(Error::InvalidData(_))), "{outcome:?}");
}

#[test]
fn record_can_carry_reordered_pts_and_additional_side_data() {
    let packet = hevc_preview_packets::try_parse_record("0, -1001, 2002, 1001, 3852303, 0x00ab37ff, S=1, 4, 0x004f00a1");
    assert_eq!(Some(Packet::new(-1001, 2002, 1001, 3852303)), packet);
}

#[test]
fn packet_records_reject_other_streams_invalid_sizes_and_diagnostics() {
    for line in [
        "1, 0, 0, 1001, 12, 0x01234567",
        "0, 0, 0, 1001, 33554433, 0x01234567",
        "0, 0, 0, 1001, -6, 0x01234567",
        "0, 0, 0, 1001, 12, 0xgarbage!",
        "The selected stream ended unexpectedly",
    ] {
        assert_eq!(None, hevc_preview_packets::try_parse_record(line), "{line}");
    }
}

#[test]
fn presentation_grid_allows_decode_reordering_at_the_head_and_after_seek() {
    let mut full = timeline(6, 0);
    let order: [i64; 6] = [2, 0, 1, 5, 3, 4];
    for (decode, &presentation) in order.iter().enumerate() {
        assert_eq!(presentation, full.accept(packet(decode as i64 - 1, presentation)).unwrap());
    }
    full.check_end().unwrap();

    let mut seek = timeline(6, 4);
    assert_eq!(5, seek.accept(packet(2, 5)).unwrap());
    assert_eq!(3, seek.accept(packet(3, 3)).unwrap());
    assert_eq!(4, seek.accept(packet(4, 4)).unwrap());
    seek.check_end().unwrap();
}

#[test]
fn packet_timeline_rejects_a_seek_past_the_request_and_incomplete_or_duplicate_slots() {
    let mut past = timeline(6, 2);
    assert_invalid_data(past.accept(packet(2, 5)));

    let mut duplicate = timeline(6, 0);
    assert_eq!(2, duplicate.accept(packet(-1, 2)).unwrap());
    assert_invalid_data(duplicate.accept(packet(0, 2)));
    assert_invalid_data(duplicate.check_end());
}

#[test]
fn packet_timeline_requires_an_exact_time_base_and_packet_duration() {
    let mut timeline = PacketTimeline::new(Rational::new(60000, 1001), Rational::new(1, 60000), 6, 0);
    assert_invalid_data(timeline.set_clock(Rational::new(1, 1000)));
    assert_invalid_data(timeline.accept(packet(-1, 2)));
    timeline.set_clock(Rational::new(1, 60000)).unwrap();
    assert_invalid_data(timeline.accept(Packet::new(-1001, 2001, 1001, 24)));
    assert_invalid_data(timeline.accept(Packet::new(-1001, 2002, 1000, 24)));
}
