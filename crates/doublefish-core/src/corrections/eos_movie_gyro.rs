//! Port of src/DoubleFish.Core/Corrections/EosMovieGyro.cs.
//!
//! Reads timed gyroscope streams for the verified MP4 and CRM recording profiles.

use std::path::Path;

use super::numerics::Vector3;
use super::Result;
use crate::api::conversion_settings::is_cinema_raw;
use crate::api::{MediaInfo, Rational};
use crate::calibration::clip_calibration;
use crate::metadata::movie_frame_metadata_track::MovieFrameMetadataTrack;
use crate::support::dotnet_text;
use crate::CancellationToken;

const PACKET_HEADER_BYTES: usize = 28;
const CTMD_RECORD_HEADER_BYTES: usize = 12;
const KLV_HEADER_BYTES: usize = 20;
const ORIGINAL_SAMPLES_PER_FRAME: i32 = 19;
const CINEMA_SAMPLES_PER_FRAME: i32 = 20;
const BYTES_PER_VECTOR: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RecordingProfile {
    is_crm: bool,
    sample_count: i32,
    phase: i32,
}

impl RecordingProfile {
    const fn new(is_crm: bool, sample_count: i32, phase: i32) -> RecordingProfile {
        RecordingProfile { is_crm, sample_count, phase }
    }

    fn track_type(&self) -> &'static str {
        if self.is_crm { "CTMD" } else { "cndm" }
    }

    fn parse(&self, packet: &[u8]) -> Option<PacketRates> {
        if self.is_crm { parse_crm_packet_with(packet, self.sample_count, self.phase) } else { parse_packet(packet) }
    }
}

const R50_V: RecordingProfile = RecordingProfile::new(false, ORIGINAL_SAMPLES_PER_FRAME, 7);
const R5_MARK_II: RecordingProfile = RecordingProfile::new(true, ORIGINAL_SAMPLES_PER_FRAME, 2);
// A positive phase assigns leading vectors to the preceding picture interval.
// A negative phase assigns trailing vectors to the following picture interval.
const C400: RecordingProfile = RecordingProfile::new(true, CINEMA_SAMPLES_PER_FRAME, -2);
const C80: RecordingProfile = RecordingProfile::new(true, CINEMA_SAMPLES_PER_FRAME, 2);
const OPEN_GATE_25P: RecordingProfile = RecordingProfile::new(true, CINEMA_SAMPLES_PER_FRAME, 4);
const R6_V_OPEN_GATE_25P: RecordingProfile = RecordingProfile::new(true, CINEMA_SAMPLES_PER_FRAME, -1);
const R6_V_DCI_50P: RecordingProfile = RecordingProfile::new(true, CINEMA_SAMPLES_PER_FRAME, 5);

fn select_profile(source: &MediaInfo, camera: Option<&str>) -> Option<RecordingProfile> {
    if is_r50_v_format(source) && has_model_name(camera, "EOS R50 V") {
        return Some(R50_V);
    }

    if is_r5_mark_ii_format(source) && (has_model_name(camera, "EOS R5 Mark II") || has_model_name(camera, "EOS R5m2")) {
        return Some(R5_MARK_II);
    }

    if is_r6_v_50p_format(source) && has_model_name(camera, "EOS R6 V") {
        return Some(R6_V_DCI_50P);
    }

    if !is_25p_crm_format(source) {
        return None;
    }

    match (source.width, source.height, source.bit_depth) {
        (6000, 3164, 12) if has_model_name(camera, "EOS C400") => Some(C400),
        (6000, 3164, 12) | (4368, 2304, 12) if has_model_name(camera, "EOS C80") => Some(C80),
        (6960, 4640, 12) if has_model_name(camera, "EOS C50") => Some(OPEN_GATE_25P),
        (6960, 4640, 14) if has_model_name(camera, "EOS R6 Mark III") => Some(OPEN_GATE_25P),
        (6960, 4640, 14) if has_model_name(camera, "EOS R6 V") => Some(R6_V_OPEN_GATE_25P),
        _ => None,
    }
}

fn is_r50_v_format(source: &MediaInfo) -> bool {
    !source.is_still_image
        && source.height == 2160
        && source.frame_rate == Rational::new(30000, 1001)
        && !is_cinema_raw(source)
}

pub(crate) fn is_r5_mark_ii_format(source: &MediaInfo) -> bool {
    !source.is_still_image
        && source.width == 8192
        && source.height == 4320
        && source.bit_depth == 14
        && source.frame_rate == Rational::new(60000, 1001)
        && is_cinema_raw(source)
}

fn is_25p_crm_format(source: &MediaInfo) -> bool {
    !source.is_still_image && source.frame_rate == Rational::new(25, 1) && is_cinema_raw(source)
}

fn is_r6_v_50p_format(source: &MediaInfo) -> bool {
    !source.is_still_image
        && source.width == 6960
        && source.height == 3672
        && source.bit_depth == 14
        && source.frame_rate == Rational::new(50, 1)
        && is_cinema_raw(source)
}

fn has_model_name(camera: Option<&str>, expected: &str) -> bool {
    camera.is_some_and(|camera| {
        dotnet_text::equals_ordinal_ignore_case(camera, expected)
            || dotnet_text::equals_ordinal_ignore_case(camera, &format!("Canon {expected}"))
    })
}

/// `HasSamplesAsync`.
pub(crate) fn has_samples(source: &MediaInfo, camera: Option<&str>, cancellation_token: &CancellationToken) -> Result<bool> {
    let Some(profile) = select_profile(source, camera) else {
        return Ok(false);
    };

    let Some(track) = MovieFrameMetadataTrack::try_open(Path::new(&source.path), profile.track_type(), cancellation_token)?
    else {
        return Ok(false);
    };
    Ok(track.count() >= 2
        && i64::from(track.count()) == source.estimated_frame_count()
        && track.read(0, |packet| profile.parse(packet), cancellation_token)?.is_some())
}

/// `TryReadPathAsync`.
pub(crate) fn try_read_path(source: &MediaInfo, cancellation_token: &CancellationToken) -> Result<Option<Vec<Vector3>>> {
    if !is_r50_v_format(source) && !is_r5_mark_ii_format(source) && !is_25p_crm_format(source) && !is_r6_v_50p_format(source)
    {
        return Ok(None);
    }

    let calibration = clip_calibration::read(&source.path, source, cancellation_token)?;
    let Some(profile) = select_profile(source, calibration.camera_model_name.as_deref()) else {
        return Ok(None);
    };

    let Some(track) = MovieFrameMetadataTrack::try_open(Path::new(&source.path), profile.track_type(), cancellation_token)?
    else {
        return Ok(None);
    };
    if track.count() < 2 || i64::from(track.count()) != source.estimated_frame_count() {
        return Ok(None);
    }

    let mut packets = vec![PacketRates::default(); track.count() as usize];
    for (frame, packet) in packets.iter_mut().enumerate() {
        let rates = track.read(frame as i64, |packet| profile.parse(packet), cancellation_token)?;
        let Some(valid) = rates else {
            return Ok(None);
        };
        *packet = valid;
    }

    Ok(Some(integrate(&packets, source.frame_rate_fps(), profile.sample_count, profile.phase < 0)))
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PacketRates {
    pub(crate) early: Vector3,
    pub(crate) late: Vector3,
    pub(crate) end_extension: Vector3,
}

impl PacketRates {
    pub(crate) const fn new(early: Vector3, late: Vector3, end_extension: Vector3) -> PacketRates {
        PacketRates { early, late, end_extension }
    }
}

pub(crate) fn parse_packet(packet: &[u8]) -> Option<PacketRates> {
    if packet.len() >= PACKET_HEADER_BYTES {
        parse_klv(&packet[PACKET_HEADER_BYTES..], R50_V.sample_count, R50_V.phase)
    } else {
        None
    }
}

/// `ParseCrmPacket(packet)`: with the sample count and phase of the EOS R5 Mark II.
pub(crate) fn parse_crm_packet(packet: &[u8]) -> Option<PacketRates> {
    parse_crm_packet_with(packet, R5_MARK_II.sample_count, R5_MARK_II.phase)
}

/// `ParseCrmPacket(packet, sampleCount, phase)`.
pub(crate) fn parse_crm_packet_with(mut packet: &[u8], sample_count: i32, phase: i32) -> Option<PacketRates> {
    while packet.len() >= CTMD_RECORD_HEADER_BYTES {
        let length = u32::from_le_bytes([packet[0], packet[1], packet[2], packet[3]]) as usize;
        if length < CTMD_RECORD_HEADER_BYTES || length > packet.len() {
            return None;
        }

        if u32::from_le_bytes([packet[4], packet[5], packet[6], packet[7]]) == 0x0D {
            return parse_klv(&packet[CTMD_RECORD_HEADER_BYTES..length], sample_count, phase);
        }

        packet = &packet[length..];
    }

    None
}

/// `(float)BinaryPrimitives.ReadHalfBigEndian(bytes)`: an IEEE 754 half as a single (exact).
fn read_half_big_endian(bytes: &[u8]) -> f32 {
    let bits = u32::from(u16::from_be_bytes([bytes[0], bytes[1]]));
    let sign = (bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = bits & 0x3ff;
    let magnitude = if exponent == 0 {
        if mantissa == 0 {
            0
        } else {
            // A subnormal half: shift the leading bit up to the implicit position.
            let shift = mantissa.leading_zeros() - 21;
            ((113 - shift) << 23) | (((mantissa << shift) & 0x3ff) << 13)
        }
    } else if exponent == 31 {
        0x7f80_0000 | (mantissa << 13)
    } else {
        ((exponent + 112) << 23) | (mantissa << 13)
    };
    f32::from_bits(sign | magnitude)
}

fn parse_klv(packet: &[u8], sample_count: i32, phase: i32) -> Option<PacketRates> {
    let mut values: &[u8] = &[];
    let mut count = -1_i32;
    let mut rest = packet;
    while !rest.is_empty() {
        if rest.len() < KLV_HEADER_BYTES
            || u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) != 0x060E_2B34
            || rest[16] != 0x83
        {
            return None;
        }

        let set_length = (usize::from(rest[17]) << 16) | (usize::from(rest[18]) << 8) | usize::from(rest[19]);
        if set_length > rest.len() - KLV_HEADER_BYTES {
            return None;
        }

        let mut tags = &rest[KLV_HEADER_BYTES..KLV_HEADER_BYTES + set_length];
        while !tags.is_empty() {
            if tags.len() < 4 {
                return None;
            }

            let tag = u16::from_be_bytes([tags[0], tags[1]]);
            let length = usize::from(u16::from_be_bytes([tags[2], tags[3]]));
            if length > tags.len() - 4 {
                return None;
            }

            if tag == 0xE21E && length == 3 {
                count = i32::from(tags[4]);
            }

            if tag == 0xE21F {
                values = &tags[4..4 + length];
            }

            tags = &tags[4 + length..];
        }

        rest = &rest[KLV_HEADER_BYTES + set_length..];
    }

    if count != sample_count || (values.len() as i64) < i64::from(count) * BYTES_PER_VECTOR as i64 {
        return None;
    }

    let early_sample_count = if phase < 0 { count + phase } else { phase };
    let (mut early, mut late, mut last) = (Vector3::ZERO, Vector3::ZERO, Vector3::ZERO);
    for index in 0..count {
        let vector = &values[index as usize * BYTES_PER_VECTOR..][..BYTES_PER_VECTOR];
        let x = read_half_big_endian(vector);
        let y = read_half_big_endian(&vector[2..]);
        let z = read_half_big_endian(&vector[4..]);
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return None;
        }

        // The sensor rates are in degrees per second. Controlled pulses identify the signs and order.
        let camera = Vector3::new(-y, x, -z);
        last = camera;
        if index < early_sample_count {
            early += camera;
        } else {
            late += camera;
        }
    }

    Some(PacketRates::new(early, late, last * early_sample_count as f32))
}

/// The C# defaults of the trailing arguments are `sample_count` 19 and `use_previous_packet` false.
pub(crate) fn integrate(packets: &[PacketRates], fps: f64, sample_count: i32, use_previous_packet: bool) -> Vec<Vector3> {
    let mut path = vec![Vector3::ZERO; packets.len()];
    let sample_seconds = (1.0 / (fps * f64::from(sample_count))) as f32;
    for frame in 1..path.len() {
        let packet = packets[frame];
        // If the interval crosses the end of the timed track, hold the last recorded rate.
        let summed_rates = if use_previous_packet {
            packet.early + packets[frame - 1].late
        } else {
            packet.late + if frame + 1 < packets.len() { packets[frame + 1].early } else { packet.end_extension }
        };
        path[frame] = path[frame - 1] + sample_seconds * summed_rates;
    }

    path
}

/// The C# default of `sample_count` in [`integrate`].
pub(crate) const DEFAULT_SAMPLES_PER_FRAME: i32 = ORIGINAL_SAMPLES_PER_FRAME;
