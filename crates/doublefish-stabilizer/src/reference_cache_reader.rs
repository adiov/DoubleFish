//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/ReferenceCacheReader.cs.
//!
//! READER ONLY for the reference application's per-clip ".EVUL" stabilisation cache, written from the
//! description in note 05 section 6 / note 06 section 2.2:
//! chunk payload = int64 frame count N, then N records of six little-endian float64
//! (correction pan, tilt, roll, then path pan, tilt, roll, degrees); payload length = 8 + 48 * N;
//! chunk tags "Stab", "StH0", "StH1"; versions 0x10001 / 0x10003.
//!
//! LIMITS, stated plainly:
//! - No real file of this kind existed when this was written. Everything here is tested only on
//!   files synthesised from the note's description.
//! - The notes say the real container is obfuscated ("crypted") and that the obfuscation, the chunk
//!   directory layout and the on-disk byte order of the tag were NOT studied. This reader does not
//!   decrypt anything. It parses a bare payload, and it scans a file for a plain payload (optionally
//!   preceded by a tag / version). On a real, obfuscated file it will most likely report that no
//!   payload was found; then the payload has to be obtained another way (for example the temporary
//!   six-column CSV of the analysis, which the trajectory file module reads).

use std::path::Path;

use crate::error::{invalid_data, out_of_range, StabilizerError};
use crate::trajectory::{CorrectionStrength, Trajectory};
use crate::trajectory_file::read_records;

/// One stabilisation chunk found in a reference cache file.
#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceCacheChunk {
    /// "Stab" (image only), "StH0" or "StH1" (hybrid) when a tag was found next to the payload, else `None`.
    pub tag: Option<&'static str>,

    /// 0x10001 or 0x10003 when found next to the payload, else `None`.
    pub version: Option<u32>,

    /// Byte offset of the payload (the int64 frame count) in the file.
    pub payload_offset: i64,

    /// The strength the stored correction belongs to (note 05, 5.1): version 0x10003 -> Standard,
    /// image-only version 0x10001 -> PrioritizeStability; None when the version is unknown.
    pub native_strength: CorrectionStrength,

    pub trajectory: Trajectory,
}

const TAGS: [&str; 3] = ["Stab", "StH0", "StH1"];

/// Smallest frame count an untagged payload inside a larger file must have to be accepted by [`scan`] without a frame-count hint.
pub const DEFAULT_MINIMUM_UNTAGGED_FRAMES: i32 = 8;

fn i64_at(data: &[u8], offset: usize) -> i64 {
    i64::from_le_bytes(data[offset..offset + 8].try_into().expect("eight bytes"))
}

/// Parses one chunk payload. Fails with `InvalidData` unless the length is exactly 8 + 48 * N.
/// The C# defaults: no chunk version, tag "Stab".
pub fn read_payload(
    payload: &[u8],
    fps_numerator: i32,
    fps_denominator: i32,
    chunk_version: Option<u32>,
    tag: Option<&str>,
) -> Result<Trajectory, StabilizerError> {
    if payload.len() < 8 {
        return invalid_data("A stabilisation chunk payload is at least 8 bytes.");
    }

    let n = i64_at(payload, 0);
    if n < 0 || n > ((i32::MAX - 8) / 48) as i64 || payload.len() as i64 != 8 + 48 * n {
        return invalid_data(format!(
            "Payload length {} does not equal 8 + 48 * N (N = {n}).",
            payload.len()
        ));
    }

    let [cp, ct, cr, pp, pt, pr] = read_records(&payload[8..], n as usize);
    for column in [&cp, &ct, &cr, &pp, &pt, &pr] {
        if let Some(bad) = column.iter().position(|v| !v.is_finite()) {
            return invalid_data(format!(
                "Frame {bad} of the payload holds a value that is not a finite number."
            ));
        }
    }

    Trajectory::new(
        fps_numerator,
        fps_denominator,
        pp,
        pt,
        pr,
        Some(cp),
        Some(ct),
        Some(cr),
        native_strength(tag, chunk_version),
        None,
    )
}

/// Note 05, 5.1: image-only chunk version 0x10001 -> native strength 1; version 0x10003 (any mode) -> 2.
pub fn native_strength(tag: Option<&str>, chunk_version: Option<u32>) -> CorrectionStrength {
    match chunk_version {
        Some(0x10003) => CorrectionStrength::Standard,
        Some(0x10001) if tag.is_none() || tag == Some("Stab") => {
            CorrectionStrength::PrioritizeStability
        }
        _ => CorrectionStrength::None,
    }
}

/// Reads a file: the whole file as a bare payload if it has exactly that shape (length 8 + 48 * N
/// with N = the leading int64, N = 0 included), otherwise the plain payloads found by [`scan`].
/// Fails with `InvalidData` when nothing plausible is found (the expected outcome for an obfuscated
/// container). The C# default of `minimum_untagged_frames` is [`DEFAULT_MINIMUM_UNTAGGED_FRAMES`].
pub fn read_file(
    path: impl AsRef<Path>,
    fps_numerator: i32,
    fps_denominator: i32,
    expected_frame_count: Option<i32>,
    minimum_untagged_frames: i32,
) -> Result<Vec<ReferenceCacheChunk>, StabilizerError> {
    let data = std::fs::read(path)?;
    if data.len() >= 8 {
        let n = i64_at(&data, 0);
        if n >= 0
            && n <= ((i32::MAX - 8) / 48) as i64
            && data.len() as i64 == 8 + 48 * n
            && expected_frame_count.is_none_or(|e| n == e as i64)
            && looks_like_angles(&data[8..]).is_some()
        {
            return Ok(vec![ReferenceCacheChunk {
                tag: None,
                version: None,
                payload_offset: 0,
                native_strength: CorrectionStrength::None,
                trajectory: read_payload(&data, fps_numerator, fps_denominator, None, None)?,
            }]);
        }
    }

    let chunks = scan(
        &data,
        fps_numerator,
        fps_denominator,
        expected_frame_count,
        minimum_untagged_frames,
    )?;
    if chunks.is_empty() {
        return invalid_data(
            "No plain stabilisation payload (int64 N followed by N x 48 bytes of plausible angles) was found. \
             The reference container is obfuscated and its obfuscation was not studied; this reader cannot decrypt it.",
        );
    }

    Ok(chunks)
}

/// Scans a buffer for plain chunk payloads (N at least 1). Tagged payloads come first.
/// A candidate is accepted when all its values are plausible angles AND
/// (a) a chunk tag stands in the 24 bytes before it, or the buffer consists of exactly this payload, or
/// (b) it is not tagged, at least half of its 6 N values are non-zero (zero-filled regions of a
///     file are not trajectories) and its frame count equals `expected_frame_count` or, without that hint,
///     is at least `minimum_untagged_frames` (shorter untagged payloads are too easily produced by chance
///     and are NOT found; pass the frame count or a smaller minimum to find them).
pub fn scan(
    data: &[u8],
    fps_numerator: i32,
    fps_denominator: i32,
    expected_frame_count: Option<i32>,
    minimum_untagged_frames: i32,
) -> Result<Vec<ReferenceCacheChunk>, StabilizerError> {
    if minimum_untagged_frames < 1 {
        return out_of_range("Specified argument was out of the range of valid values. (Parameter 'minimumUntaggedFrames')");
    }

    let mut found: Vec<ReferenceCacheChunk> = Vec::new();
    let mut offset = 0usize;
    while offset + 8 + 48 <= data.len() {
        let n = i64_at(data, offset);
        let length = 8i64.wrapping_add(48i64.wrapping_mul(n));
        let plausible = (1..=100_000_000).contains(&n)
            && offset as i64 + length <= data.len() as i64
            && expected_frame_count.is_none_or(|e| n == e as i64);
        if plausible {
            let (tag, version) = find_tag(data, offset);
            let whole = offset == 0 && length == data.len() as i64; // the buffer IS one payload
            let size_ok = whole
                || tag.is_some()
                || expected_frame_count.is_some()
                || n >= minimum_untagged_frames as i64;
            if size_ok {
                if let Some(non_zero) =
                    looks_like_angles(&data[offset + 8..offset + 8 + (48 * n) as usize])
                {
                    if whole || tag.is_some() || 2 * non_zero >= 6 * n {
                        let trajectory = read_payload(
                            &data[offset..offset + length as usize],
                            fps_numerator,
                            fps_denominator,
                            version,
                            tag,
                        )?;
                        found.push(ReferenceCacheChunk {
                            tag,
                            version,
                            payload_offset: offset as i64,
                            native_strength: native_strength(tag, version),
                            trajectory,
                        });
                        offset += length as usize;
                        continue;
                    }
                }
            }
        }

        offset += 1;
    }

    // OrderBy(tag is null).ThenBy(offset); the sort is stable like LINQ's.
    found.sort_by_key(|c| (c.tag.is_none(), c.payload_offset));
    Ok(found)
}

/// Corrections are clamped to +/-90 degrees by the reference; paths are finite and never clamped below 36360 degrees.
/// Returns the number of values that are not zero, or `None` when a value is no plausible angle.
fn looks_like_angles(records: &[u8]) -> Option<i64> {
    let mut non_zero = 0i64;
    let mut i = 0;
    while i + 48 <= records.len() {
        for k in 0..6 {
            let v = f64::from_le_bytes(
                records[i + 8 * k..i + 8 * k + 8]
                    .try_into()
                    .expect("eight bytes"),
            );
            let limit = if k < 3 { 90.0001 } else { 36360.0 };
            if !v.is_finite() || v.abs() > limit || (v != 0.0 && v.abs() < 1e-30) {
                return None;
            }

            if v != 0.0 {
                non_zero += 1;
            }
        }

        i += 48;
    }

    Some(non_zero)
}

/// Looks in the 24 bytes before the payload for a tag (either byte order) and a version word.
fn find_tag(data: &[u8], payload_offset: usize) -> (Option<&'static str>, Option<u32>) {
    let from = payload_offset.saturating_sub(24);
    let window = &data[from..payload_offset];
    let mut tag: Option<&'static str> = None;
    let mut version: Option<u32> = None;
    let mut i = 0;
    while i + 4 <= window.len() {
        let four = &window[i..i + 4];
        for candidate in TAGS {
            let c = candidate.as_bytes();
            if (four[0] == c[0] && four[1] == c[1] && four[2] == c[2] && four[3] == c[3])
                || (four[0] == c[3] && four[1] == c[2] && four[2] == c[1] && four[3] == c[0])
            {
                tag = Some(candidate);
            }
        }

        let le = u32::from_le_bytes(four.try_into().expect("four bytes"));
        let be = u32::from_be_bytes(four.try_into().expect("four bytes"));
        if le == 0x10001 || le == 0x10003 {
            version = Some(le);
        } else if be == 0x10001 || be == 0x10003 {
            version = Some(be);
        }

        i += 1;
    }

    if tag.is_none() {
        (None, None)
    } else {
        (tag, version)
    }
}
