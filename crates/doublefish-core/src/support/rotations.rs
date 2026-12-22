//! The binary stabilization paths shared by portable clip edits and Resolve links.

use crate::api::{Rotation, StabilizationPath};
use crate::CancellationToken;

const ROTATION_BYTES: usize = 3 * 8;

impl Rotation {
    /// Portable edits and Resolve links allow the same small rounding error at the angular limits.
    pub(crate) fn within_portable_limits(&self) -> bool {
        self.yaw_degrees.abs() <= 180.000001
            && self.pitch_degrees.abs() <= 90.000001
            && self.roll_degrees.abs() <= 180.000001
    }
}

fn check_canceled(cancellation: &CancellationToken) -> Result<(), String> {
    if cancellation.is_cancellation_requested() { Err("The operation was canceled.".to_owned()) } else { Ok(()) }
}

/// Pack yaw, pitch and roll as little-endian doubles in source frame order. A mask rotation,
/// when present, immediately follows the corresponding picture rotation.
pub fn pack_rotations(path: &StabilizationPath, cancellation: &CancellationToken) -> Result<Vec<u8>, String> {
    let first = path.first_source_frame();
    let has_mask = path.get_mask_correction(first).map_err(|error| error.to_string())?.is_some();
    let frames = path.frame_count() as usize;
    let mut payload = Vec::with_capacity(frames * ROTATION_BYTES * if has_mask { 2 } else { 1 });
    let mut write = |Rotation { yaw_degrees, pitch_degrees, roll_degrees }| {
        payload.extend_from_slice(&yaw_degrees.to_le_bytes());
        payload.extend_from_slice(&pitch_degrees.to_le_bytes());
        payload.extend_from_slice(&roll_degrees.to_le_bytes());
    };
    for offset in 0..frames {
        if offset & 4095 == 0 {
            check_canceled(cancellation)?;
        }
        let frame = first + offset as i64;
        write(path.get_correction(frame).map_err(|error| error.to_string())?);
        if let Some(mask) = path.get_mask_correction(frame).map_err(|error| error.to_string())? {
            write(mask);
        }
    }
    Ok(payload)
}

/// Restore a packed stabilization path, checking its byte length and every angle.
pub fn unpack_rotations(
    first_frame: i64,
    frame_count: i32,
    has_mask: bool,
    payload: &[u8],
) -> Result<StabilizationPath, String> {
    unpack_rotations_with_cancellation(first_frame, frame_count, has_mask, payload, &CancellationToken::none())
}

/// Like [`unpack_rotations`], but allow cancellation while reading a long analysis.
pub fn unpack_rotations_with_cancellation(
    first_frame: i64,
    frame_count: i32,
    has_mask: bool,
    payload: &[u8],
    cancellation: &CancellationToken,
) -> Result<StabilizationPath, String> {
    let bytes_per_frame = if has_mask { 2 * ROTATION_BYTES } else { ROTATION_BYTES };
    if frame_count <= 0 || (frame_count as usize).checked_mul(bytes_per_frame) != Some(payload.len()) {
        return Err("The stabilization data length does not match its frame count.".to_owned());
    }
    let mut values = payload.as_chunks::<8>().0.iter().copied().map(f64::from_le_bytes);
    let mut read = || -> Result<Rotation, String> {
        let rotation = Rotation::new(
            values.next().unwrap_or(f64::NAN),
            values.next().unwrap_or(f64::NAN),
            values.next().unwrap_or(f64::NAN),
        );
        if !rotation.within_portable_limits() {
            return Err("The stabilization data contain an invalid rotation.".to_owned());
        }
        Ok(rotation)
    };
    let mut picture = Vec::with_capacity(frame_count as usize);
    let mut mask = has_mask.then(|| Vec::with_capacity(frame_count as usize));
    for frame in 0..frame_count {
        if frame & 4095 == 0 {
            check_canceled(cancellation)?;
        }
        picture.push(read()?);
        if let Some(mask) = &mut mask {
            mask.push(read()?);
        }
    }
    StabilizationPath::new(first_frame, &picture, mask.as_deref()).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CancellationTokenSource;

    #[test]
    fn rotations_use_interleaved_little_endian_doubles_from_the_first_analyzed_frame() {
        let picture = [Rotation::new(1.0, 2.0, 3.0), Rotation::new(7.0, 8.0, 9.0)];
        let masks = [Rotation::new(4.0, 5.0, 6.0), Rotation::new(10.0, 11.0, 12.0)];
        let path = StabilizationPath::new(17, &picture, Some(&masks)).unwrap();
        let bytes = pack_rotations(&path, &CancellationToken::none()).unwrap();
        let expected: Vec<u8> = (1..=12).flat_map(|angle| f64::from(angle).to_le_bytes()).collect();
        assert_eq!(bytes, expected);
        assert_eq!(unpack_rotations(17, 2, true, &bytes).unwrap(), path);
        assert!(unpack_rotations(17, 2, false, &bytes).is_err());
        assert!(unpack_rotations(17, 2, true, &bytes[1..]).is_err());
        assert!(unpack_rotations(i64::MAX, 2, true, &bytes).is_err());
    }

    #[test]
    fn packed_paths_reject_invalid_angles_in_either_rotation() {
        for offset in [0, ROTATION_BYTES] {
            for (angle, value) in [(0, 181.0_f64), (1, -91.0), (2, -181.0), (0, f64::NAN), (1, f64::INFINITY)] {
                let mut bytes = [0; ROTATION_BYTES * 2];
                let start = offset + angle * 8;
                bytes[start..start + 8].copy_from_slice(&value.to_le_bytes());
                assert!(unpack_rotations(0, 1, true, &bytes).is_err());
            }
        }
    }

    #[test]
    fn packing_and_unpacking_honor_cancellation() {
        let path = StabilizationPath::new(0, &[Rotation::NONE], None).unwrap();
        let source = CancellationTokenSource::new();
        source.cancel();
        let message = "The operation was canceled.";
        assert_eq!(pack_rotations(&path, &source.token()).unwrap_err(), message);
        assert_eq!(unpack_rotations_with_cancellation(0, 1, false, &[0; ROTATION_BYTES], &source.token()).unwrap_err(), message);
    }
}
