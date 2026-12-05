//! Port of src/DoubleFish.Core/Remap/PlaneBlackLevels.cs.

use super::{Error, Result};

/// What "black" is in each plane of a planar 16-bit frame. The resampler writes this value where
/// the output shows no picture, and fades towards it on the mask:
/// `output = black + (sample - black) x opacity`.
///
/// The number of levels is the number of planes of the frame. All planes have the full picture
/// size (4:4:4 or RGB); values are 16-bit codes as FFmpeg delivers them in `gbrp16le` or
/// `yuv444p16le`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneBlackLevels {
    levels: Vec<u16>,
}

impl PlaneBlackLevels {
    /// The middle of the 16-bit range: the value of a colour-difference plane where there is no colour.
    pub const NEUTRAL_CHROMA: u16 = 32768;

    /// Black of a limited ("TV") range luma plane: code 16 of 8 bits, i.e. 16 x 256 in 16 bits.
    pub const LIMITED_RANGE_LUMA_BLACK: u16 = 16 * 256;

    /// Creates a set of black levels, one per plane in plane order.
    pub fn new(level_per_plane: &[u16]) -> Result<PlaneBlackLevels> {
        if level_per_plane.is_empty() {
            return Err(Error::argument("A frame has at least one plane.", "levelPerPlane"));
        }

        Ok(PlaneBlackLevels { levels: level_per_plane.to_vec() })
    }

    /// Three RGB planes in any order (for example `gbrp16le`): black is 0 in each.
    pub fn rgb() -> PlaneBlackLevels {
        PlaneBlackLevels { levels: vec![0, 0, 0] }
    }

    /// Luma and two colour-difference planes, full range (`yuv444p16le`, range "pc"): luma 0, chroma at mid scale.
    pub fn yuv_full_range() -> PlaneBlackLevels {
        PlaneBlackLevels { levels: vec![0, Self::NEUTRAL_CHROMA, Self::NEUTRAL_CHROMA] }
    }

    /// Luma and two colour-difference planes, limited range (range "tv"): luma 4096, chroma at mid scale.
    pub fn yuv_limited_range() -> PlaneBlackLevels {
        PlaneBlackLevels { levels: vec![Self::LIMITED_RANGE_LUMA_BLACK, Self::NEUTRAL_CHROMA, Self::NEUTRAL_CHROMA] }
    }

    /// A single plane whose black is 0 (luma only, full range; or one colour channel).
    pub fn single_plane() -> PlaneBlackLevels {
        PlaneBlackLevels { levels: vec![0] }
    }

    /// Number of planes.
    pub fn plane_count(&self) -> usize {
        self.levels.len()
    }

    /// Black level of a plane, as a 16-bit code (the C# indexer).
    pub fn get(&self, plane: usize) -> u16 {
        self.levels[plane]
    }

    /// All levels in plane order.
    pub fn as_slice(&self) -> &[u16] {
        &self.levels
    }
}
