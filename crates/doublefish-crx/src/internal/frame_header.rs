//! Port of modules/DoubleFish.Crx/src/DoubleFish.Crx/Internal/FrameHeader.cs.

use crate::crx_types::{be, CrxError, CrxStreamInfo};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BandHeader {
    /// Offset of the band's bytes from the start of the frame sample.
    pub offset: i32,
    /// Bytes that carry bits (the padded size minus the unused trailing bytes).
    pub data_size: i32,
    pub q_step_mult: u32,
    pub q_step_base: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PlaneHeader {
    pub offset: i32,
    pub size: i32,
    pub supports_partial: bool,
}

/// The marker header at the start of every frame (one tile): where the quantiser table, the four planes
/// and their sub-bands lie. Every offset is validated against the sample length here, once.
#[derive(Clone, Debug)]
pub(crate) struct FrameHeader {
    pub planes: [PlaneHeader; FrameHeader::MAX_PLANES],
    pub bands: [BandHeader; FrameHeader::MAX_PLANES * FrameHeader::MAX_BANDS],
    pub qp_offset: i32,
    pub qp_size: i32,
}

impl Default for FrameHeader {
    fn default() -> Self {
        FrameHeader::new()
    }
}

impl FrameHeader {
    pub const MAX_PLANES: usize = 4;
    pub const MAX_BANDS: usize = 10;

    pub fn new() -> FrameHeader {
        FrameHeader {
            planes: [PlaneHeader::default(); Self::MAX_PLANES],
            bands: [BandHeader::default(); Self::MAX_PLANES * Self::MAX_BANDS],
            qp_offset: 0,
            qp_size: 0,
        }
    }

    pub fn parse(&mut self, sample: &[u8], info: &CrxStreamInfo) -> Result<(), CrxError> {
        let header_size = info.frame_header_size as usize;
        if sample.len() < header_size {
            return Err(CrxError::Format(format!(
                "Frame is {} bytes, shorter than its {}-byte header.",
                sample.len(),
                header_size
            )));
        }
        let h = &sample[..header_size];
        let band_count = info.subband_count() as usize;
        let need = 20 + info.plane_count as usize * (12 + band_count * 20);
        if h.len() < need {
            return Err(CrxError::Format(format!(
                "Frame header of {} bytes cannot hold the {} bytes of markers.",
                h.len(),
                need
            )));
        }

        // Tile marker.
        if be::u16(h, 0) != 0xFF11 || be::u16(h, 2) != 16 {
            return Err(CrxError::Format(format!(
                "Tile marker 0xFF11 with length 16 expected, found 0x{:04X} / {}.",
                be::u16(h, 0),
                be::u16(h, 2)
            )));
        }
        let tile_size = be::u32(h, 4) as i64;
        if be::u16(h, 8) != 0 || be::u16(h, 10) != 0x4000 || be::u16(h, 18) != 0 {
            return Err(CrxError::Format(
                "Tile marker fields are not those of a single-tile frame.".to_string(),
            ));
        }
        let qp_size = be::u32(h, 12) as i64;
        let padding = be::u16(h, 16) as i64;
        let available = sample.len() as i64 - header_size as i64;
        if tile_size > available {
            return Err(CrxError::Format(format!(
                "Tile size {tile_size} exceeds the {available} bytes after the header: the frame is truncated."
            )));
        }
        if qp_size + padding > tile_size {
            return Err(CrxError::Format(
                "The quantiser table is larger than the tile.".to_string(),
            ));
        }
        self.qp_offset = header_size as i32;
        self.qp_size = qp_size as i32;
        let plane_base = header_size as i64 + qp_size + padding;
        let tile_end = header_size as i64 + tile_size;

        let mut p = 20usize;
        let mut plane_offset = plane_base;
        for plane in 0..info.plane_count as usize {
            if be::u16(h, p) != 0xFF12 || be::u16(h, p + 2) != 8 {
                return Err(CrxError::Format(format!(
                    "Plane marker 0xFF12 expected for plane {plane}."
                )));
            }
            let plane_size = be::u32(h, p + 4) as i64;
            let flags = h[p + 8] as i32;
            if flags >> 4 != plane as i32 || h[p + 9] != 0 || h[p + 10] != 0 || h[p + 11] != 0 {
                return Err(CrxError::Format(format!(
                    "Plane marker {plane} carries unexpected fields."
                )));
            }
            if ((flags >> 1) & 3) != 0 {
                return Err(CrxError::NotSupported(
                    "Rounded (near-lossless) plane coding is not supported.".to_string(),
                ));
            }
            if plane_offset + plane_size > tile_end {
                return Err(CrxError::Format(format!(
                    "Plane {plane} ends beyond the tile: the frame is truncated or corrupt."
                )));
            }
            self.planes[plane] = PlaneHeader {
                offset: plane_offset as i32,
                size: plane_size as i32,
                supports_partial: (flags & 8) != 0,
            };
            p += 12;

            let mut band_offset = plane_offset;
            for band in 0..band_count {
                if be::u16(h, p) != 0xFF13 || be::u16(h, p + 2) != 16 {
                    return Err(CrxError::Format(format!(
                        "Sub-band marker 0xFF13 expected for plane {plane}, band {band}."
                    )));
                }
                let band_size = be::u32(h, p + 4) as i64;
                let id = be::u16(h, p + 8);
                if id >> 12 != band as i32 || (id & 0xFFF) != 0 || be::u16(h, p + 18) != 0 {
                    return Err(CrxError::Format(format!(
                        "Sub-band marker of plane {plane}, band {band} carries unexpected fields."
                    )));
                }
                let unused = be::u16(h, p + 16) as i64;
                if unused > band_size || band_offset + band_size > plane_offset + plane_size {
                    return Err(CrxError::Format(format!(
                        "Sub-band {band} of plane {plane} ends beyond its plane."
                    )));
                }
                self.bands[plane * Self::MAX_BANDS + band] = BandHeader {
                    offset: band_offset as i32,
                    data_size: (band_size - unused) as i32,
                    q_step_mult: be::u16(h, p + 10) as u32,
                    q_step_base: be::u32(h, p + 12) as i32,
                };
                band_offset += band_size;
                p += 20;
            }
            plane_offset += plane_size;
        }
        Ok(())
    }
}
