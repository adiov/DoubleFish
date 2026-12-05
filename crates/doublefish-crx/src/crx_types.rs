//! Port of modules/DoubleFish.Crx/src/DoubleFish.Crx/CrxTypes.cs.

use std::fmt;

/// The failures a caller has to expect. Each variant stands for one exception type of the C# module.
#[derive(Debug)]
pub enum CrxError {
    /// `CrxFormatException`: a container, a frame header or a sub-band bit stream is truncated or inconsistent.
    Format(String),
    /// `NotSupportedException`: a stream variant outside the limits of this decoder.
    NotSupported(String),
    /// `OperationCanceledException`.
    Canceled,
    /// `ArgumentException`: a buffer is too small or a parameter is malformed.
    Argument(String),
    /// `ArgumentOutOfRangeException`: an index or value outside its range.
    ArgumentOutOfRange(String),
    /// The `IOException` family of the operating system (missing or unreadable file).
    Io(std::io::Error),
}

impl CrxError {
    /// The message, as the C# exception carries it.
    pub fn message(&self) -> String {
        match self {
            CrxError::Format(m)
            | CrxError::NotSupported(m)
            | CrxError::Argument(m)
            | CrxError::ArgumentOutOfRange(m) => m.clone(),
            CrxError::Canceled => "The operation was canceled.".to_string(),
            CrxError::Io(e) => e.to_string(),
        }
    }

    pub fn is_format(&self) -> bool {
        matches!(self, CrxError::Format(_))
    }

    pub fn is_not_supported(&self) -> bool {
        matches!(self, CrxError::NotSupported(_))
    }

    pub fn is_canceled(&self) -> bool {
        matches!(self, CrxError::Canceled)
    }

    /// True for `Argument` and `ArgumentOutOfRange` (the latter derives from the former in C#).
    pub fn is_argument(&self) -> bool {
        matches!(
            self,
            CrxError::Argument(_) | CrxError::ArgumentOutOfRange(_)
        )
    }

    pub fn is_argument_out_of_range(&self) -> bool {
        matches!(self, CrxError::ArgumentOutOfRange(_))
    }
}

impl fmt::Display for CrxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CrxError::Format(m)
            | CrxError::NotSupported(m)
            | CrxError::Argument(m)
            | CrxError::ArgumentOutOfRange(m) => f.write_str(m),
            CrxError::Canceled => f.write_str("The operation was canceled."),
            CrxError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CrxError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CrxError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for CrxError {
    fn from(e: std::io::Error) -> Self {
        CrxError::Io(e)
    }
}

/// Decode size. The number is the linear divisor of the coded sample grid: `Half` stops the inverse
/// wavelet one level early, `Quarter` two, `Eighth` three.
///
/// Mind what that means for a picture. The output of a reduced decode is one (R, G1, G2, B) group per
/// cell, and a cell covers 2S x 2S sensor samples (S = the divisor). A colour picture without demosaic
/// has one pixel per cell. Use [`CrxStreamInfo::get_rgb_size`] for its dimensions at each scale.
///
/// Only the `Full` output is a Bayer mosaic. At the other scales the four values of a cell are low-pass
/// values centred on full-size cell (S i, S j), with R, G1, G2, B still one sensor sample apart, not S
/// samples apart: use them as one RGB pixel per cell and do not run a demosaic on them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CrxScale {
    /// All samples: the stored Bayer mosaic.
    Full = 1,
    /// One wavelet level skipped: cells of 4 x 4 sensor samples.
    Half = 2,
    /// Two wavelet levels skipped: cells of 8 x 8 sensor samples.
    Quarter = 4,
    /// Three wavelet levels skipped: cells of 16 x 16 sensor samples.
    Eighth = 8,
}

impl CrxScale {
    /// All scales in rising divisor order (`Enum.GetValues<CrxScale>()`).
    pub const ALL: [CrxScale; 4] = [
        CrxScale::Full,
        CrxScale::Half,
        CrxScale::Quarter,
        CrxScale::Eighth,
    ];

    /// The linear divisor (1, 2, 4, 8).
    pub fn divisor(self) -> i32 {
        self as i32
    }

    /// The scale of a divisor, or `None` for any other number.
    pub fn from_divisor(divisor: i32) -> Option<CrxScale> {
        match divisor {
            1 => Some(CrxScale::Full),
            2 => Some(CrxScale::Half),
            4 => Some(CrxScale::Quarter),
            8 => Some(CrxScale::Eighth),
            _ => None,
        }
    }
}

/// Colour filter layout of the 2 x 2 cell, named by reading order (top row, then bottom row).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CrxCfaLayout {
    Rggb = 0,
    Grbg = 1,
    Gbrg = 2,
    Bggr = 3,
}

impl CrxCfaLayout {
    fn from_code(code: i32) -> CrxCfaLayout {
        match code {
            0 => CrxCfaLayout::Rggb,
            1 => CrxCfaLayout::Grbg,
            2 => CrxCfaLayout::Gbrg,
            _ => CrxCfaLayout::Bggr,
        }
    }

    /// The name in capitals, as the tool prints it.
    pub fn name_upper(self) -> &'static str {
        match self {
            CrxCfaLayout::Rggb => "RGGB",
            CrxCfaLayout::Grbg => "GRBG",
            CrxCfaLayout::Gbrg => "GBRG",
            CrxCfaLayout::Bggr => "BGGR",
        }
    }
}

/// Integer rectangle (left, top, width, height).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CrxRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl CrxRect {
    pub const fn new(x: i32, y: i32, width: i32, height: i32) -> CrxRect {
        CrxRect {
            x,
            y,
            width,
            height,
        }
    }
}

/// Integer size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CrxSize {
    pub width: i32,
    pub height: i32,
}

impl CrxSize {
    pub const fn new(width: i32, height: i32) -> CrxSize {
        CrxSize { width, height }
    }
}

/// The fields of the `CMP1` box that describe the compressed stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrxStreamInfo {
    pub version: i32,
    /// Coded Bayer width in samples.
    pub coded_width: i32,
    pub coded_height: i32,
    /// Tile size in Bayer samples.
    pub tile_width: i32,
    pub tile_height: i32,
    pub bits_per_sample: i32,
    pub plane_count: i32,
    pub cfa_layout: CrxCfaLayout,
    pub encoding_type: i32,
    pub wavelet_levels: i32,
    /// Size of the marker header at the start of every frame in bytes.
    pub frame_header_size: i32,
    /// Bit depth used for the mid level and the clip of the colour transform.
    pub median_bits: i32,
}

impl CrxStreamInfo {
    pub fn tile_columns(&self) -> i32 {
        (self.coded_width + self.tile_width - 1) / self.tile_width
    }

    pub fn tile_rows(&self) -> i32 {
        (self.coded_height + self.tile_height - 1) / self.tile_height
    }

    pub fn tile_count(&self) -> i32 {
        self.tile_columns().wrapping_mul(self.tile_rows())
    }

    /// Width of one of the four component planes (half the coded width).
    pub fn plane_width(&self) -> i32 {
        if self.plane_count == 4 {
            self.coded_width / 2
        } else {
            self.coded_width
        }
    }

    pub fn plane_height(&self) -> i32 {
        if self.plane_count == 4 {
            self.coded_height / 2
        } else {
            self.coded_height
        }
    }

    pub fn subband_count(&self) -> i32 {
        3 * self.wavelet_levels + 1
    }

    /// Size of one component plane at a decode scale (ceiling halving per skipped level).
    pub fn get_plane_size(&self, scale: CrxScale) -> CrxSize {
        let mut w = self.plane_width();
        let mut h = self.plane_height();
        let mut s = scale as i32;
        while s > 1 {
            w = (w + 1) >> 1;
            h = (h + 1) >> 1;
            s >>= 1;
        }
        CrxSize::new(w, h)
    }

    /// Size of the colour picture a decode at `scale` gives without demosaic: one RGB pixel per cell,
    /// i.e. the plane size (coded size divided by twice the scale divisor).
    pub fn get_rgb_size(&self, scale: CrxScale) -> CrxSize {
        self.get_plane_size(scale)
    }

    /// Size of the interleaved output of `decode_bayer` at a decode scale (twice the plane size).
    /// A true Bayer mosaic only at [`CrxScale::Full`]; see [`CrxScale`].
    pub fn get_mosaic_size(&self, scale: CrxScale) -> CrxSize {
        let p = self.get_plane_size(scale);
        CrxSize::new(p.width * 2, p.height * 2)
    }

    /// Reads a 32-bit size field; values no picture can have are a format error, not an overflow.
    fn dimension(cmp1: &[u8], offset: usize, name: &str) -> Result<i32, CrxError> {
        let value = be::u32(cmp1, offset);
        if value > 0x10000 {
            return Err(CrxError::Format(format!(
                "Implausible {name} {value} in CMP1."
            )));
        }
        Ok(value as i32)
    }

    /// Parses the payload of a `CMP1` box (the bytes after the 8-byte box header).
    /// Malformed content gives [`CrxError::Format`].
    pub fn parse(cmp1: &[u8]) -> Result<CrxStreamInfo, CrxError> {
        if cmp1.len() < 32 {
            return Err(CrxError::Format(format!(
                "CMP1 payload is {} bytes; at least 32 are needed.",
                cmp1.len()
            )));
        }

        let version = be::u16(cmp1, 4);
        let width = Self::dimension(cmp1, 8, "width")?;
        let height = Self::dimension(cmp1, 12, "height")?;
        let tile_width = Self::dimension(cmp1, 16, "tile width")?;
        let tile_height = Self::dimension(cmp1, 20, "tile height")?;
        let bits = cmp1[24] as i32;
        let planes = (cmp1[25] >> 4) as i32;
        let cfa = (cmp1[25] & 0xF) as i32;
        let encoding_type = (cmp1[26] >> 4) as i32;
        let levels = (cmp1[26] & 0xF) as i32;
        let header_size = be::u32(cmp1, 28) as i64;
        let mut median_bits = bits;
        let extended = cmp1.len() > 32 && (cmp1[32] & 0x80) != 0;
        if extended
            && cmp1.len() >= 57
            && planes == 4
            && ((cmp1[56] >> 6) & 1) != 0
            && cmp1.len() >= 85
        {
            median_bits = cmp1[84] as i32;
        }

        if version != 0x100 && version != 0x200 {
            return Err(CrxError::Format(format!(
                "Unknown CRX version 0x{version:X}."
            )));
        }
        if !(12..=1 << 24).contains(&header_size) {
            return Err(CrxError::Format(format!(
                "Implausible frame header size {header_size}."
            )));
        }
        if planes != 4 && planes != 1 {
            return Err(CrxError::Format(format!(
                "Unsupported plane count {planes}."
            )));
        }
        if width <= 0
            || height <= 0
            || tile_width <= 0
            || tile_height <= 0
            || tile_width > width
            || tile_height > height
        {
            return Err(CrxError::Format(
                "Invalid picture or tile size in CMP1.".to_string(),
            ));
        }
        if planes == 4 && (((width | height | tile_width | tile_height) & 1) != 0 || cfa > 3) {
            return Err(CrxError::Format(
                "Odd Bayer dimensions or unknown CFA layout in CMP1.".to_string(),
            ));
        }
        if levels > 3 || !(8..=14).contains(&bits) || !(8..=14).contains(&median_bits) {
            return Err(CrxError::Format(
                "Unsupported wavelet level count or bit depth in CMP1.".to_string(),
            ));
        }
        let plane_width = if planes == 4 { width / 2 } else { width };
        let plane_height = if planes == 4 { height / 2 } else { height };
        if plane_width > 0x7FFF || plane_height > 0x7FFF {
            return Err(CrxError::Format(
                "Plane size exceeds the format limit of 32767.".to_string(),
            ));
        }

        Ok(CrxStreamInfo {
            version,
            coded_width: width,
            coded_height: height,
            tile_width,
            tile_height,
            bits_per_sample: bits,
            plane_count: planes,
            // The C# casts the number to the enum unchecked; one-plane streams (which no decoder
            // accepts) can carry codes above 3 there, here they read as the last layout.
            cfa_layout: CrxCfaLayout::from_code(cfa),
            encoding_type,
            wavelet_levels: levels,
            frame_header_size: header_size as i32,
            median_bits,
        })
    }
}

/// Big-endian field readers (the C# `Be` class).
pub(crate) mod be {
    pub fn u16(s: &[u8], o: usize) -> i32 {
        ((s[o] as i32) << 8) | s[o + 1] as i32
    }

    pub fn u32(s: &[u8], o: usize) -> u32 {
        ((s[o] as u32) << 24)
            | ((s[o + 1] as u32) << 16)
            | ((s[o + 2] as u32) << 8)
            | s[o + 3] as u32
    }

    pub fn u64(s: &[u8], o: usize) -> u64 {
        ((u32(s, o) as u64) << 32) | u32(s, o + 4) as u64
    }
}
