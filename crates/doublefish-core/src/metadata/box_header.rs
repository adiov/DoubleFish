//! Port of src/DoubleFish.Core/Metadata/BoxHeader.cs.

use std::fmt;

/// A four character code such as "moov" or "stsd": the type of a box or the handler type of a
/// track. The C# keeps it as a string decoded as Latin-1, so that QuickTime types with a byte
/// above 127 (the copyright sign) survive; this keeps the four bytes and compares with text the
/// same way (each byte is the character with the same number).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct FourCharacterCode([u8; 4]);

impl FourCharacterCode {
    /// The code stored in the first four bytes of `bytes`.
    ///
    /// # Panics
    /// When fewer than four bytes are given.
    pub(crate) fn from_bytes(bytes: &[u8]) -> FourCharacterCode {
        FourCharacterCode([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    /// The four bytes as stored in the file.
    pub(crate) fn bytes(self) -> [u8; 4] {
        self.0
    }
}

impl PartialEq<str> for FourCharacterCode {
    fn eq(&self, other: &str) -> bool {
        let mut characters = other.chars();
        self.0.iter().all(|&byte| characters.next() == Some(char::from(byte))) && characters.next().is_none()
    }
}

impl PartialEq<&str> for FourCharacterCode {
    fn eq(&self, other: &&str) -> bool {
        *self == **other
    }
}

impl fmt::Display for FourCharacterCode {
    /// `Encoding.Latin1.GetString` of the four bytes.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            fmt::Write::write_char(formatter, char::from(byte))?;
        }

        Ok(())
    }
}

impl fmt::Debug for FourCharacterCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "\"{self}\"")
    }
}

/// Where one ISO base media file format box ("atom" in QuickTime terms) sits and how big it is.
/// MP4 and MOV files are a tree of such boxes: each starts with a big-endian 32-bit size and a
/// four character type, followed by the payload (which for container boxes is simply more boxes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BoxHeader {
    /// The four character code, e.g. "moov" or "stsd" (`BoxHeader.Type` in the C#).
    pub(crate) box_type: FourCharacterCode,

    /// Position of the first header byte. Counted from the start of whatever was parsed: the file
    /// for top-level boxes, the buffer for boxes inside a buffer.
    pub(crate) offset: i64,

    /// 8 for the usual compact header, 16 when the box uses the 64-bit "largesize" field (32-bit
    /// size field holds 1).
    pub(crate) header_size_bytes: i32,

    /// Size of the whole box including its header. For a box whose size field is 0 ("runs to the
    /// end of the enclosing container") this is the resolved size.
    pub(crate) total_size_bytes: i64,
}

impl BoxHeader {
    /// Position of the first byte after the header.
    pub(crate) fn payload_offset(&self) -> i64 {
        self.offset + i64::from(self.header_size_bytes)
    }

    /// Position of the first byte after the box.
    pub(crate) fn end_offset(&self) -> i64 {
        self.offset + self.total_size_bytes
    }

    /// Number of bytes between the header and the end of the box.
    pub(crate) fn payload_size_bytes(&self) -> i64 {
        self.total_size_bytes - i64::from(self.header_size_bytes)
    }
}
