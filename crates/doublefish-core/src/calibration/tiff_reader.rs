//! Port of src/DoubleFish.Core/Calibration/TiffReader.cs.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use crate::support::dotnet_text;

/// One entry of a TIFF directory: a tag number, the type and number of its values, and where the
/// 4-byte value field of the entry is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct TiffEntry {
    /// Tag number.
    pub(crate) tag: u16,
    /// TIFF value type code (1 = byte, 2 = text, 3 = 16-bit, 4 = 32-bit, 7 = opaque bytes, ...).
    pub(crate) r#type: u16,
    /// Number of values (not bytes).
    pub(crate) count: u32,
    /// Position in the TIFF data of the entry's last four bytes, which hold the values themselves
    /// when they fit and otherwise their position.
    pub(crate) value_field_offset: i32,
}

/// The entries of one directory by tag (the C# `IReadOnlyDictionary<ushort, TiffEntry>`).
///
/// Unlike a .NET `Dictionary`, a `HashMap` has no stable order: code that walks all entries
/// (the C# `entries.Values`) must use [`TiffDirectory::in_file_order`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TiffDirectory {
    by_tag: HashMap<u16, TiffEntry>,
    file_order: Vec<TiffEntry>,
}

impl TiffDirectory {
    /// `Values`: the entries in the order a .NET `Dictionary` enumerates them, which is the order
    /// they were added in, so file order with later duplicates of a tag left out.
    pub(crate) fn in_file_order(&self) -> &[TiffEntry] {
        &self.file_order
    }

    fn try_add(&mut self, entry: TiffEntry) {
        if let std::collections::hash_map::Entry::Vacant(slot) = self.by_tag.entry(entry.tag) {
            slot.insert(entry);
            self.file_order.push(entry);
        }
    }
}

/// Look-ups by tag are those of the map: `directory.get(&tag)`, `contains_key`, `len`.
impl std::ops::Deref for TiffDirectory {
    type Target = HashMap<u16, TiffEntry>;

    fn deref(&self) -> &HashMap<u16, TiffEntry> {
        &self.by_tag
    }
}

/// A minimal, defensive reader for TIFF-structured data, which is what Exif metadata is: a short
/// header, then "directories" (lists of 12-byte entries) that refer to their values by position
/// from the start of the data.
///
/// It reads only what the calibration needs, in either byte order, and never trusts a number from
/// the file: every position and length is checked against the data before use, the number of
/// entries is limited, and a directory position can be opened only once, so data whose
/// directories point at each other in a circle cannot make the reader loop.
///
/// Nothing here fails for bad data; the `try_` methods return `None`.
#[derive(Debug)]
pub(crate) struct TiffReader<'data> {
    data: &'data [u8],
    opened_directory_offsets: RefCell<HashSet<i64>>,
    is_little_endian: bool,
    first_directory_offset: i64,
}

/// Length of the TIFF header: byte order mark, the number 42, position of the first directory.
const HEADER_SIZE_BYTES: usize = 8;

/// The number that follows the byte order mark in every TIFF header.
const TIFF_MAGIC_NUMBER: u16 = 42;

/// Size of one directory entry: tag (2), type (2), count (4), value or position (4).
const ENTRY_SIZE_BYTES: i32 = 12;

/// Size of the entry count at the start of a directory.
const ENTRY_COUNT_SIZE_BYTES: i32 = 2;

/// Values of up to this many bytes are stored inside the entry itself.
const INLINE_VALUE_SIZE_BYTES: i64 = 4;

impl<'data> TiffReader<'data> {
    /// More entries than this in one directory is treated as damage. Real Exif directories have a
    /// few dozen entries.
    pub(crate) const MAX_ENTRIES_PER_DIRECTORY: i32 = 1024;

    /// True for "II" data (least significant byte first), false for "MM".
    pub(crate) fn is_little_endian(&self) -> bool {
        self.is_little_endian
    }

    /// Position of the main directory, as stated in the header (not yet checked).
    pub(crate) fn first_directory_offset(&self) -> i64 {
        self.first_directory_offset
    }

    /// Checks the header and creates a reader. Positions in the data count from its first byte.
    /// `None` when the data does not start with a TIFF header.
    pub(crate) fn try_create(tiff_data: &'data [u8]) -> Option<TiffReader<'data>> {
        if tiff_data.len() < HEADER_SIZE_BYTES {
            return None;
        }

        let is_little_endian = if tiff_data[0] == b'I' && tiff_data[1] == b'I' {
            true
        } else if tiff_data[0] == b'M' && tiff_data[1] == b'M' {
            false
        } else {
            return None;
        };

        let mut reader = TiffReader {
            data: tiff_data,
            opened_directory_offsets: RefCell::new(HashSet::new()),
            is_little_endian,
            first_directory_offset: 0,
        };
        if reader.read_u16(&tiff_data[2..]) != TIFF_MAGIC_NUMBER {
            return None;
        }

        reader.first_directory_offset = i64::from(reader.read_u32(&tiff_data[4..]));
        Some(reader)
    }

    /// Reads the entries of the directory at a position (the position of its entry count). When a
    /// tag occurs twice the first one wins.
    ///
    /// `None` when the position or the directory does not fit in the data, has too many entries,
    /// or was already opened through this reader (a loop).
    pub(crate) fn try_read_directory(&self, directory_offset: i64) -> Option<TiffDirectory> {
        if !self.is_inside_data(directory_offset, i64::from(ENTRY_COUNT_SIZE_BYTES))
            || !self.opened_directory_offsets.borrow_mut().insert(directory_offset)
        {
            return None;
        }

        let entry_count = i32::from(self.read_u16_at(directory_offset as i32));
        let entries_offset = directory_offset + i64::from(ENTRY_COUNT_SIZE_BYTES);
        if entry_count > Self::MAX_ENTRIES_PER_DIRECTORY
            || !self.is_inside_data(entries_offset, i64::from(entry_count) * i64::from(ENTRY_SIZE_BYTES))
        {
            return None;
        }

        let mut found = TiffDirectory::default();
        for index in 0..entry_count {
            let entry_offset = entries_offset as i32 + (index * ENTRY_SIZE_BYTES);
            found.try_add(TiffEntry {
                tag: self.read_u16_at(entry_offset),
                r#type: self.read_u16_at(entry_offset + 2),
                count: self.read_u32_at(entry_offset + 4),
                value_field_offset: entry_offset + 8,
            });
        }

        Some(found)
    }

    /// The raw bytes of an entry's values, wherever they are stored. `None` when the type is
    /// unknown or the values do not fit in the data.
    pub(crate) fn try_get_value_bytes(&self, entry: TiffEntry) -> Option<&'data [u8]> {
        let (values_offset, total_bytes) = self.value_range(entry)?;
        Some(&self.data[values_offset as usize..(values_offset + total_bytes) as usize])
    }

    /// The position that the value bytes of an entry start at, for entries whose value is itself
    /// TIFF-structured (the maker note directory).
    pub(crate) fn try_get_value_offset(&self, entry: TiffEntry) -> Option<i64> {
        self.value_range(entry).map(|(values_offset, _)| values_offset)
    }

    /// Position and length of an entry's values, checked against the data.
    fn value_range(&self, entry: TiffEntry) -> Option<(i64, i64)> {
        let value_size_bytes = value_size_bytes(entry.r#type);
        if value_size_bytes == 0 {
            return None;
        }

        let total_bytes = i64::from(entry.count) * i64::from(value_size_bytes);
        let values_offset = if total_bytes <= INLINE_VALUE_SIZE_BYTES {
            i64::from(entry.value_field_offset)
        } else {
            i64::from(self.read_u32_at(entry.value_field_offset))
        };
        self.is_inside_data(values_offset, total_bytes).then_some((values_offset, total_bytes))
    }

    /// An entry's values as text: the bytes up to the first zero byte, trimmed. `None` when
    /// unreadable or empty.
    pub(crate) fn read_text(&self, entry: TiffEntry) -> Option<String> {
        let mut bytes = self.try_get_value_bytes(entry)?;
        if let Some(terminator) = bytes.iter().position(|&byte| byte == 0) {
            bytes = &bytes[..terminator];
        }

        // `Encoding.Latin1.GetString`: every byte is the character with the same number.
        let text: String = bytes.iter().map(|&byte| char::from(byte)).collect();
        let text = dotnet_text::trim(&text);
        if text.is_empty() { None } else { Some(text.to_string()) }
    }

    /// An entry's values as 32-bit unsigned numbers. Works for the 32-bit type (4) and, widening
    /// each value, for the 16-bit type (3). At most `max_values` values are returned.
    ///
    /// `None` when the entry has another type or does not fit in the data.
    pub(crate) fn read_u32_values(&self, entry: TiffEntry, max_values: usize) -> Option<Vec<u32>> {
        const TYPE_U16: u16 = 3;
        const TYPE_U32: u16 = 4;
        if entry.r#type != TYPE_U16 && entry.r#type != TYPE_U32 {
            return None;
        }

        let bytes = self.try_get_value_bytes(entry)?;
        let value_size_bytes = value_size_bytes(entry.r#type) as usize;
        let value_count = max_values.min(bytes.len() / value_size_bytes);
        let values = (0..value_count)
            .map(|index| {
                let value = &bytes[index * value_size_bytes..];
                if entry.r#type == TYPE_U16 { u32::from(self.read_u16(value)) } else { self.read_u32(value) }
            })
            .collect();
        Some(values)
    }

    /// A single 32-bit position stored in an entry (a pointer to another directory). `None` when
    /// the entry is not one number.
    pub(crate) fn read_directory_pointer(&self, entry: TiffEntry) -> Option<i64> {
        match self.read_u32_values(entry, 1)?.as_slice() {
            [value] => Some(i64::from(*value)),
            _ => None,
        }
    }

    /// Reads a single unsigned rational, or `None` if it is unreadable.
    pub(crate) fn read_unsigned_rational(&self, entry: TiffEntry) -> Option<f64> {
        const TYPE_UNSIGNED_RATIONAL: u16 = 5;
        if entry.r#type != TYPE_UNSIGNED_RATIONAL || entry.count != 1 {
            return None;
        }

        let bytes = self.try_get_value_bytes(entry)?;
        let denominator = self.read_u32(&bytes[4..]);
        if denominator == 0 { None } else { Some(f64::from(self.read_u32(bytes)) / f64::from(denominator)) }
    }

    fn is_inside_data(&self, offset: i64, length: i64) -> bool {
        let data_length = self.data.len() as i64;
        offset >= 0 && length >= 0 && offset <= data_length && length <= data_length - offset
    }

    // Like the C#, these fail (here: panic) for a position outside the data; callers check first.

    fn read_u16_at(&self, offset: i32) -> u16 {
        self.read_u16(&self.data[offset as usize..])
    }

    fn read_u32_at(&self, offset: i32) -> u32 {
        self.read_u32(&self.data[offset as usize..])
    }

    fn read_u16(&self, bytes: &[u8]) -> u16 {
        let bytes = [bytes[0], bytes[1]];
        if self.is_little_endian { u16::from_le_bytes(bytes) } else { u16::from_be_bytes(bytes) }
    }

    fn read_u32(&self, bytes: &[u8]) -> u32 {
        let bytes = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if self.is_little_endian { u32::from_le_bytes(bytes) } else { u32::from_be_bytes(bytes) }
    }
}

/// Size in bytes of one value of a TIFF type; 0 for a type this reader does not know.
fn value_size_bytes(r#type: u16) -> i32 {
    match r#type {
        1 | 2 | 6 | 7 => 1,  // unsigned byte, text, signed byte, opaque byte
        3 | 8 => 2,          // unsigned and signed 16-bit
        4 | 9 | 11 => 4,     // unsigned and signed 32-bit, 32-bit float
        5 | 10 | 12 => 8,    // unsigned and signed fraction (two 32-bit numbers), 64-bit float
        _ => 0,
    }
}
