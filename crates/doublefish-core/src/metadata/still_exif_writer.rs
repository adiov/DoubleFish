//! Port of src/DoubleFish.Core/Metadata/StillExifWriter.cs.
//!
//! Copies photographic Exif fields and describes the new JPEG raster.

use super::{Error, Result};
use crate::calibration::tiff_reader::{TiffDirectory, TiffReader};

const EXIF_DIRECTORY_TAG: u16 = 0x8769;
const GPS_DIRECTORY_TAG: u16 = 0x8825;
const INTEROPERABILITY_DIRECTORY_TAG: u16 = 0xa005;
const UNSIGNED_SHORT: u16 = 3;
const UNSIGNED_LONG: u16 = 4;

/// The Exif (TIFF) block for an exported still of `width` x `height` pixels: the capture fields
/// of the source block `tiff`, the new raster's size and, when `thumbnail` is not empty, that
/// JPEG as the embedded thumbnail. `None` when the source block cannot be read.
///
/// [`Error::Overflow`] where the C# `checked` conversions throw (a block beyond 2 GB).
pub(crate) fn rewrite(tiff: &[u8], width: i32, height: i32, thumbnail: &[u8]) -> Result<Option<Vec<u8>>> {
    let Some(reader) = TiffReader::try_create(tiff) else {
        return Ok(None);
    };
    let Some(source_main) = reader.try_read_directory(reader.first_directory_offset()) else {
        return Ok(None);
    };

    let mut writer = ExifDirectoryWriter::new(reader.is_little_endian());
    let mut main = read_fields(&reader, &source_main, is_main_capture_field);
    main.push(writer.number(0x0112, UNSIGNED_SHORT, 1)); // The exported raster is upright.
    main.push(writer.number(0x0213, UNSIGNED_SHORT, 1)); // Centred YCbCr subsampling.
    let software = b"DoubleFish\0".to_vec();
    main.push(Field { tag: 0x0131, r#type: 2, count: software.len() as u32, data: software });

    if source_main.contains_key(&0x0100) {
        main.push(writer.number(0x0100, UNSIGNED_LONG, width));
    }
    if source_main.contains_key(&0x0101) {
        main.push(writer.number(0x0101, UNSIGNED_LONG, height));
    }

    let mut photo = Vec::new();
    if let Some(source_photo) = read_child_directory(&reader, &source_main, EXIF_DIRECTORY_TAG) {
        photo = read_fields(&reader, &source_photo, is_photo_capture_field);
        if let Some(source_interoperability) = read_child_directory(&reader, &source_photo, INTEROPERABILITY_DIRECTORY_TAG) {
            // Only the index and version describe the encoded colour space.
            let mut interoperability = read_fields(&reader, &source_interoperability, |tag| matches!(tag, 1 | 2));
            interoperability.push(writer.number(0x1001, UNSIGNED_LONG, width));
            interoperability.push(writer.number(0x1002, UNSIGNED_LONG, height));
            let interoperability_offset = writer.add_directory(&interoperability)?;
            photo.push(writer.number(INTEROPERABILITY_DIRECTORY_TAG, UNSIGNED_LONG, interoperability_offset));
        }
    }
    photo.push(writer.number(0xa002, UNSIGNED_LONG, width));
    photo.push(writer.number(0xa003, UNSIGNED_LONG, height));
    let photo_offset = writer.add_directory(&photo)?;
    main.push(writer.number(EXIF_DIRECTORY_TAG, UNSIGNED_LONG, photo_offset));

    if let Some(source_gps) = read_child_directory(&reader, &source_main, GPS_DIRECTORY_TAG) {
        let gps = read_fields(&reader, &source_gps, |tag| tag <= 31);
        if !gps.is_empty() {
            let gps_offset = writer.add_directory(&gps)?;
            main.push(writer.number(GPS_DIRECTORY_TAG, UNSIGNED_LONG, gps_offset));
        }
    }

    writer.finish(&main, thumbnail).map(Some)
}

fn read_child_directory(reader: &TiffReader<'_>, directory: &TiffDirectory, tag: u16) -> Option<TiffDirectory> {
    let offset = reader.read_directory_pointer(*directory.get(&tag)?)?;
    reader.try_read_directory(offset)
}

/// The fields of a directory that `preserve` keeps, in the order of the file (the order in which
/// the C# dictionary lists them).
fn read_fields(reader: &TiffReader<'_>, entries: &TiffDirectory, preserve: impl Fn(u16) -> bool) -> Vec<Field> {
    let mut fields = Vec::new();
    for entry in entries.in_file_order() {
        if preserve(entry.tag) {
            if let Some(bytes) = reader.try_get_value_bytes(*entry) {
                fields.push(Field { tag: entry.tag, r#type: entry.r#type, count: entry.count, data: bytes.to_vec() });
            }
        }
    }
    fields
}

fn is_main_capture_field(tag: u16) -> bool {
    matches!(tag, 0x010e | 0x010f | 0x0110 | 0x011a | 0x011b | 0x0128 | 0x0132 | 0x013b | 0x8298)
}

// Standard camera and exposure fields have no offsets into the old
// image. The MakerNote, colour component arrangement and old thumbnail
// are tied to its sensor raster and do not belong in the projection.
fn is_photo_capture_field(tag: u16) -> bool {
    matches!(
        tag,
        0x829a
            | 0x829d
            | 0x8822
            | 0x8824
            | 0x8827..=0x8835
            | 0x9000..=0x9012
            | 0x9201..=0x920a
            | 0x9286
            | 0x9290..=0x9292
            | 0xa000
            | 0xa001
            | 0xa20b
            | 0xa20e..=0xa217
            | 0xa300..=0xa40c
            | 0xa420..=0xa435
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Field {
    tag: u16,
    r#type: u16,
    count: u32,
    data: Vec<u8>,
}

/// Builds the new block in memory. `data` and `position` are the C# `MemoryStream`.
struct ExifDirectoryWriter {
    little_endian: bool,
    data: Vec<u8>,
    position: usize,
}

const HEADER_BYTES: usize = 8;
const ENTRY_BYTES: usize = 12;

impl ExifDirectoryWriter {
    fn new(little_endian: bool) -> ExifDirectoryWriter {
        ExifDirectoryWriter { little_endian, data: Vec::new(), position: 0 }
    }

    /// A field with one number. Like the C# casts, a value that does not fit is cut to its low bits.
    fn number(&self, tag: u16, r#type: u16, value: i32) -> Field {
        let mut field = vec![0_u8; if r#type == UNSIGNED_SHORT { 2 } else { 4 }];
        if r#type == UNSIGNED_SHORT {
            self.write16(&mut field, value as u16);
        } else {
            self.write32(&mut field, value as u32);
        }
        Field { tag, r#type, count: 1, data: field }
    }

    /// Appends a directory with its out-of-line values and returns its position.
    fn add_directory(&mut self, fields: &[Field]) -> Result<i32> {
        let mut start = HEADER_BYTES.max(checked_i32(self.data.len())? as usize);
        start += start % 2;
        let data_start = start + 2 + ENTRY_BYTES * fields.len() + 4;
        self.data.resize(data_start, 0);
        self.position = start;
        let mut entry = [0_u8; ENTRY_BYTES];
        self.write16(&mut entry, fields.len() as u16);
        self.write(&entry[..2]);

        // `OrderBy` is a stable sort, and so is `sort_by_key`.
        let mut ordered: Vec<&Field> = fields.iter().collect();
        ordered.sort_by_key(|field| field.tag);
        for field in ordered {
            entry.fill(0);
            self.write16(&mut entry, field.tag);
            self.write16(&mut entry[2..], field.r#type);
            self.write32(&mut entry[4..], field.count);
            if field.data.len() <= 4 {
                entry[8..8 + field.data.len()].copy_from_slice(&field.data);
            } else {
                let next = self.position;
                self.position = self.data.len();
                if self.position % 2 != 0 {
                    self.write(&[0]);
                }
                let value_position = u32::try_from(self.position).map_err(|_| Error::Overflow)?;
                self.write32(&mut entry[8..], value_position);
                self.write(&field.data);
                self.position = next;
            }
            self.write(&entry);
        }

        checked_i32(start)
    }

    fn finish(mut self, main: &[Field], thumbnail: &[u8]) -> Result<Vec<u8>> {
        let main_offset = self.add_directory(main)?;
        if !thumbnail.is_empty() {
            self.position = self.data.len();
            let thumbnail_offset = checked_i32(self.position)?;
            self.write(thumbnail);
            let thumbnail_directory = self.add_directory(&[
                self.number(0x0103, UNSIGNED_SHORT, 6), // Embedded JPEG.
                self.number(0x0201, UNSIGNED_LONG, thumbnail_offset),
                self.number(0x0202, UNSIGNED_LONG, thumbnail.len() as i32),
            ])?;
            self.position = main_offset as usize + 2 + ENTRY_BYTES * main.len();
            let mut next = [0_u8; 4];
            self.write32(&mut next, thumbnail_directory as u32);
            self.write(&next);
        }

        self.position = 0;
        let mut header = [0_u8; HEADER_BYTES];
        header[0] = if self.little_endian { b'I' } else { b'M' };
        header[1] = header[0];
        self.write16(&mut header[2..], 42);
        self.write32(&mut header[4..], main_offset as u32);
        self.write(&header);
        Ok(self.data)
    }

    /// `MemoryStream.Write`: overwrites from the position on and lengthens the data when it runs
    /// past the end.
    fn write(&mut self, bytes: &[u8]) {
        let end = self.position + bytes.len();
        if end > self.data.len() {
            self.data.resize(end, 0);
        }
        self.data[self.position..end].copy_from_slice(bytes);
        self.position = end;
    }

    fn write16(&self, target: &mut [u8], value: u16) {
        let bytes = if self.little_endian { value.to_le_bytes() } else { value.to_be_bytes() };
        target[..2].copy_from_slice(&bytes);
    }

    fn write32(&self, target: &mut [u8], value: u32) {
        let bytes = if self.little_endian { value.to_le_bytes() } else { value.to_be_bytes() };
        target[..4].copy_from_slice(&bytes);
    }
}

/// `checked((int)value)`.
fn checked_i32(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::Overflow)
}

/// NOT ported from the C# (it has no test of this file; its tests reach it only through the
/// unported still export): rewrites a hand-built block and reads the result back.
#[cfg(test)]
mod tests {
    use super::*;

    /// A little- or big-endian block: main directory (description, width, an unwanted tag, Exif
    /// pointer) and an Exif directory (exposure time as a rational, a maker note).
    fn source_block(little_endian: bool) -> Vec<u8> {
        let u16_bytes = |value: u16| if little_endian { value.to_le_bytes() } else { value.to_be_bytes() };
        let u32_bytes = |value: u32| if little_endian { value.to_le_bytes() } else { value.to_be_bytes() };
        let entry = |tag: u16, r#type: u16, count: u32, value: [u8; 4]| {
            [&u16_bytes(tag)[..], &u16_bytes(r#type), &u32_bytes(count), &value].concat()
        };
        let short = |value: u16| {
            let mut field = [0_u8; 4];
            field[..2].copy_from_slice(&u16_bytes(value));
            field
        };

        // Main directory at 8 with four entries (2 + 48 + 4 = 54 bytes), its text at 62 (10 bytes),
        // the Exif directory at 72 with two entries (30 bytes), the rational at 102, the note at 110.
        let mut block = Vec::new();
        block.extend_from_slice(if little_endian { b"II" } else { b"MM" });
        block.extend_from_slice(&u16_bytes(42));
        block.extend_from_slice(&u32_bytes(8));
        block.extend_from_slice(&u16_bytes(4));
        block.extend_from_slice(&entry(0x8769, 4, 1, u32_bytes(72)));
        block.extend_from_slice(&entry(0x010e, 2, 10, u32_bytes(62)));
        block.extend_from_slice(&entry(0x0100, 3, 1, short(8192)));
        block.extend_from_slice(&entry(0x0111, 4, 1, u32_bytes(999))); // strip offsets: not kept
        block.extend_from_slice(&u32_bytes(0));
        block.extend_from_slice(b"A picture\0");
        block.extend_from_slice(&u16_bytes(2));
        block.extend_from_slice(&entry(0x829a, 5, 1, u32_bytes(102)));
        block.extend_from_slice(&entry(0x927c, 7, 6, u32_bytes(110)));
        block.extend_from_slice(&u32_bytes(0));
        block.extend_from_slice(&u32_bytes(1));
        block.extend_from_slice(&u32_bytes(250));
        block.extend_from_slice(b"maker!");
        block
    }

    #[test]
    fn capture_fields_are_kept_and_the_raster_is_described() {
        for little_endian in [true, false] {
            let thumbnail = [0xff, 0xd8, 0xff, 0xd9, 7];
            let rewritten = rewrite(&source_block(little_endian), 4096, 2048, &thumbnail).unwrap().unwrap();

            let reader = TiffReader::try_create(&rewritten).unwrap();
            assert_eq!(little_endian, reader.is_little_endian());
            let main = reader.try_read_directory(reader.first_directory_offset()).unwrap();
            let tags: Vec<u16> = main.in_file_order().iter().map(|entry| entry.tag).collect();
            assert_eq!(vec![0x0100, 0x010e, 0x0112, 0x0131, 0x0213, 0x8769], tags);
            assert_eq!(Some("A picture".to_string()), reader.read_text(main[&0x010e]));
            assert_eq!(Some("DoubleFish".to_string()), reader.read_text(main[&0x0131]));
            assert_eq!(Some(vec![4096]), reader.read_u32_values(main[&0x0100], 4));
            assert_eq!(Some(vec![1]), reader.read_u32_values(main[&0x0112], 4));

            let photo = reader.try_read_directory(reader.read_directory_pointer(main[&0x8769]).unwrap()).unwrap();
            let tags: Vec<u16> = photo.in_file_order().iter().map(|entry| entry.tag).collect();
            assert_eq!(vec![0x829a, 0xa002, 0xa003], tags);
            assert_eq!(Some(1.0 / 250.0), reader.read_unsigned_rational(photo[&0x829a]));
            assert_eq!(Some(vec![2048]), reader.read_u32_values(photo[&0xa003], 4));

            // The thumbnail directory follows the main one.
            let main_offset = reader.first_directory_offset() as usize;
            let next_field = &rewritten[main_offset + 2 + 12 * main.len()..][..4];
            let next = if little_endian {
                u32::from_le_bytes(next_field.try_into().unwrap())
            } else {
                u32::from_be_bytes(next_field.try_into().unwrap())
            };
            let thumbnail_directory = reader.try_read_directory(i64::from(next)).unwrap();
            let offset = reader.read_u32_values(thumbnail_directory[&0x0201], 1).unwrap()[0] as usize;
            let length = reader.read_u32_values(thumbnail_directory[&0x0202], 1).unwrap()[0] as usize;
            assert_eq!(thumbnail, rewritten[offset..offset + length]);
            assert_eq!(Some(vec![6]), reader.read_u32_values(thumbnail_directory[&0x0103], 1));

            // Without a thumbnail the main directory is the last one.
            let plain = rewrite(&source_block(little_endian), 4096, 2048, &[]).unwrap().unwrap();
            let reader = TiffReader::try_create(&plain).unwrap();
            let main_offset = reader.first_directory_offset() as usize;
            assert_eq!([0, 0, 0, 0], plain[main_offset + 2 + 12 * 6..][..4]);
        }

        assert_eq!(None, rewrite(b"not a TIFF block", 1, 1, &[]).unwrap());
    }
}
