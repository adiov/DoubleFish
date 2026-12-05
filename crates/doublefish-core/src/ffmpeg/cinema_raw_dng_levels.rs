//! Port of src/DoubleFish.Core/FFmpeg/CinemaRawDngLevels.cs.
//!
//! Reads the common black offset of an uncompressed Bayer DNG extracted by DNGLab. Some CRM frames
//! arrive with a placeholder BlackLevel of zero. When that happens, use the median of the optically
//! covered sensor margin outside the DNG's ActiveArea. A real nonzero BlackLevel takes precedence.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// What ends the reading with "no level": the C# catches `IOException`, `InvalidDataException`
/// and `OverflowException` and answers null.
struct Unreadable;

impl From<std::io::Error> for Unreadable {
    fn from(_: std::io::Error) -> Unreadable {
        Unreadable
    }
}

type Reading<T> = std::result::Result<T, Unreadable>;

/// `CinemaRawDngLevels.TryReadBlackLevel`.
pub(crate) fn try_read_black_level(dng_path: &str, bit_depth: i32) -> Option<i32> {
    if !(8..=16).contains(&bit_depth) {
        return None;
    }

    read_black_level(dng_path, bit_depth).unwrap_or(None)
}

struct Dng {
    stream: File,
    length: u64,
    little_endian: bool,
    tags: HashMap<u16, [u8; 12]>,
}

impl Dng {
    fn read_scalar(&mut self, tag: u16, max_count: i32) -> Reading<i32> {
        let value = self.read_values(tag, max_count)?.and_then(|values| values.first().copied()).unwrap_or(0);
        // checked((int)value)
        i32::try_from(value).map_err(|_| Unreadable)
    }

    fn read_values(&mut self, tag: u16, max_count: i32) -> Reading<Option<Vec<u32>>> {
        let Some(entry) = self.tags.get(&tag).copied() else {
            return Ok(None);
        };

        let data_type = read_u16(&entry[2..], self.little_endian);
        let value_bytes: usize = match data_type {
            3 => 2,
            4 => 4,
            5 => 8,
            _ => 0,
        };
        let count = read_u32(&entry[4..], self.little_endian);
        if value_bytes == 0 || count == 0 || i64::from(count) > i64::from(max_count) {
            return Ok(None);
        }

        let byte_count = count as usize * value_bytes;
        let mut bytes;
        if byte_count <= 4 {
            bytes = entry[8..8 + byte_count].to_vec();
        } else {
            let position = u64::from(read_u32(&entry[8..], self.little_endian));
            // The C# allocates first and then fails to read (`EndOfStreamException`); the answer is
            // the same, without the allocation a false count would ask for.
            if position + byte_count as u64 > self.length {
                return Err(Unreadable);
            }

            bytes = vec![0_u8; byte_count];
            self.stream.seek(SeekFrom::Start(position))?;
            self.stream.read_exact(&mut bytes)?;
        }

        let mut values = vec![0_u32; count as usize];
        for (index, value) in values.iter_mut().enumerate() {
            let data = &bytes[index * value_bytes..(index + 1) * value_bytes];
            if data_type == 5 {
                let denominator = read_u32(&data[4..], self.little_endian);
                if denominator == 0 {
                    return Ok(None);
                }

                *value = read_u32(data, self.little_endian) / denominator;
            } else {
                *value = if data_type == 3 { u32::from(read_u16(data, self.little_endian)) } else { read_u32(data, self.little_endian) };
            }
        }

        Ok(Some(values))
    }
}

/// The strips of the Bayer raster and the histogram of the samples taken from them.
struct Margins {
    rows_per_strip: i32,
    strips: Vec<u32>,
    strip_byte_counts: Vec<u32>,
    row: Vec<u8>,
    histogram: Vec<i32>,
    maximum: i32,
    sample_count: i32,
}

impl Margins {
    fn add_samples(&mut self, dng: &mut Dng, y: i32, x_start: i32, x_end: i32) -> Reading<()> {
        self.read_row(dng, y)?;
        self.add_row_samples(dng.little_endian, x_start, x_end);
        Ok(())
    }

    fn read_row(&mut self, dng: &mut Dng, y: i32) -> Reading<()> {
        let strip = (y / self.rows_per_strip) as usize;
        let offset_in_strip = i64::from(y % self.rows_per_strip) * self.row.len() as i64;
        if offset_in_strip + self.row.len() as i64 > i64::from(self.strip_byte_counts[strip]) {
            // InvalidDataException("The RAW Bayer strip does not hold a complete row.")
            return Err(Unreadable);
        }

        dng.stream.seek(SeekFrom::Start((i64::from(self.strips[strip]) + offset_in_strip) as u64))?;
        dng.stream.read_exact(&mut self.row)?;
        Ok(())
    }

    fn add_row_samples(&mut self, little_endian: bool, x_start: i32, x_end: i32) {
        let step = 1.max((x_end - x_start) / 512) | 1;
        let mut x = x_start;
        while x < x_end {
            let value = read_u16(&self.row[(x * 2) as usize..], little_endian);
            self.sample_count += 1;
            if i32::from(value) <= self.maximum {
                self.histogram[usize::from(value)] += 1;
            }

            x += step;
        }
    }
}

fn read_black_level(dng_path: &str, bit_depth: i32) -> Reading<Option<i32>> {
    let mut stream = File::open(dng_path)?;
    let length = stream.metadata()?.len();
    let mut header = [0_u8; 8];
    stream.read_exact(&mut header)?;
    let little_endian = header[0] == b'I' && header[1] == b'I';
    let big_endian = header[0] == b'M' && header[1] == b'M';
    if (!little_endian && !big_endian) || read_u16(&header[2..], little_endian) != 42 {
        return Ok(None);
    }

    stream.seek(SeekFrom::Start(u64::from(read_u32(&header[4..], little_endian))))?;
    stream.read_exact(&mut header[..2])?;
    let tag_count = read_u16(&header, little_endian);
    if tag_count > 1024 {
        return Ok(None);
    }

    let mut tags: HashMap<u16, [u8; 12]> = HashMap::new();
    for _ in 0..tag_count {
        let mut entry = [0_u8; 12];
        stream.read_exact(&mut entry)?;
        tags.entry(read_u16(&entry, little_endian)).or_insert(entry);
    }

    let mut dng = Dng { stream, length, little_endian, tags };

    let maximum = (1 << bit_depth) - 1;
    let levels = dng.read_values(50714, 16)?; // BlackLevel
    if let Some(levels) = &levels {
        if !levels.is_empty()
            && levels.iter().all(|&value| i64::from(value) <= i64::from(maximum / 4))
            && levels.iter().any(|&level| level > 0)
        {
            // Enumerable.Average: the sum of the values as doubles, divided by their number.
            let sum: f64 = levels.iter().map(|&level| f64::from(level)).sum();
            return Ok(Some((sum / levels.len() as f64).round_ties_even() as i32));
        }
    }

    if dng.read_scalar(258, 1)? != 16 || dng.read_scalar(259, 1)? != 1 || dng.read_scalar(277, 1)? != 1 {
        return Ok(None);
    }

    let width = dng.read_scalar(256, 1)?;
    let height = dng.read_scalar(257, 1)?;
    // DNGLab may repeat RowsPerStrip once per strip.
    let rows_per_strip = dng.read_scalar(278, height)?;
    if width <= 0 || width > 32767 || height <= 0 || height > 32767 || rows_per_strip <= 0 {
        return Ok(None);
    }

    let area = dng.read_values(50829, 4)?; // ActiveArea: top, left, bottom, right, end-exclusive.
    let strips = dng.read_values(273, height)?;
    let strip_byte_counts = dng.read_values(279, height)?;
    let (Some(area), Some(strips), Some(strip_byte_counts)) = (area, strips, strip_byte_counts) else {
        return Ok(None);
    };
    let &[top, left, bottom, right] = area.as_slice() else {
        return Ok(None);
    };
    if top >= bottom
        || i64::from(bottom) > i64::from(height)
        || left >= right
        || i64::from(right) > i64::from(width)
        || (strips.len() as i32) < (height - 1) / rows_per_strip + 1
        || strip_byte_counts.len() != strips.len()
    {
        return Ok(None);
    }

    // All four are at most 32767 here.
    let (top, left, bottom, right) = (top as i32, left as i32, bottom as i32, right as i32);
    let mut margins = Margins {
        rows_per_strip,
        strips,
        strip_byte_counts,
        row: vec![0_u8; width as usize * size_of::<u16>()],
        histogram: vec![0_i32; maximum as usize + 1],
        maximum,
        sample_count: 0,
    };

    let mut y = 0;
    while y < top {
        margins.add_samples(&mut dng, y, 0, width)?;
        y += 1.max(top / 16);
    }

    let mut y = bottom;
    while y < height {
        margins.add_samples(&mut dng, y, 0, width)?;
        y += 1.max((height - bottom) / 16);
    }

    if left != 0 || right != width {
        let mut y = top;
        while y < bottom {
            margins.read_row(&mut dng, y)?;
            margins.add_row_samples(little_endian, 0, left);
            margins.add_row_samples(little_endian, right, width);
            y += 1.max((bottom - top) / 64);
        }
    }

    if margins.sample_count < 128 {
        return Ok(if levels.as_deref() == Some(&[0]) { Some(0) } else { None });
    }

    let mut cumulative = 0;
    for value in 0..=maximum / 4 {
        cumulative += margins.histogram[value as usize];
        if cumulative * 2 >= margins.sample_count {
            return Ok(Some(value));
        }
    }

    Ok(None)
}

fn read_u16(bytes: &[u8], little_endian: bool) -> u16 {
    let bytes = [bytes[0], bytes[1]];
    if little_endian { u16::from_le_bytes(bytes) } else { u16::from_be_bytes(bytes) }
}

fn read_u32(bytes: &[u8], little_endian: bool) -> u32 {
    let bytes = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if little_endian { u32::from_le_bytes(bytes) } else { u32::from_be_bytes(bytes) }
}
