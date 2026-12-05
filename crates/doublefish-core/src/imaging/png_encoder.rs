//! Port of src/DoubleFish.Core/Imaging/PngEncoder.cs.
//!
//! Writes an 8-bit RGB picture as a PNG file, in memory. Just enough of the format for preview
//! images, written here so that the engine needs neither an image package nor another FFmpeg
//! process to deliver one.
//!
//! A PNG file is a fixed 8-byte signature followed by chunks:
//!
//! ```text
//! IHDR  width, height, 8 bits per channel, colour type 2 (RGB), no interlace
//! IDAT  the pixel rows, each preceded by one "filter" byte, compressed with zlib
//! IEND  (empty)
//! ```
//!
//! Each chunk is: 4 bytes payload length, 4 bytes type, payload, 4 bytes CRC-32 of type and
//! payload; all numbers big-endian.
//!
//! **Row filter.** Every row uses filter 1 ("Sub"): each byte is stored as its difference from
//! the same channel of the pixel to its left. In photographs neighbouring pixels are alike, so
//! the differences are small and compress far better than the raw values, at almost no cost.
//! Compression runs at the fastest level: a preview should arrive quickly, its size matters
//! little.
//!
//! The compressed bytes are not those of the C# (.NET's `ZLibStream` and `miniz_oxide` are
//! different compressors); the pixels a reader gets back are the same.

use super::Error;

/// Bytes per pixel of the pictures written here: red, green, blue.
pub(crate) const BYTES_PER_PIXEL: i32 = 3;

const BITS_PER_CHANNEL: u8 = 8;
const COLOUR_TYPE_RGB: u8 = 2;

/// The row filter "Sub" of the PNG specification.
const ROW_FILTER_SUB: u8 = 1;

/// `CompressionLevel.Fastest`.
const FASTEST_COMPRESSION_LEVEL: u8 = 1;

const SIGNATURE: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

const CRC_TABLE: [u32; 256] = build_crc_table();

/// Encodes a picture: `rgb_rows` holds the pixels row by row from the top, three bytes (red,
/// green, blue) per pixel, no padding between rows. Returns the bytes of the PNG file.
///
/// Fails with [`Error::Argument`] when the buffer length is not width x height x 3.
pub(crate) fn encode_rgb(width_pixels: i32, height_pixels: i32, rgb_rows: &[u8]) -> Result<Vec<u8>, Error> {
    throw_if_less_than_one(width_pixels, "widthPixels")?;
    throw_if_less_than_one(height_pixels, "heightPixels")?;
    let expected_bytes = i64::from(width_pixels) * i64::from(height_pixels) * i64::from(BYTES_PER_PIXEL);
    if rgb_rows.len() as u64 != expected_bytes as u64 {
        return Err(Error::Argument {
            message: format!(
                "A {width_pixels} x {height_pixels} RGB picture needs {expected_bytes} bytes, not {}.",
                rgb_rows.len()
            ),
            parameter_name: "rgbRows",
        });
    }

    let mut file = Vec::new();
    file.extend_from_slice(&SIGNATURE);

    const HEADER_PAYLOAD_BYTES: usize = 13;
    let mut header = [0_u8; HEADER_PAYLOAD_BYTES];
    header[0..4].copy_from_slice(&width_pixels.to_be_bytes());
    header[4..8].copy_from_slice(&height_pixels.to_be_bytes());
    header[8] = BITS_PER_CHANNEL;
    header[9] = COLOUR_TYPE_RGB;
    header[10] = 0; // compression method: the only one defined
    header[11] = 0; // filter method: the only one defined
    header[12] = 0; // not interlaced
    write_chunk(&mut file, b"IHDR", &header);

    write_chunk(&mut file, b"IDAT", &compress_rows(width_pixels, height_pixels, rgb_rows));
    write_chunk(&mut file, b"IEND", &[]);
    Ok(file)
}

fn throw_if_less_than_one(value: i32, parameter_name: &'static str) -> Result<(), Error> {
    if value < 1 {
        return Err(Error::ArgumentOutOfRange {
            message: format!("{parameter_name} ('{value}') must be greater than or equal to '1'."),
            parameter_name,
        });
    }

    Ok(())
}

/// Applies the Sub filter to every row and compresses the result as one zlib stream.
fn compress_rows(width_pixels: i32, height_pixels: i32, rgb_rows: &[u8]) -> Vec<u8> {
    let bytes_per_pixel = BYTES_PER_PIXEL as usize;
    let row_bytes = width_pixels as usize * bytes_per_pixel;
    let mut filtered_rows = Vec::with_capacity(height_pixels as usize * (1 + row_bytes));

    for source in rgb_rows.chunks_exact(row_bytes) {
        filtered_rows.push(ROW_FILTER_SUB);

        // The first pixel has no left neighbour and is stored as it is.
        filtered_rows.extend_from_slice(&source[..bytes_per_pixel]);
        for index in bytes_per_pixel..row_bytes {
            filtered_rows.push(source[index].wrapping_sub(source[index - bytes_per_pixel]));
        }
    }

    miniz_oxide::deflate::compress_to_vec_zlib(&filtered_rows, FASTEST_COMPRESSION_LEVEL)
}

fn write_chunk(file: &mut Vec<u8>, chunk_type: &[u8; 4], payload: &[u8]) {
    file.extend_from_slice(&(payload.len() as i32).to_be_bytes());
    file.extend_from_slice(chunk_type);
    file.extend_from_slice(payload);

    let crc = update_crc(update_crc(u32::MAX, chunk_type), payload) ^ u32::MAX;
    file.extend_from_slice(&crc.to_be_bytes());
}

/// CRC-32 as PNG (and zip) define it: polynomial 0xEDB88320 in its reflected form, start value
/// and final inversion of all ones (the caller does both).
fn update_crc(mut crc: u32, bytes: &[u8]) -> u32 {
    for value in bytes {
        crc = CRC_TABLE[((crc ^ u32::from(*value)) & 0xFF) as usize] ^ (crc >> 8);
    }

    crc
}

const fn build_crc_table() -> [u32; 256] {
    const REFLECTED_POLYNOMIAL: u32 = 0xEDB8_8320;
    const BITS_PER_BYTE: u32 = 8;
    let mut table = [0_u32; 256];
    let mut value = 0;
    while value < table.len() {
        let mut remainder = value as u32;
        let mut bit = 0;
        while bit < BITS_PER_BYTE {
            remainder = if (remainder & 1) != 0 { REFLECTED_POLYNOMIAL ^ (remainder >> 1) } else { remainder >> 1 };
            bit += 1;
        }

        table[value] = remainder;
        value += 1;
    }

    table
}

#[cfg(test)]
mod tests {
    //! The C# has no tests of its own for this file (it is exercised through the preview tests of
    //! the FFmpeg folder). These check the file structure against the PNG specification.

    use super::*;

    /// Splits a PNG into (type, payload) chunks, checking every CRC with a bitwise CRC-32.
    fn read_chunks(png: &[u8]) -> Vec<(String, Vec<u8>)> {
        assert_eq!(SIGNATURE, png[..8]);
        let mut chunks = Vec::new();
        let mut position = 8;
        while position < png.len() {
            let length = u32::from_be_bytes(png[position..position + 4].try_into().unwrap()) as usize;
            let type_and_payload = &png[position + 4..position + 8 + length];
            let stored_crc = u32::from_be_bytes(png[position + 8 + length..position + 12 + length].try_into().unwrap());

            let mut crc = u32::MAX;
            for byte in type_and_payload {
                crc ^= u32::from(*byte);
                for _ in 0..8 {
                    crc = if crc & 1 != 0 { 0xEDB8_8320 ^ (crc >> 1) } else { crc >> 1 };
                }
            }

            assert_eq!(stored_crc, crc ^ u32::MAX);
            chunks.push((String::from_utf8(type_and_payload[..4].to_vec()).unwrap(), type_and_payload[4..].to_vec()));
            position += 12 + length;
        }

        chunks
    }

    #[test]
    fn a_picture_comes_back_from_the_file_pixel_for_pixel() {
        const WIDTH: i32 = 5;
        const HEIGHT: i32 = 3;
        let pixels: Vec<u8> = (0..WIDTH * HEIGHT * 3).map(|index| (index * 37 % 251) as u8).collect();

        let png = encode_rgb(WIDTH, HEIGHT, &pixels).unwrap();

        let chunks = read_chunks(&png);
        assert_eq!(vec!["IHDR", "IDAT", "IEND"], chunks.iter().map(|chunk| chunk.0.as_str()).collect::<Vec<_>>());
        assert_eq!(vec![0, 0, 0, 5, 0, 0, 0, 3, 8, 2, 0, 0, 0], chunks[0].1);
        assert!(chunks[2].1.is_empty());

        let filtered = miniz_oxide::inflate::decompress_to_vec_zlib(&chunks[1].1).unwrap();
        let row_bytes = (WIDTH * 3) as usize;
        assert_eq!(HEIGHT as usize * (1 + row_bytes), filtered.len());
        let mut decoded = Vec::new();
        for row in filtered.chunks_exact(1 + row_bytes) {
            assert_eq!(ROW_FILTER_SUB, row[0]);
            let start = decoded.len();
            for (index, byte) in row[1..].iter().enumerate() {
                let left = if index >= 3 { decoded[start + index - 3] } else { 0_u8 };
                decoded.push(byte.wrapping_add(left));
            }
        }

        assert_eq!(pixels, decoded);
    }

    #[test]
    fn a_buffer_of_the_wrong_length_or_an_empty_picture_is_refused() {
        assert!(matches!(encode_rgb(2, 2, &[0; 11]), Err(Error::Argument { .. })));
        assert!(matches!(encode_rgb(0, 2, &[]), Err(Error::ArgumentOutOfRange { parameter_name: "widthPixels", .. })));
        assert!(matches!(encode_rgb(2, -1, &[]), Err(Error::ArgumentOutOfRange { parameter_name: "heightPixels", .. })));
    }
}
