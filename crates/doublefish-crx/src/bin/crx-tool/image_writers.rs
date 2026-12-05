//! Port of modules/DoubleFish.Crx/tools/crx-tool/ImageWriters.cs.
//!
//! One difference: the C# compresses the PNG data with the zlib of .NET (`CompressionLevel.Fastest`).
//! This crate has no dependencies, so the PNG data is written as stored (uncompressed) deflate
//! blocks: the files are valid and hold the same pixels, but they are larger and not byte-identical.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Little-endian 16-bit samples, no header.
pub fn write_raw16(path: &Path, samples: &[u16]) -> std::io::Result<()> {
    let mut f = BufWriter::with_capacity(1 << 20, File::create(path)?);
    for &sample in samples {
        f.write_all(&sample.to_le_bytes())?;
    }
    f.flush()
}

/// Binary PGM (P5) with big-endian 16-bit samples; the values are written unchanged.
pub fn write_pgm(
    path: &Path,
    samples: &[u16],
    width: usize,
    height: usize,
    max_value: i32,
) -> std::io::Result<()> {
    let mut f = BufWriter::with_capacity(1 << 20, File::create(path)?);
    f.write_all(format!("P5\n{width} {height}\n{max_value}\n").as_bytes())?;
    let mut row = vec![0u8; width * 2];
    for y in 0..height {
        let src = &samples[y * width..(y + 1) * width];
        for (bytes, &sample) in row.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            *bytes = sample.to_be_bytes();
        }
        f.write_all(&row)?;
    }
    f.flush()
}

/// 16-bit PNG, grey (1 channel) or RGB (3 channels). `shift` scales the samples up for viewing.
pub fn write_png(
    path: &Path,
    samples: &[u16],
    width: usize,
    height: usize,
    channels: usize,
    shift: u32,
) -> std::io::Result<()> {
    let mut f = BufWriter::with_capacity(1 << 20, File::create(path)?);
    f.write_all(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A])?;
    let mut header = [0u8; 13];
    header[..4].copy_from_slice(&(width as i32).to_be_bytes());
    header[4..8].copy_from_slice(&(height as i32).to_be_bytes());
    header[8] = 16;
    header[9] = if channels == 3 { 2 } else { 0 };
    write_chunk(&mut f, b"IHDR", &header)?;

    // The picture: one filter byte (0 = none) and the big-endian samples per row.
    let row_samples = width * channels;
    let mut raw = Vec::with_capacity(height * (1 + row_samples * 2));
    for y in 0..height {
        raw.push(0u8);
        for &sample in &samples[y * row_samples..(y + 1) * row_samples] {
            let value = ((sample as u32) << shift).min(65535) as u16;
            raw.extend_from_slice(&value.to_be_bytes());
        }
    }
    write_chunk(&mut f, b"IDAT", &zlib_stored(&raw))?;
    write_chunk(&mut f, b"IEND", &[])?;
    f.flush()
}

/// A zlib stream of stored deflate blocks.
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + raw.len() / 65535 * 5 + 16);
    out.extend_from_slice(&[0x78, 0x01]);
    let mut blocks = raw.chunks(65535).peekable();
    if blocks.peek().is_none() {
        out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    }
    while let Some(block) = blocks.next() {
        out.push(u8::from(blocks.peek().is_none()));
        let length = block.len() as u16;
        out.extend_from_slice(&length.to_le_bytes());
        out.extend_from_slice(&(!length).to_le_bytes());
        out.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for part in raw.chunks(5552) {
        for &byte in part {
            a += byte as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

const CRC_TABLE: [u32; 256] = build_crc_table();

const fn build_crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                0xEDB88320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[n] = c;
        n += 1;
    }
    t
}

fn crc(mut value: u32, data: &[u8]) -> u32 {
    for &b in data {
        value = CRC_TABLE[((value ^ b as u32) & 0xFF) as usize] ^ (value >> 8);
    }
    value
}

fn write_chunk(s: &mut impl Write, chunk_type: &[u8; 4], data: &[u8]) -> std::io::Result<()> {
    s.write_all(&(data.len() as i32).to_be_bytes())?;
    s.write_all(chunk_type)?;
    s.write_all(data)?;
    let value = crc(crc(0xFFFFFFFF, chunk_type), data) ^ 0xFFFFFFFF;
    s.write_all(&value.to_be_bytes())
}
