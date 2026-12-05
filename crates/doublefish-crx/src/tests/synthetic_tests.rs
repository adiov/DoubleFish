//! Port of modules/DoubleFish.Crx/tests/DoubleFish.Crx.Tests/SyntheticTests.cs.
//!
//! Tests that need no clip: synthetic bit streams, wavelet round trips, header and container parsing.

use super::dotnet_random::DotnetRandom;
use super::{assert_equal_precision, assert_in_range, temp_file};
use crate::crm_file::parse_moov;
use crate::internal::entropy_decoder::{decode_qp_table, DecodeError};
use crate::internal::frame_header::FrameHeader;
use crate::internal::plane_decoder::{PlaneDecoder, QuantTables};
use crate::internal::wavelet;
use crate::*;

// ---- bit stream / Golomb-Rice layer -----------------------------------------------------------

/// Test-side MSB-first bit writer.
struct BitWriter {
    bytes: Vec<u8>,
    bit_count: usize,
}

impl BitWriter {
    fn new() -> BitWriter {
        BitWriter {
            bytes: Vec::new(),
            bit_count: 0,
        }
    }

    fn bit(&mut self, bit: u32) {
        if (self.bit_count & 7) == 0 {
            self.bytes.push(0);
        }
        if bit != 0 {
            *self.bytes.last_mut().unwrap() |= 0x80 >> (self.bit_count & 7);
        }
        self.bit_count += 1;
    }

    fn bits(&mut self, value: u32, count: u32) {
        for i in (0..count).rev() {
            self.bit((value >> i) & 1);
        }
    }
}

fn zig_zag(v: i32) -> u32 {
    if v < 0 {
        (-2 * v as i64 - 1) as u32
    } else {
        (2 * v as i64) as u32
    }
}

fn next_k(k: u32, code: u32, cap: i32) -> u32 {
    let t = code >> k;
    let n = k as i32 - (code < ((1u32 << k) >> 1)) as i32 + (t > 2) as i32 + (t > 5) as i32;
    n.min(cap) as u32
}

/// Encodes one top row of quantiser parameters the way the format defines it: each value is the
/// previous one plus a signed Golomb-Rice coded difference; 23 or more zeros announce an 8-bit literal.
fn encode_qp_top_row(values: &[i32]) -> Vec<u8> {
    let mut w = BitWriter::new();
    let mut k = 0u32;
    let mut previous = 0i32;
    for &v in values {
        let code = zig_zag(v - previous);
        previous = v;
        if (code >> k) >= 23 {
            assert!(code < 256, "test data must fit the 8-bit escape");
            w.bits(0, 23);
            w.bit(1);
            w.bits(code, 8);
        } else {
            w.bits(0, code >> k);
            w.bit(1);
            w.bits(code & ((1u32 << k) - 1), k);
        }
        k = next_k(k, code, 7);
    }
    w.bytes
}

fn decode_qp_row(stream: &[u8], width: usize) -> Result<Vec<i32>, DecodeError> {
    let mut padded = vec![0u8; stream.len() + 64];
    padded[..stream.len()].copy_from_slice(stream);
    let mut lines = vec![0i32; 2 * (width + 2)];
    let mut table = vec![0i32; width];
    decode_qp_table(
        &padded,
        stream.len(),
        width,
        1,
        &mut lines,
        &mut table,
        &CancellationToken::none(),
    )?;
    Ok(table)
}

fn is_format_error(e: DecodeError) -> bool {
    CrxError::from(e).is_format()
}

#[test]
fn all_one_bits_decode_to_constant_table() {
    let stream = [0xFFu8; 16];
    let table = decode_qp_row(&stream, 100).unwrap();
    assert!(table.iter().all(|&v| v == 4)); // every difference is 0; the format adds 4
}

#[test]
fn golomb_rice_row_round_trips() {
    for seed in [1, 2, 3] {
        let mut random = DotnetRandom::new(seed);
        let mut values = vec![0i32; 997];
        let mut current = 0;
        for value in values.iter_mut() {
            // Mostly small steps, a few large ones that force the escape code and long zero runs.
            let step = if random.next(20) == 0 {
                random.next_range(-100, 101)
            } else {
                random.next_range(-3, 4)
            };
            current += step;
            *value = current;
        }
        let stream = encode_qp_top_row(&values);
        let table = decode_qp_row(&stream, values.len()).unwrap();
        for i in 0..values.len() {
            assert_eq!(values[i] + 4, table[i], "seed {seed}, value {i}");
        }
    }
}

#[test]
fn truncated_bit_stream_throws_format_exception() {
    let mut random = DotnetRandom::new(7);
    let values: Vec<i32> = (0..500).map(|_| random.next_range(-40, 41)).collect();
    let stream = encode_qp_top_row(&values);
    let cut = &stream[..stream.len() / 2];
    assert!(is_format_error(
        decode_qp_row(cut, values.len()).unwrap_err()
    ));
}

#[test]
fn endless_zero_bits_throw_format_exception() {
    assert!(is_format_error(decode_qp_row(&[0u8; 32], 50).unwrap_err()));
}

// ---- wavelet -----------------------------------------------------------------------------------

/// Forward reversible 5/3 lifting of one line with symmetric extension (test reference).
pub(crate) fn forward(x: &[i32], low: &mut [i32], high: &mut [i32]) {
    let n = x.len();
    let n_low = n.div_ceil(2);
    let n_high = n / 2;
    for i in 0..n_high {
        let next = if 2 * i + 2 < n {
            x[2 * i + 2]
        } else {
            x[2 * i]
        };
        high[i] = x[2 * i + 1] - ((x[2 * i] + next) >> 1);
    }
    for i in 0..n_low {
        if n_high == 0 {
            low[i] = x[2 * i];
            continue;
        }
        let before = high[i.max(1) - 1];
        let after = high[i.min(n_high - 1)];
        low[i] = x[2 * i] + ((before + after + 2) >> 2);
    }
}

#[test]
fn horizontal_inverse_undoes_forward_transform() {
    for width in [2usize, 3, 7, 16, 17, 33, 64, 131, 514] {
        let mut random = DotnetRandom::new(width as i32);
        let x: Vec<i32> = (0..width).map(|_| random.next_range(-3000, 3000)).collect();
        let n_low = width.div_ceil(2);
        let n_high = width / 2;
        let mut low = vec![0i32; n_low];
        let mut high_padded = vec![0i32; n_high + 2];
        forward(&x, &mut low, &mut high_padded[1..1 + n_high]);
        high_padded[0] = high_padded[1];
        high_padded[n_high + 1] = high_padded[n_high];
        let mut result = vec![0i32; width];
        let mut tmp = vec![0i32; n_low + 1];
        wavelet::horizontal_inverse(&low, &high_padded, &mut result, width, &mut tmp);
        assert_eq!(x, result, "width {width}");
    }
}

#[test]
fn vertical_kernels_undo_forward_transform() {
    for height in [2usize, 3, 4, 5, 22, 271] {
        // 37 independent columns: every kernel sees a vector part and a scalar tail.
        const COLUMNS: usize = 37;
        let mut random = DotnetRandom::new(height as i32);
        let rows: Vec<Vec<i32>> = (0..height)
            .map(|_| {
                (0..COLUMNS)
                    .map(|_| random.next_range(-3000, 3000))
                    .collect()
            })
            .collect();
        let n_low = height.div_ceil(2);
        let n_high = height / 2;
        let mut low = vec![vec![0i32; COLUMNS]; n_low];
        let mut high = vec![vec![0i32; COLUMNS]; n_high];
        let mut column = vec![0i32; height];
        let mut l = vec![0i32; n_low];
        let mut h = vec![0i32; n_high];
        for c in 0..COLUMNS {
            for y in 0..height {
                column[y] = rows[y][c];
            }
            forward(&column, &mut l, &mut h);
            for i in 0..n_low {
                low[i][c] = l[i];
            }
            for i in 0..n_high {
                high[i][c] = h[i];
            }
        }

        let mut result = vec![vec![0i32; COLUMNS]; height];
        let mut even_prev = vec![0i32; COLUMNS];
        let mut even_cur = vec![0i32; COLUMNS];
        let mut odd = vec![0i32; COLUMNS];
        wavelet::vertical_first(&low[0], &high[0], &mut even_cur, COLUMNS);
        result[0].copy_from_slice(&even_cur);
        let mut k = 0usize;
        while 2 * k + 1 < height {
            if k + 1 < n_low {
                std::mem::swap(&mut even_prev, &mut even_cur);
                if k + 1 < n_high {
                    wavelet::vertical_step(
                        &low[k + 1],
                        &high[k],
                        &high[k + 1],
                        &even_prev,
                        &mut even_cur,
                        &mut odd,
                        COLUMNS,
                    );
                } else {
                    wavelet::vertical_last_odd(
                        &low[k + 1],
                        &high[k],
                        &even_prev,
                        &mut even_cur,
                        &mut odd,
                        COLUMNS,
                    );
                }
                result[2 * k + 1].copy_from_slice(&odd);
                result[2 * k + 2].copy_from_slice(&even_cur);
            } else {
                wavelet::vertical_last_even(&high[k], &even_cur, &mut odd, COLUMNS);
                result[2 * k + 1].copy_from_slice(&odd);
            }
            k += 1;
        }
        for y in 0..height {
            assert_eq!(rows[y], result[y], "height {height}, row {y}");
        }
    }
}

#[test]
fn narrow_keeps_low_sixteen_bits() {
    let source: Vec<i32> = (0..100).map(|i| i * 4099 - 150000).collect();
    let mut narrowed = vec![0i16; source.len()];
    wavelet::narrow(&source, &mut narrowed, source.len());
    for i in 0..source.len() {
        assert_eq!(source[i] as i16, narrowed[i]);
    }
}

// ---- stream description, frame header, container ----------------------------------------------

fn write_u16(target: &mut [u8], offset: usize, value: u16) {
    target[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
}

pub(crate) fn write_u32(target: &mut [u8], offset: usize, value: u32) {
    target[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

fn write_u64(target: &mut [u8], offset: usize, value: u64) {
    target[offset..offset + 8].copy_from_slice(&value.to_be_bytes());
}

pub(crate) fn synthetic_cmp1() -> Vec<u8> {
    let mut p = vec![0u8; 84];
    write_u16(&mut p, 0, 0xFF10);
    write_u16(&mut p, 2, 80);
    write_u16(&mut p, 4, 0x200);
    write_u32(&mut p, 8, 1376);
    write_u32(&mut p, 12, 784);
    write_u32(&mut p, 16, 1376);
    write_u32(&mut p, 20, 784);
    p[24] = 12;
    p[25] = 0x40;
    p[26] = 0x33;
    write_u32(&mut p, 28, 872);
    p[32] = 0x80;
    write_u32(&mut p, 56, 0x80000000);
    p
}

pub(crate) fn synthetic_info() -> CrxStreamInfo {
    CrxStreamInfo::parse(&synthetic_cmp1()).unwrap()
}

#[test]
fn stream_info_parses_the_synthetic_layout() {
    let info = synthetic_info();
    assert_eq!(0x200, info.version);
    assert_eq!(1376, info.coded_width);
    assert_eq!(784, info.coded_height);
    assert_eq!(12, info.bits_per_sample);
    assert_eq!(12, info.median_bits);
    assert_eq!(4, info.plane_count);
    assert_eq!(CrxCfaLayout::Rggb, info.cfa_layout);
    assert_eq!(3, info.encoding_type);
    assert_eq!(3, info.wavelet_levels);
    assert_eq!(1, info.tile_count());
    assert_eq!(872, info.frame_header_size);
    assert_eq!(CrxSize::new(688, 392), info.get_plane_size(CrxScale::Full));
    assert_eq!(CrxSize::new(688, 392), info.get_mosaic_size(CrxScale::Half));
    assert_eq!(
        CrxSize::new(344, 196),
        info.get_mosaic_size(CrxScale::Quarter)
    );
    assert_eq!(
        CrxSize::new(172, 98),
        info.get_mosaic_size(CrxScale::Eighth)
    );
    assert_eq!(CrxSize::new(86, 49), info.get_plane_size(CrxScale::Eighth));
}

#[test]
fn stream_info_rejects_short_or_invalid_payloads() {
    assert!(CrxStreamInfo::parse(&[0u8; 20]).unwrap_err().is_format());
    let mut bad_version = synthetic_cmp1();
    bad_version[4] = 9;
    assert!(CrxStreamInfo::parse(&bad_version).unwrap_err().is_format());
    let mut odd_width = synthetic_cmp1();
    write_u32(&mut odd_width, 8, 1375);
    assert!(CrxStreamInfo::parse(&odd_width).unwrap_err().is_format());
}

#[test]
fn decoder_rejects_unsupported_streams() {
    let info = synthetic_info();
    assert!(CrxDecoder::new(
        &CrxStreamInfo {
            version: 0x100,
            ..info.clone()
        },
        1
    )
    .unwrap_err()
    .is_not_supported());
    assert!(CrxDecoder::new(
        &CrxStreamInfo {
            tile_width: 688,
            ..info.clone()
        },
        1
    )
    .unwrap_err()
    .is_not_supported());
    assert!(CrxDecoder::new(
        &CrxStreamInfo {
            wavelet_levels: 0,
            ..info.clone()
        },
        1
    )
    .unwrap_err()
    .is_not_supported());
    let ok = CrxDecoder::new(&info, 1).unwrap();
    assert_eq!(1, ok.plane_threads());
}

#[test]
fn empty_finest_bands_clear_reused_staging_with_guard_values() {
    let info = CrxStreamInfo {
        coded_width: 32,
        coded_height: 32,
        ..synthetic_info()
    };
    let quant = QuantTables::new(info.plane_width(), info.plane_height(), info.wavelet_levels);
    let mut plane = PlaneDecoder::new(&info, 0, &quant).unwrap();
    let header = FrameHeader::new();
    let sample = [0u8; 8];
    let mut staging = vec![-1i32; plane.finest_band_staging_samples()];

    plane.begin(&header, info.wavelet_levels as usize);
    let mut rest: &mut [i32] = &mut staging;
    for band in 0..3 {
        let (rows, tail) = rest.split_at_mut(plane.band_staging_samples(band));
        plane
            .stage_finest_band(band, &sample, &quant, rows, &CancellationToken::none())
            .unwrap();
        rest = tail;
    }
    assert!(rest.is_empty());

    assert!(staging.iter().all(|&value| value == 0));
}

/// A structurally valid frame header (all sizes zero except those given).
fn build_frame_header(qp_size: u32, padding: u16, band_size: u32) -> Vec<u8> {
    let mut h = vec![0u8; 872];
    let plane_size = 10 * band_size;
    let tile_size = qp_size + padding as u32 + 4 * plane_size;
    write_u16(&mut h, 0, 0xFF11);
    write_u16(&mut h, 2, 16);
    write_u32(&mut h, 4, tile_size);
    write_u16(&mut h, 10, 0x4000);
    write_u32(&mut h, 12, qp_size);
    write_u16(&mut h, 16, padding);
    let mut p = 20usize;
    for plane in 0..4u8 {
        write_u16(&mut h, p, 0xFF12);
        write_u16(&mut h, p + 2, 8);
        write_u32(&mut h, p + 4, plane_size);
        h[p + 8] = (plane << 4) | if plane == 2 { 0 } else { 8 };
        p += 12;
        for band in 0..10u16 {
            write_u16(&mut h, p, 0xFF13);
            write_u16(&mut h, p + 2, 16);
            write_u32(&mut h, p + 4, band_size);
            write_u16(&mut h, p + 8, band << 12);
            write_u16(&mut h, p + 10, band + 1);
            write_u32(&mut h, p + 12, 1);
            write_u16(&mut h, p + 16, 3);
            p += 20;
        }
    }
    h
}

#[test]
fn frame_header_locates_planes_after_quantiser_table_and_padding() {
    let info = synthetic_info();
    const QP: usize = 1003;
    const PADDING: usize = 5;
    const BAND: usize = 16;
    let mut sample = vec![0u8; 872 + QP + PADDING + 40 * BAND];
    sample[..872].copy_from_slice(&build_frame_header(QP as u32, PADDING as u16, BAND as u32));
    let mut header = FrameHeader::new();
    header.parse(&sample, &info).unwrap();
    assert_eq!(872, header.qp_offset);
    assert_eq!(QP as i32, header.qp_size);
    // The trap of note 08: plane data starts after the table AND its padding.
    assert_eq!((872 + QP + PADDING) as i32, header.planes[0].offset);
    assert_eq!(
        (872 + QP + PADDING + 10 * BAND) as i32,
        header.planes[1].offset
    );
    assert!(header.planes[0].supports_partial);
    assert!(!header.planes[2].supports_partial);
    let b = header.bands[3 * FrameHeader::MAX_BANDS + 9];
    assert_eq!((872 + QP + PADDING + 39 * BAND) as i32, b.offset);
    assert_eq!(BAND as i32 - 3, b.data_size);
    assert_eq!(10u32, b.q_step_mult);
    assert_eq!(1, b.q_step_base);
}

#[test]
fn frame_header_rejects_truncated_and_corrupt_frames() {
    let info = synthetic_info();
    let header = build_frame_header(1000, 0, 16);
    let mut parser = FrameHeader::new();

    assert!(parser.parse(&header[..500], &info).unwrap_err().is_format()); // shorter than the header
    assert!(parser.parse(&header, &info).unwrap_err().is_format()); // no payload at all
    let mut full = vec![0u8; 872 + 1000 + 40 * 16];
    full[..872].copy_from_slice(&header);
    parser.parse(&full, &info).unwrap(); // sanity: valid
    assert!(parser
        .parse(&full[..full.len() - 1], &info)
        .unwrap_err()
        .is_format()); // one byte short

    let mut bad_marker = full.clone();
    bad_marker[20] = 0;
    assert!(parser.parse(&bad_marker, &info).unwrap_err().is_format());
    let mut huge_band = full.clone();
    write_u32(&mut huge_band, 20 + 12 + 4, 0x7FFFFFFF);
    assert!(parser.parse(&huge_band, &info).unwrap_err().is_format());
}

#[test]
fn decoder_throws_format_exception_on_garbage() {
    let info = synthetic_info();
    let mut decoder = CrxDecoder::new(&info, 1).unwrap();
    let none = CancellationToken::none();
    let mut mosaic = vec![0u16; 172 * 98];
    assert!(decoder
        .decode_bayer(&[0u8; 100], CrxScale::Eighth, &mut mosaic, &none)
        .unwrap_err()
        .is_format());
    // A valid header followed by zero bytes: the quantiser table never terminates.
    let mut sample = vec![0u8; 872 + 1000 + 40 * 16];
    sample[..872].copy_from_slice(&build_frame_header(1000, 0, 16));
    assert!(decoder
        .decode_bayer(&sample, CrxScale::Eighth, &mut mosaic, &none)
        .unwrap_err()
        .is_format());
    assert!(decoder
        .decode_bayer(&sample, CrxScale::Full, &mut mosaic, &none)
        .unwrap_err()
        .is_argument());
}

pub(crate) fn make_box(box_type: &str, parts: &[&[u8]]) -> Vec<u8> {
    let size = 8 + parts.iter().map(|p| p.len()).sum::<usize>();
    let mut bytes = vec![0u8; size];
    write_u32(&mut bytes, 0, size as u32);
    bytes[4..8].copy_from_slice(box_type.as_bytes());
    let mut o = 8;
    for p in parts {
        bytes[o..o + p.len()].copy_from_slice(p);
        o += p.len();
    }
    bytes
}

fn u32s(values: &[u32]) -> Vec<u8> {
    let mut b = vec![0u8; 4 * values.len()];
    for (i, &v) in values.iter().enumerate() {
        write_u32(&mut b, 4 * i, v);
    }
    b
}

pub(crate) fn build_moov(sizes: &[u32], chunk_offsets: &[u64], samples_per_chunk: u32) -> Vec<u8> {
    build_moov_with(
        sizes,
        chunk_offsets,
        samples_per_chunk,
        0,
        sizes.len() as u32,
        &synthetic_cmp1(),
    )
}

/// A moov payload with one CRAW video track. `fixed_size` and `declared_count` are written to stsz as
/// given (the per-sample list is only present when the fixed size is zero).
pub(crate) fn build_moov_with(
    sizes: &[u32],
    chunk_offsets: &[u64],
    samples_per_chunk: u32,
    fixed_size: u32,
    declared_count: u32,
    cmp1: &[u8],
) -> Vec<u8> {
    let mut iad1_payload = vec![0u8; 32];
    write_u16(&mut iad1_payload, 4, 1376);
    write_u16(&mut iad1_payload, 6, 784);
    let area: [u16; 8] = [8, 8, 1351, 775, 0, 0, 1375, 783];
    for (i, &v) in area.iter().enumerate() {
        write_u16(&mut iad1_payload, 16 + 2 * i, v);
    }
    let mut visual = vec![0u8; 78 + 4]; // sample entry body plus the two extra words
    write_u16(&mut visual, 24, 1344);
    write_u16(&mut visual, 26, 768);
    let craw = make_box(
        "CRAW",
        &[
            &visual,
            &make_box("CMP1", &[cmp1]),
            &make_box("CDI1", &[&[0u8; 4], &make_box("IAD1", &[&iad1_payload])]),
        ],
    );
    let stsd = make_box("stsd", &[&u32s(&[0, 1]), &craw]);
    let stts = make_box("stts", &[&u32s(&[0, 1, sizes.len() as u32, 1001])]);
    let stsc = make_box("stsc", &[&u32s(&[0, 1, 1, samples_per_chunk, 1])]);
    let stsz = if fixed_size != 0 {
        make_box("stsz", &[&u32s(&[0, fixed_size, declared_count])])
    } else {
        make_box("stsz", &[&u32s(&[0, 0, declared_count]), &u32s(sizes)])
    };
    let mut co64_body = vec![0u8; 8 + 8 * chunk_offsets.len()];
    write_u32(&mut co64_body, 4, chunk_offsets.len() as u32);
    for (i, &v) in chunk_offsets.iter().enumerate() {
        write_u64(&mut co64_body, 8 + 8 * i, v);
    }
    let stbl = make_box(
        "stbl",
        &[&stsd, &stts, &stsc, &stsz, &make_box("co64", &[&co64_body])],
    );
    let mut hdlr_body = vec![0u8; 24];
    hdlr_body[8..12].copy_from_slice(b"vide");
    let mut mdhd_body = vec![0u8; 24];
    write_u32(&mut mdhd_body, 12, 60000);
    // The payload of moov (what parse_moov expects).
    make_box(
        "trak",
        &[&make_box(
            "mdia",
            &[
                &make_box("mdhd", &[&mdhd_body]),
                &make_box("hdlr", &[&hdlr_body]),
                &make_box("minf", &[&stbl]),
            ],
        )],
    )
}

#[test]
fn container_parser_builds_the_sample_table() {
    // Frame sizes are above the 872-byte frame header: smaller frames are rejected as invalid.
    let moov = build_moov(&[1000, 1100, 1200, 1300, 1400], &[10000, 50000, 90000], 2);
    let (video, frames) = parse_moov(&moov, 1_000_000, false).unwrap();
    assert_eq!(5, video.frame_count);
    assert_eq!(5, video.declared_frame_count);
    assert_eq!(60000, video.frame_rate_numerator);
    assert_eq!(1001, video.frame_rate_denominator);
    assert_eq!(CrxRect::new(8, 8, 1344, 768), video.picture_window);
    assert_eq!(CrxSize::new(1344, 768), video.display_size);
    assert_eq!(
        CrxRect::new(4, 4, 672, 384),
        video.get_picture_window(CrxScale::Half)
    );
    assert_eq!(
        CrxRect::new(2, 2, 336, 192),
        video.get_picture_window(CrxScale::Quarter)
    );
    assert_eq!(
        vec![
            CrmFrameEntry::new(10000, 1000),
            CrmFrameEntry::new(11000, 1100),
            CrmFrameEntry::new(50000, 1200),
            CrmFrameEntry::new(51200, 1300),
            CrmFrameEntry::new(90000, 1400),
        ],
        frames
    );
}

#[test]
fn container_parser_detects_truncated_files() {
    // Frame 2 (offset 50000, size 1200) ends beyond a file of 50500 bytes.
    let moov = build_moov(&[1000, 1100, 1200], &[10000, 50000], 2);
    let e = parse_moov(&moov, 50500, true).unwrap_err();
    assert!(e.is_format());
    assert!(e.message().contains("truncated"));
    assert!(e.message().contains("Frame 2"));
    assert!(parse_moov(&[0u8; 40], 1000, false).unwrap_err().is_format());
}

#[test]
fn open_rejects_files_without_movie_box() {
    let path = temp_file();
    std::fs::write(&path, make_box("ftyp", &[&[0u8; 16]])).unwrap();
    let result = CrmFile::open(&path);
    let _ = std::fs::remove_file(&path);
    assert!(result.unwrap_err().is_format());
}

// ---- linearisation and preview ------------------------------------------------------------------

#[test]
fn linearisation_reproduces_every_sample_point_of_the_note() {
    let table = CrxLinearization::default_table();
    assert_eq!(34, CrxLinearization::samples().len());
    for &(code, linear) in CrxLinearization::samples() {
        assert_eq!(linear, table.get(code));
    }
}

#[test]
fn linearisation_follows_the_stated_construction() {
    let table = CrxLinearization::default_table();
    let line = |c: i32| 448 + (c as f64 / 4.0).round() as i32; // MidpointRounding.AwayFromZero
    assert_eq!(448, table.get(0));
    assert_eq!(512, table.get(CrxLinearization::CODE_BLACK));
    assert_eq!(904, CrxLinearization::LINEAR_TOE_END);
    for c in 0..=CrxLinearization::LINEAR_TOE_END {
        assert_eq!(line(c), table.get(c));
    }
    // Reference note 07: the line holds within one count up to code 918.
    for c in CrxLinearization::LINEAR_TOE_END + 1..=918 {
        assert_in_range(table.get(c) - line(c), -1, 1);
    }
    for c in 1..4096 {
        assert!(
            table.get(c) >= table.get(c - 1),
            "table must not decrease at code {c}"
        );
    }
    assert_in_range(table.get(911) - table.get(910), 0, 2);
    assert!(table.get(4075) < 16383);
    for c in 4076..4096 {
        assert_eq!(16383, table.get(c));
    }
    // The exponential fit of the note holds within 0.38 % between codes 1536 and 4040.
    for c in 1536..=4040 {
        let fit = 433.2 + 528.8 * 2.0f64.powf((c - 1536) as f64 / 516.3);
        assert_in_range(table.get(c) as f64 / fit, 0.9955, 1.0045);
    }
}

#[test]
fn linearisation_applies_table_and_black() {
    let codes: [u16; 5] = [0, 256, 1024, 4095, 60000];
    let mut linear = [0u16; 5];
    let mut signed = [0i16; 5];
    CrxLinearization::default_table()
        .apply(&codes, &mut linear)
        .unwrap();
    CrxLinearization::default_table()
        .apply_subtract_black(&codes, &mut signed)
        .unwrap();
    assert_eq!([448u16, 512, 710, 16383, 16383], linear);
    assert_eq!([-64i16, 0, 198, 15871, 15871], signed);
}

#[test]
fn canon_log2_clip_level_is_871_point_4_on_a_ten_bit_scale() {
    let curve = CrxPreview::build_canon_log2_table(36);
    assert_equal_precision(871.4, curve[16383] as f64 / 64.0, 1);
    assert_equal_precision(15.999, CrxPreview::scene_value(16383.0, 36), 3);
    assert_equal_precision(0.035388128, CrxPreview::canon_log2(0.0), 9);
    // Black (linear 512) sits at 4096 + 56064 * 0.035388 = 6080 = 95.0 on a 10-bit scale.
    assert_eq!(6080, curve[512]);
    // The published code-value form: 0.092864 + 0.241361 * log10(87.099 x + 1) at 10-bit full scale.
    let x = 0.18f64;
    let published = (0.092864125 + 0.24136077 * (87.09937546 * x + 1.0).log10()) * 1023.0;
    assert_equal_precision(published, 64.0 + 876.0 * CrxPreview::canon_log2(x), 1);
}

#[test]
fn default_matrix_uses_neutral_trim_and_custom_trim_multiplies_on_the_right() {
    let model = CrxPreview::MODEL_MATRIX;
    assert_eq!(model, CrxPreview::default_camera_to_cinema_gamut());
    // Swapping red and blue in the input trim swaps the columns of the model matrix.
    let matrix = CrxPreview::camera_to_cinema_gamut(&[0, 0, 2048, 0, 2048, 0, 2048, 0, 0]).unwrap();
    for (row, original) in matrix.chunks_exact(3).zip(model.chunks_exact(3)) {
        assert_eq!(row, [original[2], original[1], original[0]]);
    }
}

#[test]
fn preview_develops_neutral_cells_to_equal_channels() {
    // A mosaic of saturated samples: every channel must land on the clip level (rows of the matrix sum to ~1).
    const W: i32 = 8;
    const H: i32 = 4;
    let preview = || CrxPreview::new(&CrxPreviewOptions::default()).unwrap();
    let mut mosaic = vec![4095u16; (W * H) as usize];
    let mut rgb = vec![0u16; (3 * (W / 2) * (H / 2)) as usize];
    preview()
        .develop(&mosaic, W, H, CrxCfaLayout::Rggb, None, &mut rgb)
        .unwrap();
    for &v in &rgb {
        assert_in_range(v as f64 / 64.0, 871.2, 871.6);
    }

    // Black level in, video black out.
    mosaic.fill(256);
    preview()
        .develop(
            &mosaic,
            W,
            H,
            CrxCfaLayout::Rggb,
            Some(CrxRect::new(2, 2, 4, 2)),
            &mut rgb[..6],
        )
        .unwrap();
    assert!(rgb[..6].iter().all(|&v| v == 6080));
    assert!(preview()
        .develop(
            &mosaic,
            W,
            H,
            CrxCfaLayout::Rggb,
            Some(CrxRect::new(1, 0, 4, 2)),
            &mut rgb
        )
        .unwrap_err()
        .is_argument());
}
