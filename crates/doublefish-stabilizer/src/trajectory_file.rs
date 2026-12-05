//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/TrajectoryFile.cs.
//!
//! This project's own trajectory cache. Little-endian binary, version 2:
//!
//! ```text
//! offset  size  content
//!      0     8  ASCII "OV180STB"
//!      8     4  uint32 version (2)
//!     12     4  uint32 header size in bytes (64); the records start there
//!     16     8  int64  frame count N
//!     24     4  uint32 frame-rate numerator
//!     28     4  uint32 frame-rate denominator
//!     32     4  int32  correction strength (0 none, 1 prioritise stability, 2 standard)
//!     36     4  uint32 flags: bit 0 = one status byte per frame follows the records; all other bits zero
//!     40     4  uint32 CRC-32 (IEEE 802.3, reflected, polynomial 0xEDB88320) of the whole file with
//!               these four bytes taken as zero
//!     44    20  reserved, zero
//!     64  48*N  per frame six float64: correction pan, tilt, roll, path pan, tilt, roll (degrees), all finite
//!  64+48N    N  (only with flag bit 0) per-frame status, see FrameStatus (bits 0..5 only)
//! ```
//!
//! The file length is exactly 64 + 48 N (+ N). The reader rejects everything else: a wrong length (also
//! trailing bytes), unknown flag bits, non-zero reserved bytes, unknown status bits, values that are not finite
//! numbers, and a checksum mismatch. Version 1 (the same layout with bytes 40..63 all zero and no checksum) is
//! still read, with every check except the checksum.

use std::io::Write;
use std::path::Path;

use crate::dotnet::{format_r, parse_digits_i32, parse_digits_i64, parse_float};
use crate::error::{argument, invalid_data, StabilizerError};
use crate::trajectory::{CorrectionStrength, FrameStatus, Trajectory};

const MAGIC: &[u8; 8] = b"OV180STB";
pub const CURRENT_VERSION: u32 = 2;
const HEADER_SIZE: usize = 64;
const CHECKSUM_OFFSET: usize = 40;
const KNOWN_STATUS_BITS: u8 = FrameStatus::FAILED.0
    | FrameStatus::LARGE_MOTION.0
    | FrameStatus::DRIFT_ANCHOR.0
    | FrameStatus::DRIFT_FAILED.0
    | FrameStatus::SATURATED.0
    | FrameStatus::MIXED_MOTION.0;
const CSV_MAGIC: &str = "# OV180STB-CSV 1";
const CSV_HEADER: &str = "frame,corr_pan,corr_tilt,corr_roll,path_pan,path_tilt,path_roll,status";

/// `Environment.NewLine`, which `TextWriter.WriteLine` appends.
const NEW_LINE: &str = if cfg!(windows) { "\r\n" } else { "\n" };

fn u32_at(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().expect("four bytes"))
}

fn i64_at(data: &[u8], offset: usize) -> i64 {
    i64::from_le_bytes(data[offset..offset + 8].try_into().expect("eight bytes"))
}

fn f64_at(data: &[u8], offset: usize) -> f64 {
    f64::from_le_bytes(data[offset..offset + 8].try_into().expect("eight bytes"))
}

pub fn write(path: impl AsRef<Path>, trajectory: &Trajectory) -> Result<(), StabilizerError> {
    let bytes = to_bytes(trajectory)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

pub fn write_to(stream: &mut dyn Write, trajectory: &Trajectory) -> Result<(), StabilizerError> {
    stream.write_all(&to_bytes(trajectory)?)?;
    Ok(())
}

/// The file image. Fails with an argument error for a trajectory with an undefined (NaN) correction.
pub fn to_bytes(trajectory: &Trajectory) -> Result<Vec<u8>, StabilizerError> {
    let undefined = trajectory.first_undefined_correction();
    if undefined >= 0 {
        return argument(format!(
            "The correction of frame {undefined} is undefined (NaN); such a trajectory is not written. (Parameter 'trajectory')"
        ));
    }

    let n = trajectory.frame_count();
    let status = trajectory.status();
    let mut buffer = vec![0u8; HEADER_SIZE + 48 * n + if status.is_some() { n } else { 0 }];
    buffer[..8].copy_from_slice(MAGIC);
    buffer[8..12].copy_from_slice(&CURRENT_VERSION.to_le_bytes());
    buffer[12..16].copy_from_slice(&(HEADER_SIZE as u32).to_le_bytes());
    buffer[16..24].copy_from_slice(&(n as i64).to_le_bytes());
    buffer[24..28].copy_from_slice(&(trajectory.fps_numerator() as u32).to_le_bytes());
    buffer[28..32].copy_from_slice(&(trajectory.fps_denominator() as u32).to_le_bytes());
    buffer[32..36].copy_from_slice(&(trajectory.strength() as i32).to_le_bytes());
    buffer[36..40].copy_from_slice(&(if status.is_some() { 1u32 } else { 0u32 }).to_le_bytes());
    for i in 0..n {
        let record = &mut buffer[HEADER_SIZE + 48 * i..HEADER_SIZE + 48 * (i + 1)];
        record[0..8].copy_from_slice(&trajectory.correction_pan()[i].to_le_bytes());
        record[8..16].copy_from_slice(&trajectory.correction_tilt()[i].to_le_bytes());
        record[16..24].copy_from_slice(&trajectory.correction_roll()[i].to_le_bytes());
        record[24..32].copy_from_slice(&trajectory.path_pan()[i].to_le_bytes());
        record[32..40].copy_from_slice(&trajectory.path_tilt()[i].to_le_bytes());
        record[40..48].copy_from_slice(&trajectory.path_roll()[i].to_le_bytes());
    }

    if let Some(status) = status {
        for i in 0..n {
            buffer[HEADER_SIZE + 48 * n + i] = status[i].0 & KNOWN_STATUS_BITS;
        }
    }

    let crc = crc32(&buffer, Some(CHECKSUM_OFFSET));
    buffer[CHECKSUM_OFFSET..CHECKSUM_OFFSET + 4].copy_from_slice(&crc.to_le_bytes());
    Ok(buffer)
}

pub fn read(path: impl AsRef<Path>) -> Result<Trajectory, StabilizerError> {
    from_bytes(&std::fs::read(path)?)
}

/// Parses a file image (C# `Read(ReadOnlySpan<byte>)`). Fails with `InvalidData` for anything that is not a
/// complete, intact file.
pub fn from_bytes(data: &[u8]) -> Result<Trajectory, StabilizerError> {
    if data.len() < HEADER_SIZE || &data[..8] != MAGIC {
        return invalid_data("Not a DoubleFish stabilisation trajectory (bad magic).");
    }

    let version = u32_at(data, 8);
    if !(version == 1 || version == CURRENT_VERSION) {
        return invalid_data(format!("Unsupported trajectory version {version}."));
    }

    let header = u32_at(data, 12);
    let n = i64_at(data, 16);
    let (num, den) = (u32_at(data, 24), u32_at(data, 28));
    let strength = i32::from_le_bytes(data[32..36].try_into().expect("four bytes"));
    let flags = u32_at(data, 36);
    let has_status = (flags & 1) != 0;
    if header != HEADER_SIZE as u32
        || n < 0
        || n > (i32::MAX / 64) as i64
        || num == 0
        || den == 0
        || num > i32::MAX as u32
        || den > i32::MAX as u32
        || !(0..=2).contains(&strength)
    {
        return invalid_data("Corrupt trajectory header.");
    }

    if (flags & !1u32) != 0 {
        return invalid_data(format!(
            "Unknown flag bits 0x{:X} in the trajectory header.",
            flags & !1u32
        ));
    }

    let reserved_from = if version == 1 {
        CHECKSUM_OFFSET
    } else {
        CHECKSUM_OFFSET + 4
    };
    if data[reserved_from..HEADER_SIZE].iter().any(|b| *b != 0) {
        return invalid_data("The reserved bytes of the trajectory header are not zero.");
    }

    let expected = HEADER_SIZE as i64 + 48 * n + if has_status { n } else { 0 };
    if data.len() as i64 != expected {
        return invalid_data(format!("The trajectory file is {} bytes long; its header ({n} frames) needs exactly {expected}.", data.len()));
    }

    if version >= 2 {
        let stored = u32_at(data, CHECKSUM_OFFSET);
        let actual = crc32(data, Some(CHECKSUM_OFFSET));
        if stored != actual {
            return invalid_data(format!("Trajectory checksum mismatch (stored 0x{stored:08X}, computed 0x{actual:08X}): the file is damaged."));
        }
    }

    let n = n as usize;
    let records = &data[HEADER_SIZE..HEADER_SIZE + 48 * n];
    let [cp, ct, cr, pp, pt, pr] = read_records(records, n);
    for column in [&cp, &ct, &cr, &pp, &pt, &pr] {
        if let Some(bad) = column.iter().position(|v| !v.is_finite()) {
            return invalid_data(format!(
                "Frame {bad} of the trajectory file holds a value that is not a finite number."
            ));
        }
    }

    let mut status: Option<Vec<FrameStatus>> = None;
    if has_status {
        let bytes = &data[HEADER_SIZE + 48 * n..HEADER_SIZE + 48 * n + n];
        let mut values = Vec::with_capacity(n);
        for (i, byte) in bytes.iter().enumerate() {
            if (byte & !KNOWN_STATUS_BITS) != 0 {
                return invalid_data(format!(
                    "Frame {i} of the trajectory file has unknown status bits 0x{byte:02X}."
                ));
            }

            values.push(FrameStatus(*byte));
        }

        status = Some(values);
    }

    let strength = CorrectionStrength::from_i32(strength).expect("checked above");
    Trajectory::new(
        num as i32,
        den as i32,
        pp,
        pt,
        pr,
        Some(cp),
        Some(ct),
        Some(cr),
        strength,
        status,
    )
}

/// The six columns of `n` records: correction pan, tilt, roll, path pan, tilt, roll.
pub(crate) fn read_records(records: &[u8], n: usize) -> [Vec<f64>; 6] {
    let mut columns: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(n));
    for i in 0..n {
        for (k, column) in columns.iter_mut().enumerate() {
            column.push(f64_at(records, 48 * i + 8 * k));
        }
    }

    columns
}

fn crc_table() -> &'static [u32; 256] {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u32; 256];
        for (i, entry) in table.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if (c & 1) != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }

            *entry = c;
        }

        table
    })
}

/// CRC-32 (IEEE) of `data` with the four bytes at `zero_at` taken as zero.
pub(crate) fn crc32(data: &[u8], zero_at: Option<usize>) -> u32 {
    let table = crc_table();
    let mut crc = 0xFFFF_FFFFu32;
    for (i, byte) in data.iter().enumerate() {
        let b = if zero_at.is_some_and(|z| i >= z && i < z + 4) {
            0
        } else {
            *byte
        };
        crc = table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }

    !crc
}

/// Text dump: a line `# OV180STB-CSV 1 fps=num/den strength=k`, the column header, then per frame
/// `frame,corr_pan,corr_tilt,corr_roll,path_pan,path_tilt,path_roll,status` (degrees, round-trip precision).
/// [`read_csv_str`] restores frame rate, strength and status from it.
pub fn write_csv(writer: &mut dyn Write, trajectory: &Trajectory) -> Result<(), StabilizerError> {
    writer.write_all(csv_text(trajectory).as_bytes())?;
    Ok(())
}

/// The text [`write_csv`] writes.
pub fn csv_text(trajectory: &Trajectory) -> String {
    let mut text = String::new();
    text.push_str(&format!(
        "{CSV_MAGIC} fps={}/{} strength={}{NEW_LINE}",
        trajectory.fps_numerator(),
        trajectory.fps_denominator(),
        trajectory.strength() as i32
    ));
    text.push_str(CSV_HEADER);
    text.push_str(NEW_LINE);
    for i in 0..trajectory.frame_count() {
        let status = trajectory.status().map_or(0, |s| s[i].0);
        text.push_str(&format!(
            "{i},{},{},{},{},{},{},{status}{NEW_LINE}",
            format_r(trajectory.correction_pan()[i]),
            format_r(trajectory.correction_tilt()[i]),
            format_r(trajectory.correction_roll()[i]),
            format_r(trajectory.path_pan()[i]),
            format_r(trajectory.path_tilt()[i]),
            format_r(trajectory.path_roll()[i]),
        ));
    }

    text
}

/// Writes the text dump to a file (UTF-8 without a byte-order mark).
pub fn write_csv_file(
    path: impl AsRef<Path>,
    trajectory: &Trajectory,
) -> Result<(), StabilizerError> {
    std::fs::write(path, csv_text(trajectory))?;
    Ok(())
}

/// Reads a trajectory from a text file; see [`read_csv_str`].
pub fn read_csv_file(
    path: impl AsRef<Path>,
    fps_numerator: Option<i32>,
    fps_denominator: Option<i32>,
) -> Result<Trajectory, StabilizerError> {
    let bytes = std::fs::read(path)?;
    let text = String::from_utf8_lossy(&bytes);
    read_csv_str(
        text.strip_prefix('\u{feff}').unwrap_or(&text),
        fps_numerator,
        fps_denominator,
    )
}

/// Reads a trajectory from text. Two layouts, never mixed within one file:
/// - SIX numbers per line (correction pan, tilt, roll, path pan, tilt, roll, degrees): the layout of the
///   reference's temporary analysis CSV (note 05, 4.1 step 6). The frame rate must be given; strength is
///   None (the file does not say), no status.
/// - EIGHT columns (frame index, the six numbers, status): this module's own dump, with its "# OV180STB-CSV"
///   line and column header. Frame rate, strength and status come from the file; a frame rate passed in must
///   agree with it. An own dump without the "#" line (earlier builds) is read with the given frame rate and
///   strength None.
///
/// Nothing is skipped silently: apart from empty lines, the optional "#" line and the optional column header
/// at the top, every line must parse completely, all lines must have the same number of columns, the frame
/// index column must count 0, 1, 2, ..., and every value must be a finite number. Otherwise an `InvalidData`
/// error names the line.
pub fn read_csv_str(
    text: &str,
    fps_numerator: Option<i32>,
    fps_denominator: Option<i32>,
) -> Result<Trajectory, StabilizerError> {
    if fps_numerator.is_none() != fps_denominator.is_none() {
        return argument("Give both the frame-rate numerator and denominator, or neither.");
    }

    let mut rows: Vec<[f64; 6]> = Vec::new();
    let mut statuses: Vec<FrameStatus> = Vec::new();
    let (mut columns, mut line_number) = (0usize, 0);
    let (mut saw_meta, mut saw_header) = (false, false);
    let (mut file_num, mut file_den): (Option<i32>, Option<i32>) = (None, None);
    let mut strength = CorrectionStrength::None;

    // TextReader.ReadLine ends a line at "\r\n", "\n" or "\r".
    let normalised = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<&str> = normalised.split('\n').collect();
    if lines.last() == Some(&"") {
        lines.pop();
    }

    for raw in lines {
        line_number += 1;
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }

        if line.starts_with('#') {
            if !rows.is_empty()
                || saw_meta
                || saw_header
                || !line.starts_with(&format!("{CSV_MAGIC} "))
            {
                return invalid_data(format!("Line {line_number}: unexpected comment line."));
            }

            saw_meta = true;
            for token in line[CSV_MAGIC.len()..].split(' ').filter(|t| !t.is_empty()) {
                let pair: Vec<&str> = token.split('=').collect();
                let rate: Vec<&str> = if pair.len() == 2 {
                    pair[1].split('/').collect()
                } else {
                    Vec::new()
                };
                let fps = if pair.len() == 2 && pair[0] == "fps" && rate.len() == 2 {
                    match (parse_digits_i32(rate[0]), parse_digits_i32(rate[1])) {
                        (Some(a), Some(b)) if a > 0 && b > 0 => Some((a, b)),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((a, b)) = fps {
                    (file_num, file_den) = (Some(a), Some(b));
                } else if let Some(s) = (pair.len() == 2 && pair[0] == "strength")
                    .then(|| parse_digits_i32(pair[1]))
                    .flatten()
                    .and_then(CorrectionStrength::from_i32)
                {
                    strength = s;
                } else {
                    return invalid_data(format!("Line {line_number}: cannot read '{token}'."));
                }
            }

            continue;
        }

        if rows.is_empty() && !saw_header && line.eq_ignore_ascii_case(CSV_HEADER) {
            saw_header = true;
            continue;
        }

        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if !(parts.len() == 6 || parts.len() == 8)
            || (columns != 0 && parts.len() != columns)
            || ((saw_meta || saw_header) && parts.len() != 8)
        {
            let wanted = if columns != 0 {
                columns.to_string()
            } else if saw_meta || saw_header {
                "8".to_string()
            } else {
                "6 (numbers only) or 8 (frame, six numbers, status)".to_string()
            };
            return invalid_data(format!(
                "Line {line_number}: {} columns; expected {wanted}.",
                parts.len()
            ));
        }

        columns = parts.len();
        let offset = if columns == 8 { 1 } else { 0 };
        let mut row = [0f64; 6];
        for k in 0..6 {
            match parse_float(parts[offset + k]) {
                Some(value) if value.is_finite() => row[k] = value,
                _ => {
                    return invalid_data(format!(
                        "Line {line_number}, column {}: '{}' is not a finite number.",
                        offset + k + 1,
                        parts[offset + k]
                    ));
                }
            }
        }

        if columns == 8 {
            if parse_digits_i64(parts[0]) != Some(rows.len() as i64) {
                return invalid_data(format!(
                    "Line {line_number}: frame index '{}' where {} is expected.",
                    parts[0],
                    rows.len()
                ));
            }

            match parse_digits_i32(parts[7]) {
                Some(value) if (value & !(KNOWN_STATUS_BITS as i32)) == 0 => {
                    statuses.push(FrameStatus(value as u8))
                }
                _ => {
                    return invalid_data(format!(
                        "Line {line_number}: status '{}' is not a known status value.",
                        parts[7]
                    ))
                }
            }
        }

        rows.push(row);
    }

    if let (Some(file_num), Some(fps_numerator)) = (file_num, fps_numerator) {
        if Some(file_num) != Some(fps_numerator) || file_den != fps_denominator {
            return invalid_data(format!(
                "The file says {file_num}/{} fps, the caller {fps_numerator}/{}.",
                file_den.unwrap_or(0),
                fps_denominator.unwrap_or(0)
            ));
        }
    }

    let Some(num) = file_num.or(fps_numerator) else {
        return invalid_data("The file does not state a frame rate; pass one.");
    };
    let den = file_den
        .or(fps_denominator)
        .expect("denominator given with the numerator");
    let column = |k: usize| -> Vec<f64> { rows.iter().map(|r| r[k]).collect() };
    Trajectory::new(
        num,
        den,
        column(3),
        column(4),
        column(5),
        Some(column(0)),
        Some(column(1)),
        Some(column(2)),
        strength,
        if columns == 8 { Some(statuses) } else { None },
    )
}
