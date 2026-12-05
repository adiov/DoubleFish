//! Port of src/DoubleFish.Core/FFmpeg/DpxStorage.cs.

use super::Result;
use crate::api::{ExportRequest, MediaInfo};

/// Fails with an I/O error when the destination of a DPX export has less free space than its
/// pictures need. Checked on Windows only, like the C#; elsewhere nothing is checked.
#[cfg(windows)]
pub(crate) fn check_available_space(request: &ExportRequest, source: &MediaInfo, frame_count: i64) -> Result<()> {
    use super::Error;
    use crate::support::dotnet_path;
    use std::os::windows::fs::MetadataExt;

    if frame_count <= 0 {
        return Ok(());
    }

    let full_path = dotnet_path::get_full_path(&request.output_path).map_err(|message| Error::argument(message, "path"))?;
    let Some(directory) = dotnet_path::get_directory_name(&full_path) else {
        return Ok(());
    };

    let (width, height) = request.get_encoded_dimensions(Some(source));
    let bytes_per_pixel: i64 = if request.encoder.bit_depth == 16 { 6 } else { 4 };
    let bytes = i64::from(width)
        .checked_mul(i64::from(height))
        .and_then(|bytes| bytes.checked_mul(bytes_per_pixel))
        .and_then(|bytes| bytes.checked_mul(frame_count))
        .ok_or(Error::Overflow)?;

    // NTFS-compressed directories can need less on-disk storage than the picture payload.
    const FILE_ATTRIBUTE_COMPRESSED: u32 = 0x800;
    match std::fs::metadata(&directory) {
        Ok(metadata) if metadata.file_attributes() & FILE_ATTRIBUTE_COMPRESSED != 0 => return Ok(()),
        Ok(_) => {}
        // IOException or UnauthorizedAccessException in the C#.
        Err(_) => return Ok(()),
    }

    if let Some(available) = get_available_bytes(&directory) {
        if bytes as u64 > available {
            const GIBIBYTE: f64 = 1024.0 * 1024.0 * 1024.0;
            return Err(Error::Io(std::io::Error::other(format!(
                "The DPX pictures need at least {} GiB. The destination has {} GiB available.",
                format_two_decimals(bytes as f64 / GIBIBYTE),
                format_two_decimals(available as f64 / GIBIBYTE)
            ))));
        }
    }

    Ok(())
}

#[cfg(not(windows))]
pub(crate) fn check_available_space(_request: &ExportRequest, _source: &MediaInfo, _frame_count: i64) -> Result<()> {
    Ok(())
}

/// The bytes the caller may still write into `directory`; `None` when the system does not say
/// (always, away from Windows, like the C#).
#[cfg(windows)]
pub fn get_available_bytes(directory: &str) -> Option<u64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(directory: *const u16, available: *mut u64, total_bytes: *mut u64, total_free_bytes: *mut u64) -> i32;
    }

    let wide: Vec<u16> = directory.encode_utf16().chain(std::iter::once(0)).collect();
    let (mut available, mut total_bytes, mut total_free_bytes) = (0_u64, 0_u64, 0_u64);
    // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the call, and the three
    // pointers are to live `u64` values.
    let succeeded = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut available, &mut total_bytes, &mut total_free_bytes) } != 0;
    succeeded.then_some(available)
}

#[cfg(not(windows))]
pub fn get_available_bytes(_directory: &str) -> Option<u64> {
    None
}

/// `value.ToString("0.00", CultureInfo.InvariantCulture)`: the digits of the format `0.##`
/// (`dotnet_text::format_double_custom`), with the decimals filled up to two.
#[cfg(any(windows, test))]
fn format_two_decimals(value: f64) -> String {
    let mut text = crate::support::dotnet_text::format_double_custom(value, 2);
    if !text.bytes().all(|byte| byte.is_ascii_digit() || matches!(byte, b'-' | b'.')) {
        // NaN and the infinities have no decimals.
        return text;
    }

    let decimals = text.find('.').map_or(0, |point| text.len() - point - 1);
    if decimals == 0 {
        text.push('.');
    }

    text.extend(std::iter::repeat_n('0', 2 - decimals));
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of .NET 10's `ToString("0.00")`: those of `0.##` in `dotnet_text`, filled up.
    #[test]
    fn two_decimals_are_always_written() {
        for (value, expected) in [(2.0, "2.00"), (1.5, "1.50"), (0.125, "0.13"), (189.812623, "189.81"), (0.0, "0.00"), (999.999, "1000.00")] {
            assert_eq!(expected, format_two_decimals(value), "{value}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn the_scratch_drive_reports_its_free_space() {
        let folder = std::env::temp_dir().to_string_lossy().into_owned();
        assert!(get_available_bytes(&folder).is_some());
        assert!(get_available_bytes("?:\\no such drive").is_none());
    }
}
