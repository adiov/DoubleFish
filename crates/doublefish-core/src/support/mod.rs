//! The .NET base-class pieces the C# engine leans on, with the same behaviour.
//!
//! Not a port of a C# folder. Always compiled, so every module can use it.

pub mod calendar;
pub mod cancellation;
pub mod cmath;
pub mod dotnet_math;
pub mod dotnet_path;
pub mod dotnet_text;
pub mod dotnet_xml;
#[cfg(feature = "api")]
mod rotations;
#[cfg(feature = "api")]
pub use rotations::{pack_rotations, unpack_rotations, unpack_rotations_with_cancellation};
#[cfg(test)]
pub(crate) mod test_support;
pub mod time_span;
pub mod user_folders;

/// Standard padded Base64, as written by `Convert.ToBase64String`.
pub fn base64_encode(bytes: &[u8]) -> String {
    const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let group = u32::from(chunk[0]) << 16 | u32::from(*chunk.get(1).unwrap_or(&0)) << 8 | u32::from(*chunk.get(2).unwrap_or(&0));
        for index in 0..4 {
            if index <= chunk.len() {
                text.push(BASE64[(group >> (18 - 6 * index) & 63) as usize] as char);
            } else {
                text.push('=');
            }
        }
    }
    text
}

/// The bytes of a Base64 text with padding, as `System.Text.Json` reads a `byte[]`.
pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let padding = bytes.iter().rev().take_while(|byte| **byte == b'=').count();
    if padding > 2 {
        return None;
    }
    let mut decoded = Vec::with_capacity(bytes.len() / 4 * 3);
    for (index, chunk) in bytes.chunks_exact(4).enumerate() {
        let last = (index + 1) * 4 == bytes.len();
        let mut group = 0_u32;
        for (position, byte) in chunk.iter().enumerate() {
            let value = match byte {
                b'A'..=b'Z' => byte - b'A',
                b'a'..=b'z' => byte - b'a' + 26,
                b'0'..=b'9' => byte - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' if last && position >= 4 - padding => 0,
                _ => return None,
            };
            group = group << 6 | u32::from(value);
        }
        let kept = if last { 3 - padding } else { 3 };
        decoded.extend_from_slice(&group.to_be_bytes()[1..1 + kept]);
    }
    Some(decoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_is_the_dotnet_one() {
        for (bytes, text) in [(&b""[..], ""), (b"A", "QQ=="), (b"AB", "QUI="), (b"ABC", "QUJD"), (&[1, 2, 3, 255][..], "AQID/w==")] {
            assert_eq!(base64_encode(bytes), text);
            assert_eq!(base64_decode(text).as_deref(), Some(bytes));
        }
        assert_eq!(base64_decode("QQ="), None);
        assert_eq!(base64_decode("Q=Q="), None);
        assert_eq!(base64_decode("QUJD===="), None);
    }
}
