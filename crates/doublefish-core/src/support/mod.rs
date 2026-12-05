//! The .NET base-class pieces the C# engine leans on, with the same behaviour.
//!
//! Not a port of a C# folder. Always compiled, so every module can use it.

pub mod cancellation;
pub mod cmath;
pub mod dotnet_math;
pub mod dotnet_path;
pub mod dotnet_text;
pub mod dotnet_xml;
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
