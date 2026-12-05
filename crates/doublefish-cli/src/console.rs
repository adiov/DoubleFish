//! `System.Console.Out` and `System.Console.Error`, as far as the commands use them.
//!
//! Not a port of a C# file. Two things of .NET's console are kept so that the output is the C#
//! output byte for byte:
//!
//! - `WriteLine` ends a line with `Environment.NewLine`: carriage return and line feed on Windows,
//!   a line feed elsewhere.
//! - On Windows, output that is redirected to a file or a pipe is written in the console's output
//!   code page (`Console.OutputEncoding`, which is `GetConsoleOutputCP`), not in UTF-8, unless
//!   that code page is UTF-8 or the process has no console. A program that reads the pipe (a
//!   PowerShell pipeline, for example) decodes it with that code page. Text that goes to a console
//!   window is written as Unicode by the standard library, so every character shows.
//!
//! Both streams flush after every write, like .NET's (`AutoFlush`). Write errors are ignored, as
//! .NET's console streams ignore a closed pipe.

use std::io::{IsTerminal, Write};

/// `Environment.NewLine`.
pub const NEW_LINE: &str = if cfg!(windows) { "\r\n" } else { "\n" };

/// `Console.Out.Write(text)`.
pub fn out_write(text: &str) {
    let stdout = std::io::stdout();
    let is_terminal = stdout.is_terminal();
    let mut lock = stdout.lock();
    let _ = lock.write_all(&encode(text, is_terminal));
    let _ = lock.flush();
}

/// `Console.Out.WriteLine(text)`.
pub fn out_write_line(text: &str) {
    out_write(&format!("{text}{NEW_LINE}"));
}

/// `Console.Error.Write(text)`.
pub fn error_write(text: &str) {
    let stderr = std::io::stderr();
    let is_terminal = stderr.is_terminal();
    let mut lock = stderr.lock();
    let _ = lock.write_all(&encode(text, is_terminal));
    let _ = lock.flush();
}

/// `Console.Error.WriteLine(text)`.
pub fn error_write_line(text: &str) {
    error_write(&format!("{text}{NEW_LINE}"));
}

/// `Console.IsErrorRedirected`.
pub fn is_error_redirected() -> bool {
    !std::io::stderr().is_terminal()
}

/// `Console.Error` as a writer, for the progress line.
pub struct ErrorWriter;

impl Write for ErrorWriter {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        // The progress line hands over whole texts (it never splits a character).
        error_write(&String::from_utf8_lossy(buffer));
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The bytes .NET's console writer produces for `text`.
#[cfg(not(windows))]
fn encode(text: &str, _is_terminal: bool) -> Vec<u8> {
    text.as_bytes().to_vec()
}

/// The bytes .NET's console writer produces for `text`: UTF-8 for a console window (the standard
/// library turns it into Unicode console output), the console's output code page for a file or a
/// pipe.
#[cfg(windows)]
fn encode(text: &str, is_terminal: bool) -> Vec<u8> {
    const UTF8_CODE_PAGE: u32 = 65001;

    if is_terminal || text.is_ascii() {
        return text.as_bytes().to_vec();
    }

    // SAFETY: no arguments; the call only reads the state of the process's console.
    let code_page = unsafe { windows::GetConsoleOutputCP() };
    // Zero: the process has no console, and .NET falls back to its default encoding, UTF-8.
    if code_page == 0 || code_page == UTF8_CODE_PAGE {
        return text.as_bytes().to_vec();
    }

    windows::to_code_page(text, code_page).unwrap_or_else(|| text.as_bytes().to_vec())
}

#[cfg(windows)]
mod windows {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub(super) fn GetConsoleOutputCP() -> u32;
        fn WideCharToMultiByte(
            code_page: u32,
            flags: u32,
            wide_text: *const u16,
            wide_length: i32,
            bytes: *mut u8,
            byte_capacity: i32,
            default_character: *const u8,
            used_default_character: *mut i32,
        ) -> i32;
    }

    /// The text in a Windows code page, with the system's best-fit replacements for characters the
    /// code page lacks: what .NET's `OSEncoding` (its encoding for console code pages) produces.
    /// `None` when the system refuses the code page.
    pub(super) fn to_code_page(text: &str, code_page: u32) -> Option<Vec<u8>> {
        let wide: Vec<u16> = text.encode_utf16().collect();
        let wide_length = i32::try_from(wide.len()).ok()?;
        if wide_length == 0 {
            return Some(Vec::new());
        }

        // SAFETY: `wide` holds `wide_length` code units; a null output buffer with capacity zero
        // asks for the needed size only.
        let needed = unsafe {
            WideCharToMultiByte(code_page, 0, wide.as_ptr(), wide_length, std::ptr::null_mut(), 0, std::ptr::null(), std::ptr::null_mut())
        };
        if needed <= 0 {
            return None;
        }

        let mut bytes = vec![0_u8; needed as usize];
        // SAFETY: `bytes` has room for `needed` bytes, the size the first call reported.
        let written = unsafe {
            WideCharToMultiByte(
                code_page,
                0,
                wide.as_ptr(),
                wide_length,
                bytes.as_mut_ptr(),
                needed,
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        };
        if written <= 0 {
            return None;
        }

        bytes.truncate(written as usize);
        Some(bytes)
    }
}
