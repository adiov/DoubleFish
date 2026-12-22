//! Optional diagnostics, local to a single Load/Unload interval.
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::Mutex;

pub struct Log(Option<Mutex<File>>);
impl Log {
    pub fn open() -> Self {
        Self(
            std::env::var_os("DOUBLEFISH_OFX_LOG")
                .and_then(|path| OpenOptions::new().append(true).create(true).open(path).ok())
                .map(Mutex::new),
        )
    }
    pub fn line(&self, message: std::fmt::Arguments<'_>) {
        if let Some(file) = &self.0 {
            let mut file = file.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = writeln!(file, "{message}");
        }
    }
}
