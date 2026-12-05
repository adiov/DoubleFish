//! Port of src/DoubleFish.Core/FFmpeg/CinemaRawFrameSource.cs.
//!
//! A per-clip decoder for Canon Cinema RAW Light. The in-process provider reads indexed CRX
//! directly. With the external tools, DNGLab unpacks one Bayer frame and LibRaw develops it, with
//! bounded temporary space.
//!
//! The static members that the probe and the settings validation need are free functions; the
//! decoder object itself (`Open`, `DecodeFrameAsync`, `GetAnalysisDngAsync`, ...) is the struct
//! in the `decoder` module at the end.

use std::path::Path;

use crate::api::MediaInfo;
use crate::support::{dotnet_math, dotnet_path, dotnet_text};
use crate::TimeSpan;

use super::cinema_raw_native_decoder::CinemaRawNativeDecoder;

pub(crate) const DNG_LAB_VARIABLE: &str = "DOUBLEFISH_DNGLAB_PATH";
pub(crate) const DCRAW_VARIABLE: &str = "DOUBLEFISH_DCRAW_EMU_PATH";

/// File names of the two external tools. The C# names them with `.exe` on every system; other
/// systems have no such suffix.
pub(crate) const DNG_LAB_EXECUTABLE: &str = if cfg!(windows) { "dnglab.exe" } else { "dnglab" };
pub(crate) const DCRAW_EXECUTABLE: &str = if cfg!(windows) { "dcraw_emu.exe" } else { "dcraw_emu" };

/// True for a Cinema RAW Light clip.
pub(crate) fn is_cinema_raw(source: &MediaInfo) -> bool {
    dotnet_text::equals_ordinal_ignore_case(&source.video_codec, "craw")
        || dotnet_text::equals_ordinal_ignore_case(&source.video_codec, "crx")
        || dotnet_text::equals_ordinal_ignore_case(dotnet_path::get_extension(&source.path), ".crm")
}

/// True when the in-process library or both external tools are there.
pub(crate) fn is_decoder_available() -> bool {
    CinemaRawNativeDecoder::is_available()
        || (find_executable(DNG_LAB_VARIABLE, DNG_LAB_EXECUTABLE).is_some()
            && find_executable(DCRAW_VARIABLE, DCRAW_EXECUTABLE).is_some())
}

pub(crate) const DECODER_INSTALLATION_HINT: &str = "Set DOUBLEFISH_CRM_NATIVE_PATH to the DoubleFish CRM decoder library, or install DNGLab and LibRaw's dcraw_emu and set DOUBLEFISH_DNGLAB_PATH and DOUBLEFISH_DCRAW_EMU_PATH to their executables.";

/// The frame a preview time shows: the frame at that time, or the next one when the time falls
/// between two frames; never past the last frame.
pub(crate) fn get_preview_frame_index(source: &MediaInfo, time: TimeSpan) -> i64 {
    let requested_index = dotnet_math::max(0.0, time.total_seconds() * source.frame_rate_fps());
    let nearest_frame = requested_index.round_ties_even() as i64;
    let frame_index = if (nearest_frame as f64 - requested_index).abs() < 0.0001 {
        nearest_frame
    } else {
        requested_index.ceil() as i64
    };
    if source.estimated_frame_count() > 0 {
        frame_index.min(source.estimated_frame_count() - 1)
    } else {
        frame_index
    }
}

/// The full path of an external tool: the file an environment variable names, or the first file
/// of that name in the application folder, its `raw-tools` subfolder and the folders of `PATH`.
pub(crate) fn find_executable(variable: &str, executable: &str) -> Option<String> {
    let configured = std::env::var(variable).ok();
    if let Some(configured) = configured.filter(|text| !dotnet_text::is_null_or_white_space(Some(text))) {
        let candidate = dotnet_text::trim(&configured).trim_matches('"');
        return if dotnet_path::file_exists(candidate) { dotnet_path::get_full_path(candidate).ok() } else { None };
    }

    let mut directories: Vec<String> = Vec::new();
    if let Some(application_directory) = std::env::current_exe().ok().and_then(|path| path.parent().map(Path::to_path_buf)) {
        directories.push(application_directory.to_string_lossy().into_owned());
        directories.push(application_directory.join("raw-tools").to_string_lossy().into_owned());
    }

    if let Some(search_path) = std::env::var_os("PATH") {
        directories.extend(std::env::split_paths(&search_path).map(|entry| entry.to_string_lossy().into_owned()));
    }

    directories.iter().find_map(|entry| {
        let directory = dotnet_text::trim(entry).trim_matches('"');
        if directory.is_empty() {
            return None;
        }

        let candidate = Path::new(directory).join(executable).to_string_lossy().into_owned();
        if dotnet_path::file_exists(&candidate) {
            dotnet_path::get_full_path(&candidate).ok()
        } else {
            None
        }
    })
}

/// The decoder object of the C# class: its instance members.
pub(crate) use decoder::{CacheIdentity, CinemaRawFrameSource};

mod decoder {
    use std::io::Read;
    use std::path::PathBuf;

    use crate::api::MediaInfo;
    use crate::support::dotnet_text;
    use crate::CancellationToken;

    use super::super::cinema_raw_dng_levels;
    use super::super::cinema_raw_native_decoder::CinemaRawNativeDecoder;
    use super::super::ffmpeg_errors;
    use super::super::ffmpeg_process;
    use super::super::precise_frame_format;
    use super::super::{throw_if_cancellation_requested, Error, Result};
    use super::{find_executable, DCRAW_EXECUTABLE, DCRAW_VARIABLE, DECODER_INSTALLATION_HINT, DNG_LAB_EXECUTABLE, DNG_LAB_VARIABLE};

    /// `CinemaRawFrameSource.CacheIdentity` (an `object` in the C#): what develops the frames.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum CacheIdentity {
        /// The loaded in-process library (`_native.CacheIdentity`, its bindings).
        Native(usize),
        /// The two tools, `(_dngLab, _dcraw)`.
        Tools(Option<String>, Option<String>),
    }

    /// A per-clip decoder for Canon Cinema RAW Light: the in-process library, or DNGLab unpacks
    /// one Bayer frame and LibRaw develops it, with bounded temporary space. Dropping it closes
    /// the library's decoder and deletes the temporary frame.
    #[derive(Debug)]
    pub(crate) struct CinemaRawFrameSource {
        source: MediaInfo,
        dng_lab: Option<String>,
        dcraw: Option<String>,
        working_directory: Option<PathBuf>,
        dng_path: Option<String>,
        native: Option<CinemaRawNativeDecoder>,
        extracted_frame_index: i64,
        black_level: Option<i32>,
    }

    impl CinemaRawFrameSource {
        pub(crate) fn open(source: &MediaInfo) -> Result<CinemaRawFrameSource> {
            let dng_lab = find_executable(DNG_LAB_VARIABLE, DNG_LAB_EXECUTABLE);
            let dcraw = find_executable(DCRAW_VARIABLE, DCRAW_EXECUTABLE);
            let native = CinemaRawNativeDecoder::try_open(source);
            if native.is_none() && (dng_lab.is_none() || dcraw.is_none()) {
                return Err(Error::ffmpeg_not_found(format!(
                    "Cinema RAW Light decoder tools were not found. {DECODER_INSTALLATION_HINT}"
                )));
            }

            Ok(CinemaRawFrameSource {
                source: source.clone(),
                dng_lab,
                dcraw,
                working_directory: None,
                dng_path: None,
                native,
                extracted_frame_index: -1,
                black_level: None,
            })
        }

        /// Decodes into a packed RGB48 little-endian buffer.
        pub(crate) fn decode_frame(
            &mut self,
            frame_index: i64,
            rgb48: &mut [u8],
            quick_development: bool,
            half_size: bool,
            cancellation_token: &CancellationToken,
        ) -> Result<()> {
            throw_if_negative(frame_index)?;
            let width = if half_size { self.source.width / 2 } else { self.source.width };
            let height = if half_size { self.source.height / 2 } else { self.source.height };
            if rgb48.len() as i64 != i64::from(precise_frame_format::get_frame_bytes(width, height)?) {
                return Err(Error::argument("The RGB buffer must hold exactly one developed RAW frame.", "rgb48"));
            }

            if let Some(native) = self.native.as_mut() {
                match native.decode_frame(frame_index, rgb48, quick_development, half_size, cancellation_token) {
                    Ok(()) => return Ok(()),
                    // `catch (FFmpegFailedException) when (_dngLab is not null && _dcraw is not null)`.
                    Err(error) if error.as_ffmpeg_failed().is_some() && self.dng_lab.is_some() && self.dcraw.is_some() => {
                        self.native = None;
                    }
                    Err(error) => return Err(error),
                }
            }

            let dng_path = self.get_analysis_dng(frame_index, cancellation_token)?;
            if self.black_level.is_none() {
                self.black_level = cinema_raw_dng_levels::try_read_black_level(&dng_path, self.source.bit_depth);
            }

            let Some(dcraw) = self.dcraw.clone() else {
                return Err(Error::ffmpeg_not_found(DECODER_INSTALLATION_HINT));
            };

            let mut develop_arguments: Vec<String> =
                ["-4", "-t", "0", "-q", if quick_development { "0" } else { "3" }, "-o", "1", "-w"].map(str::to_string).to_vec();
            if half_size {
                develop_arguments.push("-h".to_string());
            }

            if let Some(black_level) = self.black_level {
                develop_arguments.extend(["-k".to_string(), black_level.to_string()]);
            }

            if (8..16).contains(&self.source.bit_depth) {
                let white_level = (1 << self.source.bit_depth) - 1;
                develop_arguments.extend(["-S".to_string(), white_level.to_string()]);
            }

            develop_arguments.extend(["-Z".to_string(), "-".to_string(), dng_path]);
            run_tool(
                &dcraw,
                &develop_arguments,
                "LibRaw could not develop the RAW frame",
                |standard_output| read_rgb48(standard_output, rgb48, width, height, cancellation_token),
                cancellation_token,
            )
        }

        pub(crate) fn supports_native_bayer_analysis(&self) -> bool {
            self.native.as_ref().is_some_and(CinemaRawNativeDecoder::supports_bayer_analysis)
        }

        pub(crate) fn cache_identity(&self) -> CacheIdentity {
            match &self.native {
                Some(native) => CacheIdentity::Native(native.cache_identity()),
                None => CacheIdentity::Tools(self.dng_lab.clone(), self.dcraw.clone()),
            }
        }

        /// Reads an area-averaged green plane from the original cropped Bayer samples.
        pub(crate) fn read_bayer_green(
            &mut self,
            frame_index: i64,
            greyscale: &mut [u16],
            width: i32,
            height: i32,
            cancellation_token: &CancellationToken,
        ) -> Result<()> {
            match self.native.as_mut() {
                Some(native) => native.read_bayer_green(frame_index, greyscale, width, height, cancellation_token),
                None => Err(Error::not_supported("The in-process RAW decoder is unavailable.")),
            }
        }

        /// Unpacks a frame's Bayer samples for optical analysis without applying RAW development.
        /// Returns the path of the DNG, which the next call overwrites.
        pub(crate) fn get_analysis_dng(&mut self, frame_index: i64, cancellation_token: &CancellationToken) -> Result<String> {
            throw_if_negative(frame_index)?;
            throw_if_cancellation_requested(cancellation_token)?;
            let Some(dng_lab) = self.dng_lab.clone() else {
                return Err(Error::ffmpeg_not_found("DNGLab was not found for direct Bayer analysis."));
            };
            let dng_path = match &self.dng_path {
                Some(path) => path.clone(),
                None => {
                    let working_directory = create_temp_subdirectory("DoubleFish-Crm-")?;
                    let path = working_directory.join("frame.dng").to_string_lossy().into_owned();
                    self.working_directory = Some(working_directory);
                    self.dng_path = Some(path.clone());
                    path
                }
            };

            if self.extracted_frame_index == frame_index {
                return Ok(dng_path);
            }

            self.extracted_frame_index = -1;
            self.black_level = None;
            let arguments: Vec<String> = [
                "convert",
                "--override",
                "--compression",
                "uncompressed",
                "--dng-preview",
                "false",
                "--dng-thumbnail",
                "false",
                "--embed-raw",
                "false",
                "--image-index",
                &frame_index.to_string(),
                &self.source.path,
                &dng_path,
            ]
            .map(str::to_string)
            .to_vec();
            run_tool(
                &dng_lab,
                &arguments,
                "DNGLab could not decode the RAW frame",
                |standard_output| {
                    // stdout.CopyToAsync(Stream.Null)
                    std::io::copy(standard_output, &mut std::io::sink())?;
                    Ok(())
                },
                cancellation_token,
            )?;
            self.extracted_frame_index = frame_index;
            Ok(dng_path)
        }

        pub(crate) fn supports_analysis_dng(&self) -> bool {
            self.dng_lab.is_some()
        }
    }

    impl Drop for CinemaRawFrameSource {
        fn drop(&mut self) {
            // A cleanup failure must not replace the decoder's actual result.
            if let Some(path) = &self.dng_path {
                if std::fs::remove_file(path).is_err() && std::path::Path::new(path).exists() {
                    return;
                }
            }

            if let Some(directory) = &self.working_directory {
                let _ = std::fs::remove_dir(directory);
            }
        }
    }

    /// `ArgumentOutOfRangeException.ThrowIfNegative(frameIndex)`.
    fn throw_if_negative(frame_index: i64) -> Result<()> {
        if frame_index < 0 {
            return Err(Error::argument_out_of_range(
                format!("frameIndex ('{frame_index}') must be a non-negative value."),
                "frameIndex",
            ));
        }

        Ok(())
    }

    /// `Directory.CreateTempSubdirectory(prefix)`: a new folder of the temporary folder that only
    /// this user can read (where the system has such permissions).
    fn create_temp_subdirectory(prefix: &str) -> Result<PathBuf> {
        static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let mut last_error = None;
        for _ in 0..16 {
            let nanoseconds =
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |elapsed| elapsed.subsec_nanos());
            let unique = nanoseconds
                ^ std::process::id().rotate_left(16)
                ^ COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed).wrapping_mul(0x9E37_79B9);
            let directory = std::env::temp_dir().join(format!("{prefix}{unique:08x}"));
            #[cfg(unix)]
            let builder = {
                use std::os::unix::fs::DirBuilderExt;
                let mut builder = std::fs::DirBuilder::new();
                builder.mode(0o700);
                builder
            };
            #[cfg(not(unix))]
            let builder = std::fs::DirBuilder::new();

            match builder.create(&directory) {
                Ok(()) => return Ok(directory),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => last_error = Some(error),
                Err(error) => return Err(Error::Io(error)),
            }
        }

        Err(Error::Io(last_error.unwrap_or_else(|| std::io::Error::other("No temporary folder name was free."))))
    }

    /// True for the characters `string.Split((char[]?)null)` splits ASCII text at.
    fn is_dotnet_white_space(character: char) -> bool {
        matches!(character, '\u{9}'..='\u{d}' | ' ' | '\u{1c}'..='\u{1f}')
    }

    fn read_rgb48(ppm: &mut dyn Read, rgb48: &mut [u8], width: i32, height: i32, cancellation_token: &CancellationToken) -> Result<()> {
        // dcraw_emu writes an unadorned P6 PPM header, with 16-bit samples
        // in network byte order as required by PPM.
        let mut header = [0_u8; 128];
        let mut lines = 0;
        let mut length = 0;
        while length < header.len() && lines < 3 {
            read_exactly(ppm, &mut header[length..length + 1])?;
            if header[length] == b'\n' {
                lines += 1;
            }

            length += 1;
        }

        // Encoding.ASCII.GetString: a byte above 127 becomes a question mark.
        let text: String = header[..length].iter().map(|&byte| if byte < 0x80 { char::from(byte) } else { '?' }).collect();
        let fields: Vec<&str> = text.split(is_dotnet_white_space).filter(|field| !field.is_empty()).collect();
        if fields.len() != 4 || fields[0] != "P6" || fields[3] != "65535" || fields[1] != width.to_string() || fields[2] != height.to_string() {
            return Err(Error::invalid_data(format!(
                "LibRaw returned an unexpected image; expected PPM RGB48 at {width} \u{d7} {height}."
            )));
        }

        read_exactly(ppm, rgb48)?;
        swap_sample_bytes(rgb48, cancellation_token)?;
        let mut one_more = [0_u8; 1];
        if read_some(ppm, &mut one_more)? != 0 {
            return Err(Error::invalid_data("LibRaw returned more than one RAW frame."));
        }

        Ok(())
    }

    /// `Stream.ReadExactly`: [`Error::EndOfStream`] when the stream ends first.
    fn read_exactly(stream: &mut dyn Read, buffer: &mut [u8]) -> Result<()> {
        let mut filled = 0;
        while filled < buffer.len() {
            let read = read_some(stream, &mut buffer[filled..])?;
            if read == 0 {
                return Err(Error::EndOfStream("Unable to read beyond the end of the stream.".to_string()));
            }

            filled += read;
        }

        Ok(())
    }

    fn read_some(stream: &mut dyn Read, buffer: &mut [u8]) -> Result<usize> {
        loop {
            match stream.read(buffer) {
                Ok(read) => return Ok(read),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                // The process was killed: the pipe is broken, which .NET reports as the end.
                Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => return Ok(0),
                Err(error) => return Err(Error::Io(error)),
            }
        }
    }

    fn swap_sample_bytes(rgb48: &mut [u8], cancellation_token: &CancellationToken) -> Result<()> {
        const SAMPLES_PER_CHUNK: usize = 512 * 1024;
        for chunk in rgb48.chunks_mut(SAMPLES_PER_CHUNK * 2) {
            throw_if_cancellation_requested(cancellation_token)?;
            for sample in chunk.chunks_exact_mut(2) {
                sample.swap(0, 1);
            }
        }

        Ok(())
    }

    fn run_tool(
        executable: &str,
        arguments: &[String],
        failure_message: &str,
        consume_output: impl FnOnce(&mut dyn Read) -> Result<()>,
        cancellation_token: &CancellationToken,
    ) -> Result<()> {
        let mut process = ffmpeg_process::start(executable, arguments, false)?;
        let killer = process.killer();
        let kill_on_cancel = ffmpeg_process::register_cancellation_kill(cancellation_token, move || killer.kill());
        let log = process
            .take_standard_error()
            .and_then(|stream| std::thread::Builder::new().name("raw-tool-log".to_string()).spawn(move || ffmpeg_process::read_tail(stream)).ok());
        let read_log = |log: Option<std::thread::JoinHandle<String>>| log.and_then(|thread| thread.join().ok()).unwrap_or_default();

        let consumed = match process.take_standard_output() {
            Some(mut standard_output) => consume_output(&mut standard_output),
            None => Ok(()),
        };
        match consumed {
            Ok(()) => {
                process.wait()?;
            }
            // IOException, InvalidDataException or OperationCanceledException in the C#.
            Err(
                exception @ (Error::Io(_) | Error::EndOfStream(_) | Error::FileNotFound { .. } | Error::InvalidData(_) | Error::Cancelled),
            ) => {
                ffmpeg_process::kill_process_tree(&process);
                let exit_code = process.wait();
                kill_on_cancel.finish();
                throw_if_cancellation_requested(cancellation_token)?;
                let errors = read_log(log);
                return Err(ffmpeg_errors::create(
                    failure_message,
                    exit_code?,
                    &if dotnet_text::is_null_or_white_space(Some(&errors)) { exception.to_string() } else { errors },
                ));
            }
            Err(error) => return Err(error),
        }

        kill_on_cancel.finish();
        throw_if_cancellation_requested(cancellation_token)?;
        let standard_error = read_log(log);
        let exit_code = process.wait()?;
        if exit_code != 0 {
            return Err(ffmpeg_errors::create(failure_message, exit_code, &standard_error));
        }

        Ok(())
    }
}