//! Port of `SinkTestSupport` (SinkTests.cs) and `HardeningSupport` (SinkHardeningTests.cs), and of
//! `CudaFrameProducer.Expected` (tools/rawpipe/CudaFrameProducer.cs) as far as the sink tests use it.
//!
//! Where the C# uses a seeded `System.Random` for noise, this has a generator of its own: the tests need
//! pictures that do not compress, not particular numbers.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use crate::sink::{FrameLayout, VideoSinkKind, VideoSinkSettings};
use crate::support::test_support::find_executable;

pub(crate) const WIDTH: i32 = 1280;
pub(crate) const HEIGHT: i32 = 720;

/// The tests that encode run one at a time: they share the encoder sessions of one GPU, and several of them
/// measure times.
pub(crate) fn gpu() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Why the tests that need the NVIDIA encoder (HEVC 4:4:4 10-bit) and ffmpeg cannot run here; `None` when they can.
pub(crate) fn unavailable() -> Option<&'static str> {
    static REASON: OnceLock<Option<String>> = OnceLock::new();
    REASON
        .get_or_init(|| {
            if find_executable("ffmpeg", true).is_none() || find_executable("ffprobe", true).is_none() {
                return Some("ffmpeg and ffprobe were not found on PATH or in DOUBLEFISH_FFMPEG_DIR.".to_string());
            }

            #[cfg(windows)]
            {
                let _gpu = gpu();
                let (sessions, stopped) = crate::sink::NvencProbe::count_concurrent_sessions(1);
                (sessions != 1).then(|| format!("The NVIDIA encoder cannot be opened on this machine: {stopped}"))
            }

            #[cfg(not(windows))]
            {
                Some("The NVIDIA encoder sinks are Windows only.".to_string())
            }
        })
        .as_deref()
}

/// The C# `[NvencFact]` skip: true (after printing a note) when the encoder or ffmpeg is missing, and the
/// calling test then returns early.
pub(crate) fn skip_because_nvenc_is_missing(test_name: &str) -> bool {
    match unavailable() {
        Some(reason) => {
            println!("{test_name} skipped: {reason}");
            true
        }
        None => false,
    }
}

/// "ffmpeg" (found as the sink finds it), or its full path when `DOUBLEFISH_FFMPEG_DIR` names a folder.
pub(crate) fn program(name: &str) -> String {
    if std::env::var("DOUBLEFISH_FFMPEG_DIR").is_ok_and(|folder| !folder.trim().is_empty()) {
        if let Some(path) = find_executable(name, true) {
            return path.to_string_lossy().into_owned();
        }
    }

    name.to_string()
}

fn unique() -> String {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let nanoseconds = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |elapsed| elapsed.as_nanos() as u64);
    format!("{:08x}{:016x}{:04x}", std::process::id(), nanoseconds, COUNTER.fetch_add(1, Ordering::Relaxed))
}

pub(crate) fn temp_folder() -> PathBuf {
    std::env::temp_dir()
}

pub(crate) fn temp_file(name: &str) -> String {
    temp_folder().join(format!("rawpipe-sink-{}-{name}", unique())).to_string_lossy().into_owned()
}

pub(crate) fn settings(output: &str, kind: VideoSinkKind, parallelism: i32, frames: Option<i64>) -> VideoSinkSettings {
    VideoSinkSettings {
        width: WIDTH,
        height: HEIGHT,
        frame_rate_numerator: 60000,
        frame_rate_denominator: 1001,
        output_path: output.to_string(),
        kind,
        parallelism,
        frame_count: frames,
        gop_frames: 15,
        preset: 1,
        constant_qp: 20,
        mux_output_arguments: ["-tag:v", "hvc1", "-video_track_timescale", "60000"].map(str::to_string).to_vec(),
        ffmpeg_path: program("ffmpeg"),
        ..VideoSinkSettings::default()
    }
}

/// `HardeningSupport.Settings`.
pub(crate) fn hardening_settings(output: &str, kind: VideoSinkKind, width: i32, height: i32, frames: Option<i64>) -> VideoSinkSettings {
    VideoSinkSettings { width, height, ..settings(output, kind, 0, frames) }
}

/// The luma code that marks frame `n`: the whole picture is this grey, with a fine ramp on top.
pub(crate) fn level(n: i64) -> i32 {
    100 + (n * 8) as i32
}

pub(crate) fn words_as_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Frame `n` in the given layout.
pub(crate) fn frame(n: i64, layout: FrameLayout) -> Vec<u8> {
    let plane = (WIDTH * HEIGHT) as usize;
    let mut y = vec![0_u16; plane];
    for row in 0..HEIGHT as usize {
        for x in 0..WIDTH as usize {
            y[(row * WIDTH as usize) + x] = (level(n) + ((x as i32 >> 6) & 3)) as u16;
        }
    }

    if layout == FrameLayout::PackedXv30 {
        return y.iter().flat_map(|&luma| (512_u32 | (u32::from(luma) << 10) | (512 << 20)).to_le_bytes()).collect();
    }

    let shift = if layout == FrameLayout::Planar16 { 6 } else { 0 };
    let mut words = vec![0_u16; plane * 3];
    for i in 0..plane {
        words[i] = y[i] << shift;
        words[plane + i] = 512 << shift;
        words[(2 * plane) + i] = 512 << shift;
    }

    words_as_bytes(&words)
}

/// Runs a program and returns what it wrote to its standard output; a failure of the program fails the test.
pub(crate) fn run(program_name: &str, arguments: &[&str]) -> String {
    let output = Command::new(program(program_name))
        .args(arguments)
        .stdin(Stdio::null())
        .output()
        .unwrap_or_else(|error| panic!("{program_name} could not be started: {error}"));
    assert!(output.status.success(), "{program_name} failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// Every picture of the file as 10-bit planes (yuv444p10le), in file order (`HardeningSupport.Decode`).
pub(crate) fn decode(file: &str, width: i32, height: i32) -> Vec<Vec<u16>> {
    let mut process = Command::new(program("ffmpeg"))
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-i", file, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "yuv444p10le", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .expect("ffmpeg could not be started");
    let mut stream = process.stdout.take().expect("the output of ffmpeg");
    let mut pictures = Vec::new();
    let mut picture = vec![0_u8; (width * height * 6) as usize];
    loop {
        let mut filled = 0;
        while filled < picture.len() {
            let read = stream.read(&mut picture[filled..]).expect("reading from ffmpeg");
            if read == 0 {
                break;
            }

            filled += read;
        }

        if filled != picture.len() {
            assert_eq!(0, filled);
            break;
        }

        pictures.push(picture.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect());
    }

    assert!(process.wait().expect("waiting for ffmpeg").success());
    pictures
}

/// Mean luma code (10-bit) of every picture of the file, in file order.
pub(crate) fn mean_luma_per_picture(file: &str) -> Vec<f64> {
    let plane = (WIDTH * HEIGHT) as usize;
    decode(file, WIDTH, HEIGHT)
        .iter()
        .map(|picture| picture[..plane].iter().map(|&value| i64::from(value)).sum::<i64>() as f64 / plane as f64)
        .collect()
}

/// Time stamps of the video packets in ticks of the stream's time base, how many are key frames, and the time base.
pub(crate) fn packets(file: &str) -> (Vec<i64>, usize, String) {
    let time_base = run("ffprobe", &["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=time_base", "-of", "csv=p=0", file]).trim().to_string();
    let text = run("ffprobe", &["-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,flags", "-of", "csv=p=0", file]);
    let mut pts = Vec::new();
    let mut keys = 0;
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let parts: Vec<&str> = line.split(',').collect();
        pts.push(parts[0].parse::<i64>().expect("a time stamp"));
        if parts[1].starts_with('K') {
            keys += 1;
        }
    }

    (pts, keys, time_base)
}

pub(crate) fn delete(path: &str) {
    let _ = std::fs::remove_file(path);
}

/// The files in the folder of `output` whose names begin with its name and `suffix_start` (the C#
/// `Directory.GetFiles(folder, name + "pattern*")`).
pub(crate) fn files_beginning_with(output: &str, suffix_start: &str) -> Vec<PathBuf> {
    let path = std::path::Path::new(output);
    let prefix = format!("{}{suffix_start}", path.file_name().expect("a file name").to_string_lossy());
    std::fs::read_dir(path.parent().expect("a folder"))
        .expect("the folder can be listed")
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().starts_with(&prefix))
        .map(|entry| entry.path())
        .collect()
}

/// A small generator of pseudo-random numbers (xorshift), in place of the seeded `System.Random` of the C# tests.
pub(crate) struct TestRandom(u64);

impl TestRandom {
    pub(crate) fn new(seed: u64) -> TestRandom {
        TestRandom(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    /// `Random.Next(minimum, maximum)`: minimum inclusive, maximum exclusive.
    pub(crate) fn next(&mut self, minimum: i32, maximum: i32) -> i32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        minimum + ((self.0 >> 16) % (maximum - minimum) as u64) as i32
    }
}

/// Noise in all three planes (Planar16, codes x 64): does not compress, so every picture is large.
pub(crate) fn noise(width: i32, height: i32, seed: u64) -> Vec<u8> {
    let mut random = TestRandom::new(seed + 1);
    let words: Vec<u16> = (0..width * height * 3).map(|_| (random.next(64, 960) as u16) << 6).collect();
    words_as_bytes(&words)
}

/// A program file that stands for ffmpeg. The sink starts it with ffmpeg's arguments.
pub(crate) fn script(name: &str, body: &str) -> String {
    let path = temp_folder().join(format!("rawpipe-sink-{}-{name}.cmd", unique())).to_string_lossy().into_owned();
    std::fs::write(&path, format!("@echo off\r\n{body}\r\n")).expect("the script can be written");
    path
}

/// The real ffmpeg (not a launcher), as a full path.
pub(crate) fn real_ffmpeg() -> String {
    crate::sink::FFmpegLocator::resolve(&program("ffmpeg"))
}

pub(crate) fn wait_for(mut condition: impl FnMut() -> bool, milliseconds: u64) -> bool {
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(milliseconds) {
        if condition() {
            return true;
        }

        std::thread::sleep(Duration::from_millis(20));
    }

    condition()
}

pub(crate) fn delete_all(paths: &[&str]) {
    for path in paths {
        if let Ok(metadata) = std::fs::metadata(path) {
            let mut permissions = metadata.permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            permissions.set_readonly(false);
            let _ = std::fs::set_permissions(path, permissions);
            let _ = std::fs::remove_file(path);
        }
    }
}

/// `CudaFrameProducer.Expected` without a source picture: what the C# kernel computes for a frame, as
/// Planar16 words (the 10-bit code x 64 + `low_bits`).
pub(crate) fn expected(target: &mut [u16], width: i32, height: i32, frame: i32, marker: i32, low_bits: i32) {
    let plane = (width * height) as usize;
    for y in 0..height {
        for x in 0..width {
            let i = ((y * width) + x) as usize;
            let mut luma = 100 + (((x + (5 * frame)) ^ (y * 3)) & 511);
            let mut cb = 256 + (((x >> 2) + frame) & 255);
            let mut cr = 300 + (((y >> 1) + (2 * frame)) & 255);
            if marker > 0 && y < marker && x < 16 * marker {
                luma = if ((frame >> (x / marker)) & 1) != 0 { 900 } else { 100 };
                cb = 512;
                cr = 512;
            }

            target[i] = ((luma << 6) + low_bits) as u16;
            target[plane + i] = ((cb << 6) + low_bits) as u16;
            target[(2 * plane) + i] = ((cr << 6) + low_bits) as u16;
        }
    }
}

/// What the tests ask Windows about another process.
#[cfg(windows)]
pub(crate) mod processes {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, process: u32) -> *mut c_void;
        fn TerminateProcess(process: *mut c_void, exit_code: u32) -> i32;
        fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
        fn QueryFullProcessImageNameW(process: *mut c_void, flags: u32, name: *mut u16, size: *mut u32) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    const TERMINATE: u32 = 0x0001;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const QUERY_LIMITED_INFORMATION: u32 = 0x1000;

    /// `Process.ProcessName`: the file name of the program without its extension; `None` when there is no such process.
    pub(crate) fn name(process_id: u32) -> Option<String> {
        // SAFETY: a handle that is checked and closed; a buffer of the length named.
        unsafe {
            let handle = OpenProcess(QUERY_LIMITED_INFORMATION, 0, process_id);
            if handle.is_null() {
                return None;
            }

            let mut buffer = [0_u16; 1024];
            let mut length = buffer.len() as u32;
            let found = QueryFullProcessImageNameW(handle, 0, buffer.as_mut_ptr(), &raw mut length);
            CloseHandle(handle);
            if found == 0 {
                return None;
            }

            let path = String::from_utf16_lossy(&buffer[..length as usize]);
            std::path::Path::new(&path).file_stem().map(|stem| stem.to_string_lossy().into_owned())
        }
    }

    /// `Process.Kill()` and `WaitForExit()`: this one process, not what it started.
    pub(crate) fn kill(process_id: u32) {
        // SAFETY: a handle that is checked and closed.
        unsafe {
            let handle = OpenProcess(TERMINATE | SYNCHRONIZE, 0, process_id);
            assert!(!handle.is_null(), "process {process_id} cannot be opened");
            assert!(TerminateProcess(handle, 1) != 0, "process {process_id} cannot be ended");
            WaitForSingleObject(handle, 10_000);
            CloseHandle(handle);
        }
    }

    /// True when the process has ended or never was.
    pub(crate) fn gone(process_id: u32) -> bool {
        // SAFETY: a handle that is checked and closed.
        unsafe {
            let handle = OpenProcess(SYNCHRONIZE, 0, process_id);
            if handle.is_null() {
                return true;
            }

            let ended = WaitForSingleObject(handle, 0) == 0;
            CloseHandle(handle);
            ended
        }
    }
}
