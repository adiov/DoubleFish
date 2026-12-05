//! Continuous stereo preview using the latest projected desktop frame. FFmpeg scales
//! each eye separately, encodes H.264 and optionally muxes synchronized AAC.
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use doublefish_core::api::Rational;
use doublefish_core::ffmpeg::{ffmpeg_installation, ffmpeg_process};

use crate::headset_audio::{AudioInput, HeadsetAudio};
use crate::preview::DisplayPicture;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EncoderConfig {
    pub width: usize,
    pub frame_rate: Rational,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self { width: 1920, frame_rate: Rational::new(30, 1) }
    }
}

impl EncoderConfig {
    fn validate(self) -> Result<(), String> {
        if !matches!(self.width, 1920 | 2880 | 3840) {
            return Err("The headset preview width must be 1920, 2880 or 3840 pixels.".into());
        }
        let rate = self.frame_rate;
        if !rate.is_valid() || rate.numerator > i64::from(i32::MAX) || rate.denominator > i64::from(i32::MAX)
            || !(1.0..=60.0).contains(&rate.to_double()) {
            return Err("The headset preview frame rate must be between 1 and 60 fps.".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Encoder {
    name: &'static str,
    label: &'static str,
    options: &'static [&'static str],
}

const SOFTWARE: Encoder = Encoder {
    name: "libx264", label: "Software (x264)",
    options: &["-preset", "ultrafast", "-tune", "zerolatency", "-crf", "19", "-sc_threshold", "0"],
};
#[cfg(windows)]
const ENCODERS: &[Encoder] = &[Encoder {
    name: "h264_nvenc", label: "NVIDIA NVENC",
    options: &["-preset", "p3", "-tune", "ull", "-rc", "vbr", "-cq", "20", "-zerolatency", "1", "-delay", "0"],
}, SOFTWARE];
#[cfg(target_os = "macos")]
const ENCODERS: &[Encoder] = &[Encoder {
    name: "h264_videotoolbox", label: "Apple VideoToolbox",
    options: &["-allow_sw", "0", "-realtime", "1"],
}, SOFTWARE];
#[cfg(not(any(windows, target_os = "macos")))]
const ENCODERS: &[Encoder] = &[SOFTWARE];

pub fn stream(
    socket: &mut TcpStream,
    latest: &Mutex<Option<DisplayPicture>>,
    stop: &AtomicBool,
    config: EncoderConfig,
    audio: Option<&HeadsetAudio>,
    report_encoder: &(dyn Fn(&str) + Sync),
) -> Result<(), String> {
    Session { socket, latest, stop, config, audio, report_encoder }.run(ENCODERS)
}

struct Session<'a> {
    socket: &'a TcpStream,
    latest: &'a Mutex<Option<DisplayPicture>>,
    stop: &'a AtomicBool,
    config: EncoderConfig,
    audio: Option<&'a HeadsetAudio>,
    report_encoder: &'a (dyn Fn(&str) + Sync),
}

impl Session<'_> {
    fn run(&self, encoders: &[Encoder]) -> Result<(), String> {
        self.config.validate()?;
        self.socket.set_write_timeout(Some(Duration::from_secs(2))).map_err(|error| error.to_string())?;
        let tools = ffmpeg_installation::locate().map_err(|error| error.to_string())?;
        let mut errors = Vec::new();
        for &encoder in encoders {
            if self.stop.load(Ordering::Acquire) {
                return Ok(());
            }
            // An unsupported hardware encoder can fail only after it sees the first
            // picture. Keep the connection pristine until its MP4 header is valid.
            let started = AtomicBool::new(false);
            match self.attempt(encoder, &tools.ffmpeg_path, &started) {
                Ok(()) => return Ok(()),
                Err(message) if started.load(Ordering::Acquire) => return Err(message),
                Err(message) => errors.push(format!("{}: {message}", encoder.label)),
            }
        }
        Err(errors.join("\n"))
    }

    fn attempt(&self, encoder: Encoder, executable: &str, started: &AtomicBool) -> Result<(), String> {
        let audio_input = self.audio.map(HeadsetAudio::open_input).transpose()?;
        let args = encoder_args(self.config, encoder, audio_input.as_ref().map(AudioInput::url));
        let mut child = ffmpeg_process::start(executable, &args, true).map_err(|error| error.to_string())?;
        let stdin = child.take_standard_input().ok_or("Could not open the headset encoder input.")?;
        let stdout = child.take_standard_output().ok_or("Could not open the headset encoder output.")?;
        let stderr = child.take_standard_error().ok_or("Could not open the headset encoder log.")?;
        let finished = AtomicBool::new(false);
        thread::scope(|scope| {
            let log = scope.spawn(|| ffmpeg_process::read_tail(stderr));
            let reader = scope.spawn(|| self.send_video(stdout, encoder, started));
            let writer = scope.spawn(|| self.feed_encoder(stdin, audio_input.as_ref(), &finished));
            let deadline = Instant::now() + Duration::from_secs(8);
            let mut timed_out = false;
            while !self.stop.load(Ordering::Acquire) && !reader.is_finished() && !writer.is_finished() {
                if !started.load(Ordering::Acquire) && Instant::now() >= deadline {
                    timed_out = true;
                    break;
                }
                thread::sleep(Duration::from_millis(20));
            }
            finished.store(true, Ordering::Release);
            if started.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire) {
                let _ = self.socket.shutdown(Shutdown::Both);
            }
            // Reap the complete FFmpeg process tree and unblock both pipes even on cancellation.
            drop(child);
            let sent = reader.join().map_err(|_| "The headset video sender stopped unexpectedly.")?;
            writer.join().map_err(|_| "The headset frame encoder stopped unexpectedly.")?;
            let errors = log.join().unwrap_or_default();
            if self.stop.load(Ordering::Acquire) || matches!(sent, Ok(true)) {
                Ok(())
            } else if !errors.trim().is_empty() {
                Err(errors.trim().to_owned())
            } else if timed_out {
                Err("The encoder did not produce its initialization segment in time.".into())
            } else {
                sent.and(Err("FFmpeg stopped producing headset video.".into()))
            }
        })
    }

    fn send_video(&self, mut output: impl Read, encoder: Encoder, started: &AtomicBool) -> Result<bool, String> {
        let init = doublefish_core::metadata::read_vr180_stream_init(&mut output).map_err(|error| error.to_string())?;
        // Never start a second encoder once any part of the header could have been sent.
        started.store(true, Ordering::Release);
        let mut socket = self.socket;
        if socket.write_all(&init).is_err() {
            return Ok(true);
        }
        (self.report_encoder)(encoder.label);
        let mut bytes = [0; 32 * 1024];
        loop {
            match output.read(&mut bytes) {
                Ok(0) => return Ok(false),
                Ok(count) => {
                    if socket.write_all(&bytes[..count]).is_err() {
                        return Ok(true);
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(format!("Could not read headset video from FFmpeg: {error}")),
            }
        }
    }

    fn feed_encoder(&self, mut input: impl Write, audio: Option<&AudioInput>, finished: &AtomicBool) {
        let interval = Duration::from_secs_f64(1.0 / self.config.frame_rate.to_double());
        let mut deadline = Instant::now();
        let mut previous_size = [0, 0];
        let mut header = String::new();
        while !finished.load(Ordering::Acquire) && !self.stop.load(Ordering::Acquire) {
            // Hold the Arc, never the UI's mutex, while the pipe may block. PAM is a small
            // per-frame header plus the original RGBA bytes, even when the dimensions change.
            let frame = self.latest.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
            let (size, rgba) = match frame.as_deref() {
                Some(image) if image.height() > 0 && (image.width() == image.height() || image.width() == 2 * image.height()) => {
                    (image.size, image.as_raw())
                }
                _ => ([64, 32], &[0; 64 * 32 * 4][..]),
            };
            if size != previous_size {
                header = format!("P7\nWIDTH {}\nHEIGHT {}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", size[0], size[1]);
                previous_size = size;
            }
            if let Some(audio) = audio {
                let rate = self.config.frame_rate;
                if !audio.submit_frame(rate.numerator as u32, rate.denominator as u32, finished) {
                    break;
                }
            }
            if input.write_all(header.as_bytes()).is_err() || input.write_all(rgba).is_err() {
                break;
            }
            deadline = (deadline + interval).max(Instant::now());
            thread::sleep(deadline.saturating_duration_since(Instant::now()));
        }
    }
}

fn encoder_args(config: EncoderConfig, encoder: Encoder, audio_url: Option<&str>) -> Vec<String> {
    let eye = config.width / 2;
    let rate = config.frame_rate.to_double();
    let gop = (rate / 2.0).ceil().max(1.0).to_string();
    let bitrate_mbps = (config.width as f64 * eye as f64 * rate * 0.15 / 1e6).round().clamp(6.0, 70.0) as u32;
    let bitrate = format!("{bitrate_mbps}M");
    let peak = format!("{}M", bitrate_mbps * 3 / 2);
    let buffer = format!("{}M", (bitrate_mbps / 3).max(2));
    // Crop before resizing so interpolation never crosses the eye boundary. Both crops
    // pick the same square on mono frames. The output geometry stays fixed on a source switch.
    let scale = format!("scale={eye}:{eye}:out_color_matrix=bt709:out_range=tv,format=yuv420p");
    let filter = format!(
        "split=2[a][b];[a]crop=ih:ih:0:0,{scale}[l];[b]crop=ih:ih:iw-ih:0,{scale}[r];\
         [l][r]hstack=inputs=2,setparams=range=limited:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709"
    );
    let mut args = Vec::new();
    let mut add = |parts: &[&str]| args.extend(parts.iter().map(|arg| (*arg).to_owned()));
    add(&["-hide_banner", "-loglevel", "error", "-nostdin", "-probesize", "32", "-analyzeduration", "0",
          "-f", "image2pipe", "-c:v", "pam", "-framerate", &config.frame_rate.to_string(), "-i", "pipe:0"]);
    if let Some(url) = audio_url {
        add(&["-probesize", "32", "-analyzeduration", "0",
              "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", url,
              "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "128k"]);
    } else {
        add(&["-map", "0:v:0", "-an"]);
    }
    add(&["-filter_threads", "4", "-vf", &filter, "-pix_fmt", "yuv420p",
          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-color_range", "tv",
          "-c:v", encoder.name]);
    add(encoder.options);
    add(&["-g", &gop, "-bf", "0", "-b:v", &bitrate, "-maxrate", &peak, "-bufsize", &buffer,
          "-movflags", "+empty_moov+default_base_moof+frag_keyframe+skip_trailer", "-frag_duration", "150000",
          "-flush_packets", "1", "-f", "mp4", "pipe:1"]);
    args
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{Color32, ColorImage};
    use std::process::{Command, Stdio};
    use std::sync::Arc;

    #[test]
    fn supported_configuration_preserves_the_fractional_frame_rate() {
        for width in [1920, 2880, 3840] {
            let config = EncoderConfig { width, frame_rate: Rational::new(60000, 1001) };
            assert!(config.validate().is_ok());
            let args = encoder_args(config, SOFTWARE, None);
            assert!(args.windows(2).any(|pair| pair == ["-framerate", "60000/1001"]));
        }
        for rate in [Rational::new(0, 1), Rational::new(30, 0), Rational::new(61, 1)] {
            assert!(EncoderConfig { width: 1920, frame_rate: rate }.validate().is_err());
        }
        assert!(EncoderConfig { width: 1921, ..EncoderConfig::default() }.validate().is_err());
    }

    fn media_tool(path: &str, args: &[&str], sample: &[u8]) -> Vec<u8> {
        let mut tool = Command::new(path).args(args)
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        tool.stdin.take().unwrap().write_all(sample).unwrap();
        let output = tool.wait_with_output().unwrap();
        assert!(output.status.success() && output.stderr.is_empty(), "{}", String::from_utf8_lossy(&output.stderr));
        output.stdout
    }

    fn capture(config: EncoderConfig, audio: Option<&HeadsetAudio>, encoders: &[Encoder]) -> (Vec<u8>, String) {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(18))).unwrap();
        let (server, _) = listener.accept().unwrap();
        let mut stereo = ColorImage::filled([320, 160], Color32::RED);
        for row in stereo.pixels.chunks_exact_mut(320) {
            row[160..].fill(Color32::BLUE);
        }
        let latest = Mutex::new(Some(Arc::new(stereo)));
        let backend = Mutex::new(String::new());
        let stop = AtomicBool::new(false);
        let mut sample = Vec::new();
        thread::scope(|scope| {
            let worker = scope.spawn(|| Session {
                socket: &server, latest: &latest, stop: &stop, config, audio,
                report_encoder: &|name| *backend.lock().unwrap() = name.to_owned(),
            }.run(encoders));
            let mut fragments = 0;
            let mut header = [0; 8];
            while fragments < 7 && client.read_exact(&mut header).is_ok() {
                let size = u32::from_be_bytes(header[..4].try_into().unwrap()) as usize;
                if !(8..=4 * 1024 * 1024).contains(&size) {
                    break;
                }
                let mut payload = vec![0; size - 8];
                if client.read_exact(&mut payload).is_err() {
                    break;
                }
                sample.extend_from_slice(&header);
                sample.extend_from_slice(&payload);
                if &header[4..] == b"mdat" {
                    fragments += 1;
                    if fragments == 1 {
                        *latest.lock().unwrap() = Some(Arc::new(ColorImage::filled([192, 192], Color32::GREEN)));
                    }
                }
            }
            stop.store(true, Ordering::Release);
            worker.join().unwrap().unwrap();
            assert_eq!(fragments, 7);
        });
        (sample, backend.into_inner().unwrap())
    }

    #[test]
    fn live_spatial_video_tracks_source_layout_changes_with_synchronized_aac() {
        let Some(tools) = ffmpeg_installation::try_locate() else {
            eprintln!("Headset stream check skipped: FFmpeg is unavailable.");
            return;
        };
        let config = EncoderConfig { width: 1920, frame_rate: Rational::new(30000, 1001) };
        let (sample, backend) = capture(config, Some(&HeadsetAudio::default()), ENCODERS);
        println!("Headset video encoder: {backend}");
        let report = media_tool(&tools.ffprobe_path, &["-v", "error", "-count_frames", "-show_streams", "-of", "json", "pipe:0"], &sample);
        let report: serde_json::Value = serde_json::from_slice(&report).unwrap();
        let video = &report["streams"][0];
        let audio = &report["streams"][1];
        assert_eq!(video["codec_name"], "h264");
        assert_eq!(video["width"], config.width);
        assert_eq!(video["height"], config.width / 2);
        // Fragments in an AAC MP4 can move the first video packet for encoder priming.
        assert_eq!(video["r_frame_rate"], config.frame_rate.to_string());
        assert_eq!(video["color_transfer"], "iec61966-2-1");
        assert_eq!(audio["codec_name"], "aac");
        assert_eq!(audio["sample_rate"], "48000");
        assert_eq!(audio["channels"], 2);
        let video_frames = video["nb_read_frames"].as_str().unwrap().parse::<f64>().unwrap();
        let audio_frames = audio["nb_read_frames"].as_str().unwrap().parse::<f64>().unwrap();
        assert!((video_frames / config.frame_rate.to_double() - audio_frames * 1024.0 / 48000.0).abs() < 0.15);
        let side_data = video["side_data_list"].as_array().unwrap();
        let stereo = side_data.iter().find(|item| item["side_data_type"] == "Stereo 3D").unwrap();
        assert_eq!(stereo["type"], "side by side");
        assert_eq!(stereo["inverted"], 0);
        let sphere = side_data.iter().find(|item| item["side_data_type"] == "Spherical Mapping").unwrap();
        assert_eq!(sphere["projection"], "tiled equirectangular");
        assert_eq!(sphere["bound_top"], 0);
        assert_eq!(sphere["bound_bottom"], 0);
        let left = sphere["bound_left"].as_i64().unwrap();
        let right = sphere["bound_right"].as_i64().unwrap();
        assert_eq!(left + right, config.width as i64);
        assert!((left - right).abs() <= 2);

        let rgb = media_tool(&tools.ffmpeg_path, &["-v", "error", "-i", "pipe:0", "-map", "0:v:0", "-an",
            "-vf", "format=rgb24,scale=2:1:flags=neighbor,format=rgb24", "-f", "rawvideo", "pipe:1"], &sample);
        assert!(rgb.chunks_exact(6).any(|pair| pair[0] > 220 && pair[2] < 30 && pair[3] < 30 && pair[5] > 220), "stereo eyes");
        assert!(rgb.chunks_exact(6).any(|pair| pair[0] < 30 && pair[1] > 220 && pair[3] < 30 && pair[4] > 220), "duplicated mono");
    }

    #[test]
    fn an_unavailable_encoder_retries_in_software_before_sending_the_movie_header() {
        let Some(tools) = ffmpeg_installation::try_locate() else { return };
        let missing = Encoder { name: "unavailable-headset-test-encoder", label: "Unavailable", options: &[] };
        let config = EncoderConfig { width: 2880, frame_rate: Rational::new(24, 1) };
        let (sample, backend) = capture(config, None, &[missing, SOFTWARE]);
        assert_eq!(backend, SOFTWARE.label);
        assert_eq!(sample.windows(4).filter(|word| *word == b"ftyp").count(), 1);
        let report = media_tool(&tools.ffprobe_path, &["-v", "error", "-show_streams", "-of", "json", "pipe:0"], &sample);
        let report: serde_json::Value = serde_json::from_slice(&report).unwrap();
        assert_eq!(report["streams"].as_array().unwrap().len(), 1);
        assert_eq!(report["streams"][0]["width"], config.width);
        assert_eq!(report["streams"][0]["r_frame_rate"], "24/1");
    }
}
