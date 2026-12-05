//! A local HTTP page and its current, non-seekable headset preview.

use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Shutdown, TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::headset_audio::HeadsetAudio;
use crate::headset_encoder::EncoderConfig;
use crate::preview::DisplayPicture;

const PAGE: &str = include_str!("headset.html");
const REQUEST_TIMEOUT: Duration = Duration::from_secs(3);
const VIDEO_HEADERS: &str = concat!(
    "HTTP/1.1 200 OK\r\n",
    "Content-Type: video/mp4\r\n",
    "Accept-Ranges: none\r\n",
    "Cache-Control: no-store\r\n",
    "Connection: close\r\n\r\n",
);

pub struct HeadsetPreview {
    url: String,
    state: Arc<ServerState>,
    listener: Option<JoinHandle<()>>,
}

pub struct HeadsetStatus {
    pub viewer: Option<IpAddr>,
    pub encoder: Option<String>,
    pub error: Option<String>,
    /// Distinct playback frames accepted from the editor, before the encoder repeats any.
    pub input_frames: u64,
}

#[derive(Default)]
struct ServerState {
    latest: Mutex<Option<DisplayPicture>>,
    audio: HeadsetAudio,
    stopping: AtomicBool,
    session: Mutex<Session>,
}

#[derive(Default)]
struct Session {
    source: Option<PathBuf>,
    config: EncoderConfig,
    with_audio: bool,
    generation: u64,
    input_frames: u64,
    viewer: Option<Viewer>,
    error: Option<String>,
}

/// A connection-specific destination. The server rejects it as soon as the viewer
/// disconnects, reconnects or changes clip or encoder settings.
pub struct HeadsetPublisher {
    state: Arc<ServerState>,
    viewer: Arc<AtomicBool>,
}

impl HeadsetPublisher {
    fn publish(&self, source: &Path, position: f64, picture: &DisplayPicture) -> bool {
        let mut session = self.state.session.lock().unwrap();
        if session.source.as_deref() != Some(source)
            || !session.viewer.as_ref().is_some_and(|viewer| Arc::ptr_eq(&viewer.stop, &self.viewer)) {
            return false;
        }
        *self.state.latest.lock().unwrap() = Some(picture.clone());
        session.input_frames = session.input_frames.wrapping_add(1);
        if session.with_audio {
            self.state.audio.picture_shown(position);
        }
        true
    }
}

/// The UI selects a destination and starts or cancels playback. The worker
/// hands each completed frame directly to that destination before waking the UI.
#[derive(Clone, Default)]
pub struct HeadsetPlayback(Arc<Mutex<PlaybackRoute>>);

#[derive(Default)]
struct PlaybackRoute {
    playback: Option<(u64, PathBuf)>,
    publisher: Option<HeadsetPublisher>,
    last_frame: Option<(f64, DisplayPicture)>,
}

impl HeadsetPlayback {
    pub fn set_publisher(&self, publisher: Option<HeadsetPublisher>) {
        self.0.lock().unwrap().publisher = publisher;
    }

    pub fn start(&self, generation: u64, source: &Path) {
        let mut route = self.0.lock().unwrap();
        route.last_frame = None;
        route.playback = Some((generation, source.to_owned()));
    }

    pub fn stop(&self) -> Option<(f64, DisplayPicture)> {
        let mut route = self.0.lock().unwrap();
        route.playback = None;
        route.last_frame.take()
    }

    pub fn publish(&self, generation: u64, position: f64, picture: &DisplayPicture) {
        let mut route = self.0.lock().unwrap();
        let Some((current, source)) = &route.playback else { return };
        if *current == generation
            && route.publisher.as_ref().is_some_and(|publisher| publisher.publish(source, position, picture)) {
            route.last_frame = Some((position, picture.clone()));
        }
    }
}

struct Viewer {
    client: Option<u64>,
    ip: IpAddr,
    encoder: Option<String>,
    stop: Arc<AtomicBool>,
    socket: TcpStream,
}

impl Drop for Viewer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = self.socket.shutdown(Shutdown::Both);
    }
}

impl HeadsetPreview {
    pub fn start() -> Result<Self, String> {
        // Connecting a UDP socket selects an interface without sending a packet.
        // Prefer the default route over multicast, which may select a VM's host-only
        // adapter. Fall back to the link-local route on networks without a gateway.
        let route = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).map_err(|error| error.to_string())?;
        let ip = [Ipv4Addr::new(192, 0, 2, 1), Ipv4Addr::new(224, 0, 0, 251)]
            .into_iter()
            .find_map(|destination| {
                route.connect((destination, 9)).ok()?;
                let std::net::IpAddr::V4(ip) = route.local_addr().ok()?.ip() else { return None };
                (!ip.is_unspecified() && !ip.is_loopback()).then_some(ip)
            })
            .ok_or("No local network address is available. Connect the computer and headset to the same network.")?;
        // Keep the address bookmarkable. Another service may already own the usual port.
        Self::listen(ip, 8080)
            .or_else(|error| match error.kind() {
                io::ErrorKind::AddrInUse | io::ErrorKind::PermissionDenied => Self::listen(ip, 0),
                _ => Err(error),
            })
            .map_err(|error| format!("Could not start headset preview. {error}"))
    }

    fn listen(ip: Ipv4Addr, port: u16) -> io::Result<Self> {
        let listener = TcpListener::bind((ip, port))?;
        listener.set_nonblocking(true)?;
        let url = format!("http://{}/", listener.local_addr()?);
        let state = Arc::new(ServerState::default());
        let worker_state = Arc::clone(&state);
        let listener = thread::Builder::new()
            .name("headset listener".into())
            .spawn(move || accept_requests(listener, worker_state))?;
        Ok(Self { url, state, listener: Some(listener) })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn publish(&self, picture: Option<DisplayPicture>) {
        *self.state.latest.lock().unwrap() = picture;
    }

    pub fn audio(&self) -> &HeadsetAudio {
        &self.state.audio
    }

    pub fn publisher(&self) -> Option<HeadsetPublisher> {
        let session = self.state.session.lock().unwrap();
        session.viewer.as_ref().map(|viewer| HeadsetPublisher { state: self.state.clone(), viewer: viewer.stop.clone() })
    }

    pub fn configure(&self, source: Option<&Path>, config: EncoderConfig, with_audio: bool) {
        let mut session = self.state.session.lock().unwrap();
        if source == session.source.as_deref() && config == session.config && with_audio == session.with_audio {
            return;
        }
        session.source = source.map(Path::to_owned);
        session.config = config;
        session.with_audio = with_audio;
        session.generation = session.generation.wrapping_add(1);
        session.error = None;
        session.viewer.take();
        *self.state.latest.lock().unwrap() = None;
    }

    pub fn status(&self) -> HeadsetStatus {
        let session = self.state.session.lock().unwrap();
        HeadsetStatus {
            viewer: session.viewer.as_ref().map(|viewer| viewer.ip),
            encoder: session.viewer.as_ref().and_then(|viewer| viewer.encoder.clone()),
            error: session.error.clone(),
            input_frames: session.input_frames,
        }
    }
}

impl Drop for HeadsetPreview {
    fn drop(&mut self) {
        self.state.stopping.store(true, Ordering::Release);
        self.state.session.lock().unwrap().viewer.take();
        if let Some(listener) = self.listener.take() {
            listener.thread().unpark();
            let _ = listener.join();
        }
    }
}

fn accept_requests(listener: TcpListener, state: Arc<ServerState>) {
    let mut connections: Vec<(TcpStream, JoinHandle<()>)> = Vec::new();
    while !state.stopping.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((mut socket, _)) => {
                connections.retain(|(_, worker)| !worker.is_finished());
                // Browsers can open speculative connections before sending the video request.
                // Never let an idle connection block the next one or spawn unbounded threads.
                if connections.len() < 12 {
                    let Ok(shutdown) = socket.try_clone() else { continue };
                    let state = Arc::clone(&state);
                    if let Ok(worker) = thread::Builder::new().name("headset request".into()).spawn(move || {
                        let _ = serve(&mut socket, &state);
                        // The listener retains a duplicate so Stop can interrupt pending requests.
                        // Close the connection here even if no subsequent client ever connects.
                        let _ = socket.shutdown(Shutdown::Both);
                    }) {
                        connections.push((shutdown, worker));
                    }
                }
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => thread::park_timeout(Duration::from_millis(25)),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => {
                state.session.lock().unwrap().error = Some(format!("The headset connection stopped. {error}"));
                break;
            }
        }
    }
    // Release the listening port before returning to the desktop UI, and wake speculative
    // connections immediately. Each active request reaps its own encoder in its worker.
    for (socket, _) in connections {
        let _ = socket.shutdown(Shutdown::Both);
    }
}

fn serve(socket: &mut TcpStream, state: &ServerState) -> io::Result<()> {
    socket.set_nonblocking(false)?;
    socket.set_write_timeout(Some(Duration::from_secs(2)))?;
    let deadline = Instant::now() + REQUEST_TIMEOUT;
    let mut request = [0; 8192];
    let mut used = 0;
    loop {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else { return Ok(()) };
        if remaining.is_zero() || state.stopping.load(Ordering::Acquire) {
            return Ok(());
        }
        socket.set_read_timeout(Some(remaining))?;
        let count = socket.read(&mut request[used..])?;
        if count == 0 {
            return Ok(());
        }
        let scan_from = used.saturating_sub(3);
        used += count;
        if request[scan_from..used].windows(4).any(|bytes| bytes == b"\r\n\r\n") {
            break;
        }
        if used == request.len() {
            return response(socket, "431 Request Header Fields Too Large", "", &[], false);
        }
    }
    let line = request[..used].split(|byte| *byte == b'\r').next().unwrap_or_default();
    let mut parts = std::str::from_utf8(line).unwrap_or_default().split_ascii_whitespace();
    let head = match parts.next() {
        Some("GET") => false,
        Some("HEAD") => true,
        _ => return response(socket, "405 Method Not Allowed", "Allow: GET, HEAD\r\n", &[], false),
    };
    let uri = parts.next().unwrap_or_default();
    let (path, query) = uri.split_once('?').unwrap_or((uri, ""));
    let client = query.split('&').find_map(|field| {
        let id = field.strip_prefix("viewer=")?;
        (id.len() == 16).then(|| u64::from_str_radix(id, 16).ok()).flatten()
    });
    match path {
        "/" => response(socket, "200 OK", "Content-Type: text/html; charset=utf-8\r\n", PAGE.as_bytes(), head),
        "/status" => {
            let report = {
                let session = state.session.lock().unwrap();
                serde_json::json!({
                    "ready": session.source.is_some(),
                    "busy": session.viewer.as_ref().is_some_and(|viewer| client.is_none() || viewer.client != client),
                    "generation": session.generation,
                    "failed": session.error.is_some(),
                }).to_string()
            };
            response(socket, "200 OK", "Content-Type: application/json\r\n", report.as_bytes(), head)
        }
        "/live.mp4" => {
            // A live stream has no stable byte positions. Ignore Range (including bytes=0-)
            // and start every new GET with its own MP4 initialization fragment.
            if head {
                return socket.write_all(VIDEO_HEADERS.as_bytes());
            }
            stream_video(socket, state, client)
        }
        _ => response(socket, "404 Not Found", "", &[], head),
    }
}

fn response(socket: &mut TcpStream, status: &str, headers: &str, body: &[u8], head: bool) -> io::Result<()> {
    write!(
        socket,
        "HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    if !head {
        socket.write_all(body)?;
    }
    Ok(())
}

fn stream_video(socket: &mut TcpStream, state: &ServerState, client: Option<u64>) -> io::Result<()> {
    socket.set_nodelay(true)?;
    let stop = Arc::new(AtomicBool::new(false));
    let ip = socket.peer_addr()?.ip();
    let handle = socket.try_clone()?;
    let settings = {
        let mut session = state.session.lock().unwrap();
        if state.stopping.load(Ordering::Acquire) || session.source.is_none() {
            Err("503 Service Unavailable")
        } else if session.viewer.as_ref().is_some_and(|viewer| client.is_none() || viewer.client != client) {
            // An automatically reconnecting tab or a raw video URL cannot evict another viewer.
            Err("409 Conflict")
        } else {
            session.viewer = Some(Viewer { client, ip, encoder: None, stop: Arc::clone(&stop), socket: handle });
            session.error = None;
            Ok((session.config, session.with_audio))
        }
    };
    let (config, with_audio) = match settings {
        Ok(settings) => settings,
        Err(status) => return response(socket, status, "", &[], false),
    };
    let report_encoder = |name: &str| {
        let mut session = state.session.lock().unwrap();
        if let Some(viewer) = session.viewer.as_mut().filter(|viewer| Arc::ptr_eq(&viewer.stop, &stop)) {
            viewer.encoder = Some(name.to_string());
        }
    };
    let result = if socket.write_all(VIDEO_HEADERS.as_bytes()).is_ok() {
        crate::headset_encoder::stream(socket, &state.latest, &stop, config, with_audio.then_some(&state.audio), &report_encoder)
    } else {
        // The user can leave the page before its video request receives a response.
        Ok(())
    };
    let mut session = state.session.lock().unwrap();
    if session.viewer.as_ref().is_some_and(|viewer| Arc::ptr_eq(&viewer.stop, &stop)) {
        if let Err(message) = result {
            session.error = Some(message);
        }
        session.viewer.take();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(preview: &HeadsetPreview, line: &str) -> String {
        let address = preview.url().trim_start_matches("http://").trim_end_matches('/');
        let mut socket = TcpStream::connect(address).unwrap();
        socket.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        write!(socket, "{line}\r\nHost: {address}\r\n\r\n").unwrap();
        let mut result = String::new();
        socket.read_to_string(&mut result).unwrap();
        result
    }

    #[test]
    fn serves_page_and_nonseekable_video_headers_while_an_idle_connection_is_open() {
        let preview = HeadsetPreview::listen(Ipv4Addr::LOCALHOST, 0).unwrap();
        let address = preview.url().trim_start_matches("http://").trim_end_matches('/');
        let _idle = TcpStream::connect(address).unwrap();
        assert!(request(&preview, "GET / HTTP/1.1").ends_with(PAGE));
        let video = request(&preview, "HEAD /live.mp4 HTTP/1.1\r\nRange: bytes=0-");
        assert!(video.starts_with("HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nAccept-Ranges: none\r\n"));
        assert!(video.ends_with("\r\n\r\n"));
        assert!(request(&preview, "GET /missing HTTP/1.1").starts_with("HTTP/1.1 404 "));
        assert!(request(&preview, "GET /live.mp4 HTTP/1.1").starts_with("HTTP/1.1 503 "));
    }

    #[test]
    fn another_browser_cannot_interrupt_a_viewer_and_clip_changes_invalidate_its_frames() {
        let preview = HeadsetPreview::listen(Ipv4Addr::LOCALHOST, 0).unwrap();
        let ip = IpAddr::V4(Ipv4Addr::LOCALHOST);
        let clip = Path::new("one.mp4");
        let settings = EncoderConfig::default();
        preview.configure(Some(clip), settings, true);
        let listener = TcpListener::bind((ip, 0)).unwrap();
        let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (socket, _) = listener.accept().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        preview.state.session.lock().unwrap().viewer = Some(Viewer {
            client: Some(1), ip, encoder: Some("test".into()), stop: Arc::clone(&stop), socket,
        });
        preview.publish(Some(Arc::new(eframe::egui::ColorImage::from_rgb([1, 1], &[1, 2, 3]))));
        preview.configure(Some(clip), settings, true);
        assert_eq!(preview.status().viewer, Some(ip));
        assert_eq!(preview.status().encoder.as_deref(), Some("test"));
        let status = |viewer: u64| {
            let result = request(&preview, &format!("GET /status?viewer={viewer:016x} HTTP/1.1"));
            serde_json::from_str::<serde_json::Value>(result.split_once("\r\n\r\n").unwrap().1).unwrap()
        };
        assert_eq!(status(1)["busy"], false);
        assert_eq!(status(2)["busy"], true);
        assert!(request(&preview, "GET /live.mp4?viewer=0000000000000002 HTTP/1.1").starts_with("HTTP/1.1 409 "));
        assert!(request(&preview, "GET /live.mp4 HTTP/1.1").starts_with("HTTP/1.1 409 "));
        let generation = status(1)["generation"].as_u64().unwrap();
        assert!(!stop.load(Ordering::Acquire));
        preview.configure(Some(Path::new("two.mp4")), settings, true);
        assert!(stop.load(Ordering::Acquire));
        assert!(preview.state.latest.lock().unwrap().is_none());
        assert!(preview.status().viewer.is_none());
        assert_eq!(status(2)["busy"], false);
        assert_eq!(status(1)["generation"], generation + 1);
        drop(peer);
    }

    #[test]
    fn headset_receives_each_playback_frame_while_window_is_idle_and_rejects_stale_workers() {
        use crate::jobs::{AppEvent, Jobs};
        use crate::playback::PlaybackEvent;

        let preview = HeadsetPreview::listen(Ipv4Addr::LOCALHOST, 0).unwrap();
        let attach = || {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (socket, addr) = listener.accept().unwrap();
            preview.state.session.lock().unwrap().viewer = Some(Viewer {
                client: Some(1), ip: addr.ip(), encoder: None, stop: Arc::new(AtomicBool::new(false)), socket,
            });
            peer
        };
        preview.configure(Some(Path::new("one.mp4")), EncoderConfig::default(), false);
        let _first = attach();
        let jobs = Jobs::new(None);
        let route = &jobs.emitter.headset;
        route.set_publisher(preview.publisher());
        route.start(1, Path::new("one.mp4"));
        let event = |index: u8| PlaybackEvent::Frame {
            position: f64::from(index), picture: eframe::egui::ColorImage::from_rgb([1, 1], &[index; 3]).into(),
        };
        let emitter = jobs.emitter.clone();
        thread::spawn(move || {
            let mut emit = emitter.playback(1, true);
            for frame in 1..=60 {
                emit(event(frame));
            }
        }).join().unwrap();

        assert_eq!(preview.status().input_frames, 60);
        assert!(matches!(jobs.drain().as_slice(), [AppEvent::PlaybackFrame { .. }]));
        assert_eq!(preview.state.latest.lock().unwrap().as_ref().unwrap().pixels[0].r(), 60);
        let (position, held) = route.stop().unwrap();
        assert_eq!((position, held.pixels[0].r()), (60.0, 60));
        jobs.emitter.playback(1, true)(event(61));
        assert_eq!(preview.status().input_frames, 60);

        route.start(2, Path::new("one.mp4"));
        jobs.emitter.playback(1, true)(event(62)); // late result from before the seek
        jobs.emitter.playback(2, false)(event(63)); // raw source, unsuitable for the headset
        preview.configure(Some(Path::new("two.mp4")), EncoderConfig::default(), false);
        let _second = attach();
        jobs.emitter.playback(2, true)(event(64)); // route still belongs to the disconnected viewer
        assert_eq!(preview.status().input_frames, 60);
        assert!(preview.state.latest.lock().unwrap().is_none());
        route.set_publisher(preview.publisher());
        jobs.emitter.playback(2, true)(event(65)); // new viewer is already on a different clip
        assert_eq!(preview.status().input_frames, 60);
        route.start(3, Path::new("two.mp4"));
        jobs.emitter.playback(3, true)(event(66));
        assert_eq!(preview.status().input_frames, 61);
        assert_eq!(preview.state.latest.lock().unwrap().as_ref().unwrap().pixels[0].r(), 66);
    }

    #[test]
    fn stop_releases_port_immediately_even_with_an_idle_browser_connection() {
        let preview = HeadsetPreview::listen(Ipv4Addr::LOCALHOST, 0).unwrap();
        let address = preview.url().trim_start_matches("http://").trim_end_matches('/').to_owned();
        let _idle = TcpStream::connect(&address).unwrap();
        drop(preview);
        let _restarted = TcpListener::bind(address).unwrap();
    }
}
