//! Port of `modules/DoubleFish.RawPipeline/src/DoubleFish.RawPipeline/Sink/FFmpegSinks.cs`: the two sink kinds
//! in which ffmpeg encodes. (`src/DoubleFish.Core/Sink` left them out; the port has them, as the fall-back of
//! `Auto` on Windows and as the machinery of the macOS kind.)
//!
//! Differences from the C#: [`FFmpegPipeSink`] writes the container named by
//! `VideoSinkSettings::container_format` (the C# of that module knew "mp4" only), and it can encode with a
//! VideoToolbox encoder instead of hevc_nvenc (`video_toolbox.rs`).

use std::any::Any;
use std::io::Read;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::CancellationToken;

use super::elementary_stream_muxer::{ElementaryStreamMuxer, HevcAccessUnitSplitter};
use super::ffmpeg_child::FFmpegChild;
use super::threading::{join_within, lock, seconds, ticks, Abort, BlockingQueue, CancelRegistration};
use super::video_sink::{
    ffmpeg_nvenc_arguments, matrix_name, pixel_format_name, FormatSubstitution, FrameLayout, SubmissionOrder, VideoSink, VideoSinkError,
    VideoSinkResult, VideoSinkSettings,
};
use super::video_toolbox::{self, ChosenFormat};

/// The ffmpeg options up to and including the raw video input on standard input.
fn raw_input_arguments(s: &VideoSinkSettings, layout: FrameLayout) -> Vec<String> {
    [
        "-hide_banner", "-loglevel", "error", "-nostats", "-y",
        "-f", "rawvideo", "-pixel_format", pixel_format_name(layout),
        "-video_size", &format!("{}x{}", s.width, s.height), "-framerate", &s.frame_rate_text(),
        "-color_range", if s.full_range { "pc" } else { "tv" }, "-colorspace", matrix_name(s.matrix_coefficients), "-i", "pipe:0",
    ]
    .iter()
    .map(|text| text.to_string())
    .collect()
}

fn wrong_size(s: &VideoSinkSettings, layout: FrameLayout, given: usize) -> VideoSinkError {
    VideoSinkError::Argument(format!(
        "A {layout:?} frame of {} x {} has {} bytes; {given} were given. (Parameter 'frame')",
        s.width,
        s.height,
        s.bytes_per_frame(layout)
    ))
}

/// The baseline: one ffmpeg process encodes with hevc_nvenc and muxes; the frames go through its standard input in
/// the layout of the first submitted frame (packed xv30le is the lightest: 134 MB per 8192 x 4096 frame).
///
/// Opened by [`Self::new_video_toolbox`] it encodes with a VideoToolbox encoder instead (macOS).
pub(crate) struct FFmpegPipeSink {
    settings: VideoSinkSettings,
    cancellation: CancellationToken,
    kill_on_cancel: CancelRegistration,
    video_toolbox: Option<ChosenFormat>,
    open_notes: Vec<String>,
    wall_start: Option<Instant>,
    wall_seconds: f64,
    ffmpeg: Arc<Mutex<Option<Arc<FFmpegChild>>>>,
    layout: FrameLayout,
    next: i64,
    submit_ticks: i64,
    finished: bool,
}

impl FFmpegPipeSink {
    pub(crate) fn new(settings: &VideoSinkSettings, cancellation: &CancellationToken) -> FFmpegPipeSink {
        let ffmpeg: Arc<Mutex<Option<Arc<FFmpegChild>>>> = Arc::new(Mutex::new(None));
        let to_kill = Arc::clone(&ffmpeg);
        let kill_on_cancel = CancelRegistration::register(cancellation, move || {
            let running = lock(&to_kill).clone();
            if let Some(ffmpeg) = running {
                ffmpeg.kill();
            }
        });
        FFmpegPipeSink {
            settings: settings.clone(),
            cancellation: cancellation.clone(),
            kill_on_cancel,
            video_toolbox: None,
            open_notes: Vec::new(),
            wall_start: None,
            wall_seconds: 0.0,
            ffmpeg,
            layout: FrameLayout::PackedXv30,
            next: 0,
            submit_ticks: 0,
            finished: false,
        }
    }

    /// Not in the C#: the same sink with a VideoToolbox encoder. Finds the format the hardware takes by a trial
    /// encode (see `video_toolbox::choose_format`), so a machine without the encoder is refused here.
    pub(crate) fn new_video_toolbox(settings: &VideoSinkSettings, cancellation: &CancellationToken) -> Result<FFmpegPipeSink, VideoSinkError> {
        let chosen = video_toolbox::choose_format(settings)?;
        if cancellation.is_cancellation_requested() {
            return Err(VideoSinkError::Canceled);
        }

        Ok(FFmpegPipeSink::with_video_toolbox_format(settings, cancellation, chosen))
    }

    /// The sink for a format that was chosen already.
    pub(crate) fn with_video_toolbox_format(settings: &VideoSinkSettings, cancellation: &CancellationToken, chosen: ChosenFormat) -> FFmpegPipeSink {
        let mut sink = FFmpegPipeSink::new(settings, cancellation);
        sink.video_toolbox = Some(chosen);
        sink
    }

    fn encoder_name(&self) -> &'static str {
        self.video_toolbox.as_ref().map_or("hevc_nvenc", |chosen| chosen.format.encoder)
    }

    /// The encoding process, once the first frame was submitted (for tests).
    pub(crate) fn process_id(&self) -> u32 {
        lock(&self.ffmpeg).as_ref().map_or(0, |ffmpeg| ffmpeg.process_id())
    }

    /// The whole ffmpeg command for frames of the given layout.
    pub(crate) fn arguments(&self, layout: FrameLayout) -> Vec<String> {
        let s = &self.settings;
        let mut a = raw_input_arguments(s, layout);
        a.extend(s.mux_input_arguments.iter().cloned());
        a.extend(["-map".to_string(), "0:v".to_string()]);
        if s.mux_map_arguments.is_empty() {
            a.push("-an".to_string());
        } else {
            a.extend(s.mux_map_arguments.iter().cloned());
        }

        a.extend(["-sn".to_string(), "-dn".to_string()]);
        match &self.video_toolbox {
            Some(chosen) => a.extend(video_toolbox::video_toolbox_arguments(s, &chosen.format)),
            None => a.extend(ffmpeg_nvenc_arguments(s)),
        }

        a.extend(s.mux_output_arguments.iter().cloned());
        a.extend(["-f".to_string(), s.container_format.clone(), s.output_path.clone()]);
        a
    }

    /// A failure of ffmpeg, as the caller is to see it.
    fn seen_from_outside(&self, error: VideoSinkError) -> VideoSinkError {
        match error {
            VideoSinkError::Sink(_) if self.cancellation.is_cancellation_requested() => VideoSinkError::Canceled,
            // This sink was the fall-back of "auto": say why the faster ones were passed over, it is usually the real reason.
            VideoSinkError::Sink(message) if !self.open_notes.is_empty() => VideoSinkError::Sink(format!("{message} | {}", self.open_notes.join(" | "))),
            other => other,
        }
    }
}

impl VideoSink for FFmpegPipeSink {
    fn description(&self) -> String {
        format!("one ffmpeg process ({}), raw frames through standard input", self.encoder_name())
    }

    fn open_notes(&self) -> &[String] {
        &self.open_notes
    }

    fn add_open_notes(&mut self, notes: &[String]) {
        self.open_notes.extend_from_slice(notes);
    }

    fn format_substitution(&self) -> Option<&FormatSubstitution> {
        self.video_toolbox.as_ref().and_then(|chosen| chosen.substitution.as_ref())
    }

    fn submit(&mut self, frame_index: i64, frame: &[u8], layout: FrameLayout) -> Result<(), VideoSinkError> {
        if self.cancellation.is_cancellation_requested() {
            return Err(VideoSinkError::Canceled);
        }

        if self.finished {
            return Err(VideoSinkError::ObjectDisposed("Cannot access a disposed object. Object name: 'FFmpegPipeSink'.".to_string()));
        }

        if let Some(count) = self.settings.frame_count.filter(|&count| self.next >= count) {
            return Err(VideoSinkError::InvalidOperation(format!("All {count} frames were submitted already (VideoSinkSettings.FrameCount).")));
        }

        if frame_index != self.next {
            return Err(VideoSinkError::InvalidOperation(format!("Frame {} is due, frame {frame_index} was submitted.", self.next)));
        }

        if frame.len() != self.settings.bytes_per_frame(layout) {
            return Err(wrong_size(&self.settings, layout, frame.len()));
        }

        let running = lock(&self.ffmpeg).clone();
        let ffmpeg = match running {
            Some(ffmpeg) => {
                if layout != self.layout {
                    return Err(VideoSinkError::InvalidOperation(format!(
                        "The first frame was {:?}; all frames must have the same layout for this sink.",
                        self.layout
                    )));
                }

                ffmpeg
            }
            None => {
                self.layout = layout;
                self.wall_start = Some(Instant::now());
                let ffmpeg = Arc::new(FFmpegChild::new(&self.settings.ffmpeg_path, &self.arguments(layout), None)?);
                *lock(&self.ffmpeg) = Some(Arc::clone(&ffmpeg));
                ffmpeg
            }
        };

        let t0 = ticks();
        ffmpeg.write(frame).map_err(|error| self.seen_from_outside(error))?;
        self.submit_ticks += ticks() - t0;
        self.next += 1;
        Ok(())
    }

    fn finish(&mut self) -> Result<VideoSinkResult, VideoSinkError> {
        if self.cancellation.is_cancellation_requested() {
            return Err(VideoSinkError::Canceled);
        }

        if self.finished {
            return Err(VideoSinkError::InvalidOperation("The sink was finished already.".to_string()));
        }

        let Some(ffmpeg) = lock(&self.ffmpeg).clone() else {
            return Err(VideoSinkError::Sink("No frame was submitted.".to_string()));
        };

        if let Some(count) = self.settings.frame_count.filter(|&count| self.next != count) {
            return Err(VideoSinkError::Sink(format!("{} of {count} frames were submitted (VideoSinkSettings.FrameCount).", self.next)));
        }

        let t0 = Instant::now();
        ffmpeg.finish("encode", None, None).map_err(|error| self.seen_from_outside(error))?;
        self.finished = true;
        self.wall_seconds = self.wall_start.map_or(0.0, |start| start.elapsed().as_secs_f64());
        let mut notes = self.open_notes.clone();
        if let Some(chosen) = &self.video_toolbox {
            notes.extend(chosen.notes.iter().cloned());
        }

        let said = ffmpeg.errors();
        if !said.is_empty() {
            notes.push(format!("ffmpeg: {said}"));
        }

        Ok(VideoSinkResult {
            frames: self.next,
            video_bytes: 0,
            seconds: self.wall_seconds,
            submit_seconds: seconds(self.submit_ticks),
            finish_seconds: t0.elapsed().as_secs_f64(),
            description: format!("{}, {}", self.description(), pixel_format_name(self.layout)),
            commands: vec![ffmpeg.command_line().to_string()],
            notes,
            peak_queued_bytes: 0,
            back_pressure_seconds: 0.0,
            substitution: self.format_substitution().cloned(),
        })
    }

    fn dispose(&mut self) {
        self.kill_on_cancel.dispose();
        if let Some(ffmpeg) = lock(&self.ffmpeg).as_ref() {
            ffmpeg.dispose(); // kills a process that was not finished
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for FFmpegPipeSink {
    fn drop(&mut self) {
        self.dispose();
    }
}

struct Run {
    first: i64,
    path: String,
    ffmpeg: Arc<FFmpegChild>,
    queue: Arc<BlockingQueue<Vec<u8>>>,
    writer: Option<JoinHandle<()>>,
}

/// What the threads of [`FFmpegChunkedSink`] share.
struct ChunkedShared {
    abort: Abort,
    cancellation: CancellationToken,
    error: Mutex<Option<VideoSinkError>>,
    pool: Mutex<Vec<Vec<u8>>>,
    /// The encoders, for the cancel that ends them.
    encoders: Mutex<Vec<Arc<FFmpegChild>>>,
}

impl ChunkedShared {
    fn fail(&self, error: VideoSinkError) {
        lock(&self.error).get_or_insert(error);
        self.abort.cancel();
    }

    /// Cancellation first: the encoders are killed when the token is cancelled, and what they then report is not the news.
    fn throw_if_failed(&self) -> Result<(), VideoSinkError> {
        if self.cancellation.is_cancellation_requested() {
            return Err(VideoSinkError::Canceled);
        }

        match lock(&self.error).as_ref() {
            Some(error) => Err(VideoSinkError::Sink(format!("The sink failed: {}", error.message()))),
            None => Ok(()),
        }
    }

    fn kill_all(&self) {
        let encoders = lock(&self.encoders).clone();
        for ffmpeg in encoders {
            ffmpeg.kill();
        }
    }
}

/// Several ffmpeg/hevc_nvenc processes side by side. The frames are cut into as many runs of whole GOPs as there
/// are processes; each process encodes one run into an elementary stream file (every GOP starts with an IDR picture
/// and its parameter sets), and at the end the files are passed in order through one stream-copy mux. Nothing is
/// encoded twice. Needs the frame count up front and frames in [`VideoSink::frame_at_position`] order; uses temporary
/// files of the size of the video next to the output.
pub(crate) struct FFmpegChunkedSink {
    settings: VideoSinkSettings,
    shared: Arc<ChunkedShared>,
    kill_on_cancel: CancelRegistration,
    open_notes: Vec<String>,
    wall_start: Option<Instant>,
    frames: i64,
    run_length: i64,
    runs: Vec<Run>,
    order: Vec<i64>,
    layout: Option<FrameLayout>,
    position: i64,
    submit_ticks: i64,
    finished: bool,
    disposed: bool,
}

impl FFmpegChunkedSink {
    pub(crate) fn new(settings: &VideoSinkSettings, cancellation: &CancellationToken) -> Result<FFmpegChunkedSink, VideoSinkError> {
        let frames = settings.frame_count.ok_or_else(|| {
            VideoSinkError::Sink("The chunked ffmpeg sink needs the number of frames up front (VideoSinkSettings.FrameCount).".to_string())
        })?;
        if frames > 1 << 24 {
            return Err(VideoSinkError::Sink("The chunked ffmpeg sink is limited to 16.7 million frames.".to_string()));
        }

        let gop = i64::from(settings.gop_frames);
        let gops = (frames + gop - 1) / gop;
        let processes = i64::from(if settings.parallelism == 0 { 2 } else { settings.parallelism }).min(gops);
        let run_length = ((gops + processes - 1) / processes) * gop;
        let shared = Arc::new(ChunkedShared {
            abort: Abort::linked_to(cancellation),
            cancellation: cancellation.clone(),
            error: Mutex::new(None),
            pool: Mutex::new(Vec::new()),
            encoders: Mutex::new(Vec::new()),
        });
        let to_kill = Arc::clone(&shared);
        let kill_on_cancel = CancelRegistration::register(cancellation, move || to_kill.kill_all());
        Ok(FFmpegChunkedSink {
            settings: settings.clone(),
            shared,
            kill_on_cancel,
            open_notes: Vec::new(),
            wall_start: None,
            frames,
            run_length,
            runs: Vec::new(),
            order: SubmissionOrder::interleaved_runs(frames, run_length),
            layout: None,
            position: 0,
            submit_ticks: 0,
            finished: false,
            disposed: false,
        })
    }

    /// The encoding processes, once the first frame was submitted (for tests).
    pub(crate) fn process_ids(&self) -> Vec<u32> {
        self.runs.iter().map(|run| run.ffmpeg.process_id()).collect()
    }

    fn start(&mut self, layout: FrameLayout) -> Result<(), VideoSinkError> {
        self.layout = Some(layout);
        self.wall_start = Some(Instant::now());
        let s = &self.settings;
        let mut first = 0_i64;
        while first < self.frames {
            let number = self.runs.len();
            let path = format!("{}.run{number}.hevc", s.output_path);
            let mut a = raw_input_arguments(s, layout);
            a.extend(["-map".to_string(), "0:v".to_string(), "-an".to_string()]);
            a.extend(ffmpeg_nvenc_arguments(s));
            a.extend(["-f".to_string(), "hevc".to_string(), path.clone()]);
            let failing = Arc::downgrade(&self.shared);
            let ffmpeg = Arc::new(FFmpegChild::new(
                &s.ffmpeg_path,
                &a,
                Some(Box::new(move |error| {
                    if let Some(shared) = failing.upgrade() {
                        shared.fail(error);
                    }
                })),
            )?);
            lock(&self.shared.encoders).push(Arc::clone(&ffmpeg));
            let queue: Arc<BlockingQueue<Vec<u8>>> = Arc::new(BlockingQueue::new(Some(1)));
            let writer = {
                let (shared, ffmpeg, queue) = (Arc::clone(&self.shared), Arc::clone(&ffmpeg), Arc::clone(&queue));
                std::thread::Builder::new()
                    .name(format!("sink run {number}"))
                    .spawn(move || write_run(&shared, &ffmpeg, &queue))
                    .map_err(|error| VideoSinkError::Sink(format!("A thread of the sink could not be started: {error}")))?
            };
            self.runs.push(Run { first, path, ffmpeg, queue, writer: Some(writer) });
            first += self.run_length;
        }

        Ok(())
    }

    fn finish_core(&mut self) -> Result<VideoSinkResult, VideoSinkError> {
        let t0 = Instant::now();
        for run in &self.runs {
            run.queue.complete_adding();
        }

        for run in &mut self.runs {
            if let Some(writer) = run.writer.take() {
                let _ = writer.join();
            }
        }

        self.shared.throw_if_failed()?;
        let mut commands: Vec<String> = Vec::new();
        let mut notes = self.open_notes.clone();
        for run in &self.runs {
            run.ffmpeg.finish(&format!("encode of frames {}..", run.first), None, None)?;
            commands.push(run.ffmpeg.command_line().to_string());
            let said = run.ffmpeg.errors();
            if !said.is_empty() {
                notes.push(format!("ffmpeg: {said}"));
            }
        }

        let encode_done = t0.elapsed().as_secs_f64();
        let bytes;
        {
            let muxer = Arc::new(ElementaryStreamMuxer::new(&self.settings, None)?);
            let to_end = Arc::clone(&muxer);
            let mut end_on_cancel = CancelRegistration::register(&self.shared.cancellation, move || to_end.dispose());

            // The runs are cut back into pictures (the muxer takes whole access units) and passed on in order.
            let mut block = vec![0_u8; 4 << 20];
            let mut splitter = HevcAccessUnitSplitter::new();
            let mut pass = |access_unit: &[u8]| muxer.write_access_unit(access_unit);
            for run in &self.runs {
                let mut file = std::fs::File::open(&run.path)
                    .map_err(|error| VideoSinkError::Sink(format!("The encoded run \"{}\" cannot be read: {error}", run.path)))?;
                loop {
                    let read = file
                        .read(&mut block)
                        .map_err(|error| VideoSinkError::Sink(format!("The encoded run \"{}\" cannot be read: {error}", run.path)))?;
                    if read == 0 {
                        break;
                    }

                    if self.shared.cancellation.is_cancellation_requested() {
                        return Err(VideoSinkError::Canceled);
                    }

                    splitter.add(&block[..read], &mut pass)?;
                }

                splitter.finish(&mut pass)?;
            }

            muxer.finish(None, None)?;
            commands.push(muxer.command_line().to_string());
            bytes = muxer.bytes();
            end_on_cancel.dispose();
        }

        self.delete_run_files();
        self.finished = true;
        notes.push(format!("encoders finished {encode_done:.2} s after the last submit; the join took the rest of the finish time."));
        Ok(VideoSinkResult {
            frames: self.frames,
            video_bytes: bytes,
            seconds: self.wall_start.map_or(0.0, |start| start.elapsed().as_secs_f64()),
            submit_seconds: seconds(self.submit_ticks),
            finish_seconds: t0.elapsed().as_secs_f64(),
            description: format!("{}, {}", self.description(), pixel_format_name(self.layout.unwrap_or(FrameLayout::PackedXv30))),
            commands,
            notes,
            peak_queued_bytes: 0,
            back_pressure_seconds: 0.0,
            substitution: None,
        })
    }

    fn delete_run_files(&self) {
        for run in &self.runs {
            let _ = std::fs::remove_file(&run.path);
        }
    }
}

fn write_run(shared: &ChunkedShared, ffmpeg: &FFmpegChild, queue: &BlockingQueue<Vec<u8>>) {
    while let Ok(Some(frame)) = queue.take(Some(&shared.abort)) {
        if let Err(error) = ffmpeg.write(&frame) {
            shared.fail(error);
            return;
        }

        lock(&shared.pool).push(frame);
    }
}

impl VideoSink for FFmpegChunkedSink {
    fn description(&self) -> String {
        format!("{} ffmpeg processes (hevc_nvenc), runs of {} frames, joined by stream copy", self.runs.len().max(1), self.run_length)
    }

    fn open_notes(&self) -> &[String] {
        &self.open_notes
    }

    fn add_open_notes(&mut self, notes: &[String]) {
        self.open_notes.extend_from_slice(notes);
    }

    fn frame_at_position(&self, position: i64) -> i64 {
        self.order[position as usize]
    }

    fn submit(&mut self, frame_index: i64, frame: &[u8], layout: FrameLayout) -> Result<(), VideoSinkError> {
        self.shared.throw_if_failed()?;
        if self.finished {
            return Err(VideoSinkError::ObjectDisposed("Cannot access a disposed object. Object name: 'FFmpegChunkedSink'.".to_string()));
        }

        if self.position >= self.frames {
            return Err(VideoSinkError::InvalidOperation(format!("All {} frames were submitted already.", self.frames)));
        }

        let due = self.order[self.position as usize];
        if frame_index != due {
            return Err(VideoSinkError::InvalidOperation(format!(
                "Frame {due} is due at position {} (VideoSink.FrameAtPosition), frame {frame_index} was submitted.",
                self.position
            )));
        }

        if frame.len() != self.settings.bytes_per_frame(layout) {
            return Err(wrong_size(&self.settings, layout, frame.len()));
        }

        match self.layout {
            None => self.start(layout)?,
            Some(first) if first != layout => {
                return Err(VideoSinkError::InvalidOperation(format!("The first frame was {first:?}; all frames must have the same layout for this sink.")));
            }
            Some(_) => {}
        }

        let t0 = ticks();
        let run = &self.runs[(frame_index / self.run_length) as usize];
        let mut copy = lock(&self.shared.pool).pop().filter(|pooled| pooled.len() == frame.len()).unwrap_or_else(|| vec![0_u8; frame.len()]);
        copy.copy_from_slice(frame);
        if run.queue.add(copy, Some(&self.shared.abort)).is_err() {
            self.shared.throw_if_failed()?;
            return Err(VideoSinkError::Canceled);
        }

        self.position += 1;
        self.submit_ticks += ticks() - t0;
        Ok(())
    }

    fn finish(&mut self) -> Result<VideoSinkResult, VideoSinkError> {
        self.shared.throw_if_failed()?;
        if self.finished {
            return Err(VideoSinkError::InvalidOperation("The sink was finished already.".to_string()));
        }

        if self.position != self.frames {
            return Err(VideoSinkError::Sink(format!("{} of {} frames were submitted.", self.position, self.frames)));
        }

        self.finish_core().map_err(|error| match error {
            VideoSinkError::Sink(_) if self.shared.cancellation.is_cancellation_requested() => VideoSinkError::Canceled,
            other => other,
        })
    }

    fn dispose(&mut self) {
        if self.disposed {
            return;
        }

        self.disposed = true;
        self.kill_on_cancel.dispose();
        if !self.finished {
            self.shared.abort.cancel();
            self.shared.kill_all();
            for run in &mut self.runs {
                if let Some(writer) = run.writer.take() {
                    if join_within(&writer, Duration::from_millis(5000)) {
                        let _ = writer.join();
                    }
                }
            }
        }

        for run in &self.runs {
            run.ffmpeg.dispose();
        }

        if !self.finished {
            self.delete_run_files();
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for FFmpegChunkedSink {
    fn drop(&mut self) {
        self.dispose();
    }
}
