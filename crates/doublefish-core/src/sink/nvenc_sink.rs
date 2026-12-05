//! Port of `src/DoubleFish.Core/Sink/NvencSink.cs`. Windows only.
//!
//! HEVC 4:4:4 10-bit through the NVIDIA encoder API inside this process: no raw frame crosses a process boundary.
//! ```text
//! submitting thread: free input buffer -> copy / upload the frame -> nvEncEncodePicture        (per session, in order)
//! drain thread (one per session): nvEncLockBitstream (waits for the picture) -> packet
//! writer thread: packets in frame order -> ffmpeg -f ivf -i pipe:0 -c:v copy (+ the caller's sound) -> MP4
//! ```
//! Memory is bounded at both ends: a submit waits for a free input buffer (the encoder is behind) and, when more
//! than `VideoSinkSettings::max_queued_megabytes` of encoded video wait for the writer, for the writer.
//! With `cuda` the input buffers are CUDA device memory of the device's primary context (frames are uploaded
//! with one host-to-device copy, or handed over as device pointers and copied device-to-device); without, they are
//! the encoder's own system-memory buffers. More than one session = whole GOPs dealt out in turn; every GOP starts
//! with an IDR picture and its parameter sets, so the packets of all sessions in frame order are one valid stream.
//!
//! No wait is without an end: a cancel ends the muxing ffmpeg at once (a registration on the token), every wait in
//! `finish` looks at the token, and a writer that takes nothing for
//! `VideoSinkSettings::writer_stall_timeout_seconds` fails the sink. An unfinished sink removes its output.
//!
//! The C# class is one object that three kinds of threads reach into; here what they share is [`Core`], and
//! [`NvencSink`] is the part that only the submitting thread touches.

use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::support::dotnet_text::{equals_ordinal_ignore_case, format_double_custom};
use crate::CancellationToken;

use super::elementary_stream_muxer::ElementaryStreamMuxer;
#[cfg(feature = "gpu")]
use super::cuda_external_frame::CudaExternalFrame;
use super::frame_layouts::FrameLayouts;
use super::nvenc_native::nv_enc::{self, Api, Block};
use super::nvenc_native::{CudaDriver, CudaScope};
use super::threading::{elapsed_since, join_within, lock, seconds, ticks, Abort, BlockingQueue, CancelRegistration, Semaphore};
use super::video_sink::{FrameLayout, SubmissionOrder, VideoSink, VideoSinkError, VideoSinkKind, VideoSinkResult, VideoSinkSettings};

#[cfg(all(test, feature = "gpu"))]
#[path = "tests/cuda_shared_frame_tests.rs"]
mod cuda_shared_frame_tests;

#[derive(Default)]
struct Slot {
    /// System memory mode.
    input_buffer: usize,
    /// CUDA mode.
    device: u64,
    registered: usize,
    mapped: usize,
    bitstream: usize,
}

/// What the C# guards with `Session.ApiLock`.
struct ApiState {
    pic: Block,
    lock_in: Block,
    map: Block,
    frames: i64,
}

struct Session {
    index: i32,
    encoder: AtomicUsize,
    slots: Vec<Mutex<Slot>>,
    /// Numbers of the slots that are free.
    free: BlockingQueue<usize>,
    /// Slot and frame number of the pictures inside the encoder, in the order they were handed over.
    pending: BlockingQueue<(usize, i64)>,
    api: Mutex<ApiState>,
    lock_out: Mutex<Block>,
}

impl Session {
    fn new(index: i32) -> Session {
        Session {
            index,
            encoder: AtomicUsize::new(0),
            slots: Vec::new(),
            free: BlockingQueue::new(None),
            pending: BlockingQueue::new(None),
            api: Mutex::new(ApiState {
                pic: Block::new(8192, nv_enc::struct_version(6, true)),
                lock_in: Block::new(4096, nv_enc::struct_version(1, false)),
                map: Block::new(4096, nv_enc::struct_version(4, false)),
                frames: 0,
            }),
            lock_out: Mutex::new(Block::new(4096, nv_enc::struct_version(1, true))),
        }
    }

    fn encoder(&self) -> usize {
        self.encoder.load(Ordering::SeqCst)
    }
}

/// What the C# guards with `_queueGate`.
struct Queue {
    queued_bytes: i64,
    peak_queued_bytes: i64,
    next_to_write: i64,
    /// Per session: the highest frame number handed to it.
    last_submitted: Vec<i64>,
}

/// What the C# guards with `_endGate`.
#[derive(Default)]
struct End {
    finished: bool,
    abandoned: bool,
}

/// What the submitting thread, the drain threads, the writer thread and a cancel share.
struct Core {
    settings: VideoSinkSettings,
    cuda: bool,
    cancellation: CancellationToken,
    abort: Abort,
    api: Api,
    driver: &'static CudaDriver,
    context: usize,
    sessions: Vec<Session>,
    /// Frame number -> the encoded picture and the bytes it is counted with.
    packets: Mutex<HashMap<i64, (Vec<u8>, i64)>>,
    packet_ready: Semaphore,
    queue: Mutex<Queue>,
    queue_changed: Condvar,
    queue_limit: i64,
    muxer: OnceLock<ElementaryStreamMuxer>,
    error: Mutex<Option<VideoSinkError>>,
    total_frames: AtomicI64,
    lock_ticks: AtomicI64,
    mux_ticks: AtomicI64,
    writing: AtomicBool,
    end: Mutex<End>,
    stall_limit: Option<Duration>,
}

fn check(api: &Api, encoder: usize, status: i32, what: &str) -> Result<(), VideoSinkError> {
    if status != nv_enc::SUCCESS {
        let detail = api.last_error(encoder);
        let detail = if detail.is_empty() { String::new() } else { format!(" ({})", detail.trim()) };
        return Err(VideoSinkError::Sink(format!("NVENC: {what} failed: {}{detail}.", nv_enc::status_name(status))));
    }

    Ok(())
}

fn capability(api: &Api, encoder: usize, capability: i32) -> Result<i32, VideoSinkError> {
    let mut block = Block::new(512, nv_enc::struct_version(1, false));
    block.set_i32(nv_enc::caps::CAPS_TO_QUERY, capability);
    let mut value = 0;
    check(api, encoder, api.get_encode_caps(encoder, nv_enc::CODEC_HEVC, &mut block, &mut value), "nvEncGetEncodeCaps")?;
    Ok(value)
}

/// What opening the sessions needs and leaves behind.
struct Opening<'a> {
    settings: &'a VideoSinkSettings,
    cuda: bool,
    api: &'a Api,
    driver: &'static CudaDriver,
    context: usize,
    pitch: i32,
    frame_bytes: i32,
    planned_sessions: i32,
    engines: i32,
    notes: Vec<String>,
}

impl Opening<'_> {
    fn open_session(&mut self, index: i32) -> Result<Session, VideoSinkError> {
        let mut session = Session::new(index);
        match self.fill_session(&mut session) {
            Ok(()) => Ok(session),
            Err(error) => {
                destroy_session(self.api, self.driver, self.context, &session);
                Err(error)
            }
        }
    }

    fn fill_session(&mut self, session: &mut Session) -> Result<(), VideoSinkError> {
        use nv_enc::{config, init};

        let s = self.settings;
        let api = self.api;
        let index = session.index;
        {
            let mut open = Block::new(4096, nv_enc::struct_version(1, false));
            open.set_u32(nv_enc::open::DEVICE_TYPE, nv_enc::DEVICE_TYPE_CUDA);
            open.set_ptr(nv_enc::open::DEVICE, self.context);
            open.set_u32(nv_enc::open::API_VERSION, nv_enc::API_VERSION);
            let mut encoder = 0_usize;
            let status = api.open_session_ex(&mut open, &mut encoder);
            if status != nv_enc::SUCCESS {
                return Err(VideoSinkError::Sink(format!("NVENC: session {} could not be opened: {}.", index + 1, nv_enc::status_name(status))));
            }

            session.encoder.store(encoder, Ordering::SeqCst);
        }

        let encoder = session.encoder();
        if index == 0 {
            let max_width = capability(api, encoder, nv_enc::CAPS_WIDTH_MAX)?;
            let max_height = capability(api, encoder, nv_enc::CAPS_HEIGHT_MAX)?;
            if capability(api, encoder, nv_enc::CAPS_SUPPORT_YUV444)? == 0 || capability(api, encoder, nv_enc::CAPS_SUPPORT_TEN_BIT)? == 0 {
                return Err(VideoSinkError::Sink("NVENC: this GPU does not encode HEVC 4:4:4 10-bit.".to_string()));
            }

            if s.width > max_width || s.height > max_height {
                return Err(VideoSinkError::Sink(format!(
                    "NVENC: {} x {} is above this GPU's HEVC limit of {max_width} x {max_height}.",
                    s.width, s.height
                )));
            }

            self.engines = capability(api, encoder, nv_enc::CAPS_NUM_ENCODER_ENGINES)?;
            self.notes.push(format!(
                "NVENC API {}.{} (used as {}.{}), HEVC up to {max_width} x {max_height}, encoder engines {}",
                api.max_supported_version() >> 4,
                api.max_supported_version() & 15,
                nv_enc::API_MAJOR,
                nv_enc::API_MINOR,
                capability(api, encoder, nv_enc::CAPS_NUM_ENCODER_ENGINES)?
            ));
        }

        let preset = nv_enc::preset(s.preset);
        let tuning = if s.lossless { nv_enc::TUNING_LOSSLESS } else { nv_enc::TUNING_HIGH_QUALITY };
        let mut preset_config = Block::new(16384, nv_enc::struct_version(4, true));
        let cfg = nv_enc::preset_config::CONFIG;
        preset_config.set_u32(cfg, nv_enc::struct_version(8, true));
        preset_config.set_u32(cfg + config::RC_VERSION, nv_enc::struct_version(1, false));
        check(api, encoder, api.get_preset_config_ex(encoder, nv_enc::CODEC_HEVC, preset, tuning, &mut preset_config), "nvEncGetEncodePresetConfigEx")?;

        preset_config.set_u32(cfg, nv_enc::struct_version(8, true));
        preset_config.set_id(cfg + config::PROFILE_GUID, nv_enc::PROFILE_HEVC_FREXT);
        preset_config.set_u32(cfg + config::GOP_LENGTH, s.gop_frames as u32);
        preset_config.set_i32(cfg + config::FRAME_INTERVAL_P, 1);
        preset_config.set_u32(cfg + config::RC_VERSION, nv_enc::struct_version(1, false));
        let rc_bits = preset_config.u32(cfg + config::RC_BIT_FIELDS) & !(config::ENABLE_AQ | config::ENABLE_LOOKAHEAD | config::ENABLE_TEMPORAL_AQ);
        preset_config.set_u32(cfg + config::RC_BIT_FIELDS, rc_bits);
        preset_config.set_u16(cfg + config::LOOKAHEAD_DEPTH, 0);
        if s.lossless {
            preset_config.set_u32(cfg + config::RC_MODE, nv_enc::RATE_CONTROL_CONST_QP);
            preset_config.set_u32(cfg + config::CONST_QP_P, 0);
            preset_config.set_u32(cfg + config::CONST_QP_B, 0);
            preset_config.set_u32(cfg + config::CONST_QP_I, 0);
        } else if let Some(mbps) = s.bitrate_mbps {
            preset_config.set_u32(cfg + config::RC_MODE, nv_enc::RATE_CONTROL_VBR);
            preset_config.set_u32(cfg + config::AVERAGE_BIT_RATE, (mbps * 1e6).round_ties_even() as u32);
            let peak = f64::min(s.max_bitrate_mbps.unwrap_or(mbps * 1.25), 2147.0);
            preset_config.set_u32(cfg + config::MAX_BIT_RATE, (peak * 1e6).round_ties_even() as u32);
            if let Some(vbv) = s.vbv_buffer_megabits {
                preset_config.set_u32(cfg + config::VBV_BUFFER_SIZE, (vbv * 1e6).round_ties_even() as u32);
                // 0 = the driver's default
                preset_config.set_u32(cfg + config::VBV_INITIAL_DELAY, (vbv * 1e6 * s.vbv_initial_fullness.unwrap_or(0.0)).round_ties_even() as u32);
            }

            preset_config.set_u32(cfg + config::MULTI_PASS, 0);
        } else {
            preset_config.set_u32(cfg + config::RC_MODE, nv_enc::RATE_CONTROL_CONST_QP);
            preset_config.set_u32(cfg + config::CONST_QP_P, s.constant_qp as u32);
            preset_config.set_u32(cfg + config::CONST_QP_B, s.constant_qp as u32);
            preset_config.set_u32(cfg + config::CONST_QP_I, s.constant_qp as u32);
            preset_config.set_u32(cfg + config::MULTI_PASS, 0);
        }

        preset_config.set_u32(cfg + config::HEVC_LEVEL, s.hevc_level_idc.unwrap_or(0) as u32); // 0 = chosen by the encoder
        preset_config.set_u32(cfg + config::HEVC_TIER, 1); // high
        let mut hevc_bits = preset_config.u32(cfg + config::HEVC_BIT_FIELDS);
        hevc_bits &= !((3 << config::CHROMA_FORMAT_SHIFT) | (7 << config::BIT_DEPTH_MINUS8_SHIFT) | config::DISABLE_SPS_PPS);
        hevc_bits |= (3 << config::CHROMA_FORMAT_SHIFT) | (2 << config::BIT_DEPTH_MINUS8_SHIFT) | config::REPEAT_SPS_PPS;
        preset_config.set_u32(cfg + config::HEVC_BIT_FIELDS, hevc_bits);
        preset_config.set_u32(cfg + config::HEVC_IDR_PERIOD, s.gop_frames as u32);
        preset_config.set_u32(cfg + config::VUI_VIDEO_SIGNAL_TYPE_PRESENT, 1);
        preset_config.set_u32(cfg + config::VUI_VIDEO_FORMAT, 5);
        preset_config.set_u32(cfg + config::VUI_FULL_RANGE, u32::from(s.full_range));
        preset_config.set_u32(cfg + config::VUI_COLOUR_DESCRIPTION_PRESENT, 1);
        preset_config.set_u32(cfg + config::VUI_PRIMARIES, s.colour_primaries as u32);
        preset_config.set_u32(cfg + config::VUI_TRANSFER, s.transfer_characteristics as u32);
        preset_config.set_u32(cfg + config::VUI_MATRIX, s.matrix_coefficients as u32);

        // Split-frame encoding (one picture on two encoder engines). Values of the field: 0 = the driver decides,
        // 2 / 3 = forced on that many engines, 15 = off. The sink's own default: forced on 2 when there is one
        // session, the GPU has two engines and the picture is UHD or larger (measured at 8192 x 4096, 2 Gbit/s:
        // p7 10 -> 19 fps, p4 27 -> 50 fps, PSNR unchanged to 0.01 dB); if the driver refuses, its own choice.
        let split_modes: &[u32] = match s.split_encode {
            Some(0) => &[15],
            Some(1) => &[0],
            Some(2) => &[2],
            Some(3) => &[3],
            _ if self.planned_sessions == 1 && self.engines >= 2 && i64::from(s.width) * i64::from(s.height) >= 3840 * 2160 => &[2, 0],
            _ => &[0],
        };
        for (attempt, &split_mode) in split_modes.iter().enumerate() {
            let mut parameters = Block::new(4096, nv_enc::struct_version(6, true));
            parameters.set_id(init::ENCODE_GUID, nv_enc::CODEC_HEVC);
            parameters.set_id(init::PRESET_GUID, preset);
            parameters.set_u32(init::WIDTH, s.width as u32);
            parameters.set_u32(init::HEIGHT, s.height as u32);
            parameters.set_u32(init::DAR_WIDTH, s.width as u32);
            parameters.set_u32(init::DAR_HEIGHT, s.height as u32);
            parameters.set_u32(init::FRAME_RATE_NUM, s.frame_rate_numerator as u32);
            parameters.set_u32(init::FRAME_RATE_DEN, s.frame_rate_denominator as u32);
            parameters.set_u32(init::ENABLE_ASYNC, 0);
            parameters.set_u32(init::ENABLE_PTD, 1);
            let bit_fields = parameters.u32(init::BIT_FIELDS) | (split_mode << init::SPLIT_ENCODE_SHIFT);
            parameters.set_u32(init::BIT_FIELDS, bit_fields);
            parameters.set_ptr(init::ENCODE_CONFIG, preset_config.pointer_at(cfg));
            parameters.set_u32(init::MAX_WIDTH, s.width as u32);
            parameters.set_u32(init::MAX_HEIGHT, s.height as u32);
            parameters.set_i32(init::TUNING_INFO, tuning);
            let status = api.initialize_encoder(encoder, &mut parameters);
            if status != nv_enc::SUCCESS && attempt + 1 < split_modes.len() {
                self.notes.push(format!(
                    "split-frame encoding on 2 engines was refused ({}); the driver's own choice is used.",
                    nv_enc::status_name(status)
                ));
                continue;
            }

            check(api, encoder, status, "nvEncInitializeEncoder")?;
            if index == 0 {
                self.notes.push(format!(
                    "split-frame encoding: {}",
                    match split_mode {
                        0 => "left to the driver".to_string(),
                        15 => "off".to_string(),
                        n => format!("forced on {n} engines"),
                    }
                ));
            }

            break;
        }

        for number in 0..s.buffers_per_session as usize {
            session.slots.push(Mutex::new(Slot::default()));
            let mut slot = Slot::default();
            {
                let mut create = Block::new(2048, nv_enc::struct_version(1, false));
                let created = check(api, encoder, api.create_bitstream_buffer(encoder, &mut create), "nvEncCreateBitstreamBuffer");
                slot.bitstream = create.ptr(nv_enc::create_bitstream::BITSTREAM_BUFFER);
                created?;
            }

            // What exists so far is in the session at once, so that a failure below can release it.
            *lock(&session.slots[number]) = Slot { bitstream: slot.bitstream, ..Slot::default() };
            if self.cuda {
                {
                    let _scope = CudaScope::new(self.driver, self.context)?;
                    // SAFETY: a place for the address; the context is current.
                    let status = unsafe { (self.driver.cuMemAlloc_v2)(&raw mut slot.device, self.frame_bytes as usize) };
                    if status != 0 {
                        return Err(VideoSinkError::Sink(format!(
                            "CUDA: no device memory for an input frame of {} MiB (error {status}).",
                            self.frame_bytes / 1_048_576
                        )));
                    }
                }

                lock(&session.slots[number]).device = slot.device;
                let mut register = Block::new(4096, nv_enc::struct_version(4, false));
                register.set_u32(nv_enc::register::RESOURCE_TYPE, nv_enc::RESOURCE_TYPE_CUDA_DEVICE_POINTER);
                register.set_u32(nv_enc::register::WIDTH, s.width as u32);
                register.set_u32(nv_enc::register::HEIGHT, s.height as u32);
                register.set_u32(nv_enc::register::PITCH, self.pitch as u32);
                register.set_ptr(nv_enc::register::RESOURCE_TO_REGISTER, slot.device as usize);
                register.set_u32(nv_enc::register::BUFFER_FORMAT, nv_enc::BUFFER_FORMAT_YUV444_TEN_BIT);
                register.set_u32(nv_enc::register::BUFFER_USAGE, 0);
                check(api, encoder, api.register_resource(encoder, &mut register), "nvEncRegisterResource")?;
                slot.registered = register.ptr(nv_enc::register::REGISTERED_RESOURCE);
            } else {
                let mut create = Block::new(2048, nv_enc::struct_version(1, false));
                create.set_u32(nv_enc::create_input::WIDTH, s.width as u32);
                create.set_u32(nv_enc::create_input::HEIGHT, s.height as u32);
                create.set_u32(nv_enc::create_input::BUFFER_FORMAT, nv_enc::BUFFER_FORMAT_YUV444_TEN_BIT);
                check(api, encoder, api.create_input_buffer(encoder, &mut create), "nvEncCreateInputBuffer")?;
                slot.input_buffer = create.ptr(nv_enc::create_input::INPUT_BUFFER);
            }

            *lock(&session.slots[number]) = slot;
            let _ = session.free.add(number, None);
        }

        Ok(())
    }
}

fn destroy_session(api: &Api, driver: &'static CudaDriver, context: usize, session: &Session) {
    let encoder = session.encoder.swap(0, Ordering::SeqCst);
    if encoder != 0 {
        for slot in &session.slots {
            let mut slot = lock(slot);
            if slot.mapped != 0 {
                api.unmap_input_resource(encoder, slot.mapped);
                slot.mapped = 0;
            }

            if slot.registered != 0 {
                api.unregister_resource(encoder, slot.registered);
                slot.registered = 0;
            }

            if slot.input_buffer != 0 {
                api.destroy_input_buffer(encoder, slot.input_buffer);
                slot.input_buffer = 0;
            }

            if slot.bitstream != 0 {
                api.destroy_bitstream_buffer(encoder, slot.bitstream);
                slot.bitstream = 0;
            }
        }

        api.destroy_encoder(encoder);
    }

    if context != 0 && session.slots.iter().any(|slot| lock(slot).device != 0) {
        // SAFETY: the retained context; every address freed was allocated in it and is freed once.
        unsafe {
            (driver.cuCtxPushCurrent_v2)(context);
            for slot in &session.slots {
                let mut slot = lock(slot);
                if slot.device != 0 {
                    (driver.cuMemFree_v2)(slot.device);
                    slot.device = 0;
                }
            }

            let mut popped = 0_usize;
            (driver.cuCtxPopCurrent_v2)(&raw mut popped);
        }
    }
}

impl Core {
    fn muxer(&self) -> Option<&ElementaryStreamMuxer> {
        self.muxer.get()
    }

    fn fail(&self, error: VideoSinkError) {
        lock(&self.error).get_or_insert(error);
        self.abort.cancel();
    }

    fn session_of(&self, frame_index: i64) -> usize {
        (frame_index / i64::from(self.settings.gop_frames) % self.sessions.len() as i64) as usize
    }

    /// Ends the muxing ffmpeg and removes what it wrote. Runs on the cancelling thread.
    fn abandon(&self) {
        let muxer = self.muxer();
        {
            // Either the file was finished before the cancel (it stays, Finish returns), or it is given up here
            // (Finish fails): never a finished file removed, never a removed file reported as finished.
            let mut end = lock(&self.end);
            if muxer.is_none() || end.finished {
                return;
            }

            end.abandoned = true;
        }

        if let Some(muxer) = muxer {
            muxer.kill(); // waits until the process is gone and the file is released
        }

        self.delete_output();
    }

    fn delete_output(&self) {
        // Dispose tries once more; what cannot be removed is left to the caller.
        let _ = std::fs::remove_file(&self.settings.output_path);
    }

    fn drain_loop(&self, session: &Session) {
        if let Err(error) = self.drain(session) {
            self.fail(error);
        }
    }

    fn drain(&self, session: &Session) -> Result<(), VideoSinkError> {
        let encoder = session.encoder();
        while let Ok(Some((number, frame))) = session.pending.take(None) {
            let t0 = ticks();
            let bitstream = lock(&session.slots[number]).bitstream;
            let (data, size) = {
                let mut block = lock(&session.lock_out);
                block.clear(nv_enc::struct_version(1, true));
                block.set_ptr(nv_enc::lock_output::OUTPUT_BITSTREAM, bitstream);
                check(&self.api, encoder, self.api.lock_bitstream(encoder, &mut block), "nvEncLockBitstream")?;
                let size = block.u32(nv_enc::lock_output::SIZE_IN_BYTES) as usize;

                // As ArrayPool<byte>.Shared rents: an array of the next power of two.
                let mut data: Vec<u8> = Vec::with_capacity(size.max(16).next_power_of_two());
                // SAFETY: the driver's locked bitstream: `size` bytes at the pointer it returned.
                data.extend_from_slice(unsafe { std::slice::from_raw_parts(block.ptr(nv_enc::lock_output::DATA_POINTER) as *const u8, size) });
                (data, size)
            };
            {
                let _api = lock(&session.api);
                check(&self.api, encoder, self.api.unlock_bitstream(encoder, bitstream), "nvEncUnlockBitstream")?;
                let mut slot = lock(&session.slots[number]);
                if slot.mapped != 0 {
                    check(&self.api, encoder, self.api.unmap_input_resource(encoder, slot.mapped), "nvEncUnmapInputResource")?;
                    slot.mapped = 0;
                }
            }

            self.lock_ticks.fetch_add(ticks() - t0, Ordering::SeqCst);
            if size == 0 {
                return Err(VideoSinkError::Sink(format!("NVENC returned an empty packet for frame {frame}.")));
            }

            let held = data.capacity() as i64;
            {
                // The array, not the packet, is what the memory holds (rounded up to a power of two).
                let mut queue = lock(&self.queue);
                queue.queued_bytes += held;
                queue.peak_queued_bytes = queue.peak_queued_bytes.max(queue.queued_bytes);
            }

            lock(&self.packets).insert(frame, (data, held));
            self.packet_ready.release();
            let _ = session.free.add(number, None);
        }

        Ok(())
    }

    fn writer_loop(&self) {
        let Some(muxer) = self.muxer() else {
            return;
        };
        let mut next = 0_i64;
        loop {
            if self.abort.is_cancellation_requested() {
                return; // cancelled or failed: nothing more goes into the file, whatever still waits
            }

            let packet = lock(&self.packets).remove(&next);
            if let Some((data, held)) = packet {
                let t0 = ticks();
                self.writing.store(true, Ordering::SeqCst);
                let written = muxer.write_access_unit(&data);
                self.writing.store(false, Ordering::SeqCst);
                drop(data);
                if let Err(error) = written {
                    self.fail(error);
                    return;
                }

                self.mux_ticks.fetch_add(ticks() - t0, Ordering::SeqCst);
                next += 1;
                {
                    let mut queue = lock(&self.queue);
                    queue.queued_bytes -= held;
                    queue.next_to_write = next;
                    self.queue_changed.notify_all();
                }

                continue;
            }

            let total = self.total_frames.load(Ordering::SeqCst);
            if total >= 0 && next >= total {
                return;
            }

            if self.packet_ready.wait(&self.abort).is_err() {
                return;
            }
        }
    }
}

pub(crate) struct NvencSink {
    core: Arc<Core>,
    drains: Vec<Option<JoinHandle<()>>>,
    writer: Option<JoinHandle<()>>,
    kill_on_cancel: CancelRegistration,
    open_notes: Vec<String>,
    notes: Vec<String>,
    order: Option<Vec<i64>>,
    pitch: i32,
    frame_bytes: i32,
    copy_threads: i32,
    device: i32,
    context_retained: bool,
    staging: usize,
    #[cfg(feature = "gpu")]
    external_frame: Option<CudaExternalFrame>,
    position: i64,
    submit_ticks: i64,
    wait_ticks: i64,
    upload_ticks: i64,
    encode_call_ticks: i64,
    back_pressure_ticks: i64,
    wall_start: Option<Instant>,
    disposed: bool,
}

impl NvencSink {
    pub(crate) fn new(settings: &VideoSinkSettings, cuda: bool, cancellation: &CancellationToken) -> Result<NvencSink, VideoSinkError> {
        let pitch = settings.width * 2;
        let frame_bytes = pitch.checked_mul(settings.height).and_then(|bytes| bytes.checked_mul(3)).expect("the frame size overflows 31 bits");
        let processors = std::thread::available_parallelism().map_or(1, |count| count.get() as i32);
        let copy_threads = (processors / 4).clamp(2, 8);
        let sessions = if settings.parallelism == 0 { 1 } else { settings.parallelism };
        let mut order = None;
        if sessions > 1 {
            let frames = settings.frame_count.ok_or_else(|| {
                VideoSinkError::Sink("More than one NVENC session needs the number of frames up front (VideoSinkSettings.FrameCount).".to_string())
            })?;
            if frames > 1 << 24 {
                return Err(VideoSinkError::Sink("More than one NVENC session is limited to 16.7 million frames.".to_string()));
            }

            order = Some(SubmissionOrder::interleaved_gops(frames, settings.gop_frames, sessions));
        }

        let api = Api::load()?;
        let driver = CudaDriver::get().map_err(|message| VideoSinkError::Sink(format!("The CUDA driver (nvcuda.dll) is not available: {message}")))?;
        let (mut device, mut context) = (-1_i32, 0_usize);
        // SAFETY: places for the device and the context; the three calls are the documented start of the driver API.
        unsafe {
            CudaDriver::check((driver.cuInit)(0), "cuInit")?;
            CudaDriver::check((driver.cuDeviceGet)(&raw mut device, settings.cuda_device_ordinal.unwrap_or(0)), "cuDeviceGet")?;
            CudaDriver::check((driver.cuDevicePrimaryCtxRetain)(&raw mut context, device), "cuDevicePrimaryCtxRetain")?;
        }

        let mut opening = Opening { settings, cuda, api: &api, driver, context, pitch, frame_bytes, planned_sessions: sessions, engines: 0, notes: Vec::new() };
        let mut opened: Vec<Session> = Vec::new();
        for index in 0..sessions {
            match opening.open_session(index) {
                Ok(session) => opened.push(session),
                Err(error) => {
                    for session in &opened {
                        destroy_session(&api, driver, context, session);
                    }

                    // SAFETY: the device whose primary context was retained above.
                    unsafe { (driver.cuDevicePrimaryCtxRelease_v2)(device) };
                    return Err(error);
                }
            }
        }

        let notes = std::mem::take(&mut opening.notes);
        let session_count = opened.len();
        let core = Arc::new(Core {
            settings: settings.clone(),
            cuda,
            cancellation: cancellation.clone(),
            abort: Abort::linked_to(cancellation),
            api,
            driver,
            context,
            sessions: opened,
            packets: Mutex::new(HashMap::new()),
            packet_ready: Semaphore::new(),
            queue: Mutex::new(Queue { queued_bytes: 0, peak_queued_bytes: 0, next_to_write: 0, last_submitted: vec![-1; session_count] }),
            queue_changed: Condvar::new(),
            queue_limit: i64::from(settings.max_queued_megabytes) << 20,
            muxer: OnceLock::new(),
            error: Mutex::new(None),
            total_frames: AtomicI64::new(-1),
            lock_ticks: AtomicI64::new(0),
            mux_ticks: AtomicI64::new(0),
            writing: AtomicBool::new(false),
            end: Mutex::new(End::default()),
            stall_limit: settings.writer_stall_timeout_seconds.map(Duration::from_secs_f64),
        });
        let mut sink = NvencSink {
            core,
            drains: (0..session_count).map(|_| None).collect(),
            writer: None,
            kill_on_cancel: CancelRegistration::none(),
            open_notes: Vec::new(),
            notes,
            order,
            pitch,
            frame_bytes,
            copy_threads,
            device,
            context_retained: true,
            staging: 0,
            #[cfg(feature = "gpu")]
            external_frame: None,
            position: 0,
            submit_ticks: 0,
            wait_ticks: 0,
            upload_ticks: 0,
            encode_call_ticks: 0,
            back_pressure_ticks: 0,
            wall_start: None,
            disposed: false,
        };

        // A failure from here on is cleaned up by dropping the sink (the C# `catch { Dispose(); throw; }`).
        sink.start()?;
        Ok(sink)
    }

    fn start(&mut self) -> Result<(), VideoSinkError> {
        let failing = Arc::downgrade(&self.core);
        let muxer = ElementaryStreamMuxer::new(
            &self.core.settings,
            Some(Box::new(move |error| {
                if let Some(core) = failing.upgrade() {
                    core.fail(error);
                }
            })),
        )?;
        let _ = self.core.muxer.set(muxer);
        let thread_failed = |error: std::io::Error| VideoSinkError::Sink(format!("A thread of the sink could not be started: {error}"));
        for number in 0..self.core.sessions.len() {
            let core = Arc::clone(&self.core);
            let drain = std::thread::Builder::new()
                .name(format!("nvenc drain {}", self.core.sessions[number].index))
                .spawn(move || core.drain_loop(&core.sessions[number]))
                .map_err(thread_failed)?;
            self.drains[number] = Some(drain);
        }

        let core = Arc::clone(&self.core);
        self.writer = Some(std::thread::Builder::new().name("nvenc sink writer".to_string()).spawn(move || core.writer_loop()).map_err(thread_failed)?);

        // A cancel ends the muxing ffmpeg at once, as the ffmpeg kinds end their encoders: the writer thread may
        // stand inside a write to it for as long as it likes, and Finish may be waiting for exactly that.
        let core = Arc::clone(&self.core);
        self.kill_on_cancel = CancelRegistration::register(&self.core.cancellation, move || core.abandon());
        Ok(())
    }

    /// The process that writes the MP4 (for tests).
    pub(crate) fn mux_process_id(&self) -> u32 {
        self.core.muxer().map_or(0, ElementaryStreamMuxer::process_id)
    }

    /// The executable that writes the MP4: the real ffmpeg when "ffmpeg" was a launcher (for tests).
    pub(crate) fn mux_program(&self) -> String {
        self.core.muxer().map_or(String::new(), |muxer| muxer.program().to_string())
    }

    /// Encoded video in memory that the writer has not written yet, bytes (for tests).
    pub(crate) fn queued_bytes(&self) -> i64 {
        lock(&self.core.queue).queued_bytes
    }

    /// [`Self::queued_bytes`] for another thread than the one that submits (for tests).
    pub(crate) fn queued_bytes_watch(&self) -> impl Fn() -> i64 + Send + 'static {
        let core = Arc::clone(&self.core);
        move || lock(&core.queue).queued_bytes
    }

    fn finished(&self) -> bool {
        lock(&self.core.end).finished
    }

    fn submit_device(
        &mut self, frame_index: i64, copy: impl FnOnce(&mut Self, u64) -> Result<(), VideoSinkError>,
    ) -> Result<(), VideoSinkError> {
        if !self.core.cuda {
            return Err(VideoSinkError::NotSupported("This sink was opened for system memory; it does not take CUDA frames.".into()));
        }
        let start = ticks();
        let (session, slot) = self.begin(frame_index)?;
        let t0 = ticks();
        let copied = CudaScope::new(self.core.driver, self.core.context).and_then(|_scope| {
            let destination = lock(&self.core.sessions[session].slots[slot]).device;
            copy(self, destination)
        });
        if let Err(error) = copied {
            // This slot has already left the free queue. A failed transfer must end the export.
            self.core.fail(error.clone());
            return Err(error);
        }
        self.upload_ticks += ticks() - t0;
        self.encode(session, slot, frame_index, self.pitch)?;
        self.submit_ticks += ticks() - start;
        Ok(())
    }

    /// Cancellation first: the muxing ffmpeg is ended when the token is cancelled, and what the writer then reports is not the news.
    fn throw_if_failed(&self) -> Result<(), VideoSinkError> {
        if self.core.cancellation.is_cancellation_requested() {
            return Err(VideoSinkError::Canceled);
        }

        if let Some(error) = lock(&self.core.error).as_ref() {
            return Err(VideoSinkError::Sink(format!("The sink failed: {}", error.message())));
        }

        if self.disposed {
            return Err(VideoSinkError::ObjectDisposed("Cannot access a disposed object. Object name: 'NvencSink'.".to_string()));
        }

        Ok(())
    }

    /// The writer took nothing since `waiting_since` for longer than the limit: ends it, fails the sink
    /// and returns the error. Called by the thread that waits for the writer.
    fn throw_if_the_writer_stalled(&self, waiting_since: i64) -> Result<(), VideoSinkError> {
        let (Some(limit), Some(muxer)) = (self.core.stall_limit, self.core.muxer()) else {
            return Ok(());
        };

        let since = waiting_since.max(muxer.last_progress());
        if elapsed_since(since) <= limit {
            return Ok(());
        }

        let (queued, next) = {
            let queue = lock(&self.core.queue);
            (queue.queued_bytes, queue.next_to_write)
        };
        let error = VideoSinkError::Sink(format!(
            "The muxing writer made no progress for {} s ({}; {} MiB wait in memory, picture {next} is the next to write). It was ended (VideoSinkSettings.WriterStallTimeoutSeconds).",
            format_double_custom(limit.as_secs_f64(), 1),
            if self.core.writing.load(Ordering::SeqCst) { "ffmpeg does not take the encoded video" } else { "no encoded picture reached it" },
            format_double_custom(queued as f64 / 1_048_576.0, 0)
        ));
        self.core.fail(error.clone());
        muxer.kill();
        self.throw_if_failed()?;
        Err(error)
    }

    /// Waits for a thread of the sink; a cancel, a failure and (when asked) a stalled writer end the wait.
    fn join(&self, thread: &JoinHandle<()>, watch_the_writer: bool) -> Result<(), VideoSinkError> {
        let since = ticks();
        while !join_within(thread, Duration::from_millis(20)) {
            self.throw_if_failed()?;
            if watch_the_writer {
                self.throw_if_the_writer_stalled(since)?;
            }
        }

        Ok(())
    }

    /// The session and the free slot for the frame that is due.
    fn begin(&mut self, frame_index: i64) -> Result<(usize, usize), VideoSinkError> {
        self.throw_if_failed()?;
        if self.finished() {
            return Err(VideoSinkError::InvalidOperation("The sink was finished.".to_string()));
        }

        let frame_count = self.core.settings.frame_count;
        let due = match (&self.order, frame_count) {
            (_, Some(count)) if self.position >= count => -1,
            (None, _) => self.position,
            (Some(order), _) => order[self.position as usize],
        };
        if frame_index != due {
            return Err(VideoSinkError::InvalidOperation(if due < 0 {
                format!("All {} frames were submitted already (VideoSinkSettings.FrameCount).", frame_count.unwrap_or(0))
            } else {
                format!("Frame {due} is due at position {} (VideoSink.FrameAtPosition), frame {frame_index} was submitted.", self.position)
            }));
        }

        if self.wall_start.is_none() {
            self.wall_start = Some(Instant::now());
        }

        let session = self.core.session_of(frame_index);
        self.wait_for_the_writer()?;
        let t0 = ticks();
        let slot = match self.core.sessions[session].free.take(Some(&self.core.abort)) {
            Ok(Some(slot)) => slot,
            _ => {
                self.throw_if_failed()?;
                return Err(VideoSinkError::Canceled);
            }
        };

        self.wait_ticks += ticks() - t0;
        Ok((session, slot))
    }

    /// Back-pressure from the muxing writer: holds the submitting thread while more encoded video than the limit
    /// waits in memory. It does not hold it when the picture the writer needs next has not been submitted yet (only
    /// possible with several sessions, where frames are submitted out of order): waiting could then never end.
    fn wait_for_the_writer(&mut self) -> Result<(), VideoSinkError> {
        let core = &self.core;
        if lock(&core.queue).queued_bytes <= core.queue_limit {
            return Ok(());
        }

        let t0 = ticks();
        let mut stalled = false;
        {
            let mut queue = lock(&core.queue);
            while queue.queued_bytes > core.queue_limit && queue.last_submitted[core.session_of(queue.next_to_write)] >= queue.next_to_write {
                if core.abort.is_cancellation_requested() {
                    break;
                }

                if let (Some(limit), Some(muxer)) = (core.stall_limit, core.muxer()) {
                    if elapsed_since(t0.max(muxer.last_progress())) > limit {
                        stalled = true;
                        break;
                    }
                }

                queue = core.queue_changed.wait_timeout(queue, Duration::from_millis(100)).unwrap_or_else(std::sync::PoisonError::into_inner).0;
            }
        }

        let waited = ticks() - t0;
        self.back_pressure_ticks += waited;
        self.throw_if_failed()?;
        if stalled {
            self.throw_if_the_writer_stalled(t0)?; // outside the lock: it ends ffmpeg, and the writer thread needs the lock to go on
        }

        Ok(())
    }

    fn encode(&mut self, session_number: usize, slot_number: usize, frame_index: i64, pitch: i32) -> Result<(), VideoSinkError> {
        use nv_enc::pic;

        let core = &self.core;
        let session = &core.sessions[session_number];
        let encoder = session.encoder();
        let t0 = ticks();
        {
            let mut api = lock(&session.api);
            let api = &mut *api;
            let mut slot = lock(&session.slots[slot_number]);
            let mut input = slot.input_buffer;
            let mut format = nv_enc::BUFFER_FORMAT_YUV444_TEN_BIT;
            if core.cuda {
                api.map.clear(nv_enc::struct_version(4, false));
                api.map.set_ptr(nv_enc::map::REGISTERED_RESOURCE, slot.registered);
                check(&core.api, encoder, core.api.map_input_resource(encoder, &mut api.map), "nvEncMapInputResource")?;
                slot.mapped = api.map.ptr(nv_enc::map::MAPPED_RESOURCE);
                input = slot.mapped;
                format = api.map.u32(nv_enc::map::MAPPED_BUFFER_FORMAT);
            }

            let settings = &core.settings;
            api.pic.clear(nv_enc::struct_version(6, true));
            api.pic.set_u32(pic::INPUT_WIDTH, settings.width as u32);
            api.pic.set_u32(pic::INPUT_HEIGHT, settings.height as u32);
            api.pic.set_u32(pic::INPUT_PITCH, pitch as u32);
            let flags = if frame_index % i64::from(settings.gop_frames) == 0 { nv_enc::PIC_FLAG_FORCE_IDR | nv_enc::PIC_FLAG_OUTPUT_SPS_PPS } else { 0 };
            api.pic.set_u32(pic::ENCODE_PIC_FLAGS, flags);
            api.pic.set_u32(pic::FRAME_INDEX, api.frames as u32);
            api.pic.set_u64(pic::INPUT_TIME_STAMP, frame_index as u64);
            api.pic.set_u64(pic::INPUT_DURATION, 1);
            api.pic.set_ptr(pic::INPUT_BUFFER, input);
            api.pic.set_ptr(pic::OUTPUT_BITSTREAM, slot.bitstream);
            api.pic.set_u32(pic::BUFFER_FORMAT, format);
            api.pic.set_u32(pic::PICTURE_STRUCT, nv_enc::PIC_STRUCT_FRAME);
            check(&core.api, encoder, core.api.encode_picture(encoder, &mut api.pic), "nvEncEncodePicture")?;
            api.frames += 1;
        }

        self.encode_call_ticks += ticks() - t0;
        lock(&core.queue).last_submitted[session_number] = frame_index;
        let _ = session.pending.add((slot_number, frame_index), None);
        self.position += 1;
        Ok(())
    }

    fn finish_core(&mut self) -> Result<VideoSinkResult, VideoSinkError> {
        self.throw_if_failed()?;
        if self.finished() {
            return Err(VideoSinkError::InvalidOperation("The sink was finished already.".to_string()));
        }

        if self.position == 0 {
            return Err(VideoSinkError::Sink("No frame was submitted.".to_string()));
        }

        let settings = &self.core.settings;
        if let Some(count) = settings.frame_count.filter(|&count| self.position != count) {
            return Err(VideoSinkError::Sink(format!("{} of {count} frames were submitted (VideoSinkSettings.FrameCount).", self.position)));
        }

        let t0 = Instant::now();
        for session in &self.core.sessions {
            session.pending.complete_adding();
        }

        // Every wait from here on ends within a moment of a cancel (the token's registration ends ffmpeg) and, when
        // the muxing writer takes nothing for the stall limit, with an error.
        for drain in self.drains.iter().flatten() {
            self.join(drain, false)?;
        }

        // The end-of-stream call after the last packet was taken: nothing is buffered without B-frames and lookahead.
        for session in &self.core.sessions {
            let mut api = lock(&session.api);
            api.pic.clear(nv_enc::struct_version(6, true));
            api.pic.set_u32(nv_enc::pic::ENCODE_PIC_FLAGS, nv_enc::PIC_FLAG_EOS);
            self.core.api.encode_picture(session.encoder(), &mut api.pic);
        }

        self.core.total_frames.store(self.position, Ordering::SeqCst);
        self.core.packet_ready.release();
        if let Some(writer) = &self.writer {
            self.join(writer, true)?;
        }

        self.throw_if_failed()?;
        let muxer = self.core.muxer().expect("an open sink has its muxer");
        if let Err(error) = muxer.finish(Some(&self.core.cancellation), self.core.stall_limit) {
            if matches!(error, VideoSinkError::Sink(_)) {
                if self.core.cancellation.is_cancellation_requested() {
                    return Err(VideoSinkError::Canceled);
                }

                self.core.fail(error.clone());
            }

            return Err(error);
        }

        {
            let mut end = lock(&self.core.end);
            if end.abandoned {
                return Err(VideoSinkError::Canceled); // the cancel came first: the file is gone
            }

            end.finished = true;
        }

        let wall_seconds = self.wall_start.map_or(0.0, |start| start.elapsed().as_secs_f64());
        let mut notes = self.open_notes.clone();
        notes.extend(self.notes.iter().cloned());
        if !equals_ordinal_ignore_case(muxer.program(), &settings.ffmpeg_path) {
            notes.push(format!("ffmpeg resolved to {}", muxer.program()));
        }

        let peak_queued_bytes = lock(&self.core.queue).peak_queued_bytes;
        notes.push(format!(
            "encoded video waiting for the muxing writer: peak {} MiB of at most {} MiB (+ the pictures inside the encoder)",
            format_double_custom(peak_queued_bytes as f64 / 1_048_576.0, 0),
            settings.max_queued_megabytes
        ));
        let per_frame = |tick_count: i64| format!("{:.1}", 1000.0 * seconds(tick_count) / self.position as f64);
        notes.push(format!(
            "per frame, ms: submit {} (wait for the muxing writer {}, wait for a free buffer {}, copy/upload {}, encode call {}); drain threads in lock+copy {}; mux pipe write {}",
            per_frame(self.submit_ticks),
            per_frame(self.back_pressure_ticks),
            per_frame(self.wait_ticks),
            per_frame(self.upload_ticks),
            per_frame(self.encode_call_ticks),
            per_frame(self.core.lock_ticks.load(Ordering::SeqCst)),
            per_frame(self.core.mux_ticks.load(Ordering::SeqCst))
        ));
        Ok(VideoSinkResult {
            frames: self.position,
            video_bytes: muxer.bytes(),
            seconds: wall_seconds,
            submit_seconds: seconds(self.submit_ticks),
            finish_seconds: t0.elapsed().as_secs_f64(),
            description: self.description(),
            commands: vec![muxer.command_line().to_string()],
            notes,
            peak_queued_bytes,
            back_pressure_seconds: seconds(self.back_pressure_ticks),
            substitution: None,
        })
    }
}

impl VideoSink for NvencSink {
    fn description(&self) -> String {
        let sessions = self.core.sessions.len();
        format!(
            "NVENC API in process, {sessions} session{}, input from {}, preset p{}",
            if sessions == 1 { "" } else { "s" },
            if self.core.cuda { "CUDA device memory" } else { "system memory" },
            self.core.settings.preset
        )
    }

    fn open_notes(&self) -> &[String] {
        &self.open_notes
    }

    fn add_open_notes(&mut self, notes: &[String]) {
        self.open_notes.extend_from_slice(notes);
    }

    fn accepts_cuda_frames(&self) -> bool {
        self.core.cuda
    }

    fn frame_at_position(&self, position: i64) -> i64 {
        match &self.order {
            None => position,
            Some(order) => order[position as usize],
        }
    }

    fn submit(&mut self, frame_index: i64, frame: &[u8], layout: FrameLayout) -> Result<(), VideoSinkError> {
        let start = ticks();
        let (width, height) = (self.core.settings.width, self.core.settings.height);
        let need = self.core.settings.bytes_per_frame(layout);
        if frame.len() != need {
            return Err(VideoSinkError::Argument(format!(
                "A {layout:?} frame of {width} x {height} has {need} bytes; {} were given. (Parameter 'frame')",
                frame.len()
            )));
        }

        let (session_number, slot_number) = self.begin(frame_index)?;
        let t0 = ticks();
        let mut pitch = self.pitch;
        let core = Arc::clone(&self.core);
        let session = &core.sessions[session_number];
        if core.cuda {
            let _scope = CudaScope::new(core.driver, core.context)?;
            let device = lock(&session.slots[slot_number]).device;
            if layout == FrameLayout::Planar16 {
                // SAFETY: `frame` has `frame_bytes` bytes (checked above); the slot's device buffer has as many.
                CudaDriver::check(unsafe { (core.driver.cuMemcpyHtoD_v2)(device, frame.as_ptr().cast(), self.frame_bytes as usize) }, "cuMemcpyHtoD")?;
            } else {
                if self.staging == 0 {
                    // SAFETY: a place for the address of the page-locked buffer.
                    CudaDriver::check(unsafe { (core.driver.cuMemAllocHost_v2)(&raw mut self.staging, self.frame_bytes as usize) }, "cuMemAllocHost")?;
                }

                // SAFETY: the staging buffer has `frame_bytes` = pitch x height x 3 bytes.
                unsafe {
                    FrameLayouts::to_planar16(frame, layout, width, height, self.staging as *mut u8, self.pitch, self.copy_threads)?;
                    CudaDriver::check((core.driver.cuMemcpyHtoD_v2)(device, self.staging as *const _, self.frame_bytes as usize), "cuMemcpyHtoD")?;
                }
            }
        } else {
            let encoder = session.encoder();
            let input_buffer = lock(&session.slots[slot_number]).input_buffer;
            let data = {
                let mut api = lock(&session.api);
                api.lock_in.clear(nv_enc::struct_version(1, false));
                api.lock_in.set_ptr(nv_enc::lock_input::INPUT_BUFFER, input_buffer);
                check(&core.api, encoder, core.api.lock_input_buffer(encoder, &mut api.lock_in), "nvEncLockInputBuffer")?;
                pitch = api.lock_in.u32(nv_enc::lock_input::PITCH) as i32;
                api.lock_in.ptr(nv_enc::lock_input::DATA_POINTER) as *mut u8
            };

            // SAFETY: the encoder's locked input buffer: three planes of `height` rows, `pitch` bytes apart.
            let copied = unsafe { FrameLayouts::to_planar16(frame, layout, width, height, data, pitch, self.copy_threads) };
            {
                let _api = lock(&session.api);
                core.api.unlock_input_buffer(encoder, input_buffer);
            }

            copied?;
        }

        self.upload_ticks += ticks() - t0;
        self.encode(session_number, slot_number, frame_index, pitch)?;
        self.submit_ticks += ticks() - start;
        Ok(())
    }

    fn submit_cuda_frame(&mut self, frame_index: i64, device_pointer: u64) -> Result<(), VideoSinkError> {
        self.submit_device(frame_index, |sink, destination| {
            // SAFETY: the caller supplies frame_bytes in the sink's primary CUDA context.
            CudaDriver::check(unsafe {
                (sink.core.driver.cuMemcpyDtoD_v2)(destination, device_pointer, sink.frame_bytes as usize)
            }, "cuMemcpyDtoD")
        })
    }

    #[cfg(feature = "gpu")]
    fn prepare_vulkan_surface(&mut self, surface: &doublefish_gpu::CudaInteropDescriptor) -> Result<(), VideoSinkError> {
        self.throw_if_failed()?;
        if !self.core.cuda {
            return Err(VideoSinkError::NotSupported("The NVENC system-memory sink does not import Vulkan frames.".into()));
        }
        if self.finished() || self.external_frame.is_some() {
            return Err(VideoSinkError::InvalidOperation("Cannot prepare another Vulkan surface on this encoder.".into()));
        }
        self.external_frame = Some(CudaExternalFrame::import(self.core.driver, self.core.context, self.device, self.frame_bytes as usize, surface)?);
        Ok(())
    }

    #[cfg(feature = "gpu")]
    fn submit_vulkan_frame(&mut self, frame_index: i64, ready_value: u64) -> Result<(), VideoSinkError> {
        self.submit_device(frame_index, |sink, destination| {
            let input = sink.external_frame.as_mut()
                .ok_or_else(|| VideoSinkError::InvalidOperation("Vulkan frame submission requires an imported surface.".into()))?;
            input.copy_to(destination, ready_value)
        })
    }

    fn finish(&mut self) -> Result<VideoSinkResult, VideoSinkError> {
        self.finish_core()
    }

    fn dispose(&mut self) {
        if self.disposed {
            return;
        }

        self.disposed = true;
        self.kill_on_cancel.dispose(); // waits for a cancel that is ending ffmpeg right now
        let finished = self.finished();
        if !finished {
            self.core.abort.cancel();
        }

        for (session, drain) in self.core.sessions.iter().zip(self.drains.iter_mut()) {
            session.pending.complete_adding();
            if let Some(drain) = drain.take() {
                let _ = drain.join();
            }
        }

        // ffmpeg first (killed when it was not finished): the writer thread may stand inside a write to an ffmpeg
        // that does not read, and only the end of that process lets it go.
        if let Some(muxer) = self.core.muxer() {
            muxer.dispose();
        }

        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }

        if !finished && self.core.muxer().is_some() {
            self.core.delete_output(); // what an unfinished run wrote is not a file anyone can use
        }

        // Drain and release the CUDA import before its destination slots and primary context.
        #[cfg(feature = "gpu")]
        drop(self.external_frame.take());
        let core = &self.core;
        for session in &core.sessions {
            destroy_session(&core.api, core.driver, core.context, session);
        }

        if self.staging != 0 && core.context != 0 {
            // SAFETY: the retained context and the buffer allocated in it, freed once.
            unsafe {
                (core.driver.cuCtxPushCurrent_v2)(core.context);
                (core.driver.cuMemFreeHost)(self.staging);
                let mut popped = 0_usize;
                (core.driver.cuCtxPopCurrent_v2)(&raw mut popped);
            }

            self.staging = 0;
        }

        if self.context_retained {
            // SAFETY: the device whose primary context was retained in `new`.
            unsafe { (core.driver.cuDevicePrimaryCtxRelease_v2)(self.device) };
            self.context_retained = false;
        }

        lock(&core.packets).clear();
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for NvencSink {
    fn drop(&mut self) {
        self.dispose();
    }
}

/// Questions about the encoder hardware that do not need an export.
pub(crate) struct NvencProbe;

impl NvencProbe {
    /// Opens encoder sessions (1920 x 1080 HEVC, nothing encoded) until the driver refuses, up to `limit`;
    /// returns how many were open at once and why the next one failed. All are closed again.
    pub(crate) fn count_concurrent_sessions(limit: i32) -> (i32, String) {
        static NUMBER: AtomicUsize = AtomicUsize::new(0);
        let mut sinks: Vec<NvencSink> = Vec::new();
        let mut stopped = format!("stopped at the limit of {limit} asked for");
        for _ in 0..limit {
            // Stands in for a GUID: unique within and across runs.
            let unique = format!("{:08x}{:08x}{:04x}", std::process::id(), ticks() as u32, NUMBER.fetch_add(1, Ordering::SeqCst));
            let settings = VideoSinkSettings {
                width: 1920,
                height: 1080,
                frame_rate_numerator: 30,
                frame_rate_denominator: 1,
                buffers_per_session: 1,
                kind: VideoSinkKind::NvencCuda,
                output_path: std::env::temp_dir().join(format!("nvenc-probe-{unique}.mp4")).to_string_lossy().into_owned(),
                ..VideoSinkSettings::default()
            };
            match NvencSink::new(&settings, true, &CancellationToken::none()) {
                Ok(sink) => sinks.push(sink),
                Err(VideoSinkError::Sink(message)) => {
                    stopped = message;
                    break;
                }
                Err(other) => {
                    stopped = other.to_string();
                    break;
                }
            }
        }

        (sinks.len() as i32, stopped)
    }
}
