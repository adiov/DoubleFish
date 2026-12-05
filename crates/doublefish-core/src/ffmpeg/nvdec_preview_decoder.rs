//! Port of src/DoubleFish.Core/FFmpeg/NvdecPreviewDecoder.cs.
//!
//! Decodes progressive 10-bit HEVC and projects the mapped device surface before downloading
//! RGB24. Windows with an NVIDIA card only; on other systems [`NvdecPreviewDecoder::try_create`]
//! answers "not available" (`None`), which is what the C# answers on a machine without NVDEC.
//!
//! **How the C# callbacks map to this file.** The C# hands the parser three delegates bound to the
//! decoder and gives the decoder a delegate (`getOutputBuffer`) bound to its owner. Here the
//! parser gets three functions and, as its user data, the address of the decoder's state; the
//! owner's part is a [`DisplayTarget`] that the decoder owns and lends back between submissions
//! ([`NvdecPreviewDecoder::target_mut`]). The parser calls the functions on the thread that
//! submits a packet, before the submission returns, as in the C#.

use super::Result;

/// `Func<long, byte[]?> getOutputBuffer`: where the picture with this time stamp goes; `None`
/// when it is not wanted. The buffer must hold at least three bytes per output pixel.
pub(crate) trait DisplayTarget {
    fn get_output_buffer(&mut self, timestamp: i64) -> Result<Option<&mut [u8]>>;
}

#[cfg(windows)]
pub(crate) use device::NvdecPreviewDecoder;
#[cfg(not(windows))]
pub(crate) use unavailable::NvdecPreviewDecoder;

#[cfg(windows)]
mod device {
    use std::ffi::{c_void, CStr};
    use std::sync::Arc;

    use super::super::nvdec_cuda_program::{CudaProgram, PREVIEW_RGB24};
    use super::super::nvdec_native::{self as native, Cuvid};
    use super::super::{throw_if_cancellation_requested, Error, Result};
    use super::DisplayTarget;
    use crate::color::r5c_mp4_view_assist::R5CMp4ViewAssist;
    use crate::remap::Rgb24PreviewSample;
    use crate::CancellationToken;

    /// `new IOException(message)`.
    fn io_error(message: impl Into<String>) -> Error {
        Error::Io(std::io::Error::other(message.into()))
    }

    /// `Check(status, operation)`.
    fn check(status: i32, operation: &str) -> Result<()> {
        if status != 0 {
            return Err(io_error(format!("NVDEC could not {operation} (status {status}).")));
        }

        Ok(())
    }

    /// `DisplayBuffers`: the device tables of the display assist; all zero without one.
    #[derive(Clone, Copy, Default)]
    struct DisplayBuffers {
        decode: u64,
        tone: u64,
        gamut: u64,
        last: i32,
    }

    impl DisplayBuffers {
        /// `DisplayBuffers.TryCreate`.
        fn try_create(cuda: &mut CudaProgram, assist: Option<&R5CMp4ViewAssist>) -> Option<DisplayBuffers> {
            let Some(assist) = assist else {
                return Some(DisplayBuffers::default());
            };

            let (decode, tone, gamut) = assist.get_device_preview_response();
            let decode_bytes = (decode.len() as i32).wrapping_mul(size_of::<f32>() as i32);
            let gamut_bytes = (gamut.len() as i32).wrapping_mul(size_of::<f32>() as i32);
            let device_decode = cuda.try_allocate(decode_bytes).filter(|&device| cuda.try_upload(device, decode))?;
            let device_tone = cuda.try_allocate(tone.len() as i32).filter(|&device| cuda.try_upload(device, &tone))?;
            let device_gamut = cuda.try_allocate(gamut_bytes).filter(|&device| cuda.try_upload(device, &gamut))?;
            Some(DisplayBuffers { decode: device_decode, tone: device_tone, gamut: device_gamut, last: tone.len() as i32 - 1 })
        }
    }

    /// The program and what its kernel needs (the C# fields `cuda`, `project`, `deviceMap`, ...).
    struct Projector {
        cuda: CudaProgram,
        project: usize,
        device_map: u64,
        device_output: u64,
        display_buffers: DisplayBuffers,
        output_pixels: i32,
        width: i32,
        height: i32,
        full_range: i32,
        bt2020: i32,
    }

    impl Projector {
        /// `Project(surface, pitch, destination)`.
        fn project(&self, mut surface: u64, mut pitch: i32, destination: &mut [u8]) -> Result<()> {
            let failed = || io_error("Could not project the decoded HEVC picture on the GPU.");
            // The C# downloads into an array of the owner's size without a check; a shorter one
            // must not be written past its end.
            let output_bytes = self.output_pixels as usize * 3;
            if destination.len() < output_bytes {
                return Err(failed());
            }

            let (mut map, mut output) = (self.device_map, self.device_output);
            let (mut source_width, mut source_height, mut length) = (self.width, self.height, self.output_pixels);
            let (mut full, mut matrix) = (self.full_range, self.bt2020);
            let buffers = self.display_buffers;
            let (mut decode, mut tone, mut gamut, mut last) = (buffers.decode, buffers.tone, buffers.gamut, buffers.last);
            let mut kernel_arguments: [*mut c_void; 13] = [
                (&raw mut surface).cast(),
                (&raw mut map).cast(),
                (&raw mut output).cast(),
                (&raw mut pitch).cast(),
                (&raw mut source_width).cast(),
                (&raw mut source_height).cast(),
                (&raw mut length).cast(),
                (&raw mut full).cast(),
                (&raw mut matrix).cast(),
                (&raw mut decode).cast(),
                (&raw mut tone).cast(),
                (&raw mut gamut).cast(),
                (&raw mut last).cast(),
            ];
            // `new nint[displayBuffers.Tone == 0 ? 9 : 13]`.
            let count = if buffers.tone == 0 { 9 } else { 13 };
            // SAFETY: the arguments are those of project422 / project420 (nine) or of
            // projectAssisted422 (thirteen), in the order of PreviewRgb24.cu; the surface is mapped
            // by the caller, and the map and the output were allocated for `output_pixels` entries.
            let launched = unsafe { self.cuda.try_launch(self.project, self.output_pixels, &mut kernel_arguments[..count]) };
            if !launched || !self.cuda.try_download(&mut destination[..output_bytes], self.device_output) {
                return Err(failed());
            }

            Ok(())
        }
    }

    /// What the three parser functions work on; the parser holds its address as user data.
    struct State<T> {
        projector: Projector,
        cuvid: &'static Cuvid,
        chroma_format: i32,
        surface_format: i32,
        cancellation_token: CancellationToken,
        target: T,
        parser: usize,
        decoder: usize,
        /// `callbackFailure`.
        callback_failure: Option<Error>,
    }

    /// Decodes progressive 10-bit HEVC and projects the mapped device surface before downloading
    /// RGB24. Dropping it is `Dispose`.
    pub(crate) struct NvdecPreviewDecoder<T: DisplayTarget> {
        /// From `Box::into_raw`, freed in `drop`. A plain address, because the parser functions
        /// reach the state through the same address while a submission is under way.
        state: *mut State<T>,
    }

    // SAFETY: the state is owned by this value alone. The CUDA context is made current for each
    // operation on whatever thread runs it, and the parser and the decoder of nvcuvid.dll are not
    // tied to a thread (the C# calls them from thread-pool threads).
    unsafe impl<T: DisplayTarget + Send> Send for NvdecPreviewDecoder<T> {}

    impl<T: DisplayTarget> NvdecPreviewDecoder<T> {
        /// `TryCreate`: `Ok(None)` when the machine cannot decode this picture on the device. An
        /// error is the cancellation, an overflow of the map's size, or what `get_map` failed with.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_create(
            width: i32,
            height: i32,
            full_range: bool,
            bt2020: bool,
            chroma420: bool,
            view_assist: Option<&R5CMp4ViewAssist>,
            get_map: impl FnOnce() -> Result<Arc<Vec<Rgb24PreviewSample>>>,
            target: T,
            cancellation_token: &CancellationToken,
        ) -> Result<Option<NvdecPreviewDecoder<T>>> {
            throw_if_cancellation_requested(cancellation_token)?;
            let Some(mut cuda) = CudaProgram::try_load(PREVIEW_RGB24) else {
                return Ok(None);
            };

            // Leaving early drops `cuda` (and later the decoder), as the C# `finally` disposes.
            let scope = cuda.activate();
            let chroma_format = if chroma420 { native::CHROMA_420 } else { native::CHROMA_422 };
            let surface_format = if chroma420 { native::P016 } else { native::P216 };
            let kernel: &CStr = if view_assist.is_some() {
                c"projectAssisted422"
            } else if chroma420 {
                c"project420"
            } else {
                c"project422"
            };
            // A missing library or entry point is the C#'s caught `DllNotFoundException` /
            // `EntryPointNotFoundException`.
            let Ok(cuvid) = Cuvid::get() else {
                return Ok(None);
            };
            if !scope.active() || !supports_picture(cuvid, width, height, chroma_format, surface_format) {
                return Ok(None);
            }

            let Some(project) = cuda.try_kernel(kernel) else {
                return Ok(None);
            };
            let Some(display_buffers) = DisplayBuffers::try_create(&mut cuda, view_assist) else {
                return Ok(None);
            };

            let samples = get_map()?;
            let samples = samples.as_slice();
            let sample_count = i32::try_from(samples.len()).map_err(|_| Error::Overflow)?;
            let map_bytes = sample_count.checked_mul(size_of::<Rgb24PreviewSample>() as i32).ok_or(Error::Overflow)?;
            let Some(device_map) = cuda.try_allocate(map_bytes).filter(|&device| cuda.try_upload(device, samples)) else {
                return Ok(None);
            };
            let Some(device_output) = cuda.try_allocate(sample_count.checked_mul(3).ok_or(Error::Overflow)?) else {
                return Ok(None);
            };

            let state = Box::into_raw(Box::new(State {
                projector: Projector {
                    cuda,
                    project,
                    device_map,
                    device_output,
                    display_buffers,
                    output_pixels: sample_count,
                    width,
                    height,
                    full_range: i32::from(full_range),
                    bt2020: i32::from(bt2020),
                },
                cuvid,
                chroma_format,
                surface_format,
                cancellation_token: cancellation_token.clone(),
                target,
                parser: 0,
                decoder: 0,
                callback_failure: None,
            }));
            // Dropping `result` before `scope` destroys what was made, with the context current
            // a second time, as the nested scope of the C# `Dispose`.
            let result = NvdecPreviewDecoder { state };
            let mut parameters = native::ParserParameters {
                codec: native::HEVC,
                num_decode_surfaces: 1,
                max_display_delay: 2,
                user_data: state.cast(),
                sequence_callback: Some(sequence::<T>),
                decode_callback: Some(decode::<T>),
                display_callback: Some(display::<T>),
                ..Default::default()
            };
            let mut parser = 0_usize;
            // SAFETY: a place for the parser and its filled parameters; the state outlives the parser.
            if unsafe { (cuvid.cuvidCreateVideoParser)(&raw mut parser, &raw mut parameters) } != 0 {
                return Ok(None);
            }

            // SAFETY: no parser function runs outside a submission.
            unsafe { (*state).parser = parser };
            drop(scope);
            Ok(Some(result))
        }

        /// The owner's part, between submissions.
        pub(crate) fn target_mut(&mut self) -> &mut T {
            // SAFETY: the state lives as long as `self`, and no parser function runs outside
            // `parse`, which borrows `self` mutably too.
            unsafe { &mut (*self.state).target }
        }

        /// `Submit(payload, frame)`: one access unit with its presentation ordinal.
        pub(crate) fn submit(&mut self, payload: &[u8], frame: i64) -> Result<()> {
            let mut packet = native::Packet {
                flags: native::HAS_TIMESTAMP | native::END_OF_PICTURE,
                length: payload.len() as u32,
                payload: payload.as_ptr(),
                timestamp: frame,
            };
            self.parse(&mut packet)
        }

        /// `Flush()`: the end of the stream; the parser shows the pictures it still holds.
        pub(crate) fn flush(&mut self) -> Result<()> {
            let mut packet = native::Packet { flags: native::END_OF_STREAM, ..Default::default() };
            self.parse(&mut packet)
        }

        fn parse(&mut self, packet: &mut native::Packet) -> Result<()> {
            let state = self.state;
            // SAFETY: the state lives as long as `self`. No reference into it is held across the
            // call of the parser, whose functions reach it through the same address.
            unsafe {
                throw_if_cancellation_requested(&(*state).cancellation_token)?;
                let scope = (*state).projector.cuda.activate();
                if !scope.active() {
                    return Err(io_error("Could not activate the CUDA video decoder context."));
                }

                let (cuvid, parser) = ((*state).cuvid, (*state).parser);
                let status = (cuvid.cuvidParseVideoData)(parser, packet);
                // The C# keeps the failure and throws it again on every later submission; its
                // callers dispose the decoder after the first, so it is handed over once here.
                if let Some(failure) = (*state).callback_failure.take() {
                    return Err(failure);
                }

                check(status, "parse a video packet")
            }
        }
    }

    impl<T: DisplayTarget> Drop for NvdecPreviewDecoder<T> {
        fn drop(&mut self) {
            // SAFETY: the address `Box::into_raw` gave in `try_create`, released once; the parser
            // and the decoder are destroyed once, with the context current.
            unsafe {
                let mut state = Box::from_raw(self.state);
                {
                    let scope = state.projector.cuda.activate();
                    if scope.active() {
                        if state.parser != 0 {
                            (state.cuvid.cuvidDestroyVideoParser)(state.parser);
                        }

                        if state.decoder != 0 {
                            (state.cuvid.cuvidDestroyDecoder)(state.decoder);
                        }
                    }
                }

                state.parser = 0;
                state.decoder = 0;
                // Dropping the state disposes the program: its buffers, its module and its context.
            }
        }
    }

    /// `SupportsPicture`.
    fn supports_picture(cuvid: &Cuvid, width: i32, height: i32, chroma_format: i32, surface_format: i32) -> bool {
        let mut caps = native::DecoderCapabilities {
            codec: native::HEVC,
            chroma_format,
            bit_depth_minus_eight: native::TEN_BIT_MINUS_EIGHT as u32,
            ..Default::default()
        };
        // SAFETY: a filled capabilities structure; the caller holds the context scope.
        let status = unsafe { (cuvid.cuvidGetDecoderCaps)(&raw mut caps) };
        status == 0
            && caps.supported != 0
            && (i32::from(caps.output_format_mask) & (1 << surface_format)) != 0
            && i64::from(width) >= i64::from(caps.min_width)
            && i64::from(width) <= i64::from(caps.max_width)
            && i64::from(height) >= i64::from(caps.min_height)
            && i64::from(height) <= i64::from(caps.max_height)
            && ((i64::from(width) + 15) / 16) * ((i64::from(height) + 15) / 16) <= i64::from(caps.max_macroblocks)
    }

    /// Runs the body of a parser function and keeps its failure for `parse` (the `try` / `catch`
    /// of the C# callbacks): the result, or 0 after a failure.
    ///
    /// # Safety
    /// `user_data` must be the address of the live state of a decoder of this `T`.
    unsafe fn run<T: DisplayTarget>(user_data: *mut c_void, body: impl FnOnce(&mut State<T>) -> Result<i32>) -> i32 {
        // SAFETY: the caller's promise; `parse` holds no reference into the state during the call.
        let state = unsafe { &mut *user_data.cast::<State<T>>() };
        match body(state) {
            Ok(result) => result,
            Err(error) => {
                state.callback_failure = Some(error);
                0
            }
        }
    }

    /// `Sequence`: a sequence header; makes the decoder for the first one.
    unsafe extern "system" fn sequence<T: DisplayTarget>(user_data: *mut c_void, payload: *mut c_void) -> i32 {
        // SAFETY: the parser passes the user data it was made with and its video format.
        unsafe {
            run::<T>(user_data, |state| {
                let video = payload.cast::<native::VideoFormat>().read_unaligned();
                let (width, height) = (state.projector.width, state.projector.height);
                if video.codec != native::HEVC
                    || video.progressive != 1
                    || video.chroma_format != state.chroma_format
                    || i32::from(video.luma_bit_depth_minus_eight) != native::TEN_BIT_MINUS_EIGHT
                    || i32::from(video.chroma_bit_depth_minus_eight) != native::TEN_BIT_MINUS_EIGHT
                    || video.min_decode_surfaces == 0
                    || video.min_decode_surfaces > 24
                    || i64::from(video.coded_width) != i64::from(width)
                    || i64::from(video.coded_height) != i64::from(height)
                    || video.display_left != 0
                    || video.display_top != 0
                    || video.display_right != width
                    || video.display_bottom != height
                {
                    return Err(io_error("The HEVC sequence does not match the calibrated preview format."));
                }

                if state.decoder != 0 {
                    return Ok(1);
                }

                let mut parameters = native::DecoderParameters {
                    coded_width: width as u32,
                    coded_height: height as u32,
                    num_decode_surfaces: u32::from(video.min_decode_surfaces),
                    codec: native::HEVC,
                    chroma_format: state.chroma_format,
                    bit_depth_minus_eight: native::TEN_BIT_MINUS_EIGHT as u32,
                    display_right: width as i16,
                    display_bottom: height as i16,
                    output_format: state.surface_format,
                    target_width: width as u32,
                    target_height: height as u32,
                    num_output_surfaces: 2,
                    ..Default::default()
                };
                check((state.cuvid.cuvidCreateDecoder)(&raw mut state.decoder, &raw mut parameters), "create a HEVC decoder")?;
                Ok(i32::from(video.min_decode_surfaces))
            })
        }
    }

    /// `Decode`: one compressed picture, ready for the decoder.
    unsafe extern "system" fn decode<T: DisplayTarget>(user_data: *mut c_void, payload: *mut c_void) -> i32 {
        // SAFETY: the parser passes the user data it was made with and its picture parameters.
        unsafe {
            run::<T>(user_data, |state| {
                throw_if_cancellation_requested(&state.cancellation_token)?;
                check((state.cuvid.cuvidDecodePicture)(state.decoder, payload), "submit a compressed picture")?;
                Ok(1)
            })
        }
    }

    /// `Display`: one decoded picture, in display order.
    unsafe extern "system" fn display<T: DisplayTarget>(user_data: *mut c_void, payload: *mut c_void) -> i32 {
        // SAFETY: the parser passes the user data it was made with and its display information.
        unsafe {
            run::<T>(user_data, |state| {
                throw_if_cancellation_requested(&state.cancellation_token)?;
                let display = payload.cast::<native::DisplayInfo>().read_unaligned();
                if display.progressive != 1 || display.repeat_first_field != 0 {
                    return Err(io_error("The decoder reported an unexpected field order or repeated picture."));
                }

                let Some(destination) = state.target.get_output_buffer(display.timestamp)? else {
                    return Ok(1);
                };

                let mut parameters =
                    native::ProcessParameters { progressive: 1, top_field_first: display.top_field_first, ..Default::default() };
                let (mut surface, mut pitch) = (0_u64, 0_u32);
                check(
                    (state.cuvid.cuvidMapVideoFrame64)(state.decoder, display.index, &raw mut surface, &raw mut pitch, &raw mut parameters),
                    "map a decoded picture",
                )?;
                let projected = (|| {
                    let mut status = native::DecodeStatus::default();
                    check((state.cuvid.cuvidGetDecodeStatus)(state.decoder, display.index, &raw mut status), "check the decoded picture")?;
                    // `pitch < sizeof(ushort) * width`.
                    if status.status != native::DECODE_SUCCESS || i64::from(pitch) < 2 * i64::from(state.projector.width) {
                        return Err(io_error("The decoder returned a damaged or incomplete picture."));
                    }

                    state.projector.project(surface, pitch as i32, destination)
                })();
                // The C# `finally`: a failure of the release replaces the failure of the body.
                check((state.cuvid.cuvidUnmapVideoFrame64)(state.decoder, surface), "release the decoded picture")?;
                projected?;
                Ok(1)
            })
        }
    }
}

#[cfg(not(windows))]
mod unavailable {
    use std::sync::Arc;

    use super::super::{throw_if_cancellation_requested, Result};
    use super::DisplayTarget;
    use crate::color::r5c_mp4_view_assist::R5CMp4ViewAssist;
    use crate::remap::Rgb24PreviewSample;
    use crate::CancellationToken;

    /// The decoder of a system without NVDEC: no value of it can exist.
    pub(crate) struct NvdecPreviewDecoder<T: DisplayTarget> {
        target: T,
        never: std::convert::Infallible,
    }

    impl<T: DisplayTarget> NvdecPreviewDecoder<T> {
        /// `TryCreate`: `Ok(None)`, as the C# answers where the CUDA driver cannot be used
        /// (`CudaProgram.TryLoad` is null outside 64-bit Windows).
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_create(
            _width: i32,
            _height: i32,
            _full_range: bool,
            _bt2020: bool,
            _chroma420: bool,
            _view_assist: Option<&R5CMp4ViewAssist>,
            _get_map: impl FnOnce() -> Result<Arc<Vec<Rgb24PreviewSample>>>,
            _target: T,
            cancellation_token: &CancellationToken,
        ) -> Result<Option<NvdecPreviewDecoder<T>>> {
            throw_if_cancellation_requested(cancellation_token)?;
            Ok(None)
        }

        pub(crate) fn target_mut(&mut self) -> &mut T {
            &mut self.target
        }

        pub(crate) fn submit(&mut self, _payload: &[u8], _frame: i64) -> Result<()> {
            match self.never {}
        }

        pub(crate) fn flush(&mut self) -> Result<()> {
            match self.never {}
        }
    }
}
