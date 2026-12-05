//! Port of `src/DoubleFish.Core/Sink`: the encoder sinks that take finished Y'CbCr 4:4:4 10-bit frames and
//! write an MP4 or MOV.
//!
//! | File | Origin |
//! | --- | --- |
//! | `video_sink.rs` | `Sink/VideoSink.cs`: kinds, settings, result, error, the `VideoSink` base class, `SubmissionOrder` |
//! | `ffmpeg_locator.rs` | `Sink/VideoSink.cs`: `FFmpegLocator` |
//! | `process_job.rs` | `Sink/VideoSink.cs`: `ProcessJob` (a Windows job object; a process group elsewhere) |
//! | `ffmpeg_child.rs` | `Sink/VideoSink.cs`: `FFmpegChild` |
//! | `elementary_stream_muxer.rs` | `Sink/VideoSink.cs`: `ElementaryStreamMuxer`, `HevcAccessUnitSplitter` |
//! | `frame_layouts.rs` | `Sink/VideoSink.cs`: `FrameLayouts` |
//! | `ffmpeg_sinks.rs` | `modules/DoubleFish.RawPipeline/.../Sink/FFmpegSinks.cs`: the two ffmpeg kinds, which Core's copy of the sink left out |
//! | `nvenc_native.rs`, `nvenc_sink.rs` | `Sink/NvencNative.cs`, `Sink/NvencSink.cs` (Windows only) |
//! | `cuda_external_frame.rs` | Windows Vulkan-to-CUDA frame transport for NVENC |
//! | `video_toolbox.rs` | no C# origin: the macOS encoders, through ffmpeg |
//! | `threading.rs` | no C# origin: the pieces of `System.Threading` the sinks lean on |
//!
//! See `README.md` in this folder for what differs from the C# and for the macOS notes.

mod elementary_stream_muxer;
#[cfg(all(windows, feature = "gpu"))]
mod cuda_external_frame;
mod ffmpeg_child;
mod ffmpeg_locator;
mod ffmpeg_sinks;
mod frame_layouts;
#[cfg(windows)]
mod nvenc_native;
#[cfg(windows)]
mod nvenc_sink;
mod process_job;
mod threading;
mod video_sink;
// `pub(crate)`: the command builders of the `ffmpeg` module take the VideoToolbox names from it.
pub(crate) mod video_toolbox;

// The caller of the sink is `ffmpeg::precise_nvenc_export` (the precise export of a Cinema RAW Light clip). It
// uses `open`, the trait, the settings and the error; the rest of these are used by tests only.
#[allow(unused_imports)]
pub(crate) use elementary_stream_muxer::{ElementaryStreamMuxer, HevcAccessUnitSplitter};
#[allow(unused_imports)]
pub(crate) use ffmpeg_child::FFmpegChild;
#[allow(unused_imports)]
pub(crate) use ffmpeg_locator::FFmpegLocator;
#[allow(unused_imports)]
pub(crate) use ffmpeg_sinks::{FFmpegChunkedSink, FFmpegPipeSink};
#[allow(unused_imports)]
pub(crate) use frame_layouts::FrameLayouts;
#[cfg(windows)]
#[allow(unused_imports)]
pub(crate) use nvenc_sink::{NvencProbe, NvencSink};
#[allow(unused_imports)]
pub(crate) use process_job::ProcessJob;
#[allow(unused_imports)]
pub(crate) use video_sink::{
    open, FormatSubstitution, FrameLayout, SubmissionOrder, VideoSink, VideoSinkError, VideoSinkKind, VideoSinkResult,
    VideoSinkSettings,
};
#[allow(unused_imports)]
pub(crate) use video_toolbox::VideoToolboxCodec;

#[cfg(test)]
pub(crate) mod tests;
