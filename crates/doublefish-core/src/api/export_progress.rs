//! Port of src/DoubleFish.Core/Api/ExportProgress.cs.

use crate::TimeSpan;

/// The phases of an export, in the order they happen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ExportStage {
    /// FFmpeg is decoding, remapping and encoding frames. Almost all of the time is spent here.
    #[default]
    Encoding = 0,

    /// The encoded file is being marked as VR180. Short; skipped when `EncoderOptions::inject_vr180_metadata` is false.
    WritingMetadata = 1,

    /// The output file is complete. Reported exactly once, as the last progress value of a successful export.
    Done = 2,
}

/// A progress report from the exporter. Reports arrive a few times per second, one at a time and
/// in order, but not always from the same thread. The report with [`ExportStage::Done`] is the
/// last one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExportProgress {
    /// Which phase the export is in.
    pub stage: ExportStage,

    /// Completed share of the whole job, from 0.0 to 1.0. Never decreases during one export, and
    /// is exactly 1.0 when `stage` is [`ExportStage::Done`].
    pub fraction: f64,

    /// Number of video frames encoded so far.
    pub frames_done: i64,

    /// Number of frames the job is expected to produce, estimated from the (trimmed) length and frame rate. Zero when unknown.
    pub total_frames: i64,

    /// Current encoding speed in frames per second, as measured by FFmpeg. Zero until the first measurement.
    pub fps: f64,

    /// Wall-clock time since the export started.
    pub elapsed: TimeSpan,

    /// Estimated wall-clock time still needed, or `None` while there is too little data to estimate.
    pub eta: Option<TimeSpan>,
}

/// What the exporter returns after a successful export.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExportResult {
    /// Full path of the finished file.
    pub output_path: String,

    /// Number of video frames in the output.
    pub frames_written: i64,

    /// Wall-clock time the whole export took.
    pub elapsed: TimeSpan,

    /// Size of the finished file.
    pub file_size_bytes: i64,

    /// True when the file was marked with spherical metadata for its output layout.
    pub vr180_metadata_written: bool,

    /// Not in the C#. Which encoder wrote the pictures.
    pub encoder_road: EncoderRoad,

    /// Not in the C#. What the encoder sink says it was, for example "NVENC API in process, 1 session, input from CUDA device memory, preset p7, ...";
    /// empty when [`Self::encoder_road`] is [`EncoderRoad::FFmpeg`].
    pub encoder_description: String,

    /// Not in the C#. What the encoder sink has to say about the file: why a faster way was passed over,
    /// and, on macOS, that the file holds 4:2:2 or 4:2:0 where 4:4:4 was asked for (VideoToolbox has no
    /// hardware HEVC 4:4:4 encoder). Empty when [`Self::encoder_road`] is [`EncoderRoad::FFmpeg`].
    pub encoder_notes: Vec<String>,

    /// Not in the C#. The number of frames a device kernel projected (remapped) for this export; 0 when
    /// the processor did them all: the engine was built without the cargo feature `gpu`, the caller
    /// asked for the processor (`gpu::ProcessorScope`), there is no usable device, or the export is
    /// not one that asks for a device projector (the precise export of 4096 pixels per eye that is
    /// not a Theater picture, on the roads listed in `ffmpeg::precise_export`). The device's frames
    /// equal the processor's sample for sample.
    pub gpu_projected_frames: i64,

    /// Not in the C#. The number of frames of a Cinema RAW Light clip the device developed for this export;
    /// 0 when the processor developed them all.
    pub gpu_developed_frames: i64,

    /// Not in the C#. The adapter and the graphics API of the device that did the frames counted above,
    /// for example "NVIDIA GeForce RTX 5080 (Vulkan)"; `None` when both counts are 0.
    pub gpu_device: Option<String>,
}

/// Not in the C#. Which encoder wrote the pictures of an export ([`ExportResult::encoder_road`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EncoderRoad {
    /// An FFmpeg process encoded the pictures (software, or hardware through FFmpeg's hevc_nvenc and
    /// VideoToolbox encoders): every export but the one below.
    #[default]
    FFmpeg,

    /// The hardware encoder sink took the frames from this process: the NVIDIA encoder API on Windows
    /// (FFmpeg only writes the file), an FFmpeg process with the VideoToolbox HEVC encoder on macOS. Taken
    /// for a Cinema RAW Light clip in precise projection written side by side (`Stereo180`) as 4:4:4
    /// 10-bit H.265 on the hardware encoder (`VideoCodec::H265Nvenc`) with a target bitrate, when the
    /// encoder opens on this machine.
    Sink,
}
