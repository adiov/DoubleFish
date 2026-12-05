//! Port of src/DoubleFish.Core/Api/MediaInfo.cs.

use super::{CalibrationSource, FactoryLensModel, Rational, Timecode};
use crate::calibration::factory_lens_defaults;
use crate::calibration::raw_camera_profile::RawCameraProfile;
use crate::support::{dotnet_path, dotnet_text};
use crate::TimeSpan;

/// Which gamut an EOS R5 C MP4 recorded in Canon Log 3 states. (`internal` in the C#.)
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CanonLog3Mp4Gamut {
    Bt709,
    Bt2020,
}

/// The active picture area of a Cinema RAW Light frame, in pixels of the coded frame.
/// (`internal readonly record struct CinemaRawCrop` of FFmpeg/CinemaRawSampleFormat.cs; it lives
/// here because [`MediaInfo`] holds one and this module is also built without `ffmpeg`.)
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CinemaRawCrop {
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
}

/// What the engine needs to know about a source clip, as read by `MediaProbe.ProbeAsync`. It
/// describes the first video stream of the file; dual fisheye clips carry both eyes in that
/// single stream.
///
/// The fields marked "internal in the C#" are filled in by the probe and read by the engine;
/// they are public (and hidden from the documentation) only so that a value can be built with
/// `MediaInfo { .., ..Default::default() }` outside this crate.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MediaInfo {
    /// Full path of the file that was probed.
    pub path: String,

    /// True for a standalone JPEG with one picture and no playback timeline.
    pub is_still_image: bool,

    /// Width of the whole frame in pixels (both image circles together), as it is stored in the
    /// file. A rotation flag in the container is ignored: the engine decodes every clip with
    /// `-noautorotate`, so circle coordinates always refer to the stored frame.
    pub width: i32,

    /// Height of the whole frame in pixels, as stored (see `width`).
    pub height: i32,

    /// Exact average frame rate, for example 30000/1001.
    pub frame_rate: Rational,

    /// Length of the video stream. [`TimeSpan::ZERO`] when the container does not say.
    pub duration: TimeSpan,

    /// Internal in the C#.
    #[doc(hidden)]
    pub reported_video_frame_count: Option<u32>,

    /// Internal in the C#.
    #[doc(hidden)]
    pub has_matching_video_frame_rates: bool,

    /// FFmpeg's name for the video codec, for example "hevc", "h264" or "prores".
    pub video_codec: String,

    /// The source's recorded ISO, when present for Cinema RAW Light development.
    pub raw_shooting_iso_speed: Option<i32>,

    /// The source's recorded white-balance temperature, when present.
    pub raw_shooting_color_temperature_kelvin: Option<i32>,

    /// Internal in the C#: the active picture area of a Cinema RAW Light clip inside its coded frame.
    #[doc(hidden)]
    pub raw_active_crop: Option<CinemaRawCrop>,

    /// Internal in the C#. (The type is crate-private: code outside the crate can only leave it
    /// at `None` through `..Default::default()`.)
    #[doc(hidden)]
    #[allow(private_interfaces)]
    pub raw_camera_profile: Option<RawCameraProfile>,

    /// Internal in the C#.
    #[doc(hidden)]
    pub has_recorded_canon_log3: bool,

    /// Internal in the C#.
    #[doc(hidden)]
    pub has_recorded_canon_log3_cinema_gamut: bool,

    /// Internal in the C#.
    #[doc(hidden)]
    pub recorded_canon_log3_mp4_gamut: Option<CanonLog3Mp4Gamut>,

    /// FFmpeg's name for the pixel format, for example "yuv420p10le" or "yuv422p10le".
    pub pixel_format: String,

    /// Bits per colour component, normally 8 or 10.
    pub bit_depth: i32,

    /// Colour primaries tag as FFmpeg names it (for example "bt709", "bt2020"), or `None` when
    /// the file has no tag. Log footage is often tagged incompletely, so treat these three tags
    /// as hints, not as truth.
    pub color_primaries: Option<String>,

    /// Transfer characteristics tag as FFmpeg names it (for example "bt709", "smpte2084"), or `None` when untagged.
    pub color_transfer: Option<String>,

    /// YCbCr matrix tag as FFmpeg names it (for example "bt709", "bt2020nc"), or `None` when untagged.
    pub color_matrix: Option<String>,

    /// Sample range tag: "tv" (limited, 16-235 in 8 bit), "pc" (full, 0-255), or `None` when untagged.
    pub color_range: Option<String>,

    /// True when the file has at least one audio stream.
    pub has_audio: bool,

    /// The number of input audio streams, or zero when unknown.
    pub audio_stream_count: i32,

    /// The total number of audio channels across the input streams, or zero when unknown.
    pub audio_channel_count: i32,

    /// Internal in the C#.
    #[doc(hidden)]
    pub audio_sample_rate: i32,

    /// Internal in the C#.
    #[doc(hidden)]
    pub audio_bit_depth: i32,

    /// Internal in the C#.
    #[doc(hidden)]
    pub has_four_mono_pcm_48k_tracks: bool,

    /// Internal in the C#.
    #[doc(hidden)]
    pub has_four_zero_start_mono_pcm24_tracks_at_48khz: bool,

    /// Internal in the C#.
    #[doc(hidden)]
    pub first_audio_sample_rate: i32,

    /// Internal in the C#.
    #[doc(hidden)]
    pub first_audio_starts_at_zero: bool,

    /// FFmpeg's name for the codec of the first audio stream (for example "aac", "pcm_s16le"), or `None` when there is no audio.
    pub audio_codec: Option<String>,

    /// The timecode of the clip's first video frame, or `None` when the file states none.
    /// Cameras record it so that a frame can be found again in the original and in every export;
    /// show it with `to_string()`, and get the timecode of frame N with
    /// `start_timecode.advanced_by(N, frame_rate)`.
    ///
    /// **Where it is read from,** first hit wins: the `timecode` tag of the video stream, the tag
    /// of a timecode track (`tmcd` in MP4/MOV), the tag of the file as a whole (MXF, Matroska).
    /// For camera MP4 files all three come from the same timecode track.
    ///
    /// **`None` also when** the text is not a timecode, or when the timecode track counts at
    /// another rate than the picture (some cameras label 59.94 fps video with a 29.97 fps
    /// timecode): advancing such a timecode frame by frame would be a guess, so it is not
    /// carried over.
    ///
    /// **In an export** (both projection modes) the output gets a timecode track that starts at
    /// the timecode of the first frame written. Constant-rate output carries one timecode sample
    /// per picture. A clip without timecode gives an output without.
    pub start_timecode: Option<Timecode>,

    /// When the first video frame is shown, measured from the start of the file (the earliest
    /// start of any of its streams). Zero for camera clips. It is greater when the sound starts
    /// before the picture; the exporter needs it to tell which frame a trim start lands on.
    pub video_start_time: TimeSpan,

    /// The unit, in seconds, in which the file counts the video's time stamps, for example
    /// 1/30000; 0/0 (not [`Rational::is_valid`]) when unknown. FFmpeg rounds a trim start to this
    /// unit before it chooses the first frame, so the exporter needs it to name that frame.
    pub video_time_base: Rational,
}

impl MediaInfo {
    /// The frame rate as frames per second, for display and arithmetic (for example 29.97).
    pub fn frame_rate_fps(&self) -> f64 {
        self.frame_rate.to_double()
    }

    /// Number of frames in the clip, estimated as duration times frame rate. Used to turn
    /// "frames done" into a progress fraction. Zero when either the duration or the frame rate
    /// is unknown.
    pub fn estimated_frame_count(&self) -> i64 {
        if self.frame_rate.is_valid() {
            (self.duration.total_seconds() * self.frame_rate_fps()).round_ties_even() as i64
        } else {
            0
        }
    }

    pub fn has_standard_r5c_mp4_dimensions(&self) -> bool {
        (matches!(self.width, 3840 | 4096) && self.height == 2160) || (matches!(self.width, 7680 | 8192) && self.height == 4320)
    }

    pub fn is_r5c_dual_fisheye_mp4(&self, model: Option<&FactoryLensModel>) -> bool {
        !self.is_still_image
            && matches!(self.video_codec.as_str(), "h264" | "hevc")
            && dotnet_text::equals_ordinal_ignore_case(dotnet_path::get_extension(&self.path), ".mp4")
            && model.is_some_and(|model| {
                model.is_eos_r5c
                    && model.source == CalibrationSource::ClipMetadata
                    && factory_lens_defaults::find_by_lens_name(Some(&model.lens_name))
                        == Some(factory_lens_defaults::rf_52mm_dual_fisheye())
            })
    }

    pub fn is_r5c_dual_fisheye(&self, model: Option<&FactoryLensModel>) -> bool {
        self.is_r5c_dual_fisheye_mp4(model)
            || (self.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c)
                && factory_lens_defaults::find_by_lens_name(model.map(|model| model.lens_name.as_str()))
                    == Some(factory_lens_defaults::rf_52mm_dual_fisheye()))
    }
}
