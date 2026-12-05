//! Port of src/DoubleFish.Core/Api/EncoderOptions.cs.

use super::{MediaInfo, SettingsProblem};
use crate::support::dotnet_text;

/// The video encoders the exporter can use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum VideoCodec {
    /// H.264 / AVC, encoded in software (libx264). Most compatible, but large frames such as 8192 x 4096 exceed what many players decode.
    H264 = 0,

    /// H.265 / HEVC, encoded in software (libx265). Slow, best quality per bit, the usual choice for headsets.
    #[default]
    H265 = 1,

    /// H.265 / HEVC, encoded on an NVIDIA graphics card (hevc_nvenc). Much faster; needs a supported NVIDIA GPU and driver.
    ///
    /// Not in the C#: this is the hardware choice, and on macOS it stands for Apple's hardware encoder
    /// (hevc_videotoolbox). That one has no 4:4:4, so [`EncoderOptions::hevc444`] gives 4:2:2 10 bit there.
    H265Nvenc = 2,

    /// Apple ProRes 422 HQ (prores_ks), an editing codec: very large files, always 10 bit, .mov container only.
    ///
    /// Not in the C#: on macOS Apple's own encoder writes it (prores_videotoolbox).
    ProRes422HQ = 3,

    /// RGB DPX frame sequence and optional per-track WAV files.
    DpxSequence = 4,
}

/// How the size/quality trade-off of the video stream is controlled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum RateControlMode {
    /// Keep quality constant and let the file size vary, using [`EncoderOptions::quality`].
    #[default]
    ConstantQuality = 0,

    /// Aim at an average bitrate, using [`EncoderOptions::video_bitrate_kbps`].
    TargetBitrate = 1,
}

/// Trade-off between encoding time and compression efficiency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum EncoderSpeed {
    /// Encode faster, with a larger file for the same quality.
    Fast = 0,

    /// The encoder's normal balance.
    #[default]
    Balanced = 1,

    /// Encode slower, with a smaller file for the same quality.
    Slow = 2,
}

/// What happens to the source clip's audio.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum AudioMode {
    /// Copy the audio stream unchanged. Fastest and lossless, but only works when the output container accepts the source's audio codec.
    Copy = 0,

    /// Re-encode the audio to AAC at [`EncoderOptions::audio_bitrate_kbps`]. Always works.
    #[default]
    Aac = 1,

    /// Write no audio.
    None = 2,
}

/// How the converted picture is compressed and packaged. None of this changes what the picture
/// looks like geometrically; that is in `ConversionSettings`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncoderOptions {
    /// The video encoder. Default: software H.265.
    pub codec: VideoCodec,

    /// Whether `quality` or `video_bitrate_kbps` controls the video stream. Ignored for ProRes, which has a fixed quality level.
    pub rate_control: RateControlMode,

    /// Constant quality level, used when `rate_control` is [`RateControlMode::ConstantQuality`].
    /// It is the CRF value for the software encoders and the CQ value for NVENC. **Lower is
    /// better**: about 16 to 18 is visually lossless, 23 is ordinary, range
    /// [`Self::MIN_QUALITY`] to [`Self::MAX_QUALITY`]. NVENC reads a CQ of 0 as "choose
    /// automatically", so for [`VideoCodec::H265Nvenc`] a value of 0 is sent as 1, the best
    /// quality that can be asked for.
    pub quality: i32,

    /// Average video bitrate in kilobits per second (1000 bits), used when `rate_control` is
    /// [`RateControlMode::TargetBitrate`]. The value is kept when the mode is switched so the UI
    /// can remember it.
    pub video_bitrate_kbps: i32,

    /// Bits per colour component of the output: 8 or 10. 10 bit avoids banding in skies and is
    /// recommended when the source is 10 bit. ProRes is always 10 bit whatever is set here.
    pub bit_depth: i32,

    /// Write full-resolution chroma with a 10-bit HEVC range-extending profile.
    pub hevc444: bool,

    /// Encoding time versus file size. Default: [`EncoderSpeed::Balanced`].
    pub speed: EncoderSpeed,

    /// What to do with the source audio. Default: re-encode to AAC, which every container here accepts.
    pub audio: AudioMode,

    /// AAC bitrate in kilobits per second, used when `audio` is [`AudioMode::Aac`].
    pub audio_bitrate_kbps: i32,

    /// When true (the default), the exporter writes spherical metadata for VR or stereo packing
    /// metadata for 3D Theater.
    pub inject_vr180_metadata: bool,
}

/// The defaults listed on each field: software H.265, quality 18, 8 bit, AAC audio, VR180
/// metadata. (`EncoderOptions.Default` in the C#.)
impl Default for EncoderOptions {
    fn default() -> Self {
        EncoderOptions {
            codec: VideoCodec::H265,
            rate_control: RateControlMode::ConstantQuality,
            quality: 18,
            video_bitrate_kbps: 100_000,
            bit_depth: 8,
            hevc444: false,
            speed: EncoderSpeed::Balanced,
            audio: AudioMode::Aac,
            audio_bitrate_kbps: 256,
            inject_vr180_metadata: true,
        }
    }
}

impl EncoderOptions {
    /// Lowest accepted `quality` (best quality, largest file).
    pub const MIN_QUALITY: i32 = 0;

    /// Highest accepted `quality` (worst quality, smallest file).
    pub const MAX_QUALITY: i32 = 51;

    /// Average video bitrate, in kilobits per second, of Canon's own MP4 export of a Cinema RAW
    /// Light clip at 8192 x 4096, 59.94 frames per second, 4:4:4 (measured: 2005 Mbit/s over 180
    /// frames). It is also the most that HEVC level 6.2, high tier, allows such a stream. Not
    /// measured for other sizes or frame rates.
    pub const NVIDIA_EDITING_VIDEO_BITRATE_KBPS: i32 = 2_000_000;

    /// AAC bitrate, in kilobits per second, of the same Canon export (measured: 193 kbit/s, stereo).
    pub const NVIDIA_EDITING_AUDIO_BITRATE_KBPS: i32 = 192;

    /// Defaults adapted to a clip: 10 bit output when the source has more than 8 bits, audio
    /// copied when the source audio is already AAC, and no audio when the source has none.
    pub fn create_default(source: &MediaInfo) -> EncoderOptions {
        let audio = if !source.has_audio {
            AudioMode::None
        } else if source.audio_codec.as_deref().is_some_and(|codec| dotnet_text::equals_ordinal_ignore_case(codec, "aac")) {
            AudioMode::Copy
        } else {
            AudioMode::Aac
        };

        EncoderOptions { bit_depth: if source.bit_depth > 8 { 10 } else { 8 }, audio, ..EncoderOptions::default() }
    }

    /// The options that write what Canon's own MP4 export of a Cinema RAW Light clip writes at
    /// 8192 x 4096 and 59.94 frames per second: 10 bit 4:4:4 H.265 on the NVIDIA encoder at
    /// [`Self::NVIDIA_EDITING_VIDEO_BITRATE_KBPS`], AAC sound at
    /// [`Self::NVIDIA_EDITING_AUDIO_BITRATE_KBPS`].
    pub fn create_nvidia_editing_default(source: &MediaInfo) -> EncoderOptions {
        EncoderOptions {
            codec: VideoCodec::H265Nvenc,
            rate_control: RateControlMode::TargetBitrate,
            video_bitrate_kbps: Self::NVIDIA_EDITING_VIDEO_BITRATE_KBPS,
            bit_depth: 10,
            hevc444: true,
            speed: EncoderSpeed::Slow,
            audio: if source.has_audio { AudioMode::Aac } else { AudioMode::None },
            audio_bitrate_kbps: Self::NVIDIA_EDITING_AUDIO_BITRATE_KBPS,
            ..EncoderOptions::default()
        }
    }

    /// Checks the options on their own and returns everything that is wrong with them.
    /// `SettingsProblem::field` uses the property names of the C# record (for example
    /// "Quality"). Checks that need the output path or frame size are in `ExportRequest::validate`.
    ///
    /// The C# also reports enum values that are not defined ("Unknown video codec." and so on);
    /// a Rust enum cannot hold such a value, so those checks have nothing to report.
    pub fn validate(&self) -> Vec<SettingsProblem> {
        self.validate_for(cfg!(target_os = "macos"))
    }

    /// [`Self::validate`] for a named system, so that the macOS wording can be tested anywhere. Not in the C#:
    /// with `video_toolbox` the hardware H.265 choice is Apple's VideoToolbox encoder, which has no 4:4:4.
    pub(crate) fn validate_for(&self, video_toolbox: bool) -> Vec<SettingsProblem> {
        let mut problems = Vec::new();

        let uses_rate_control = self.codec != VideoCodec::ProRes422HQ;
        if uses_rate_control
            && self.rate_control == RateControlMode::ConstantQuality
            && (self.quality < Self::MIN_QUALITY || self.quality > Self::MAX_QUALITY)
        {
            problems.push(SettingsProblem::error(
                "Quality",
                format!("Quality must be between {} and {}.", Self::MIN_QUALITY, Self::MAX_QUALITY),
            ));
        }

        if uses_rate_control && self.rate_control == RateControlMode::TargetBitrate && self.video_bitrate_kbps <= 0 {
            problems.push(SettingsProblem::error("VideoBitrateKbps", "The video bitrate must be greater than zero."));
        }

        if self.codec == VideoCodec::DpxSequence {
            if !matches!(self.bit_depth, 10 | 16) {
                problems.push(SettingsProblem::error("BitDepth", "DPX requires a 10-bit or 16-bit RGB output."));
            }

            if self.audio == AudioMode::Aac {
                problems.push(SettingsProblem::error("Audio", "Choose separate WAV tracks or no audio for DPX."));
            }
        } else if !matches!(self.bit_depth, 8 | 10) {
            problems.push(SettingsProblem::error("BitDepth", "The output bit depth must be 8 or 10."));
        } else if self.codec == VideoCodec::H264 && self.bit_depth == 10 {
            problems.push(SettingsProblem::warning(
                "BitDepth",
                "Many players and headsets cannot decode 10 bit H.264. Use H.265 for 10 bit output.",
            ));
        } else if self.codec == VideoCodec::ProRes422HQ && self.bit_depth == 8 {
            problems.push(SettingsProblem::warning("BitDepth", "ProRes 422 HQ is always 10 bit; the 8 bit setting is ignored."));
        }

        if self.hevc444 && (self.bit_depth != 10 || !matches!(self.codec, VideoCodec::H265 | VideoCodec::H265Nvenc)) {
            problems.push(SettingsProblem::error("Hevc444", "4:4:4 output requires a 10-bit H.265 encoder."));
        }

        if video_toolbox && self.hevc444 && self.bit_depth == 10 && self.codec == VideoCodec::H265Nvenc {
            problems.push(SettingsProblem::warning(
                "Hevc444",
                "The hardware H.265 encoder of this Mac has no 4:4:4: the file will be 4:2:2 10 bit. Use H.265 (software) for 4:4:4.",
            ));
        }

        if self.audio == AudioMode::Aac && self.audio_bitrate_kbps <= 0 {
            problems.push(SettingsProblem::error("AudioBitrateKbps", "The audio bitrate must be greater than zero."));
        }

        problems
    }
}
