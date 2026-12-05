//! Port of src/DoubleFish.Core/Api/RawDevelopmentSettings.cs.

use super::SettingsProblem;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum RawColorSpace {
    #[default]
    CinemaGamut,
    Bt709,
    Bt2020,
    DciP3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum RawGamma {
    #[default]
    CanonLog2,
    CanonLog3,
    WideDr,
    Bt709,
    Dci,
    Bt2020,
    Pq,
    Hlg,
    Cmt709,
    Canon709,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum RawWhiteBalanceMode {
    #[default]
    ShootingSettings,
    Custom,
    Click,
}

/// The white eyedropper position in the source, before projection and eye swapping. Coordinates
/// are normalized to the stored frame and the frame index is zero-based.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RawWhiteBalanceSample {
    pub source_x: f64,
    pub source_y: f64,
    pub frame_index: i64,
}

impl RawWhiteBalanceSample {
    /// Creates a sample position.
    pub const fn new(source_x: f64, source_y: f64, frame_index: i64) -> RawWhiteBalanceSample {
        RawWhiteBalanceSample { source_x, source_y, frame_index }
    }
}

/// The controls the available CRM developer can apply to a particular source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawDevelopmentCapabilities {
    pub available: bool,
    pub uses_reference_developer: bool,
    pub quick_development: bool,
    pub chromatic_aberration: bool,
    pub peripheral_illumination: bool,
    pub wide_dr: bool,
    pub click_white_balance: bool,
    pub custom_iso: bool,
    pub sharpness: bool,
    pub noise_reduction: bool,
}

/// Development choices for a Cinema RAW Light clip, applied before its VR projection and any
/// creative LUT. The defaults correspond to the RAW settings observed on the EOS R5 C reference
/// clip.
#[derive(Clone, Debug, PartialEq)]
pub struct RawDevelopmentSettings {
    pub quick_development: bool,
    pub correct_chromatic_aberration: bool,
    pub correct_peripheral_illumination: bool,
    pub color_space: RawColorSpace,
    pub gamma: RawGamma,
    pub white_balance: RawWhiteBalanceMode,
    pub color_temperature_kelvin: i32,
    pub white_balance_shift: f64,
    pub click_white_balance: Option<RawWhiteBalanceSample>,

    /// `None` keeps the ISO stated by the clip.
    pub iso_speed: Option<i32>,

    pub brightness_stops: f64,
    pub sharpness_enabled: bool,
    pub sharpness_strength: i32,
    pub sharpness_fineness: i32,
    pub sharpness_threshold: i32,
    pub noise_reduction: i32,
}

impl Default for RawDevelopmentSettings {
    fn default() -> Self {
        RawDevelopmentSettings {
            quick_development: false,
            correct_chromatic_aberration: false,
            correct_peripheral_illumination: false,
            color_space: RawColorSpace::CinemaGamut,
            gamma: RawGamma::CanonLog2,
            white_balance: RawWhiteBalanceMode::ShootingSettings,
            color_temperature_kelvin: 5200,
            white_balance_shift: 0.0,
            click_white_balance: None,
            iso_speed: None,
            brightness_stops: 0.0,
            sharpness_enabled: false,
            sharpness_strength: 0,
            sharpness_fineness: 5,
            sharpness_threshold: 2,
            noise_reduction: 0,
        }
    }
}

const CINEMA_GAMMAS: &[RawGamma] = &[RawGamma::CanonLog2, RawGamma::CanonLog3, RawGamma::Bt709, RawGamma::WideDr, RawGamma::Dci];
const BT709_GAMMAS: &[RawGamma] =
    &[RawGamma::CanonLog2, RawGamma::CanonLog3, RawGamma::Bt709, RawGamma::WideDr, RawGamma::Cmt709, RawGamma::Canon709];
const BT2020_GAMMAS: &[RawGamma] =
    &[RawGamma::CanonLog2, RawGamma::CanonLog3, RawGamma::Bt2020, RawGamma::WideDr, RawGamma::Pq, RawGamma::Hlg];
const DCI_GAMMAS: &[RawGamma] = &[RawGamma::CanonLog2, RawGamma::CanonLog3, RawGamma::Dci];

impl RawDevelopmentSettings {
    pub const MIN_COLOR_TEMPERATURE_KELVIN: i32 = 2000;
    pub const MAX_COLOR_TEMPERATURE_KELVIN: i32 = 15000;
    pub const MIN_WHITE_BALANCE_SHIFT: i32 = -10;
    pub const MAX_WHITE_BALANCE_SHIFT: i32 = 10;
    pub const MIN_BRIGHTNESS_STOPS: i32 = -3;
    pub const MAX_BRIGHTNESS_STOPS: i32 = 3;
    pub const MAX_SHARPNESS_STRENGTH: i32 = 10;
    pub const MAX_SHARPNESS_FINENESS: i32 = 10;
    pub const MAX_SHARPNESS_THRESHOLD: i32 = 10;
    pub const MAX_NOISE_REDUCTION: i32 = 3;

    /// The custom ISO choices in the CRM development menu, in display order.
    pub const ISO_CHOICES: &'static [i32] = &[
        100, 125, 160, 200, 250, 320, 400, 500, 640, 800, 1000, 1250, 1600, 2000, 2500, 3200, 4000, 5000, 6400, 8000,
        10000, 12800, 16000, 20000, 25600, 32000, 40000, 51200, 64000, 80000, 102400,
    ];

    /// The controls that apply to a clip, as far as they can be told without reading it.
    ///
    /// Compiled with the `ffmpeg` feature only (`CinemaRawFrameSource.IsDecoderAvailable`,
    /// `CinemaRawFullDevelopmentSession.CanConsider`).
    #[cfg(feature = "ffmpeg")]
    pub fn get_capabilities(source: &super::MediaInfo) -> RawDevelopmentCapabilities {
        use crate::ffmpeg::{cinema_raw_frame_source, cinema_raw_full_development_session};

        if !cinema_raw_frame_source::is_cinema_raw(source) {
            return RawDevelopmentCapabilities::default();
        }

        let fallback = cinema_raw_frame_source::is_decoder_available();
        if !fallback && !cinema_raw_full_development_session::can_consider(source, &RawDevelopmentSettings::default()) {
            return RawDevelopmentCapabilities::default();
        }

        RawDevelopmentCapabilities {
            available: true,
            quick_development: true,
            wide_dr: fallback,
            click_white_balance: fallback,
            custom_iso: source.raw_shooting_iso_speed.is_some_and(|iso| iso > 0),
            ..RawDevelopmentCapabilities::default()
        }
    }

    /// Reads the clip's timed development profile and reports the applicable controls.
    /// (`GetCapabilitiesAsync`; the C# default of the token is none.)
    ///
    /// Compiled with the `ffmpeg` feature only (`CinemaRawFullDevelopmentSession.ReadCapabilitiesAsync`).
    #[cfg(feature = "ffmpeg")]
    pub fn get_capabilities_for_lens(
        source: &super::MediaInfo,
        factory_lens: Option<&super::FactoryLensModel>,
        cancellation_token: &crate::CancellationToken,
    ) -> crate::ffmpeg::Result<RawDevelopmentCapabilities> {
        use crate::ffmpeg::cinema_raw_frame_source;
        use crate::ffmpeg::cinema_raw_full_development_session::CinemaRawFullDevelopmentSession;

        let capabilities = Self::get_capabilities(source);
        if !capabilities.available {
            return Ok(capabilities);
        }

        let managed = CinemaRawFullDevelopmentSession::read_capabilities(source, factory_lens, cancellation_token)?;
        Ok(if managed.available || !cinema_raw_frame_source::is_decoder_available() { managed } else { capabilities })
    }

    /// True when the RAW developer offers Wide DR for this space.
    pub fn is_wide_dr_available(color_space: RawColorSpace) -> bool {
        Self::is_gamma_available(color_space, RawGamma::WideDr)
    }

    /// The reference utility's gamma menu for a selected CRM colour space.
    pub fn get_gamma_choices(color_space: RawColorSpace) -> &'static [RawGamma] {
        match color_space {
            RawColorSpace::CinemaGamut => CINEMA_GAMMAS,
            RawColorSpace::Bt709 => BT709_GAMMAS,
            RawColorSpace::Bt2020 => BT2020_GAMMAS,
            RawColorSpace::DciP3 => DCI_GAMMAS,
        }
    }

    /// True when this gamma can be applied in the selected RAW colour space.
    pub fn is_gamma_available(color_space: RawColorSpace, gamma: RawGamma) -> bool {
        Self::get_gamma_choices(color_space).contains(&gamma)
    }

    /// Checks the values. A decoder can apply additional source-specific checks.
    ///
    /// The C# also reports enum values that are not defined ("Choose a supported RAW colour
    /// space." and so on); a Rust enum cannot hold such a value.
    pub fn validate(&self) -> Vec<SettingsProblem> {
        let mut problems = Vec::new();
        if !Self::get_gamma_choices(self.color_space).contains(&self.gamma) {
            problems.push(SettingsProblem::error("Gamma", "Choose a gamma offered for this RAW colour space."));
        }

        if self.white_balance == RawWhiteBalanceMode::Custom {
            if self.color_temperature_kelvin < Self::MIN_COLOR_TEMPERATURE_KELVIN
                || self.color_temperature_kelvin > Self::MAX_COLOR_TEMPERATURE_KELVIN
            {
                problems.push(SettingsProblem::error(
                    "ColorTemperatureKelvin",
                    "Enter a colour temperature between 2,000 and 15,000 K.",
                ));
            }

            if !self.white_balance_shift.is_finite()
                || self.white_balance_shift < f64::from(Self::MIN_WHITE_BALANCE_SHIFT)
                || self.white_balance_shift > f64::from(Self::MAX_WHITE_BALANCE_SHIFT)
            {
                problems.push(SettingsProblem::error("WhiteBalanceShift", "Enter a white balance shift between \u{2212}10 and 10."));
            }
        }

        if self.white_balance == RawWhiteBalanceMode::Click
            && !self.click_white_balance.is_some_and(|sample| {
                is_normalized(sample.source_x) && is_normalized(sample.source_y) && sample.frame_index >= 0
            })
        {
            problems.push(SettingsProblem::error("ClickWhiteBalance", "Select a white balance point on a source frame."));
        }

        if self.iso_speed.is_some_and(|iso| !Self::ISO_CHOICES.contains(&iso)) {
            problems.push(SettingsProblem::error(
                "IsoSpeed",
                "Choose one of the RAW ISO settings between 100 and 102,400, or keep the shooting setting.",
            ));
        }

        if !self.brightness_stops.is_finite()
            || self.brightness_stops < f64::from(Self::MIN_BRIGHTNESS_STOPS)
            || self.brightness_stops > f64::from(Self::MAX_BRIGHTNESS_STOPS)
        {
            problems.push(SettingsProblem::error("BrightnessStops", "Enter a brightness adjustment between \u{2212}3 and 3 stops."));
        }

        if self.sharpness_enabled && (self.sharpness_strength < 0 || self.sharpness_strength > Self::MAX_SHARPNESS_STRENGTH) {
            problems.push(SettingsProblem::error("SharpnessStrength", "Set sharpness strength between 0 and 10."));
        }

        if self.sharpness_enabled && (self.sharpness_fineness < 0 || self.sharpness_fineness > Self::MAX_SHARPNESS_FINENESS) {
            problems.push(SettingsProblem::error("SharpnessFineness", "Set sharpness fineness between 0 and 10."));
        }

        if self.sharpness_enabled && (self.sharpness_threshold < 0 || self.sharpness_threshold > Self::MAX_SHARPNESS_THRESHOLD) {
            problems.push(SettingsProblem::error("SharpnessThreshold", "Set sharpness threshold between 0 and 10."));
        }

        if self.noise_reduction < 0 || self.noise_reduction > Self::MAX_NOISE_REDUCTION {
            problems.push(SettingsProblem::error("NoiseReduction", "Choose a noise reduction level between 0 and 3."));
        }

        problems
    }
}

fn is_normalized(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}
