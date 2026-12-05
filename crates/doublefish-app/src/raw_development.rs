//! The RAW Dev tab of a Cinema RAW Light clip (`RawDevelopmentPanel.xaml.cs`,
//! `MainWindow.RawDevelopment.cs`).
//!
//! `RawPanel` is the panel without widgets: the fields as the user sees them and what they read
//! as. The functions below it are what the window does with the panel (`ConfigureRawDevelopment`,
//! `ResetRawDevelopment`, `SetRawDevelopment`, `RawSettingsChanged`, `UpdateColourChoices`, and
//! the white picker). The drawing code is in `raw_ui.rs`.
//!
//! The open clip's development is kept in `ClipSession::raw_development` as the panel reads for
//! the preview; `ClipSession::read_settings` turns Quick development off for an export. A field
//! that cannot be read leaves the last readable settings there and its message in
//! `ClipSession::raw_development_error`.

use doublefish_core::api::{
    BuiltInColorTransform, RawColorSpace, RawDevelopmentCapabilities, RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode,
    RawWhiteBalanceSample,
};

use crate::app::{AppState, EditorTab};
use crate::field_values;
use crate::session::{ColourChoice, ColourModel, PreviewWidthChoice, COLOURS};

/// What the RAW workers report. The panel starts no background work of its own: the preview and
/// playback jobs develop the frames.
pub enum RawEvent {}

pub const COLOUR_SPACES: [(&str, RawColorSpace); 4] = [
    ("Cinema Gamut", RawColorSpace::CinemaGamut),
    ("BT.709", RawColorSpace::Bt709),
    ("BT.2020", RawColorSpace::Bt2020),
    ("DCI-P3", RawColorSpace::DciP3),
];

pub const WHITE_BALANCE_MODES: [(&str, RawWhiteBalanceMode); 3] = [
    ("Shooting settings", RawWhiteBalanceMode::ShootingSettings),
    ("Custom settings", RawWhiteBalanceMode::Custom),
    ("Sampled from clip", RawWhiteBalanceMode::Click),
];

/// The tooltip of a control the decoder or the recording does not offer (`Setup`).
pub const UNAVAILABLE: &str = "Unavailable with this RAW decoder or recording.";
pub const ISO_TIP: &str = "Use the recorded ISO or select a custom value.";
pub const BACKEND_MESSAGE: &str = "A Cinema RAW Light decoder is required to develop this clip.";

/// `GammaLabel`.
pub fn gamma_label(gamma: RawGamma) -> &'static str {
    match gamma {
        RawGamma::CanonLog2 => "C-Log 2",
        RawGamma::CanonLog3 => "C-Log 3",
        RawGamma::WideDr => "Wide DR",
        RawGamma::Bt709 => "BT.709",
        RawGamma::Bt2020 => "BT.2020",
        RawGamma::Pq => "PQ",
        RawGamma::Hlg => "HLG",
        RawGamma::Cmt709 => "CMT 709",
        RawGamma::Canon709 => "Camera 709",
        RawGamma::Dci => "DCI",
    }
}

fn colour_space_label(color_space: RawColorSpace) -> &'static str {
    COLOUR_SPACES.iter().find(|(_, value)| *value == color_space).map_or("", |(label, _)| *label)
}

/// A text box with its slider (`SetNumber`, `UpdateNumber` and the text half of `SettingsChanged`).
#[derive(Clone, Debug, PartialEq)]
pub struct NumberField {
    pub text: String,
    pub slider: f64,
    pub minimum: f64,
    pub maximum: f64,
    /// `TickFrequency` with `IsSnapToTickEnabled`.
    pub tick: f64,
}

impl NumberField {
    fn new(minimum: i32, maximum: i32, tick: f64, value: f64) -> NumberField {
        let mut field = NumberField { text: String::new(), slider: 0.0, minimum: f64::from(minimum), maximum: f64::from(maximum), tick };
        field.set_number(value);
        field
    }

    pub fn set_number(&mut self, value: f64) {
        self.text = field_values::format(value);
        self.slider = value.clamp(self.minimum, self.maximum);
    }

    /// The slider was moved: the text follows.
    pub fn slider_changed(&mut self) {
        self.text = field_values::format(self.slider);
    }

    /// The text box lost the keyboard: the slider follows a number.
    pub fn text_committed(&mut self) {
        if let Some(value) = field_values::try_number(&self.text) {
            self.slider = value.clamp(self.minimum, self.maximum);
        }
    }

    /// `ReadInteger`.
    fn read_integer(&self, name: &str) -> Result<i32, String> {
        field_values::try_integer(&self.text).ok_or_else(|| format!("Enter a whole number for {name}."))
    }
}

/// The fields with a "Reset" button (`ResetField`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawField {
    WhiteBalance,
    IsoSpeed,
    Brightness,
    Sharpness,
    NoiseReduction,
}

/// What choosing a white balance mode asks of the window (`WhiteBalanceChanged`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhiteBalanceSelection {
    Unchanged,
    Edited,
    /// "Sampled from clip" without a sample: the mode stays and the window starts the picker.
    WhiteSampleRequested,
}

/// `RawDevelopmentPanel`.
#[derive(Clone, Debug, PartialEq)]
pub struct RawPanel {
    pub capabilities: RawDevelopmentCapabilities,
    pub shooting_iso: Option<i32>,
    pub quick_development: bool,
    pub chromatic_aberration: bool,
    pub peripheral_illumination: bool,
    pub color_space: RawColorSpace,
    pub gamma: RawGamma,
    pub white_balance: RawWhiteBalanceMode,
    pub white_sample: Option<RawWhiteBalanceSample>,
    pub temperature: NumberField,
    pub white_balance_shift: NumberField,
    pub iso_speed: Option<i32>,
    pub brightness: NumberField,
    pub sharpness_enabled: bool,
    pub sharpness_strength: NumberField,
    pub sharpness_fineness: NumberField,
    pub sharpness_threshold: NumberField,
    pub noise_reduction: NumberField,
}

impl Default for RawPanel {
    /// The panel as constructed: every control enabled, the default settings.
    fn default() -> RawPanel {
        type Limits = RawDevelopmentSettings;
        let defaults = RawDevelopmentSettings::default();
        let whole = |maximum: i32, value: i32| NumberField::new(0, maximum, 1.0, f64::from(value));
        RawPanel {
            capabilities: RawDevelopmentCapabilities {
                available: true,
                uses_reference_developer: false,
                quick_development: true,
                chromatic_aberration: true,
                peripheral_illumination: true,
                wide_dr: true,
                click_white_balance: true,
                custom_iso: true,
                sharpness: true,
                noise_reduction: true,
            },
            shooting_iso: None,
            quick_development: defaults.quick_development,
            chromatic_aberration: defaults.correct_chromatic_aberration,
            peripheral_illumination: defaults.correct_peripheral_illumination,
            color_space: defaults.color_space,
            gamma: defaults.gamma,
            white_balance: defaults.white_balance,
            white_sample: defaults.click_white_balance,
            temperature: NumberField::new(
                Limits::MIN_COLOR_TEMPERATURE_KELVIN,
                Limits::MAX_COLOR_TEMPERATURE_KELVIN,
                100.0,
                f64::from(defaults.color_temperature_kelvin),
            ),
            white_balance_shift: NumberField::new(
                Limits::MIN_WHITE_BALANCE_SHIFT,
                Limits::MAX_WHITE_BALANCE_SHIFT,
                0.1,
                defaults.white_balance_shift,
            ),
            iso_speed: defaults.iso_speed,
            brightness: NumberField::new(Limits::MIN_BRIGHTNESS_STOPS, Limits::MAX_BRIGHTNESS_STOPS, 0.05, defaults.brightness_stops),
            sharpness_enabled: defaults.sharpness_enabled,
            sharpness_strength: whole(Limits::MAX_SHARPNESS_STRENGTH, defaults.sharpness_strength),
            sharpness_fineness: whole(Limits::MAX_SHARPNESS_FINENESS, defaults.sharpness_fineness),
            sharpness_threshold: whole(Limits::MAX_SHARPNESS_THRESHOLD, defaults.sharpness_threshold),
            noise_reduction: whole(Limits::MAX_NOISE_REDUCTION, defaults.noise_reduction),
        }
    }
}

impl RawPanel {
    /// `SetCapabilities`.
    pub fn set_capabilities(&mut self, capabilities: RawDevelopmentCapabilities, shooting_iso: Option<i32>) {
        self.capabilities = capabilities;
        self.shooting_iso = shooting_iso;
        self.set_gamma_choices(self.gamma);
        if !self.white_balance_modes().iter().any(|(_, mode)| *mode == self.white_balance) {
            self.white_balance = RawWhiteBalanceMode::ShootingSettings;
        }
    }

    /// `SetSettings`.
    pub fn set_settings(&mut self, settings: &RawDevelopmentSettings) {
        self.quick_development = settings.quick_development;
        self.chromatic_aberration = settings.correct_chromatic_aberration;
        self.peripheral_illumination = settings.correct_peripheral_illumination;
        self.color_space = settings.color_space;
        self.set_gamma_choices(settings.gamma);
        self.white_sample = settings.click_white_balance;
        self.white_balance = if self.white_balance_modes().iter().any(|(_, mode)| *mode == settings.white_balance) {
            settings.white_balance
        } else {
            RawWhiteBalanceMode::ShootingSettings
        };
        self.temperature.set_number(f64::from(settings.color_temperature_kelvin));
        self.white_balance_shift.set_number(settings.white_balance_shift);
        self.iso_speed = settings.iso_speed.filter(|iso| RawDevelopmentSettings::ISO_CHOICES.contains(iso));
        self.brightness.set_number(settings.brightness_stops);
        self.sharpness_enabled = settings.sharpness_enabled;
        self.sharpness_strength.set_number(f64::from(settings.sharpness_strength));
        self.sharpness_fineness.set_number(f64::from(settings.sharpness_fineness));
        self.sharpness_threshold.set_number(f64::from(settings.sharpness_threshold));
        self.noise_reduction.set_number(f64::from(settings.noise_reduction));
    }

    /// `IsQuickDevelopmentSelected`.
    pub fn is_quick_development_selected(&self) -> bool {
        self.capabilities.quick_development && self.quick_development
    }

    /// Whether the three sharpness values can be edited (`UpdateFields`).
    pub fn sharpness_values_enabled(&self) -> bool {
        self.capabilities.sharpness && self.sharpness_enabled
    }

    /// Whether the temperature and shift fields show (`UpdateFields`).
    pub fn shows_custom_white_balance(&self) -> bool {
        self.white_balance == RawWhiteBalanceMode::Custom
    }

    /// `ReadSettings`. The error names the field that is not a number.
    pub fn read_settings(&self, for_export: bool) -> Result<RawDevelopmentSettings, String> {
        let custom_white = self.white_balance == RawWhiteBalanceMode::Custom;
        let sharpness = self.sharpness_values_enabled();
        let read_sharpness = |field: &NumberField, name: &str, fallback: i32| {
            if sharpness { field.read_integer(name) } else { Ok(field_values::try_integer(&field.text).unwrap_or(fallback)) }
        };
        Ok(RawDevelopmentSettings {
            quick_development: !for_export && self.is_quick_development_selected(),
            correct_chromatic_aberration: self.capabilities.chromatic_aberration && self.chromatic_aberration,
            correct_peripheral_illumination: self.capabilities.peripheral_illumination && self.peripheral_illumination,
            color_space: self.color_space,
            gamma: self.gamma,
            white_balance: self.white_balance,
            color_temperature_kelvin: if custom_white { self.temperature.read_integer("colour temperature")? } else { 5200 },
            white_balance_shift: if custom_white {
                field_values::number(&self.white_balance_shift.text, "white balance shift")?
            } else {
                0.0
            },
            click_white_balance: self.white_sample,
            iso_speed: if self.capabilities.custom_iso { self.iso_speed } else { None },
            brightness_stops: field_values::number(&self.brightness.text, "RAW brightness")?,
            sharpness_enabled: sharpness,
            sharpness_strength: read_sharpness(&self.sharpness_strength, "sharpness strength", 0)?,
            sharpness_fineness: read_sharpness(&self.sharpness_fineness, "sharpness fineness", 5)?,
            sharpness_threshold: read_sharpness(&self.sharpness_threshold, "sharpness threshold", 2)?,
            noise_reduction: if self.capabilities.noise_reduction { self.noise_reduction.read_integer("noise reduction")? } else { 0 },
        })
    }

    /// `OutputColourLabel`.
    pub fn output_colour_label(&self) -> String {
        format!("{} / {}", colour_space_label(self.color_space), gamma_label(self.gamma))
    }

    /// The entries of "Gamma" for the selected colour space.
    pub fn gamma_choices(&self) -> Vec<(&'static str, RawGamma)> {
        RawDevelopmentSettings::get_gamma_choices(self.color_space).iter().map(|gamma| (gamma_label(*gamma), *gamma)).collect()
    }

    /// `SetGammaChoices`: a gamma the colour space does not offer becomes its first one.
    fn set_gamma_choices(&mut self, selected: RawGamma) {
        let choices = RawDevelopmentSettings::get_gamma_choices(self.color_space);
        self.gamma = if choices.contains(&selected) { selected } else { choices[0] };
    }

    /// `ColourSpaceChanged`.
    pub fn select_colour_space(&mut self, color_space: RawColorSpace) {
        self.color_space = color_space;
        self.set_gamma_choices(self.gamma);
    }

    /// The entries of "White balance": "Sampled from clip" needs a decoder that can sample.
    pub fn white_balance_modes(&self) -> Vec<(&'static str, RawWhiteBalanceMode)> {
        WHITE_BALANCE_MODES
            .iter()
            .filter(|(_, mode)| self.capabilities.click_white_balance || *mode != RawWhiteBalanceMode::Click)
            .copied()
            .collect()
    }

    /// `WhiteBalanceChanged`.
    pub fn select_white_balance(&mut self, mode: RawWhiteBalanceMode) -> WhiteBalanceSelection {
        if mode == self.white_balance {
            return WhiteBalanceSelection::Unchanged;
        }
        if mode == RawWhiteBalanceMode::Click && self.white_sample.is_none() {
            return WhiteBalanceSelection::WhiteSampleRequested;
        }
        self.white_balance = mode;
        WhiteBalanceSelection::Edited
    }

    /// `SetWhiteSample`: the sample is used at once.
    pub fn set_white_sample(&mut self, sample: RawWhiteBalanceSample) {
        self.white_sample = Some(sample);
        self.white_balance = RawWhiteBalanceMode::Click;
    }

    /// `SetIsoChoices`.
    pub fn iso_choices(&self) -> Vec<(String, Option<i32>)> {
        let as_shot = self.shooting_iso.map_or_else(|| "As shot".to_owned(), |iso| format!("As shot ({iso})"));
        std::iter::once((as_shot, None))
            .chain(RawDevelopmentSettings::ISO_CHOICES.iter().map(|value| (value.to_string(), Some(*value))))
            .collect()
    }

    /// `Reset`: "Reset RAW development" keeps the Quick development choice.
    pub fn reset(&mut self) {
        let quick_development = self.is_quick_development_selected();
        self.set_settings(&RawDevelopmentSettings { quick_development, ..RawDevelopmentSettings::default() });
    }

    /// `ResetField`.
    pub fn reset_field(&mut self, field: RawField) {
        let defaults = RawDevelopmentSettings::default();
        match field {
            RawField::WhiteBalance => {
                self.white_sample = None;
                self.white_balance = defaults.white_balance;
                self.temperature.set_number(f64::from(defaults.color_temperature_kelvin));
                self.white_balance_shift.set_number(defaults.white_balance_shift);
            }
            RawField::IsoSpeed => self.iso_speed = defaults.iso_speed,
            RawField::Brightness => self.brightness.set_number(defaults.brightness_stops),
            RawField::Sharpness => {
                self.sharpness_enabled = defaults.sharpness_enabled;
                self.sharpness_strength.set_number(f64::from(defaults.sharpness_strength));
                self.sharpness_fineness.set_number(f64::from(defaults.sharpness_fineness));
                self.sharpness_threshold.set_number(f64::from(defaults.sharpness_threshold));
            }
            RawField::NoiseReduction => self.noise_reduction.set_number(f64::from(defaults.noise_reduction)),
        }
    }
}

/// The state of the RAW Dev tab.
#[derive(Default)]
pub struct RawState {
    pub panel: RawPanel,
    /// `_isCinemaRaw`: the clip the panel was configured for is a CRM.
    is_cinema_raw: bool,
    /// `_lastRawDevelopment`: the last settings without an error, for the clip's saved edits.
    pub last_raw_development: Option<RawDevelopmentSettings>,
    /// What the panel last wrote to `ClipSession::raw_development`. Settings put there by other
    /// code (restored clip edits) differ from it and are loaded into the panel by `sync`.
    synced: Option<RawDevelopmentSettings>,
    /// `_restoreProjectedPreview`.
    restore_projected_preview: bool,
    /// `_displayedRawSourceFrame`: the frame of the sensor view on screen, when it can be sampled.
    pub displayed_source_frame: Option<i64>,
    /// `_ordinaryClipColour`: the Colour tab as it was before a CRM clip replaced it.
    ordinary_clip_colour: Option<ColourModel>,
}

fn is_raw_session(state: &AppState) -> bool {
    state.session.as_ref().is_some_and(|session| session.clip.is_cinema_raw)
}

/// `_ordinaryClipColour`: the Colour tab of ordinary clips while a CRM clip shows its own.
pub fn ordinary_clip_colour(state: &AppState) -> Option<&ColourModel> {
    state.raw.ordinary_clip_colour.as_ref()
}

pub fn use_local_colour(state: &mut AppState) {
    state.raw.ordinary_clip_colour.get_or_insert_with(|| state.colour.clone());
}

/// `_quickRawDevelopment`: the saved "Quick development for preview".
fn quick_raw_development(state: &AppState) -> bool {
    state.preferences.quick_raw_development.unwrap_or(false)
}

/// Called when a clip was opened and its session exists, before saved clip edits are restored and
/// before the first preview. Sets `session.raw_development` for a CRM clip.
/// (`ResetRawDevelopment`, then `ConfigureRawDevelopment`.)
pub fn clip_opened(state: &mut AppState) {
    reset_raw_development(state);
    let Some(session) = state.session.as_ref().filter(|session| session.clip.is_cinema_raw) else { return };
    let capabilities = session.clip.raw_capabilities;
    let (shooting_iso, shooting_temperature) =
        (session.clip.media.raw_shooting_iso_speed, session.clip.media.raw_shooting_color_temperature_kelvin);

    state.raw.is_cinema_raw = true;
    state.raw.ordinary_clip_colour = Some(state.colour.clone());
    state.colour.choice = ColourChoice::Source;
    state.raw.panel.set_capabilities(capabilities, shooting_iso);
    set_raw_development(
        state,
        RawDevelopmentSettings { color_temperature_kelvin: shooting_temperature.unwrap_or(5200), ..RawDevelopmentSettings::default() },
    );
    state.tab = EditorTab::RawDevelopment;
}

/// `ResetRawDevelopment`: the window is no longer showing the CRM clip the panel was set up for.
fn reset_raw_development(state: &mut AppState) {
    state.raw.is_cinema_raw = false;
    state.view.picking_raw_white = false;
    state.raw.displayed_source_frame = None;
    state.raw.last_raw_development = None;
    state.raw.synced = None;
    if state.view.width == PreviewWidthChoice::Raw2048 {
        state.view.width = PreviewWidthChoice::Px1000;
    }
    if let Some(ordinary) = state.raw.ordinary_clip_colour.take() {
        state.colour = ordinary;
    }
}

/// `SetRawDevelopment`: loads settings into the panel (new clip, restored clip edits).
pub fn set_raw_development(state: &mut AppState, settings: RawDevelopmentSettings) {
    let settings = RawDevelopmentSettings { quick_development: quick_raw_development(state), ..settings };
    state.raw.panel.set_settings(&settings);
    let read = state.raw.panel.read_settings(false).ok();
    state.raw.last_raw_development = Some(settings);
    state.raw.synced = read.clone();
    if let Some(session) = &mut state.session {
        session.raw_development = read;
        session.raw_development_error = None;
    }
    update_colour_choices(state);
}

/// Keeps the tab in step with the window; called before the RAW controls and the preview are
/// drawn. Covers what the C# does in event handlers this app has no counterpart for: a clip that
/// was closed (`ResetRawDevelopment`), the view switched away while picking white
/// (`UpdateRawWhitePicker`), and settings restored into the session by other code.
pub fn sync(state: &mut AppState) {
    if !is_raw_session(state) {
        if state.raw.is_cinema_raw {
            reset_raw_development(state);
        }
        state.view.picking_raw_white = false;
        return;
    }
    if state.view.picking_raw_white && !state.view.show_source {
        state.view.picking_raw_white = false;
    }
    let restored = state.session.as_ref().and_then(|session| session.raw_development.clone());
    if let Some(restored) = restored.filter(|restored| state.raw.synced.as_ref() != Some(restored)) {
        set_raw_development(state, restored.clone());
        if state.raw.synced.as_ref() != Some(&restored) {
            state.schedule_preview();
        }
    }
}

/// `RawSettingsChanged`: a control of the panel was edited.
pub fn settings_changed(state: &mut AppState) {
    let Some(session) = state.session.as_mut().filter(|session| session.clip.is_cinema_raw) else { return };
    match state.raw.panel.read_settings(false) {
        Ok(settings) => {
            if !settings.validate().iter().any(|problem| problem.is_error()) {
                state.raw.last_raw_development = Some(settings.clone());
            }
            state.raw.synced = Some(settings.clone());
            session.raw_development = Some(settings);
            session.raw_development_error = None;
        }
        // A committed invalid field is reported by the normal preview/export validation.
        Err(message) => session.raw_development_error = Some(message),
    }

    let quick = state.raw.panel.is_quick_development_selected();
    if quick_raw_development(state) != quick {
        state.preferences.quick_raw_development = Some(quick);
        state.save_preferences();
    }
    update_colour_choices(state);
    state.schedule_preview();
}

/// `RawPreviewScaleChanged`.
pub fn preview_scale_changed(state: &mut AppState) {
    if is_raw_session(state) {
        state.save_preferences();
        state.schedule_preview();
    }
}

/// The built-in transform that fits the developed colour (`UpdateColourChoices`).
fn compatible_transform(gamma: RawGamma, color_space: RawColorSpace) -> Option<BuiltInColorTransform> {
    match (gamma, color_space) {
        (RawGamma::CanonLog2, RawColorSpace::CinemaGamut) => Some(BuiltInColorTransform::CanonLog2CinemaGamutToRec709),
        (RawGamma::CanonLog3, RawColorSpace::CinemaGamut) => Some(BuiltInColorTransform::CanonLog3CinemaGamutToRec709),
        (RawGamma::CanonLog3, RawColorSpace::Bt2020) => Some(BuiltInColorTransform::CanonLog3Rec2020ToRec709),
        (RawGamma::CanonLog3, RawColorSpace::Bt709) => Some(BuiltInColorTransform::CanonLog3Rec709ToRec709),
        _ => None,
    }
}

/// The entries of "Colour transform": for a CRM clip only the transform that fits its developed
/// colour, besides source colour and a custom LUT.
pub fn colour_choices(state: &AppState) -> Vec<(&'static str, ColourChoice)> {
    if !is_raw_session(state) {
        return COLOURS.to_vec();
    }
    let compatible = compatible_transform(state.raw.panel.gamma, state.raw.panel.color_space);
    COLOURS
        .iter()
        .filter(|(_, choice)| match choice {
            ColourChoice::RecordedDisplayAssist => false,
            ColourChoice::BuiltIn(transform) => Some(*transform) == compatible,
            ColourChoice::Source | ColourChoice::CustomCubeLut => true,
        })
        .copied()
        .collect()
}

/// `UpdateColourChoices`: a transform that is no longer offered becomes source colour.
fn update_colour_choices(state: &mut AppState) {
    if !colour_choices(state).iter().any(|(_, choice)| *choice == state.colour.choice) {
        state.colour.choice = ColourChoice::Source;
    }
}

/// `ChooseRawWhite`: "Pick white" shows the sensor view and waits for a click on it.
pub fn choose_raw_white(state: &mut AppState) {
    if !is_raw_session(state) || state.view.picking_raw_white {
        return;
    }
    state.view.picking_raw_white = true;
    state.raw.restore_projected_preview = !state.view.show_source;
    state.view.show_source = true;
    state.schedule_preview();
    state.set_status("Choose a neutral patch in the Original preview.");
}

/// Called when a paused frame was put on screen (the end of `RenderPreviewAsync`).
pub fn preview_rendered(state: &mut AppState) {
    state.raw.displayed_source_frame = state
        .session
        .as_ref()
        .filter(|session| {
            session.clip.is_cinema_raw && state.view.show_source && !session.use_native_fisheye_preview(&state.view, &state.export)
        })
        .map(|session| session.frame_at_or_after(session.preview_time().total_seconds()));
    if state.view.picking_raw_white {
        state.set_status("Choose a neutral patch in the fisheye preview.");
    }
}

/// The part of `TryPickRawWhiteAt` that maps a point of the window to the picture: `left`, `top`,
/// `width` and `height` are the rectangle the picture is drawn in. `None` outside the picture.
pub fn picture_position(left: f64, top: f64, width: f64, height: f64, x: f64, y: f64) -> Option<(f64, f64)> {
    if !(width > 0.0 && height > 0.0) {
        return None;
    }
    let (x, y) = ((x - left) / width, (y - top) / height);
    ((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y)).then_some((x, y))
}

/// `TryPickRawWhiteAt`, with the click as a fraction of the picture's width and height. The
/// sensor view shows the whole stored frame, so the fraction is the source position.
pub fn try_pick_raw_white_at(state: &mut AppState, x: f64, y: f64) -> bool {
    if !state.view.picking_raw_white || !state.view.show_source || !is_raw_session(state) {
        return false;
    }
    let Some(frame) = state.raw.displayed_source_frame else { return false };
    if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
        return false;
    }

    state.view.picking_raw_white = false;
    state.raw.panel.set_white_sample(RawWhiteBalanceSample::new(x, y, frame));
    if state.raw.restore_projected_preview {
        state.view.show_source = false;
    }
    settings_changed(state);
    true
}

pub fn handle_event(_state: &mut AppState, event: RawEvent) {
    match event {}
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::clip::{CalibrationChoice, OpenedClip};
    use crate::export_panel::ExportPanelState;
    use crate::preferences::AppPreferences;
    use crate::session::ClipSession;
    use doublefish_core::api::{ClipCalibrationResult, ConversionSettings, MediaInfo, Rational};
    use doublefish_core::lenses::lens_presets;
    use doublefish_core::TimeSpan;

    fn capabilities(all: bool) -> RawDevelopmentCapabilities {
        RawDevelopmentCapabilities {
            available: all,
            uses_reference_developer: false,
            quick_development: all,
            chromatic_aberration: all,
            peripheral_illumination: all,
            wide_dr: all,
            click_white_balance: all,
            custom_iso: all,
            sharpness: all,
            noise_reduction: all,
        }
    }

    /// A window with a clip open; `raw` makes it a CRM clip with every control available.
    pub(crate) fn state_with_clip(raw: bool, preferences: AppPreferences) -> AppState {
        let media = MediaInfo {
            path: std::env::temp_dir().join(if raw { "clip.crm" } else { "clip.mp4" }).to_string_lossy().into_owned(),
            width: 3840,
            height: 1920,
            video_codec: "h264".into(),
            pixel_format: "yuv420p".into(),
            bit_depth: 8,
            frame_rate: Rational::new(25, 1),
            duration: TimeSpan::from_seconds(10.0),
            reported_video_frame_count: Some(250),
            has_matching_video_frame_rates: true,
            raw_shooting_iso_speed: raw.then_some(800),
            raw_shooting_color_temperature_kelvin: raw.then_some(4300),
            ..MediaInfo::default()
        };
        let choices: Vec<CalibrationChoice> = lens_presets::all()
            .iter()
            .map(|preset| CalibrationChoice {
                saved_label: preset.name.clone(),
                preset_id: Some(preset.id.clone()),
                settings: ConversionSettings::create_default(&media, preset),
                keep_detected_radius: true,
            })
            .collect();
        let clip = OpenedClip {
            media,
            calibration: ClipCalibrationResult::default(),
            is_cinema_raw: raw,
            raw_capabilities: capabilities(raw),
            choices,
            initial_choice: Some(0),
            calibration_details: Vec::new(),
            has_camera_attitude: false,
            has_recorded_motion: false,
            source_video_issue: None,
            details: String::new(),
            metadata: Vec::new(),
        };
        let mut state = AppState::new(None, preferences);
        let mut export = ExportPanelState::default();
        export.set_clip(&clip.media, None);
        state.session = Some(ClipSession::new(clip, &mut export));
        state.export = export;
        clip_opened(&mut state);
        state
    }

    fn development(state: &AppState) -> RawDevelopmentSettings {
        state.session.as_ref().unwrap().raw_development.clone().unwrap()
    }

    #[test]
    fn a_new_panel_reads_the_default_settings() {
        let panel = RawPanel::default();
        assert_eq!(panel.read_settings(false), Ok(RawDevelopmentSettings::default()));
        assert_eq!(panel.read_settings(true), Ok(RawDevelopmentSettings::default()));
        assert_eq!(panel.output_colour_label(), "Cinema Gamut / C-Log 2");
        assert_eq!((panel.temperature.text.as_str(), panel.temperature.slider), ("5200", 5200.0));
        assert_eq!((panel.sharpness_fineness.text.as_str(), panel.sharpness_threshold.text.as_str()), ("5", "2"));
        assert!(!panel.shows_custom_white_balance() && !panel.sharpness_values_enabled());
    }

    #[test]
    fn settings_round_trip_through_the_panel() {
        let settings = RawDevelopmentSettings {
            quick_development: true,
            correct_chromatic_aberration: true,
            correct_peripheral_illumination: true,
            color_space: RawColorSpace::Bt2020,
            gamma: RawGamma::Hlg,
            white_balance: RawWhiteBalanceMode::Custom,
            color_temperature_kelvin: 6500,
            white_balance_shift: -2.5,
            click_white_balance: Some(RawWhiteBalanceSample::new(0.25, 0.75, 12)),
            iso_speed: Some(1600),
            brightness_stops: 0.35,
            sharpness_enabled: true,
            sharpness_strength: 4,
            sharpness_fineness: 7,
            sharpness_threshold: 1,
            noise_reduction: 2,
        };
        let mut panel = RawPanel::default();
        panel.set_settings(&settings);
        assert_eq!(panel.read_settings(false), Ok(settings.clone()));
        assert_eq!(panel.output_colour_label(), "BT.2020 / HLG");
        assert_eq!(panel.white_balance_shift.text, "-2.5");
        // Export always develops in full quality.
        assert_eq!(panel.read_settings(true), Ok(RawDevelopmentSettings { quick_development: false, ..settings }));
    }

    #[test]
    fn unavailable_controls_read_as_off() {
        let mut panel = RawPanel::default();
        panel.set_capabilities(capabilities(false), Some(800));
        panel.set_settings(&RawDevelopmentSettings {
            quick_development: true,
            correct_chromatic_aberration: true,
            correct_peripheral_illumination: true,
            white_balance: RawWhiteBalanceMode::Click,
            click_white_balance: Some(RawWhiteBalanceSample::new(0.5, 0.5, 0)),
            iso_speed: Some(400),
            sharpness_enabled: true,
            sharpness_strength: 6,
            noise_reduction: 3,
            ..RawDevelopmentSettings::default()
        });
        let read = panel.read_settings(false).unwrap();
        assert!(!read.quick_development && !read.correct_chromatic_aberration && !read.correct_peripheral_illumination);
        assert_eq!(read.white_balance, RawWhiteBalanceMode::ShootingSettings, "sampling is not offered");
        assert_eq!((read.iso_speed, read.sharpness_enabled, read.noise_reduction), (None, false, 0));
        assert_eq!(read.sharpness_strength, 6, "the values of a switched-off sharpness are kept");
        assert!(!panel.is_quick_development_selected());
        assert_eq!(panel.white_balance_modes().len(), 2);
        assert_eq!(panel.iso_choices()[0], ("As shot (800)".to_owned(), None));

        // Unreadable sharpness values fall back to the defaults while sharpness is off, and a
        // switched-off noise reduction is not read at all.
        panel.sharpness_strength.text = "x".into();
        panel.sharpness_fineness.text = String::new();
        panel.sharpness_threshold.text = "?".into();
        panel.noise_reduction.text = "many".into();
        let read = panel.read_settings(false).unwrap();
        assert_eq!((read.sharpness_strength, read.sharpness_fineness, read.sharpness_threshold), (0, 5, 2));
    }

    #[test]
    fn unreadable_fields_name_themselves() {
        let mut panel = RawPanel::default();
        panel.brightness.text = "bright".into();
        assert_eq!(panel.read_settings(false).unwrap_err(), "Enter a number for RAW brightness.");
        panel.reset_field(RawField::Brightness);

        panel.temperature.text = "5200.5".into();
        assert!(panel.read_settings(false).is_ok(), "the temperature is read for custom white balance only");
        panel.white_balance = RawWhiteBalanceMode::Custom;
        assert_eq!(panel.read_settings(false).unwrap_err(), "Enter a whole number for colour temperature.");
        panel.temperature.text = " 4800 ".into();
        panel.white_balance_shift.text = "blue".into();
        assert_eq!(panel.read_settings(false).unwrap_err(), "Enter a number for white balance shift.");
        panel.white_balance_shift.text = "1,5".into();
        let read = panel.read_settings(false).unwrap();
        assert_eq!((read.color_temperature_kelvin, read.white_balance_shift), (4800, 1.5));

        panel.sharpness_enabled = true;
        for (name, field) in [("strength", 0), ("fineness", 1), ("threshold", 2)] {
            let mut edited = panel.clone();
            [&mut edited.sharpness_strength, &mut edited.sharpness_fineness, &mut edited.sharpness_threshold][field].text = "1.5".into();
            assert_eq!(edited.read_settings(false).unwrap_err(), format!("Enter a whole number for sharpness {name}."));
        }
        panel.noise_reduction.text = String::new();
        assert_eq!(panel.read_settings(false).unwrap_err(), "Enter a whole number for noise reduction.");
    }

    #[test]
    fn gamma_follows_the_colour_space() {
        let mut panel = RawPanel::default();
        let labels = |panel: &RawPanel| panel.gamma_choices().iter().map(|(label, _)| *label).collect::<Vec<_>>();
        assert_eq!(labels(&panel), ["C-Log 2", "C-Log 3", "BT.709", "Wide DR", "DCI"]);
        panel.gamma = RawGamma::Dci;
        panel.select_colour_space(RawColorSpace::DciP3);
        assert_eq!(panel.gamma, RawGamma::Dci, "a gamma the new space offers stays");
        assert_eq!(labels(&panel), ["C-Log 2", "C-Log 3", "DCI"]);
        panel.select_colour_space(RawColorSpace::Bt2020);
        assert_eq!(panel.gamma, RawGamma::CanonLog2, "else the first of the list");
        assert_eq!(labels(&panel), ["C-Log 2", "C-Log 3", "BT.2020", "Wide DR", "PQ", "HLG"]);
        panel.select_colour_space(RawColorSpace::Bt709);
        assert_eq!(labels(&panel), ["C-Log 2", "C-Log 3", "BT.709", "Wide DR", "CMT 709", "Camera 709"]);
        assert_eq!(panel.output_colour_label(), "BT.709 / C-Log 2");
    }

    #[test]
    fn sampled_white_balance_needs_a_sample() {
        let mut panel = RawPanel::default();
        assert_eq!(panel.select_white_balance(RawWhiteBalanceMode::Click), WhiteBalanceSelection::WhiteSampleRequested);
        assert_eq!(panel.white_balance, RawWhiteBalanceMode::ShootingSettings, "the mode stays until a patch is chosen");
        assert_eq!(panel.select_white_balance(RawWhiteBalanceMode::Custom), WhiteBalanceSelection::Edited);
        assert!(panel.shows_custom_white_balance());
        assert_eq!(panel.select_white_balance(RawWhiteBalanceMode::Custom), WhiteBalanceSelection::Unchanged);

        let sample = RawWhiteBalanceSample::new(0.4, 0.6, 3);
        panel.set_white_sample(sample);
        assert_eq!(panel.white_balance, RawWhiteBalanceMode::Click);
        assert_eq!(panel.read_settings(false).unwrap().click_white_balance, Some(sample));
        // The sample is kept when another mode is chosen, so the mode can be chosen again.
        panel.select_white_balance(RawWhiteBalanceMode::ShootingSettings);
        assert_eq!(panel.select_white_balance(RawWhiteBalanceMode::Click), WhiteBalanceSelection::Edited);

        panel.reset_field(RawField::WhiteBalance);
        assert_eq!((panel.white_balance, panel.white_sample), (RawWhiteBalanceMode::ShootingSettings, None));
    }

    #[test]
    fn reset_buttons() {
        let mut panel = RawPanel::default();
        panel.set_settings(&RawDevelopmentSettings {
            quick_development: true,
            color_space: RawColorSpace::Bt709,
            gamma: RawGamma::Canon709,
            white_balance: RawWhiteBalanceMode::Custom,
            color_temperature_kelvin: 3200,
            white_balance_shift: 4.0,
            iso_speed: Some(3200),
            brightness_stops: -1.25,
            sharpness_enabled: true,
            sharpness_strength: 9,
            sharpness_fineness: 1,
            sharpness_threshold: 8,
            noise_reduction: 3,
            ..RawDevelopmentSettings::default()
        });
        let defaults = RawDevelopmentSettings::default();

        panel.reset_field(RawField::IsoSpeed);
        assert_eq!(panel.iso_speed, None);
        panel.reset_field(RawField::Brightness);
        assert_eq!((panel.brightness.text.as_str(), panel.brightness.slider), ("0", 0.0));
        panel.reset_field(RawField::Sharpness);
        let read = panel.read_settings(false).unwrap();
        assert_eq!(
            (read.sharpness_enabled, read.sharpness_strength, read.sharpness_fineness, read.sharpness_threshold),
            (false, defaults.sharpness_strength, defaults.sharpness_fineness, defaults.sharpness_threshold)
        );
        panel.reset_field(RawField::NoiseReduction);
        assert_eq!(panel.noise_reduction.text, "0");
        panel.reset_field(RawField::WhiteBalance);
        assert_eq!(panel.temperature.text, "5200");
        assert_eq!((read.color_space, read.gamma), (RawColorSpace::Bt709, RawGamma::Canon709), "field resets leave the rest");

        panel.reset();
        assert_eq!(panel.read_settings(false), Ok(RawDevelopmentSettings { quick_development: true, ..defaults }));
    }

    #[test]
    fn text_and_slider_follow_each_other() {
        let mut panel = RawPanel::default();
        panel.brightness.slider = 0.1 + 0.05;
        panel.brightness.slider_changed();
        assert_eq!(panel.brightness.text, "0.15");
        assert_eq!(panel.read_settings(false).unwrap().brightness_stops, 0.15);

        panel.brightness.text = "7".into();
        panel.brightness.text_committed();
        assert_eq!(panel.brightness.slider, 3.0, "the slider stops at its end; the text is what is read");
        let read = panel.read_settings(false).unwrap();
        assert_eq!(read.brightness_stops, 7.0);
        assert_eq!(read.validate()[0].message, "Enter a brightness adjustment between \u{2212}3 and 3 stops.");

        panel.brightness.text = "dark".into();
        panel.brightness.text_committed();
        assert_eq!(panel.brightness.slider, 3.0, "text that is no number leaves the slider");
    }

    #[test]
    fn opening_a_crm_clip_configures_the_tab() {
        let preferences = AppPreferences { quick_raw_development: Some(true), ..AppPreferences::default() };
        let mut state = state_with_clip(true, preferences);
        assert_eq!(state.tab, EditorTab::RawDevelopment);
        let expected = RawDevelopmentSettings { quick_development: true, ..RawDevelopmentSettings::default() };
        assert_eq!(development(&state), expected, "the shooting temperature shows but is read for custom white balance only");
        assert_eq!(state.raw.panel.temperature.text, "4300");
        assert_eq!(state.raw.panel.iso_choices()[0].0, "As shot (800)");
        assert_eq!(
            state.raw.last_raw_development,
            Some(RawDevelopmentSettings { color_temperature_kelvin: 4300, ..expected.clone() })
        );

        // Export turns Quick development off; the preview keeps it.
        let session = state.session.as_ref().unwrap();
        assert_eq!(session.read_raw_development(false), Ok(Some(expected.clone())));
        assert_eq!(
            session.read_raw_development(true),
            Ok(Some(RawDevelopmentSettings { quick_development: false, ..expected }))
        );

        // An edit reaches the session; switching Quick development off is remembered.
        state.raw.panel.quick_development = false;
        state.raw.panel.select_colour_space(RawColorSpace::Bt2020);
        settings_changed(&mut state);
        assert_eq!(state.preferences.quick_raw_development, Some(false));
        assert_eq!(development(&state).color_space, RawColorSpace::Bt2020);
        assert_eq!(crate::raw_ui::output_colour_label(&state).as_deref(), Some("BT.2020 / C-Log 2"));
    }

    #[test]
    fn an_unreadable_field_keeps_the_last_settings_and_reports_itself() {
        let mut state = state_with_clip(true, AppPreferences::default());
        state.raw.panel.brightness.text = "1".into();
        settings_changed(&mut state);
        state.raw.panel.brightness.text = "one".into();
        settings_changed(&mut state);
        let session = state.session.as_ref().unwrap();
        assert_eq!(session.raw_development.as_ref().unwrap().brightness_stops, 1.0);
        assert_eq!(session.read_raw_development(false).unwrap_err(), "Enter a number for RAW brightness.");
        assert_eq!(session.read_raw_development(true).unwrap_err(), "Enter a number for RAW brightness.");

        // Out of range is readable: the validation of the settings reports it, and the saved
        // edits keep the last settings without an error.
        state.raw.panel.brightness.text = "9".into();
        settings_changed(&mut state);
        assert_eq!(development(&state).brightness_stops, 9.0);
        assert_eq!(state.session.as_ref().unwrap().raw_development_error, None);
        assert_eq!(state.raw.last_raw_development.as_ref().unwrap().brightness_stops, 1.0);
    }

    #[test]
    fn settings_restored_into_the_session_reach_the_panel() {
        let mut state = state_with_clip(true, AppPreferences::default());
        let restored = RawDevelopmentSettings { gamma: RawGamma::CanonLog3, noise_reduction: 2, ..RawDevelopmentSettings::default() };
        state.session.as_mut().unwrap().raw_development = Some(restored.clone());
        sync(&mut state);
        assert_eq!(state.raw.panel.gamma, RawGamma::CanonLog3);
        assert_eq!(state.raw.panel.noise_reduction.text, "2");
        assert_eq!(development(&state), restored);
        // The panel's own value is not loaded again.
        state.raw.panel.noise_reduction.text = "3".into();
        sync(&mut state);
        assert_eq!(state.raw.panel.noise_reduction.text, "3");
    }

    #[test]
    fn colour_transforms_offered_for_a_crm_clip() {
        let colour = AppPreferences { color: Some("Bt2020PqToRec709".into()), ..AppPreferences::default() };
        let mut state = state_with_clip(true, colour.clone());
        assert_eq!(state.colour.choice, ColourChoice::Source, "a CRM clip starts with source colour");
        let labels = |state: &AppState| colour_choices(state).iter().map(|(label, _)| *label).collect::<Vec<_>>();
        assert_eq!(labels(&state), ["Source colour", "C-Log 2 / Cinema Gamut → Rec.709", "Custom .cube LUT"]);

        state.colour.choice = ColourChoice::BuiltIn(BuiltInColorTransform::CanonLog2CinemaGamutToRec709);
        state.raw.panel.gamma = RawGamma::CanonLog3;
        settings_changed(&mut state);
        assert_eq!(labels(&state), ["Source colour", "C-Log 3 / Cinema Gamut → Rec.709", "Custom .cube LUT"]);
        assert_eq!(state.colour.choice, ColourChoice::Source, "a transform for another gamma is dropped");
        state.raw.panel.gamma = RawGamma::WideDr;
        settings_changed(&mut state);
        assert_eq!(labels(&state), ["Source colour", "Custom .cube LUT"]);

        // The next ordinary clip gets the Colour tab back as it was.
        let mut ordinary = state_with_clip(false, colour);
        assert_eq!(colour_choices(&ordinary).len(), COLOURS.len());
        assert_eq!(ordinary.tab, EditorTab::Correction);
        assert_eq!(ordinary.session.as_ref().unwrap().raw_development, None);
        state.session = ordinary.session.take();
        clip_opened(&mut state);
        assert_eq!(state.colour.choice, ColourChoice::BuiltIn(BuiltInColorTransform::Bt2020PqToRec709));
    }

    #[test]
    fn picking_white_from_the_sensor_view() {
        let mut state = state_with_clip(true, AppPreferences::default());
        state.session.as_mut().unwrap().timeline = 0.5;
        assert!(!try_pick_raw_white_at(&mut state, 0.5, 0.5), "nothing is picked before Pick white");

        choose_raw_white(&mut state);
        assert!(state.view.picking_raw_white && state.view.show_source);
        assert_eq!(state.status, "Choose a neutral patch in the Original preview.");
        assert!(!try_pick_raw_white_at(&mut state, 0.5, 0.5), "the sensor view is not on screen yet");
        preview_rendered(&mut state);
        assert_eq!(state.status, "Choose a neutral patch in the fisheye preview.");
        assert_eq!(state.raw.displayed_source_frame, Some(13));
        assert!(!try_pick_raw_white_at(&mut state, 1.2, 0.5), "a click beside the picture");
        assert!(state.view.picking_raw_white);

        assert!(try_pick_raw_white_at(&mut state, 0.25, 0.75));
        assert!(!state.view.picking_raw_white);
        assert!(!state.view.show_source, "the projected view comes back");
        let read = development(&state);
        assert_eq!(read.white_balance, RawWhiteBalanceMode::Click);
        assert_eq!(read.click_white_balance, Some(RawWhiteBalanceSample::new(0.25, 0.75, 13)));
        assert!(read.validate().is_empty());

        // Started from the Original view, the view stays; leaving it ends the picking.
        state.view.show_source = true;
        choose_raw_white(&mut state);
        preview_rendered(&mut state);
        assert!(try_pick_raw_white_at(&mut state, 0.0, 1.0));
        assert!(state.view.show_source);
        choose_raw_white(&mut state);
        state.view.show_source = false;
        sync(&mut state);
        assert!(!state.view.picking_raw_white);
    }

    #[test]
    fn a_click_maps_to_a_fraction_of_the_picture() {
        // A 1000 x 500 picture drawn at 800 x 400 in the middle of an 800 x 600 area.
        assert_eq!(picture_position(0.0, 100.0, 800.0, 400.0, 400.0, 300.0), Some((0.5, 0.5)));
        assert_eq!(picture_position(0.0, 100.0, 800.0, 400.0, 0.0, 100.0), Some((0.0, 0.0)));
        assert_eq!(picture_position(0.0, 100.0, 800.0, 400.0, 800.0, 500.0), Some((1.0, 1.0)));
        assert_eq!(picture_position(0.0, 100.0, 800.0, 400.0, 200.0, 99.0), None, "the bar above the picture");
        assert_eq!(picture_position(10.0, 10.0, 0.0, 0.0, 10.0, 10.0), None);
    }

    #[test]
    fn processing_scale_is_saved() {
        let mut state = state_with_clip(true, AppPreferences::default());
        state.view.raw_scale = doublefish_core::api::CinemaRawPreviewScale::Quarter;
        preview_scale_changed(&mut state);
        assert_eq!(state.preferences.raw_preview_scale, Some(4));
        assert_eq!(state.preferences.quick_raw_development, Some(false), "the Quick choice is written as the C# app writes it");
    }
}
