//! Port of src/DoubleFish.Core/Api/SettingsProblem.cs.

/// How serious a [`SettingsProblem`] is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ProblemSeverity {
    /// The conversion can run, but the result is probably not what the user wants.
    #[default]
    Warning = 0,

    /// The conversion cannot run with these values. The engine refuses with `Error::InvalidSettings`.
    Error = 1,
}

/// One thing that is wrong with a set of settings, found by `ConversionSettings::validate`,
/// `EncoderOptions::validate` or `ExportRequest::validate`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SettingsProblem {
    /// Whether this stops the conversion or is only a warning.
    pub severity: ProblemSeverity,

    /// Dotted path of the setting concerned, using the property names of the C# contract (for
    /// example "LeftEye.RadiusPixels" or "Encoder.Quality"), so the UI can highlight the
    /// matching control.
    pub field: String,

    /// A complete English sentence that can be shown to the user.
    pub message: String,
}

impl SettingsProblem {
    /// Creates a problem from its three parts.
    pub fn new(severity: ProblemSeverity, field: impl Into<String>, message: impl Into<String>) -> SettingsProblem {
        SettingsProblem { severity, field: field.into(), message: message.into() }
    }

    /// True when `severity` is [`ProblemSeverity::Error`].
    pub fn is_error(&self) -> bool {
        self.severity == ProblemSeverity::Error
    }

    pub(crate) fn error(field: impl Into<String>, message: impl Into<String>) -> SettingsProblem {
        SettingsProblem::new(ProblemSeverity::Error, field, message)
    }

    pub(crate) fn warning(field: impl Into<String>, message: impl Into<String>) -> SettingsProblem {
        SettingsProblem::new(ProblemSeverity::Warning, field, message)
    }

    /// The same problem under a longer field path (`problem with { Field = prefix + problem.Field }`).
    pub(crate) fn with_field_prefix(mut self, prefix: &str) -> SettingsProblem {
        self.field.insert_str(0, prefix);
        self
    }
}
