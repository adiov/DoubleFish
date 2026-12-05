//! Port of src/DoubleFish.Core/Api/CinemaRawPreviewScale.cs.

/// The source processing resolution for Cinema RAW Quick Development preview.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum CinemaRawPreviewScale {
    #[default]
    Full = 1,
    Half = 2,
    Quarter = 4,
}
