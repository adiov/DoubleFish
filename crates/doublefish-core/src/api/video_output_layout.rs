//! Port of src/DoubleFish.Core/Api/VideoOutputLayout.cs.
//!
//! The extension methods of `VideoOutputLayoutExtensions` are methods of the enum here.

/// The picture layout and spherical coverage of an exported movie.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum VideoOutputLayout {
    /// Two 180-degree views, left eye beside right eye.
    #[default]
    Stereo180,
    /// Two padded 360-degree views, left eye above right eye.
    Stereo360,
    /// One 180-degree view from the left eye.
    Mono180,
    /// One padded 360-degree view from the left eye.
    Mono360,
    /// Two rectilinear views placed side by side.
    StereoTheater,
    /// One rectilinear view from the left eye.
    MonoTheater,
}

/// The aspect ratio or circular framing of a rectilinear Theater view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum TheaterCrop {
    /// 16:9 per eye.
    #[default]
    Wide,
    /// 8:9 per eye.
    Tall,
    /// 1:1 per eye.
    Square,
    /// 4:3 per eye.
    Standard,
    /// 9:16 per eye.
    Portrait,
    /// 3:4 per eye.
    PortraitClassic,
    /// The full circular view in an 8:9 frame.
    Uncropped,
}

/// Display aspect ratio for an encoded 3D Theater movie.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum TheaterDisplayMode {
    /// Use square pixels for the packed stereo frame.
    #[default]
    Mode1,
    /// Use a 1:2 pixel aspect ratio for a 16:9-per-eye stereo crop.
    Mode2,
}

impl VideoOutputLayout {
    /// Gets the encoded frame dimensions (width, height) from the width of a 180-degree or
    /// Theater eye. The C# default for `theater_crop` is [`TheaterCrop::Wide`].
    pub fn get_dimensions(self, eye_size: i32, theater_crop: TheaterCrop) -> (i32, i32) {
        let double = eye_size.wrapping_mul(2);
        match self {
            VideoOutputLayout::Stereo180 => (double, eye_size),
            VideoOutputLayout::Stereo360 => (double, double),
            VideoOutputLayout::Mono180 => (eye_size, eye_size),
            VideoOutputLayout::Mono360 => (double, eye_size),
            VideoOutputLayout::StereoTheater => (double, get_theater_height(eye_size, theater_crop)),
            VideoOutputLayout::MonoTheater => (eye_size, get_theater_height(eye_size, theater_crop)),
        }
    }

    pub(crate) fn extends_to_360(self) -> bool {
        matches!(self, VideoOutputLayout::Stereo360 | VideoOutputLayout::Mono360)
    }

    pub(crate) fn is_mono(self) -> bool {
        matches!(self, Self::Mono180 | Self::Mono360 | Self::MonoTheater)
    }

    /// Dimensions produced by the precise projector before 360-degree padding or stacking.
    pub(crate) fn projected_dimensions(self, eye_size: i32, crop: TheaterCrop) -> (i32, i32) {
        let unpadded = match self {
            Self::Mono360 => Self::Mono180,
            Self::Stereo360 => Self::Stereo180,
            other => other,
        };
        unpadded.get_dimensions(eye_size, crop)
    }

    /// True when this video layout uses a rectilinear crop.
    pub fn is_theater(self) -> bool {
        matches!(self, VideoOutputLayout::StereoTheater | VideoOutputLayout::MonoTheater)
    }
}

fn get_theater_height(eye_width: i32, crop: TheaterCrop) -> i32 {
    let (numerator, denominator) = match crop {
        TheaterCrop::Wide => (9, 16),
        TheaterCrop::Tall | TheaterCrop::Uncropped => (9, 8),
        TheaterCrop::Square => (1, 1),
        TheaterCrop::Standard => (3, 4),
        TheaterCrop::Portrait => (16, 9),
        TheaterCrop::PortraitClassic => (4, 3),
    };
    ((eye_width.wrapping_mul(numerator) / denominator) & !1).max(2)
}
