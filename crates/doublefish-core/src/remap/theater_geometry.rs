//! Port of src/DoubleFish.Core/Remap/TheaterGeometry.cs.

use super::remap_eye_mapper::RemapEyeMapper;
use super::remap_sample::RemapSourcePosition;
use crate::calibration::factory_lens_defaults;
use crate::lenses::lens_presets;
use crate::projection::view_direction::angles;
use crate::support::{cmath, dotnet_math};

const WIDE_DIAGONAL_FIELD_OF_VIEW_DEGREES: f64 = 107.6;
// This narrower crop comes from the unpadded RF-S 7.8mm 16:9 Theater view.
const RFS78_DIAGONAL_FIELD_OF_VIEW_DEGREES: f64 = 61.6;
const RF714_DIAGONAL_FIELD_OF_VIEW_DEGREES: f64 = 126.6;
const CIRCULAR_EDGE_FADE_DEGREES: f64 = 2.0;

/// The centred rectilinear rays and circular aperture shared by Theater photos and movies.
#[derive(Clone, Debug, PartialEq)]
pub struct TheaterGeometry {
    width: i32,
    height: i32,
    focal_length: f64,
    half_field_of_view_degrees: f64,
    right_origin: f64,
    up_origin: f64,
    horizontal_lengths: Vec<f64>,
    sin_longitudes: Vec<f64>,
    cos_longitudes: Vec<f64>,
    circular: bool,
    mask_controls_circular_fade: bool,
}

impl TheaterGeometry {
    /// Prepares the rays of a `width` x `height` Theater picture for the named lens.
    pub fn new(width: i32, height: i32, circular: bool, lens_name: &str) -> TheaterGeometry {
        let rf714 = lens_presets::is_rf_714mm(Some(lens_name));
        let design = factory_lens_defaults::find_by_lens_name(Some(lens_name));
        // RF 5.2mm keeps the circular crop with the lens mask off and makes its edge hard.
        let mask_controls_circular_fade = design == Some(factory_lens_defaults::rf_52mm_dual_fisheye());
        let field_of_view = if rf714 {
            RF714_DIAGONAL_FIELD_OF_VIEW_DEGREES
        } else if design == Some(factory_lens_defaults::rf_s_78mm_dual()) {
            RFS78_DIAGONAL_FIELD_OF_VIEW_DEGREES
        } else {
            WIDE_DIAGONAL_FIELD_OF_VIEW_DEGREES
        };
        let half_field_of_view_degrees = field_of_view / 2.0;
        // `width / 2` is an integer division in the C#.
        let right_origin = if rf714 { f64::from(width / 2) } else { f64::from(width - 1) / 2.0 };
        let up_origin = if rf714 { f64::from(height / 2) } else { f64::from(height - 1) / 2.0 };
        let diameter = if circular {
            f64::from(width)
        } else {
            (f64::from(width) * f64::from(width) + f64::from(height) * f64::from(height)).sqrt()
        };
        let focal_length = (diameter / 2.0) / cmath::tan(angles::to_radians(half_field_of_view_degrees));

        let count = width.max(0) as usize;
        let mut horizontal_lengths = vec![0.0; count];
        let mut sin_longitudes = vec![0.0; count];
        let mut cos_longitudes = vec![0.0; count];
        for column in 0..count {
            let right = column as f64 - right_origin;
            let length = (right * right + focal_length * focal_length).sqrt();
            horizontal_lengths[column] = length;
            sin_longitudes[column] = right / length;
            cos_longitudes[column] = focal_length / length;
        }

        TheaterGeometry {
            width,
            height,
            focal_length,
            half_field_of_view_degrees,
            right_origin,
            up_origin,
            horizontal_lengths,
            sin_longitudes,
            cos_longitudes,
            circular,
            mask_controls_circular_fade,
        }
    }

    /// Width of the picture, in pixels.
    pub fn width(&self) -> i32 {
        self.width
    }

    /// Height of the picture, in pixels.
    pub fn height(&self) -> i32 {
        self.height
    }

    /// Whether the picture is cropped to a circle.
    pub fn circular(&self) -> bool {
        self.circular
    }

    /// The source position and opacity of one pixel of the Theater picture.
    pub fn locate(&self, mapper: &RemapEyeMapper, column: usize, row: i32) -> RemapSourcePosition {
        let up = self.up_origin - f64::from(row);
        let horizontal = self.horizontal_lengths[column];
        let length = (horizontal * horizontal + up * up).sqrt();
        let mut crop_opacity = 1.0;
        if self.circular {
            let right = column as f64 - self.right_origin;
            let radius = (right * right + up * up).sqrt();
            let field_angle = angles::to_degrees(cmath::atan2(radius, self.focal_length));
            if field_angle >= self.half_field_of_view_degrees {
                return RemapSourcePosition::default();
            }

            if !self.mask_controls_circular_fade || mapper.has_lens_mask() {
                crop_opacity =
                    dotnet_math::min((self.half_field_of_view_degrees - field_angle) / CIRCULAR_EDGE_FADE_DEGREES, 1.0);
            }
        }

        let point = mapper.locate_direction(
            self.sin_longitudes[column],
            self.cos_longitudes[column],
            up / length,
            horizontal / length,
        );
        RemapSourcePosition { opacity: dotnet_math::min(crop_opacity, point.opacity), ..point }
    }
}
