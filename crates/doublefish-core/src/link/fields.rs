//! The v1 schema. Keep each property's spelling beside its Rust field.

use crate::api::{
    CalibrationSource, DistortionCoefficients, EyeCalibration, FactoryEyeModel, FactoryLensModel, LensMaskMode,
    Rotation, TheaterCrop, VideoOutputLayout,
};
use crate::calibration::camera_attitude::Orientation;
use serde_json::{json, Value};

pub(super) trait Field: Sized {
    fn encode(&self) -> Value;
    fn decode(value: &Value) -> Result<Self, String>;
}

pub(super) fn read<T: Field>(value: &Value, key: &str) -> Result<T, String> {
    let field = value.get(key).ok_or_else(|| format!("Missing {key}."))?;
    T::decode(field).map_err(|why| format!("{key}: {why}"))
}

macro_rules! scalar {
    ($ty:ty) => {
        impl Field for $ty {
            fn encode(&self) -> Value {
                json!(self)
            }
            fn decode(value: &Value) -> Result<Self, String> {
                serde_json::from_value(value.clone()).map_err(|e| e.to_string())
            }
        }
    };
}

scalar!(String);
scalar!(i32);
scalar!(i64);
scalar!(bool);
scalar!(f64);
scalar!((i32, i32));

impl<T: Field> Field for Option<T> {
    fn encode(&self) -> Value {
        self.as_ref().map_or(Value::Null, Field::encode)
    }
    fn decode(value: &Value) -> Result<Self, String> {
        if value.is_null() {
            Ok(None)
        } else {
            T::decode(value).map(Some)
        }
    }
}

impl Field for DistortionCoefficients {
    fn encode(&self) -> Value {
        json!(self.as_slice())
    }
    fn decode(value: &Value) -> Result<Self, String> {
        let coefficients: [f64; 6] = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
        Self::new(&coefficients).map_err(|e| e.to_string())
    }
}

macro_rules! variants {
    ($ty:ident, $($name:ident),+) => {
        impl Field for $ty {
            fn encode(&self) -> Value {
                Value::from(match self { $(Self::$name => stringify!($name),)+ })
            }
            fn decode(value: &Value) -> Result<Self, String> {
                match value.as_str() {
                    $(Some(stringify!($name)) => Ok(Self::$name),)+
                    _ => Err(concat!("Unknown ", stringify!($ty), ".").to_owned()),
                }
            }
        }
    }
}

variants!(CalibrationSource, ClipMetadata, LensDefault, None);
variants!(LensMaskMode, Automatic, Off, HardEdge, Feathered);
variants!(
    VideoOutputLayout,
    Stereo180,
    Mono180,
    Stereo360,
    Mono360,
    StereoTheater,
    MonoTheater
);
variants!(
    TheaterCrop,
    Wide,
    Tall,
    Square,
    Standard,
    Portrait,
    PortraitClassic,
    Uncropped
);

// Exhaustive on both sides. A new field must be considered for the on-disk format.
macro_rules! record {
    ($ty:ident { $($field:ident => $key:literal),+ $(,)? }) => {
        impl Field for $ty {
            fn encode(&self) -> Value {
                let Self { $($field,)+ } = self;
                let mut object = serde_json::Map::new();
                $(object.insert($key.to_owned(), $field.encode());)+
                Value::Object(object)
            }
            fn decode(value: &Value) -> Result<Self, String> {
                Ok(Self { $($field: read(value, $key)?,)+ })
            }
        }
    };
}

record!(Rotation {
    yaw_degrees => "YawDegrees",
    pitch_degrees => "PitchDegrees",
    roll_degrees => "RollDegrees",
});
record!(Orientation {
    levelling => "Levelling",
    reflect_output => "ReflectOutput",
});
record!(EyeCalibration {
    center_x_pixels => "CenterXPixels",
    center_y_pixels => "CenterYPixels",
    radius_pixels => "RadiusPixels",
    fov_degrees => "FovDegrees",
    yaw_degrees => "YawDegrees",
    pitch_degrees => "PitchDegrees",
    roll_degrees => "RollDegrees",
});
record!(FactoryEyeModel {
    center_x_pixels => "CenterXPixels",
    center_y_pixels => "CenterYPixels",
    radius_90_pixels => "Radius90Pixels",
    magnify_horizontal => "MagnifyHorizontal",
    magnify_vertical => "MagnifyVertical",
    yaw_degrees => "YawDegrees",
    pitch_degrees => "PitchDegrees",
    roll_degrees => "RollDegrees",
});
record!(FactoryLensModel {
    lens_name => "LensName",
    is_single_fisheye => "IsSingleFisheye",
    fov_degrees => "FovDegrees",
    distortion_percent_coefficients => "DistortionPercentCoefficients",
    left_eye => "LeftEye",
    right_eye => "RightEye",
    left_eye_is_right_half_of_frame => "LeftEyeIsRightHalfOfFrame",
    sensor_width_millimetres => "SensorWidthMillimetres",
    sensor_height_millimetres => "SensorHeightMillimetres",
    left_design_centre_nanometres => "LeftDesignCentreNanometres",
    right_design_centre_nanometres => "RightDesignCentreNanometres",
    has_reference_parallax_correction => "HasReferenceParallaxCorrection",
    is_eos_r5c => "IsEosR5c",
    left_calibration_shift_nanometres => "LeftCalibrationShiftNanometres",
    right_calibration_shift_nanometres => "RightCalibrationShiftNanometres",
    baseline_millimetres => "BaselineMillimetres",
    camera_roll_degrees => "CameraRollDegrees",
    camera_tilt_degrees => "CameraTiltDegrees",
    source => "Source",
    frame_width_pixels => "FrameWidthPixels",
    frame_height_pixels => "FrameHeightPixels",
});
