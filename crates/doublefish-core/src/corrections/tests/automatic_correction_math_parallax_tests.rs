//! Port of the test `ParallaxFitAlignsEpipolarRowsAtDifferentSceneDepths` of
//! tests/DoubleFish.Core.Tests/Calibration/AutomaticCorrectionMathTests.cs. (The other three tests
//! of that file belong to the stabilization file group: `automatic_correction_math_tests.rs`.)

use super::parallax_test_support::design_52mm;
use crate::api::{FactoryEyeModel, FactoryLensModel, ViewerEye};
use crate::corrections::parallax_fit::{self, ParallaxObservation};
use crate::projection::view_direction::{angles, ViewDirection};
use crate::support::cmath;
use crate::CancellationToken;

#[test]
fn parallax_fit_aligns_epipolar_rows_at_different_scene_depths() {
    let factory = design_52mm().scale_to(2048, 1080).unwrap();
    let known = FactoryLensModel {
        right_eye: FactoryEyeModel {
            center_x_pixels: factory.right_eye.center_x_pixels + 7.0,
            center_y_pixels: factory.right_eye.center_y_pixels - 5.0,
            yaw_degrees: -1.5,
            pitch_degrees: -0.6,
            ..factory.right_eye
        },
        ..factory.clone()
    };
    let mut points: Vec<ParallaxObservation> = Vec::new();
    for row in -4..=4_i32 {
        let beta = angles::to_radians(f64::from(row * 12));
        for column in -4..=4_i32 {
            let alpha = angles::to_radians(f64::from(column * 13 - (row & 3)));
            let rig = ViewDirection::new(cmath::sin(alpha), cmath::cos(alpha) * cmath::sin(beta), cmath::cos(alpha) * cmath::cos(beta));
            let observed = known.project_to_source(ViewerEye::Right, rig.longitude_degrees(), rig.latitude_degrees());
            points.push(ParallaxObservation::new(observed, f64::from(row * 12), 1.0));
        }
    }

    let fitted = parallax_fit::estimate(&factory, &points, &CancellationToken::none()).unwrap();

    let fitted = fitted.expect("a fit");
    // `Assert.Same`: the left eye is the factory's own.
    assert_eq!(factory.left_eye, fitted.left_eye);
    // A stereo observation constrains the epipolar row more strongly
    // than it constrains a particular split between centre and yaw.
    let average = |model: &FactoryLensModel| {
        // `Enumerable.Average`: the sum in order, divided by the count.
        points.iter().map(|pair| parallax_fit::residual(model, pair).abs()).sum::<f64>() / points.len() as f64
    };
    let before = average(&factory);
    let after = average(&fitted);
    assert!((0.0..=0.035_f64.min(before / 10.0)).contains(&after), "before {before}, after {after}");
}
