//! Port of tests/DoubleFish.Core.Tests/Calibration/AutomaticCorrectionMathTests.cs.
//!
//! The first C# test, `ParallaxFitAlignsEpipolarRowsAtDifferentSceneDepths`, belongs to the
//! parallax file group and is ported with it.

use crate::api::{Rotation, ViewerEye};
use crate::corrections::numerics::{Quaternion, Vector3};
use crate::corrections::optical_rotation::{self, TrackedRay};
use crate::remap::remap_eye_mapper::RemapEyeMapper;
use crate::remap::remap_eye_request::RemapEyeRequest;
use crate::remap::remap_mask::RemapMaskMode;
use crate::remap::tests::remap_test_support;
use crate::support::test_support::assert_equal_precision;

/// `Quaternion.CreateFromYawPitchRoll(0.04f, -0.03f, 0.01f)`, as .NET 10 computes it (the method
/// uses .NET's own vectorized sine and cosine, which this crate does not port; the bits were
/// printed by the oracle project, see `stabilization_oracle`).
fn camera() -> Quaternion {
    Quaternion::new(
        f32::from_bits(0xbc74_0f7a),
        f32::from_bits(0x3ca4_6c40),
        f32::from_bits(0x3bad_9e0c),
        f32::from_bits(0x3f7f_ea9b),
    )
}

#[test]
fn optical_rotation_finds_camera_motion_with_foreground_outliers() {
    let camera = camera();
    let mut rays: Vec<TrackedRay> = Vec::new();
    for row in -2..=2 {
        for column in -2..=2 {
            let current = Vector3::normalize(Vector3::new(column as f32 * 0.2_f32, row as f32 * 0.2_f32, 1.0));
            let mut old = Vector3::transform(current, camera);
            if column == 1 {
                old = Vector3::normalize(old + Vector3::new(0.2, 0.3, 0.0));
            }

            rays.push(TrackedRay::new(old, current));
        }
    }

    let (found, estimated) = optical_rotation::try_estimate(&rays);
    assert!(found);
    let alignment = Quaternion::dot(estimated, camera).abs();
    assert!((0.999999_f32..=1.000001_f32).contains(&alignment), "{alignment}");
}

#[test]
fn optical_rotation_leaves_the_camera_still_when_only_the_foreground_moves() {
    let mut rays: Vec<TrackedRay> = Vec::new();
    for row in -2..=2 {
        for column in -2..=2 {
            let current = Vector3::normalize(Vector3::new(column as f32 * 0.2_f32, row as f32 * 0.2_f32, 1.0));
            let old = if column == 1 { Vector3::normalize(current + Vector3::new(0.2, 0.3, 0.0)) } else { current };
            rays.push(TrackedRay::new(old, current));
        }
    }

    let (found, estimated) = optical_rotation::try_estimate(&rays);
    assert!(found);
    assert_eq!(Quaternion::IDENTITY, estimated);
}

#[test]
fn stabilization_rotates_the_image_under_its_fixed_lens_mask() {
    const SIZE: i32 = 512;
    let request = RemapEyeRequest {
        mask_mode: RemapMaskMode::Feathered,
        ..RemapEyeRequest::new(remap_test_support::design_39mm(), ViewerEye::Left, SIZE)
    };
    let x = remap_test_support::column_at_longitude(69.0, SIZE);
    let y = remap_test_support::row_at_latitude(0.0, SIZE);

    let before = RemapEyeMapper::new(&request).unwrap().locate(x, y);
    let after = RemapEyeMapper::new(&RemapEyeRequest { stabilization: Rotation::new(-3.0, 0.0, 0.0), ..request.clone() })
        .unwrap()
        .locate(x, y);

    assert_equal_precision(0.5, before.opacity, 9);
    assert_equal_precision(before.opacity, after.opacity, 9);
    assert_equal_precision(66.0, after.field_angle_degrees, 9);
    assert!(before.x_pixel_index > after.x_pixel_index);
}
