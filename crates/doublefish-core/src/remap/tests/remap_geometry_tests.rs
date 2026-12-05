//! Port of tests/DoubleFish.Core.Tests/Remap/RemapGeometryTests.cs.

use super::remap_test_support::{assert_equal_tolerance, column_at_longitude, design_39mm, per_unit_39mm, row_at_latitude};
use crate::api::{FactoryLensModel, Rotation, ViewerEye};
use crate::remap::remap_eye_mapper::RemapEyeMapper;
use crate::remap::remap_eye_request::RemapEyeRequest;
use crate::remap::remap_mask::RemapMaskMode;
use crate::remap::remap_sample::{RemapSample, RemapSourcePosition};
use crate::support::test_support::assert_equal_precision;

const EYE_SIZE: i32 = 512;

const POSITION_TOLERANCE_PIXELS: f64 = 1e-6;

fn request(model: FactoryLensModel, eye: ViewerEye) -> RemapEyeRequest {
    RemapEyeRequest { mask_mode: RemapMaskMode::None, ..RemapEyeRequest::new(model, eye, EYE_SIZE) }
}

fn neutral_request(horizon: Rotation) -> RemapEyeRequest {
    RemapEyeRequest { eye_rotation: Some(Rotation::NONE), horizon, ..request(design_39mm(), ViewerEye::Left) }
}

fn mapper(request: &RemapEyeRequest) -> RemapEyeMapper {
    RemapEyeMapper::new(request).unwrap()
}

#[track_caller]
fn assert_same_position(expected: RemapSourcePosition, actual: RemapSourcePosition) {
    assert_equal_tolerance(expected.x_pixel_index, actual.x_pixel_index, POSITION_TOLERANCE_PIXELS);
    assert_equal_tolerance(expected.y_pixel_index, actual.y_pixel_index, POSITION_TOLERANCE_PIXELS);
    assert_equal_precision(expected.opacity, actual.opacity, 9);
}

#[test]
fn every_output_pixel_centre_maps_where_the_lens_model_says() {
    for eye in [ViewerEye::Left, ViewerEye::Right] {
        let model = per_unit_39mm();
        let mapper = mapper(&request(model.clone(), eye));
        let mut compared = 0;

        for row in (0..EYE_SIZE).step_by(7) {
            for column in (0..EYE_SIZE).step_by(7) {
                // The pixel-centre convention, written independently of the engine:
                // pixel k covers the angles from k to k+1 of N equal steps across 180 degrees.
                let longitude_degrees = ((f64::from(column) + 0.5) / f64::from(EYE_SIZE) * 180.0) - 90.0;
                let latitude_degrees = 90.0 - ((f64::from(row) + 0.5) / f64::from(EYE_SIZE) * 180.0);
                let expected = model.project_to_source(eye, longitude_degrees, latitude_degrees);

                let actual = mapper.locate(f64::from(column), f64::from(row));

                assert_equal_tolerance(expected.x_pixel_index(), actual.x_pixel_index, POSITION_TOLERANCE_PIXELS);
                assert_equal_tolerance(expected.y_pixel_index(), actual.y_pixel_index, POSITION_TOLERANCE_PIXELS);
                assert_equal_precision(expected.field_angle_degrees, actual.field_angle_degrees, 9);
                compared += 1;
            }
        }

        assert!(compared > 5000);
    }
}

#[test]
fn sample_position_is_a_pixel_index_half_a_pixel_below_the_frame_coordinate() {
    // Looking exactly along the lens axis gives the optical centre.
    let model = design_39mm();
    let mapper =
        mapper(&RemapEyeRequest { eye_rotation: Some(Rotation::NONE), ..request(model.clone(), ViewerEye::Left) });

    let centre = mapper.locate(column_at_longitude(0.0, EYE_SIZE), row_at_latitude(0.0, EYE_SIZE));

    assert_equal_tolerance(model.left_eye.center_x_pixels - 0.5, centre.x_pixel_index, POSITION_TOLERANCE_PIXELS);
    assert_equal_tolerance(model.left_eye.center_y_pixels - 0.5, centre.y_pixel_index, POSITION_TOLERANCE_PIXELS);
    assert_equal_precision(0.0, centre.field_angle_degrees, 6);
}

#[test]
fn left_eye_reads_the_right_half_of_the_frame_and_up_is_up() {
    let model = per_unit_39mm();
    let left = mapper(&request(model.clone(), ViewerEye::Left));
    let right = mapper(&request(model.clone(), ViewerEye::Right));
    let middle = (f64::from(EYE_SIZE) / 2.0) - 0.5;

    assert!(left.locate(middle, middle).x_pixel_index > f64::from(model.frame_width_pixels) / 2.0);
    assert!(right.locate(middle, middle).x_pixel_index < f64::from(model.frame_width_pixels) / 2.0);

    // Further right in the output = further right in the source; higher in the output = higher (smaller row) in the source.
    assert!(left.locate(middle + 50.0, middle).x_pixel_index > left.locate(middle, middle).x_pixel_index);
    assert!(left.locate(middle, middle - 50.0).y_pixel_index < left.locate(middle, middle).y_pixel_index);
}

#[test]
fn positive_yaw_looks_right_content_moves_left() {
    // With a yaw of +10 degrees every output pixel shows what the pixel
    // 10 degrees further right showed before: the content moved left.
    let turned = mapper(&neutral_request(Rotation::new(10.0, 0.0, 0.0)));
    let straight = mapper(&neutral_request(Rotation::NONE));
    let ten_degrees_in_columns = 10.0 * f64::from(EYE_SIZE) / 180.0;

    for (column, row) in [(256.0, 256.0), (100.0, 140.0), (300.0, 400.0), (60.0, 256.0)] {
        assert_same_position(straight.locate(column + ten_degrees_in_columns, row), turned.locate(column, row));
    }

    // Stated on the picture itself: the scene point that sits in the
    // middle of the unturned output is found 10 degrees left of the middle.
    let middle = (f64::from(EYE_SIZE) / 2.0) - 0.5;
    assert_same_position(straight.locate(middle, middle), turned.locate(middle - ten_degrees_in_columns, middle));
}

#[test]
fn positive_pitch_looks_up_content_moves_down() {
    // On the central meridian a pitch simply adds to the latitude.
    let turned = mapper(&neutral_request(Rotation::new(0.0, 10.0, 0.0)));
    let straight = mapper(&neutral_request(Rotation::NONE));
    let ten_degrees_in_rows = 10.0 * f64::from(EYE_SIZE) / 180.0;
    let middle_column = (f64::from(EYE_SIZE) / 2.0) - 0.5;

    for row in [256.0, 150.0, 330.0] {
        // The pixel shows what was 10 degrees higher (10 degrees of rows further up).
        assert_same_position(straight.locate(middle_column, row - ten_degrees_in_rows), turned.locate(middle_column, row));
    }
}

#[test]
fn positive_roll_turns_the_picture_clockwise() {
    // After a quarter turn clockwise, what was above the centre is to the right of it.
    let turned = mapper(&neutral_request(Rotation::new(0.0, 0.0, 90.0)));
    let straight = mapper(&neutral_request(Rotation::NONE));
    let middle = (f64::from(EYE_SIZE) / 2.0) - 0.5;
    let thirty_degrees = 30.0 * f64::from(EYE_SIZE) / 180.0;

    assert_same_position(straight.locate(middle, middle - thirty_degrees), turned.locate(middle + thirty_degrees, middle));
    assert_same_position(straight.locate(middle - thirty_degrees, middle), turned.locate(middle, middle - thirty_degrees));
}

#[test]
fn horizon_yaw_is_applied_before_pitch() {
    // Head turns 30 degrees right, then nods 20 degrees up: the middle of
    // the picture shows longitude 30, latitude 20 of the unturned view.
    let turned = mapper(&neutral_request(Rotation::new(30.0, 20.0, 0.0)));
    let straight = mapper(&neutral_request(Rotation::NONE));
    let middle = (f64::from(EYE_SIZE) / 2.0) - 0.5;

    assert_same_position(
        straight.locate(column_at_longitude(30.0, EYE_SIZE), row_at_latitude(20.0, EYE_SIZE)),
        turned.locate(middle, middle),
    );
}

#[test]
fn horizon_acts_on_the_output_direction_first_then_the_eye_rotation() {
    // Horizon: look 10 degrees up. Eye: turned 5 degrees right. The
    // centre ray is first raised to latitude 10, then swung about the
    // vertical axis, which changes only its longitude: (5, 10).
    // In the other order the result would be about (5.08, 9.96).
    let request = RemapEyeRequest {
        eye_rotation: Some(Rotation::new(5.0, 0.0, 0.0)),
        horizon: Rotation::new(0.0, 10.0, 0.0),
        ..request(design_39mm(), ViewerEye::Left)
    };
    let combined = mapper(&request);
    let straight = mapper(&neutral_request(Rotation::NONE));
    let middle = (f64::from(EYE_SIZE) / 2.0) - 0.5;

    assert_same_position(
        straight.locate(column_at_longitude(5.0, EYE_SIZE), row_at_latitude(10.0, EYE_SIZE)),
        combined.locate(middle, middle),
    );
}

#[test]
fn eye_rotation_null_means_the_factory_angles_and_a_value_replaces_them() {
    let model = per_unit_39mm();
    let right_eye = model.right_eye;
    let factory = mapper(&request(model.clone(), ViewerEye::Right));
    let same_explicitly = mapper(&RemapEyeRequest {
        eye_rotation: Some(Rotation::new(right_eye.yaw_degrees, right_eye.pitch_degrees, right_eye.roll_degrees)),
        ..request(model.clone(), ViewerEye::Right)
    });
    let replaced = mapper(&RemapEyeRequest { eye_rotation: Some(Rotation::NONE), ..request(model, ViewerEye::Right) });

    assert_same_position(factory.locate(200.0, 300.0), same_explicitly.locate(200.0, 300.0));

    // Factory pitch +0.502 degrees = the lens looks up = it samples higher (smaller row index) than an unrotated eye.
    assert!(factory.locate(256.0, 256.0).y_pixel_index < replaced.locate(256.0, 256.0).y_pixel_index - 3.0);
}

#[test]
fn centre_shift_moves_every_sample_position_right_and_down() {
    let request = request(per_unit_39mm(), ViewerEye::Right);
    let plain = mapper(&request);
    let shifted =
        mapper(&RemapEyeRequest { center_shift_x_pixels: 14.0625, center_shift_y_pixels: -2.5, ..request.clone() });

    for (column, row) in [(256.0, 256.0), (120.0, 300.0), (400.0, 180.0)] {
        let before = plain.locate(column, row);
        let after = shifted.locate(column, row);
        assert_equal_tolerance(before.x_pixel_index + 14.0625, after.x_pixel_index, POSITION_TOLERANCE_PIXELS);
        assert_equal_tolerance(before.y_pixel_index - 2.5, after.y_pixel_index, POSITION_TOLERANCE_PIXELS);
    }
}

#[test]
fn requests_that_cannot_be_mapped_are_refused() {
    let good = request(design_39mm(), ViewerEye::Left);
    let refused = |request: RemapEyeRequest| RemapEyeMapper::new(&request).err().is_some_and(|error| error.is_argument());

    assert!(refused(RemapEyeRequest { output_eye_size_pixels: 0, ..good.clone() }));
    assert!(refused(RemapEyeRequest { horizon: Rotation::new(f64::NAN, 0.0, 0.0), ..good.clone() }));
    assert!(refused(RemapEyeRequest { center_shift_x_pixels: f64::INFINITY, ..good.clone() }));
    assert!(refused(RemapEyeRequest {
        lens_model: FactoryLensModel {
            frame_width_pixels: RemapSample::MAX_SOURCE_SIZE_PIXELS + 1,
            ..good.lens_model.clone()
        },
        ..good
    }));
}
