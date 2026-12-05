//! Port of tests/DoubleFish.Core.Tests/Remap/RemapMaskAndPlanTests.cs.

use super::remap_test_support::{assert_in_range, column_at_longitude, design_39mm, design_52mm, per_unit_39mm, row_at_latitude};
use crate::api::{FactoryLensModel, Rotation, ViewerEye};
use crate::remap::remap_eye_mapper::RemapEyeMapper;
use crate::remap::remap_eye_request::RemapEyeRequest;
use crate::remap::remap_map_builder;
use crate::remap::remap_mask::{self, RemapMaskMode};
use crate::remap::remap_sample::{RemapSample, RemapSourcePosition};
use crate::remap::theater_geometry::TheaterGeometry;
use crate::remap::Error;
use crate::support::test_support::assert_equal_precision;
use crate::{CancellationToken, CancellationTokenSource};

const EYE_SIZE: i32 = 512;

fn neutral_mapper(model: FactoryLensModel, mode: RemapMaskMode, hide_neighbour: bool) -> RemapEyeMapper {
    RemapEyeMapper::new(&RemapEyeRequest {
        eye_rotation: Some(Rotation::NONE),
        mask_mode: mode,
        hide_neighbour_lens: hide_neighbour,
        ..RemapEyeRequest::new(model, ViewerEye::Left, EYE_SIZE)
    })
    .unwrap()
}

fn opacity_at(mapper: &RemapEyeMapper, longitude_degrees: f64, latitude_degrees: f64) -> f64 {
    mapper
        .locate(column_at_longitude(longitude_degrees, EYE_SIZE), row_at_latitude(latitude_degrees, EYE_SIZE))
        .opacity
}

fn none() -> CancellationToken {
    CancellationToken::none()
}

#[test]
fn feathered_mask_140_degree_lens_fades_from_68_to_70_degrees() {
    for (field_angle_degrees, expected_opacity) in
        [(0.0, 1.0), (67.9, 1.0), (68.5, 0.75), (69.0, 0.5), (69.5, 0.25), (70.0, 0.0), (72.0, 0.0)]
    {
        let mapper = neutral_mapper(design_39mm(), RemapMaskMode::Feathered, false);

        // The mask is round: the same opacity to the right, to the left, above and below the axis.
        assert_equal_precision(expected_opacity, opacity_at(&mapper, field_angle_degrees, 0.0), 6);
        assert_equal_precision(expected_opacity, opacity_at(&mapper, -field_angle_degrees, 0.0), 6);
        assert_equal_precision(expected_opacity, opacity_at(&mapper, 0.0, field_angle_degrees), 6);
        assert_equal_precision(expected_opacity, opacity_at(&mapper, 0.0, -field_angle_degrees), 6);
    }
}

#[test]
fn rf52_circular_theater_fades_only_when_the_lens_mask_is_enabled() {
    let lens = design_52mm();
    let theater = TheaterGeometry::new(320, 360, true, &lens.lens_name);
    let unmasked = neutral_mapper(lens.clone(), RemapMaskMode::None, false);
    let masked = neutral_mapper(lens, RemapMaskMode::Feathered, false);

    let edge = theater.locate(&unmasked, 0, 180);
    let faded_edge = theater.locate(&masked, 0, 180);
    assert_eq!(1.0, edge.opacity);
    assert_eq!(edge, RemapSourcePosition { opacity: 1.0, ..faded_edge });
    assert_equal_precision(0.042686855073, faded_edge.opacity, 11);
    assert_eq!(0.0, theater.locate(&unmasked, 160, 0).opacity);
    assert_eq!(0.0, theater.locate(&masked, 160, 0).opacity);
}

#[test]
fn stabilization_can_move_the_mask_without_moving_the_sample_position() {
    let request = RemapEyeRequest {
        eye_rotation: Some(Rotation::NONE),
        stabilization: Rotation::new(-1.0, 0.0, 0.0),
        mask_mode: RemapMaskMode::Feathered,
        ..RemapEyeRequest::new(design_39mm(), ViewerEye::Left, EYE_SIZE)
    };
    let column = column_at_longitude(69.0, EYE_SIZE);
    let row = row_at_latitude(0.0, EYE_SIZE);

    let fixed_mask = RemapEyeMapper::new(&request).unwrap().locate(column, row);
    let shifted_mask =
        RemapEyeMapper::new(&RemapEyeRequest { mask_stabilization: Rotation::new(2.0, 0.0, 0.0), ..request.clone() })
            .unwrap()
            .locate(column, row);

    assert_eq!(RemapSourcePosition { opacity: 0.0, ..fixed_mask }, shifted_mask);
    assert_equal_precision(0.5, fixed_mask.opacity, 6);
}

#[test]
fn stabilized_neighbour_lens_fade_follows_the_sample_ray() {
    for eye in [ViewerEye::Left, ViewerEye::Right] {
        let request = RemapEyeRequest {
            eye_rotation: Some(Rotation::NONE),
            stabilization: Rotation::new(1.0, 0.0, 0.0),
            mask_stabilization: Rotation::new(-3.0, 0.0, 0.0),
            mask_mode: RemapMaskMode::Feathered,
            hide_neighbour_lens: true,
            ..RemapEyeRequest::new(design_52mm(), eye, EYE_SIZE)
        };

        let position = RemapEyeMapper::new(&request).unwrap().locate(487.0, 255.0);
        let shifted_mask = RemapEyeMapper::new(&RemapEyeRequest {
            mask_stabilization: Rotation::new(-7.0, 0.0, 0.0),
            ..request.clone()
        })
        .unwrap()
        .locate(487.0, 255.0);
        let shifted_picture =
            RemapEyeMapper::new(&RemapEyeRequest { stabilization: Rotation::new(0.5, 0.0, 0.0), ..request.clone() })
                .unwrap()
                .locate(487.0, 255.0);

        // Native RF 5.2mm ray projection at this pixel, away from the radial feather.
        assert_equal_precision(0.663454476262, position.opacity, 11);
        assert_eq!(position, shifted_mask);
        assert!(shifted_picture.opacity > position.opacity);
    }
}

#[test]
fn feathered_mask_is_measured_from_the_lens_axis_also_on_a_diagonal() {
    let mapper = neutral_mapper(design_39mm(), RemapMaskMode::Feathered, false);

    // Longitude 50, latitude 55: the angle from the axis is acos(cos 50 x cos 55) = 68.37 degrees.
    let position = mapper.locate(column_at_longitude(50.0, EYE_SIZE), row_at_latitude(55.0, EYE_SIZE));

    assert_equal_precision(68.37, position.field_angle_degrees, 2);
    assert_equal_precision((70.0 - position.field_angle_degrees) / 2.0, position.opacity, 9);
}

#[test]
fn hard_mask_cuts_at_half_the_field_of_view() {
    let mapper = neutral_mapper(design_39mm(), RemapMaskMode::HardEdge, false);

    assert_eq!(1.0, opacity_at(&mapper, 69.99, 0.0));
    assert_eq!(0.0, opacity_at(&mapper, 70.01, 0.0));
    assert_eq!(1.0, opacity_at(&mapper, 0.0, -69.99));
    assert_eq!(0.0, opacity_at(&mapper, 0.0, -70.01));
}

#[test]
fn no_mask_shows_everything_the_model_covers_but_nothing_beyond() {
    let mapper = neutral_mapper(design_39mm(), RemapMaskMode::None, false);

    // The model is defined up to (140 + 8) / 2 = 74 degrees.
    assert_eq!(1.0, opacity_at(&mapper, 73.9, 0.0));
    assert_eq!(0.0, opacity_at(&mapper, 74.1, 0.0));
}

#[test]
fn feathered_mask_190_degree_lens_fades_from_93_to_95_degrees_beyond_the_half_sphere_of_the_output() {
    // The output only reaches 90 degrees; turn the view to bring the lens's edge into it.
    let mapper = RemapEyeMapper::new(&RemapEyeRequest {
        eye_rotation: Some(Rotation::NONE),
        horizon: Rotation::new(0.0, 30.0, 0.0),
        mask_mode: RemapMaskMode::Feathered,
        ..RemapEyeRequest::new(design_52mm(), ViewerEye::Left, EYE_SIZE)
    })
    .unwrap();

    // On the central meridian the angle from the lens axis is latitude + 30.
    assert_equal_precision(1.0, opacity_at(&mapper, 0.0, 62.9), 6);
    assert_equal_precision(0.5, opacity_at(&mapper, 0.0, 64.0), 6);
    assert_equal_precision(0.0, opacity_at(&mapper, 0.0, 65.1), 6);
}

#[test]
fn neighbour_lens_mask_fades_sideways_between_81_point_7_and_83_point_7_degrees() {
    // 81 / 90 = 0.900, before the fade starts at 0.908; 82.71 / 90 = 0.919, the middle of the
    // fade; 84 / 90 = 0.933, past the end at 0.930.
    for (sideways_degrees, expected_opacity) in [(81.0, 1.0), (82.71, 0.5), (84.0, 0.0)] {
        let mapper = neutral_mapper(design_52mm(), RemapMaskMode::Feathered, true);

        assert_equal_precision(expected_opacity, opacity_at(&mapper, sideways_degrees, 0.0), 3);
        assert_equal_precision(expected_opacity, opacity_at(&mapper, -sideways_degrees, 0.0), 3);
    }
}

#[test]
fn neighbour_lens_mask_is_sideways_only_and_only_when_asked() {
    let hiding = neutral_mapper(design_52mm(), RemapMaskMode::Feathered, true);
    let showing = neutral_mapper(design_52mm(), RemapMaskMode::Feathered, false);
    let unmasked = neutral_mapper(design_52mm(), RemapMaskMode::None, true);

    // Straight up, 88 degrees off axis: nothing sideways about it.
    assert_equal_precision(1.0, opacity_at(&hiding, 0.0, 88.0), 6);

    // 86 degrees to the side: hidden only on request, and never without a mask.
    assert_equal_precision(0.0, opacity_at(&hiding, 86.0, 0.0), 6);
    assert_equal_precision(1.0, opacity_at(&showing, 86.0, 0.0), 6);
    assert_equal_precision(1.0, opacity_at(&unmasked, 86.0, 0.0), 6);
}

#[test]
fn only_a_lens_wider_than_a_half_sphere_sees_its_neighbour() {
    assert!(remap_mask::lens_sees_its_neighbour(&design_52mm()));
    assert!(!remap_mask::lens_sees_its_neighbour(&design_39mm()));
}

#[test]
fn mask_stays_with_the_lens_when_the_horizon_turns() {
    // Yaw 10 degrees: the lens axis now appears 10 degrees left of the output centre, and the fade with it.
    let mapper = RemapEyeMapper::new(&RemapEyeRequest {
        eye_rotation: Some(Rotation::NONE),
        horizon: Rotation::new(10.0, 0.0, 0.0),
        ..RemapEyeRequest::new(design_39mm(), ViewerEye::Left, EYE_SIZE)
    })
    .unwrap();

    assert_equal_precision(0.5, opacity_at(&mapper, 59.0, 0.0), 6);
    assert_equal_precision(0.5, opacity_at(&mapper, -79.0, 0.0), 6);
}

#[test]
fn positions_off_the_source_frame_are_black() {
    // The RF 5.2mm circle on a 16:9 frame: at 190 degrees it is taller than the frame.
    let mapper = neutral_mapper(design_52mm(), RemapMaskMode::None, false);
    let model = design_52mm();

    let mut found_off_frame = false;
    let mut latitude = 0.0;
    while latitude < 90.0 {
        let position = mapper.locate(column_at_longitude(0.0, EYE_SIZE), row_at_latitude(latitude, EYE_SIZE));
        let on_frame =
            position.y_pixel_index >= -0.5 && position.y_pixel_index <= f64::from(model.frame_height_pixels) - 0.5;
        assert_eq!(if on_frame { 1.0 } else { 0.0 }, position.opacity);
        found_off_frame |= !on_frame;
        latitude += 0.5;
    }

    // If this lens ever fits the frame entirely, the loop above tested nothing: use a shift instead.
    if !found_off_frame {
        let pushed_off = RemapEyeMapper::new(&RemapEyeRequest {
            mask_mode: RemapMaskMode::None,
            center_shift_y_pixels: 3000.0,
            ..RemapEyeRequest::new(model, ViewerEye::Left, EYE_SIZE)
        })
        .unwrap();
        assert_eq!(0.0, opacity_at(&pushed_off, 0.0, -60.0));
    }
}

#[test]
fn sample_is_eight_bytes() {
    assert_eq!(8, std::mem::size_of::<RemapSample>());

    // The layout the GPU kernels read: column, row, phase x, phase y, opacity.
    let sample = RemapSample { source_column: 0x0102, source_row: -2, phase_x: 3, phase_y: 4, opacity_of_65535: 0x0506 };
    if cfg!(target_endian = "little") {
        assert_eq!(&[0x02, 0x01, 0xFE, 0xFF, 3, 4, 0x06, 0x05], RemapSample::as_bytes(&[sample]));
    }
}

#[test]
fn pack_rounds_to_the_nearest_256th_of_a_pixel() {
    // 10.999 rounds up into the next pixel.
    for (pixel_index, expected_pixel, expected_phase) in
        [(-0.5, -1, 128), (0.0, 0, 0), (10.25, 10, 64), (10.999, 11, 0), (3839.5, 3839, 128)]
    {
        let sample = RemapSample::pack(&RemapSourcePosition::new(pixel_index, pixel_index, 1.0, 0.0)).unwrap();

        assert_eq!(expected_pixel, sample.source_column);
        assert_eq!(expected_phase, sample.phase_x);
        assert_eq!(expected_pixel, sample.source_row);
        assert_eq!(expected_phase, sample.phase_y);
        assert_eq!(RemapSample::FULL_OPACITY, sample.opacity_of_65535);
        assert_in_range(
            (sample.x_pixel_index() - pixel_index).abs(),
            0.0,
            0.5 / f64::from(RemapSample::PHASE_STEPS_PER_PIXEL),
        );
    }
}

#[test]
fn plan_holds_the_mappers_positions_to_within_the_stored_precision() {
    for eye in [ViewerEye::Left, ViewerEye::Right] {
        let request = RemapEyeRequest {
            horizon: Rotation::new(1.5, -0.7, 0.4),
            ..RemapEyeRequest::new(per_unit_39mm(), eye, EYE_SIZE)
        };
        let mapper = RemapEyeMapper::new(&request).unwrap();

        let plan = remap_map_builder::build(&request, 0, &none()).unwrap();

        let stored_precision_pixels = (0.5 / f64::from(RemapSample::PHASE_STEPS_PER_PIXEL)) + 1e-9;
        let stored_opacity_precision = (0.5 / f64::from(RemapSample::FULL_OPACITY)) + 1e-9;
        let mut lit: i64 = 0;
        for row in 0..EYE_SIZE {
            for column in 0..EYE_SIZE {
                let exact = mapper.locate(f64::from(column), f64::from(row));
                let Some(sample) = plan.try_get_sample(column, row as usize) else {
                    assert_in_range(exact.opacity, 0.0, stored_opacity_precision);
                    continue;
                };

                lit += 1;
                assert_in_range((sample.x_pixel_index() - exact.x_pixel_index).abs(), 0.0, stored_precision_pixels);
                assert_in_range((sample.y_pixel_index() - exact.y_pixel_index).abs(), 0.0, stored_precision_pixels);
                assert_in_range((sample.opacity() - exact.opacity).abs(), 0.0, stored_opacity_precision);
            }
        }

        // A 70 degree cone lights a little over half of the 180 x 180 degree square (it widens towards the poles).
        let lit_fraction = lit as f64 / f64::from(EYE_SIZE * EYE_SIZE);
        assert_in_range(lit_fraction, 0.50, 0.54);
        assert_eq!(EYE_SIZE, plan.output_eye_size_pixels());
        assert_eq!(3840, plan.source_width_pixels());
        assert_eq!(2160, plan.source_height_pixels());
        assert_eq!(eye, plan.eye());
    }
}

#[test]
fn plan_stores_only_the_lit_stretch_of_each_row() {
    let plan = remap_map_builder::build(&RemapEyeRequest::new(design_39mm(), ViewerEye::Left, EYE_SIZE), 0, &none()).unwrap();
    let eye_size = EYE_SIZE as usize;

    // 20 degrees of black above the picture: the top rows are empty.
    assert!(plan.get_row(0).samples.is_empty());
    assert!(plan.get_row(eye_size - 1).samples.is_empty());

    let middle = plan.get_row(eye_size / 2);
    assert_ne!(0, middle.samples[0].opacity_of_65535);
    assert_ne!(0, middle.samples[middle.samples.len() - 1].opacity_of_65535);

    // The picture ends 70 degrees from the centre: 20 degrees = 56.9 columns of black on each side.
    assert!((56..=58).contains(&middle.first_column));
    assert!((EYE_SIZE - 58..=EYE_SIZE - 56).contains(&middle.end_column()));
    assert!(plan.try_get_sample(10, eye_size / 2).is_none());
    assert!(plan.try_get_sample(EYE_SIZE / 2, eye_size / 2).is_some());

    assert_eq!(plan.stored_sample_count() * 8, plan.memory_bytes());
    assert!((1..=(f64::from(EYE_SIZE * EYE_SIZE * 8) * 0.55) as i64).contains(&plan.memory_bytes()));
}

#[test]
fn plan_is_the_same_whatever_the_number_of_threads() {
    let request = RemapEyeRequest {
        horizon: Rotation::new(-3.0, 2.0, 1.0),
        ..RemapEyeRequest::new(per_unit_39mm(), ViewerEye::Right, EYE_SIZE)
    };

    let one_thread = remap_map_builder::build(&request, 1, &none()).unwrap();
    let many_threads = remap_map_builder::build(&request, 8, &none()).unwrap();
    let pool_default = remap_map_builder::build(&request, 0, &none()).unwrap();

    for other in [&many_threads, &pool_default] {
        assert_eq!(one_thread.stored_sample_count(), other.stored_sample_count());
        for row in 0..EYE_SIZE as usize {
            let expected = one_thread.get_row(row);
            let actual = other.get_row(row);
            assert_eq!(expected.first_column, actual.first_column);
            assert!(
                RemapSample::as_bytes(&expected.samples) == RemapSample::as_bytes(&actual.samples),
                "Row {row} differs between thread counts."
            );
        }
    }
}

#[test]
fn build_can_be_cancelled() {
    let cancelled = CancellationTokenSource::new();
    cancelled.cancel();
    let request = RemapEyeRequest::new(design_39mm(), ViewerEye::Left, EYE_SIZE);

    assert!(matches!(remap_map_builder::build(&request, 0, &cancelled.token()), Err(Error::OperationCanceled)));
}
