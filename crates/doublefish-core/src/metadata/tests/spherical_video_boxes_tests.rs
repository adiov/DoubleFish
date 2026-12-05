//! Port of tests/DoubleFish.Core.Tests/Metadata/SphericalVideoBoxesTests.cs.
//!
//! The exact bytes of the Spherical Video V2 boxes, written out by hand from the public
//! specification so the test does not share code with the builder.

use super::test_boxes;
use crate::metadata::spherical_video_metadata::StereoLayout;
use crate::metadata::{spherical_video_boxes, visual_sample_entry};

#[test]
fn stereo_box_is_a_13_byte_fullbox_with_mode_2_left_right() {
    let expected: [u8; 13] = [
        0x00, 0x00, 0x00, 0x0D, b's', b't', b'3', b'd', //
        0x00, 0x00, 0x00, 0x00, // version, flags
        0x02, // stereo_mode: left-right
    ];

    assert_eq!(expected.to_vec(), spherical_video_boxes::build_stereo_box(StereoLayout::LeftRight));
}

#[test]
fn spherical_box_holds_svhd_and_proj_with_prhd_and_equi_cropped_to_the_front_half() {
    let expected = test_boxes::concat(&[
        &[0x00, 0x00, 0x00, 0x5B],
        &test_boxes::ascii("sv3d"), // 91 bytes
        &[0x00, 0x00, 0x00, 0x17],
        &test_boxes::ascii("svhd"), // 23 bytes
        &[0; 4],
        &test_boxes::ascii("DoubleFish"),
        &[0; 1], // version+flags, name, terminator
        &[0x00, 0x00, 0x00, 0x3C],
        &test_boxes::ascii("proj"), // 60 bytes
        &[0x00, 0x00, 0x00, 0x18],
        &test_boxes::ascii("prhd"), // 24 bytes
        &[0; 4],
        &[0; 12], // version+flags, yaw/pitch/roll = 0
        &[0x00, 0x00, 0x00, 0x1C],
        &test_boxes::ascii("equi"), // 28 bytes
        &[0; 4],                    // version+flags
        &[0x00, 0x00, 0x00, 0x00],  // top
        &[0x00, 0x00, 0x00, 0x00],  // bottom
        &[0x40, 0x00, 0x00, 0x00],  // left: 0.25 in 0.32 fixed point
        &[0x40, 0x00, 0x00, 0x00],  // right
    ]);

    assert_eq!(expected, spherical_video_boxes::build_front_half_equirectangular_box());
}

#[test]
fn decode_reads_back_what_the_builder_wrote() {
    let entry = test_boxes::video_sample_entry(
        "hvc1",
        &[&test_boxes::codec_configuration(), &spherical_video_boxes::build_vr180_side_by_side_boxes()],
    );

    let (children, _) = visual_sample_entry::read_child_boxes(&entry).unwrap();
    let metadata = spherical_video_boxes::decode(&entry, &children, "hvc1").unwrap();

    assert_eq!("hvc1", metadata.sample_entry_type);
    assert_eq!(Some(StereoLayout::LeftRight), metadata.stereo());
    assert!(metadata.has_spherical_box);
    assert_eq!(Some("DoubleFish"), metadata.metadata_source.as_deref());
    assert_eq!(Some("equi"), metadata.projection_type.as_deref());
    assert_eq!(Some(0.0), metadata.bounds_top_fraction);
    assert_eq!(Some(0.0), metadata.bounds_bottom_fraction);
    assert_eq!(Some(0.25), metadata.bounds_left_fraction);
    assert_eq!(Some(0.25), metadata.bounds_right_fraction);
    assert_eq!(0.0, metadata.pose_yaw_degrees);
    assert!(metadata.is_vr180_side_by_side());
}

#[test]
fn decode_reports_foreign_values_without_calling_them_vr180() {
    let top_bottom_stereo = test_boxes::box_of("st3d", &[&[0; 4], &[1]]);
    let full_sphere = test_boxes::box_of(
        "sv3d",
        &[
            &test_boxes::box_of("svhd", &[&[0; 4], &test_boxes::ascii("Some Other Tool 1.0"), &[0; 1]]),
            &test_boxes::box_of(
                "proj",
                &[
                    &test_boxes::box_of(
                        "prhd",
                        &[&[0; 4], &test_boxes::uint32(90_u32 << 16), &test_boxes::uint32((-45_i32 << 16) as u32), &[0; 4]],
                    ),
                    &test_boxes::box_of("equi", &[&[0; 4], &[0; 16]]),
                ],
            ),
        ],
    );
    let entry = test_boxes::video_sample_entry("avc1", &[&top_bottom_stereo, &full_sphere]);

    let (children, _) = visual_sample_entry::read_child_boxes(&entry).unwrap();
    let metadata = spherical_video_boxes::decode(&entry, &children, "avc1").unwrap();

    assert_eq!(Some(StereoLayout::TopBottom), metadata.stereo());
    assert_eq!(Some("Some Other Tool 1.0"), metadata.metadata_source.as_deref());
    assert_eq!(90.0, metadata.pose_yaw_degrees);
    assert_eq!(-45.0, metadata.pose_pitch_degrees);
    assert_eq!(Some(0.0), metadata.bounds_left_fraction);
    assert!(!metadata.is_vr180_side_by_side());
}

#[test]
fn decode_of_an_untagged_entry_reports_nothing() {
    let entry = test_boxes::video_sample_entry("avc1", &[&test_boxes::codec_configuration()]);

    let (children, _) = visual_sample_entry::read_child_boxes(&entry).unwrap();
    let metadata = spherical_video_boxes::decode(&entry, &children, "avc1").unwrap();

    assert_eq!(None, metadata.stereo_mode_code);
    assert_eq!(None, metadata.stereo());
    assert!(!metadata.has_spherical_box);
    assert_eq!(None, metadata.projection_type);
    assert!(!metadata.is_vr180_side_by_side());
}
