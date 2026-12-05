//! Port of src/DoubleFish.Core/Metadata/SphericalVideoBoxes.cs.
//!
//! Builds and decodes the boxes of Google's public Spherical Video V2 specification
//! (github.com/google/spatial-media, docs/spherical-video-v2-rfc.md).
//!
//! Layout written by DoubleFish, all integers big-endian:
//! ```text
//! st3d  FullBox (version 0, flags 0)
//!         uint8  stereo_mode            2 = left-right
//! sv3d  container
//!   svhd  FullBox
//!           string metadata_source      null-terminated UTF-8, name of the writing tool
//!   proj  container
//!     prhd  FullBox
//!             int32 pose_yaw_degrees    16.16 fixed point, 0
//!             int32 pose_pitch_degrees  16.16 fixed point, 0
//!             int32 pose_roll_degrees   16.16 fixed point, 0
//!     equi  FullBox
//!             uint32 projection_bounds_top     0.32 fixed point
//!             uint32 projection_bounds_bottom
//!             uint32 projection_bounds_left
//!             uint32 projection_bounds_right
//! ```
//! The `equi` bounds say how much of a FULL 360 x 180 degree equirectangular picture is missing
//! on each side, as a fraction of the full width or height. A VR180 picture covers only the front
//! half, so a quarter of the full width is missing on the left and a quarter on the right.

use super::box_header::BoxHeader;
use super::spherical_video_metadata::{SphericalVideoMetadata, StereoLayout};
use super::{box_parser, box_writer, read_i32_be, read_u32_be, Error, Result};

/// Type of the stereo layout box.
pub(crate) const STEREO_BOX_TYPE: &str = "st3d";

/// Type of the spherical video container box.
pub(crate) const SPHERICAL_BOX_TYPE: &str = "sv3d";

/// Type of the spherical video header box (holds the name of the writing tool).
pub(crate) const SPHERICAL_HEADER_BOX_TYPE: &str = "svhd";

/// Type of the projection container box.
pub(crate) const PROJECTION_BOX_TYPE: &str = "proj";

/// Type of the projection header box (holds the pose).
pub(crate) const PROJECTION_HEADER_BOX_TYPE: &str = "prhd";

/// Type of the equirectangular projection box (holds the bounds).
pub(crate) const EQUIRECTANGULAR_BOX_TYPE: &str = "equi";

/// 0.25 in unsigned 0.32 fixed point (0.25 * 2^32): a quarter of the full 360 degree width, i.e.
/// 90 degrees, cropped from one side.
pub(crate) const QUARTER_OF_FULL_WIDTH_BOUND: u32 = 0x4000_0000;

/// Text written to `svhd`. Deliberately has no version number so that re-injecting with a newer
/// build leaves a file byte-identical.
pub(crate) const METADATA_SOURCE_NAME: &str = "DoubleFish";

/// Type of a box whose real type is the 16-byte identifier that opens its payload.
pub(crate) const USER_TYPE_BOX: &str = "uuid";

const SPHERICAL_V1_USER_TYPE: [u8; 16] =
    [0xff, 0xcc, 0x82, 0x63, 0xf8, 0x55, 0x4a, 0x93, 0x88, 0x14, 0x58, 0x7a, 0x02, 0x52, 0x1f, 0xdd];

/// Version (1 byte) and flags (3 bytes) that open every FullBox here: all zero.
const FULL_BOX_VERSION_AND_FLAGS: [u8; 4] = [0; 4];

/// One "1.0" step of 16.16 fixed point, for decoding pose angles.
const FIXED_POINT_16_DOT_16_ONE: f64 = 65536.0;

/// One "1.0" step of 0.32 fixed point, for decoding bounds.
const FIXED_POINT_0_DOT_32_ONE: f64 = 4294967296.0;

/// The two boxes that mark a side-by-side half-equirectangular video as VR180, back to back
/// (`st3d` then `sv3d`), ready to be appended to a video sample entry.
pub(crate) fn build_vr180_side_by_side_boxes() -> Vec<u8> {
    build_equirectangular_boxes(StereoLayout::LeftRight, false)
}

/// Builds the stereo and spherical boxes for an equirectangular video.
pub(crate) fn build_equirectangular_boxes(stereo_layout: StereoLayout, extend_to_360: bool) -> Vec<u8> {
    let mut both = build_stereo_box(stereo_layout);
    both.extend_from_slice(&build_equirectangular_box(if extend_to_360 { 0 } else { QUARTER_OF_FULL_WIDTH_BOUND }));
    both
}

/// Builds an `st3d` box for the given layout.
pub(crate) fn build_stereo_box(layout: StereoLayout) -> Vec<u8> {
    build_box(STEREO_BOX_TYPE, &[&FULL_BOX_VERSION_AND_FLAGS, &[layout as u8]])
}

/// Builds an `sv3d` box describing an equirectangular picture that covers the front 180 x 180
/// degrees, with no extra pose rotation.
pub(crate) fn build_front_half_equirectangular_box() -> Vec<u8> {
    build_equirectangular_box(QUARTER_OF_FULL_WIDTH_BOUND)
}

/// Builds the track-level Spherical Video V1 companion for a packed stereo 360° movie.
pub(crate) fn build_stereo_360_v1_box(coded_width: i32, coded_height: i32) -> Vec<u8> {
    // Canon writes the full packed raster size in both fields, including half-height packing.
    let xml = format!(
        "<?xml version=\"1.0\"?>\n\
         <rdf:SphericalVideo xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" xmlns:GSpherical=\"http://ns.google.com/videos/1.0/spherical/\">\n\
         \x20 <GSpherical:Spherical>true</GSpherical:Spherical>\n\
         \x20 <GSpherical:Stitched>true</GSpherical:Stitched>\n\
         \x20 <GSpherical:StitchingSoftware>{METADATA_SOURCE_NAME}</GSpherical:StitchingSoftware>\n\
         \x20 <GSpherical:ProjectionType>equirectangular</GSpherical:ProjectionType>\n\
         \x20 <GSpherical:StereoMode>top-bottom</GSpherical:StereoMode>\n\
         \x20 <GSpherical:FullPanoWidthPixels>{coded_width}</GSpherical:FullPanoWidthPixels>\n\
         \x20 <GSpherical:FullPanoHeightPixels>{coded_height}</GSpherical:FullPanoHeightPixels>\n\
         \x20 <GSpherical:CroppedAreaImageWidthPixels>{coded_width}</GSpherical:CroppedAreaImageWidthPixels>\n\
         \x20 <GSpherical:CroppedAreaImageHeightPixels>{coded_height}</GSpherical:CroppedAreaImageHeightPixels>\n\
         \x20 <GSpherical:CroppedAreaLeftPixels>0</GSpherical:CroppedAreaLeftPixels>\n\
         \x20 <GSpherical:CroppedAreaTopPixels>0</GSpherical:CroppedAreaTopPixels>\n\
         </rdf:SphericalVideo>"
    );
    build_box(USER_TYPE_BOX, &[&SPHERICAL_V1_USER_TYPE, xml.as_bytes()])
}

/// True when the payload of a `uuid` box opens with the Spherical Video V1 identifier.
pub(crate) fn is_spherical_v1(payload: &[u8]) -> bool {
    payload.starts_with(&SPHERICAL_V1_USER_TYPE)
}

fn build_equirectangular_box(horizontal_bound: u32) -> Vec<u8> {
    let metadata_source = format!("{METADATA_SOURCE_NAME}\0");
    let header_box = build_box(SPHERICAL_HEADER_BOX_TYPE, &[&FULL_BOX_VERSION_AND_FLAGS, metadata_source.as_bytes()]);

    let zero_pose = [0_u8; 12]; // yaw, pitch, roll: three int32 zeros
    let projection_header_box = build_box(PROJECTION_HEADER_BOX_TYPE, &[&FULL_BOX_VERSION_AND_FLAGS, &zero_pose]);

    let mut bounds = [0_u8; 16];
    bounds[0..4].copy_from_slice(&0_u32.to_be_bytes()); // top
    bounds[4..8].copy_from_slice(&0_u32.to_be_bytes()); // bottom
    bounds[8..12].copy_from_slice(&horizontal_bound.to_be_bytes()); // left
    bounds[12..16].copy_from_slice(&horizontal_bound.to_be_bytes()); // right
    let equirectangular_box = build_box(EQUIRECTANGULAR_BOX_TYPE, &[&FULL_BOX_VERSION_AND_FLAGS, &bounds]);

    let projection_box = build_box(PROJECTION_BOX_TYPE, &[&projection_header_box, &equirectangular_box]);
    build_box(SPHERICAL_BOX_TYPE, &[&header_box, &projection_box])
}

/// [`box_writer::build_box`] for the box types of this file, all of which are four characters.
fn build_box(box_type: &str, payload_parts: &[&[u8]]) -> Vec<u8> {
    box_writer::build_box(box_type, payload_parts).expect("the box types written here are four characters")
}

/// Decodes whichever of `st3d` and `sv3d` are among the given child boxes of a video sample entry.
///
/// * `buffer`: buffer the child headers index into.
/// * `sample_entry_children`: child boxes of the video sample entry.
/// * `sample_entry_type`: type of the sample entry, copied into the result.
pub(crate) fn decode(buffer: &[u8], sample_entry_children: &[BoxHeader], sample_entry_type: &str) -> Result<SphericalVideoMetadata> {
    let mut metadata = SphericalVideoMetadata { sample_entry_type: sample_entry_type.to_string(), ..SphericalVideoMetadata::default() };

    for &child in sample_entry_children {
        if child.box_type == STEREO_BOX_TYPE {
            let payload = require_payload(buffer, child, 5)?;
            metadata.stereo_mode_code = Some(i32::from(payload[4]));
        } else if child.box_type == SPHERICAL_BOX_TYPE {
            metadata.has_spherical_box = true;
            decode_spherical_box(buffer, child, &mut metadata)?;
        }
    }

    Ok(metadata)
}

fn decode_spherical_box(buffer: &[u8], spherical_box: BoxHeader, metadata: &mut SphericalVideoMetadata) -> Result<()> {
    for child in box_parser::read_children(buffer, spherical_box)? {
        if child.box_type == SPHERICAL_HEADER_BOX_TYPE {
            let mut text = &require_payload(buffer, child, 4)?[4..];
            if let Some(terminator_index) = text.iter().position(|&byte| byte == 0) {
                text = &text[..terminator_index];
            }

            metadata.metadata_source = Some(String::from_utf8_lossy(text).into_owned());
        } else if child.box_type == PROJECTION_BOX_TYPE {
            decode_projection_box(buffer, child, metadata)?;
        }
    }

    Ok(())
}

fn decode_projection_box(buffer: &[u8], projection_box: BoxHeader, metadata: &mut SphericalVideoMetadata) -> Result<()> {
    for child in box_parser::read_children(buffer, projection_box)? {
        if child.box_type == PROJECTION_HEADER_BOX_TYPE {
            let payload = require_payload(buffer, child, 16)?;
            metadata.pose_yaw_degrees = f64::from(read_i32_be(&payload[4..])) / FIXED_POINT_16_DOT_16_ONE;
            metadata.pose_pitch_degrees = f64::from(read_i32_be(&payload[8..])) / FIXED_POINT_16_DOT_16_ONE;
            metadata.pose_roll_degrees = f64::from(read_i32_be(&payload[12..])) / FIXED_POINT_16_DOT_16_ONE;
        } else if child.box_type == EQUIRECTANGULAR_BOX_TYPE {
            let payload = require_payload(buffer, child, 20)?;
            metadata.projection_type = Some(child.box_type.to_string());
            metadata.bounds_top_fraction = Some(f64::from(read_u32_be(&payload[4..])) / FIXED_POINT_0_DOT_32_ONE);
            metadata.bounds_bottom_fraction = Some(f64::from(read_u32_be(&payload[8..])) / FIXED_POINT_0_DOT_32_ONE);
            metadata.bounds_left_fraction = Some(f64::from(read_u32_be(&payload[12..])) / FIXED_POINT_0_DOT_32_ONE);
            metadata.bounds_right_fraction = Some(f64::from(read_u32_be(&payload[16..])) / FIXED_POINT_0_DOT_32_ONE);
        } else if metadata.projection_type.is_none() {
            // Another projection kind of the specification ("cbmp" cube map, "mshp" mesh): report its type only.
            metadata.projection_type = Some(child.box_type.to_string());
        }
    }

    Ok(())
}

fn require_payload(buffer: &[u8], header: BoxHeader, minimum_size_bytes: i32) -> Result<&[u8]> {
    if header.payload_size_bytes() < i64::from(minimum_size_bytes) {
        return Err(Error::InvalidData(format!(
            "The '{}' box is too short: {} payload bytes, expected at least {minimum_size_bytes}.",
            header.box_type,
            header.payload_size_bytes()
        )));
    }

    Ok(box_parser::slice_payload(buffer, header))
}
