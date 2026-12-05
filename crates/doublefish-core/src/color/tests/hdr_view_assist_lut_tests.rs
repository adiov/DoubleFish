//! Port of tests/DoubleFish.Core.Tests/Color/HdrViewAssistLutTests.cs.

use crate::api::BuiltInColorTransform;
use crate::color::hdr_view_assist_lut_generator;
use crate::color::matrix3x3::Vector3;
use crate::color::Error;

#[test]
fn approximates_the_held_neutral_and_chroma_samples() {
    for (transform, neutral, red, green, blue) in [
        (BuiltInColorTransform::Bt2020PqToRec709, 660, 274, 45, 311),
        (BuiltInColorTransform::Bt2020HlgToRec709, 547, 336, 53, 351),
    ] {
        // Reference Y10/Cb10/Cr10 are (502, 512, 512) and (250, 570, 560).
        // The LUT receives the corresponding post-range 10-bit RGB signal, normalized to 0–1.
        let lut = hdr_view_assist_lut_generator::generate(transform, 65).unwrap();
        assert_eq!(Vector3::new(1.0, 1.0, 1.0), lut.domain_max());
        assert_eq!(Vector3::new(0.0, 0.0, 0.0), lut.get_entry(0, 0, 0).unwrap());
        assert_near(
            lut.sample_tetrahedral(Vector3::new(512.0 / 1023.0, 512.0 / 1023.0, 512.0 / 1023.0)),
            Vector3::new(f64::from(neutral), f64::from(neutral), f64::from(neutral)),
        );
        assert_near(
            lut.sample_tetrahedral(Vector3::new(297.0 / 1023.0, 175.0 / 1023.0, 341.0 / 1023.0)),
            Vector3::new(f64::from(red), f64::from(green), f64::from(blue)),
        );
        assert_near(lut.get_entry(64, 64, 64).unwrap(), Vector3::new(1021.0, 1021.0, 1021.0));
    }
}

#[test]
fn accepts_only_the_two_hdr_transforms() {
    assert!(matches!(
        hdr_view_assist_lut_generator::generate(BuiltInColorTransform::CanonLog3Rec2020ToRec709, 33),
        Err(Error::ArgumentOutOfRange(_))
    ));
}

#[track_caller]
fn assert_near(actual: Vector3, expected_codes: Vector3) {
    const TOLERANCE: f64 = 6.0;
    for (actual, expected) in [(actual.x, expected_codes.x), (actual.y, expected_codes.y), (actual.z, expected_codes.z)] {
        let code = actual * 1023.0;
        assert!(expected - TOLERANCE <= code && code <= expected + TOLERANCE, "{code} is not within {TOLERANCE} of {expected}");
    }
}
