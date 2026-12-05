//! Port of tests/DoubleFish.Core.Tests/FFmpeg/ManagedCinemaRawRouteTests.cs.

use crate::api::{MediaInfo, Rational, RawColorSpace, RawDevelopmentSettings};
use crate::ffmpeg::cinema_raw_full_development_session;
use crate::TimeSpan;

fn r5c() -> MediaInfo {
    MediaInfo {
        path: "test.CRM".to_string(),
        width: 8192,
        height: 4320,
        frame_rate: Rational::new(60000, 1001),
        duration: TimeSpan::ZERO,
        pixel_format: String::new(),
        video_codec: "craw".to_string(),
        bit_depth: 12,
        has_audio: false,
        ..MediaInfo::default()
    }
}

#[test]
fn all_offered_looks_can_run_with_optics_and_detail() {
    for color_space in [RawColorSpace::CinemaGamut, RawColorSpace::Bt709, RawColorSpace::Bt2020, RawColorSpace::DciP3] {
        for &gamma in RawDevelopmentSettings::get_gamma_choices(color_space) {
            let settings = RawDevelopmentSettings {
                color_space,
                gamma,
                correct_peripheral_illumination: true,
                sharpness_enabled: true,
                sharpness_strength: 9,
                noise_reduction: 1,
                ..RawDevelopmentSettings::default()
            };
            assert!(RawDevelopmentSettings::is_gamma_available(color_space, gamma));
            assert!(cinema_raw_full_development_session::can_consider(&r5c(), &settings));
        }
    }
}
