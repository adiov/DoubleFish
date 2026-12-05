//! Port of tests/DoubleFish.Core.Tests/Color/HdrProfileLutTests.cs.

use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state;
use crate::color::raw_profile_lut::test_support::{assert_distance, r5c_output, sample};

#[test]
fn r5c_hlg_keeps_held_signed_shadow_near_the_measured_colour() {
    let _state = test_state::shared();
    let look = r5c_output(RawColorSpace::Bt2020, RawGamma::Hlg);
    assert!(look.worker_tables().1);
    assert!(look.worker_tables().2.is_some());
    let output = sample(&look, 21218, 7685, 0);

    assert_distance(output[0], 17627, 70);
    assert_eq!(0, output[1]);
    // The HDR profiles follow the common model since 2026-11-29 (note 09, 4.10): mean node error 2804 -> 544;
    // this far-gamut shadow sits 232 codes low in blue, just above black (202 before the edge of the visible
    // colours was rebuilt from the standard observer's table, note 09, 4.16).
    assert_distance(output[2], 286, 245);
}

#[test]
fn r5c_pq_retains_red_and_blue_in_held_magenta_shadows() {
    let _state = test_state::shared();
    for (red, green, blue, measured_red, measured_blue, tolerance) in
        [(9731_u16, 6080_u16, 11306_u16, 4142, 7747, 160), (8419, 6329, 8939, 2310, 3706, 65)]
    {
        let output = sample(&r5c_output(RawColorSpace::Bt2020, RawGamma::Pq), red, green, blue);

        assert_distance(output[0], measured_red, tolerance);
        assert_eq!(0, output[1]);
        assert_distance(output[2], measured_blue, tolerance);
    }
}