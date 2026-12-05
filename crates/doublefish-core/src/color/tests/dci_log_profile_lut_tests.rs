//! Port of tests/DoubleFish.Core.Tests/Color/DciLogProfileLutTests.cs.

use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state;
use crate::color::raw_profile_lut::test_support::{assert_distances, r5c_output, sample};

#[test]
fn r5c_dci_log_matches_the_measured_negative_endpoint_and_neutral_axis() {
    let _state = test_state::shared();
    for (gamma, input, expected) in [
        (RawGamma::CanonLog2, 0_u16, 169_u16),
        (RawGamma::CanonLog2, 58, 198),
        (RawGamma::CanonLog2, 6080, 6080),
        (RawGamma::CanonLog3, 0, 6171),
        (RawGamma::CanonLog3, 58, 6184),
        (RawGamma::CanonLog3, 6080, 8196),
    ] {
        let table = r5c_output(RawColorSpace::DciP3, gamma);
        assert!(!table.worker_tables().1);
        assert!(table.worker_tables().2.is_none());
        let actual = sample(&table, input, input, input);

        assert_eq!(expected, actual[0]);
        assert_eq!(expected, actual[1]);
        assert_eq!(expected, actual[2]);
    }
}

#[test]
fn r5c_dci_log_approximates_a_held_shadow() {
    let _state = test_state::shared();
    for (gamma, red, green, blue, expected_red, expected_green, expected_blue) in [
        (RawGamma::CanonLog2, 13664_u16, 12102_u16, 8984_u16, 14743, 12545, 7546),
        (RawGamma::CanonLog3, 14596, 8146, 7190, 13187, 8433, 8462),
    ] {
        let actual = sample(&r5c_output(RawColorSpace::DciP3, gamma), red, green, blue);

        // Since 2026-11-29 every colour takes the rules measured on the tables (note 09, 4.6 to 4.10) instead of a
        // shadow fit made on samples like this one, which now serve as held-out checks of those rules.
        assert_distances(actual, [expected_red, expected_green, expected_blue], 30);
    }
}

#[test]
fn r5c_dci_log_matches_cinema_gamut_near_black() {
    let _state = test_state::shared();
    for (gamma, red, green, blue, expected_red, expected_green, expected_blue) in [
        (RawGamma::CanonLog2, 5893_u16, 5711_u16, 5711_u16, 5891, 5881, 5882),
        (RawGamma::CanonLog3, 4555, 5191, 5533, 8043, 8050, 8052),
        (RawGamma::CanonLog2, 4014, 2083, 3582, 5370, 1529, 4101),
        (RawGamma::CanonLog3, 4014, 2083, 3582, 8024, 6796, 7667),
        (RawGamma::CanonLog2, 0, 0, 4014, 169, 169, 169),
        (RawGamma::CanonLog3, 0, 0, 4014, 6171, 6171, 6171),
        (RawGamma::CanonLog2, 8049, 6329, 6329, 8942, 6045, 6297),
        (RawGamma::CanonLog3, 8049, 6329, 6329, 8982, 8196, 8251),
        (RawGamma::CanonLog2, 7190, 9731, 9731, 5163, 9993, 9735),
        (RawGamma::CanonLog3, 7190, 9731, 9731, 7953, 9360, 9262),
    ] {
        let actual = sample(&r5c_output(RawColorSpace::DciP3, gamma), red, green, blue);

        // One code of rounding: these colours are inside the gate and are the plain matrix and transfer.
        assert_distances(actual, [expected_red, expected_green, expected_blue], 1);
    }
}

#[test]
fn r5c_dci_log_approximates_held_red_green_shadow() {
    let _state = test_state::shared();
    for (gamma, red, green, blue) in [(RawGamma::CanonLog2, 9659, 9939, 5855), (RawGamma::CanonLog3, 9234, 9341, 8157)] {
        let actual = sample(&r5c_output(RawColorSpace::DciP3, gamma), 9731, 9731, 0);

        // Since 2026-11-29 every colour takes the rules measured on the tables (note 09, 4.6 to 4.10) instead of a
        // shadow fit made on samples like this one, which now serve as held-out checks of those rules.
        assert_distances(actual, [red, green, blue], 45);
    }
}

#[test]
fn r5c_dci_log_approximates_held_primary_shadows() {
    let _state = test_state::shared();
    for (gamma, red, green, blue, expected_red, expected_green, expected_blue) in [
        (RawGamma::CanonLog2, 2083_u16, 11582_u16, 4970_u16, 4936, 10971, 5793),
        (RawGamma::CanonLog3, 2083, 11582, 4970, 7958, 9761, 8158),
        (RawGamma::CanonLog2, 2792, 4970, 8146, 6141, 5916, 8158),
        (RawGamma::CanonLog3, 2792, 4970, 8146, 8211, 8159, 8746),
    ] {
        let actual = sample(&r5c_output(RawColorSpace::DciP3, gamma), red, green, blue);

        // Since 2026-11-29 every colour takes the rules measured on the tables (note 09, 4.6 to 4.10) instead of a
        // shadow fit made on samples like this one, which now serve as held-out checks of those rules.
        assert_distances(actual, [expected_red, expected_green, expected_blue], 80);
    }
}

// Colours of the far Cinema Gamut with one channel below black. They are clipped to the visible colours and
// compressed as the tables do (note 09, 4.10), with no fit to these samples: the red one is 133 codes off,
// the green one 37, the blue one 1.
#[test]
fn r5c_dci_log2_approximates_brighter_signed_primary_shadows() {
    let _state = test_state::shared();
    for (red, green, blue, expected_red, expected_green, expected_blue, tolerance) in [
        (18178_u16, 0_u16, 4475_u16, 20979, 3131, 6392, 150),
        (0, 20520, 5502, 1210, 19549, 4597, 45),
        (0, 3176, 23018, 7757, 1978, 23318, 100),
    ] {
        let actual = sample(&r5c_output(RawColorSpace::DciP3, RawGamma::CanonLog2), red, green, blue);

        assert_distances(actual, [expected_red, expected_green, expected_blue], tolerance);
    }
}

#[test]
fn r5c_dci_log3_matches_held_bright_bayer_colours() {
    let _state = test_state::shared();
    for (red, green, blue, expected_red, expected_green, expected_blue) in [
        (53550_u16, 57147_u16, 56985_u16, 64790_u16, 65463_u16, 65427_u16),
        (56028, 56928, 54089, 65409, 65483, 64464),
        (52487, 58517, 57912, 65535, 65535, 65535),
    ] {
        let actual = sample(&r5c_output(RawColorSpace::DciP3, RawGamma::CanonLog3), red, green, blue);

        assert_eq!(expected_red, actual[0]);
        assert_eq!(expected_green, actual[1]);
        assert_eq!(expected_blue, actual[2]);
    }
}