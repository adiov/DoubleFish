//! Port of tests/DoubleFish.Core.Tests/Remap/BicubicKernelTests.cs.

use crate::remap::bicubic_kernel::BicubicKernel;
use crate::remap::remap_sample::RemapSample;
use crate::remap::Error;
use crate::support::test_support::assert_equal_precision;

const HALF_PHASE: usize = (RemapSample::PHASE_STEPS_PER_PIXEL / 2) as usize;
const PHASE_STEPS: usize = RemapSample::PHASE_STEPS_PER_PIXEL as usize;

#[test]
fn kernel_passes_through_pixel_values() {
    for sharpness in [-0.5, -0.75, -1.0] {
        assert_equal_precision(1.0, BicubicKernel::weight(0.0, sharpness), 12);
        assert_equal_precision(0.0, BicubicKernel::weight(1.0, sharpness), 12);
        assert_equal_precision(0.0, BicubicKernel::weight(-1.0, sharpness), 12);
        assert_equal_precision(0.0, BicubicKernel::weight(2.0, sharpness), 12);
        assert_equal_precision(0.0, BicubicKernel::weight(2.5, sharpness), 12);
    }
}

#[test]
fn catmull_rom_half_way_between_two_pixels_has_the_textbook_weights() {
    let weights = BicubicKernel::catmull_rom().weights_for_phase(HALF_PHASE);

    assert_equal_precision(-1.0 / 16.0, f64::from(weights[0]), 7);
    assert_equal_precision(9.0 / 16.0, f64::from(weights[1]), 7);
    assert_equal_precision(9.0 / 16.0, f64::from(weights[2]), 7);
    assert_equal_precision(-1.0 / 16.0, f64::from(weights[3]), 7);
}

#[test]
fn default_kernel_is_the_sharp_one_that_matches_the_reference() {
    assert_eq!(-1.0, BicubicKernel::default_kernel().sharpness());

    // Half way between two pixels: K(0.5) = 5/8, K(1.5) = -1/8.
    let weights = BicubicKernel::default_kernel().weights_for_phase(HALF_PHASE);
    assert_equal_precision(-1.0 / 8.0, f64::from(weights[0]), 7);
    assert_equal_precision(5.0 / 8.0, f64::from(weights[1]), 7);
    assert_equal_precision(5.0 / 8.0, f64::from(weights[2]), 7);
    assert_equal_precision(-1.0 / 8.0, f64::from(weights[3]), 7);
}

#[test]
fn every_phase_weights_add_up_to_one() {
    for sharpness in [-0.5, -0.75, -1.0] {
        let kernel = BicubicKernel::new(sharpness).unwrap();
        for phase in 0..PHASE_STEPS {
            let weights = kernel.weights_for_phase(phase);
            let sum = f64::from(weights[0]) + f64::from(weights[1]) + f64::from(weights[2]) + f64::from(weights[3]);
            assert_equal_precision(1.0, sum, 6);
        }
    }
}

#[test]
fn phase_zero_takes_the_pixel_itself() {
    let weights = BicubicKernel::catmull_rom().weights_for_phase(0);

    assert_eq!(&[0.0_f32, 1.0, 0.0, 0.0], weights);
}

#[test]
fn phases_are_mirror_images_about_the_half_pixel() {
    let kernel = BicubicKernel::catmull_rom();
    for phase in 1..PHASE_STEPS {
        let forward = kernel.weights_for_phase(phase).to_vec();
        let mut mirrored = kernel.weights_for_phase(PHASE_STEPS - phase).to_vec();
        mirrored.reverse();
        for tap in 0..BicubicKernel::TAP_COUNT {
            assert_equal_precision(f64::from(forward[tap]), f64::from(mirrored[tap]), 7);
        }
    }
}

#[test]
fn catmull_rom_reproduces_a_straight_ramp_and_a_parabola() {
    // Pixel values at offsets -1, 0, 1, 2 of f(x) = 3 + 2x and g(x) = x^2;
    // the interpolated value at x = phase/256 must be f and g there.
    let kernel = BicubicKernel::catmull_rom();
    for phase in (0..PHASE_STEPS).step_by(17) {
        let x = phase as f64 / PHASE_STEPS as f64;
        let weights = kernel.weights_for_phase(phase);
        let mut ramp = 0.0;
        let mut parabola = 0.0;
        for (tap, weight) in weights.iter().enumerate() {
            let position = tap as f64 - 1.0;
            ramp += f64::from(*weight) * (3.0 + (2.0 * position));
            parabola += f64::from(*weight) * position * position;
        }

        assert_equal_precision(3.0 + (2.0 * x), ramp, 5);
        assert_equal_precision(x * x, parabola, 5);
    }
}

#[test]
fn kernel_refuses_a_non_finite_parameter() {
    assert!(matches!(BicubicKernel::new(f64::NAN), Err(Error::ArgumentOutOfRange { .. })));
}
