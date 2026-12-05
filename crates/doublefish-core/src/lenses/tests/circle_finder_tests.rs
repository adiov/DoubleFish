//! Port of tests/DoubleFish.Core.Tests/Lenses/CircleFinderTests.cs (the classes
//! `CircleFinderTests` and `CircleFitTests`).
//!
//! Circle detection on made-up grayscale pictures, where the true circles are known exactly, and
//! the two fitting primitives behind the detector.

use super::assert_in_range;
use crate::api::{Error, EyeCircle, EyeCircles};
use crate::lenses::circle_fit::{self, EdgePoint};
use crate::lenses::dotnet_random::DotNetRandom;
use crate::lenses::{circle_detector, circle_finder, robust_circle_fitter};
use crate::support::test_support::assert_equal_precision;
use crate::support::{cmath, dotnet_math};

const WIDTH: i32 = 960;
const HEIGHT: i32 = 540;

/// Paints a dual fisheye picture: a background level everywhere, and inside each circle a
/// brightness chosen by `scene_brightness` (given the pixel's x and y). The rim is anti-aliased
/// over one pixel, as a real lens rim is never perfectly sharp.
fn paint(circles: &EyeCircles, background_level: i32, scene_brightness: impl Fn(f64, f64) -> i32, noise_amplitude: i32) -> Vec<u8> {
    let mut random = DotNetRandom::new(7);
    let mut pixels = vec![0_u8; (WIDTH * HEIGHT) as usize];
    for row in 0..HEIGHT {
        for column in 0..WIDTH {
            let x = f64::from(column) + 0.5;
            let y = f64::from(row) + 0.5;
            let circle = if column < WIDTH / 2 { circles.left } else { circles.right };
            let distance = (cmath::pow(x - circle.center_x_pixels, 2.0) + cmath::pow(y - circle.center_y_pixels, 2.0)).sqrt();

            // 1 well inside, 0 well outside, a linear ramp across the rim pixel.
            let coverage = dotnet_math::clamp(circle.radius_pixels - distance + 0.5, 0.0, 1.0);
            let mut level = f64::from(background_level) + (coverage * f64::from(scene_brightness(x, y) - background_level));
            level += f64::from(noise_amplitude) * ((random.next_double() * 2.0) - 1.0);
            pixels[((row * WIDTH) + column) as usize] = dotnet_math::clamp(level.round_ties_even(), 0.0, 255.0) as u8;
        }
    }

    pixels
}

fn assert_circle(expected: &EyeCircle, actual: &EyeCircle, tolerance_pixels: f64) {
    assert_in_range(actual.center_x_pixels, expected.center_x_pixels - tolerance_pixels, expected.center_x_pixels + tolerance_pixels);
    assert_in_range(actual.center_y_pixels, expected.center_y_pixels - tolerance_pixels, expected.center_y_pixels + tolerance_pixels);
    assert_in_range(actual.radius_pixels, expected.radius_pixels - tolerance_pixels, expected.radius_pixels + tolerance_pixels);
}

#[test]
fn evenly_lit_circles_are_found_to_within_a_fraction_of_a_pixel() {
    let truth = EyeCircles::new(EyeCircle::new(236.3, 271.8, 221.4), EyeCircle::new(722.6, 264.1, 219.7));
    let picture = paint(&truth, 0, |_, _| 180, 0);

    let found = circle_finder::find_circles(&picture, WIDTH, HEIGHT).unwrap();

    assert_circle(&truth.left, &found.left, 0.5);
    assert_circle(&truth.right, &found.right, 0.5);
}

#[test]
fn raised_black_level_and_noise_as_in_log_footage_do_not_disturb_the_fit() {
    let truth = EyeCircles::new(EyeCircle::new(240.0, 270.0, 225.0), EyeCircle::new(720.0, 270.0, 225.0));
    let picture = paint(&truth, 32, |_, _| 120, 3);

    let found = circle_finder::find_circles(&picture, WIDTH, HEIGHT).unwrap();

    assert_circle(&truth.left, &found.left, 1.0);
    assert_circle(&truth.right, &found.right, 1.0);
}

#[test]
fn dark_scene_content_at_the_rim_is_ignored() {
    let truth = EyeCircles::new(EyeCircle::new(238.0, 266.0, 222.0), EyeCircle::new(725.0, 275.0, 222.0));

    // Night-time ground: the lower 40 percent of the picture is as dark
    // as the background, and a black pillar cuts through the left side
    // of each half. The outermost lit pixels there are far inside the circle.
    let scene = |x: f64, y: f64| {
        let ground = y > f64::from(HEIGHT) * 0.6;
        let pillar = (x > 60.0 && x < 110.0) || (x > 540.0 && x < 590.0);
        if ground || pillar { 0 } else { 150 }
    };

    let picture = paint(&truth, 0, scene, 0);

    let found = circle_finder::find_circles(&picture, WIDTH, HEIGHT).unwrap();

    assert_circle(&truth.left, &found.left, 1.0);
    assert_circle(&truth.right, &found.right, 1.0);
}

#[test]
fn circles_cut_off_by_the_frame_edge_are_still_found_from_the_visible_arc() {
    // Taller than the frame: 40 px are missing at the top and bottom.
    let truth = EyeCircles::new(EyeCircle::new(240.0, 262.0, 236.0), EyeCircle::new(720.0, 276.0, 236.0));
    let picture = paint(&truth, 0, |_, _| 200, 0);

    let found = circle_finder::find_circles(&picture, WIDTH, HEIGHT).unwrap();

    assert_circle(&truth.left, &found.left, 1.0);
    assert_circle(&truth.right, &found.right, 1.0);
}

#[test]
fn clipped_single_circle_is_found_from_its_side_arcs() {
    let truth = EyeCircle::new(482.4, 267.2, 307.1);
    let scene = |x: f64, y: f64| if x < 360.0 && y > 340.0 { 32 } else { 170 };
    let picture = paint(&EyeCircles::new(truth, truth), 32, scene, 2);

    let found = circle_finder::find_single_circle(&picture, WIDTH, HEIGHT).unwrap();

    assert_circle(&truth, &found, 1.0);
}

#[test]
fn bright_specks_outside_the_circle_do_not_pull_the_circle_outwards() {
    let truth = EyeCircles::new(EyeCircle::new(240.0, 270.0, 200.0), EyeCircle::new(720.0, 270.0, 200.0));
    let mut picture = paint(&truth, 0, |_, _| 160, 0);

    // A flare patch well outside each circle, away from the corners.
    for row in 20..32 {
        for column in 200..215 {
            picture[((row * WIDTH) + column) as usize] = 255;
            picture[((row * WIDTH) + column + 480) as usize] = 255;
        }
    }

    let found = circle_finder::find_circles(&picture, WIDTH, HEIGHT).unwrap();

    assert_circle(&truth.left, &found.left, 0.75);
    assert_circle(&truth.right, &found.right, 0.75);
}

#[test]
fn same_input_always_gives_the_same_result() {
    let truth = EyeCircles::new(EyeCircle::new(236.3, 271.8, 221.4), EyeCircle::new(722.6, 264.1, 219.7));
    let picture = paint(&truth, 10, |_, _| 140, 4);

    let first = circle_finder::find_circles(&picture, WIDTH, HEIGHT).unwrap();
    let second = circle_finder::find_circles(&picture, WIDTH, HEIGHT).unwrap();

    assert_eq!(first, second);
}

#[test]
fn black_frame_is_reported_as_too_dark() {
    let picture = vec![0_u8; (WIDTH * HEIGHT) as usize];

    let error = circle_finder::find_circles(&picture, WIDTH, HEIGHT).unwrap_err();

    // `CircleNotFoundException`, which is an `InvalidOperationException` in the C# (callers
    // written before that exception type existed catch the latter).
    assert!(matches!(error, Error::CircleNotFound { .. }), "{error:?}");
    assert!(error.to_string().contains("too dark"));
}

#[test]
fn picture_without_a_round_outline_is_rejected() {
    // Left half: an evenly lit circle. Right half: a lit square, which
    // has straight edges and no circle that many edge points agree on.
    let circles = EyeCircles::new(EyeCircle::new(240.0, 270.0, 220.0), EyeCircle::new(720.0, 270.0, 1.0));
    let mut picture = paint(&circles, 0, |_, _| 180, 0);
    for row in 100..440 {
        for column in 560..900 {
            picture[((row * WIDTH) + column) as usize] = 180;
        }
    }

    let error = circle_finder::find_circles(&picture, WIDTH, HEIGHT).unwrap_err();

    assert!(matches!(error, Error::CircleNotFound { .. }), "{error:?}");
}

#[test]
fn buffer_smaller_than_the_picture_is_rejected() {
    let error = circle_finder::find_circles(&[0_u8; 100], WIDTH, HEIGHT).unwrap_err();

    assert!(matches!(error, Error::Argument { .. }), "{error:?}");
}

// The class `CircleFitTests`.

fn points_on_circle(circle: &EyeCircle, count: i32, start_degrees: f64, sweep_degrees: f64) -> Vec<EdgePoint> {
    let mut points = Vec::new();
    for i in 0..count {
        let angle = (start_degrees + (sweep_degrees * f64::from(i) / f64::from(count))) * std::f64::consts::PI / 180.0;
        points.push(EdgePoint::new(
            circle.center_x_pixels + (circle.radius_pixels * cmath::cos(angle)),
            circle.center_y_pixels + (circle.radius_pixels * cmath::sin(angle)),
        ));
    }

    points
}

#[test]
fn through_three_points_finds_the_circumcircle() {
    let circle = circle_fit::through_three_points(EdgePoint::new(15.0, 20.0), EdgePoint::new(10.0, 25.0), EdgePoint::new(5.0, 20.0));

    let circle = circle.expect("a circle");
    assert_equal_precision(10.0, circle.center_x_pixels, 9);
    assert_equal_precision(20.0, circle.center_y_pixels, 9);
    assert_equal_precision(5.0, circle.radius_pixels, 9);
}

#[test]
fn through_three_points_on_one_line_has_no_circle() {
    assert!(circle_fit::through_three_points(EdgePoint::new(0.0, 0.0), EdgePoint::new(1.0, 1.0), EdgePoint::new(2.0, 2.0)).is_none());
}

#[test]
fn least_squares_recovers_an_exact_circle_even_from_a_partial_arc() {
    let truth = EyeCircle::new(1234.5, 987.25, 456.75);

    let from_full_circle = circle_fit::least_squares(&points_on_circle(&truth, 360, 0.0, 360.0));
    let from_arc = circle_fit::least_squares(&points_on_circle(&truth, 90, 30.0, 120.0));

    let from_full_circle = from_full_circle.expect("a circle from the full circle");
    let from_arc = from_arc.expect("a circle from the arc");
    assert_equal_precision(truth.center_x_pixels, from_full_circle.center_x_pixels, 6);
    assert_equal_precision(truth.radius_pixels, from_full_circle.radius_pixels, 6);
    assert_equal_precision(truth.center_y_pixels, from_arc.center_y_pixels, 6);
    assert_equal_precision(truth.radius_pixels, from_arc.radius_pixels, 6);
}

#[test]
fn least_squares_needs_at_least_three_points_that_are_not_on_a_line() {
    assert!(circle_fit::least_squares(&[EdgePoint::new(0.0, 0.0), EdgePoint::new(1.0, 0.0)]).is_none());
    assert!(circle_fit::least_squares(&[
        EdgePoint::new(0.0, 0.0),
        EdgePoint::new(1.0, 1.0),
        EdgePoint::new(2.0, 2.0),
        EdgePoint::new(3.0, 3.0)
    ])
    .is_none());
}

#[test]
fn robust_fit_ignores_a_majority_of_points_that_are_inside_the_circle() {
    let truth = EyeCircle::new(500.0, 400.0, 300.0);
    let mut points = points_on_circle(&truth, 200, 0.0, 360.0);

    // 300 wrong points scattered inside the circle.
    let mut random = DotNetRandom::new(3);
    for _ in 0..300 {
        let angle = random.next_double() * 2.0 * std::f64::consts::PI;
        let distance = random.next_double() * 280.0;
        points.push(EdgePoint::new(500.0 + (distance * cmath::cos(angle)), 400.0 + (distance * cmath::sin(angle))));
    }

    let result = robust_circle_fitter::fit(&points, 1.0, 50.0, 1000.0);

    let result = result.expect("a fit");
    assert_equal_precision(500.0, result.circle.center_x_pixels, 3);
    assert_equal_precision(400.0, result.circle.center_y_pixels, 3);
    assert_equal_precision(300.0, result.circle.radius_pixels, 3);
    assert!((200..=215).contains(&result.inlier_count), "{}", result.inlier_count);
}

#[test]
fn detector_scales_its_analysis_picture_and_result_consistently() {
    assert_eq!((1280, 675), circle_detector::choose_analysis_size(8192, 4320));
    assert_eq!((1280, 720), circle_detector::choose_analysis_size(3840, 2160));
    assert_eq!((960, 540), circle_detector::choose_analysis_size(960, 540));

    let scaled = circle_detector::scale_circle(&EyeCircle::new(100.0, 50.0, 40.0), 6.4, 6.4);
    assert_eq!(EyeCircle::new(640.0, 320.0, 256.0), scaled);
}
