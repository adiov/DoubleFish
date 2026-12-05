//! Port of src/DoubleFish.Core/Color/R5CGamutCompression.cs.
//!
//! Compresses saturated colours of the R5 C the way its output tables were measured to (reference
//! note 09, sections 4.6 to 4.12), and restores the hue of tone-mapped colours the way the tone
//! looks do. It works in BT.2100 ICtCp: BT.2100 cone signals, the PQ curve (SMPTE ST 2084) per
//! cone, intensity as the mean of the long and medium signals. Scene light is placed at 100 cd/m2
//! for 100 % white, after adding a small constant. The reference gamut is the code range of the
//! output profile itself.
//!
//! What was measured on the tables, none of it fitted per table. A colour outside the visible
//! colours is first brought to their edge along the line to white. Every colour then has a focus
//! on the neutral axis, between its own intensity and that of the cusp of its hue, nearer the cusp
//! by 4/3 of its chroma squared; it moves only along the line to that focus, so the hue is kept.
//! The cusp intensity is read off the six coloured corners of the cubes: the hue of a corner of
//! the input cube, the intensity of the same corner of the output cube, linear in the hue in
//! between. Inside 0.8493 of the way from the focus to the gamut boundary a colour is left alone.
//! Outside it the distance follows one quadratic that starts at half the boundary and reaches the
//! boundary where the visible Cinema Gamut ends, at most at 1.5 times the boundary. The reference
//! gamut never reaches below the floor of Canon Log 2, the coding of every table's input. Where
//! the brightest input can end above white, a colour also keeps a little room under white.

use std::cmp::Ordering;
use std::sync::OnceLock;

use super::log_curves::{self, LogCurve};
use super::matrix3x3::{Matrix3x3, Vector3};
use super::numeric::sign;
use super::rgb_color_space::RgbColorSpace;
use crate::support::cmath;
use crate::support::dotnet_math::{clamp, max, min};

// Cone light in units of 10 000 cd/m2 per unit of scene light (1 is 90 % white, so 100 % white is
// at 100 cd/m2), and the scene value added before the curve. Both were measured on eight tables
// separately and agree to 2 % and 0.5 % (note 09, 4.12).
const CONE_SCALE: f64 = 0.009;
const CONE_SHIFT: f64 = 0.0192;
const GATE: f64 = 0.8493;
const KNEE_START: f64 = 0.5;
const KNEE_END: f64 = 1.5;
// The focus of a colour lies toward the cusp of its hue by this times its chroma squared.
const PULL: f64 = 4.0 / 3.0;
const LINE_LIMIT: f64 = 2.0;
// Room below white, as a PQ signal of the largest output channel (note 09, 4.13).
const HEADROOM_AT_WHITE: f64 = 0.008;
const HEADROOM_END: f64 = 0.06;
const HEADROOM_BELOW: f64 = 0.04;
// The room is this size when the brightest input can end this far above white or further, and
// smaller in proportion when it cannot.
const FULL_ROOM_ABOVE: f64 = 0.15;
const SEARCH_STEPS: i32 = 40;

// Red, yellow, green, cyan, blue, magenta: the corners of a cube that are neither black nor white.
const CORNERS: [(i32, i32, i32); 6] = [(1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 1)];

// The colour-matching functions of the CIE 1931 standard observer, 380 to 700 nm in 5 nm steps, as
// published to four decimals. The edge of the colours an eye can see, as the tables have it, is the
// chromaticity of each row computed from these rounded values, closed by the straight line from
// 700 nm back to 380 nm: with four decimals the 380 nm row has no luminance at all, which puts that
// line where the tables have it (note 09, 4.16).
#[rustfmt::skip]
const STANDARD_OBSERVER: [(f64, f64, f64); 65] = [
    (0.0014, 0.0000, 0.0065), (0.0022, 0.0001, 0.0105), (0.0042, 0.0001, 0.0201), (0.0076, 0.0002, 0.0362),
    (0.0143, 0.0004, 0.0679), (0.0232, 0.0006, 0.1102), (0.0435, 0.0012, 0.2074), (0.0776, 0.0022, 0.3713),
    (0.1344, 0.0040, 0.6456), (0.2148, 0.0073, 1.0391), (0.2839, 0.0116, 1.3856), (0.3285, 0.0168, 1.6230),
    (0.3483, 0.0230, 1.7471), (0.3481, 0.0298, 1.7826), (0.3362, 0.0380, 1.7721), (0.3187, 0.0480, 1.7441),
    (0.2908, 0.0600, 1.6692), (0.2511, 0.0739, 1.5281), (0.1954, 0.0910, 1.2876), (0.1421, 0.1126, 1.0419),
    (0.0956, 0.1390, 0.8130), (0.0580, 0.1693, 0.6162), (0.0320, 0.2080, 0.4652), (0.0147, 0.2586, 0.3533),
    (0.0049, 0.3230, 0.2720), (0.0024, 0.4073, 0.2123), (0.0093, 0.5030, 0.1582), (0.0291, 0.6082, 0.1117),
    (0.0633, 0.7100, 0.0782), (0.1096, 0.7932, 0.0573), (0.1655, 0.8620, 0.0422), (0.2257, 0.9149, 0.0298),
    (0.2904, 0.9540, 0.0203), (0.3597, 0.9803, 0.0134), (0.4334, 0.9950, 0.0087), (0.5121, 1.0000, 0.0057),
    (0.5945, 0.9950, 0.0039), (0.6784, 0.9786, 0.0027), (0.7621, 0.9520, 0.0021), (0.8425, 0.9154, 0.0018),
    (0.9163, 0.8700, 0.0017), (0.9786, 0.8163, 0.0014), (1.0263, 0.7570, 0.0011), (1.0567, 0.6949, 0.0010),
    (1.0622, 0.6310, 0.0008), (1.0456, 0.5668, 0.0006), (1.0026, 0.5030, 0.0003), (0.9384, 0.4412, 0.0002),
    (0.8544, 0.3810, 0.0002), (0.7514, 0.3210, 0.0001), (0.6424, 0.2650, 0.0000), (0.5419, 0.2170, 0.0000),
    (0.4479, 0.1750, 0.0000), (0.3608, 0.1382, 0.0000), (0.2835, 0.1070, 0.0000), (0.2187, 0.0816, 0.0000),
    (0.1649, 0.0610, 0.0000), (0.1212, 0.0446, 0.0000), (0.0874, 0.0320, 0.0000), (0.0636, 0.0232, 0.0000),
    (0.0468, 0.0170, 0.0000), (0.0329, 0.0119, 0.0000), (0.0227, 0.0082, 0.0000), (0.0158, 0.0057, 0.0000),
    (0.0114, 0.0041, 0.0000),
];

/// The C# `static readonly` fields of the class, in the order of the C# initializers.
struct Shared {
    cinema_gamut_to_cones: Matrix3x3,
    cones_to_opponent: Matrix3x3,
    opponent_to_cones: Matrix3x3,
    cones_to_cinema_gamut: Matrix3x3,
    spectral_locus: [(f64, f64); 65],
    cinema_gamut_to_xyz: Matrix3x3,
    xyz_to_cinema_gamut: Matrix3x3,
    white: (f64, f64),
}

fn shared() -> &'static Shared {
    static SHARED: OnceLock<Shared> = OnceLock::new();
    SHARED.get_or_init(|| {
        let cinema_gamut_to_cones = Matrix3x3::new(
            1688.0 / 4096.0,
            2146.0 / 4096.0,
            262.0 / 4096.0,
            683.0 / 4096.0,
            2951.0 / 4096.0,
            462.0 / 4096.0,
            99.0 / 4096.0,
            309.0 / 4096.0,
            3688.0 / 4096.0,
        )
        .multiply(RgbColorSpace::create_conversion_matrix(
            &RgbColorSpace::CINEMA_GAMUT,
            &RgbColorSpace::BT2020,
        ));
        let cones_to_opponent = Matrix3x3::new(
            0.5,
            0.5,
            0.0,
            6610.0 / 4096.0,
            -13613.0 / 4096.0,
            7003.0 / 4096.0,
            17933.0 / 4096.0,
            -17390.0 / 4096.0,
            -543.0 / 4096.0,
        );
        let opponent_to_cones = cones_to_opponent.inverted();
        let cones_to_cinema_gamut = cinema_gamut_to_cones.inverted();
        let mut spectral_locus = [(0.0, 0.0); 65];
        for (entry, row) in spectral_locus.iter_mut().zip(STANDARD_OBSERVER.iter()) {
            *entry = (row.0 / (row.0 + row.1 + row.2), row.1 / (row.0 + row.1 + row.2));
        }
        let cinema_gamut_to_xyz = RgbColorSpace::CINEMA_GAMUT.create_rgb_to_xyz_matrix();
        let xyz_to_cinema_gamut = cinema_gamut_to_xyz.inverted();
        let white = chromaticity(cinema_gamut_to_xyz.transform(Vector3::new(1.0, 1.0, 1.0)));
        Shared {
            cinema_gamut_to_cones,
            cones_to_opponent,
            opponent_to_cones,
            cones_to_cinema_gamut,
            spectral_locus,
            cinema_gamut_to_xyz,
            xyz_to_cinema_gamut,
            white,
        }
    })
}

/// See the module documentation.
pub(crate) struct R5CGamutCompression {
    cinema_gamut_to_destination: Matrix3x3,
    cones_to_destination: Matrix3x3,
    encode: Box<dyn Fn(f64) -> f64 + Send + Sync>,
    floor: f64,
    source_white: f64,
    white_signal: f64,
    room_scale: f64,
    cusps: [(f64, f64); 6],
}

impl R5CGamutCompression {
    /// How many numbers [`R5CGamutCompression::try_map_with_details`] reports about its work.
    pub(crate) const DETAIL_COUNT: usize = 12;

    /// * `cinema_gamut_to_destination`: linear Cinema Gamut to the linear output primaries.
    /// * `encode`: output transfer from a linear value to a code, without clamping.
    /// * `white`: the linear value that the transfer encodes as code 1.
    /// * `floor` (C# default: negative infinity): the lowest linear output value of the reference
    ///   gamut when that is above the value of code 0. The tables with a Canon Log 3 output stop
    ///   at the floor of Canon Log 2, the curve their input is coded in (note 09, 4.9).
    /// * `source_white` (C# default: positive infinity): the brightest value a channel of the
    ///   input can hold, given for the plain output curves, where a bright input can end above
    ///   white; the faces at code 1 are then approached softly.
    /// * `source_top` (C# default: not a number): the brightest value of the input cube, whose
    ///   corners give the hues of the cusps; by default `source_white` when that is given and the
    ///   value of Canon Log 2 code 1 otherwise.
    ///
    /// # Panics
    /// When `cinema_gamut_to_destination` has no inverse (the C# throws
    /// `InvalidOperationException` from `Matrix3x3.Invert`); the matrices of the output profiles
    /// all have one.
    pub(crate) fn new(
        cinema_gamut_to_destination: Matrix3x3,
        encode: impl Fn(f64) -> f64 + Send + Sync + 'static,
        white: f64,
        floor: f64,
        source_white: f64,
        source_top: f64,
    ) -> R5CGamutCompression {
        let shared = shared();
        let mut source_top = source_top;
        let cones_to_destination = cinema_gamut_to_destination.multiply(shared.cones_to_cinema_gamut);
        let encode: Box<dyn Fn(f64) -> f64 + Send + Sync> = Box::new(encode);

        let top = compress(white);
        let white_signal = top;
        let mut room_scale = 0.0;
        if source_white != f64::INFINITY {
            // How far above white the brightest input can end: the largest output channel over the
            // corners of the input cube at its top, as a PQ signal above that of white.
            let mut above = 0.0;
            for corner in 1..8 {
                let rgb = cinema_gamut_to_destination.transform(Vector3::new(
                    if (corner & 1) != 0 { source_white } else { 0.0 },
                    if (corner & 2) != 0 { source_white } else { 0.0 },
                    if (corner & 4) != 0 { source_white } else { 0.0 },
                ));
                above = max(above, compress(max(rgb.x, max(rgb.y, rgb.z))) - top);
            }

            room_scale = clamp(above / FULL_ROOM_ABOVE, 0.0, 1.0);
        }

        // The cusp of a hue, the intensity its focus leans toward, is not searched for: it is read
        // off the six corners of the cubes. Each corner of the input cube at its top, brought to
        // the visible colours, gives a hue; the same corner of the output cube, between its floor
        // and white, gives the intensity; in between the intensity is linear in the hue
        // (note 09, 4.15).
        let mut black = white;
        let mut negative = -1.0;
        for _pass in 0..60 {
            let middle = 0.5 * (negative + black);
            if encode(middle) >= 0.0 {
                black = middle;
            } else {
                negative = middle;
            }
        }

        black = max(black, floor);
        if !(source_top > 0.0) {
            source_top = if source_white == f64::INFINITY {
                log_curves::decode(LogCurve::CanonLog2, 1.0) / 0.9
            } else {
                source_white
            };
        }
        let destination_to_cones = cones_to_destination.inverted();
        let mut cusps = [(0.0, 0.0); 6];
        for (corner, cusp) in cusps.iter_mut().enumerate() {
            let (red, green, blue) = CORNERS[corner];
            let (_, visible) = clip_to_visible(Vector3::new(
                f64::from(red) * source_top,
                f64::from(green) * source_top,
                f64::from(blue) * source_top,
            ));
            let mut cones = shared.cinema_gamut_to_cones.transform(visible);
            let opponent = shared.cones_to_opponent.transform(Vector3::new(
                compress(cones.x),
                compress(cones.y),
                compress(cones.z),
            ));
            cones = destination_to_cones.transform(Vector3::new(
                if red != 0 { white } else { black },
                if green != 0 { white } else { black },
                if blue != 0 { white } else { black },
            ));
            *cusp = (
                cmath::atan2(opponent.z, opponent.y),
                0.5 * (compress(cones.x) + compress(cones.y)),
            );
        }

        // `Array.Sort` with a comparison sorts six elements by insertion, which keeps the order of
        // equal hues, as this sort does.
        cusps.sort_by(|first, second| compare_to(first.0, second.0));

        R5CGamutCompression {
            cinema_gamut_to_destination,
            cones_to_destination,
            encode,
            floor,
            source_white,
            white_signal,
            room_scale,
            cusps,
        }
    }

    /// Maps a colour whose cone signals are positive to linear output values. Other colours, and
    /// neutral ones, are left to the caller (`None`). The result is the destination and whether
    /// the colour was compressed: that is false when the colour lies inside the gate and the
    /// destination is the plain matrix result.
    pub(crate) fn try_map(&self, cinema_gamut: Vector3) -> Option<(Vector3, bool)> {
        self.try_map_with_details(cinema_gamut, None)
    }

    /// As [`R5CGamutCompression::try_map`], and reports what it found on the way (in `details`,
    /// at least [`R5CGamutCompression::DETAIL_COUNT`] numbers): intensity, chroma, the weight of
    /// the cusp in the focus, the focus, the cusp's intensity, the reach of the output range along
    /// the line, the reach of the source colours, the reach of the faces at the floor, the share
    /// after the knee, the room below white there, the room wanted, and the share the colour ends
    /// with. `details` is left untouched when the result is `None`, and partly so when the colour
    /// has no chroma.
    pub(crate) fn try_map_with_details(
        &self,
        cinema_gamut: Vector3,
        details: Option<&mut [f64]>,
    ) -> Option<(Vector3, bool)> {
        let shared = shared();
        let mut details = details;
        if cinema_gamut.x == cinema_gamut.y && cinema_gamut.y == cinema_gamut.z {
            return None;
        }
        if max(cinema_gamut.x, max(cinema_gamut.y, cinema_gamut.z)) <= 0.0 {
            return None;
        }

        // Light below the source black is dropped once any channel is above it.
        let source = Vector3::new(
            max(0.0, cinema_gamut.x),
            max(0.0, cinema_gamut.y),
            max(0.0, cinema_gamut.z),
        );
        let cones = shared.cinema_gamut_to_cones.transform(source);
        if min(cones.x, min(cones.y, cones.z)) <= 0.0 {
            return None;
        }

        let destination = self.cinema_gamut_to_destination.transform(source);
        let opponent =
            shared
                .cones_to_opponent
                .transform(Vector3::new(compress(cones.x), compress(cones.y), compress(cones.z)));
        let intensity = opponent.x;
        let chroma = (opponent.y * opponent.y + opponent.z * opponent.z).sqrt();
        if chroma < 1e-12 {
            return Some((destination, false));
        }

        let cos = opponent.y / chroma;
        let sin = opponent.z / chroma;

        // The colour moves along the line to its focus: a point on the neutral axis between its
        // own intensity and that of the cusp of its hue. Everything below is a share of the way
        // from the focus to the colour.
        let pull = min(PULL * chroma * chroma, 1.0);
        let focus = intensity + pull * (self.cusp_intensity(cmath::atan2(sin, cos)) - intensity);
        let reach_of =
            |within: &dyn Fn(Vector3, Vector3) -> bool| self.along(focus, intensity, chroma, cos, sin, within);
        let is_destination_colour = |rgb: Vector3, source: Vector3| self.is_destination_colour(rgb, source);

        let reach = reach_of(&is_destination_colour);
        if let Some(details) = details.as_deref_mut() {
            details[0] = intensity;
            details[1] = chroma;
            details[2] = pull;
            details[3] = focus;
            details[4] = self.cusp_intensity(cmath::atan2(sin, cos));
            details[5] = reach;
            details[6] = reach_of(&is_source_colour);
            details[7] = reach;
            details[8] = 1.0;
            details[11] = 1.0;
        }

        if reach >= 1.0 / GATE {
            return Some((destination, false));
        }

        let mut share;
        if !(reach > 1e-9) {
            // No chroma fits at the focus (it lies above the brightest code): the colour ends there.
            share = 0.0;
        } else if self.source_white == f64::INFINITY {
            share = knee(1.0 / reach, clamp(reach_of(&is_source_colour) / reach, 1.0, KNEE_END)) * reach;
        } else {
            // Where a bright input can end above white the knee works against the faces at the
            // floor only, and the faces at code 1 are approached softly: what counts is how far
            // the largest output channel stays below white, as a PQ signal (note 09, 4.13).
            share = 1.0;
            let low = reach_of(&|rgb: Vector3, _: Vector3| {
                min(rgb.x, min(rgb.y, rgb.z)) >= self.floor
                    && min((self.encode)(rgb.x), min((self.encode)(rgb.y), (self.encode)(rgb.z))) >= 0.0
            });
            if 1.0 > GATE * low {
                share = knee(1.0 / low, clamp(reach_of(&is_source_colour) / low, 1.0, KNEE_END)) * low;
            }
            if let Some(details) = details.as_deref_mut() {
                details[7] = low;
                details[8] = share;
            }

            let headroom = |part: f64| -> f64 {
                let rgb = self.to_destination(
                    focus + part * (intensity - focus),
                    part * chroma * cos,
                    part * chroma * sin,
                );
                let largest = max(rgb.x, max(rgb.y, rgb.z));
                if largest.is_finite() {
                    self.white_signal - compress(largest)
                } else {
                    f64::NEG_INFINITY
                }
            };

            let room = headroom(share);
            let wanted = if self.room_scale > 0.0 {
                self.room_scale * soft_headroom(room / self.room_scale)
            } else {
                room
            };
            if let Some(details) = details.as_deref_mut() {
                details[9] = if room.is_finite() { room } else { -1.0 };
                details[10] = if wanted.is_finite() { wanted } else { 0.0 };
            }
            if wanted > room + 1e-9 {
                // Less chroma leaves more room; the colour gives up chroma until it has the room
                // it should.
                let mut inner = 0.0;
                let mut outer = share;
                for _step in 0..SEARCH_STEPS {
                    let middle = 0.5 * (inner + outer);
                    if headroom(middle) >= wanted {
                        inner = middle;
                    } else {
                        outer = middle;
                    }
                }

                share = inner;
            }
        }

        share = clamp(share, 0.0, 1.0);
        if let Some(details) = details.as_deref_mut() {
            if self.source_white == f64::INFINITY {
                details[8] = share;
            }

            details[11] = share;
        }

        let result = self.to_destination(
            focus + share * (intensity - focus),
            share * chroma * cos,
            share * chroma * sin,
        );
        if result.x.is_finite() && result.y.is_finite() && result.z.is_finite() {
            return Some((result, true));
        }

        Some((destination, false))
    }

    fn is_destination_colour(&self, rgb: Vector3, _source: Vector3) -> bool {
        min(rgb.x, min(rgb.y, rgb.z)) >= self.floor
            && in_range((self.encode)(rgb.x))
            && in_range((self.encode)(rgb.y))
            && in_range((self.encode)(rgb.z))
    }

    /// How far along the line from the focus through the colour a condition holds, as a share of
    /// the way to the colour (1 is the colour itself).
    fn along(
        &self,
        focus: f64,
        intensity: f64,
        chroma: f64,
        cos: f64,
        sin: f64,
        within: &dyn Fn(Vector3, Vector3) -> bool,
    ) -> f64 {
        let shared = shared();
        let mut inside = 0.0;
        let mut outside = LINE_LIMIT;
        for _step in 0..SEARCH_STEPS {
            let middle = 0.5 * (inside + outside);
            let signals = shared.opponent_to_cones.transform(Vector3::new(
                focus + middle * (intensity - focus),
                middle * chroma * cos,
                middle * chroma * sin,
            ));
            let cones = Vector3::new(expand(signals.x), expand(signals.y), expand(signals.z));
            if within(
                self.cones_to_destination.transform(cones),
                shared.cones_to_cinema_gamut.transform(cones),
            ) {
                inside = middle;
            } else {
                outside = middle;
            }
        }

        inside
    }

    fn cusp_intensity(&self, hue: f64) -> f64 {
        let hue = ieee_remainder(hue, 2.0 * std::f64::consts::PI);
        let mut next = 0;
        while next < self.cusps.len() && self.cusps[next].0 <= hue {
            next += 1;
        }

        let (mut from_hue, from_intensity) = self.cusps[(next + self.cusps.len() - 1) % self.cusps.len()];
        let (mut to_hue, to_intensity) = self.cusps[next % self.cusps.len()];
        if next == 0 {
            from_hue -= 2.0 * std::f64::consts::PI;
        } else if next == self.cusps.len() {
            to_hue += 2.0 * std::f64::consts::PI;
        }

        from_intensity + (to_intensity - from_intensity) * (hue - from_hue) / (to_hue - from_hue)
    }

    fn to_destination(&self, intensity: f64, first: f64, second: f64) -> Vector3 {
        let cones = shared()
            .opponent_to_cones
            .transform(Vector3::new(intensity, first, second));
        self.cones_to_destination
            .transform(Vector3::new(expand(cones.x), expand(cones.y), expand(cones.z)))
    }
}

impl R5CGamutCompression {
    /// The scene value of the neutral colour that has this intensity (1 is 90 % white).
    pub(crate) fn neutral_level(intensity: f64) -> f64 {
        expand(intensity)
    }

    /// Gives a tone-mapped colour the hue of the colour it came from, as the tone looks of the tables
    /// do (note 09, 4.8): intensity and chroma are those of `mapped`, the hue angle is that of
    /// `original`, all in ICtCp. `chroma_gain` scales the chroma as a function of the intensity. Both
    /// colours are linear Cinema Gamut; `None` when a cone signal of either is not positive (the C#
    /// gives `mapped` then) or when the restored colour is not finite.
    pub(crate) fn try_restore_hue(
        original: Vector3,
        mapped: Vector3,
        chroma_gain: Option<&dyn Fn(f64) -> f64>,
    ) -> Option<Vector3> {
        let shared = shared();
        let from = shared.cinema_gamut_to_cones.transform(original);
        let to = shared.cinema_gamut_to_cones.transform(mapped);
        if min(from.x, min(from.y, from.z)) <= 0.0 || min(to.x, min(to.y, to.z)) <= 0.0 {
            return None;
        }

        let hue =
            shared
                .cones_to_opponent
                .transform(Vector3::new(compress(from.x), compress(from.y), compress(from.z)));
        let level = shared
            .cones_to_opponent
            .transform(Vector3::new(compress(to.x), compress(to.y), compress(to.z)));
        let hue_chroma = (hue.y * hue.y + hue.z * hue.z).sqrt();
        let chroma = (level.y * level.y + level.z * level.z).sqrt();
        if chroma < 1e-12 || hue_chroma < 1e-12 {
            return Some(mapped);
        }

        let gain = match chroma_gain {
            Some(chroma_gain) => chroma_gain(level.x),
            None => 1.0,
        };
        let scale = chroma * gain / hue_chroma;
        let cones = shared
            .opponent_to_cones
            .transform(Vector3::new(level.x, hue.y * scale, hue.z * scale));
        let restored =
            shared
                .cones_to_cinema_gamut
                .transform(Vector3::new(expand(cones.x), expand(cones.y), expand(cones.z)));
        if restored.x.is_finite() && restored.y.is_finite() && restored.z.is_finite() {
            Some(restored)
        } else {
            None
        }
    }
}

fn chromaticity(xyz: Vector3) -> (f64, f64) {
    let sum = xyz.x + xyz.y + xyz.z;
    (xyz.x / sum, xyz.y / sum)
}

/// How far along the line from white through a chromaticity the edge of the visible colours lies,
/// as a multiple of the distance to that chromaticity: below 1 when it is outside.
fn visible_share(x: f64, y: f64) -> f64 {
    let shared = shared();
    let white = shared.white;
    let spectral_locus = &shared.spectral_locus;
    let direction_x = x - white.0;
    let direction_y = y - white.1;
    let mut nearest = f64::INFINITY;
    for index in 0..spectral_locus.len() {
        let (from_x, from_y) = spectral_locus[index];
        let (to_x, to_y) = spectral_locus[(index + 1) % spectral_locus.len()];
        let edge_x = to_x - from_x;
        let edge_y = to_y - from_y;
        let determinant = direction_x * edge_y - direction_y * edge_x;
        if determinant.abs() < 1e-18 {
            continue;
        }

        let along = ((from_x - white.0) * edge_y - (from_y - white.1) * edge_x) / determinant;
        let across = ((from_x - white.0) * direction_y - (from_y - white.1) * direction_x) / determinant;
        if along > 0.0 && across >= 0.0 && across <= 1.0 {
            nearest = min(nearest, along);
        }
    }

    nearest
}

/// `TryClipToVisible` with both of its results: whether the colour has a positive X + Y + Z, and
/// the lifted colour, which is the colour itself when it has not.
fn clip_to_visible(cinema_gamut: Vector3) -> (bool, Vector3) {
    let shared = shared();
    let xyz = shared.cinema_gamut_to_xyz.transform(cinema_gamut);
    let sum = xyz.x + xyz.y + xyz.z;
    if !(sum > 0.0) {
        return (false, cinema_gamut);
    }

    let mut x = xyz.x / sum;
    let mut y = xyz.y / sum;
    let share = visible_share(x, y);
    if share >= 1.0 {
        return (true, cinema_gamut);
    }

    x = shared.white.0 + share * (x - shared.white.0);
    y = shared.white.1 + share * (y - shared.white.1);
    (
        true,
        shared
            .xyz_to_cinema_gamut
            .transform(Vector3::new(sum * x, sum * y, sum * (1.0 - x - y))),
    )
}

impl R5CGamutCompression {
    /// Brings a colour of the far Cinema Gamut, including those no eye can see, back to the edge of
    /// the visible colours: its chromaticity moves along the line to white until it meets the spectral
    /// locus or the line of purples, and X + Y + Z is kept. This is the first thing every table does
    /// (note 09, 4.10). `None` when the colour has no positive X + Y + Z (the C# gives the colour
    /// itself then).
    pub(crate) fn try_clip_to_visible(cinema_gamut: Vector3) -> Option<Vector3> {
        let (visible, lifted) = clip_to_visible(cinema_gamut);
        if visible {
            Some(lifted)
        } else {
            None
        }
    }

    /// Where a scene colour sits in the working space once it is back at the edge of the visible
    /// colours: whether it has a position, its intensity and two colour axes (zeros when it has no
    /// position), and how much of its distance from white it kept (1 when it was visible). No
    /// position for a colour without positive cone signals; the share it kept is valid then too, and
    /// the C# callers read it.
    pub(crate) fn try_locate(cinema_gamut: Vector3) -> (bool, Vector3, f64) {
        let shared = shared();
        let mut kept = 1.0;
        let xyz = shared.cinema_gamut_to_xyz.transform(cinema_gamut);
        let sum = xyz.x + xyz.y + xyz.z;
        let (visible, lifted) = clip_to_visible(cinema_gamut);
        if visible {
            kept = min(1.0, visible_share(xyz.x / sum, xyz.y / sum));
        }

        // As in TryMap: light below the source black is dropped.
        let cones = shared.cinema_gamut_to_cones.transform(Vector3::new(
            max(0.0, lifted.x),
            max(0.0, lifted.y),
            max(0.0, lifted.z),
        ));
        if !(min(cones.x, min(cones.y, cones.z)) > 0.0) {
            return (false, Vector3::default(), kept);
        }

        let opponent =
            shared
                .cones_to_opponent
                .transform(Vector3::new(compress(cones.x), compress(cones.y), compress(cones.z)));
        (true, opponent, kept)
    }
}

/// The room below white a colour ends with, given the room it has after the floor knee; both are
/// the PQ signal of white minus that of the largest output channel. With [`HEADROOM_END`] or more
/// it keeps what it has; from there down to none the room shrinks in a straight line to
/// [`HEADROOM_AT_WHITE`]; a colour above white comes back under it by a parabola that reaches
/// white itself for a colour that started [`HEADROOM_BELOW`] or more above it.
fn soft_headroom(room: f64) -> f64 {
    if room >= HEADROOM_END {
        return room;
    }
    if room >= 0.0 {
        return HEADROOM_AT_WHITE + (1.0 - HEADROOM_AT_WHITE / HEADROOM_END) * room;
    }
    if room <= -HEADROOM_BELOW {
        return 0.0;
    }

    let part = 1.0 + room / HEADROOM_BELOW;
    HEADROOM_AT_WHITE * part * part
}

/// Identity up to the knee start, a parabola up to the knee end, the boundary beyond.
fn knee(ratio: f64, end: f64) -> f64 {
    if ratio <= KNEE_START {
        return ratio;
    }
    if ratio >= end {
        return 1.0;
    }
    let span = end - KNEE_START;
    ratio - (ratio - KNEE_START) * (ratio - KNEE_START) * (end - 1.0) / (span * span)
}

fn is_source_colour(_destination: Vector3, rgb: Vector3) -> bool {
    if !(rgb.x >= 0.0 && rgb.y >= 0.0 && rgb.z >= 0.0) {
        return false;
    }

    let xyz = shared().cinema_gamut_to_xyz.transform(rgb);
    let sum = xyz.x + xyz.y + xyz.z;
    sum > 0.0 && visible_share(xyz.x / sum, xyz.y / sum) >= 1.0
}

fn in_range(code: f64) -> bool {
    code >= 0.0 && code <= 1.0
}

// SMPTE ST 2084 (PQ), as BT.2100 ICtCp applies it to the cone signals.
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;

/// # Panics
/// For not-a-number (`Math.Sign` throws in the C#).
fn compress(cone: f64) -> f64 {
    let light = CONE_SCALE * (cone + CONE_SHIFT);
    let power = cmath::pow(light.abs(), PQ_M1);
    sign(light) * cmath::pow((PQ_C1 + PQ_C2 * power) / (1.0 + PQ_C3 * power), PQ_M2)
}

/// # Panics
/// For not-a-number where the denominator is positive (`Math.Sign` throws in the C#).
fn expand(signal: f64) -> f64 {
    let power = cmath::pow(signal.abs(), 1.0 / PQ_M2);
    let denominator = PQ_C2 - PQ_C3 * power;
    if !(denominator > 0.0) {
        return f64::NAN;
    }
    let light = cmath::pow(max(power - PQ_C1, 0.0) / denominator, 1.0 / PQ_M1);
    sign(signal) * light / CONE_SCALE - CONE_SHIFT
}

/// `double.CompareTo`: not-a-number sorts before every number and equals itself.
fn compare_to(first: f64, second: f64) -> Ordering {
    if first < second {
        Ordering::Less
    } else if first > second {
        Ordering::Greater
    } else if first == second {
        Ordering::Equal
    } else if first.is_nan() {
        if second.is_nan() {
            Ordering::Equal
        } else {
            Ordering::Less
        }
    } else {
        Ordering::Greater
    }
}

/// `Math.IEEERemainder`, as .NET computes it.
fn ieee_remainder(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if y.is_nan() {
        return y;
    }

    let regular_mod = x % y;
    if regular_mod.is_nan() {
        return f64::NAN;
    }
    if regular_mod == 0.0 && x.is_sign_negative() {
        return -0.0;
    }

    let alternative_result = regular_mod - (y.abs() * sign(x));
    if alternative_result.abs() == regular_mod.abs() {
        let division_result = x / y;
        let rounded_result = division_result.round_ties_even();
        if rounded_result.abs() > division_result.abs() {
            return alternative_result;
        }

        return regular_mod;
    }

    if alternative_result.abs() < regular_mod.abs() {
        alternative_result
    } else {
        regular_mod
    }
}

/// Comparisons with the C# through the oracle (see `r5c_output_color::oracle_tests`).
#[cfg(test)]
mod oracle_tests {
    use super::super::r5c_output_color::oracle_tests::{read_cases, same, same_vector, Tally};
    use super::*;

    fn log2_code(scene: f64) -> f64 {
        log_curves::encode(LogCurve::CanonLog2, scene * 0.9)
    }

    fn log3_code(scene: f64) -> f64 {
        log_curves::encode(LogCurve::CanonLog3, scene * 0.9)
    }

    fn bt709_signal(light: f64) -> f64 {
        const ALPHA: f64 = 1.09929682680944;
        const BETA: f64 = 0.018053968510807;
        let level = light.abs();
        (if level < BETA {
            4.5 * level
        } else {
            ALPHA * cmath::pow(level, 0.45) - (ALPHA - 1.0)
        })
        .copysign(light)
    }

    fn highlight_chroma(intensity: f64) -> f64 {
        1.0 + 0.1961
            * cmath::pow(
                max(
                    0.0,
                    cmath::ln(1.0 + 26.8 * max(0.0, R5CGamutCompression::neutral_level(intensity)))
                        - cmath::ln(1.0 + 26.8 * 0.18),
                ),
                2.0981,
            )
    }

    /// The configurations of the oracle, in its order.
    fn compressions() -> Vec<R5CGamutCompression> {
        let to_bt709 = RgbColorSpace::create_conversion_matrix(&RgbColorSpace::CINEMA_GAMUT, &RgbColorSpace::BT709);
        let to_bt2020 = RgbColorSpace::create_conversion_matrix(&RgbColorSpace::CINEMA_GAMUT, &RgbColorSpace::BT2020);
        let white2 = log_curves::decode(LogCurve::CanonLog2, 1.0) / 0.9;
        let white3 = log_curves::decode(LogCurve::CanonLog3, 1.0) / 0.9;
        let floor2 = log_curves::decode(LogCurve::CanonLog2, 0.0) / 0.9;
        vec![
            R5CGamutCompression::new(to_bt709, log2_code, white2, f64::NEG_INFINITY, f64::INFINITY, f64::NAN),
            R5CGamutCompression::new(to_bt709, log3_code, white3, floor2, white2, f64::NAN),
            R5CGamutCompression::new(to_bt2020, log2_code, white2, floor2, white2, f64::NAN),
            R5CGamutCompression::new(
                Matrix3x3::IDENTITY,
                |scene| scene / 4.0,
                4.0,
                f64::NEG_INFINITY,
                6.0,
                5.0,
            ),
            R5CGamutCompression::new(to_bt709, bt709_signal, 1.0, floor2, white2, f64::NAN),
        ]
    }

    #[test]
    fn try_map_matches_the_oracle() {
        let Some(cases) = read_cases("gamut_compression_try_map") else {
            return;
        };
        let compressions = compressions();
        let mut tally = Tally::new("R5CGamutCompression::try_map and try_map_with_details");
        for mut case in cases {
            let compression = &compressions[case.i()];
            let (scene, mapped, destination, compressed) = (case.v(), case.b(), case.v(), case.b());
            let expected_details: Vec<f64> = (0..R5CGamutCompression::DETAIL_COUNT).map(|_| case.f()).collect();
            case.finish();

            let mut details = [-7.0; R5CGamutCompression::DETAIL_COUNT];
            let actual = compression.try_map_with_details(scene, Some(&mut details));
            let plain = compression.try_map(scene);
            let identical = match actual {
                Some((actual_destination, actual_compressed)) => {
                    mapped && same_vector(destination, actual_destination) && compressed == actual_compressed
                }
                None => !mapped,
            } && expected_details
                .iter()
                .zip(details.iter())
                .all(|(expected, actual)| same(*expected, *actual))
                && match (plain, actual) {
                    (Some((first, first_compressed)), Some((second, second_compressed))) => {
                        same_vector(first, second) && first_compressed == second_compressed
                    }
                    (None, None) => true,
                    _ => false,
                };
            tally.add(identical, || {
                format!(
                    "{scene:?}: {mapped} {destination:?} {compressed} {expected_details:?} against {actual:?} {details:?}, plain {plain:?}"
                )
            });
        }
        tally.finish();
    }

    #[test]
    fn try_restore_hue_matches_the_oracle() {
        let Some(cases) = read_cases("gamut_compression_try_restore_hue") else {
            return;
        };
        let mut tally = Tally::new("R5CGamutCompression::try_restore_hue");
        for mut case in cases {
            let (gain, original, mapped, done, restored) = (case.b(), case.v(), case.v(), case.b(), case.v());
            case.finish();
            let chroma_gain: Option<&dyn Fn(f64) -> f64> = if gain { Some(&highlight_chroma) } else { None };
            let actual = R5CGamutCompression::try_restore_hue(original, mapped, chroma_gain);
            let identical = match actual {
                Some(actual) => done && same_vector(restored, actual),
                None => !done,
            };
            tally.add(identical, || {
                format!("{original:?} {mapped:?}: {done} {restored:?} against {actual:?}")
            });
        }
        tally.finish();
    }

    #[test]
    fn try_clip_to_visible_matches_the_oracle() {
        let Some(cases) = read_cases("gamut_compression_try_clip_to_visible") else {
            return;
        };
        let mut tally = Tally::new("R5CGamutCompression::try_clip_to_visible");
        for mut case in cases {
            let (scene, visible, lifted) = (case.v(), case.b(), case.v());
            case.finish();
            let actual = R5CGamutCompression::try_clip_to_visible(scene);
            let identical = match actual {
                Some(actual) => visible && same_vector(lifted, actual),
                None => !visible,
            };
            tally.add(identical, || {
                format!("{scene:?}: {visible} {lifted:?} against {actual:?}")
            });
        }
        tally.finish();
    }

    #[test]
    fn try_locate_matches_the_oracle() {
        let Some(cases) = read_cases("gamut_compression_try_locate") else {
            return;
        };
        let mut tally = Tally::new("R5CGamutCompression::try_locate");
        for mut case in cases {
            let (scene, found, opponent, kept) = (case.v(), case.b(), case.v(), case.f());
            case.finish();
            let actual = R5CGamutCompression::try_locate(scene);
            let identical = found == actual.0 && same_vector(opponent, actual.1) && same(kept, actual.2);
            tally.add(identical, || {
                format!("{scene:?}: {found} {opponent:?} {kept} against {actual:?}")
            });
        }
        tally.finish();
    }

    #[test]
    fn neutral_level_matches_the_oracle() {
        let Some(cases) = read_cases("gamut_compression_neutral_level") else {
            return;
        };
        let mut tally = Tally::new("R5CGamutCompression::neutral_level");
        for mut case in cases {
            let (intensity, expected) = (case.f(), case.f());
            case.finish();
            let actual = R5CGamutCompression::neutral_level(intensity);
            tally.add(same(expected, actual), || {
                format!("{intensity}: {expected:e} against {actual:e}")
            });
        }
        tally.finish();
    }
}
