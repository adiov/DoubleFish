//! `System.TimeSpan`: a signed length of time counted in ticks of 100 nanoseconds.
//!
//! `std::time::Duration` cannot stand in for it: the C# compares trim points with zero and
//! reports negative ones as a settings problem, so the value must be able to be negative.

use std::ops::{Add, Neg, Sub};

/// A signed time interval in ticks of 100 nanoseconds, like .NET's `TimeSpan`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TimeSpan {
    ticks: i64,
}

impl TimeSpan {
    /// Ticks in one second (`TimeSpan.TicksPerSecond`).
    pub const TICKS_PER_SECOND: i64 = 10_000_000;

    /// `TimeSpan.Zero`.
    pub const ZERO: TimeSpan = TimeSpan { ticks: 0 };

    /// `new TimeSpan(ticks)`.
    pub const fn from_ticks(ticks: i64) -> TimeSpan {
        TimeSpan { ticks }
    }

    /// `TimeSpan.Ticks`.
    pub const fn ticks(self) -> i64 {
        self.ticks
    }

    /// `TimeSpan.FromSeconds(double)`: the seconds times ten million, cut off (not rounded) to
    /// whole ticks. `None` where .NET throws (not a number, or outside the range of ticks).
    pub fn try_from_seconds(seconds: f64) -> Option<TimeSpan> {
        let ticks = seconds * Self::TICKS_PER_SECOND as f64;
        if ticks.is_nan() || ticks > i64::MAX as f64 || ticks < i64::MIN as f64 {
            return None;
        }

        // `i64::MAX as f64` is 2^63, which .NET maps to TimeSpan.MaxValue; the saturating cast does too.
        Some(TimeSpan { ticks: ticks as i64 })
    }

    /// `TimeSpan.FromSeconds(double)`.
    ///
    /// # Panics
    /// Where .NET throws `OverflowException`: the value is not a number or does not fit.
    pub fn from_seconds(seconds: f64) -> TimeSpan {
        Self::try_from_seconds(seconds)
            .expect("TimeSpan overflowed because the duration is too long.")
    }

    /// `TimeSpan.TotalSeconds`.
    pub fn total_seconds(self) -> f64 {
        self.ticks as f64 / Self::TICKS_PER_SECOND as f64
    }
}

impl Add for TimeSpan {
    type Output = TimeSpan;

    /// Like the C# operator, which is `checked`: panics on overflow.
    fn add(self, other: TimeSpan) -> TimeSpan {
        TimeSpan { ticks: self.ticks.checked_add(other.ticks).expect("TimeSpan overflowed because the duration is too long.") }
    }
}

impl Sub for TimeSpan {
    type Output = TimeSpan;

    /// Like the C# operator, which is `checked`: panics on overflow.
    fn sub(self, other: TimeSpan) -> TimeSpan {
        TimeSpan { ticks: self.ticks.checked_sub(other.ticks).expect("TimeSpan overflowed because the duration is too long.") }
    }
}

impl Neg for TimeSpan {
    type Output = TimeSpan;

    fn neg(self) -> TimeSpan {
        TimeSpan { ticks: self.ticks.checked_neg().expect("Negating the minimum value of a twos complement number is invalid.") }
    }
}

#[cfg(test)]
mod tests {
    use super::TimeSpan;

    /// Values from .NET 10 (`TimeSpan.FromSeconds(x).Ticks`).
    #[test]
    fn from_seconds_cuts_off_to_whole_ticks_like_dotnet() {
        for (seconds, ticks) in [
            (10.0, 100_000_000_i64),
            (0.1, 1_000_000),
            (1.0 / 3.0, 3_333_333),
            (2.9999999999, 29_999_999),
            (-1.5, -15_000_000),
            (1e-8, 0),
            (0.00000015, 1),
            (123.4567891234, 1_234_567_891),
        ] {
            assert_eq!(ticks, TimeSpan::from_seconds(seconds).ticks(), "{seconds}");
        }

        assert_eq!(0.3333333, TimeSpan::from_seconds(1.0 / 3.0).total_seconds());
        assert!(TimeSpan::try_from_seconds(f64::NAN).is_none());
        assert!(TimeSpan::try_from_seconds(1e300).is_none());
    }
}
