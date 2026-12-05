//! Port of `src/DoubleFish.Core/Timing`: timecode arithmetic (frame numbers and labels,
//! drop-frame counting).

pub mod source_timecode_readout;
pub(crate) mod timecode_counting;

pub(crate) use timecode_counting::TimecodeCounting;

#[cfg(test)]
mod tests;
