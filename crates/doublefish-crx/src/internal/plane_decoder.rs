//! Port of modules/DoubleFish.Crx/src/DoubleFish.Crx/Internal/PlaneDecoder.cs.
//!
//! Differences in form, not in result: the C# keeps every line buffer of a plane in one pinned block
//! and hands pointers around; here every line is a `Vec<i32>` of its own and rows are named by where
//! they live. The staging of the finest bands (C# `UseFinestBandStorage` / `StageFinestBand` with a
//! shared slab, volatile row counters and a monitor) is expressed with borrowed slab pieces: a band
//! worker fills its piece in batches of [`FINEST_ROW_BATCH`] rows and, in the progressive mode, hands
//! each finished batch to the synthesis through a channel.

use std::sync::mpsc::{Receiver, Sender};

use super::cpu::multiversion;
use super::entropy_decoder::{decode_line, decode_qp_table, BandState, DecodeError};
use super::frame_header::FrameHeader;
use super::wavelet;
use crate::cancellation::CancellationToken;
use crate::crx_types::{CrxError, CrxStreamInfo};

/// Line buffers of one inverse wavelet level.
#[derive(Clone, Debug, Default)]
pub(crate) struct LevelState {
    /// Output line length.
    pub width: usize,
    /// ceil(height / 2).
    pub low_rows: usize,
    /// floor(height / 2).
    pub high_rows: usize,
    /// Next output row.
    pub row: usize,
    pub low: Vec<i32>,
    pub high_prev: Vec<i32>,
    pub high_cur: Vec<i32>,
    pub even_prev: Vec<i32>,
    pub even_cur: Vec<i32>,
    pub odd: Vec<i32>,
    pub tmp: Vec<i32>,
}

const STEP_TABLE: [i32; 8] = [0x28, 0x2D, 0x33, 0x39, 0x40, 0x48, 0, 0];
const STEP_LUT_MIN: i32 = -64;
const STEP_LUT_COUNT: usize = 320;
static STEP_LUT: [u32; STEP_LUT_COUNT] = build_step_lut();

const fn build_step_lut() -> [u32; STEP_LUT_COUNT] {
    let mut lut = [0u32; STEP_LUT_COUNT];
    let mut i = 0;
    while i < STEP_LUT_COUNT {
        lut[i] = step_slow(i as i32 + STEP_LUT_MIN);
        i += 1;
    }
    lut
}

const fn step_slow(q: i32) -> u32 {
    // Same integer expressions as the reference, including truncating division for negative values.
    if q / 6 >= 6 {
        return (STEP_TABLE[(q % 6) as usize] as u32) << (((q / 6 - 6) & 0x1F) as u32);
    }
    let r = q % 6;
    let index = if r > 0 { r } else { 0 };
    (STEP_TABLE[index as usize] >> (((6 - q / 6) & 0x1F) as u32)) as u32
}

#[inline]
fn step(q: i32) -> u32 {
    let index = q.wrapping_sub(STEP_LUT_MIN) as u32;
    if (index as usize) < STEP_LUT_COUNT {
        STEP_LUT[index as usize]
    } else {
        step_slow(q)
    }
}

/// Quantiser step tables of one frame, one per wavelet level (index 0 = coarsest).
#[derive(Clone, Debug)]
pub(crate) struct QuantTables {
    qp: Vec<i32>,
    lines: Vec<i32>,
    steps: Vec<Vec<u32>>,
    pub width: usize,
    /// Rows of the finest table.
    pub height: usize,
    pub heights: Vec<usize>,
    pub levels: usize,
}

impl QuantTables {
    pub fn new(plane_width: i32, plane_height: i32, levels: i32) -> QuantTables {
        let (pw, ph) = (plane_width as usize, plane_height as usize);
        let width = (pw >> 3) + usize::from((pw & 7) != 0);
        let height = (ph >> 1) + (ph & 1);
        let h4 = (ph >> 2) + usize::from((ph & 3) != 0);
        let h8 = (ph >> 3) + usize::from((ph & 7) != 0);
        let heights = match levels {
            3 => vec![h8, h4, height],
            2 => vec![h4, height],
            _ => vec![height],
        };
        let levels = levels.max(0) as usize;
        let steps = (0..levels)
            .map(|i| vec![0u32; width * heights[i]])
            .collect();
        QuantTables {
            qp: vec![0; width * height],
            lines: vec![0; 2 * (width + 2)],
            steps,
            width,
            height,
            heights,
            levels,
        }
    }

    /// The step table of a level, `width` values per row.
    pub fn table(&self, level: usize) -> &[u32] {
        &self.steps[level]
    }

    /// Decodes the quantiser parameters and builds the step tables of the `synth_levels` coarsest
    /// wavelet levels (at least the coarsest one, which the LL band uses). `data` starts at the table.
    pub fn decode(
        &mut self,
        data: &[u8],
        size: usize,
        synth_levels: usize,
        cancellation: &CancellationToken,
    ) -> Result<(), DecodeError> {
        let needed = synth_levels.max(1);
        decode_qp_table(
            data,
            size,
            self.width,
            self.height,
            &mut self.lines,
            &mut self.qp,
            cancellation,
        )?;
        if cancellation.is_cancellation_requested() {
            return Err(DecodeError::Canceled);
        }

        let (w, h) = (self.width, self.height);
        let qp = &self.qp;
        let row = |r: usize| &qp[w * r.min(h - 1)..][..w];
        let mut level = 0usize;
        if self.levels == 3 {
            let rows = self.heights[level];
            let dst = &mut self.steps[level];
            for r in 0..rows {
                let (r0, r1, r2, r3) = (row(4 * r), row(4 * r + 1), row(4 * r + 2), row(4 * r + 3));
                for c in 0..w {
                    let mut q = r0[c]
                        .wrapping_add(r1[c])
                        .wrapping_add(r2[c])
                        .wrapping_add(r3[c]);
                    q = (if q < 0 { 3i32 } else { 0 }).wrapping_add(q) >> 2;
                    dst[r * w + c] = step(q);
                }
            }
            level += 1;
        }
        if self.levels >= 2 && level < needed {
            let rows = self.heights[level];
            let dst = &mut self.steps[level];
            for r in 0..rows {
                let (r0, r1) = (row(2 * r), row(2 * r + 1));
                for c in 0..w {
                    dst[r * w + c] = step(r0[c].wrapping_add(r1[c]) / 2);
                }
            }
            level += 1;
        }
        if level < needed {
            let dst = &mut self.steps[level];
            for i in 0..w * h {
                dst[i] = step(qp[i]);
            }
        }
        Ok(())
    }
}

pub(crate) const MAX_QUANT: i32 = 0x168000;
pub(crate) const FINEST_ROW_BATCH: usize = 32;

/// The staged rows of one finest band, as the synthesis reads them: either the whole slab (the band
/// workers finished before the synthesis started) or batches that arrive while it runs.
pub(crate) struct StagedBand<'a> {
    stride: usize,
    height: usize,
    rows_read: usize,
    chunk: &'a [i32],
    chunk_first: usize,
    incoming: Option<Receiver<&'a [i32]>>,
}

impl<'a> StagedBand<'a> {
    /// All rows are staged already.
    pub fn complete(slab: &'a [i32], stride: usize, height: usize) -> StagedBand<'a> {
        StagedBand {
            stride,
            height,
            rows_read: 0,
            chunk: slab,
            chunk_first: 0,
            incoming: None,
        }
    }

    /// Rows arrive in batches from the worker that stages the band.
    pub fn progressive(
        incoming: Receiver<&'a [i32]>,
        stride: usize,
        height: usize,
    ) -> StagedBand<'a> {
        StagedBand {
            stride,
            height,
            rows_read: 0,
            chunk: &[],
            chunk_first: 0,
            incoming: Some(incoming),
        }
    }

    /// Moves to the next row; waits for its batch when it is not staged yet.
    fn advance(&mut self) -> Result<(), DecodeError> {
        let row = self.rows_read;
        self.rows_read += 1;
        if row >= self.height {
            return Err(DecodeError::BeyondLastRow);
        }
        while row >= self.chunk_first + self.chunk.len() / self.stride {
            let Some(incoming) = &self.incoming else {
                return Err(DecodeError::BeyondLastRow);
            };
            // A closed channel means the staging worker stopped: it failed or was cancelled.
            let next = incoming.recv().map_err(|_| DecodeError::Aborted)?;
            self.chunk_first += self.chunk.len() / self.stride;
            self.chunk = next;
        }
        Ok(())
    }

    /// The row `advance` moved to, with its two guard values.
    fn current(&self) -> &[i32] {
        let row = self.rows_read - 1 - self.chunk_first;
        &self.chunk[row * self.stride..][..self.stride]
    }
}

/// Which line of a level holds the row that `level_row` just produced.
#[derive(Clone, Copy)]
enum LevelLine {
    Even,
    Odd,
}

/// The inverse wavelet of one plane over borrowed band and level state.
struct Synthesis<'s, 'a> {
    sample: &'s [u8],
    quant: &'s QuantTables,
    /// All bands, or only those below `first_finest` when the finest ones are staged.
    bands: &'s mut [BandState],
    lv: &'s mut [LevelState],
    staged: Option<&'s mut [StagedBand<'a>; 3]>,
    first_finest: usize,
}

impl Synthesis<'_, '_> {
    /// Produces the next dequantised row of a band (the C# `BandRow`); read it with `band_row`.
    fn advance_band(&mut self, index: usize) -> Result<(), DecodeError> {
        match &mut self.staged {
            Some(staged) if index >= self.first_finest => {
                staged[index - self.first_finest].advance()
            }
            _ => decode_band_row(&mut self.bands[index], self.sample, self.quant, None),
        }
    }

    /// Returns the next output line of wavelet level `level` (0 = coarsest).
    fn level_row(&mut self, level: usize) -> Result<LevelLine, DecodeError> {
        let r = self.lv[level].row;
        self.lv[level].row += 1;
        if r == 0 {
            self.compute_low(level)?;
            if self.lv[level].high_rows > 0 {
                self.compute_high(level)?;
                let s = &mut self.lv[level];
                wavelet::vertical_first(&s.low, &s.high_cur, &mut s.even_cur, s.width);
            } else {
                let s = &mut self.lv[level];
                let w = s.width;
                s.even_cur[..w].copy_from_slice(&s.low[..w]);
            }
            return Ok(LevelLine::Even);
        }
        if (r & 1) == 0 {
            return Ok(LevelLine::Even); // computed together with the odd line before it
        }

        let k = r >> 1;
        if k + 1 < self.lv[level].low_rows {
            self.compute_low(level)?;
            {
                let s = &mut self.lv[level];
                std::mem::swap(&mut s.high_prev, &mut s.high_cur);
                std::mem::swap(&mut s.even_prev, &mut s.even_cur);
            }
            if k + 1 < self.lv[level].high_rows {
                self.compute_high(level)?;
                let s = &mut self.lv[level];
                wavelet::vertical_step(
                    &s.low,
                    &s.high_prev,
                    &s.high_cur,
                    &s.even_prev,
                    &mut s.even_cur,
                    &mut s.odd,
                    s.width,
                );
            } else {
                let s = &mut self.lv[level];
                wavelet::vertical_last_odd(
                    &s.low,
                    &s.high_prev,
                    &s.even_prev,
                    &mut s.even_cur,
                    &mut s.odd,
                    s.width,
                );
            }
        } else {
            let s = &mut self.lv[level];
            wavelet::vertical_last_even(&s.high_cur, &s.even_cur, &mut s.odd, s.width);
        }
        Ok(LevelLine::Odd)
    }

    fn compute_low(&mut self, level: usize) -> Result<(), DecodeError> {
        let from_level = if level == 0 {
            self.advance_band(0)?;
            None
        } else {
            Some(self.level_row(level - 1)?)
        };
        self.advance_band(3 * level + 1)?;

        let (lower, upper) = self.lv.split_at_mut(level);
        let s = &mut upper[0];
        let ll: &[i32] = match from_level {
            None => &band_row(self.bands, &self.staged, self.first_finest, 0)[1..],
            Some(LevelLine::Even) => &lower[level - 1].even_cur,
            Some(LevelLine::Odd) => &lower[level - 1].odd,
        };
        let hl = band_row(self.bands, &self.staged, self.first_finest, 3 * level + 1);
        wavelet::horizontal_inverse(ll, hl, &mut s.low, s.width, &mut s.tmp);
        Ok(())
    }

    fn compute_high(&mut self, level: usize) -> Result<(), DecodeError> {
        self.advance_band(3 * level + 2)?;
        self.advance_band(3 * level + 3)?;
        let s = &mut self.lv[level];
        let lh = &band_row(self.bands, &self.staged, self.first_finest, 3 * level + 2)[1..];
        let hh = band_row(self.bands, &self.staged, self.first_finest, 3 * level + 3);
        wavelet::horizontal_inverse(lh, hh, &mut s.high_cur, s.width, &mut s.tmp);
        Ok(())
    }

    /// Decodes the plane into `dst` (row stride `stride` samples).
    fn run(
        &mut self,
        synth: usize,
        w: usize,
        h: usize,
        dst: &mut [i16],
        stride: usize,
        cancellation: &CancellationToken,
    ) -> Result<(), DecodeError> {
        for y in 0..h {
            if (y & 7) == 0 && cancellation.is_cancellation_requested() {
                return Err(DecodeError::Canceled);
            }
            let out = &mut dst[y * stride..][..w];
            if synth == 0 {
                self.advance_band(0)?;
                wavelet::narrow(
                    &band_row(self.bands, &self.staged, self.first_finest, 0)[1..],
                    out,
                    w,
                );
            } else {
                let s = match self.level_row(synth - 1)? {
                    LevelLine::Even => &self.lv[synth - 1].even_cur,
                    LevelLine::Odd => &self.lv[synth - 1].odd,
                };
                wavelet::narrow(s, out, w);
            }
        }
        Ok(())
    }
}

/// The row the last `advance_band(index)` produced, with its guard values at both ends.
fn band_row<'x>(
    bands: &'x [BandState],
    staged: &'x Option<&mut [StagedBand<'_>; 3]>,
    first_finest: usize,
    index: usize,
) -> &'x [i32] {
    match staged {
        Some(staged) if index >= first_finest => staged[index - first_finest].current(),
        _ => &bands[index].out,
    }
}

/// Decodes and dequantises the next row of a band (the C# `DecodeBandRow`). The row goes to the
/// band's own `out` line, or to `staging` (a row of `width` + 2 values) when one is given.
fn decode_band_row(
    b: &mut BandState,
    sample: &[u8],
    quant: &QuantTables,
    staging: Option<&mut [i32]>,
) -> Result<(), DecodeError> {
    if b.row >= b.height {
        return Err(DecodeError::BeyondLastRow);
    }
    let w = b.width;
    if b.empty {
        b.row += 1;
        // `begin` clears the regular line buffer. A staged row can retain an earlier frame.
        if let Some(o) = staging {
            o[..w + 2].fill(0);
        }
        return Ok(());
    }
    let row = b.row;
    decode_line(b, sample)?;

    let cur: &[i32] = if (row & 1) != 0 { &b.line_a } else { &b.line_b };
    let cur = &cur[1..=w];
    let o: &mut [i32] = match staging {
        Some(o) => &mut o[..w + 2],
        None => &mut b.out[..w + 2],
    };
    let q = &quant.table(b.q_level)[b.q_width * row.min(b.q_height - 1)..][..b.q_width];
    dequantise(cur, q, b.q_mult, b.q_base as u32, b.q_shift, &mut o[1..=w]);
    o[0] = o[1];
    o[w + 1] = o[w];
    Ok(())
}

multiversion! {
    /// Inverse quantisation of one row: every quantiser entry covers 1 << `shift` coefficients.
    /// The C# has an AVX2 branch here (eight quantiser entries at a time); it computes the same
    /// wrapping 32-bit products as its scalar loop, which is what the body states.
    fn dequantise = dequantise_body(cur: &[i32], q: &[u32], mult: u32, qbase: u32, shift: u32, values: &mut [i32])
}

#[inline(always)]
fn dequantise_body(cur: &[i32], q: &[u32], mult: u32, qbase: u32, shift: u32, values: &mut [i32]) {
    let quantiser = |entry: u32| {
        wavelet::clamp(
            qbase.wrapping_add(entry.wrapping_mul(mult) >> 3) as i32,
            1,
            MAX_QUANT,
        )
    };
    if shift == 0 {
        for ((d, &c), &entry) in values.iter_mut().zip(cur).zip(q) {
            *d = c.wrapping_mul(quantiser(entry));
        }
    } else {
        let step = 1usize << shift;
        for ((d, c), &entry) in values.chunks_mut(step).zip(cur.chunks(step)).zip(q) {
            let qv = quantiser(entry);
            for (d, &c) in d.iter_mut().zip(c) {
                *d = c.wrapping_mul(qv);
            }
        }
    }
}

/// Stages one finest band (the C# `StageFinestBand`): decodes every row of the band into its slab
/// piece of `height` rows of `width` + 2 values. With `ready`, every finished batch of
/// [`FINEST_ROW_BATCH`] rows is handed to the synthesis.
pub(crate) fn stage_finest_band<'a>(
    band: &mut BandState,
    sample: &[u8],
    quant: &QuantTables,
    destination: &'a mut [i32],
    cancellation: &CancellationToken,
    ready: Option<Sender<&'a [i32]>>,
) -> Result<(), DecodeError> {
    let stride = band.width + 2;
    let destination = destination.split_at_mut(band.height * stride).0;
    let mut row = 0usize;
    for batch in destination.chunks_mut(FINEST_ROW_BATCH * stride) {
        for o in batch.chunks_mut(stride) {
            if (row & 7) == 0 && cancellation.is_cancellation_requested() {
                return Err(DecodeError::Canceled);
            }
            // Entropy still keeps its quantized prediction rows. Write the separate dequantized row
            // and its guard values to the staging slab before making them visible to synthesis.
            decode_band_row(band, sample, quant, Some(o))?;
            row += 1;
        }
        if let Some(ready) = &ready {
            let finished: &'a [i32] = batch;
            // A closed channel means the synthesis stopped: nobody needs the rest.
            ready.send(finished).map_err(|_| DecodeError::Aborted)?;
        }
    }
    Ok(())
}

/// Of several workers' results: a real failure before a cancellation, a cancellation before success.
pub(crate) fn first_failure(
    results: impl IntoIterator<Item = Result<(), DecodeError>>,
) -> Result<(), DecodeError> {
    let mut cancelled: Option<DecodeError> = None;
    for result in results {
        match result {
            Ok(()) => {}
            Err(e) if !e.is_cancellation() => return Err(e),
            Err(e) => {
                if cancelled != Some(DecodeError::Canceled) {
                    cancelled = Some(e);
                }
            }
        }
    }
    match cancelled {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Decodes one component plane of one frame: entropy decoding of the needed sub-bands, inverse
/// quantisation and as many inverse wavelet levels as the requested scale asks for, streamed line by
/// line so that only line buffers are touched. One instance per plane; not shared between threads.
#[derive(Clone, Debug)]
pub(crate) struct PlaneDecoder {
    levels: usize,
    /// [0] = LL size ... [levels] = full plane size.
    widths: Vec<usize>,
    heights: Vec<usize>,
    bands: Vec<BandState>,
    lv: Vec<LevelState>,
    plane: usize,
    /// Inverse levels of the current decode.
    synth: usize,
}

impl PlaneDecoder {
    pub fn new(
        info: &CrxStreamInfo,
        plane: usize,
        quant: &QuantTables,
    ) -> Result<PlaneDecoder, CrxError> {
        let levels = info.wavelet_levels as usize;
        let mut widths = vec![0usize; levels + 1];
        let mut heights = vec![0usize; levels + 1];
        widths[levels] = info.plane_width() as usize;
        heights[levels] = info.plane_height() as usize;
        for l in (1..=levels).rev() {
            widths[l - 1] = (widths[l] + 1) >> 1;
            heights[l - 1] = (heights[l] + 1) >> 1;
        }

        let mut decoder = PlaneDecoder {
            levels,
            widths,
            heights,
            bands: vec![BandState::default(); 3 * levels + 1],
            lv: vec![LevelState::default(); levels],
            plane,
            synth: 0,
        };

        // Geometry.
        let shift0 = 3 - levels as i32;
        decoder.set_band(0, decoder.widths[0], decoder.heights[0], 0, shift0, quant)?;
        for j in 0..levels {
            let (w, h) = (decoder.widths[j + 1], decoder.heights[j + 1]);
            let shift = j as i32 + 3 - levels as i32;
            decoder.set_band(3 * j + 1, w >> 1, (h + 1) >> 1, j, shift, quant)?;
            decoder.set_band(3 * j + 2, (w + 1) >> 1, h >> 1, j, shift, quant)?;
            decoder.set_band(3 * j + 3, w >> 1, h >> 1, j, shift, quant)?;
            let s = &mut decoder.lv[j];
            s.width = w;
            s.low_rows = (h + 1) >> 1;
            s.high_rows = h >> 1;
        }

        // Line buffers (the C# carves them out of one pinned block).
        for b in &mut decoder.bands {
            let stride = b.width + 2;
            b.line_a = vec![0; stride];
            b.line_b = vec![0; stride];
            b.kbuf = vec![0; stride];
            b.out = vec![0; stride];
        }
        for s in &mut decoder.lv {
            let w = s.width;
            s.low = vec![0; w];
            s.high_prev = vec![0; w];
            s.high_cur = vec![0; w];
            s.even_prev = vec![0; w];
            s.even_cur = vec![0; w];
            s.odd = vec![0; w];
            s.tmp = vec![0; ((w + 1) >> 1) + 1];
        }
        Ok(decoder)
    }

    fn set_band(
        &mut self,
        index: usize,
        width: usize,
        height: usize,
        level: usize,
        shift: i32,
        quant: &QuantTables,
    ) -> Result<(), CrxError> {
        if width < 1 || height < 1 {
            return Err(CrxError::NotSupported(
                "The picture is too small for its number of wavelet levels.".to_string(),
            ));
        }
        if shift < 0 || ((width - 1) >> shift) >= quant.width || height > quant.heights[level] {
            return Err(CrxError::NotSupported(
                "Sub-band geometry does not match the quantiser table layout.".to_string(),
            ));
        }
        let b = &mut self.bands[index];
        b.width = width;
        b.height = height;
        b.q_shift = shift as u32;
        b.q_level = level;
        b.q_width = quant.width;
        b.q_height = quant.heights[level];
        Ok(())
    }

    pub fn output_width(&self, synth_levels: usize) -> usize {
        self.widths[synth_levels]
    }

    pub fn output_height(&self, synth_levels: usize) -> usize {
        self.heights[synth_levels]
    }

    /// Prepares the decode of one frame. The header was validated against the sample length. Only the
    /// bands of the first `synth_levels` wavelet levels are opened.
    pub fn begin(&mut self, header: &FrameHeader, synth_levels: usize) {
        self.synth = synth_levels;
        for b in &mut self.bands {
            b.line_a.fill(0);
            b.line_b.fill(0);
            b.kbuf.fill(0);
            b.out.fill(0);
        }
        for s in &mut self.lv {
            s.low.fill(0);
            s.high_prev.fill(0);
            s.high_cur.fill(0);
            s.even_prev.fill(0);
            s.even_cur.fill(0);
            s.odd.fill(0);
            s.tmp.fill(0);
        }
        let partial = header.planes[self.plane].supports_partial;
        let band_count = 3 * synth_levels + 1;
        for i in 0..band_count {
            let b = &mut self.bands[i];
            let h = &header.bands[self.plane * FrameHeader::MAX_BANDS + i];
            b.buf = 0;
            b.cnt = 0;
            b.pos = h.offset as usize;
            b.limit = b.pos + h.data_size as usize;
            b.hard_end = b.limit + 8;
            b.row = 0;
            b.k = 0;
            b.s = 0;
            b.median = partial && i == 0;
            b.empty = h.data_size == 0;
            b.q_base = h.q_step_base;
            b.q_mult = h.q_step_mult;
        }
        for s in self.lv.iter_mut().take(synth_levels) {
            s.row = 0;
        }
    }

    /// Decodes the plane into `dst` (row stride `stride` samples).
    pub fn run(
        &mut self,
        sample: &[u8],
        quant: &QuantTables,
        dst: &mut [i16],
        stride: usize,
        cancellation: &CancellationToken,
    ) -> Result<(), DecodeError> {
        let (synth, w, h) = (
            self.synth,
            self.widths[self.synth],
            self.heights[self.synth],
        );
        let first_finest = self.first_finest_band();
        let mut synthesis = Synthesis {
            sample,
            quant,
            bands: &mut self.bands,
            lv: &mut self.lv,
            staged: None,
            first_finest,
        };
        synthesis.run(synth, w, h, dst, stride, cancellation)
    }

    fn first_finest_band(&self) -> usize {
        3 * (self.levels - 1) + 1
    }

    /// Slab size for the three finest bands (the C# `FinestBandStagingSamples`).
    pub fn finest_band_staging_samples(&self) -> usize {
        self.band_staging_samples(0) + self.band_staging_samples(1) + self.band_staging_samples(2)
    }

    pub fn band_staging_samples(&self, slot: usize) -> usize {
        let band = &self.bands[self.first_finest_band() + slot];
        band.height * (band.width + 2)
    }

    /// Stages finest band `slot` into its piece of the slab (test entry; the decoder goes through
    /// [`run_with_staged_finest_bands`](Self::run_with_staged_finest_bands)).
    #[cfg(test)]
    pub fn stage_finest_band(
        &mut self,
        slot: usize,
        sample: &[u8],
        quant: &QuantTables,
        destination: &mut [i32],
        cancellation: &CancellationToken,
    ) -> Result<(), DecodeError> {
        let index = self.first_finest_band() + slot;
        stage_finest_band(
            &mut self.bands[index],
            sample,
            quant,
            destination,
            cancellation,
            None,
        )
    }

    /// Full-size decode of the plane with its three finest bands entropy decoded on workers of their
    /// own into `storage` (the C# jobs 0..5 of `RunFinestJob` for this plane, followed by `RunPlane`).
    /// Not progressive: three band workers (two threads and the caller), then the synthesis on the
    /// caller. Progressive: three band threads, and the synthesis runs on the caller while rows arrive.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_staged_finest_bands(
        &mut self,
        sample: &[u8],
        quant: &QuantTables,
        storage: &mut [i32],
        dst: &mut [i16],
        stride: usize,
        cancellation: &CancellationToken,
        progressive: bool,
    ) -> Result<(), DecodeError> {
        let (synth, w, h) = (
            self.synth,
            self.widths[self.synth],
            self.heights[self.synth],
        );
        let first_finest = self.first_finest_band();
        let sizes = [
            self.band_staging_samples(0),
            self.band_staging_samples(1),
            self.band_staging_samples(2),
        ];
        let (coarse, finest) = self.bands.split_at_mut(first_finest);
        let [band0, band1, band2] = finest else {
            return Err(DecodeError::BeyondLastRow);
        };
        let geometry = [
            (band0.width + 2, band0.height),
            (band1.width + 2, band1.height),
            (band2.width + 2, band2.height),
        ];
        let (slab0, rest) = storage.split_at_mut(sizes[0]);
        let (slab1, rest) = rest.split_at_mut(sizes[1]);
        let slab2 = &mut rest[..sizes[2]];
        let lv = &mut self.lv;

        if !progressive {
            let staged = std::thread::scope(|scope| {
                let first = scope.spawn(|| {
                    stage_finest_band(band0, sample, quant, &mut *slab0, cancellation, None)
                });
                let second = scope.spawn(|| {
                    stage_finest_band(band1, sample, quant, &mut *slab1, cancellation, None)
                });
                let third =
                    stage_finest_band(band2, sample, quant, &mut *slab2, cancellation, None);
                [join(first), join(second), third]
            });
            first_failure(staged)?;
            // The last band job reconstructs its plane on the same worker.
            let mut rows = [
                StagedBand::complete(slab0, geometry[0].0, geometry[0].1),
                StagedBand::complete(slab1, geometry[1].0, geometry[1].1),
                StagedBand::complete(slab2, geometry[2].0, geometry[2].1),
            ];
            let mut synthesis = Synthesis {
                sample,
                quant,
                bands: coarse,
                lv,
                staged: Some(&mut rows),
                first_finest,
            };
            return synthesis.run(synth, w, h, dst, stride, cancellation);
        }

        std::thread::scope(|scope| {
            let (send0, receive0) = std::sync::mpsc::channel();
            let (send1, receive1) = std::sync::mpsc::channel();
            let (send2, receive2) = std::sync::mpsc::channel();
            let first = scope.spawn(move || {
                stage_finest_band(band0, sample, quant, slab0, cancellation, Some(send0))
            });
            let second = scope.spawn(move || {
                stage_finest_band(band1, sample, quant, slab1, cancellation, Some(send1))
            });
            let third = scope.spawn(move || {
                stage_finest_band(band2, sample, quant, slab2, cancellation, Some(send2))
            });
            let mut rows = [
                StagedBand::progressive(receive0, geometry[0].0, geometry[0].1),
                StagedBand::progressive(receive1, geometry[1].0, geometry[1].1),
                StagedBand::progressive(receive2, geometry[2].0, geometry[2].1),
            ];
            let synthesised = {
                let mut synthesis = Synthesis {
                    sample,
                    quant,
                    bands: coarse,
                    lv,
                    staged: Some(&mut rows),
                    first_finest,
                };
                synthesis.run(synth, w, h, dst, stride, cancellation)
            };
            // Closing the channels stops band workers whose rows nobody will read any more.
            drop(rows);
            first_failure([join(first), join(second), join(third), synthesised])
        })
    }
}

/// Joins a scoped worker; a panic of the worker continues on the caller.
pub(crate) fn join<T>(handle: std::thread::ScopedJoinHandle<'_, T>) -> T {
    match handle.join() {
        Ok(value) => value,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}
