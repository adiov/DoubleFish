//! Port of src/DoubleFish.Core/Corrections/RawAnalysisFrameReader.cs.
//!
//! Builds tone-compressed analysis frames from a reusable Cinema RAW Light decoder.
//!
//! The decoders are those of the FFmpeg folder, named through the traits of [`super::seams`]
//! (the classes themselves outside the tests).

use doublefish_crx::CrxScale;

use super::seams::{CinemaRawDecoder, CinemaRawFullDevelopment, CinemaRawSessions, FullDevelopmentOptions};
use super::{raw_bayer_analysis, throw_if_cancellation_requested, Error, Result};
use crate::api::{MediaInfo, RawDevelopmentSettings};
use crate::support::cmath;
use crate::CancellationToken;

/// Builds tone-compressed analysis frames from a reusable Cinema RAW Light decoder. Dropping it
/// is the C# `Dispose` (it drops the session and the decoder).
pub(crate) struct RawAnalysisFrameReader<'sessions> {
    /// Where the C# calls the static `CinemaRawDevelopmentSession.AllocateFrame`.
    sessions: &'sessions dyn CinemaRawSessions,
    managed: Option<Box<dyn CinemaRawFullDevelopment>>,
    decoder: Option<Box<dyn CinemaRawDecoder>>,
    developed: Option<Vec<u8>>,
    native_green: Option<Vec<u16>>,
    use_native_green: bool,
    half_size: bool,
    decoded_width: i32,
    decoded_height: i32,
    width: i32,
    height: i32,
    frame_count: i64,
}

impl<'sessions> RawAnalysisFrameReader<'sessions> {
    fn new(
        source: &MediaInfo,
        desired_width: i32,
        managed: Option<Box<dyn CinemaRawFullDevelopment>>,
        sessions: &'sessions dyn CinemaRawSessions,
    ) -> Result<RawAnalysisFrameReader<'sessions>> {
        let half_size = managed.is_none() && source.width >= 2 * desired_width && source.width % 2 == 0 && source.height % 2 == 0;
        let (decoded_width, decoded_height) = match &managed {
            Some(managed) => (managed.width(), managed.height()),
            None if half_size => (source.width / 2, source.height / 2),
            None => (source.width, source.height),
        };
        let width = decoded_width.min(desired_width);
        let height = (f64::from(decoded_height) * f64::from(width) / f64::from(decoded_width)).round_ties_even() as i32;
        let frame_count = match &managed {
            Some(managed) => i64::from(managed.frame_count()),
            None => source.estimated_frame_count(),
        };
        let mut decoder = None;
        let mut use_native_green = false;
        if managed.is_none() {
            let opened = sessions.open_frame_source(source)?;
            use_native_green = opened.supports_native_bayer_analysis();
            decoder = Some(opened);
        }

        Ok(RawAnalysisFrameReader {
            sessions,
            managed,
            decoder,
            developed: None,
            native_green: None,
            use_native_green,
            half_size,
            decoded_width,
            decoded_height,
            width,
            height,
            frame_count,
        })
    }

    pub(crate) fn width(&self) -> i32 {
        self.width
    }

    pub(crate) fn height(&self) -> i32 {
        self.height
    }

    pub(crate) fn frame_count(&self) -> i64 {
        self.frame_count
    }

    /// `OpenAsync`.
    pub(crate) fn open(
        source: &MediaInfo,
        desired_width: i32,
        cancellation_token: &CancellationToken,
        sessions: &'sessions dyn CinemaRawSessions,
    ) -> Result<RawAnalysisFrameReader<'sessions>> {
        let quick = RawDevelopmentSettings { quick_development: true, ..RawDevelopmentSettings::default() };
        let mut managed = None;
        for processing_scale in [CrxScale::Quarter, CrxScale::Half, CrxScale::Full] {
            managed = sessions.try_open_full_development(
                source,
                &quick,
                cancellation_token,
                &FullDevelopmentOptions { processing_scale, ..FullDevelopmentOptions::default() },
            )?;
            if managed.is_some() {
                break;
            }
        }

        RawAnalysisFrameReader::new(source, desired_width, managed, sessions)
    }

    /// `ReadAsync`.
    pub(crate) fn read(&mut self, frame_index: i64, cancellation_token: &CancellationToken) -> Result<Vec<f32>> {
        if let Some(managed) = self.managed.as_mut() {
            let Some(rgb) = managed.try_develop(frame_index, cancellation_token)? else {
                return Err(Error::invalid_data("The RAW clip could not develop a frame for motion analysis."));
            };

            return build_proxy(
                rgb.rgb,
                self.decoded_width,
                self.decoded_height,
                self.width,
                self.height,
                3,
                1,
                cancellation_token,
                LOG_SCALE,
            );
        }

        let fallback = self.decoder.as_mut().expect("a reader without a session has a decoder");
        if self.use_native_green {
            let native_green = self.native_green.get_or_insert_with(|| vec![0_u16; (self.width * self.height) as usize]);
            match fallback.read_bayer_green(frame_index, native_green, self.width, self.height, cancellation_token) {
                Ok(()) => {
                    return build_proxy(native_green, self.width, self.height, self.width, self.height, 1, 0, cancellation_token, 16.0);
                }
                // `catch (FFmpegFailedException) when (fallback.SupportsAnalysisDng)`.
                Err(Error::Api(crate::api::Error::FFmpegFailed { .. })) if fallback.supports_analysis_dng() => {
                    self.use_native_green = false;
                }
                Err(error) => return Err(error),
            }
        }

        if fallback.supports_analysis_dng() {
            let dng = fallback.get_analysis_dng(frame_index, cancellation_token)?;
            let raw_green = raw_bayer_analysis::try_read(
                &dng,
                if self.half_size { self.decoded_width * 2 } else { self.decoded_width },
                if self.half_size { self.decoded_height * 2 } else { self.decoded_height },
                self.width,
                self.height,
                cancellation_token,
            )?;
            if let Some(raw_green) = raw_green {
                return Ok(raw_green);
            }
        }

        if self.developed.is_none() {
            self.developed = Some(self.sessions.allocate_frame(self.decoded_width, self.decoded_height)?);
        }

        let developed = self.developed.as_mut().expect("the frame was allocated above");
        fallback.decode_frame(frame_index, developed, self.half_size, self.half_size, cancellation_token)?;
        // `MemoryMarshal.Cast<byte, ushort>` on the little-endian machines the engine runs on.
        let words: Vec<u16> = developed.chunks_exact(2).map(|word| u16::from_le_bytes([word[0], word[1]])).collect();
        build_proxy(&words, self.decoded_width, self.decoded_height, self.width, self.height, 3, 1, cancellation_token, LOG_SCALE)
    }
}

/// The C# default of `log_scale`.
pub(crate) const LOG_SCALE: f64 = 128.0;

/// `RawAnalysisFrameReader.BuildProxy`: the mean of one channel over the block of samples behind
/// every proxy pixel, compressed with a logarithm.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_proxy(
    samples: &[u16],
    width: i32,
    height: i32,
    proxy_width: i32,
    proxy_height: i32,
    pixel_stride: i32,
    channel: i32,
    token: &CancellationToken,
    log_scale: f64,
) -> Result<Vec<f32>> {
    let mut proxy = vec![0_f32; (proxy_width * proxy_height) as usize];
    for y in 0..proxy_height {
        throw_if_cancellation_requested(token)?;
        let top = (i64::from(y) * i64::from(height) / i64::from(proxy_height)) as i32;
        let bottom = (i64::from(y + 1) * i64::from(height) / i64::from(proxy_height)) as i32;
        for x in 0..proxy_width {
            let left = (i64::from(x) * i64::from(width) / i64::from(proxy_width)) as i32;
            let right = (i64::from(x + 1) * i64::from(width) / i64::from(proxy_width)) as i32;
            let mut sum = 0_i64;
            for row in top..bottom {
                let start = (row * width + left) * pixel_stride + channel;
                let end = start + (right - left) * pixel_stride;
                let mut index = start;
                while index < end {
                    sum += i64::from(samples[index as usize]);
                    index += pixel_stride;
                }
            }

            // Preserve shadow texture for matching linear RAW development.
            let mean = sum as f64 / f64::from((right - left) * (bottom - top));
            proxy[(y * proxy_width + x) as usize] = cmath::ln(1.0 + mean / log_scale) as f32;
        }
    }

    Ok(proxy)
}
