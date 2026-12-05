//! Port of modules/DoubleFish.Crx/src/DoubleFish.Crx/CrxDecoder.cs.
//!
//! Threading keeps the decomposition of the C#, on scoped threads instead of the .NET thread pool:
//! - `plane_threads` 2..4: the four component planes are four jobs for that many workers
//!   (`Parallel.For(0, 4)`), the colour transform is split into `plane_threads` row ranges.
//! - finest-band workers (full size only): the three finest bands of planes 0 and 2 are entropy
//!   decoded by a worker each, planes 1 and 3 by one worker each (the eight jobs of `RunFinestJob`);
//!   a plane is synthesised when its three bands are staged, or, in the progressive mode, by one
//!   more worker per plane while the rows arrive.
//!
//! The colour transform has an AVX2 branch and a scalar branch in the C#; both give the same
//! integers. Here it is stated once per row over slices (see `convert`).

use crate::cancellation::CancellationToken;
use crate::crm_file::CrmFile;
use crate::crx_reduced_scale_correction::CrxReducedScaleCorrection;
use crate::crx_types::{CrxCfaLayout, CrxError, CrxScale, CrxStreamInfo};
use crate::internal::cpu::multiversion;
use crate::internal::entropy_decoder::DecodeError;
use crate::internal::frame_header::FrameHeader;
use crate::internal::plane_decoder::{first_failure, join, PlaneDecoder, QuantTables};
use crate::internal::wavelet::clamp;

const SAMPLE_PADDING: usize = 64;
const MAX_FINEST_BAND_SAMPLES: usize = 64 * 1024 * 1024 / std::mem::size_of::<i32>();

/// Decoder for the frames of one CRX stream. An instance owns all working memory (compressed frame,
/// line buffers, component planes) and reuses it from frame to frame, so decoding allocates nothing
/// large after the first frame of a given scale.
///
/// Threading: a decode call needs `&mut self`; use one instance per thread for frame-parallel work.
/// Instances share nothing. With `plane_threads` above 1 the four component planes of a frame are
/// decoded on worker threads inside the call.
#[derive(Debug)]
pub struct CrxDecoder {
    info: CrxStreamInfo,
    plane_threads: i32,
    header: FrameHeader,
    quant: QuantTables,
    plane_decoders: Vec<PlaneDecoder>,
    /// Intra-frame band workers are enabled (the C# `_finestWorkers`).
    finest_workers: bool,
    /// Progressive synthesis is enabled (the C# `_runProgressiveFinestJob`).
    progressive_finest: bool,

    sample: Vec<u8>,
    planes: Vec<i16>,
    finest_band_storage: Option<Vec<i32>>,
    finest_band_unavailable: bool,

    correction: CrxReducedScaleCorrection,
}

/// Where the colour transform writes.
enum ConvertTarget<'a> {
    /// Interleaved rows of 2 x plane width; plane row y fills rows 2y and 2y + 1.
    Mosaic {
        data: &'a mut [u16],
        layout: CrxCfaLayout,
    },
    /// R, G1, G2, B planes.
    Planes {
        red: &'a mut [u16],
        green1: &'a mut [u16],
        green2: &'a mut [u16],
        blue: &'a mut [u16],
    },
}

/// Constants of the colour transform for one call.
#[derive(Clone, Copy, Debug)]
struct ConvertParams {
    encoding_type: i32,
    median_bits: i32,
    bits_per_sample: i32,
    /// Reduced-scale level correction, in units of 1/1024 code.
    corrected: bool,
    k_red: i32,
    k_green: i32,
    k_blue: i32,
    k_green_diff: i32,
    k_plane: [i32; 4],
}

fn logical_processors() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

impl CrxDecoder {
    /// `info`: stream description from the container (`CrmVideoInfo::stream`). `plane_threads`: 1
    /// decodes the planes one after another on the calling thread; 2..4 uses that many workers.
    pub fn new(info: &CrxStreamInfo, plane_threads: i32) -> Result<CrxDecoder, CrxError> {
        Self::with_options(info, plane_threads, false, false)
    }

    /// Creates a decoder with optional intra-frame band workers for full-resolution playback.
    /// `parallel_finest_bands` allows up to eight workers and 64 MiB of reusable staging on supported
    /// full-resolution streams when four plane workers were requested.
    pub fn with_finest_bands(
        info: &CrxStreamInfo,
        plane_threads: i32,
        parallel_finest_bands: bool,
    ) -> Result<CrxDecoder, CrxError> {
        Self::with_options(info, plane_threads, parallel_finest_bands, false)
    }

    /// Creates a decoder with optional progressive synthesis for full component reads.
    /// `overlap_finest_synthesis` allows two more workers to synthesize full component planes as
    /// staged rows become available on systems with at least 16 logical processors.
    pub fn with_options(
        info: &CrxStreamInfo,
        plane_threads: i32,
        parallel_finest_bands: bool,
        overlap_finest_synthesis: bool,
    ) -> Result<CrxDecoder, CrxError> {
        if info.version != 0x200 {
            return Err(CrxError::NotSupported(format!(
                "CRX version 0x{:X} is not supported (only 0x200, the Cinema RAW Light variant).",
                info.version
            )));
        }
        if info.tile_count() != 1 {
            return Err(CrxError::NotSupported(format!(
                "Streams with {} tiles are not supported (only single-tile frames).",
                info.tile_count()
            )));
        }
        if info.plane_count != 4 {
            return Err(CrxError::NotSupported(
                "Only four-plane (Bayer) streams are supported.".to_string(),
            ));
        }
        if info.encoding_type != 3 && info.encoding_type != 0 {
            return Err(CrxError::NotSupported(format!(
                "Encoding type {} is not supported.",
                info.encoding_type
            )));
        }
        if info.wavelet_levels < 1 || info.wavelet_levels > 3 {
            return Err(CrxError::NotSupported(format!(
                "{} wavelet levels are not supported (1 to 3 are).",
                info.wavelet_levels
            )));
        }
        if info.plane_width() < 16 || info.plane_height() < 16 {
            return Err(CrxError::NotSupported(
                "Pictures smaller than 32 x 32 are not supported.".to_string(),
            ));
        }
        if info.plane_width() as i64 * info.plane_height() as i64 > 1 << 28 {
            return Err(CrxError::NotSupported(
                "Pictures of more than 2^30 samples are not supported.".to_string(),
            ));
        }

        let plane_threads = plane_threads.clamp(1, 4);
        let quant = QuantTables::new(info.plane_width(), info.plane_height(), info.wavelet_levels);
        let mut plane_decoders = Vec::with_capacity(4);
        for p in 0..4 {
            plane_decoders.push(PlaneDecoder::new(info, p, &quant)?);
        }
        let processors = logical_processors();
        let finest_workers = parallel_finest_bands
            && plane_threads == 4
            && processors >= 12
            && info.encoding_type == 3
            && info.wavelet_levels == 3;
        let progressive_finest = finest_workers && overlap_finest_synthesis && processors >= 16;

        Ok(CrxDecoder {
            info: info.clone(),
            plane_threads,
            header: FrameHeader::new(),
            quant,
            plane_decoders,
            finest_workers,
            progressive_finest,
            sample: Vec::new(),
            planes: Vec::new(),
            finest_band_storage: None,
            finest_band_unavailable: false,
            correction: CrxReducedScaleCorrection::default(),
        })
    }

    pub fn stream(&self) -> &CrxStreamInfo {
        &self.info
    }

    pub fn plane_threads(&self) -> i32 {
        self.plane_threads
    }

    /// Level correction applied by `decode_bayer` and `decode_bayer_planes` at the reduced scales
    /// (never at [`CrxScale::Full`], never by `decode_components`). Default:
    /// `CrxReducedScaleCorrection::default()`.
    pub fn reduced_scale_correction(&self) -> &CrxReducedScaleCorrection {
        &self.correction
    }

    /// Sets the level correction; `None` (the C# null) means [`CrxReducedScaleCorrection::none`],
    /// the plain colour transform of the low-pass bands.
    pub fn set_reduced_scale_correction(&mut self, value: Option<CrxReducedScaleCorrection>) {
        self.correction = value.unwrap_or_else(CrxReducedScaleCorrection::none);
    }

    /// Measures the level offsets of the reduced scales on one frame: decodes its component planes at
    /// full size and at every reduced scale and returns, per scale and plane, the mean of the reduced
    /// plane minus the mean of the full plane. Costs about one full decode plus three reduced ones and
    /// allocates the full-size component buffer for the duration of the call.
    pub fn measure_reduced_scale_correction(
        &mut self,
        frame: &[u8],
        cancellation: &CancellationToken,
    ) -> Result<CrxReducedScaleCorrection, CrxError> {
        cancellation.check()?;
        self.load_sample(frame);
        self.measure_core(frame.len(), cancellation)
    }

    /// File-reading variant of [`measure_reduced_scale_correction`](Self::measure_reduced_scale_correction).
    pub fn measure_reduced_scale_correction_file(
        &mut self,
        file: &CrmFile,
        frame_index: i32,
        cancellation: &CancellationToken,
    ) -> Result<CrxReducedScaleCorrection, CrxError> {
        cancellation.check()?;
        let size = self.load_sample_file(file, frame_index, cancellation)?;
        self.measure_core(size, cancellation)
    }

    fn measure_core(
        &mut self,
        sample_size: usize,
        cancellation: &CancellationToken,
    ) -> Result<CrxReducedScaleCorrection, CrxError> {
        let full = self.info.get_plane_size(CrxScale::Full);
        let full_count = full.width as usize * full.height as usize;
        let mut buffer = vec![0i16; 4 * full_count];
        let mut full_mean = [0.0f64; 4];
        let mut offsets = [0.0f64; CrxReducedScaleCorrection::VALUE_COUNT];
        self.decode_components_core(sample_size, CrxScale::Full, &mut buffer, cancellation)?;
        for (p, value) in full_mean.iter_mut().enumerate() {
            *value = mean(&buffer[p * full_count..(p + 1) * full_count]);
        }
        for (level, scale) in [CrxScale::Half, CrxScale::Quarter, CrxScale::Eighth]
            .into_iter()
            .enumerate()
        {
            if level >= self.info.wavelet_levels as usize {
                break;
            }
            let size = self.info.get_plane_size(scale);
            let count = size.width as usize * size.height as usize;
            self.decode_components_core(sample_size, scale, &mut buffer, cancellation)?;
            for p in 0..4 {
                offsets[4 * level + p] = mean(&buffer[p * count..(p + 1) * count]) - full_mean[p];
            }
        }
        CrxReducedScaleCorrection::new(&offsets)
    }

    /// Number of inverse wavelet levels a scale needs; fails when the stream has too few levels.
    fn synth_levels(&self, scale: CrxScale) -> Result<usize, CrxError> {
        let skip = match scale {
            CrxScale::Full => 0,
            CrxScale::Half => 1,
            CrxScale::Quarter => 2,
            CrxScale::Eighth => 3,
        };
        if skip > self.info.wavelet_levels {
            return Err(CrxError::NotSupported(format!(
                "Scale 1/{} needs {} wavelet levels; the stream has {}.",
                scale as i32, skip, self.info.wavelet_levels
            )));
        }
        Ok((self.info.wavelet_levels - skip) as usize)
    }

    // ---- public decode entry points ------------------------------------------------------------

    /// Decodes a frame to a Bayer mosaic of sample codes (`CrxStreamInfo::get_mosaic_size` at the
    /// given scale, row-major, no padding). At full scale the result equals the stored sensor codes.
    pub fn decode_bayer(
        &mut self,
        frame: &[u8],
        scale: CrxScale,
        mosaic: &mut [u16],
        cancellation: &CancellationToken,
    ) -> Result<(), CrxError> {
        cancellation.check()?;
        self.load_sample(frame);
        self.decode_bayer_core(frame.len(), scale, mosaic, cancellation)
    }

    /// Reads frame `frame_index` of `file` and decodes it as [`decode_bayer`](Self::decode_bayer).
    pub fn decode_bayer_file(
        &mut self,
        file: &CrmFile,
        frame_index: i32,
        scale: CrxScale,
        mosaic: &mut [u16],
        cancellation: &CancellationToken,
    ) -> Result<(), CrxError> {
        cancellation.check()?;
        let size = self.load_sample_file(file, frame_index, cancellation)?;
        self.decode_bayer_core(size, scale, mosaic, cancellation)
    }

    /// Decodes a frame to four separate colour planes (R, G of the red rows, G of the blue rows, B),
    /// each of `CrxStreamInfo::get_plane_size` samples.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_bayer_planes(
        &mut self,
        frame: &[u8],
        scale: CrxScale,
        red: &mut [u16],
        green1: &mut [u16],
        green2: &mut [u16],
        blue: &mut [u16],
        cancellation: &CancellationToken,
    ) -> Result<(), CrxError> {
        cancellation.check()?;
        self.load_sample(frame);
        self.decode_bayer_planes_core(frame.len(), scale, red, green1, green2, blue, cancellation)
    }

    /// File-reading variant of [`decode_bayer_planes`](Self::decode_bayer_planes).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_bayer_planes_file(
        &mut self,
        file: &CrmFile,
        frame_index: i32,
        scale: CrxScale,
        red: &mut [u16],
        green1: &mut [u16],
        green2: &mut [u16],
        blue: &mut [u16],
        cancellation: &CancellationToken,
    ) -> Result<(), CrxError> {
        cancellation.check()?;
        let size = self.load_sample_file(file, frame_index, cancellation)?;
        self.decode_bayer_planes_core(size, scale, red, green1, green2, blue, cancellation)
    }

    /// Decodes the four coded component planes without the colour transform (for encoding type 3: a
    /// luma-like plane, a blue-difference plane, the difference of the two greens, a red-difference
    /// plane; signed, zero-centred). `components` receives the four planes one after another, each of
    /// `CrxStreamInfo::get_plane_size` samples.
    pub fn decode_components(
        &mut self,
        frame: &[u8],
        scale: CrxScale,
        components: &mut [i16],
        cancellation: &CancellationToken,
    ) -> Result<(), CrxError> {
        cancellation.check()?;
        self.load_sample(frame);
        self.decode_components_core(frame.len(), scale, components, cancellation)
    }

    /// File-reading variant of [`decode_components`](Self::decode_components).
    pub fn decode_components_file(
        &mut self,
        file: &CrmFile,
        frame_index: i32,
        scale: CrxScale,
        components: &mut [i16],
        cancellation: &CancellationToken,
    ) -> Result<(), CrxError> {
        cancellation.check()?;
        let size = self.load_sample_file(file, frame_index, cancellation)?;
        self.decode_components_core(size, scale, components, cancellation)
    }

    // ---- implementation ------------------------------------------------------------------------

    fn ensure_sample(&mut self, size: usize) {
        if self.sample.len() < size + SAMPLE_PADDING {
            // Frames of a clip differ by about one percent; a little headroom avoids a second growth.
            self.sample = vec![0u8; size + size / 16 + SAMPLE_PADDING];
        }
        self.sample[size..size + SAMPLE_PADDING].fill(0);
    }

    fn load_sample(&mut self, frame: &[u8]) {
        self.ensure_sample(frame.len());
        self.sample[..frame.len()].copy_from_slice(frame);
    }

    fn load_sample_file(
        &mut self,
        file: &CrmFile,
        frame_index: i32,
        cancellation: &CancellationToken,
    ) -> Result<usize, CrxError> {
        if frame_index < 0 || frame_index >= file.frame_count() {
            return Err(CrxError::ArgumentOutOfRange(format!(
                "Frame {} is outside 0..{}.",
                frame_index,
                file.frame_count() - 1
            )));
        }
        let size = file.frames()[frame_index as usize].size as usize;
        self.ensure_sample(size);
        Ok(
            file.read_frame_cancellable(frame_index, &mut self.sample[..size], cancellation)?
                as usize,
        )
    }

    fn decode_bayer_core(
        &mut self,
        sample_size: usize,
        scale: CrxScale,
        mosaic: &mut [u16],
        cancellation: &CancellationToken,
    ) -> Result<(), CrxError> {
        let plane = self.info.get_plane_size(scale);
        let need = 4 * plane.width as usize * plane.height as usize;
        if mosaic.len() < need {
            return Err(CrxError::Argument(format!(
                "The mosaic buffer holds {} samples; {} are needed.",
                mosaic.len(),
                need
            )));
        }
        // Positions of R, G1, G2, B inside the 2 x 2 cell follow from the layout.
        let target = ConvertTarget::Mosaic {
            data: &mut mosaic[..need],
            layout: self.info.cfa_layout,
        };
        self.decode_and_convert(sample_size, scale, target, cancellation)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_bayer_planes_core(
        &mut self,
        sample_size: usize,
        scale: CrxScale,
        red: &mut [u16],
        green1: &mut [u16],
        green2: &mut [u16],
        blue: &mut [u16],
        cancellation: &CancellationToken,
    ) -> Result<(), CrxError> {
        let plane = self.info.get_plane_size(scale);
        let need = plane.width as usize * plane.height as usize;
        if red.len() < need || green1.len() < need || green2.len() < need || blue.len() < need {
            return Err(CrxError::Argument(format!(
                "Every colour plane buffer must hold {need} samples."
            )));
        }
        let target = ConvertTarget::Planes {
            red: &mut red[..need],
            green1: &mut green1[..need],
            green2: &mut green2[..need],
            blue: &mut blue[..need],
        };
        self.decode_and_convert(sample_size, scale, target, cancellation)
    }

    fn decode_components_core(
        &mut self,
        sample_size: usize,
        scale: CrxScale,
        components: &mut [i16],
        cancellation: &CancellationToken,
    ) -> Result<(), CrxError> {
        let plane = self.info.get_plane_size(scale);
        let need = 4 * plane.width as usize * plane.height as usize;
        if components.len() < need {
            return Err(CrxError::Argument(format!(
                "The component buffer holds {} samples; {} are needed.",
                components.len(),
                need
            )));
        }
        self.decode_planes(
            sample_size,
            scale,
            &mut components[..need],
            cancellation,
            true,
        )?;
        Ok(())
    }

    fn decode_and_convert(
        &mut self,
        sample_size: usize,
        scale: CrxScale,
        target: ConvertTarget<'_>,
        cancellation: &CancellationToken,
    ) -> Result<(), CrxError> {
        let plane = self.info.get_plane_size(scale);
        let count = 4 * plane.width as usize * plane.height as usize;
        let mut planes = std::mem::take(&mut self.planes);
        if planes.len() < count {
            planes = vec![0i16; count];
        }
        let params = self.correction_params(scale);
        let result = self
            .decode_planes(
                sample_size,
                scale,
                &mut planes[..count],
                cancellation,
                false,
            )
            .and_then(|(width, height)| {
                cancellation.check()?;
                convert_parallel(
                    &params,
                    &planes[..count],
                    width,
                    height,
                    target,
                    self.plane_threads as usize,
                );
                Ok(())
            });
        self.planes = planes;
        result
    }

    /// Decodes the four component planes into `planes`; returns the plane width and height.
    fn decode_planes(
        &mut self,
        sample_size: usize,
        scale: CrxScale,
        planes: &mut [i16],
        cancellation: &CancellationToken,
        allow_progressive_synthesis: bool,
    ) -> Result<(usize, usize), CrxError> {
        let synth = self.synth_levels(scale)?;
        self.header.parse(&self.sample[..sample_size], &self.info)?;
        if self.header.qp_size == 0 {
            return Err(CrxError::NotSupported(
                "Frames without a quantiser table are not supported.".to_string(),
            ));
        }
        self.quant.decode(
            &self.sample[self.header.qp_offset as usize..],
            self.header.qp_size as usize,
            synth,
            cancellation,
        )?;

        let plane_width = self.plane_decoders[0].output_width(synth);
        let plane_height = self.plane_decoders[0].output_height(synth);
        for decoder in &mut self.plane_decoders {
            decoder.begin(&self.header, synth);
        }
        let plane_size = plane_width * plane_height;
        let sample: &[u8] = &self.sample;
        let quant = &self.quant;

        if scale == CrxScale::Full && self.finest_workers && !self.finest_band_unavailable {
            // The C# `TryDecodeFinestBands`.
            let plane0_samples = self.plane_decoders[0].finest_band_staging_samples();
            if self.finest_band_storage.is_none() {
                let samples = plane0_samples + self.plane_decoders[2].finest_band_staging_samples();
                let mut storage: Vec<i32> = Vec::new();
                if samples > MAX_FINEST_BAND_SAMPLES || storage.try_reserve_exact(samples).is_err()
                {
                    self.finest_band_unavailable = true;
                } else {
                    storage.resize(samples, 0);
                    self.finest_band_storage = Some(storage);
                }
            }
            if let Some(storage) = &mut self.finest_band_storage {
                let progressive = allow_progressive_synthesis && self.progressive_finest;
                let (storage0, storage2) = storage.split_at_mut(plane0_samples);
                let [decoder0, decoder1, decoder2, decoder3] = self.plane_decoders.as_mut_slice()
                else {
                    return Err(DecodeError::BeyondLastRow.into());
                };
                let (dst0, rest) = planes.split_at_mut(plane_size);
                let (dst1, rest) = rest.split_at_mut(plane_size);
                let (dst2, dst3) = rest.split_at_mut(plane_size);
                // Jobs 0-5 stage the finest bands of planes 0 and 2. Jobs 6-7 decode the two
                // remaining planes with the ordinary line buffers.
                let results = std::thread::scope(|scope| {
                    let first = scope.spawn(move || {
                        decoder0.run_with_staged_finest_bands(
                            sample,
                            quant,
                            storage0,
                            dst0,
                            plane_width,
                            cancellation,
                            progressive,
                        )
                    });
                    let third = scope.spawn(move || {
                        decoder2.run_with_staged_finest_bands(
                            sample,
                            quant,
                            storage2,
                            dst2,
                            plane_width,
                            cancellation,
                            progressive,
                        )
                    });
                    let second = scope.spawn(move || {
                        decoder1.run(sample, quant, dst1, plane_width, cancellation)
                    });
                    let fourth = decoder3.run(sample, quant, dst3, plane_width, cancellation);
                    [join(first), join(second), join(third), fourth]
                });
                first_failure(results)?;
                return Ok((plane_width, plane_height));
            }
        }

        if self.plane_threads > 1 {
            let jobs: Vec<Job<'_>> = self
                .plane_decoders
                .iter_mut()
                .zip(planes.chunks_mut(plane_size))
                .map(|(decoder, dst)| -> Job<'_> {
                    Box::new(move || decoder.run(sample, quant, dst, plane_width, cancellation))
                })
                .collect();
            run_parallel(self.plane_threads as usize, jobs)?;
        } else {
            for (decoder, dst) in self
                .plane_decoders
                .iter_mut()
                .zip(planes.chunks_mut(plane_size))
            {
                decoder.run(sample, quant, dst, plane_width, cancellation)?;
            }
        }
        Ok((plane_width, plane_height))
    }

    /// Turns the per-plane offsets of the current scale into the constants of the colour transform
    /// (the C# `SetCorrection`).
    fn correction_params(&self, scale: CrxScale) -> ConvertParams {
        let c = &self.correction;
        let mut params = ConvertParams {
            encoding_type: self.info.encoding_type,
            median_bits: self.info.median_bits,
            bits_per_sample: self.info.bits_per_sample,
            corrected: scale != CrxScale::Full && !c.is_none(),
            k_red: 0,
            k_green: 0,
            k_blue: 0,
            k_green_diff: 0,
            k_plane: [0; 4],
        };
        if !params.corrected {
            return params;
        }
        let offset = |plane: i32| c.get_offset(scale, plane).unwrap_or(0.0);
        let (b0, b1, b2, b3) = (offset(0), offset(1), offset(2), offset(3));
        // Encoding type 3: R = Y + 1510/1024 C3, B = Y + 1927/1024 C1, G = Y - 168/1024 C1 - 585/1024 C3,
        // G1 = G + C2 / 2, G2 = G - C2 / 2; an offset b of a plane moves the colours by the same weights.
        params.k_red = (1024.0 * b0 + 1510.0 * b3).round_ties_even() as i32;
        params.k_blue = (1024.0 * b0 + 1927.0 * b1).round_ties_even() as i32;
        params.k_green = (1024.0 * b0 - 168.0 * b1 - 585.0 * b3).round_ties_even() as i32;
        params.k_green_diff = (512.0 * b2).round_ties_even() as i32;
        // Encoding type 0: the planes are the colours.
        params.k_plane = [
            (1024.0 * b0).round_ties_even() as i32,
            (1024.0 * b1).round_ties_even() as i32,
            (1024.0 * b2).round_ties_even() as i32,
            (1024.0 * b3).round_ties_even() as i32,
        ];
        params
    }
}

fn mean(values: &[i16]) -> f64 {
    let mut sum: i64 = 0;
    for &v in values {
        sum += v as i64;
    }
    sum as f64 / values.len() as f64
}

type Job<'a> = Box<dyn FnOnce() -> Result<(), DecodeError> + Send + 'a>;

/// `Parallel.For` over a few jobs with at most `workers` of them running at once; the caller is one
/// of the workers. After a failure no further job is started. A real failure is reported before a
/// cancellation.
fn run_parallel(workers: usize, jobs: Vec<Job<'_>>) -> Result<(), DecodeError> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    let workers = workers.clamp(1, jobs.len().max(1));
    let queue = Mutex::new(jobs.into_iter());
    let failed = AtomicBool::new(false);
    let work = || -> Vec<Result<(), DecodeError>> {
        let mut results = Vec::new();
        loop {
            if failed.load(Ordering::Relaxed) {
                break;
            }
            let job = match queue.lock() {
                Ok(mut queue) => queue.next(),
                Err(_) => None,
            };
            let Some(job) = job else { break };
            let result = job();
            if result.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
            results.push(result);
        }
        results
    };
    let results: Vec<Result<(), DecodeError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (1..workers).map(|_| scope.spawn(work)).collect();
        let mut all = work();
        for handle in handles {
            all.extend(join(handle));
        }
        all
    });
    first_failure(results)
}

// ---- colour transform ----------------------------------------------------------------------------

/// Splits the rows into `threads` ranges (the C# `RunConvertChunk`) and converts them on that many
/// workers; one range on the calling thread.
fn convert_parallel(
    params: &ConvertParams,
    planes: &[i16],
    width: usize,
    height: usize,
    target: ConvertTarget<'_>,
    threads: usize,
) {
    if threads <= 1 {
        convert_rows(params, planes, width, height, 0, height, target);
        return;
    }
    std::thread::scope(|scope| {
        let mut rest = Some(target);
        let mut last = None;
        for chunk in 0..threads {
            let y0 = (height as i64 * chunk as i64 / threads as i64) as usize;
            let y1 = (height as i64 * (chunk as i64 + 1) / threads as i64) as usize;
            let Some(remaining) = rest.take() else { break };
            let (part, tail) = remaining.split_rows(y1 - y0, width);
            rest = Some(tail);
            if chunk + 1 < threads {
                scope.spawn(move || convert_rows(params, planes, width, height, y0, y1, part));
            } else {
                last = Some((y0, y1, part));
            }
        }
        if let Some((y0, y1, part)) = last {
            convert_rows(params, planes, width, height, y0, y1, part);
        }
    });
}

impl<'a> ConvertTarget<'a> {
    /// Cuts off the first `rows` plane rows.
    fn split_rows(self, rows: usize, width: usize) -> (ConvertTarget<'a>, ConvertTarget<'a>) {
        match self {
            ConvertTarget::Mosaic { data, layout } => {
                let (head, tail) = data.split_at_mut(rows * 4 * width);
                (
                    ConvertTarget::Mosaic { data: head, layout },
                    ConvertTarget::Mosaic { data: tail, layout },
                )
            }
            ConvertTarget::Planes {
                red,
                green1,
                green2,
                blue,
            } => {
                let (r0, r1) = red.split_at_mut(rows * width);
                let (a0, a1) = green1.split_at_mut(rows * width);
                let (b0, b1) = green2.split_at_mut(rows * width);
                let (c0, c1) = blue.split_at_mut(rows * width);
                (
                    ConvertTarget::Planes {
                        red: r0,
                        green1: a0,
                        green2: b0,
                        blue: c0,
                    },
                    ConvertTarget::Planes {
                        red: r1,
                        green1: a1,
                        green2: b1,
                        blue: c1,
                    },
                )
            }
        }
    }
}

/// Colour transform from the four component planes to R, G1, G2, B sample codes for plane rows
/// `y0..y1` (the C# `ConvertRows` and `ConvertRowsCorrected`). `target` holds exactly these rows.
fn convert_rows(
    params: &ConvertParams,
    planes: &[i16],
    width: usize,
    height: usize,
    y0: usize,
    y1: usize,
    target: ConvertTarget<'_>,
) {
    convert_rows_versions(params, planes, width, height, y0, y1, target)
}

multiversion! {
    fn convert_rows_versions = convert_rows_body(params: &ConvertParams, planes: &[i16], width: usize, height: usize, y0: usize, y1: usize, target: ConvertTarget<'_>)
}

#[inline(always)]
fn convert_rows_body(
    params: &ConvertParams,
    planes: &[i16],
    width: usize,
    height: usize,
    y0: usize,
    y1: usize,
    target: ConvertTarget<'_>,
) {
    let w = width;
    let plane_size = w * height;
    let component = |plane: usize, y: usize| &planes[plane * plane_size + y * w..][..w];
    match target {
        ConvertTarget::Planes {
            red,
            green1,
            green2,
            blue,
        } => {
            let rows = red
                .chunks_mut(w)
                .zip(green1.chunks_mut(w))
                .zip(green2.chunks_mut(w))
                .zip(blue.chunks_mut(w));
            for (y, (((r, g1), g2), b)) in (y0..y1).zip(rows) {
                convert_row(
                    params,
                    component(0, y),
                    component(1, y),
                    component(2, y),
                    component(3, y),
                    r,
                    g1,
                    g2,
                    b,
                );
            }
        }
        ConvertTarget::Mosaic { data, layout } => {
            // One row of each colour, then interleaved into the two mosaic rows of the cell row.
            let mut line = vec![0u16; 4 * w];
            let (r, rest) = line.split_at_mut(w);
            let (g1, rest) = rest.split_at_mut(w);
            let (g2, b) = rest.split_at_mut(w);
            for (y, pair) in (y0..y1).zip(data.chunks_mut(4 * w)) {
                convert_row(
                    params,
                    component(0, y),
                    component(1, y),
                    component(2, y),
                    component(3, y),
                    r,
                    g1,
                    g2,
                    b,
                );
                let (top, bottom) = pair.split_at_mut(2 * w);
                match layout {
                    CrxCfaLayout::Rggb => {
                        interleave(top, r, g1);
                        interleave(bottom, g2, b);
                    }
                    CrxCfaLayout::Grbg => {
                        interleave(top, g1, r);
                        interleave(bottom, b, g2);
                    }
                    CrxCfaLayout::Gbrg => {
                        interleave(top, g2, b);
                        interleave(bottom, r, g1);
                    }
                    CrxCfaLayout::Bggr => {
                        interleave(top, b, g2);
                        interleave(bottom, g1, r);
                    }
                }
            }
        }
    }
}

/// row[2x] = even[x], row[2x + 1] = odd[x].
#[inline(always)]
fn interleave(row: &mut [u16], even: &[u16], odd: &[u16]) {
    for ((pair, &a), &b) in row.as_chunks_mut::<2>().0.iter_mut().zip(even).zip(odd) {
        *pair = [a, b];
    }
}

/// One row of the colour transform; every slice holds one value per cell.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn convert_row(
    params: &ConvertParams,
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    c3: &[i16],
    d0: &mut [u16],
    d1: &mut [u16],
    d2: &mut [u16],
    d3: &mut [u16],
) {
    let w = c0.len();
    let (c1, c2, c3) = (&c1[..w], &c2[..w], &c3[..w]);
    let (d0, d1, d2, d3) = (&mut d0[..w], &mut d1[..w], &mut d2[..w], &mut d3[..w]);
    if params.corrected {
        // Colour transform of the reduced scales with the level correction. Same weights as the plain
        // transform, evaluated with ten fractional bits so that an offset of a fraction of a code acts.
        // The greens are G + C2 / 2 and G - C2 / 2 rounded once; the constant 256 (a quarter code) is
        // the mean of the half code that the full-size transform adds to both greens of a cell whose
        // green difference is odd.
        if params.encoding_type == 3 {
            let bits = params.median_bits;
            let median = (1i32 << (bits - 1)) << 10;
            let max_val = (1i32 << bits) - 1;
            let add_r = median + 512 - params.k_red;
            let add_b = median + 512 - params.k_blue;
            let add_g1 = median + 512 + 256 - params.k_green - params.k_green_diff;
            let add_g2 = median + 512 + 256 - params.k_green + params.k_green_diff;
            for x in 0..w {
                let (p0, p1, p2, p3) = (
                    (c0[x] as i32) << 10,
                    c1[x] as i32,
                    (c2[x] as i32) << 9,
                    c3[x] as i32,
                );
                let g = p0 - 168 * p1 - 585 * p3;
                d0[x] = clamp((p0 + 1510 * p3 + add_r) >> 10, 0, max_val) as u16;
                d1[x] = clamp((g + p2 + add_g1) >> 10, 0, max_val) as u16;
                d2[x] = clamp((g - p2 + add_g2) >> 10, 0, max_val) as u16;
                d3[x] = clamp((p0 + 1927 * p1 + add_b) >> 10, 0, max_val) as u16;
            }
        } else {
            let median = ((1i32 << (params.bits_per_sample - 1)) << 10) + 512;
            let max_val = (1i32 << params.bits_per_sample) - 1;
            let k = params.k_plane;
            for x in 0..w {
                d0[x] = clamp((median + ((c0[x] as i32) << 10) - k[0]) >> 10, 0, max_val) as u16;
                d1[x] = clamp((median + ((c1[x] as i32) << 10) - k[1]) >> 10, 0, max_val) as u16;
                d2[x] = clamp((median + ((c2[x] as i32) << 10) - k[2]) >> 10, 0, max_val) as u16;
                d3[x] = clamp((median + ((c3[x] as i32) << 10) - k[3]) >> 10, 0, max_val) as u16;
            }
        }
    } else if params.encoding_type == 3 {
        let bits = params.median_bits;
        let median = (1i32 << (bits - 1)) << 10;
        let max_val = (1i32 << bits) - 1;
        for x in 0..w {
            let (p0, p1, p2, p3) = (c0[x] as i32, c1[x] as i32, c2[x] as i32, c3[x] as i32);
            let luma = median + (p0 << 10);
            let mut gr = luma - 168 * p1 - 585 * p3;
            let mag = ((gr.unsigned_abs().wrapping_add(512) >> 9) as i32) & !1;
            gr = if gr < 0 { -mag } else { mag };
            d0[x] = clamp((luma + 1510 * p3 + 512) >> 10, 0, max_val) as u16;
            d1[x] = clamp((p2 + gr + 1) >> 1, 0, max_val) as u16;
            d2[x] = clamp((gr - p2 + 1) >> 1, 0, max_val) as u16;
            d3[x] = clamp((luma + 1927 * p1 + 512) >> 10, 0, max_val) as u16;
        }
    } else {
        // Encoding type 0: the planes are the colour planes around the mid level.
        let median = 1i32 << (params.bits_per_sample - 1);
        let max_val = (1i32 << params.bits_per_sample) - 1;
        for x in 0..w {
            d0[x] = clamp(median + c0[x] as i32, 0, max_val) as u16;
            d1[x] = clamp(median + c1[x] as i32, 0, max_val) as u16;
            d2[x] = clamp(median + c2[x] as i32, 0, max_val) as u16;
            d3[x] = clamp(median + c3[x] as i32, 0, max_val) as u16;
        }
    }
}
