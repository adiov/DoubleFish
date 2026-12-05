//! Not a port of a C# test file: in-memory stand-ins for the Cinema RAW Light classes of the
//! FFmpeg folder behind the traits of `corrections::seams`. They hand out frames the test made
//! and write down how they were called. (The classes themselves are `seams::FFmpegSessions`;
//! `raw_clip_oracle_tests` runs them on a real clip.)

use std::sync::{Arc, Mutex};

use doublefish_crx::CrxScale;

use crate::api::{ColorTransform, ColorTransformKind, MediaInfo, RawDevelopmentSettings};
use crate::corrections::seams::{
    CinemaRawDecoder, CinemaRawFullDevelopment, CinemaRawReducedDevelopment, CinemaRawSessions, DevelopedFrame,
    FullDevelopmentOptions,
};
use crate::corrections::{Error, Result};
use crate::{CancellationToken, TimeSpan};

/// What the stand-ins were asked, in order.
#[derive(Clone, Default)]
pub(crate) struct Calls(Arc<Mutex<Vec<String>>>);

impl Calls {
    pub(crate) fn add(&self, call: String) {
        self.0.lock().unwrap().push(call);
    }

    pub(crate) fn all(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }

    /// The calls that start with `prefix`, without it.
    pub(crate) fn starting_with(&self, prefix: &str) -> Vec<String> {
        self.all().iter().filter_map(|call| call.strip_prefix(prefix).map(str::to_string)).collect()
    }
}

/// The frame of a number, or `None` for a frame that cannot be developed.
pub(crate) type Frames<T> = Box<dyn FnMut(i64) -> Option<Arc<Vec<T>>> + Send>;

/// Stands in for a `CinemaRawFullDevelopmentSession`.
pub(crate) struct FakeFullDevelopment {
    pub(crate) width: i32,
    pub(crate) height: i32,
    pub(crate) frame_count: i32,
    pub(crate) is_eos_r5c: bool,
    pub(crate) used_cuda: bool,
    pub(crate) frames: Frames<u16>,
    pub(crate) calls: Calls,
    pub(crate) current: Arc<Vec<u16>>,
}

impl FakeFullDevelopment {
    pub(crate) fn new(width: i32, height: i32, frame_count: i32, calls: &Calls, frames: Frames<u16>) -> FakeFullDevelopment {
        FakeFullDevelopment {
            width,
            height,
            frame_count,
            is_eos_r5c: false,
            used_cuda: false,
            frames,
            calls: calls.clone(),
            current: Arc::new(Vec::new()),
        }
    }
}

impl CinemaRawFullDevelopment for FakeFullDevelopment {
    fn frame_count(&self) -> i32 {
        self.frame_count
    }

    fn width(&self) -> i32 {
        self.width
    }

    fn height(&self) -> i32 {
        self.height
    }

    fn is_eos_r5c(&self) -> bool {
        self.is_eos_r5c
    }

    fn try_develop(&mut self, frame_index: i64, cancellation_token: &CancellationToken) -> Result<Option<DevelopedFrame<'_>>> {
        if cancellation_token.is_cancellation_requested() {
            return Err(Error::Cancelled);
        }

        self.calls.add(format!("develop {frame_index}"));
        let Some(frame) = (self.frames)(frame_index) else {
            return Ok(None);
        };
        assert_eq!((3 * self.width * self.height) as usize, frame.len(), "a developed frame has three samples per pixel");
        self.current = frame;
        Ok(Some(DevelopedFrame { rgb: &self.current, used_cuda: self.used_cuda }))
    }
}

/// Stands in for a `CinemaRawDevelopmentSession`.
pub(crate) struct FakeReducedDevelopment {
    pub(crate) frames: Frames<u8>,
    pub(crate) calls: Calls,
}

impl CinemaRawReducedDevelopment for FakeReducedDevelopment {
    fn read_planar_frame(&mut self, frame_index: i64, planar_rgb: &mut [u8], _cancellation_token: &CancellationToken) -> Result<()> {
        self.calls.add(format!("planar {frame_index}"));
        let frame = (self.frames)(frame_index).expect("the reduced development has every frame");
        planar_rgb.copy_from_slice(&frame);
        Ok(())
    }
}

/// Stands in for an opened `CinemaRawFrameSource`.
pub(crate) struct FakeDecoder {
    pub(crate) supports_native_bayer_analysis: bool,
    pub(crate) supports_analysis_dng: bool,
    /// `ReadBayerGreenAsync` fails with `FFmpegFailedException` when this is set.
    pub(crate) bayer_green_fails: bool,
    pub(crate) green: Frames<u16>,
    pub(crate) analysis_dng: String,
    pub(crate) rgb48: Frames<u8>,
    pub(crate) calls: Calls,
}

impl CinemaRawDecoder for FakeDecoder {
    fn supports_native_bayer_analysis(&self) -> bool {
        self.supports_native_bayer_analysis
    }

    fn read_bayer_green(
        &mut self,
        frame_index: i64,
        greyscale: &mut [u16],
        width: i32,
        height: i32,
        _cancellation_token: &CancellationToken,
    ) -> Result<()> {
        self.calls.add(format!("green {frame_index} {width}x{height}"));
        if self.bayer_green_fails {
            return Err(Error::Api(crate::api::Error::FFmpegFailed {
                message: "The decoder could not read the frame.".to_string(),
                exit_code: 1,
                error_output: String::new(),
            }));
        }

        greyscale.copy_from_slice(&(self.green)(frame_index).expect("the decoder has every frame"));
        Ok(())
    }

    fn supports_analysis_dng(&self) -> bool {
        self.supports_analysis_dng
    }

    fn get_analysis_dng(&mut self, frame_index: i64, _cancellation_token: &CancellationToken) -> Result<String> {
        self.calls.add(format!("dng {frame_index}"));
        Ok(self.analysis_dng.clone())
    }

    fn decode_frame(
        &mut self,
        frame_index: i64,
        rgb48: &mut [u8],
        quick_development: bool,
        half_size: bool,
        _cancellation_token: &CancellationToken,
    ) -> Result<()> {
        self.calls.add(format!("decode {frame_index} quick={quick_development} half={half_size}"));
        rgb48.copy_from_slice(&(self.rgb48)(frame_index).expect("the decoder has every frame"));
        Ok(())
    }
}

/// Opens a full development: the clip, the settings and the options of the call.
pub(crate) type OpenFull<'test> =
    Box<dyn Fn(&MediaInfo, &RawDevelopmentSettings, &FullDevelopmentOptions<'_>) -> Option<FakeFullDevelopment> + 'test>;

/// Stands in for the static members and the constructors of the three classes.
pub(crate) struct FakeSessions<'test> {
    pub(crate) can_consider: bool,
    pub(crate) open_full: OpenFull<'test>,
    /// Opens a reduced development of a width and a height.
    pub(crate) open_reduced: Box<dyn Fn(i32, i32) -> FakeReducedDevelopment + 'test>,
    /// `CinemaRawFrameSource.Open`; `None` is a machine without a decoder.
    pub(crate) open_decoder: Box<dyn Fn() -> Option<FakeDecoder> + 'test>,
    pub(crate) preview_frame_index: i64,
    pub(crate) calls: Calls,
}

impl<'test> FakeSessions<'test> {
    /// Sessions that open nothing until the test fills in what it needs.
    pub(crate) fn new(calls: &Calls) -> FakeSessions<'test> {
        FakeSessions {
            can_consider: true,
            open_full: Box::new(|_, _, _| None),
            open_reduced: Box::new(|_, _| panic!("no reduced development was expected")),
            open_decoder: Box::new(|| None),
            preview_frame_index: 0,
            calls: calls.clone(),
        }
    }
}

fn scale_name(scale: CrxScale) -> &'static str {
    match scale {
        CrxScale::Full => "full",
        CrxScale::Half => "half",
        CrxScale::Quarter => "quarter",
        CrxScale::Eighth => "eighth",
    }
}

impl CinemaRawSessions for FakeSessions<'_> {
    fn can_consider(&self, _source: &MediaInfo, settings: &RawDevelopmentSettings) -> bool {
        assert_eq!(&RawDevelopmentSettings::default(), settings, "CanConsider is asked with new settings");
        self.calls.add("consider".to_string());
        self.can_consider
    }

    fn try_open_full_development(
        &self,
        source: &MediaInfo,
        settings: &RawDevelopmentSettings,
        _cancellation_token: &CancellationToken,
        options: &FullDevelopmentOptions<'_>,
    ) -> Result<Option<Box<dyn CinemaRawFullDevelopment>>> {
        assert_eq!(
            &RawDevelopmentSettings { quick_development: settings.quick_development, ..RawDevelopmentSettings::default() },
            settings,
            "only QuickDevelopment differs from new settings"
        );
        self.calls.add(format!(
            "full {} quick={} lens={} fuse={} r5c={} rendering={} bands={} forward={}",
            scale_name(options.processing_scale),
            settings.quick_development,
            options.lens.is_some(),
            options.fuse_cuda_camera_matrix,
            options.use_r5c_stabilization_calibration,
            options.use_rendering_calibration,
            options.use_parallel_finest_bands,
            options.use_rendering_forward_for_stabilization,
        ));
        Ok((self.open_full)(source, settings, options).map(|session| Box::new(session) as Box<dyn CinemaRawFullDevelopment>))
    }

    fn open_reduced_development(
        &self,
        _source: &MediaInfo,
        settings: &RawDevelopmentSettings,
        color: &ColorTransform,
        width: i32,
        height: i32,
    ) -> Result<Box<dyn CinemaRawReducedDevelopment>> {
        assert_eq!(&RawDevelopmentSettings::default(), settings);
        assert_eq!(ColorTransformKind::None, color.kind);
        self.calls.add(format!("reduced {width}x{height}"));
        Ok(Box::new((self.open_reduced)(width, height)))
    }

    fn allocate_frame(&self, width: i32, height: i32) -> Result<Vec<u8>> {
        Ok(vec![0_u8; (width * height * 6) as usize])
    }

    fn get_preview_frame_index(&self, _source: &MediaInfo, time: TimeSpan) -> i64 {
        self.calls.add(format!("preview frame at {} ticks", time.ticks()));
        self.preview_frame_index
    }

    fn open_frame_source(&self, _source: &MediaInfo) -> Result<Box<dyn CinemaRawDecoder>> {
        self.calls.add("decoder".to_string());
        match (self.open_decoder)() {
            Some(decoder) => Ok(Box::new(decoder)),
            None => Err(Error::Api(crate::api::Error::FFmpegNotFound { message: "No Cinema RAW Light decoder was found.".to_string() })),
        }
    }
}
