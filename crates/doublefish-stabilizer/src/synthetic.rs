//! Port of modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer/Synthetic/SyntheticClip.cs.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::analysis_options::AnalysisOptions;
use crate::conventions::motion_model;
use crate::dotnet::{clamp_f64, cmath, format_fixed, max_f64};
use crate::error::{ProviderError, StabilizerError};
use crate::frames::{LumaImage, StereoLumaFrame};
use crate::lens_model::{EyeProjection, StereoFisheyeLens};
use crate::mat3::Mat3;
use crate::parallel::{self, CancellationToken};
use crate::stabilization_analyzer::{self, AnalysisProgress, AnalysisRequest, AnalysisResult};
use crate::trajectory::FrameStatus;
use crate::trajectory_comparison::{self, AxisDifference};

/// The texture painted on the inside of the synthetic scene's sphere.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SyntheticTexture {
    /// Overlapping rectangles of random brightness, slightly blurred: many strong, sharp corners. The easiest case for the detector.
    #[default]
    Blocks = 0,

    /// Band-limited fractal noise (six octaves of smooth value noise, amplitudes falling with frequency)
    /// with no straight edges or sharp corners: soft, natural-looking detail. Harder for the detector.
    Fractal = 1,
}

/// Parameters of the synthetic test clip.
#[derive(Clone, Debug, PartialEq)]
pub struct SyntheticOptions {
    /// Full-resolution frame size the lens geometry refers to. The renderer draws directly at the working size.
    pub source_width: i32,
    pub source_height: i32,
    pub frame_count: i32,
    pub fps_numerator: i32,
    pub fps_denominator: i32,

    /// The scene is the inside of a textured sphere of this radius around the rig centre.
    pub sphere_radius_metres: f64,

    /// Distance between the two lenses.
    pub baseline_metres: f64,

    /// Signal-independent noise, standard deviation relative to full scale 1.0 (linear light).
    pub read_noise: f64,

    /// Signal-dependent noise: standard deviation = shot_noise * sqrt(signal).
    pub shot_noise: f64,

    pub seed: u32,

    /// Multiplies the scene's light before the noise is added: 1 = mid grey at 0.18.
    pub exposure: f64,

    /// False (default): samples are clamped at zero and the area outside the image circle is exactly zero.
    /// True: like black-subtracted RAW data: the noise may take a sample below zero, and the unlit area outside
    /// the image circle carries the read noise too.
    pub sensor_black: bool,

    /// Slow deliberate pan: amplitude (degrees) and period (seconds) of a sine.
    pub pan_sweep_degrees: f64,
    pub pan_sweep_seconds: f64,
    pub tilt_sweep_degrees: f64,
    pub tilt_sweep_seconds: f64,
    pub roll_sweep_degrees: f64,
    pub roll_sweep_seconds: f64,

    /// Scale of the hand-shake jitter (sum of sines from 2 to 11 Hz); 1 = about 0.15 degrees rms per frame at 59.94 fps.
    pub jitter_scale: f64,

    /// Constant rotation rates in degrees per frame, added to the sweeps (camera yaw / pitch / roll angles).
    pub pan_rate_degrees_per_frame: f64,
    pub tilt_rate_degrees_per_frame: f64,
    pub roll_rate_degrees_per_frame: f64,

    /// Which texture the scene carries.
    pub texture: SyntheticTexture,

    /// Scales the texture's deviation from mid grey (0.18): 1 = full contrast, 0 = a flat grey scene.
    pub texture_contrast: f64,

    /// Lens; `None` = a 190-degree dual fisheye with a 6-term polynomial, scaled to the source size.
    pub lens: Option<StereoFisheyeLens>,
}

impl Default for SyntheticOptions {
    fn default() -> Self {
        SyntheticOptions {
            source_width: 8192,
            source_height: 4320,
            frame_count: 620,
            fps_numerator: 60000,
            fps_denominator: 1001,
            sphere_radius_metres: 3.0,
            baseline_metres: 0.06,
            read_noise: 0.004,
            shot_noise: 0.012,
            seed: 1,
            exposure: 1.0,
            sensor_black: false,
            pan_sweep_degrees: 12.0,
            pan_sweep_seconds: 9.0,
            tilt_sweep_degrees: 3.0,
            tilt_sweep_seconds: 7.0,
            roll_sweep_degrees: 2.5,
            roll_sweep_seconds: 5.0,
            jitter_scale: 1.0,
            pan_rate_degrees_per_frame: 0.0,
            tilt_rate_degrees_per_frame: 0.0,
            roll_rate_degrees_per_frame: 0.0,
            texture: SyntheticTexture::Blocks,
            texture_contrast: 1.0,
            lens: None,
        }
    }
}

const FACE: usize = 1024;
const MID_GREY: f32 = 0.18;

struct RayTable {
    width: usize,
    height: usize,
    origin_x: f64,
    scale: f64,
    x: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    valid: Vec<bool>,
}

struct Rng {
    state: u32,
}

impl Rng {
    fn new(seed: u32) -> Rng {
        Rng {
            state: if seed == 0 { 0xDEAD_BEEF } else { seed },
        }
    }

    fn next_double(&mut self) -> f64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 17;
        self.state ^= self.state << 5;
        (self.state >> 8) as f64 / 16777216.0
    }
}

fn hash(a: u32, b: u32, c: u32, d: u32) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for v in [a, b, c, d] {
        h ^= v
            .wrapping_add(0x9E37_79B9)
            .wrapping_add(h << 6)
            .wrapping_add(h >> 2);
        h = h.wrapping_mul(0x0100_0193);
        h ^= h >> 15;
    }

    if h == 0 {
        0x0123_4567
    } else {
        h
    }
}

/// This module's own synthetic test clip: the inside of a textured sphere seen through a dual
/// fisheye, with known per-frame camera rotations (slow sweep + jitter on all three axes), sensor
/// noise and a stereo baseline. Fully deterministic for given options.
pub struct SyntheticClip {
    options: SyntheticOptions,
    lens: StereoFisheyeLens,
    cube: Vec<Vec<f32>>,
    tables: Mutex<HashMap<i32, Arc<(RayTable, RayTable)>>>,
    render_nanos: AtomicU64,

    /// Camera frame to world frame, per frame.
    pub camera_to_world: Vec<Mat3>,

    /// Ground truth per-frame motion in the default conventions (index f = from f-1 to f), degrees.
    pub true_motion_pan: Vec<f64>,
    pub true_motion_tilt: Vec<f64>,
    pub true_motion_roll: Vec<f64>,

    /// Ground truth path = component-wise running sum of the true motions, degrees.
    pub true_path_pan: Vec<f64>,
    pub true_path_tilt: Vec<f64>,
    pub true_path_roll: Vec<f64>,
}

impl SyntheticClip {
    /// `None` = the default options.
    pub fn new(options: Option<SyntheticOptions>) -> SyntheticClip {
        let options = options.unwrap_or_default();
        let lens = options
            .lens
            .clone()
            .unwrap_or_else(|| Self::default_lens(options.source_width, options.source_height));
        let n = options.frame_count.max(0) as usize;
        let mut camera_to_world = vec![Mat3::IDENTITY; n];
        let (mut true_motion_pan, mut true_motion_tilt, mut true_motion_roll) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut true_path_pan, mut true_path_tilt, mut true_path_roll) =
            (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let fps = options.fps_numerator as f64 / options.fps_denominator as f64;
        const DEG: f64 = PI / 180.0;
        let mut rng = Rng::new(options.seed.wrapping_mul(2654435761).wrapping_add(12345));
        let frequency = [2.3, 4.1, 7.7, 11.3];
        let amplitude = [0.40, 0.25, 0.12, 0.06];
        let mut phase = [[0.0f64; 4]; 3];
        for axis in phase.iter_mut() {
            for value in axis.iter_mut() {
                *value = rng.next_double() * 2.0 * PI;
            }
        }

        let jitter = |axis: usize, t: f64| -> f64 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += amplitude[k] * cmath::sin(2.0 * PI * frequency[k] * t + phase[axis][k]);
            }

            sum * options.jitter_scale * (if axis == 2 { 0.7 } else { 1.0 })
        };

        for (f, camera) in camera_to_world.iter_mut().enumerate() {
            let frame = f as f64;
            let t = frame / fps;
            let yaw = options.pan_sweep_degrees
                * cmath::sin(2.0 * PI * t / options.pan_sweep_seconds)
                + jitter(0, t)
                + options.pan_rate_degrees_per_frame * frame;
            let pitch = options.tilt_sweep_degrees
                * cmath::sin(2.0 * PI * t / options.tilt_sweep_seconds + 0.7)
                + jitter(1, t)
                + options.tilt_rate_degrees_per_frame * frame;
            let roll = options.roll_sweep_degrees
                * cmath::sin(2.0 * PI * t / options.roll_sweep_seconds + 1.9)
                + jitter(2, t)
                + options.roll_rate_degrees_per_frame * frame;
            *camera = Mat3::ry(yaw * DEG) * Mat3::rx(pitch * DEG) * Mat3::rz(roll * DEG);
        }

        for f in 1..n {
            let increment = camera_to_world[f - 1].transpose() * camera_to_world[f];
            (true_motion_pan[f], true_motion_tilt[f], true_motion_roll[f]) =
                motion_model::from_camera_increment(&increment, None);
            true_path_pan[f] = true_path_pan[f - 1] + true_motion_pan[f];
            true_path_tilt[f] = true_path_tilt[f - 1] + true_motion_tilt[f];
            true_path_roll[f] = true_path_roll[f - 1] + true_motion_roll[f];
        }

        let cube = Self::build_texture(&options, &mut rng);
        SyntheticClip {
            options,
            lens,
            cube,
            tables: Mutex::new(HashMap::new()),
            render_nanos: AtomicU64::new(0),
            camera_to_world,
            true_motion_pan,
            true_motion_tilt,
            true_motion_roll,
            true_path_pan,
            true_path_tilt,
            true_path_roll,
        }
    }

    pub fn options(&self) -> &SyntheticOptions {
        &self.options
    }

    pub fn lens(&self) -> &StereoFisheyeLens {
        &self.lens
    }

    /// The path the METHOD yields from perfect measurements: the running sum of the true per-frame
    /// motions, re-anchored every `drift_span` frames to the true rotation over the span expressed as one
    /// (pan, tilt, roll) triple (note 05, 4.5a). It differs from the plain running sum because rotations do
    /// not commute (second-order terms); this is a property of the method, not an estimation error. With
    /// `anchor_clip_end` (the default of the analysis; C# default true) the last frame is anchored too:
    /// against the frame one span earlier, the difference spread over the frames after the last regular anchor.
    pub fn ideal_path(
        &self,
        drift_span: i32,
        anchor_clip_end: bool,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = self.camera_to_world.len();
        let (mut pan, mut tilt, mut roll) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let last = n as i64 - 1;
        let span = drift_span as i64;
        let tail = anchor_clip_end && span > 0 && last > span && last % span != 0;
        for f in 1..n {
            pan[f] = pan[f - 1] + self.true_motion_pan[f];
            tilt[f] = tilt[f - 1] + self.true_motion_tilt[f];
            roll[f] = roll[f - 1] + self.true_motion_roll[f];
            let regular = span > 0 && f as i64 % span == 0;
            if !regular && !(tail && f as i64 == last) {
                continue;
            }

            let g = (f as i64 - span) as usize;
            let from = if regular {
                g
            } else {
                (last / span * span) as usize
            };
            let count = f - from;
            let (dp, dt, dr) = motion_model::from_camera_increment(
                &(self.camera_to_world[g].transpose() * self.camera_to_world[f]),
                None,
            );
            let (ep, et, er) = (
                (pan[f] - pan[g] - dp) / count as f64,
                (tilt[f] - tilt[g] - dt) / count as f64,
                (roll[f] - roll[g] - dr) / count as f64,
            );
            for i in 1..=count {
                pan[from + i] -= i as f64 * ep;
                tilt[from + i] -= i as f64 * et;
                roll[from + i] -= i as f64 * er;
            }
        }

        (pan, tilt, roll)
    }

    /// Time spent rendering (summed over threads).
    pub fn render_time(&self) -> Duration {
        Duration::from_nanos(self.render_nanos.load(Ordering::Relaxed))
    }

    /// `None` = default analysis options.
    pub fn create_request(&self, analysis_options: Option<AnalysisOptions>) -> AnalysisRequest {
        AnalysisRequest {
            frame_count: self.options.frame_count,
            fps_numerator: self.options.fps_numerator,
            fps_denominator: self.options.fps_denominator,
            source_height: self.options.source_height,
            lens: self.lens.clone(),
            options: analysis_options.unwrap_or_default(),
        }
    }

    /// The frame provider for the analysis.
    pub fn provide(
        &self,
        frame_index: i32,
        working_height: i32,
    ) -> Result<Option<StereoLumaFrame>, ProviderError> {
        let start = Instant::now();
        if frame_index < 0 || frame_index as usize >= self.camera_to_world.len() {
            return Err(format!("Frame {frame_index} is outside the synthetic clip.").into());
        }

        if working_height <= 0 {
            return Err(format!("Working height {working_height} is not positive.").into());
        }

        let tables = self.tables(working_height)?;
        let frame = StereoLumaFrame::new(
            self.render(frame_index as usize, &tables.0, true)?,
            self.render(frame_index as usize, &tables.1, false)?,
        );
        self.render_nanos
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(Some(frame))
    }

    /// A 190-degree dual fisheye on a 36.0448 x 19.008 mm sensor area (public optical design data, note 03 section 6), scaled to the frame.
    pub fn default_lens(source_width: i32, source_height: i32) -> StereoFisheyeLens {
        const SENSOR_WIDTH_NM: f64 = 36_044_800.0;
        let sensor_height_nm = SENSOR_WIDTH_NM * source_height as f64 / source_width as f64;
        StereoFisheyeLens::from_sensor_geometry(
            source_width,
            SENSOR_WIDTH_NM,
            sensor_height_nm,
            9_250_000.0,
            0.0,
            -9_250_000.0,
            0.0,
            17_060_578.0,
            190.0,
            Some(&[
                0.38027, -6.8598, 22.823669, -46.43227, 49.545078, -19.376539,
            ]),
            1.0,
            1.0,
            1.0,
            1.0,
        )
    }

    fn tables(&self, working_height: i32) -> Result<Arc<(RayTable, RayTable)>, StabilizerError> {
        let mut tables = self.tables.lock().expect("no panic while the lock is held");
        if let Some(pair) = tables.get(&working_height) {
            return Ok(pair.clone());
        }

        let shrink = (self.options.source_height / working_height).max(1);
        let half = self.options.source_width / 2;
        let (ew, eh) = (
            (half / shrink) as usize,
            (self.options.source_height / shrink) as usize,
        );
        let pair = Arc::new((
            Self::build_table(&EyeProjection::new(&self.lens.left)?, half, shrink, ew, eh),
            Self::build_table(&EyeProjection::new(&self.lens.right)?, 0, shrink, ew, eh),
        ));
        tables.insert(working_height, pair.clone());
        Ok(pair)
    }

    fn build_table(
        projection: &EyeProjection,
        origin_x: i32,
        shrink: i32,
        ew: usize,
        eh: usize,
    ) -> RayTable {
        let mut table = RayTable {
            width: ew,
            height: eh,
            origin_x: origin_x as f64,
            scale: shrink as f64,
            x: vec![0.0; ew * eh],
            y: vec![0.0; ew * eh],
            z: vec![0.0; ew * eh],
            valid: vec![false; ew * eh],
        };
        let limit = projection.lens().field_of_view_degrees * 0.5 * PI / 180.0;
        let rows = parallel::map(eh, 8, |y| {
            let ys = (y as f64 + 0.5) * shrink as f64 - 0.5;
            let mut row: Vec<Option<(f32, f32, f32)>> = vec![None; ew];
            for (x, entry) in row.iter_mut().enumerate() {
                let xs = origin_x as f64 + (x as f64 + 0.5) * shrink as f64 - 0.5;
                if let Some((rx, ry, rz, theta)) = projection.try_pixel_to_ray(xs, ys) {
                    if theta <= limit {
                        *entry = Some((rx as f32, ry as f32, rz as f32));
                    }
                }
            }

            row
        });
        for (y, row) in rows.iter().enumerate() {
            for (x, entry) in row.iter().enumerate() {
                if let Some((rx, ry, rz)) = entry {
                    let i = y * ew + x;
                    table.x[i] = *rx;
                    table.y[i] = *ry;
                    table.z[i] = *rz;
                    table.valid[i] = true;
                }
            }
        }

        table
    }

    fn render(
        &self,
        frame: usize,
        table: &RayTable,
        left_eye: bool,
    ) -> Result<LumaImage, StabilizerError> {
        let options = &self.options;
        let c = &self.camera_to_world[frame];
        let (m00, m01, m02) = (c.m00 as f32, c.m01 as f32, c.m02 as f32);
        let (m10, m11, m12) = (c.m10 as f32, c.m11 as f32, c.m12 as f32);
        let (m20, m21, m22) = (c.m20 as f32, c.m21 as f32, c.m22 as f32);
        let bx = ((if left_eye { -0.5 } else { 0.5 }) * options.baseline_metres) as f32;
        let (ox, oy, oz) = (m00 * bx, m10 * bx, m20 * bx);
        let radius = options.sphere_radius_metres as f32;
        let k = radius * radius - (ox * ox + oy * oy + oz * oz);
        let (read2, shot2) = (
            (options.read_noise * options.read_noise) as f32,
            (options.shot_noise * options.shot_noise) as f32,
        );
        let noisy = read2 > 0.0 || shot2 > 0.0;
        let exposure = options.exposure as f32;
        let sensor_black = options.sensor_black;
        let (w, h) = (table.width, table.height);
        let mut pixels = vec![0f32; w * h];
        for y in 0..h {
            let mut state = hash(
                options.seed,
                frame as u32,
                if left_eye { 1 } else { 2 },
                y as u32,
            );
            let o = y * w;
            for x in 0..w {
                let i = o + x;
                let mut v = 0f32;
                if table.valid[i] {
                    let (dx, dy, dz) = (table.x[i], table.y[i], table.z[i]);
                    let (wx, wy, wz) = (
                        m00 * dx + m01 * dy + m02 * dz,
                        m10 * dx + m11 * dy + m12 * dz,
                        m20 * dx + m21 * dy + m22 * dz,
                    );
                    let ow = ox * wx + oy * wy + oz * wz;
                    let t = -ow + (ow * ow + k).sqrt();
                    v = self.sample(ox + t * wx, oy + t * wy, oz + t * wz);
                    if exposure != 1.0 {
                        v *= exposure;
                    }
                } else if !sensor_black {
                    continue;
                }

                if noisy {
                    // Sum of four 16-bit uniforms: close to Gaussian, unit variance after scaling.
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let a = state;
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let b = state;
                    let g = ((a & 0xFFFF) + (a >> 16) + (b & 0xFFFF) + (b >> 16)) as f32
                        * (1f32 / 65536f32)
                        - 2f32;
                    v += g * 1.7320508f32 * (read2 + shot2 * v).sqrt();
                    if v < 0.0 && !sensor_black {
                        v = 0.0;
                    }
                }

                pixels[i] = v;
            }
        }

        LumaImage::new(w as i32, h as i32, pixels, table.origin_x, 0.0, table.scale)
    }

    fn sample(&self, x: f32, y: f32, z: f32) -> f32 {
        let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
        let (face, u, v) = if ax >= ay && ax >= az {
            (if x > 0.0 { 0 } else { 1 }, y / ax, z / ax)
        } else if ay >= az {
            (if y > 0.0 { 2 } else { 3 }, x / ay, z / ay)
        } else {
            (if z > 0.0 { 4 } else { 5 }, x / az, y / az)
        };

        let last = (FACE - 1) as f32;
        let (fu, fv) = ((u + 1f32) * 0.5f32 * last, (v + 1f32) * 0.5f32 * last);
        let (mut iu, mut iv) = (fu as i32, fv as i32);
        if iu > FACE as i32 - 2 {
            iu = FACE as i32 - 2;
        }

        if iv > FACE as i32 - 2 {
            iv = FACE as i32 - 2;
        }

        let (tu, tv) = (fu - iu as f32, fv - iv as f32);
        let texture = &self.cube[face];
        let o = iv as usize * FACE + iu as usize;
        let top = texture[o] + (texture[o + 1] - texture[o]) * tu;
        let bottom = texture[o + FACE] + (texture[o + FACE + 1] - texture[o + FACE]) * tu;
        top + (bottom - top) * tv
    }

    fn apply_contrast(options: &SyntheticOptions, cube: &mut [Vec<f32>]) {
        let contrast = options.texture_contrast as f32;
        if contrast == 1.0 {
            return;
        }

        for face in cube.iter_mut() {
            for value in face.iter_mut() {
                *value = MID_GREY + (*value - MID_GREY) * contrast;
            }
        }
    }

    /// Direction of texel (iu, iv) of a cube face, the inverse of the face choice in `sample` (not normalised).
    fn face_direction(face: usize, u: f64, v: f64) -> (f64, f64, f64) {
        match face {
            0 => (1.0, u, v),
            1 => (-1.0, u, v),
            2 => (u, 1.0, v),
            3 => (u, -1.0, v),
            4 => (u, v, 1.0),
            _ => (u, v, -1.0),
        }
    }

    fn lattice(x: i32, y: i32, z: i32, seed: u32) -> f64 {
        let h = hash(
            (x as u32).wrapping_mul(0x8DA6_B343).wrapping_add(seed),
            (y as u32).wrapping_mul(0xD816_3841),
            (z as u32).wrapping_mul(0xCB1A_B31F),
            seed ^ 0xA511_E9B3,
        );
        (h >> 8) as f64 / 16777216.0
    }

    /// Smooth value noise in three dimensions (quintic fade), range 0..1.
    fn value_noise(x: f64, y: f64, z: f64, seed: u32) -> f64 {
        let (ix, iy, iz) = (x.floor() as i32, y.floor() as i32, z.floor() as i32);
        let (fx, fy, fz) = (x - ix as f64, y - iy as f64, z - iz as f64);
        fn fade(t: f64) -> f64 {
            t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
        }

        fn lerp(a: f64, b: f64, t: f64) -> f64 {
            a + (b - a) * t
        }

        let (ux, uy, uz) = (fade(fx), fade(fy), fade(fz));
        let l = Self::lattice;
        let x00 = lerp(l(ix, iy, iz, seed), l(ix + 1, iy, iz, seed), ux);
        let x10 = lerp(l(ix, iy + 1, iz, seed), l(ix + 1, iy + 1, iz, seed), ux);
        let x01 = lerp(l(ix, iy, iz + 1, seed), l(ix + 1, iy, iz + 1, seed), ux);
        let x11 = lerp(
            l(ix, iy + 1, iz + 1, seed),
            l(ix + 1, iy + 1, iz + 1, seed),
            ux,
        );
        lerp(lerp(x00, x10, uy), lerp(x01, x11, uy), uz)
    }

    /// Fractal texture: six octaves of value noise on the unit sphere of directions, 5 to 160 cycles per unit.
    fn build_fractal_texture(options: &SyntheticOptions) -> Vec<Vec<f32>> {
        let seed = options
            .seed
            .wrapping_mul(747796405)
            .wrapping_add(2891336453);
        let last = (FACE - 1) as f64;
        (0..6)
            .map(|face| {
                let rows = parallel::map(FACE, 8, |iv| {
                    let v = 2.0 * iv as f64 / last - 1.0;
                    let mut row = vec![0f32; FACE];
                    for (iu, texel) in row.iter_mut().enumerate() {
                        let u = 2.0 * iu as f64 / last - 1.0;
                        let (mut x, mut y, mut z) = Self::face_direction(face, u, v);
                        let length = (x * x + y * y + z * z).sqrt();
                        x /= length;
                        y /= length;
                        z /= length;
                        let (mut sum, mut norm, mut amplitude, mut frequency) =
                            (0.0, 0.0, 1.0, 5.0);
                        for octave in 0..6u32 {
                            sum += amplitude
                                * Self::value_noise(
                                    x * frequency + 11.3,
                                    y * frequency + 5.7,
                                    z * frequency + 2.9,
                                    seed.wrapping_add(octave),
                                );
                            norm += amplitude;
                            amplitude *= 0.7;
                            frequency *= 2.0;
                        }

                        let mut value = sum / norm; // about 0.5 +/- 0.1
                        value = 0.5 + (value - 0.5) * 3.2; // stretch to use the range
                        *texel = clamp_f64(0.02 + 0.6 * value * value, 0.02, 0.9) as f32;
                    }

                    row
                });
                rows.concat()
            })
            .collect()
    }

    fn build_texture(options: &SyntheticOptions, rng: &mut Rng) -> Vec<Vec<f32>> {
        if options.texture == SyntheticTexture::Fractal {
            let mut cube = Self::build_fractal_texture(options);
            Self::apply_contrast(options, &mut cube);
            return cube;
        }

        let mut cube = Vec::with_capacity(6);
        for _ in 0..6 {
            let mut t = vec![0.18f32; FACE * FACE];
            for r in 0..2600 {
                let rw = 6 + (rng.next_double() * rng.next_double() * 110.0) as i32;
                let rh = 6 + (rng.next_double() * rng.next_double() * 110.0) as i32;
                let x0 = (rng.next_double() * (FACE as i32 - rw) as f64) as i32;
                let y0 = (rng.next_double() * (FACE as i32 - rh) as f64) as i32;
                let mut value = 0.02f32 + 0.88f32 * (rng.next_double() * rng.next_double()) as f32;
                if r % 5 == 0 {
                    value = 0.35f32 + 0.6f32 * rng.next_double() as f32;
                }

                for y in y0..y0 + rh {
                    let start = y as usize * FACE + x0 as usize;
                    t[start..start + rw as usize].fill(value);
                }
            }

            // One 3x3 box blur so that edges are not single-texel steps.
            let mut blurred = vec![0f32; FACE * FACE];
            for y in 0..FACE {
                let (ym, yp) = (y.saturating_sub(1), (y + 1).min(FACE - 1));
                for x in 0..FACE {
                    let (xm, xp) = (x.saturating_sub(1), (x + 1).min(FACE - 1));
                    blurred[y * FACE + x] = (t[ym * FACE + xm]
                        + t[ym * FACE + x]
                        + t[ym * FACE + xp]
                        + t[y * FACE + xm]
                        + t[y * FACE + x]
                        + t[y * FACE + xp]
                        + t[yp * FACE + xm]
                        + t[yp * FACE + x]
                        + t[yp * FACE + xp])
                        * (1f32 / 9f32);
                }
            }

            cube.push(blurred);
        }

        Self::apply_contrast(options, &mut cube);
        cube
    }
}

/// Accuracy and timing of the analyser on a synthetic clip.
#[derive(Clone, Debug, PartialEq)]
pub struct SyntheticReport {
    pub frame_count: i32,
    pub working_height: i32,
    pub threads: i32,

    /// Per-frame motion error (estimated - true), degrees: rms and max per axis, over frames 1..N-1, drift-corrected path.
    pub motion_pan: AxisDifference,
    pub motion_tilt: AxisDifference,
    pub motion_roll: AxisDifference,

    /// Same for the raw frame-to-frame solver output (before the drift correction).
    pub chained_pan: AxisDifference,
    pub chained_tilt: AxisDifference,
    pub chained_roll: AxisDifference,

    /// Accumulated path error (estimated - true): largest absolute value over the clip and the value at the last frame, degrees.
    pub drift_max_pan: f64,
    pub drift_max_tilt: f64,
    pub drift_max_roll: f64,
    pub drift_end_pan: f64,
    pub drift_end_tilt: f64,
    pub drift_end_roll: f64,

    /// Largest |estimated path - plain running sum of the true one-frame motions|. Dominated by the
    /// method itself (the re-anchoring replaces sums of small triples by the triple of the composed
    /// rotation), not by estimation error.
    pub plain_sum_deviation_pan: f64,
    pub plain_sum_deviation_tilt: f64,
    pub plain_sum_deviation_roll: f64,

    pub failed_frames: i32,

    /// Frames whose solve ended on the border of the searched range.
    pub saturated_frames: i32,
    pub failed_anchors: i32,
    pub mean_matches: f64,
    pub wall_seconds: f64,
    pub render_cpu_seconds: f64,
}

impl SyntheticReport {
    /// Wall-clock milliseconds per frame of the whole run (rendering included).
    pub fn wall_milliseconds_per_frame(&self) -> f64 {
        self.wall_seconds * 1000.0 / self.frame_count as f64
    }

    /// Rough analysis-only CPU milliseconds per frame: (wall * threads - render CPU) / frames. An upper bound when threads idle.
    pub fn analysis_cpu_milliseconds_per_frame_upper_bound(&self) -> f64 {
        max_f64(
            0.0,
            self.wall_seconds * self.threads as f64 - self.render_cpu_seconds,
        ) * 1000.0
            / self.frame_count as f64
    }
}

impl fmt::Display for SyntheticReport {
    /// The C# `ToString()` (invariant culture).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let f5 = |v: f64| format_fixed(v, 5);
        writeln!(
            f,
            "frames {}, working height {}, threads {}",
            self.frame_count, self.working_height, self.threads
        )?;
        writeln!(f, "per-frame motion error of the raw frame-to-frame solve vs true one-frame motion (deg)  rms / max:")?;
        writeln!(
            f,
            "  pan  {} / {}",
            f5(self.chained_pan.rms),
            f5(self.chained_pan.max)
        )?;
        writeln!(
            f,
            "  tilt {} / {}",
            f5(self.chained_tilt.rms),
            f5(self.chained_tilt.max)
        )?;
        writeln!(
            f,
            "  roll {} / {}",
            f5(self.chained_roll.rms),
            f5(self.chained_roll.max)
        )?;
        writeln!(f, "per-frame motion error after drift correction vs the method's ideal path (deg)  rms / max:")?;
        writeln!(
            f,
            "  pan  {} / {}",
            f5(self.motion_pan.rms),
            f5(self.motion_pan.max)
        )?;
        writeln!(
            f,
            "  tilt {} / {}",
            f5(self.motion_tilt.rms),
            f5(self.motion_tilt.max)
        )?;
        writeln!(
            f,
            "  roll {} / {}",
            f5(self.motion_roll.rms),
            f5(self.motion_roll.max)
        )?;
        writeln!(f, "accumulated path error vs the method's ideal path (deg)  max over clip / at last frame:")?;
        writeln!(
            f,
            "  pan  {} / {}",
            f5(self.drift_max_pan),
            f5(self.drift_end_pan)
        )?;
        writeln!(
            f,
            "  tilt {} / {}",
            f5(self.drift_max_tilt),
            f5(self.drift_end_tilt)
        )?;
        writeln!(
            f,
            "  roll {} / {}",
            f5(self.drift_max_roll),
            f5(self.drift_end_roll)
        )?;
        writeln!(f, "max deviation from the plain running sum of true one-frame motions (method property) (deg):")?;
        writeln!(
            f,
            "  pan {}  tilt {}  roll {}",
            f5(self.plain_sum_deviation_pan),
            f5(self.plain_sum_deviation_tilt),
            f5(self.plain_sum_deviation_roll)
        )?;
        writeln!(
            f,
            "failed frames {}, saturated frames {}, failed drift anchors {}, mean matches per frame {}",
            self.failed_frames,
            self.saturated_frames,
            self.failed_anchors,
            format_fixed(self.mean_matches, 0)
        )?;
        writeln!(
            f,
            "wall {} s = {} ms/frame (render included); render CPU {} s;",
            format_fixed(self.wall_seconds, 1),
            format_fixed(self.wall_milliseconds_per_frame(), 1),
            format_fixed(self.render_cpu_seconds, 1)
        )?;
        write!(
            f,
            "analysis CPU per frame (upper bound) {} ms",
            format_fixed(self.analysis_cpu_milliseconds_per_frame_upper_bound(), 0)
        )
    }
}

/// C# `SyntheticBenchmark`.
pub mod synthetic_benchmark {
    use super::*;

    /// Renders the clip, analyses it and compares the result with the ground truth.
    pub fn run(
        clip: &SyntheticClip,
        analysis_options: Option<AnalysisOptions>,
        progress: Option<&mut dyn FnMut(AnalysisProgress)>,
        cancellation: Option<&CancellationToken>,
    ) -> Result<(SyntheticReport, AnalysisResult), StabilizerError> {
        let render_before = clip.render_time();
        let result = stabilization_analyzer::analyze(
            &clip.create_request(analysis_options),
            &|f, h| clip.provide(f, h),
            progress,
            cancellation,
        )?;
        let report = evaluate(
            clip,
            &result,
            (clip.render_time() - render_before).as_secs_f64(),
        );
        Ok((report, result))
    }

    /// `render_cpu_seconds`: C# default 0.
    pub fn evaluate(
        clip: &SyntheticClip,
        result: &AnalysisResult,
        render_cpu_seconds: f64,
    ) -> SyntheticReport {
        let path = &result.path;
        let n = path.frame_count();
        fn diff(v: &[f64]) -> Vec<f64> {
            (1..v.len()).map(|i| v[i] - v[i - 1]).collect()
        }

        let anchor_clip_end = path.status().is_some_and(|flags| {
            flags
                .last()
                .is_some_and(|s| s.has(FrameStatus::DRIFT_ANCHOR))
        });
        let (ideal_pan, ideal_tilt, ideal_roll) =
            clip.ideal_path(result.adapted.drift_span, anchor_clip_end);
        let count = n as i32 - 1;
        let motion = |estimated_path: &[f64], ideal_path: &[f64]| {
            trajectory_comparison::axis(&diff(estimated_path), &diff(ideal_path), count, 1)
        };
        let chained = |estimated: &[f64], truth: &[f64]| {
            if n == 0 {
                trajectory_comparison::axis(&[], &[], count, 1)
            } else {
                trajectory_comparison::axis(&estimated[1..], &truth[1..], count, 1)
            }
        };
        fn drift(estimated: &[f64], truth: &[f64]) -> (f64, f64) {
            let mut max = 0.0;
            for i in 0..estimated.len() {
                max = max_f64(max, (estimated[i] - truth[i]).abs());
            }

            (max, estimated[estimated.len() - 1] - truth[truth.len() - 1])
        }

        let (max_pan, end_pan) = drift(path.path_pan(), &ideal_pan);
        let (max_tilt, end_tilt) = drift(path.path_tilt(), &ideal_tilt);
        let (max_roll, end_roll) = drift(path.path_roll(), &ideal_roll);
        let (sum_pan, _) = drift(path.path_pan(), &clip.true_path_pan);
        let (sum_tilt, _) = drift(path.path_tilt(), &clip.true_path_tilt);
        let (sum_roll, _) = drift(path.path_roll(), &clip.true_path_roll);
        let empty = vec![FrameStatus::OK; n];
        let status = path.status().unwrap_or(&empty);
        let counted = |flag: FrameStatus, skip: usize| {
            status.iter().skip(skip).filter(|s| s.has(flag)).count() as i32
        };
        SyntheticReport {
            frame_count: n as i32,
            working_height: result.working_height,
            threads: result.threads,
            motion_pan: motion(path.path_pan(), &ideal_pan),
            motion_tilt: motion(path.path_tilt(), &ideal_tilt),
            motion_roll: motion(path.path_roll(), &ideal_roll),
            plain_sum_deviation_pan: sum_pan,
            plain_sum_deviation_tilt: sum_tilt,
            plain_sum_deviation_roll: sum_roll,
            chained_pan: chained(&result.chained_motion_pan, &clip.true_motion_pan),
            chained_tilt: chained(&result.chained_motion_tilt, &clip.true_motion_tilt),
            chained_roll: chained(&result.chained_motion_roll, &clip.true_motion_roll),
            drift_max_pan: max_pan,
            drift_max_tilt: max_tilt,
            drift_max_roll: max_roll,
            drift_end_pan: end_pan,
            drift_end_tilt: end_tilt,
            drift_end_roll: end_roll,
            failed_frames: counted(FrameStatus::FAILED, 1),
            saturated_frames: counted(FrameStatus::SATURATED, 0),
            failed_anchors: counted(FrameStatus::DRIFT_FAILED, 0),
            mean_matches: if n > 1 {
                result
                    .match_counts
                    .iter()
                    .skip(1)
                    .map(|m| *m as i64)
                    .sum::<i64>() as f64
                    / (n - 1) as f64
            } else {
                0.0
            },
            wall_seconds: result.elapsed.as_secs_f64(),
            render_cpu_seconds,
        }
    }
}
