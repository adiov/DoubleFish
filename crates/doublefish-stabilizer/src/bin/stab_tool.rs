//! Port of modules/DoubleFish.Stabilizer/tools/stab-tool/Program.cs.

use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use doublefish_stabilizer::synthetic::{
    synthetic_benchmark, SyntheticClip, SyntheticOptions, SyntheticReport, SyntheticTexture,
};
use doublefish_stabilizer::{
    format_fixed, format_general, format_r, luma_frames, path_smoother, reference_cache_reader,
    stabilization_analyzer, trajectory_comparison, trajectory_file, AnalysisOptions,
    AnalysisProgress, AnalysisRequest, AnalysisResult, CorrectionStrength, FrameStatus,
    InputConditioning, NoiseConditioning, ProviderError, SmoothingOptions, StabilizerError,
    StereoFisheyeLens, StereoLumaFrame, Trajectory,
};

const USAGE: &str = r#"stab-tool - image-only stabilisation for dual-fisheye stereo clips

stab-tool analyse (--frames <folder> | --raw <file>) --lens <lens.json> --fps <num/den> --out <file.ovstab>
          [--width W --height H] [--format u16|f32] [--left-eye-half right|left]
          [--strength standard|stability|none] [--threads 8] [--csv <file.csv>] [--allow-short]
          [--no-confine] [--residual-ratio 0.3] [--scatter-pixels 3] [--motion-error 0.05]
          [--conditioning auto|off|fixed] [--pedestal P] [--blur S] [--no-end-anchor] [--no-mixed]
    --frames  folder of single-frame files, sorted by name: 16-bit PGM (P5), or headerless .u16/.raw
              (little-endian uint16) / .f32 (float32) with --width/--height. Full side-by-side frames,
              LINEAR-light luma, any resolution (shrunk to about 2160 lines).
    --raw     one headerless multi-frame file (float32 by default = the "linear luma data file" layout,
              or --format u16); needs --width/--height.
stab-tool smooth <in> <out.ovstab> --strength standard|stability [--sigma 15] [--half-window N]
          [--base-period] [--filter-fps F]
stab-tool compare <a> <b> [--fps num/den]
stab-tool csv <in> [<out.csv>] [--fps num/den]
stab-tool evul <file.EVUL> --fps <num/den> [--frames N] [--out <file.ovstab>]
stab-tool synth [--frames 620] [--width 8192 --height 4320] [--fps 60000/1001] [--threads 8]
          [--jitter 1.0] [--read-noise 0.004] [--shot-noise 0.012] [--pan-sweep 12] [--pan-seconds 9]
          [--sphere 3.0] [--seed 1] [--out <file.ovstab>] [--truth <file.ovstab>]
          [--texture blocks|fractal] [--contrast 1.0] [--pan-rate 0] [--tilt-rate 0] [--roll-rate 0]
          [--no-drift] [--no-confine] [--residual-ratio 0.3] [--scatter-pixels 3] [--motion-error 0.05]
          [--conditioning auto|off|fixed] [--pedestal P] [--blur S] [--exposure 1.0] [--sensor-black]
          [--prerender] [--dump-frames <folder>] [--dump-raw <file>] [--no-end-anchor] [--no-mixed]

--prerender: render all frames into memory first, so that the reported time is the analysis alone
             (about 35 MB per frame at the default size).
--no-confine: the refinement may leave its stage range (no bound on a solved motion).
--residual-ratio: quality gate of a solve (median residual / match search radius), default 0.3.
--scatter-pixels: second gate, scatter of the matches (the part of the residual that differs between
             neighbouring matches) in working pixels (+ 0.03 degrees per degree turned), default 3.
--motion-error: third gate, 1.7 * scatter / sqrt(matches) in degrees, default 0.05.
--conditioning: auto (default) measures the noise and solves a frame pair with a pedestal and a pre-blur
             when its plain picture does not do (decided along the clip, in blocks of 16 frames); off;
             fixed with --pedestal (luma units) and --blur (sigma, working pixels). --pedestal or --blur
             alone imply fixed.
--no-end-anchor: drift anchors at multiples of the span only (the last frames keep the plain sum).
--no-mixed:  no mixed-motion test (the median of all matches decides alone, also when a part of the
             picture moves on its own).
--exposure / --sensor-black (synth): scale the scene light; black-subtracted data (noise below zero and
             in the unlit surround).

Trajectory inputs are chosen by extension: .csv (six numbers per line, needs --fps; or this tool's own"#;

type Failure = Box<dyn Error + Send + Sync>;
type Options = HashMap<String, String>;

fn fail<T>(message: impl Into<String>) -> Result<T, Failure> {
    Err(message.into().into())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!("{USAGE}");
        std::process::exit(if args.is_empty() { 2 } else { 0 });
    }

    match run(&args) {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    }
}

fn run(args: &[String]) -> Result<i32, Failure> {
    let mut options: Options = HashMap::new();
    let mut positional: Vec<String> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        if let Some(key) = args[i].strip_prefix("--") {
            let flag = matches!(
                key,
                "allow-short"
                    | "base-period"
                    | "no-confine"
                    | "no-drift"
                    | "prerender"
                    | "sensor-black"
                    | "no-end-anchor"
                    | "no-mixed"
            );
            let value = if flag {
                "true".to_string()
            } else if i + 1 < args.len() {
                i += 1;
                args[i].clone()
            } else {
                return fail(format!("--{key} needs a value."));
            };
            options.insert(key.to_ascii_lowercase(), value);
        } else {
            positional.push(args[i].clone());
        }

        i += 1;
    }

    match args[0].to_lowercase().as_str() {
        "analyse" | "analyze" => analyse(&options),
        "smooth" => smooth(&positional, &options),
        "compare" => compare(&positional, &options),
        "csv" => csv(&positional, &options),
        "evul" => evul(&positional, &options),
        "synth" => synth(&options),
        _ => fail(format!("Unknown command '{}'.", args[0])),
    }
}

// ---------------------------------------------------------------- analyse

fn analysis_options(o: &Options, threads: i32) -> Result<AnalysisOptions, Failure> {
    Ok(AnalysisOptions {
        max_threads: threads,
        confine_refinement_to_stage_range: !o.contains_key("no-confine"),
        max_residual_to_radius_ratio: double(o, "residual-ratio", 0.3)?,
        max_scatter_pixels: double(o, "scatter-pixels", 3.0)?,
        max_motion_error_degrees: double(o, "motion-error", 0.05)?,
        conditioning: conditioning(o)?,
        fixed_pedestal: double(o, "pedestal", 0.0)?,
        fixed_blur_sigma: double(o, "blur", 0.0)?,
        anchor_clip_end: !o.contains_key("no-end-anchor"),
        mixed_motion_ratio: if o.contains_key("no-mixed") {
            f64::INFINITY
        } else {
            1.5
        },
        ..AnalysisOptions::default()
    })
}

fn count_status(status: &[FrameStatus], flag: FrameStatus) -> usize {
    status.iter().filter(|s| s.has(flag)).count()
}

fn analyse(o: &Options) -> Result<i32, Failure> {
    let (num, den) = fps(o, true)?;
    let (mut lens, lens_width, lens_height) = load_lens(need(o, "lens")?, 0)?;
    let left_on_right = !o
        .get("left-eye-half")
        .is_some_and(|h| h.eq_ignore_ascii_case("left"));
    let threads = int(o, "threads", 8)?;

    let source = match o.get("frames") {
        Some(folder) => {
            FrameSource::from_folder(folder, int(o, "width", 0)?, int(o, "height", 0)?)?
        }
        None => FrameSource::from_raw_file(
            need(o, "raw")?,
            int(o, "width", -1)?,
            int(o, "height", -1)?,
            o.get("format")
                .is_some_and(|f| f.eq_ignore_ascii_case("u16")),
        )?,
    };
    if source.width != lens_width || source.height != lens_height {
        // The lens file is in sensor units; rebuild it for the size of the supplied frames.
        lens = load_lens(need(o, "lens")?, source.width)?.0;
        println!("note: frames are {}x{}, lens file says {lens_width}x{lens_height}; lens rescaled to the frames.", source.width, source.height);
    }

    let request = AnalysisRequest {
        frame_count: source.frame_count,
        fps_numerator: num,
        fps_denominator: den,
        source_height: source.height,
        lens,
        options: AnalysisOptions {
            enforce_minimum_length: !o.contains_key("allow-short"),
            ..analysis_options(o, threads)?
        },
    };
    println!(
        "analysing {} frames of {}x{} at {num}/{den} fps, {threads} threads",
        source.frame_count, source.width, source.height
    );
    let mut last_percent = -1;
    let mut progress = |p: AnalysisProgress| {
        if p.percent() != last_percent {
            last_percent = p.percent();
            print!("\r{:>3}%", p.percent());
            let _ = std::io::stdout().flush();
        }
    };
    let result = stabilization_analyzer::analyze(
        &request,
        &|f, wh| source.load(f, wh, left_on_right),
        Some(&mut progress),
        None,
    )?;
    println!();
    println!("{}", describe(&result));
    let status = result.path.status().unwrap_or(&[]);
    let mean_matches = if result.match_counts.len() > 1 {
        result
            .match_counts
            .iter()
            .skip(1)
            .map(|m| *m as i64)
            .sum::<i64>() as f64
            / (result.match_counts.len() - 1) as f64
    } else {
        0.0
    };
    println!(
        "done in {} s ({} ms/frame); working height {}; drift span {}; failed frames {}; saturated frames {}; failed anchors {}; mean matches {}",
        format_fixed(result.elapsed.as_secs_f64(), 1),
        format_fixed(result.elapsed.as_secs_f64() * 1000.0 / source.frame_count as f64, 1),
        result.working_height,
        result.adapted.drift_span,
        count_status(status, FrameStatus::FAILED),
        count_status(status, FrameStatus::SATURATED),
        count_status(status, FrameStatus::DRIFT_FAILED),
        format_fixed(mean_matches, 0)
    );

    let strength = strength(o, CorrectionStrength::Standard)?;
    let trajectory = path_smoother::smooth(&result.path, strength, None)?;
    let out = need(o, "out")?;
    trajectory_file::write(out, &trajectory)?;
    println!("wrote {out} (correction: {strength:?})");
    if let Some(csv) = o.get("csv") {
        trajectory_file::write_csv_file(csv, &trajectory)?;
        println!("wrote {csv}");
    }

    Ok(0)
}

// ---------------------------------------------------------------- smooth / compare / csv / evul

fn smooth(positional: &[String], o: &Options) -> Result<i32, Failure> {
    if positional.len() != 2 {
        return fail("smooth needs <in> <out>.");
    }

    let input = load_trajectory(&positional[0], o)?;
    let strength = strength(o, CorrectionStrength::Standard)?;
    let half_window = if o.contains_key("half-window") {
        Some(int(o, "half-window", 0)?)
    } else {
        None
    };
    let smoothing = SmoothingOptions {
        standard_sigma_degrees: double(o, "sigma", 15.0)?,
        standard_uses_adapted_period: !o.contains_key("base-period"),
        standard_half_window: if strength == CorrectionStrength::Standard {
            half_window
        } else {
            None
        },
        stability_half_window: if strength == CorrectionStrength::PrioritizeStability {
            half_window
        } else {
            None
        },
        frame_rate_override: if o.contains_key("filter-fps") {
            Some(double(o, "filter-fps", 0.0)?)
        } else {
            None
        },
        ..SmoothingOptions::default()
    };
    let window = path_smoother::window(strength, input.fps(), Some(&smoothing))?;
    let output = path_smoother::smooth(&input, strength, Some(&smoothing))?;
    trajectory_file::write(&positional[1], &output)?;
    println!(
        "{strength:?}: period {}, window {}, half-window {} ({} frames), reference half-window {}, sigma {} deg; wrote {}",
        window.period,
        window.window,
        window.half_window,
        window.frames(),
        window.reference_half_window,
        format_r(smoothing.standard_sigma_degrees),
        positional[1]
    );
    Ok(0)
}

fn compare(positional: &[String], o: &Options) -> Result<i32, Failure> {
    if positional.len() != 2 {
        return fail("compare needs <a> <b>.");
    }

    let (a, b) = (
        load_trajectory(&positional[0], o)?,
        load_trajectory(&positional[1], o)?,
    );
    println!(
        "a: {} ({} frames, {:?})",
        positional[0],
        a.frame_count(),
        a.strength()
    );
    println!(
        "b: {} ({} frames, {:?})",
        positional[1],
        b.frame_count(),
        b.strength()
    );
    print!("{}", trajectory_comparison::compare(&a, &b)?);
    Ok(0)
}

fn csv(positional: &[String], o: &Options) -> Result<i32, Failure> {
    if positional.is_empty() || positional.len() > 2 {
        return fail("csv needs <in> [<out.csv>].");
    }

    let t = load_trajectory(&positional[0], o)?;
    if positional.len() == 2 {
        trajectory_file::write_csv_file(&positional[1], &t)?;
        println!("wrote {} ({} frames)", positional[1], t.frame_count());
    } else {
        trajectory_file::write_csv(&mut std::io::stdout().lock(), &t)?;
    }

    Ok(0)
}

fn evul(positional: &[String], o: &Options) -> Result<i32, Failure> {
    if positional.len() != 1 {
        return fail("evul needs <file>.");
    }

    let (num, den) = fps(o, true)?;
    let expected = if o.contains_key("frames") {
        Some(int(o, "frames", 0)?)
    } else {
        None
    };
    let chunks = reference_cache_reader::read_file(
        &positional[0],
        num,
        den,
        expected,
        reference_cache_reader::DEFAULT_MINIMUM_UNTAGGED_FRAMES,
    )?;
    for chunk in &chunks {
        println!(
            "payload at offset {}: tag {}, version {}, {} frames, native strength {:?}",
            chunk.payload_offset,
            chunk.tag.unwrap_or("(none)"),
            chunk
                .version
                .map_or("(unknown)".to_string(), |v| format!("0x{v:X}")),
            chunk.trajectory.frame_count(),
            chunk.native_strength
        );
    }

    if let Some(output) = o.get("out") {
        trajectory_file::write(output, &chunks[0].trajectory)?;
        println!("wrote {output} (first chunk)");
    }

    Ok(0)
}

// ---------------------------------------------------------------- synth

fn synth(o: &Options) -> Result<i32, Failure> {
    let (num, den) = fps(o, false)?;
    let synthetic = SyntheticOptions {
        frame_count: int(o, "frames", 620)?,
        source_width: int(o, "width", 8192)?,
        source_height: int(o, "height", 4320)?,
        fps_numerator: num,
        fps_denominator: den,
        jitter_scale: double(o, "jitter", 1.0)?,
        seed: int(o, "seed", 1)? as u32,
        read_noise: double(o, "read-noise", 0.004)?,
        shot_noise: double(o, "shot-noise", 0.012)?,
        pan_sweep_degrees: double(o, "pan-sweep", 12.0)?,
        pan_sweep_seconds: double(o, "pan-seconds", 9.0)?,
        sphere_radius_metres: double(o, "sphere", 3.0)?,
        texture: if o
            .get("texture")
            .is_some_and(|t| t.eq_ignore_ascii_case("fractal"))
        {
            SyntheticTexture::Fractal
        } else {
            SyntheticTexture::Blocks
        },
        texture_contrast: double(o, "contrast", 1.0)?,
        pan_rate_degrees_per_frame: double(o, "pan-rate", 0.0)?,
        tilt_rate_degrees_per_frame: double(o, "tilt-rate", 0.0)?,
        roll_rate_degrees_per_frame: double(o, "roll-rate", 0.0)?,
        exposure: double(o, "exposure", 1.0)?,
        sensor_black: o.contains_key("sensor-black"),
        ..SyntheticOptions::default()
    };
    let threads = int(o, "threads", 8)?;
    let clip = SyntheticClip::new(Some(synthetic.clone()));
    if o.contains_key("dump-frames") || o.contains_key("dump-raw") {
        dump_frames(
            &clip,
            o.get("dump-frames").map(String::as_str),
            o.get("dump-raw").map(String::as_str),
        )?;
    }

    let analysis = AnalysisOptions {
        enforce_minimum_length: false,
        drift_offset_span: if o.contains_key("no-drift") { 0 } else { 5 },
        ..analysis_options(o, threads)?
    };
    println!(
        "synthetic clip: {} frames, source {}x{}, {num}/{den} fps, {threads} threads",
        synthetic.frame_count, synthetic.source_width, synthetic.source_height
    );
    let mut last_percent = -1;
    let mut progress = |p: AnalysisProgress| {
        if p.percent() / 5 != last_percent {
            last_percent = p.percent() / 5;
            print!("\r{:>3}%", p.percent());
            let _ = std::io::stdout().flush();
        }
    };

    let report: SyntheticReport;
    let result: AnalysisResult;
    if o.contains_key("prerender") {
        let request = clip.create_request(Some(analysis.clone()));
        let working_height =
            luma_frames::working_height(synthetic.source_height, analysis.base_height);
        let count = synthetic.frame_count.max(0) as usize;
        let slots: Vec<Mutex<Option<StereoLumaFrame>>> =
            (0..count).map(|_| Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failure: Mutex<Option<ProviderError>> = Mutex::new(None);
        std::thread::scope(|scope| {
            for _ in 0..threads.max(1) {
                scope.spawn(|| loop {
                    let f = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if f >= count {
                        break;
                    }

                    match clip.provide(f as i32, working_height) {
                        Ok(frame) => *slots[f].lock().expect("lock") = frame,
                        Err(error) => *failure.lock().expect("lock") = Some(error),
                    }
                });
            }
        });
        if let Some(error) = failure.into_inner().expect("lock") {
            return Err(error);
        }

        let frames: Vec<Option<StereoLumaFrame>> = slots
            .into_iter()
            .map(|slot| slot.into_inner().expect("lock"))
            .collect();
        println!(
            "pre-rendered {} frames at working height {working_height}",
            frames.len()
        );
        result = stabilization_analyzer::analyze(
            &request,
            &|f, _| Ok(frames[f as usize].clone()),
            Some(&mut progress),
            None,
        )?;
        report = synthetic_benchmark::evaluate(&clip, &result, 0.0);
        println!();
        println!("{report}");
        println!(
            "ANALYSIS ONLY (frames pre-rendered): {} s wall = {} ms/frame at {} threads",
            format_fixed(result.elapsed.as_secs_f64(), 2),
            format_fixed(
                result.elapsed.as_secs_f64() * 1000.0 / frames.len() as f64,
                1
            ),
            result.threads
        );
    } else {
        (report, result) =
            synthetic_benchmark::run(&clip, Some(analysis), Some(&mut progress), None)?;
        println!();
        println!("{report}");
    }

    println!("{}", describe(&result));
    if let Some(output) = o.get("out") {
        trajectory_file::write(
            output,
            &path_smoother::smooth(&result.path, CorrectionStrength::Standard, None)?,
        )?;
        println!("wrote {output}");
    }

    if let Some(truth) = o.get("truth") {
        let t = Trajectory::from_path(
            num,
            den,
            clip.true_path_pan.clone(),
            clip.true_path_tilt.clone(),
            clip.true_path_roll.clone(),
        )?;
        trajectory_file::write(
            truth,
            &path_smoother::smooth(&t, CorrectionStrength::Standard, None)?,
        )?;
        println!("wrote {truth}");
    }

    Ok(0)
}

/// Writes the synthetic clip as full side-by-side frames (left eye on the right half): 16-bit PGM files
/// (linear, full scale 60000) into a folder and / or one headerless float32 multi-frame file.
fn dump_frames(
    clip: &SyntheticClip,
    folder: Option<&str>,
    raw_file: Option<&str>,
) -> Result<(), Failure> {
    let s = clip.options();
    let (w, h) = (s.source_width as usize, s.source_height as usize);
    let half = w / 2;
    if let Some(folder) = folder {
        std::fs::create_dir_all(folder)?;
    }

    let mut raw = match raw_file {
        Some(path) => Some(std::io::BufWriter::new(File::create(path)?)),
        None => None,
    };
    let mut full = vec![0f32; w * h];
    let mut pgm = vec![0u8; 2 * w * h];
    for f in 0..s.frame_count {
        let frame = clip
            .provide(f, h as i32)?
            .ok_or("the synthetic clip delivered no frame")?;
        for y in 0..h {
            full[y * w..y * w + half]
                .copy_from_slice(&frame.right.pixels[y * half..(y + 1) * half]);
            full[y * w + half..(y + 1) * w]
                .copy_from_slice(&frame.left.pixels[y * half..(y + 1) * half]);
        }

        if let Some(raw) = raw.as_mut() {
            for value in &full {
                raw.write_all(&value.to_le_bytes())?;
            }
        }

        if let Some(folder) = folder {
            for (i, value) in full.iter().enumerate() {
                let scaled = (value * 60000f32 + 0.5f32).clamp(0f32, 65535f32);
                pgm[2 * i..2 * i + 2].copy_from_slice(&(scaled as u16).to_be_bytes());
            }

            let mut stream = File::create(Path::new(folder).join(format!("frame{f:05}.pgm")))?;
            stream.write_all(format!("P5\n{w} {h}\n65535\n").as_bytes())?;
            stream.write_all(&pgm)?;
        }
    }

    if let Some(raw) = raw.as_mut() {
        raw.flush()?;
    }

    println!(
        "dumped {} frames of {w}x{h}{}{}",
        s.frame_count,
        folder.map_or(String::new(), |f| format!(" to {f}")),
        raw_file.map_or(String::new(), |f| format!(" and {f}"))
    );
    Ok(())
}

// ---------------------------------------------------------------- helpers

fn extension(path: &str) -> String {
    Path::new(path).extension().map_or(String::new(), |e| {
        format!(".{}", e.to_string_lossy().to_lowercase())
    })
}

fn load_trajectory(path: &str, o: &Options) -> Result<Trajectory, Failure> {
    let extension = extension(path);
    if extension == ".csv" {
        // An own dump carries its frame rate; a plain six-column file needs --fps.
        if !o.contains_key("fps") {
            return Ok(trajectory_file::read_csv_file(path, None, None)?);
        }

        let (num, den) = fps(o, true)?;
        return Ok(trajectory_file::read_csv_file(path, Some(num), Some(den))?);
    }

    if extension == ".evul" {
        let (num, den) = fps(o, false)?;
        let chunks = reference_cache_reader::read_file(
            path,
            num,
            den,
            None,
            reference_cache_reader::DEFAULT_MINIMUM_UNTAGGED_FRAMES,
        )?;
        return Ok(chunks[0].trajectory.clone());
    }

    Ok(trajectory_file::read(path)?)
}

fn strength(o: &Options, fallback: CorrectionStrength) -> Result<CorrectionStrength, Failure> {
    match o.get("strength").map(|s| s.to_lowercase()) {
        None => Ok(fallback),
        Some(s) => match s.as_str() {
            "standard" | "2" => Ok(CorrectionStrength::Standard),
            "stability" | "1" => Ok(CorrectionStrength::PrioritizeStability),
            "none" | "0" => Ok(CorrectionStrength::None),
            _ => fail("--strength must be standard, stability or none."),
        },
    }
}

fn parse_int(text: &str) -> Result<i32, Failure> {
    text.trim()
        .parse::<i32>()
        .map_err(|_| format!("The input string '{text}' was not in a correct format.").into())
}

fn fps(o: &Options, required: bool) -> Result<(i32, i32), Failure> {
    let Some(text) = o.get("fps") else {
        return if required {
            fail("--fps <num/den> is required (for example 60000/1001).")
        } else {
            Ok((60000, 1001))
        };
    };
    let parts: Vec<&str> = text.split('/').collect();
    let num = parse_int(parts[0])?;
    let den = if parts.len() > 1 {
        parse_int(parts[1])?
    } else {
        1
    };
    if num > 0 && den > 0 {
        Ok((num, den))
    } else {
        fail("--fps must be positive.")
    }
}

fn need<'a>(o: &'a Options, key: &str) -> Result<&'a str, Failure> {
    o.get(key)
        .map(String::as_str)
        .ok_or_else(|| format!("--{key} is required.").into())
}

/// --conditioning auto|off|fixed (fixed takes --pedestal and --blur); --pedestal or --blur alone imply fixed.
fn conditioning(o: &Options) -> Result<NoiseConditioning, Failure> {
    let fallback = if o.contains_key("pedestal") || o.contains_key("blur") {
        "fixed"
    } else {
        "auto"
    };
    match o
        .get("conditioning")
        .map_or(fallback.to_string(), |c| c.to_lowercase())
        .as_str()
    {
        "auto" => Ok(NoiseConditioning::Automatic),
        "off" => Ok(NoiseConditioning::Off),
        "fixed" => Ok(NoiseConditioning::Fixed),
        other => fail(format!("--conditioning auto|off|fixed, not '{other}'.")),
    }
}

fn describe(result: &AnalysisResult) -> String {
    let n = result.path.frame_count();
    let conditioned = result
        .conditioning_index
        .iter()
        .skip(1)
        .filter(|i| **i >= 0)
        .count();
    let anchors = result
        .drift_conditioning_index
        .iter()
        .filter(|i| **i >= 0)
        .count();
    let mixed = count_status(
        result.path.status().unwrap_or(&[]),
        FrameStatus::MIXED_MOTION,
    );
    let settings = if result.conditioning_settings.is_empty() {
        "none".to_string()
    } else {
        result
            .conditioning_settings
            .iter()
            .map(|s| {
                format!(
                    "pedestal {} blur {}",
                    format_general(s.pedestal, 4),
                    format_fixed(s.blur_sigma, 2)
                )
            })
            .collect::<Vec<_>>()
            .join(" | ")
    };
    format!(
        "{}\nconditioned picture used by {conditioned} of {} frame pairs and {anchors} drift anchors; settings prepared: {settings}; frames flagged MixedMotion: {mixed}",
        describe_conditioning(&result.conditioning),
        n.saturating_sub(1)
    )
}

fn describe_conditioning(c: &InputConditioning) -> String {
    let noise = c.noise.as_ref().map_or(String::new(), |n| {
        format!(
            "; measured noise: sigma {} at level {}, gain {}, median level {}",
            format_general(n.dark_noise_sigma, 4),
            format_general(n.dark_level, 4),
            format_general(n.shot_gain, 4),
            format_general(n.median_level, 4)
        )
    });
    let probe = if c.probe_plain_scatter_pixels.is_nan() {
        String::new()
    } else {
        format!(
            "; scatter of the frame pairs (median): plain {} px, conditioned {} px",
            format_fixed(c.probe_plain_scatter_pixels, 2),
            format_fixed(c.probe_conditioned_scatter_pixels, 2)
        )
    };
    format!(
        "conditioning {:?}: pedestal {}, pre-blur sigma {}, predicted noise level {}{noise}{probe}",
        c.mode,
        format_general(c.pedestal, 4),
        format_fixed(c.blur_sigma, 2),
        format_fixed(c.noise_level, 3)
    )
}

fn int(o: &Options, key: &str, fallback: i32) -> Result<i32, Failure> {
    o.get(key).map_or(Ok(fallback), |v| parse_int(v))
}

fn double(o: &Options, key: &str, fallback: f64) -> Result<f64, Failure> {
    match o.get(key) {
        None => Ok(fallback),
        Some(v) => v
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("The input string '{v}' was not in a correct format.").into()),
    }
}

/// The numbers and the number arrays of a lens file, by name.
type LensValues = (HashMap<String, f64>, HashMap<String, Vec<f64>>);

/// The numbers and number arrays of the flat JSON object a lens file is (strings are skipped).
fn parse_lens_json(text: &str) -> Result<LensValues, Failure> {
    let bytes = text.trim_start_matches('\u{feff}').as_bytes();
    let mut at = 0usize;
    let bad = |at: usize| -> Failure { format!("Lens file: invalid JSON at byte {at}.").into() };
    let skip = |at: &mut usize| {
        while *at < bytes.len() && bytes[*at].is_ascii_whitespace() {
            *at += 1;
        }
    };
    let string = |at: &mut usize| -> Result<String, Failure> {
        if bytes.get(*at) != Some(&b'"') {
            return Err(bad(*at));
        }

        *at += 1;
        let start = *at;
        while *at < bytes.len() && bytes[*at] != b'"' {
            *at += if bytes[*at] == b'\\' { 2 } else { 1 };
        }

        if *at >= bytes.len() {
            return Err(bad(*at));
        }

        let value = String::from_utf8_lossy(&bytes[start..*at]).into_owned();
        *at += 1;
        Ok(value)
    };
    let number = |at: &mut usize| -> Result<f64, Failure> {
        let start = *at;
        while *at < bytes.len()
            && matches!(bytes[*at], b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E')
        {
            *at += 1;
        }

        std::str::from_utf8(&bytes[start..*at])
            .ok()
            .and_then(|t| t.parse::<f64>().ok())
            .ok_or_else(|| bad(start))
    };

    let (mut numbers, mut arrays) = (HashMap::new(), HashMap::new());
    skip(&mut at);
    if bytes.get(at) != Some(&b'{') {
        return Err(bad(at));
    }

    at += 1;
    loop {
        skip(&mut at);
        if bytes.get(at) == Some(&b'}') {
            break;
        }

        let name = string(&mut at)?;
        skip(&mut at);
        if bytes.get(at) != Some(&b':') {
            return Err(bad(at));
        }

        at += 1;
        skip(&mut at);
        match bytes.get(at) {
            Some(b'"') => {
                string(&mut at)?;
            }
            Some(b'[') => {
                at += 1;
                let mut values = Vec::new();
                loop {
                    skip(&mut at);
                    if bytes.get(at) == Some(&b']') {
                        at += 1;
                        break;
                    }

                    values.push(number(&mut at)?);
                    skip(&mut at);
                    if bytes.get(at) == Some(&b',') {
                        at += 1;
                    }
                }

                arrays.insert(name, values);
            }
            Some(_) => {
                numbers.insert(name, number(&mut at)?);
            }
            None => return Err(bad(at)),
        }

        skip(&mut at);
        match bytes.get(at) {
            Some(b',') => at += 1,
            Some(b'}') => break,
            _ => return Err(bad(at)),
        }
    }

    Ok((numbers, arrays))
}

/// Returns the lens and the frame size the file states. `override_width` > 0 rebuilds it for that frame width.
fn load_lens(path: &str, override_width: i32) -> Result<(StereoFisheyeLens, i32, i32), Failure> {
    let (numbers, arrays) = parse_lens_json(&std::fs::read_to_string(path)?)?;
    let number = |name: &str, fallback: Option<f64>| -> Result<f64, Failure> {
        numbers
            .get(name)
            .copied()
            .or(fallback)
            .ok_or_else(|| format!("Lens file: '{name}' is missing.").into())
    };

    let frame_width = number("frameWidth", None)? as i32;
    let frame_height = number("frameHeight", None)? as i32;
    let width = if override_width > 0 {
        override_width
    } else {
        frame_width
    };
    let k = arrays.get("distortionPercent");
    // note 03 1.1: the per-unit offsets x0 / y0 add to the design centres.
    let lens = StereoFisheyeLens::from_sensor_geometry(
        width,
        number("sensorWidthNm", None)?,
        number("sensorHeightNm", None)?,
        number("leftCenterXNm", None)? + number("leftX0Nm", Some(0.0))?,
        number("leftCenterYNm", None)? + number("leftY0Nm", Some(0.0))?,
        number("rightCenterXNm", None)? + number("rightX0Nm", Some(0.0))?,
        number("rightCenterYNm", None)? + number("rightY0Nm", Some(0.0))?,
        number("imageCircleDiameterNm", None)?,
        number("fieldOfViewDegrees", None)?,
        k.map(Vec::as_slice),
        number("leftMagnifyX", Some(1.0))?,
        number("leftMagnifyY", Some(1.0))?,
        number("rightMagnifyX", Some(1.0))?,
        number("rightMagnifyY", Some(1.0))?,
    );
    Ok((lens, frame_width, frame_height))
}

/// Frames from a folder of single-frame files or from one headerless multi-frame file.
struct FrameSource {
    files: Vec<PathBuf>,
    raw: Option<Mutex<File>>,
    raw_is_u16: bool,
    width: i32,
    height: i32,
    frame_count: i32,
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn shorts(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

impl FrameSource {
    fn from_folder(folder: &str, width: i32, height: i32) -> Result<FrameSource, Failure> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(folder)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && matches!(
                        extension(&p.to_string_lossy()).as_str(),
                        ".pgm" | ".u16" | ".raw" | ".f32"
                    )
            })
            .collect();
        files.sort_by_key(|p| {
            p.file_name()
                .map_or(String::new(), |n| n.to_string_lossy().to_uppercase())
        });
        if files.is_empty() {
            return fail(format!("No .pgm/.u16/.raw/.f32 frames in '{folder}'."));
        }

        let mut source = FrameSource {
            frame_count: files.len() as i32,
            files,
            raw: None,
            raw_is_u16: false,
            width,
            height,
        };
        if extension(&source.files[0].to_string_lossy()) == ".pgm" {
            let mut head = vec![0u8; 256];
            let got = File::open(&source.files[0])?.read(&mut head)?;
            head.truncate(got);
            (source.width, source.height, _, _) = read_pgm_header(&head)?;
        } else if width <= 0 || height <= 0 {
            return fail("Headerless frames need --width and --height.");
        }

        Ok(source)
    }

    fn from_raw_file(
        path: &str,
        width: i32,
        height: i32,
        u16: bool,
    ) -> Result<FrameSource, Failure> {
        if width <= 0 || height <= 0 {
            return fail("--raw needs --width and --height.");
        }

        let frame_bytes = width as i64 * height as i64 * if u16 { 2 } else { 4 };
        let length = std::fs::metadata(path)?.len() as i64;
        Ok(FrameSource {
            files: Vec::new(),
            raw: Some(Mutex::new(File::open(path)?)),
            raw_is_u16: u16,
            width,
            height,
            frame_count: (length / frame_bytes) as i32, // note 05 4.3: frame count = file size / frame size
        })
    }

    fn load(
        &self,
        frame: i32,
        working_height: i32,
        left_on_right: bool,
    ) -> Result<Option<StereoLumaFrame>, ProviderError> {
        let count = self.width as usize * self.height as usize;
        if let Some(raw) = &self.raw {
            let mut bytes = vec![0u8; count * if self.raw_is_u16 { 2 } else { 4 }];
            {
                let mut file = raw.lock().expect("lock");
                file.seek(SeekFrom::Start(frame as u64 * bytes.len() as u64))?;
                if file.read_exact(&mut bytes).is_err() {
                    return Ok(None);
                }
            }

            return Ok(Some(if self.raw_is_u16 {
                luma_frames::from_full_frame_u16(
                    &shorts(&bytes),
                    self.width,
                    self.height,
                    working_height,
                    left_on_right,
                )?
            } else {
                luma_frames::from_full_frame(
                    &floats(&bytes),
                    self.width,
                    self.height,
                    working_height,
                    left_on_right,
                )?
            }));
        }

        let file = &self.files[frame as usize];
        let extension = extension(&file.to_string_lossy());
        let data = std::fs::read(file)?;
        if extension == ".pgm" {
            let (w, h, max_value, offset) = read_pgm_header(&data)?;
            if w != self.width || h != self.height {
                return Err(Box::new(StabilizerError::InvalidData(format!(
                    "{}: size {w}x{h} differs from the first frame ({}x{}).",
                    file.display(),
                    self.width,
                    self.height
                ))));
            }

            let mut pixels = vec![0u16; count];
            if max_value > 255 {
                if data.len() < offset + 2 * count {
                    return Ok(None);
                }

                for (i, pixel) in pixels.iter_mut().enumerate() {
                    *pixel = u16::from_be_bytes([data[offset + 2 * i], data[offset + 2 * i + 1]]);
                    // PGM is big-endian
                }
            } else {
                if data.len() < offset + count {
                    return Ok(None);
                }

                for (i, pixel) in pixels.iter_mut().enumerate() {
                    *pixel = data[offset + i] as u16;
                }
            }

            return Ok(Some(luma_frames::from_full_frame_u16(
                &pixels,
                self.width,
                self.height,
                working_height,
                left_on_right,
            )?));
        }

        if extension == ".f32" {
            return Ok(if data.len() < 4 * count {
                None
            } else {
                Some(luma_frames::from_full_frame(
                    &floats(&data[..4 * count]),
                    self.width,
                    self.height,
                    working_height,
                    left_on_right,
                )?)
            });
        }

        Ok(if data.len() < 2 * count {
            None
        } else {
            Some(luma_frames::from_full_frame_u16(
                &shorts(&data[..2 * count]),
                self.width,
                self.height,
                working_height,
                left_on_right,
            )?)
        })
    }
}

/// (width, height, maximum value, offset of the data).
fn read_pgm_header(data: &[u8]) -> Result<(i32, i32, i32, usize), Failure> {
    let mut at = 0usize;
    let mut token = || -> String {
        let mut text = String::new();
        while at < data.len() {
            let c = data[at];
            at += 1;
            if c == b'#' {
                while at < data.len() && data[at - 1] != b'\n' {
                    at += 1;
                }

                continue;
            }

            if (c as char).is_whitespace() {
                if !text.is_empty() {
                    break;
                }

                continue;
            }

            text.push(c as char);
        }

        text
    };

    if token() != "P5" {
        return Err(Box::new(StabilizerError::InvalidData(
            "Only binary PGM (P5) is supported.".to_string(),
        )));
    }

    let (w, h, max) = (
        parse_int(&token())?,
        parse_int(&token())?,
        parse_int(&token())?,
    );
    Ok((w, h, max, at))
}
