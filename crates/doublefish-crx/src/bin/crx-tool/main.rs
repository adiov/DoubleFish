//! Port of modules/DoubleFish.Crx/tools/crx-tool/Program.cs.
//!
//! Differences that follow from the runtime: `bench` cannot report allocated bytes, garbage
//! collections or the peak working set (the .NET figures come from its garbage collector and from
//! `System.Diagnostics.Process`); it prints "n/a" on those two lines.

mod image_writers;

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::Instant;

use doublefish_crx::{
    CancellationToken, CrmFile, CrxDecoder, CrxError, CrxPreview, CrxPreviewOptions,
    CrxReducedScaleCorrection, CrxScale,
};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(run(&args));
}

fn run(args: &[String]) -> i32 {
    if args.len() < 2 {
        return usage();
    }
    let outcome =
        Arguments::new(&args[2..]).and_then(|options| match args[0].to_lowercase().as_str() {
            "info" => info(&args[1]),
            "decode" => decode(&args[1], &options),
            "compare" => compare(&args[1], &options),
            "bench" => bench(&args[1], &options),
            "correction" => correction(&args[1], &options),
            _ => Ok(usage()),
        });
    match outcome {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn usage() -> i32 {
    eprintln!(
        "crx-tool info    <file.crm>
crx-tool decode  <file.crm> --frame N [--scale 1|2|4|8] [--plane-threads P] --out <path.raw16|.pgm|.png>
                 [--preview]      write the developed half-size RGB picture (16-bit PNG, Canon Log 2) instead
                 [--window]       crop the Bayer output to the recorded picture window
crx-tool compare <file.crm> --frame N --truth <full-size.raw16> [--plane-threads P]
crx-tool bench   <file.crm> --frames A..B [--scale S] [--threads T] [--plane-threads P] [--preload]
                 [--repeat R | --seconds D]   R passes over the frames, or run for D seconds
crx-tool correction <file.crm> --frames A,B,C     measure the reduced-scale level offsets
decode and bench: [--no-correction]  reduced scales without the level correction"
    );
    2
}

fn none() -> CancellationToken {
    CancellationToken::none()
}

fn info(path: &str) -> Result<i32, CrxError> {
    let file = CrmFile::open(path)?;
    let v = file.video();
    let s = &v.stream;
    println!("file size            {}", file.length());
    println!(
        "compressor version   {}",
        v.compressor_version.as_deref().unwrap_or("(none)")
    );
    if file.is_truncated() {
        println!(
            "frames               {} readable of {} declared: THE FILE IS TRUNCATED",
            v.frame_count, v.declared_frame_count
        );
    } else {
        println!("frames               {}", v.frame_count);
    }
    println!(
        "frame rate           {}/{} = {:.4} fps",
        v.frame_rate_numerator,
        v.frame_rate_denominator,
        v.frame_rate()
    );
    println!(
        "coded (sensor) size  {} x {}",
        s.coded_width, s.coded_height
    );
    println!(
        "picture window       ({}, {}) {} x {}",
        v.picture_window.x, v.picture_window.y, v.picture_window.width, v.picture_window.height
    );
    println!(
        "display size         {} x {}",
        v.display_size.width, v.display_size.height
    );
    println!("CFA order            {}", s.cfa_layout.name_upper());
    println!(
        "bit depth            {} (colour transform depth {})",
        s.bits_per_sample, s.median_bits
    );
    println!("CRX version          0x{:X}", s.version);
    println!(
        "planes               {} of {} x {}, encoding type {}",
        s.plane_count,
        s.plane_width(),
        s.plane_height(),
        s.encoding_type
    );
    println!(
        "wavelet levels       {} ({} sub-bands per plane)",
        s.wavelet_levels,
        s.subband_count()
    );
    println!(
        "tiles                {} x {} of {} x {}",
        s.tile_columns(),
        s.tile_rows(),
        s.tile_width,
        s.tile_height
    );
    println!("frame header size    {}", s.frame_header_size);
    if let Some(adjust) = &v.color_adjust {
        let text: Vec<String> = adjust.iter().map(|value| value.to_string()).collect();
        println!("colour trim (0x4034) {}", text.join(", "));
    }
    let (mut min, mut max, mut sum) = (i64::MAX, 0i64, 0i64);
    for f in file.frames() {
        min = min.min(f.size as i64);
        max = max.max(f.size as i64);
        sum += f.size as i64;
    }
    if file.frame_count() > 0 {
        println!(
            "frame sizes          min {}, max {}, mean {}",
            min,
            max,
            sum / file.frame_count() as i64
        );
        let first = file.frames()[0];
        println!(
            "first frame          offset {}, size {}",
            first.offset, first.size
        );
        let last = file.frames()[file.frames().len() - 1];
        println!(
            "last frame           offset {}, size {}",
            last.offset, last.size
        );
    }
    for scale in CrxScale::ALL {
        if scale as i32 > 1 << s.wavelet_levels {
            break;
        }
        let m = s.get_mosaic_size(scale);
        let w = v.get_picture_window(scale);
        println!(
            "scale 1/{:<2}            output {} x {}, window ({}, {}) {} x {}, RGB picture of the window without demosaic {} x {}",
            scale as i32,
            m.width,
            m.height,
            w.x,
            w.y,
            w.width,
            w.height,
            w.width / 2,
            w.height / 2
        );
    }
    Ok(0)
}

fn decode(path: &str, o: &Arguments) -> Result<i32, CrxError> {
    let frame = o.int("--frame", 0)?;
    let scale = o.scale()?;
    let output = o.required("--out")?;
    let output_path = Path::new(&output);
    let file = CrmFile::open(path)?;
    let stream = &file.video().stream;
    let mut decoder = CrxDecoder::new(stream, o.int("--plane-threads", 4)?)?;
    if scale != CrxScale::Full && !o.flag("--no-correction") {
        let measured = decoder.measure_reduced_scale_correction_file(&file, frame, &none())?;
        decoder.set_reduced_scale_correction(Some(measured));
    }
    let size = stream.get_mosaic_size(scale);
    let (size_w, size_h) = (size.width as usize, size.height as usize);
    let mut mosaic = vec![0u16; size_w * size_h];
    let watch = Instant::now();
    decoder.decode_bayer_file(&file, frame, scale, &mut mosaic, &none())?;
    let elapsed = watch.elapsed();
    println!(
        "frame {} at 1/{}: {} x {} in {:.1} ms (first call, includes start-up cost)",
        frame,
        scale as i32,
        size.width,
        size.height,
        elapsed.as_secs_f64() * 1000.0
    );

    let window = file.video().get_picture_window(scale);
    if o.flag("--preview") {
        let matrix = match &file.video().color_adjust {
            Some(adjust) => Some(CrxPreview::camera_to_cinema_gamut(adjust)?.to_vec()),
            None => None,
        };
        let preview = CrxPreview::new(&CrxPreviewOptions {
            camera_to_cinema_gamut: matrix,
            ..Default::default()
        })?;
        let p = CrxPreview::get_size(window.width, window.height);
        let mut rgb = vec![0u16; 3 * p.width as usize * p.height as usize];
        preview.develop(
            &mosaic,
            size.width,
            size.height,
            stream.cfa_layout,
            Some(window),
            &mut rgb,
        )?;
        image_writers::write_png(output_path, &rgb, p.width as usize, p.height as usize, 3, 0)?;
        report_levels(&rgb);
        println!(
            "wrote {}: {} x {} RGB, 16-bit video-range Canon Log 2",
            output, p.width, p.height
        );
        return Ok(0);
    }

    let (mut width, mut height) = (size_w, size_h);
    let crop: Vec<u16>;
    let mut pixels: &[u16] = &mosaic;
    if o.flag("--window") {
        let (wx, wy, ww, wh) = (
            window.x as usize,
            window.y as usize,
            window.width as usize,
            window.height as usize,
        );
        let mut cropped = vec![0u16; ww * wh];
        for y in 0..wh {
            cropped[y * ww..(y + 1) * ww].copy_from_slice(&mosaic[(wy + y) * size_w + wx..][..ww]);
        }
        crop = cropped;
        pixels = &crop;
        width = ww;
        height = wh;
    }
    let max_value = (1 << stream.median_bits) - 1;
    let extension = output_path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    match extension.as_str() {
        "raw16" => image_writers::write_raw16(output_path, pixels)?,
        "pgm" => image_writers::write_pgm(output_path, pixels, width, height, max_value)?,
        "png" => image_writers::write_png(
            output_path,
            pixels,
            width,
            height,
            1,
            (16 - stream.median_bits) as u32,
        )?,
        _ => {
            return Err(CrxError::Argument(
                "--out must end in .raw16, .pgm or .png.".to_string(),
            ))
        }
    }
    println!(
        "wrote {}: {} x {} Bayer {}",
        output,
        width,
        height,
        stream.cfa_layout.name_upper()
    );
    Ok(0)
}

/// Prints the highest code per channel on a 10-bit scale (the predicted clip level is 871.4).
fn report_levels(rgb: &[u16]) {
    let mut max = [0i32; 3];
    let mut min = [65535i32; 3];
    let mut sum = [0i64; 3];
    for (i, &value) in rgb.iter().enumerate() {
        let c = i % 3;
        max[c] = max[c].max(value as i32);
        min[c] = min[c].min(value as i32);
        sum[c] += value as i64;
    }
    let n = (rgb.len() / 3) as f64;
    println!(
        "levels on a 10-bit scale: max R {:.1} G {:.1} B {:.1}; min R {:.1} G {:.1} B {:.1}; mean R {:.1} G {:.1} B {:.1}",
        max[0] as f64 / 64.0,
        max[1] as f64 / 64.0,
        max[2] as f64 / 64.0,
        min[0] as f64 / 64.0,
        min[1] as f64 / 64.0,
        min[2] as f64 / 64.0,
        sum[0] as f64 / 64.0 / n,
        sum[1] as f64 / 64.0 / n,
        sum[2] as f64 / 64.0 / n
    );
}

fn compare(path: &str, o: &Arguments) -> Result<i32, CrxError> {
    let frame = o.int("--frame", 0)?;
    let truth_path = o.required("--truth")?;
    let file = CrmFile::open(path)?;
    let mut decoder = CrxDecoder::new(&file.video().stream, o.int("--plane-threads", 4)?)?;
    let size = file.video().stream.get_mosaic_size(CrxScale::Full);
    let mut mosaic = vec![0u16; size.width as usize * size.height as usize];
    decoder.decode_bayer_file(&file, frame, CrxScale::Full, &mut mosaic, &none())?;
    let truth_bytes = std::fs::read(&truth_path)?;
    if truth_bytes.len() != mosaic.len() * 2 {
        println!(
            "frame {}: SIZE MISMATCH, truth has {} bytes, decode has {}",
            frame,
            truth_bytes.len(),
            mosaic.len() * 2
        );
        return Ok(1);
    }
    let mut different: i64 = 0;
    let mut first: Option<(usize, u16)> = None;
    let mut max_delta = 0i32;
    for (i, (&ours, theirs)) in mosaic
        .iter()
        .zip(truth_bytes.as_chunks::<2>().0)
        .enumerate()
    {
        let theirs = u16::from_le_bytes(*theirs);
        if ours != theirs {
            different += 1;
            if first.is_none() {
                first = Some((i, theirs));
            }
            max_delta = max_delta.max((ours as i32 - theirs as i32).abs());
        }
    }
    let Some((first_index, first_truth)) = first else {
        println!(
            "frame {}: IDENTICAL, {} samples ({} x {})",
            frame,
            mosaic.len(),
            size.width,
            size.height
        );
        return Ok(0);
    };
    println!(
        "frame {}: {} of {} samples differ, largest difference {}, first at x {}, y {} (ours {}, truth {})",
        frame,
        different,
        mosaic.len(),
        max_delta,
        first_index % size.width as usize,
        first_index / size.width as usize,
        mosaic[first_index],
        first_truth
    );
    Ok(1)
}

fn bench(path: &str, o: &Arguments) -> Result<i32, CrxError> {
    let (first, last) = o.range("--frames")?;
    let scale = o.scale()?;
    let threads = o.int("--threads", 1)?.clamp(1, 64) as usize;
    let plane_threads = o.int("--plane-threads", 1)?;
    let repeat = o.int("--repeat", 1)?.max(1);
    let seconds = o.int("--seconds", 0)? as f64;
    let preload = o.flag("--preload");
    let warmup = o.int("--warmup", 4)?.max(0);
    let no_correction = o.flag("--no-correction");

    let file = CrmFile::open(path)?;
    if first < 0 || last >= file.frame_count() || last < first {
        return Err(CrxError::Argument(format!(
            "--frames must lie inside 0..{}.",
            file.frame_count() - 1
        )));
    }
    let count = last - first + 1;
    let size = file.video().stream.get_mosaic_size(scale);

    let mut samples: Option<Vec<Vec<u8>>> = None;
    if preload {
        let mut loaded = Vec::with_capacity(count as usize);
        for i in 0..count {
            let mut sample = vec![0u8; file.frames()[(first + i) as usize].size as usize];
            file.read_frame(first + i, &mut sample)?;
            loaded.push(sample);
        }
        samples = Some(loaded);
    }

    let correction = if scale != CrxScale::Full && !no_correction {
        let mut decoder = CrxDecoder::new(&file.video().stream, plane_threads)?;
        Some(decoder.measure_reduced_scale_correction_file(&file, first, &none())?)
    } else {
        None
    };
    let mut decoders = Vec::with_capacity(threads);
    for _ in 0..threads {
        let mut decoder = CrxDecoder::new(&file.video().stream, plane_threads)?;
        decoder.set_reduced_scale_correction(correction.clone());
        decoders.push((
            decoder,
            vec![0u16; size.width as usize * size.height as usize],
        ));
    }

    let file = &file;
    let samples = samples.as_deref();
    let decode_one =
        |decoder: &mut CrxDecoder, output: &mut [u16], index: i32| -> Result<(), CrxError> {
            match samples {
                Some(samples) => {
                    decoder.decode_bayer(&samples[(index - first) as usize], scale, output, &none())
                }
                None => decoder.decode_bayer_file(file, index, scale, output, &none()),
            }
        };

    // Warm-up: sizes every buffer and fills the caches (the C# also needs it for its JIT compiler).
    run_threads(&mut decoders, |t, (decoder, output)| {
        // At least --warmup frames and at least one and a half seconds.
        let warm_start = Instant::now();
        let mut i = 0;
        while i < warmup || (warmup > 0 && warm_start.elapsed().as_secs_f64() < 1.5) {
            decode_one(decoder, output, first + (i + t as i32) % count)?;
            i += 1;
        }
        Ok(())
    })?;

    let decode_nanos = AtomicU64::new(0);
    let min_nanos = AtomicU64::new(u64::MAX);
    let next = AtomicI64::new(0);
    let done = AtomicI64::new(0);
    let total = count as i64 * repeat as i64;
    let wall = Instant::now();
    run_threads(&mut decoders, |_, (decoder, output)| {
        let (mut local, mut local_min) = (0u64, u64::MAX);
        loop {
            let job = next.fetch_add(1, Ordering::SeqCst);
            if if seconds > 0.0 {
                wall.elapsed().as_secs_f64() >= seconds
            } else {
                job >= total
            } {
                break;
            }
            let start = Instant::now();
            decode_one(decoder, output, first + (job % count as i64) as i32)?;
            let elapsed = start.elapsed().as_nanos() as u64;
            local += elapsed;
            local_min = local_min.min(elapsed);
            done.fetch_add(1, Ordering::SeqCst);
        }
        decode_nanos.fetch_add(local, Ordering::SeqCst);
        min_nanos.fetch_min(local_min, Ordering::SeqCst);
        Ok(())
    })?;
    let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
    let total = done.load(Ordering::SeqCst);

    let latency_ms = decode_nanos.load(Ordering::SeqCst) as f64 / 1e6 / total as f64;
    println!(
        "bench scale 1/{} ({} x {}) frames {}..{}, {} decodes in {:.1} s, threads {}, plane-threads {}, {}",
        scale as i32,
        size.width,
        size.height,
        first,
        last,
        total,
        wall_ms / 1000.0,
        threads,
        plane_threads,
        if preload { "preloaded" } else { "file reads included" }
    );
    println!(
        "  throughput          {:.2} frames/s",
        total as f64 * 1000.0 / wall_ms
    );
    println!("  wall per frame      {:.2} ms", wall_ms / total as f64);
    println!(
        "  latency per frame   {:.2} ms mean, {:.2} ms best",
        latency_ms,
        min_nanos.load(Ordering::SeqCst) as f64 / 1e6
    );
    println!("  allocated per frame n/a (no garbage collector)");
    println!("  peak working set    n/a");
    Ok(0)
}

/// Measures the reduced-scale level offsets on the given frames and prints them and their mean.
fn correction(path: &str, o: &Arguments) -> Result<i32, CrxError> {
    let file = CrmFile::open(path)?;
    let mut decoder = CrxDecoder::new(&file.video().stream, o.int("--plane-threads", 4)?)?;
    let join = |offsets: &[f64], separator: &str| {
        offsets
            .iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join(separator)
    };
    let mut all = Vec::new();
    for item in o.required("--frames")?.split(',') {
        let frame = parse_int(item)?;
        let m = decoder.measure_reduced_scale_correction_file(&file, frame, &none())?;
        println!("frame {:>5}: {}", frame, join(m.offsets(), " "));
        all.push(m);
    }
    println!(
        "mean       : {}",
        join(CrxReducedScaleCorrection::average(&all)?.offsets(), ", ")
    );
    println!(
        "built-in   : {}",
        join(CrxReducedScaleCorrection::default().offsets(), ", ")
    );
    println!("(planes 0..3 at 1/2, then 1/4, then 1/8; sample codes)");
    Ok(0)
}

/// Runs `body` once per item, each on a thread of its own (on the caller when there is one item).
fn run_threads<T: Send>(
    items: &mut [T],
    body: impl Fn(usize, &mut T) -> Result<(), CrxError> + Sync,
) -> Result<(), CrxError> {
    if items.len() == 1 {
        return body(0, &mut items[0]);
    }
    let body = &body;
    let failure = std::thread::scope(|scope| {
        let workers: Vec<_> = items
            .iter_mut()
            .enumerate()
            .map(|(index, item)| scope.spawn(move || body(index, item)))
            .collect();
        let mut failure: Option<CrxError> = None;
        for worker in workers {
            match worker.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    failure.get_or_insert(e);
                }
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        failure
    });
    match failure {
        Some(e) => Err(CrxError::Io(std::io::Error::other(format!(
            "A worker failed: {e}"
        )))),
        None => Ok(()),
    }
}

fn parse_int(text: &str) -> Result<i32, CrxError> {
    text.trim()
        .parse::<i32>()
        .map_err(|_| CrxError::Argument(format!("'{text}' is not a whole number.")))
}

struct Arguments {
    values: HashMap<String, Option<String>>,
}

impl Arguments {
    fn new(args: &[String]) -> Result<Arguments, CrxError> {
        let mut values = HashMap::new();
        let mut i = 0;
        while i < args.len() {
            if !args[i].starts_with("--") {
                return Err(CrxError::Argument(format!(
                    "Unexpected argument '{}'.",
                    args[i]
                )));
            }
            let has_value = i + 1 < args.len() && !args[i + 1].starts_with("--");
            let name = args[i].to_lowercase();
            if has_value {
                i += 1;
                values.insert(name, Some(args[i].clone()));
            } else {
                values.insert(name, None);
            }
            i += 1;
        }
        Ok(Arguments { values })
    }

    fn flag(&self, name: &str) -> bool {
        self.values.contains_key(name)
    }

    fn value(&self, name: &str) -> Option<&str> {
        self.values.get(name).and_then(|v| v.as_deref())
    }

    fn required(&self, name: &str) -> Result<String, CrxError> {
        self.value(name)
            .map(str::to_string)
            .ok_or_else(|| CrxError::Argument(format!("{name} <value> is required.")))
    }

    fn int(&self, name: &str, fallback: i32) -> Result<i32, CrxError> {
        match self.value(name) {
            Some(v) => parse_int(v),
            None => Ok(fallback),
        }
    }

    fn scale(&self) -> Result<CrxScale, CrxError> {
        CrxScale::from_divisor(self.int("--scale", 1)?)
            .ok_or_else(|| CrxError::Argument("--scale must be 1, 2, 4 or 8.".to_string()))
    }

    fn range(&self, name: &str) -> Result<(i32, i32), CrxError> {
        let v = self.required(name)?;
        match v.find("..") {
            None => {
                let single = parse_int(&v)?;
                Ok((single, single))
            }
            Some(dots) => Ok((parse_int(&v[..dots])?, parse_int(&v[dots + 2..])?)),
        }
    }
}
