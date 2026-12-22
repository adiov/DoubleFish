//! Port of src/DoubleFish.Cli/HelpText.cs.
//!
//! The inherited options name NVENC on every platform. On macOS the engine maps
//! `h265-nvenc` and ProRes to VideoToolbox encoders
//! (`sink::video_toolbox`); that mapping has never run on a Mac, so the help does not promise it yet.

/// The text printed by `doublefish --help`. Its lines end in a line feed on every platform, as in
/// the C# (a raw string literal of a file with Unix line ends).
pub const FULL: &str = r#"doublefish - converts dual fisheye VR clips to VR and Theater video

USAGE
  doublefish convert <in> <output file or DPX directory> [conversion options] [encoder options]
  doublefish link <in> [conversion options] [--layout <name>] [--theater-crop <ratio>]
                  [--out <file>] [--overwrite]
  doublefish preview <in> <out.png> [--time t] [--width N] [--source] [conversion options]
  doublefish probe <in>
  doublefish detect-circles <in> [--time t]
  doublefish inspect <file.mp4|.mov> [--any-layout]
  doublefish presets
  doublefish mcp
  doublefish --help

COMMANDS
  convert          Convert a clip (or the part between --in and --out).
  link             Save a DaVinci Resolve link beside the recording.
                   Requires lens calibration and always uses Precise projection.
  preview          Write one projected side-by-side 180° frame as a PNG.
                   --source keeps the fisheye view. An explicit --color applies to calibrated R5 C MP4.
  probe            Print frame size, frame rate, length, codec, colour tags,
                   start timecode and the lens calibration the camera
                   stored in the clip.
  detect-circles   Find the two image circles in one frame and print them.
  inspect          Print the spherical and stereo metadata (st3d / sv3d).
                   Exit code 0 for side-by-side VR180 by default.
                   --any-layout accepts other recognized 2D or 3D VR layouts.
  presets          List the lens presets.
  mcp              Serve media tools to an MCP client over standard input and output.
                   Use doublefish-app --mcp for tools that also control a desktop window.

CONVERSION OPTIONS (convert, preview and link)
  --calibration <source>   Where the starting values come from:
                           auto    the lens calibration stored in the clip
                                   (this lens unit's factory measurements);
                                   if it has none, the built-in design of the
                                   lens it names; if that fails, the preset.
                           preset  the lens preset, whatever the clip holds.
                           sidecar the enabled parallax correction saved alongside the clip.
                                   Applies to projection and RAW source optics.
                                   Mutually exclusive with --auto-parallax.
                           Default: auto, or preset when --lens is given.
                           The source used and any notes are printed.
                           (Before this option existed the preset was always
                           used; add '--calibration preset' to get that.)
  --projection <mode>      fast: FFmpeg's ideal fisheye, quick.
                           precise: our own remap through the lens's factory
                           model (real radial law, per-unit magnification).
                           Needs a lens calibration (--calibration auto or sidecar).
                           Precise is the default for RAW, calibrated EOS R5 C
                           / RF 5.2mm MP4, and Theater exports.
  --mask <mode>            Edge of the lens's field of view: auto (default,
                           sharp edge), off, feather (soft edge over the last
                           2 degrees), or hard (sharp edge with no side fade).
  --lens <id>              Lens preset (see 'presets'). Default: the first one.
  --fov <degrees>          Angle covered by each circle's diameter, both eyes.
                           Fast projection only; precise ignores it.
  --eye-size <pixels>      Output width of one eye. Default: the camera's
                           standard VR size when known, otherwise source
                           detail for VR, and 1920 for Theater.
  --swap | --no-swap       Force the eye order. Default: from the calibration
                           or the preset.
                           Swapped means the left half of the source frame
                           is the viewer's right eye (lenses that cross).
  --horizon y,p,r          Rotate both eyes: yaw,pitch,roll in degrees.
  --auto-horizon [axes]    Level the picture from the camera attitude stored
                           in the clip. Axes: tilt, roll or tilt,roll
                           (default both). Needs --calibration auto; replaces
                           --horizon.
  --auto-parallax          Analyze stereo alignment from calibrated footage.
                           RAW source previews use the fitted centres with
                           enabled RAW lens corrections.
  --stabilize <strength>   Track camera motion and use Precise projection.
                           standard or prioritize-stability.
                           R5 C RAW can use a saved parallax fit for analysis.
  --stabilization-detection <speed|accuracy>
                           Tracking cadence for supported gyro clips.
  --left-offset y,p,r      Rotation of the circle in the left half of the
  --right-offset y,p,r     source frame / the right half, replacing the
                           calibration's own angles for that lens.
                           Positive yaw looks right, positive pitch looks up,
                           positive roll turns the picture clockwise.
  --left-center x,y        Move a circle's centre (source pixels) and keep
  --right-center x,y       its radius. With the two offsets above this is how
                           a parallax correction is entered by hand.
  --auto-circles           Detect the circle or circles instead of using
                           the preset's positions and sizes. Only with a
                           preset (--calibration preset or --lens): refused
                           with a lens calibration, whose radius belongs to
                           its own field of view.
  --auto-centers           Detect only the circle centres and keep the
                           radius. Use this with the RF-S 3.9mm preset: that
                           lens lights the sensor beyond its nominal angle,
                           so the detected radius is too large. With a lens
                           calibration it replaces the factory centres.
  --circles-time <t>       Frame used by --auto-circles / --auto-centers.
                           Default: the first frame converted (or previewed).
  --left-circle x,y,r      Set a circle by hand: centre and radius in source
  --right-circle x,y,r     pixels. Wins over --auto-circles.
  --color <what>           none (default), clog, clog2, clog3, clog3-assist,
                           clog3-bt2020, clog3-bt709, clog3-bt2020-assist,
                           clog3-bt709-assist, pq, hlg, or a .cube 3D LUT path.
                           pq and hlg display BT.2020 HDR as Rec.709.
                           The clog3 assist options are the MP4 display looks for
                           Cinema Gamut, BT.2020, and BT.709 respectively.
                           The clog names convert Canon Log footage to
                           Rec.709: clog = Canon Log / BT.709 gamut,
                           clog2 and clog3 = Cinema Gamut.

RAW DEVELOPMENT OPTIONS (convert, preview)
  --raw-space <name>       cinema-gamut (default), bt709, bt2020, or dci-p3.
  --raw-gamma <name>       clog2 (default), clog3, wide-dr, bt709, dci, bt2020,
                           pq, hlg, cmt709, or camera709. Choices depend on the space.
  --raw-brightness <EV>    Exposure adjustment from -3 to 3 stops.
  --raw-iso <ISO>          Develop using a selected ISO.
  --raw-temperature <K>   Custom white balance from 2000 to 15000 K.
  --raw-wb-shift <value>   White balance shift from -10 to 10.
  --raw-white-point <x,y,frame>
                           Sample white at normalized source coordinates
                           on a zero-based source frame.
  --raw-sharpness <strength,fineness,threshold>
                           Three integers from 0 to 10.
  --raw-noise-reduction <level>
                           Noise reduction from 0 to 3.
  --raw-chromatic-aberration
  --raw-peripheral-illumination
                           Enable the corresponding RAW lens correction.
  --raw-tables <source>    Colour for full-quality RAW development.
                           auto (default) uses detected external tables
                           and the DoubleFish model for other profiles.
                           doublefish uses the bundled DoubleFish model.
                           A folder selects your own external tables.
                           Also selects the input for parallax and
                           stabilization analysis on R5 C 8K 12-bit RAW
                           recorded with the RF 5.2mm Dual Fisheye.

RESOLVE LINK OPTIONS (link)
  --out <file>             Write to this path instead of <in>.doublefish-link.json.
  --overwrite              Replace an existing link.
                           Links cover the entire recording. Resolve handles
                           RAW development and colour. Reload after saving.

LAYOUT OPTIONS (convert and link)
  --layout <name>          3d180 (default), 3d360, 2d180, 2d360,
                           3d-theater, or 2d-theater.
                           360° layouts add black padding in exports.
                           In Resolve they render as 180°.
                           2D layouts use the viewer's left eye.
  --theater-crop <ratio>   16:9 (default), 8:9, 1:1, 4:3, 9:16, 3:4,
                           or uncropped. Uses Precise remapping.

ENCODER OPTIONS (convert)
  --theater-mode <1|2>     3D Theater display mode. Mode 2 writes a 1:2
                           pixel aspect ratio for the 16:9 per-eye crop.
  --neural-upscale [file]  Double 4K MP4 to 8K 3D 180° or 360° with ArtCNN.
                           Optionally supply an mpv 2× .glsl/.hook shader.
                           Requires FFmpeg with libplacebo and Vulkan.
  --codec <name>           h264, h265 (default), h265-nvenc, prores (.mov only), or dpx.
                           DPX creates a new directory with 16-bit frames and WAV tracks by default.
  --quality <N>            Constant quality, 0-51, lower is better. Default 18.
  --bitrate <kbps>         Average video bitrate instead of --quality.
  --speed <name>           fast, balanced (default), slow.
  --bit-depth <bits>       Video: 8 or 10. DPX: 10 or 16.
  --hevc-444              Encode 10-bit HEVC with full-resolution chroma.
  --audio <mode>           copy, aac, none. Default: copy AAC, re-encode others.
  --in <t>  --out <t>      Convert only this part of the clip.
  --no-metadata            Omit the spherical and stereo layout metadata.
  --overwrite              Replace an existing output file.

OTHER
  --ffmpeg-dir <folder>    Folder with ffmpeg and ffprobe, if not on PATH
                           (or set DOUBLEFISH_FFMPEG_DIR).

Precise projection writes a constant frame rate (the clip's own; a clip with
uneven frame timing is evened out by repeating or dropping frames) and applies
a colour transform before the remap. On top of FFmpeg's own memory (several GB
for 4K in either mode) it needs about 0.25 GB for a 4K clip at the default
output size and 1.1 GB for an 8K clip; more for a larger --eye-size.
Cinema RAW Light clips (.CRM) default to Precise projection with Cinema
Gamut, Canon Log 2, and recorded white balance and ISO.

A clip's start timecode is carried into the output as a timecode track,
advanced to the first frame written when --in is used (drop-frame aware).
A clip without timecode gives an output without.

Times are seconds (12.5) or h:mm:ss (0:01:12.5). Numbers use a decimal point.
Progress is written to standard error; Ctrl+C stops cleanly and removes the
unfinished file.

EXIT CODES
  0 success   1 failed   2 bad command line   130 cancelled

EXAMPLES
  doublefish link clip.mp4 --auto-horizon --stabilize standard
  doublefish convert clip.mp4 out.mp4 --projection precise --mask feather --auto-horizon
  doublefish convert clip.mp4 out.mp4 --lens rf-s-3.9mm-f3.5-stm-dual-fisheye
  doublefish convert clip.mp4 out.mp4 --calibration preset --auto-circles --color clog3
  doublefish preview clip.mp4 frame.png --time 2 --horizon 0,0,-1.5
  doublefish preview clip.CRM frame.png --raw-space bt709 --raw-gamma bt709
"#;
