# DoubleFish guide

- [Getting started](#getting-started)
- [Lens calibration](#lens-calibration)
- [Stereo alignment](#stereo-alignment)
- [Checking stereo comfort](#checking-stereo-comfort)
- [Matching eye colours](#matching-eye-colours)
- [Horizon and stabilization](#horizon-and-stabilization)
- [RAW development and colour](#raw-development-and-colour)
- [Live headset preview](#live-headset-preview)
- [Saving clip edits](#saving-clip-edits)
- [DaVinci Resolve](#davinci-resolve)
- [Exporting](#exporting)
- [Command-line interface](#command-line-interface)
- [MCP server](#mcp-server)
- [Running tests](#running-tests)

## Getting started

### FFmpeg

DoubleFish uses `ffmpeg` and `ffprobe` to read, preview and export media. **Tools → FFmpeg** shows the active installation and its version when available. If an external copy is active, DoubleFish hides its install, update and removal controls. Manage that copy with the original installer or package manager.

If DoubleFish can’t find both tools at startup, choose how to set them up. You can also select **Later** and return to **Tools → FFmpeg**.

- **Choose folder…** selects an existing folder containing both tools.
- **Install with Homebrew** runs [`brew install ffmpeg`](https://formulae.brew.sh/formula/ffmpeg) on a Mac with Homebrew installed. Homebrew manages this copy, including updates and removal.
- **Download and install** saves a copy for your user account. If the app offers Homebrew first, select **Use DoubleFish download…** to reach this option.

The direct download uses FFmpeg 9.1 from [Gyan](https://github.com/GyanD/codexffmpeg/releases/tag/9.1) on Windows (75 MB) or [Martin Riedl](https://ffmpeg.martin-riedl.de/) on Apple silicon (57 MB). DoubleFish verifies each archive against its built-in SHA-256 checksum before extraction, then checks the tools’ versions, codecs and filters.

The app and CLI share this download in `%LOCALAPPDATA%\DoubleFish\ffmpeg` on Windows or `~/Library/Application Support/DoubleFish/ffmpeg` on macOS. It requires no administrator privileges and leaves your `PATH` unchanged.

When the DoubleFish download is active, **Tools → FFmpeg → Check for updates** compares it with the version tested for this DoubleFish release. Choose **Reinstall…** to repair it or **Remove downloaded FFmpeg…** to remove only that copy. If a tool goes missing and no other installation is available, the menu offers to install FFmpeg again or remove the incomplete download.

### Open a recording

Open a recording with **Open file…**, drag it into the window or open a folder to browse several clips. To follow along with the screenshots, try the **RF-S3.9mm Original Clip** from [Canon’s sample page](https://app.ssw.imaging-saas.canon/app/en/vru.html).

Switch between **Original** to see the image as recorded and **Projected** to see how it will look after conversion.

In the projected preview, select **Look around** to explore the scene. Drag to turn, scroll to zoom and double-click to face forward again. On a stereo clip, use **View** to switch eyes. Looking around only changes the preview.

Use **Set in** and **Set out** below the timeline to select the part of a recording you want to export. **Clear trim** restores the full recording.

![A beach in the projected preview, with Look around and View highlighted above the image and Set in and Set out below the timeline.](media/preview-and-trim.png)

## Lens calibration

Canon cameras can store measurements for the individual lens used to record a clip. DoubleFish uses these measurements when available to determine how each fisheye image should be projected.

If the recording has no calibration data, DoubleFish can use a lens preset instead.

Built-in presets include the following lenses.

- Canon RF 5.2mm F2.8 L Dual Fisheye
- Canon RF-S 3.9mm F3.5 STM Dual Fisheye
- Canon RF 7–14mm F2.8–3.5 L Fisheye at 7mm
- Generic 180°, 190° and 200° dual fisheye lenses

Under **Correction → Advanced corrections**, you can change the calibration source, adjust the image circles, swap eyes and choose how the edges of the image are masked.

**Fast** projection uses an ideal fisheye model. **Precise** projection uses the lens calibration to account for the actual optical characteristics of the lens.

## Stereo alignment

Even small differences in the position of the two lenses can leave details slightly higher in one eye than the other.

Choose **Correction → Analyze alignment** to find corresponding details in both views and calculate a correction. Automatic alignment requires a supported recording with the camera’s factory lens calibration selected.

Once the analysis finishes, select **Inspect matched details…**. Click a detail in either eye and switch between **Before alignment** and **After alignment**. The linked magnifiers show how closely the two views line up vertically.

![Stereo alignment inspector with the same rock selected in both eyes. The comparison buttons and vertical separation readings are highlighted.](media/stereo-alignment.png)

*For the rock selected here, alignment reduced the vertical separation from 0.36° to 0.12°.*

You can turn **Apply alignment** off to compare the result with the original calibration.

## Checking stereo comfort

Choose **Correction → Check comfort** to scan a stereo VR180 or 360° recording for potential viewing problems. The check leaves the picture and export settings unchanged.

![Check comfort sits beside Analyze alignment in the Correction tab.](media/comfort-check.png)

The check looks for vertical misalignment, excessive differences between the two views, abrupt changes in depth, rapid camera movement and roll.

Select **Review** to jump to the moments it found. You can also select the amber markers above the timeline. Press **Esc** or choose **Done** to return to the corrections. If you change the projection or alignment, you may need to run the check again.

The scan samples the entire recording roughly twice a second, including footage outside the trim. Brief changes can fall between samples, and scenes with little detail can be difficult to evaluate. Use a headset to make the final judgement.

## Matching eye colours

Differences in exposure or white balance between the two lenses can be distracting in a headset.

Select **Colour → Match eye colours** to match the right eye to the left. DoubleFish compares shared details in up to seven frames and calculates a single correction for the recording. If there is too little matching detail or the samples disagree, DoubleFish leaves the image unchanged.

Use **Hold to compare** in the projected preview to see the difference. Uncheck **Match eye colours** to remove the correction.

The correction applies to stereo previews and exports independently of the colour transform checkboxes. Original and mono views stay unchanged. DoubleFish measures the difference before grading and applies the correction after the selected transform, so check the result when using a strong LUT.

## Horizon and stabilization

When the camera records its orientation, **Automatic horizon** can correct tilt and roll independently. You can also adjust pan, tilt and roll manually under **Advanced corrections**.

For moving footage, choose a stabilization strength under **Image stabilization**.

- **Standard** is a good starting point for most recordings.
- **Prioritize stability** applies a stronger correction.

Stabilization requires supported factory lens calibration and more than ten seconds of footage. Wait for the analysis to finish before exporting.

## RAW development and colour

Open a supported Cinema RAW Light (`.CRM`) recording and select **RAW Dev** to adjust exposure, ISO, white balance, sharpness and noise reduction.

DoubleFish includes its own RAW colour model. If you have compatible Canon colour tables, select them under **Tools → RAW colour → Choose external tables…**.

The **Colour** tab includes Canon Log conversions, HDR-to-Rec.709 transforms and support for custom `.cube` LUTs.

**Apply to preview** and **Apply to export** are independent. To use display assist while keeping the exported footage in Canon Log for grading, select only **Apply to preview**.

![The Colour tab with C-Log 3 display assist enabled for preview and disabled for export.](media/preview-colour.png)

## Live headset preview

You can check a stereo video or photo in a headset while working on it in DoubleFish.

1. Connect the computer and headset to the same local network.
2. Select **Projected**, expand **Headset preview** and choose **Start sharing**.
3. Open the displayed address in the headset browser and press **Play**.
4. Select the player’s 180° side-by-side 3D mode.
5. Keep the headset video playing while you play, scrub or adjust the recording in DoubleFish.

![The expanded Headset preview panel with resolution per eye, frame rate and Start sharing highlighted.](media/headset-preview.png)

On Quest 3, switch to **Focus View** (Theater View), enter video fullscreen and point below the window to reveal the toolbar. Choose **⋯ → Projection Mode → 180° 3D SBS**.

The default preview is 1440 × 1440 per eye at up to 30 fps. If playback stutters, try lowering the resolution to 960 × 960 per eye. You can also select up to 60 fps and enable **Play clip audio on the headset**.

One headset can watch at a time. Anyone on the local network with the address can access the preview over HTTP while sharing is enabled. Choose **Stop sharing** when finished.

## Saving clip edits

Use **Clip edits → Save clip edits…** to save your adjustments in a `.doublefish.json` file. If you’re using a custom LUT, switch to **Source colour** or a built-in transform before saving.

To continue on another computer, copy the recording and the edits file, open the recording and select **Clip edits → Load clip edits…**. If the clip uses a saved stereo alignment from an XML file, copy that file alongside the recording too.

DoubleFish checks that the recording matches the saved edits. You can rename or move the original file, but a transcoded copy will no longer match.

## DaVinci Resolve

Keep the original video on your Resolve timeline and make geometry corrections in DoubleFish. The **DoubleFish** OpenFX effect applies the calibrated projection, eye order, alignment, horizon, masks and per-frame stabilization. Resolve handles decoding, RAW development and grading.

The plugin targets Resolve 21.1 or later.

### Install and link a recording

1. Extract the full release package. In DoubleFish, choose **Tools → DaVinci Resolve plugin → Install…**, confirm the destination and approve the administrator prompt. Restart Resolve. The same menu shows the installed version and offers **Remove…**.
2. Open a video with lens calibration in DoubleFish. Adjust the corrections, choose **180°** or **Theater** and the Theater crop in **Export**, then wait for any stabilization analysis to finish.
3. Choose **Clip edits → Save Resolve link**. For `clip.mp4`, DoubleFish writes `clip.mp4.doublefish-link.json` in the same folder. It needs write access there. Keep the two files together when moving media. Use [Save clip edits](#saving-clip-edits) separately to transfer editable settings.
4. Add **DoubleFish** from OpenFX to the clip using one of the workflows below.

For manual installation, copy the entire `DoubleFish.ofx.bundle` folder into the system plugin folder and restart Resolve.

| Platform | Bundle location in the release | System plugin folder |
|---|---|---|
| Windows x64 | Beside `doublefish-app.exe` | `C:\Program Files\Common Files\OFX\Plugins\` |
| Apple silicon | `DoubleFish.app/Contents/Resources/` | `/Library/OFX/Plugins/` |

On macOS, the app’s installer removes the quarantine attribute from the plugin copy it installs. Verify the download before installing.

### Ordinary project with side-by-side video

Leave **Stereoscopic Mode** at **Monoscopic** to keep both image circles together. Apply DoubleFish on the first **Color** node or as an **Edit** effect. For a square timeline, set **Stereo source → Both eyes in one frame**.

**Fit** preserves the whole recording and usually leaves borders. To fill a 3D 180° frame, use a 2:1 timeline such as 3840 × 1920 or 8192 × 4096 in Studio. Select **Fill** for the clip’s scaling in Resolve and for **Input scaling** in DoubleFish. Turn on **Show framing guide**. If the crop cuts a lens circle, switch both settings to **Stretch**. Turn the guide off before delivery.

### Stereoscopic 3D or Immersive project in Studio

1. In **Clip Attributes**, set **Stereoscopic Mode → Side by Side**. Enable **Swap Eyes** for the usual Canon dual-fisheye order, where the viewer’s left eye occupies the right half of the recording. Check the file half in **Status**. The plugin cannot read the **Swap Eyes** setting.
2. Choose **Projection Format → None** or **Rectilinear** for Theater. Avoid **Equirectangular 180°** on Canon recordings. Resolve can project the picture before the effect receives it.
3. Apply the effect on the **Color** page. The Edit page can label both eyes as left. For a non-square timeline, set **Stereo source → One eye per frame** explicitly.

### Change corrections and check the effect

Select **Open in DoubleFish** to open the recording in a new window. If Resolve cannot find the app, start DoubleFish normally once. Make the edits, save the link again and press **Reload** in Resolve. DoubleFish also updates an existing link after stabilization, on clip changes and on close. The first save is always manual. Resolve can cache frames, so reload explicitly after changes.

| Control | What to check |
|---|---|
| **Status** | Check the link and eye order. For a missing, unreadable or mismatched link, the effect passes through the original picture. The recording check compares file size. |
| **Stereo source** | Auto assumes one eye on a square timeline or when Resolve asks for the right eye. Override this if the guide shows the wrong circles. |
| **Input scaling** | Match Resolve’s Fit, Fill, Crop (no resize) or Stretch. Resolve does not report this setting. Auto assumes Fit for a whole recording and Fill for one eye. |
| **View** | Auto shows both eyes side by side for 3D, the left eye for 2D, or the eye supplied by Resolve. Choose a single eye to inspect it. |
| **Show framing guide** | Check the lens outlines, optical centres, scaling and source frame on the unconverted picture. |
| **Show problems in the picture** | Enabled by default. Warnings are drawn into the image and can appear in delivered video. |
| **Frame offset** | Leave at zero on Edit and Color. This applies when the host omits the source frame number. Fusion is unsupported in this release. |

### Limits when grading and delivering

- Resolve scales clips to timeline resolution before the effect. An 8K clip on a UHD timeline loses detail. For full resolution, use a timeline at least as large as the recording in Studio. Leave Inspector transforms, cropping, Dynamic Zoom, lens correction, stabilization and Input Sizing off until after projection.
- For speed changes, use **Nearest** to avoid blending frames. A different timeline frame rate can drop or repeat pictures. Stabilization follows the source frame Resolve reports and uses the nearest correction outside the analyzed range.
- Links always use Precise projection for the full recording. DoubleFish trim, output size, colour, eye matching, LUTs, upscaling and encoder settings stay in the app. Resolve’s decoding and scaling can change pixel values. CPU processing can be slow at 8K. Try Resolve’s render cache for playback.
- Extended 360° layouts render as 180° in the effect. Resolve delivery lacks VR180 metadata. For a tagged VR180 file, [export from DoubleFish](#exporting) or add the metadata separately.

## Exporting

In the **Export** tab, choose a layout under **VR format**. The line below **Output resolution** shows the final frame size. In this example, the two 2048 × 2048 views sit side by side in a 4096 × 2048 frame.

![The Export tab with 3D 180° selected and the resulting 4096 × 2048 frame size highlighted.](media/vr180-export.png)

| Layout | Output |
|---|---|
| 3D 180° | Side-by-side stereoscopic VR180 |
| Extend to 3D 360° | Top-bottom stereoscopic 360° |
| 2D 180° | Monoscopic VR180 |
| Extend to 2D 360° | Monoscopic 360° |
| 3D Theater | Flat stereoscopic video |
| 2D Theater | Conventional flat video |

When converting forward-facing fisheye footage to 360°, the rear hemisphere is black.

### Choosing a video format

| Format | Typical use |
|---|---|
| H.264 | Broad playback compatibility |
| H.265 | High-resolution VR playback and smaller files |
| ProRes 422 HQ | Further editing and colour grading |
| DPX | Working with individual high-bit-depth frames |

For stereoscopic VR180, the resolution setting specifies the width of each eye. An export at 4096 pixels per eye produces an 8192 × 4096 video.

### Neural upscaling

DoubleFish can upscale supported 4K MP4 recordings to 8K stereoscopic 180° or 360° video using the bundled ArtCNN model.

Choose **Precise** projection and 4096 pixels per eye. Upscaling requires FFmpeg with libplacebo support and a Vulkan-capable GPU. It is unavailable for DPX image sequences.

On macOS, both Homebrew’s standard `ffmpeg` and the DoubleFish download lack libplacebo. Homebrew’s [`ffmpeg-full`](https://formulae.brew.sh/formula/ffmpeg-full) includes libplacebo, but 2× neural upscaling still requires working Vulkan support. If both builds are installed, use **Tools → FFmpeg → Choose folder…** to select `/opt/homebrew/opt/ffmpeg-full/bin` on a standard Apple silicon installation.

### Exporting multiple clips

Choose **Export multiple…** to select several recordings and a destination folder. Each clip keeps its own layout, corrections and trim.

If the selection includes both VR and Theater footage, you can configure their output formats separately.

## Command-line interface

The release ZIP includes `doublefish` alongside the desktop app.

The CLI can use [FFmpeg](#ffmpeg) installed through Homebrew or downloaded by DoubleFish. To select a different folder containing both tools, pass `--ffmpeg-dir` to the CLI or set `DOUBLEFISH_FFMPEG_DIR`. The app’s **Choose folder…** setting applies only to the app.

DoubleFish checks the selected folder first, then `DOUBLEFISH_FFMPEG_DIR`, the executable’s folder and its `ffmpeg` subfolder, the DoubleFish download and `PATH`. It skips folders missing either tool.

On macOS, DoubleFish then checks `bin`, `opt/ffmpeg/bin` and `opt/ffmpeg-full/bin` under the Homebrew prefix. This helps the app find FFmpeg when you launch it from Finder without your shell’s `PATH`.

The examples below assume the executable is on your `PATH`. From the extracted folder, use `.\doublefish.exe` in PowerShell or `./doublefish` on macOS.

Run `doublefish --help` for the complete list of options.

### Inspect a recording

```sh
doublefish probe clip.mp4
```

This reports the resolution, frame rate, duration, codec, colour information, timecode and any lens calibration stored in the recording.

### Compare the original and projected image

```sh
doublefish preview clip.mp4 original.png --time 2 --width 960 --source
doublefish preview clip.mp4 projected.png --time 2 --width 960
```

Both commands extract the same frame, two seconds into the recording.

### Make a short test export

```sh
doublefish convert clip.mp4 test.mp4 --layout 3d180 --in 2 --out 5 --eye-size 960
```

This exports three seconds of VR180 video at 1920 × 960. The in and out points are measured from the beginning of the recording.

To export the full clip at the recommended resolution, omit the trim and size options.

```sh
doublefish convert clip.mp4 output.mp4
```

### Apply automatic corrections

For supported recordings with embedded calibration and camera orientation, you can level the horizon and align the two views in one pass.

```sh
doublefish convert clip.mp4 corrected.mp4 --auto-horizon --auto-parallax
```

To include stabilization on a supported clip longer than ten seconds, add `--stabilize standard`.

```sh
doublefish convert clip.mp4 stabilized.mp4 --auto-horizon --auto-parallax --stabilize standard
```

### Save a link for DaVinci Resolve

Use a recording with lens calibration. These commands save the projection settings beside the recording without encoding a video.

```sh
doublefish link clip.mp4 --auto-horizon --layout 3d180
doublefish link clip.mp4 --layout 3d-theater --theater-crop 16:9 --stabilize standard --overwrite
```

The effect looks for `clip.mp4.doublefish-link.json`. Use `--out <file>` to stage a link elsewhere. Put it beside the clip with the expected name before you use it in Resolve. Use `--overwrite` to replace an existing file, then press **Reload** in the effect. The link always uses Precise projection and covers the whole clip. Resolve handles decoding and colour.

### Use a lens preset

List the available presets with their IDs.

```sh
doublefish presets
```

For an RF-S 3.9mm recording without calibration data, try the following preset.

```sh
doublefish preview clip.mp4 frame.png --lens rf-s-3.9mm-f3.5-stm-dual-fisheye --auto-centers
```

For this lens, detecting only the centres preserves the preset’s intended field of view.

### Develop RAW footage

```sh
doublefish preview clip.CRM frame.png --raw-space bt709 --raw-gamma bt709
```

This example produces a Rec.709 preview. RAW development defaults to Cinema Gamut and Canon Log 2, using the recorded white balance and ISO.

### Verify VR metadata

```sh
doublefish inspect output.mp4
```

By default, this checks for side-by-side VR180 metadata. Use `--any-layout` to accept other recognised VR layouts.

### Useful options

| Option | Description |
|---|---|
| `--in`, `--out` | Trim using seconds or `h:mm:ss` |
| `--eye-size` | Set the output width per eye |
| `--color` | Apply a colour transform or `.cube` LUT |
| `--codec` | Select the video encoder or DPX output |
| `--audio none` | Remove audio |
| `--overwrite` | Replace an existing output file |
| `--ffmpeg-dir` | Specify the folder containing FFmpeg and ffprobe |

You can also set `DOUBLEFISH_FFMPEG_DIR` to avoid specifying the folder on every command.

Progress is written to standard error. Press **Ctrl+C** to cancel an export and remove the unfinished output.

## MCP server

DoubleFish supports the Model Context Protocol (MCP), allowing an AI assistant to inspect recordings, preview corrections and run exports locally.

Give the assistant absolute paths to your media files. There are two ways to connect.

### Desktop editor

Use this mode when you want to see and interact with the assistant’s work.

Choose **Tools → Copy MCP configuration** in DoubleFish and paste the configuration into your MCP client.

The first editor tool call opens a dedicated DoubleFish window. You and the assistant work with the same clip, adjustments, preview and export queue. Any confirmation prompts appear in that window.

Here are a few requests you can try.

> Open this recording, check the lens calibration and show me the projected frame at five seconds.

> Analyze the stereo alignment and let me compare the result before exporting.

> Export the first ten seconds using the current editor settings.

If you move the DoubleFish installation, copy the configuration again so the executable path is updated.

### Background media tools

Use this mode for inspecting files and running exports without opening the desktop editor.

Configure your MCP client to launch the `doublefish` executable with the argument `mcp`.

```json
{
  "mcpServers": {
    "doublefish": {
      "command": "C:\\DoubleFish\\doublefish.exe",
      "args": ["mcp"]
    }
  }
}
```

Replace the example path with the absolute path to your installation.

The background server provides the following tools.

| Tool | Purpose |
|---|---|
| `inspect_clip` | Read recording and calibration information |
| `preview_frame` | Render an original or projected frame |
| `start_export` | Start an export using CLI defaults |
| `get_export_status` | Check progress and the final result |
| `cancel_export` | Request cancellation of an active export |

Use an absolute path for the output file. The background server runs one export at a time and requires a new output filename in an existing folder.

Pass the `job_id` returned by `start_export` to `get_export_status` to check progress. Keep the MCP connection open until the export finishes. Disconnecting cancels an active render.

If the client cannot find FFmpeg, set `DOUBLEFISH_FFMPEG_DIR` in the server’s environment to the folder containing both `ffmpeg` and `ffprobe`.

### Manual configuration

| Mode | Executable | Argument |
|---|---|---|
| Desktop, Windows | `doublefish-app.exe` | `--mcp` |
| Desktop, macOS | `DoubleFish.app/Contents/MacOS/doublefish-app` | `--mcp` |
| Background, Windows | `doublefish.exe` | `mcp` |
| Background, macOS | `doublefish` | `mcp` |

Both servers communicate over standard input and output.

## Running tests

Put `ffmpeg` and `ffprobe` on your `PATH` for tests that invoke the tools directly. Run the workspace tests from the repository root.

```sh
cargo test --workspace --release --locked
```

To check the version and ownership shown in the menu, run this test with an external FFmpeg installation active. On macOS it expects Homebrew and uses a stand-in for the install command, leaving your packages unchanged.

```sh
cargo test --release --locked -p doublefish-app -- --ignored --exact ffmpeg_setup::tests::external_installation --nocapture
```

To test the direct download on Windows x64 or Apple silicon, run the following separately. It downloads the pinned build twice in a temporary user profile to check installation, cancellation, reinstallation and removal. This test leaves Homebrew untouched.

```sh
cargo test --release --locked -p doublefish-app -- --ignored --exact ffmpeg_setup::tests::live_install
```

Some integration tests use camera originals or reference data stored outside the source tree.

| Environment variable | Purpose |
|---|---|
| `DOUBLEFISH_TEST_REFERENCE_DIR` | Root of the reference datasets |
| `DOUBLEFISH_TEST_R5C_CLIP` | Canon EOS R5 C Cinema RAW Light recording |
| `DOUBLEFISH_TEST_R5C_MP4_CLIP` | Canon EOS R5 C MP4 recording |

Tests that require additional calibration or decoding baselines identify the missing setting in their skip message.
