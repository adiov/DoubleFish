# <img src="docs/media/doublefish.png" alt="" width="44"> DoubleFish

DoubleFish is a Rust desktop app and CLI for previewing, correcting, and exporting fisheye video and photos in VR180, 360°, and flat formats.

![DoubleFish previews a Canon EOS R50 V clip, inspects stereo alignment, shows headset controls, and exports VR180](docs/media/canon-sample.gif)

Try the **RF-S3.9mm Original Clip** from [Canon’s sample page](https://app.ssw.imaging-saas.canon/app/en/vru.html).

## Install

1. Install FFmpeg. On Windows, use [Gyan’s full build](https://www.gyan.dev/ffmpeg/builds/). On macOS, run [`brew install ffmpeg`](https://formulae.brew.sh/formula/ffmpeg). Put `ffmpeg` and `ffprobe` on your PATH or select their folder in **Tools → FFmpeg**. Neural upscaling needs libplacebo and Vulkan.
2. Download the Windows x64 or Apple silicon ZIP from **Releases**, and extract it. Open `doublefish-app.exe` on Windows or `DoubleFish.app` on macOS. The CLI is `doublefish`.

The Windows build is unsigned and the macOS build is unnotarized. After verifying the ZIP, follow your system’s per-app instructions or build locally. [Windows SmartScreen](https://learn.microsoft.com/windows/apps/package-and-deploy/smartscreen-reputation) · [macOS Gatekeeper](https://support.apple.com/en-us/102445)

## Command-line interface

Use `doublefish` to inspect clips, render still previews, and automate exports. Run `doublefish --help` for all commands and options. The examples assume the CLI is on your `PATH`. From the extracted folder, use `.\doublefish.exe` in PowerShell or `./doublefish` on macOS.

```sh
doublefish probe clip.mp4
doublefish preview clip.mp4 frame.png --time 2 --width 960
doublefish convert clip.mp4 vr180.mp4 --layout 3d180 --in 2 --out 5 --eye-size 960
```

If FFmpeg is installed outside your `PATH`, pass `--ffmpeg-dir <folder>` or set `DOUBLEFISH_FFMPEG_DIR`.

## MCP server

Connect an AI agent to DoubleFish as a local stdio server. For the desktop editor, choose **Tools → Copy MCP configuration** and paste the JSON into your client. For manual setup, enter the absolute executable path and the argument below.

- **Desktop editor** (`doublefish-app --mcp`) opens a dedicated window on the first editor tool call. The agent works with the same clip edits, preview and export queue you see in that window. Answer any confirmation there.
- **Background media tools** (`doublefish mcp`) inspect local files, render still previews, and start, track, or cancel exports with the CLI defaults. Keep the connection open until the render finishes. Make FFmpeg and ffprobe available through `PATH` or `DOUBLEFISH_FFMPEG_DIR`.

On Windows, use the `.exe` executables. On macOS, the desktop executable is `DoubleFish.app/Contents/MacOS/doublefish-app`. Give the client absolute media paths.

### Working in the editor through MCP

1. Open a file with `desktop_open_clip`, or browse a folder with `desktop_open_folder` and `desktop_list_clips`. Use a path from the list to select the clip. Call `desktop_state` with `{"wait_for":"editor_ready"}` before editing. The same tool can wait for `preview_ready` after a change. Check the returned flag after the wait.
2. Read `desktop_state` for the clip's available lens calibrations, correction and colour controls, RAW development options, and export settings. For example, an agent can select a lens calibration, detect lens circles on supported media, set manual or automatic horizon correction, analyze stereo alignment, or set stabilization strength. Check the returned correction state for analysis progress and results.
3. Use `desktop_seek` or `desktop_playback` to find a frame. Switch between original and projected views with `desktop_set_preview_view`, then request `desktop_preview` when `preview_ready` is true. Set the export range with `desktop_set_trim`. For example, `{"start_seconds":2,"end_seconds":5}` selects three seconds. Pass `null` for both points to clear the range.
4. Choose settings from `export_settings.choices` with `desktop_set_export_settings`, then call `desktop_queue_export` with an absolute output path. Read `desktop_state.export_jobs` for each job's ID, progress and result. Pass its ID as `job_id` to `desktop_cancel_export` to cancel a waiting or running job. Keep the connection open while it runs.

## Inspecting a VR clip

- In **Correction → Stereo alignment**, choose **Inspect matched details…** to see the analyzed frame. Select a detail in either eye and switch between **Before alignment** and **After alignment**. The linked magnifiers show the vertical offset for that detail.
- In the **Projected** preview, select **Look around**. Drag to turn, scroll to zoom, and double-click to face forward again. On a stereo clip, use **View** to switch eyes. The viewing direction affects only the preview.

### Live headset preview

1. Connect the computer and headset to the same local network. Open a stereo VR clip or photo, select **Projected**, expand **Headset preview**, and choose **Start sharing**.
2. Open the displayed address in the headset browser and press **Play**. On Quest 3, switch to **Focus View** (Theater View), enter video fullscreen, then point below the window to reveal the toolbar. Choose **⋯ → Projection Mode → 180° 3D SBS**. Other headsets need a browser player with a 180° side-by-side mode.
3. Keep the headset video playing while you play, scrub, or adjust the clip in DoubleFish. Enable **Play clip audio on the headset** for sound. Choose **Stop sharing** when done.

Preview defaults to **1440 × 1440 per eye** at up to **30 fps**. Lower the resolution for slower connections or select **Up to 60 fps**. One headset can watch over local HTTP. Anyone on the network with the address can watch while sharing is on.

## Build from source

Install [Rust](https://rustup.rs/) 1.100.1 or newer. On macOS, install the Xcode Command Line Tools. On Windows, select the release toolchain from the clone.

```powershell
rustup toolchain install 1.100.1-x86_64-pc-windows-gnullvm --component rust-mingw --profile minimal
rustup override set 1.100.1-x86_64-pc-windows-gnullvm
```

Build from the clone with PowerShell 7.4 or newer. The release build removes local source paths from both executables and checks them before packaging.

```sh
pwsh -File tools/release/Build-DoubleFish.ps1
cargo run --release --locked -p doublefish-app
```

The RAW colour model is built in. To use your own Canon tables, go to **Tools → RAW colour → Choose external tables**.

Run `cargo test --workspace --release --locked` for the workspace tests. Optional comparisons use fixtures supplied outside the source tree. Set `DOUBLEFISH_TEST_REFERENCE_DIR` to the root of your reference datasets. The RAW and MP4 integration tests accept individual files through `DOUBLEFISH_TEST_R5C_CLIP` and `DOUBLEFISH_TEST_R5C_MP4_CLIP`. Tests that need a separate calibration or decode baseline identify the corresponding setting in their skip message.

[MIT](LICENSE) · [CRX decoder and third-party licences](THIRD-PARTY.md)
