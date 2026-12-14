# <img src="docs/media/doublefish.png" alt="" width="44"> DoubleFish

DoubleFish is a Rust desktop app and CLI for previewing, correcting, and exporting fisheye video and photos in VR180, 360°, and flat formats.

![DoubleFish previews a Canon EOS R50 V clip, inspects stereo alignment, shows headset controls, and exports VR180](docs/media/canon-sample.gif)

Try the **RF-S3.9mm Original Clip** from [Canon’s sample page](https://app.ssw.imaging-saas.canon/app/en/vru.html).

## Install

1. Install FFmpeg. On Windows, use [Gyan’s full build](https://www.gyan.dev/ffmpeg/builds/). On macOS, run [`brew install ffmpeg`](https://formulae.brew.sh/formula/ffmpeg). Put `ffmpeg` and `ffprobe` on your PATH or select their folder in **Tools → FFmpeg**. Neural upscaling needs libplacebo and Vulkan.
2. Download the Windows x64 or Apple silicon ZIP from **Releases**, and extract it. Open `doublefish-app.exe` on Windows or `DoubleFish.app` on macOS. The CLI is `doublefish`.

The Windows build is unsigned and the macOS build is unnotarized. After verifying the ZIP, follow your system’s per-app instructions or build locally. [Windows SmartScreen](https://learn.microsoft.com/windows/apps/package-and-deploy/smartscreen-reputation) · [macOS Gatekeeper](https://support.apple.com/en-us/102445)

On launch, the desktop app checks GitHub for a newer stable DoubleFish release in the background. Select **View release** to open its release page or **Dismiss** to hide the notice for this session. DoubleFish never downloads or installs updates automatically.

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

## Inspecting a VR clip

- In **Correction → Stereo alignment**, choose **Inspect matched details…** to see the analyzed frame. Select a detail in either eye and switch between **Before alignment** and **After alignment**. The linked magnifiers show the vertical offset for that detail.
- In the **Projected** preview, select **Look around**. Drag to turn, scroll to zoom, and double-click to face forward again. On a stereo clip, use **View** to switch eyes. The viewing direction affects only the preview.

### Checking stereo comfort

For stereo VR180 or 360° video, choose **Correction → Check comfort** beside **Analyze alignment**. DoubleFish samples the full recording about twice a second, including footage outside the trim. You can cancel with the same button. The check leaves the picture and export settings unchanged.

Choose **Review** when it finds moments to inspect. Select a time in the list or an amber marker above the timeline to see the frame. **Done** or **Esc** returns to the corrections and hides the markers. Changing the projection or alignment may require another check.

The check looks for vertical offsets, large differences in the position of details between eyes, sudden depth changes, rapid camera movement and roll. Brief changes can fall between samples. Low texture, occlusion and cuts can leave some checks inconclusive. Use a headset to judge the result.

### Matching eye colours

For a stereo video or photo, select **Colour → Match eye colours**. DoubleFish compares shared details in up to seven frames and uses one set of RGB gains for the whole clip to match the right eye's brightness and colour balance to the left. If the samples disagree or there is too little detail, the image stays unchanged.

Use **Hold to compare** in **Projected** to temporarily see the unmatched view. Uncheck **Match eye colours** to remove the correction. The setting travels with clip edits and applies to stereo previews and exports, independently of the colour transform checkboxes. Original and mono views stay unchanged. Matching uses the ungraded image and applies the gains after the selected transform, so check the result when using a strong LUT.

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
