# <img src="docs/media/doublefish.png" alt="" width="44"> DoubleFish

DoubleFish is a Rust desktop app and CLI for previewing, correcting, and exporting fisheye video and photos in VR180, 360°, and flat formats.

![DoubleFish previews a Canon EOS R50 V clip, inspects stereo alignment, shows headset controls, and exports VR180](docs/media/canon-sample.gif)

Try the **RF-S3.9mm Original Clip** from [Canon’s sample page](https://app.ssw.imaging-saas.canon/app/en/vru.html).

## Features

- **Fisheye conversion:** Convert fisheye video and photos into stereoscopic or monoscopic VR180, 360° and flat formats. DoubleFish reads the lens calibration stored in supported Canon recordings and includes presets for other lenses.
- **Stereo correction:** Automatically align the left and right views, inspect the results and match the brightness and colour between eyes.
- **VR comfort check:** Scan recordings for potential sources of discomfort, including vertical misalignment, excessive parallax, sudden depth changes and rapid camera movement. Review flagged moments directly on the timeline.
- **Horizon and stabilization:** Level the horizon using the camera’s recorded orientation or adjust it by hand. Stabilize moving footage on supported cameras.
- **DaVinci Resolve** can apply DoubleFish projection, alignment, lens masks and stabilization to the original recording on the timeline through the included OpenFX plugin.
- **RAW development and colour:** Work directly with Canon Cinema RAW Light footage, adjust exposure and white balance, convert Canon Log to Rec.709 or apply your own LUTs.
- **Live VR preview:** Look around the projected image on your desktop or stream it to a headset over your local network. See your adjustments as you make them, without having to export first.
- **Export and batch processing:** Trim clips, queue multiple exports and choose between H.264, H.265, ProRes and DPX image sequences. Supported 4K footage can also be upscaled to 8K.
- **MCP server:** Connect an AI assistant to DoubleFish to inspect recordings, adjust corrections, preview results and automate exports, either through the desktop editor or in the background.

## Install

1. Download DoubleFish for Windows x64 or Apple silicon from [Releases](https://github.com/adiov/DoubleFish/releases) and extract the ZIP.
2. Open `doublefish-app.exe` on Windows or `DoubleFish.app` on macOS.
3. If prompted for FFmpeg, select **Install with Homebrew** on a Mac with Homebrew, or **Download and install** for a copy managed by DoubleFish. To use an existing installation, select **Choose folder…** and locate the folder containing both `ffmpeg` and `ffprobe`.

**Tools → FFmpeg** shows the active installation and its version when available. Use the original installer or package manager to update or remove an external copy. See the [FFmpeg guide](https://github.com/adiov/DoubleFish/blob/main/docs/guide.md#ffmpeg) for setup options.

For [DaVinci Resolve](https://github.com/adiov/DoubleFish/blob/main/docs/guide.md#davinci-resolve), choose **Tools → DaVinci Resolve plugin → Install…**, restart Resolve and use **Clip edits → Save Resolve link** for each calibrated recording.

The Windows build is unsigned and the macOS build is unnotarized. After verifying the download, follow your system’s per-app instructions or build locally. [Windows SmartScreen](https://learn.microsoft.com/windows/apps/package-and-deploy/smartscreen-reputation) · [macOS Gatekeeper](https://support.apple.com/en-us/102445)

## Documentation

The [**DoubleFish guide**](https://github.com/adiov/DoubleFish/blob/main/docs/guide.md) covers lens calibration, stereo correction, headset preview, RAW development, export settings, the command-line interface and MCP integration.

## Build from source

Install [Rust](https://rustup.rs/) 1.100.1 or newer. On macOS, install the Xcode Command Line Tools. On Windows, select the release toolchain from the clone.

```powershell
rustup toolchain install 1.100.1-x86_64-pc-windows-gnullvm --component rust-mingw --profile minimal
rustup override set 1.100.1-x86_64-pc-windows-gnullvm
```

Build from the clone with PowerShell 7.4 or newer.

```sh
pwsh -File tools/release/Build-DoubleFish.ps1
cargo run --release --locked -p doublefish-app
```

For testing and packaging, put `ffmpeg` and `ffprobe` on your `PATH`. On Windows, use the `bin` folder from [Gyan’s full build](https://www.gyan.dev/ffmpeg/builds/). On macOS, run [`brew install ffmpeg`](https://formulae.brew.sh/formula/ffmpeg).

Run the workspace tests with `cargo test --workspace --release --locked`. See the [guide](https://github.com/adiov/DoubleFish/blob/main/docs/guide.md#running-tests) for optional tests that use camera footage and reference data.

[MIT](LICENSE) · [CRX decoder and third-party licences](THIRD-PARTY.md)
