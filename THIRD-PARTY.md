# Third-party notices

The DoubleFish source is [MIT-licensed](LICENSE). The separate [CRX decoder](crates/doublefish-crx/README.md) incorporates work from LibRaw and is [LGPL-2.1-only](crates/doublefish-crx/LICENSE.LGPL-2.1.txt).

The desktop app, CLI and OpenFX plugin statically link the CRX decoder. Binary releases include the corresponding source and build instructions. To rebuild all three with a modified decoder, run `pwsh -File tools/release/Build-DoubleFish.ps1` from the release source with the Windows x64 or Apple silicon Rust toolchain for your platform.

- [ArtCNN C4F16](https://github.com/Artoriuz/ArtCNN/releases/tag/v1.6.2) is included with its [MIT licence](crates/doublefish-core/assets/LICENSE.ArtCNN.txt).
- The NVIDIA NVDECODE declarations carry the [NVIDIA MIT notice](crates/doublefish-core/assets/LICENSE.NvidiaNvdecode.txt).
- The plugin’s Rust bindings use declarations from the OpenFX 1.4 headers under the [BSD 3-Clause licence](licenses/OpenFX.txt).
- The desktop app embeds fonts from `epaint_default_fonts`. Their [licence texts](licenses/fonts/) cover Hack, Ubuntu Light, Noto Emoji, and the egui icon font.
- DoubleFish runs [FFmpeg](https://ffmpeg.org/legal.html) and ffprobe as separate programs. The release ZIP contains neither executable. On macOS, the app can ask [Homebrew](https://formulae.brew.sh/formula/ffmpeg) to install and manage FFmpeg. Optional direct downloads come from [Gyan](https://github.com/GyanD/codexffmpeg/releases/tag/9.1) on Windows or [Martin Riedl](https://ffmpeg.martin-riedl.de/) on macOS. These builds and their dependencies retain their own licence terms.
- Graphics drivers are installed separately and retain their own terms.
