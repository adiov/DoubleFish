# Third-party notices

The DoubleFish source is [MIT-licensed](LICENSE). The separate [CRX decoder](crates/doublefish-crx/README.md) incorporates work from LibRaw and is [LGPL-2.1-only](crates/doublefish-crx/LICENSE.LGPL-2.1.txt).

Binary releases include the corresponding source and build instructions for rebuilding with a modified decoder. Build the app and CLI with `pwsh -File tools/release/Build-DoubleFish.ps1` from the release source. Use the Windows x64 or Apple silicon Rust toolchain for your platform.

- [ArtCNN C4F16](https://github.com/Artoriuz/ArtCNN/releases/tag/v1.6.2) is included with its [MIT licence](crates/doublefish-core/assets/LICENSE.ArtCNN.txt).
- The NVIDIA NVDECODE declarations carry the [NVIDIA MIT notice](crates/doublefish-core/assets/LICENSE.NvidiaNvdecode.txt).
- The desktop app embeds fonts from `epaint_default_fonts`. Their [licence texts](licenses/fonts/) cover Hack, Ubuntu Light, Noto Emoji, and the egui icon font.
- FFmpeg and graphics drivers are installed separately and retain their own terms.
