# doublefish-crx

A dependency-free Rust decoder for Cinema RAW Light (.CRM) files. It reads the
media container, decodes CRX wavelets at full or reduced resolution, and
provides sample linearisation and a preview development path.

```sh
cargo test --locked -p doublefish-crx
cargo run --release --locked -p doublefish-crx -- info clip.crm
```

Set `CRX_TEST_CLIP` to a multi-frame CRM recording to exercise file decoding,
seeking, cancellation and truncation. For byte comparisons, set `CRX_TEST_TRUTH`
to a directory of independent full-resolution Bayer decodes named
`libraw-{index}.raw16`, using zero-based indices for the first three frames,
the middle frame (rounding down) and the last frame.

`CRX_TEST_RECORDING_REFERENCE` accepts a JSON file with independently
recorded container fields, preview levels, a dark Bayer rectangle and
reduced-scale correction measurements for that recording. The field names
are defined in `src/tests/clip.rs` and `container_describes_the_clip`.
Set `CRX_TEST_TABLES` to the independent synthetic lookup tables and
preview vectors generated with neutral body trim.

## Licence

The decoder is available under the [GNU Lesser General Public License, version
2.1](LICENSE.LGPL-2.1.txt). Its entropy coding, quantiser steps, header field
layout, and colour-transform constants follow the open implementation in
[LibRaw](https://www.libraw.org/), `src/decoders/crx.cpp`. Copyright (C)
2018–2019 Alexey Danilchenko. Copyright (C) 2019 Alex Tutubalin, LibRaw LLC.
LibRaw offers that code under LGPL 2.1 or CDDL 1.0.
