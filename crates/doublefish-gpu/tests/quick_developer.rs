//! The kernels of DevelopQuick.cu: the device must give the same words as the scalar transliteration in
//! `reference::develop_quick` (this port's reading of the CUDA source, not the CUDA binary).
//! Without a GPU the tests print a note and pass.

mod common;

use common::{context, differing, Sequence};
use doublefish_gpu::reference::develop_quick as reference;
use doublefish_gpu::{reference as remap, DpxProjector, DpxSample, HqCrop, MapSample, QuickFrameDeveloper, RgbProjector};

struct Recipe {
    balanced_linear: Vec<f32>,
    matrix: [f32; 9],
    transfer: Vec<u16>,
    linear_ceiling: i32,
}

fn recipe(code_count: usize, seed: u64) -> Recipe {
    let mut random = Sequence(seed);
    let mut matrix = [0f32; 9];
    for value in &mut matrix {
        *value = random.float(-1.5, 2.5);
    }
    Recipe {
        // Below black and above every ceiling too.
        balanced_linear: (0..3 * code_count).map(|_| random.float(-600.0, 40000.0)).collect(),
        matrix,
        transfer: random.codes(65536, 65536),
        linear_ceiling: if seed.is_multiple_of(2) { 16383 } else { 65535 },
    }
}

/// Mosaics and pictures: a picture with margins, one that touches every coded edge (the stencils reflect),
/// odd sizes, and the smallest mosaic rows the reflection allows.
fn shapes() -> [(usize, usize, HqCrop); 4] {
    [
        (64, 48, HqCrop { x: 8, y: 6, width: 40, height: 30 }),
        (61, 37, HqCrop { x: 0, y: 0, width: 61, height: 37 }),
        (322, 131, HqCrop { x: 3, y: 1, width: 319, height: 129 }),
        (7, 3, HqCrop { x: 1, y: 0, width: 5, height: 3 }),
    ]
}

#[test]
fn prepare_and_develop_equal_the_reference() {
    let Some(context) = context() else { return };
    for (case, (width, height, crop)) in shapes().into_iter().enumerate() {
        for red_site in 0..4u32 {
            let code_count = [4096, 16384, 16384, 1024][case];
            let seed = 500 + 4 * case as u64 + red_site as u64;
            let recipe = recipe(code_count, seed);
            let mut random = Sequence(seed + 100);
            // Codes above the maximum too: the kernel clamps them.
            let mosaic = random.codes(width * height, if red_site == 3 { 65536 } else { code_count as u64 });

            let mut developer = QuickFrameDeveloper::new(&context, width, height, crop, red_site, code_count).unwrap();
            developer.set_recipe(&recipe.transfer, &recipe.matrix, recipe.linear_ceiling).unwrap();
            developer.set_balanced_linear(&recipe.balanced_linear).unwrap();
            let image = developer.image();

            let mut expected_vertical = vec![[0u16; 4]; (crop.width + 10) * crop.height];
            reference::prepare_quick(&mosaic, &mut expected_vertical, &image);
            let mut expected = vec![0u16; 3 * crop.width * crop.height];
            reference::develop_quick(
                &expected_vertical,
                &recipe.balanced_linear,
                &recipe.matrix,
                &recipe.transfer,
                &mut expected,
                &image,
                recipe.linear_ceiling,
            );

            let mut actual = vec![0u16; expected.len()];
            developer.develop(&mosaic, &mut actual).unwrap();
            let mut actual_vertical = vec![[0u16; 4]; expected_vertical.len()];
            developer.read_vertical(&mut actual_vertical).unwrap();
            let what = format!("{width} x {height}, red site {red_site}");
            assert_eq!(differing("vertical", &expected_vertical, &actual_vertical), 0, "{what}");
            assert_eq!(differing("rgb", &expected, &actual), 0, "{what}");
        }
    }
}

#[test]
fn the_resident_picture_matches_the_rgb24_rgb16_and_dpx_projectors() {
    let Some(context) = context() else { return };
    let (width, height, crop) = shapes()[0];
    let recipe = recipe(4096, 600);
    let mut random = Sequence(601);
    let mosaic = random.codes(width * height, 4096);
    let mut developer = QuickFrameDeveloper::new(&context, width, height, crop, 0, 4096).unwrap();
    developer.set_recipe(&recipe.transfer, &recipe.matrix, recipe.linear_ceiling).unwrap();
    developer.set_balanced_linear(&recipe.balanced_linear).unwrap();
    let mut picture = vec![0u16; 3 * crop.width * crop.height];
    developer.develop(&mosaic, &mut picture).unwrap();

    let map: Vec<MapSample> = (0..1001)
        .map(|_| MapSample {
            column: random.below(crop.width as u64 + 12) as i16 - 6,
            row: random.below(crop.height as u64 + 12) as i16 - 6,
            phase_x: random.below(4) as u8,
            phase_y: random.below(4) as u8,
            opacity: if random.below(4) == 0 { random.below(65536) as u16 } else { 65535 },
        })
        .collect();
    // Four phases of a plain cubic.
    let weights: Vec<f32> = (0..4)
        .flat_map(|phase| {
            let t = phase as f32 / 4.0;
            [-0.5 * t * (1.0 - t) * (1.0 - t), 1.0 - 2.5 * t * t + 1.5 * t * t * t, 0.5 * t + 2.0 * t * t - 1.5 * t * t * t, -0.5 * t * t * (1.0 - t)]
        })
        .collect();
    let mut projector =
        RgbProjector::new(&context, crop.width, crop.height, picture.len(), &map, &weights, &[0i64; 12]).unwrap();
    let expected = remap::project_packed_rgb24(&picture, &map, &weights, crop.width, crop.height);
    let mut actual = vec![0u8; expected.len()];
    projector.project_resident_rgb24(developer.developed_frame(), &mut actual).unwrap();
    assert_eq!(differing("rgb24", &expected, &actual), 0);

    // The resident buffer holds packed R,G,B. Planar inputs to both scalar references are G,B,R.
    let planar: Vec<u16> = [1, 2, 0].into_iter()
        .flat_map(|channel| picture.chunks_exact(3).map(move |rgb| rgb[channel]))
        .collect();
    let mut words = vec![0u16; 3 * map.len()];
    projector.project_resident(developer.developed_frame(), &mut words).unwrap();
    let expected = remap::project(&planar, &map, &weights, crop.width, crop.height);
    assert_eq!(differing("rgb16", &expected, &words), 0);

    let positions: Vec<_> = map.iter().map(|position| DpxSample {
        x: f32::from(position.column) + f32::from(position.phase_x) / 4.0 + 0.5,
        y: f32::from(position.row) + f32::from(position.phase_y) / 4.0 + 0.5,
        opacity: f32::from(position.opacity) / 65535.0,
    }).collect();
    let mut dpx = DpxProjector::new(&context, crop.width, crop.height, &positions).unwrap();
    dpx.project_resident(developer.developed_frame(), &mut words).unwrap();
    let expected = remap::project_dpx_rgb16(&planar, &positions, crop.width, crop.height);
    assert_eq!(differing("dpx", &expected, &words), 0);
}
