//! Port of src/DoubleFish.Core/Color/R5CBt709Shadows.cs.
//!
//! Generates the full-quality R5 C BT.709 shadow gamut response.

use super::matrix3x3::Vector3;
use crate::support::cmath;
use crate::support::dotnet_math::{clamp, max};

// Separate linear gamut boundaries for red, green and blue shadows.
// Below-black Cinema Gamut channels have already been floored before the matrix.
#[rustfmt::skip]
const INTERIOR: [Vector3; 3] = [
    Vector3::new(1.0, -0.12143173749489555, -0.0037556207472648146),
    Vector3::new(-0.020582291809088233, 1.0, -0.045812197897648003),
    Vector3::new(-0.045514157606321472, -0.054516958011967473, 1.0),
];

// Three cubic responses fitted from independent signed Bayer sweeps.
// Terms are in order of total degree, with hue, depth and exposure in that order.
#[rustfmt::skip]
const RED: [Vector3; 20] = [
    Vector3::new(0.10938064690889193, -0.069147481312716086, -0.080082702177801973),
    Vector3::new(0.019716122486742975, 0.21867620742381916, 0.32172748619905794),
    Vector3::new(-0.48529472177049016, 0.75783467015601225, 0.45181178706421932),
    Vector3::new(-0.051754351199423641, 0.0070749131895540092, -0.004684211459306027),
    Vector3::new(-0.063784975563339744, 0.099917931650800512, 0.079319519359857191),
    Vector3::new(-0.0049623950056276959, -0.2619385542686094, -1.3317793307965757),
    Vector3::new(-0.035553789451359251, 0.12684359212524893, 0.032044740774354936),
    Vector3::new(-0.25708210835583517, -0.20706698533116633, -2.3343990962735908),
    Vector3::new(0.079165063610162831, 0.57878376946018584, 0.23388139442983621),
    Vector3::new(0.070270688459503142, 0.068948996777736055, 0.051903689577558317),
    Vector3::new(0.023557426736776462, -0.3851609413776873, -0.28515379912939715),
    Vector3::new(0.28320566247180057, -0.97467330153429033, 0.65096603321020807),
    Vector3::new(-0.010356859122783354, -0.03070555592709814, -0.11979658783598385),
    Vector3::new(-0.28887241950531406, -0.12767757758181095, 0.5912251541218011),
    Vector3::new(-0.016492438277113095, -0.17391198233874899, -0.0083744138381243189),
    Vector3::new(0.042523828815873903, -0.0158703553564951, 0.039932800640929252),
    Vector3::new(1.8912649752013091, -2.5762802471629214, 3.9131712033283588),
    Vector3::new(0.19960112068020319, -1.4975006412892908, -0.65731371116702941),
    Vector3::new(-0.16248388484890572, -0.24197551943769252, -0.17849714715119211),
    Vector3::new(-0.0076019520586633063, -0.0044336135275544874, -0.0016761863460244702),
];

#[rustfmt::skip]
const GREEN: [Vector3; 20] = [
    Vector3::new(-0.081033427867266944, 0.049136662651802498, -0.11750848979257589),
    Vector3::new(-0.096041694060219687, 0.0017274725362284029, 0.22353491755278193),
    Vector3::new(1.0452811941135052, -0.42918504155779602, 1.0362102493622303),
    Vector3::new(0.067653871976207799, -0.029641129724310471, 0.062555534794516476),
    Vector3::new(0.0045686759237332517, -0.010662854680465263, 0.041854917762706119),
    Vector3::new(1.2460751263628926, -0.084411390265441311, -3.300847456182904),
    Vector3::new(0.096870497767523073, -0.014778194989676153, -0.073464260819885913),
    Vector3::new(4.7293482036357259, 0.094868707182493198, 4.6140063295618106),
    Vector3::new(-0.41383405893722824, 0.25773609760462368, -0.37334169082219548),
    Vector3::new(-0.059585105421751522, 0.028302343024868618, -0.037071185679414476),
    Vector3::new(0.028828097797751456, -0.0015690236236874098, -0.13791931494969067),
    Vector3::new(0.035299689623536613, -0.043970612436055038, 1.3256391238362468),
    Vector3::new(-0.0010899217753311409, 0.013568726664298047, -0.017328428713569443),
    Vector3::new(-3.9096483193430456, 0.77649346026153165, 2.8166752729259255),
    Vector3::new(-0.54144039380473274, 0.041719174408094299, 0.52135812567125661),
    Vector3::new(-0.073883224570255229, 0.0077363502077834358, 0.060928951293140389),
    Vector3::new(-4.7358336920716271, 3.6530986784380151, -5.2520711343935895),
    Vector3::new(0.46411716571233014, -0.35368531609908366, -0.46202599291447832),
    Vector3::new(0.24598595285482366, -0.1338812377632094, 0.058205226081271252),
    Vector3::new(0.0097119177205565645, -0.018490939354243473, -0.0035161465423324042),
];

#[rustfmt::skip]
const BLUE: [Vector3; 20] = [
    Vector3::new(0.0012117994864750132, 0.0042825036276458884, 0.044670856573601508),
    Vector3::new(-0.048126216584165174, -0.010928902227007068, -0.024913079703352197),
    Vector3::new(0.063326003130024705, 0.28575070547509251, -0.44362293591274549),
    Vector3::new(-0.014991882742420868, 0.010626842551140268, -0.011739042268157638),
    Vector3::new(0.00070190217696601282, 0.0083444406703321265, 0.0045160956448707735),
    Vector3::new(0.21097983145989649, -0.24834490358783484, 0.084879281577554658),
    Vector3::new(0.058640287445341048, -0.024554920488659898, 0.0062415231813215668),
    Vector3::new(-3.1119758627211311, -2.9373437716525372, 0.13724140849950209),
    Vector3::new(0.16208544531521699, 0.36468615090664985, -0.30789543887505078),
    Vector3::new(0.013576582662966841, 0.01387594897430322, 0.045900406470571226),
    Vector3::new(-0.050003984647192044, 0.043089412533338541, 0.0030533055319625704),
    Vector3::new(-0.020516881247675606, -0.38880059298470349, 0.17200678995059973),
    Vector3::new(0.042563458601572374, -0.026831118005533821, -0.030659260184039704),
    Vector3::new(-1.9861538804437988, 2.2947706173870732, 0.27834525521030251),
    Vector3::new(-0.03418966799504327, -0.08924546129185694, 0.083970465479678069),
    Vector3::new(-0.093665539095332345, 0.021187840538985446, 0.010965017634569715),
    Vector3::new(2.6939156297197404, -0.63712005175260666, 3.4550149597046906),
    Vector3::new(-0.50322345533016355, -1.571566533436171, 1.4836927178797132),
    Vector3::new(-0.17601634372520941, -0.10686507079227754, 0.19326593480951626),
    Vector3::new(-0.0078182918628775452, 0.0039682857943585123, -0.057444061094188752),
];

// Blue shadows use a separate response around the pure-blue axis, measured on signed Bayer tiles.
#[rustfmt::skip]
const BLUE_SHADOW: [Vector3; 20] = [
    Vector3::new(-0.0046278398189716222, 0.050244686468859504, 0.0057300588938749989),
    Vector3::new(0.31472758798401584, -0.047088190404088855, 0.43111299905210126),
    Vector3::new(0.012144245599667931, 0.4014424467576535, 0.58108709187659346),
    Vector3::new(0.016956562776700893, 0.0052009438601518538, -0.11290451637601082),
    Vector3::new(0.39897702141941332, 0.085841415137278318, -0.2171810760515156),
    Vector3::new(-0.07238076127238012, 0.087062685852139332, -1.0120562715959229),
    Vector3::new(0.025768938631933202, -0.048084641725374112, 0.13930190235341533),
    Vector3::new(0.28746024732014969, 0.36207802448851684, -0.54191414872633015),
    Vector3::new(0.010318173866770629, -0.000171476312793951, 0.11965021076963474),
    Vector3::new(0.015377408555598687, 0.0072698720747160035, -0.087428561644102662),
    Vector3::new(-0.83939983636530702, -0.049313123612681961, -0.81689320660377118),
    Vector3::new(-1.3924221052491905, -0.11245872572892392, -3.5861266036169961),
    Vector3::new(-0.02827407065834818, 0.02379163733765971, 0.27754514686968285),
    Vector3::new(-0.37521896442630159, 0.32430937844769936, -3.1980019084708489),
    Vector3::new(-0.05155270852581962, -0.04370703351153344, 1.5250731008861487),
    Vector3::new(-0.0066380078927653092, 0.012981282971022417, 0.057145487527586067),
    Vector3::new(-0.27247758011757467, -0.80041342689901396, -1.1901885192509758),
    Vector3::new(-0.058997217087653223, -0.069134635659707983, 1.1625808619721516),
    Vector3::new(0.0095843597644723715, 0.017587995404078915, -0.086485620450745579),
    Vector3::new(0.0011107192372497208, 0.0016030604259378682, 0.0042049409081882016),
];

pub(crate) fn refine(scene: Vector3, linear: Vector3, mapped: Vector3, luma: f64, minimum: f64) -> Vector3 {
    let peak = max(linear.x, max(linear.y, linear.z));
    if peak == linear.z && minimum < 0.0 {
        return refine_blue_shadow(linear, mapped, luma, peak, minimum);
    }

    if luma <= 0.0 || peak <= 0.0 || peak >= 0.41 {
        return mapped;
    }

    if peak < 0.40
        && scene.x >= 0.0
        && scene.y >= 0.0
        && scene.z >= 0.0
        && dot(linear, INTERIOR[0]) > 0.0
        && dot(linear, INTERIOR[1]) > 0.0
        && dot(linear, INTERIOR[2]) > 0.0
    {
        return linear;
    }

    // The fitted correction covers red- and green-dominant colours outside the display gamut.
    if minimum >= 0.0 {
        return mapped;
    }

    let weight = smooth(luma / 0.002) * smooth((0.13 - luma) / 0.045) * smooth((0.41 - peak) / 0.16);
    if weight == 0.0 {
        return mapped;
    }

    let span = max(0.0002, peak - minimum);
    let depth = clamp(-minimum / span, -0.4, 0.67);
    let exposure = clamp(cmath::log2(max(0.001, peak) / 0.055), -6.5, 3.8) / 3.0;
    let hue;
    let response: &[Vector3];
    if minimum == linear.x {
        hue = (linear.y - linear.z) / span;
        response = &RED;
    } else if minimum == linear.y {
        hue = (linear.x - linear.z) / span;
        response = &GREEN;
    } else {
        hue = (linear.x - linear.y) / span;
        response = &BLUE;
    }

    let scale = max(0.0004, max(peak, -minimum));
    let chroma = clamp(luma / max(0.001, luma - minimum), 0.0, 1.0);
    let delta = evaluate(response, hue, depth, exposure);

    let adjust = |original: f64, existing: f64, correction: f64| -> f64 {
        let compressed = max(0.0, luma + (original - luma) * chroma);
        let fitted = compressed + scale * clamp(correction, -1.0, 0.9);
        existing + (fitted - existing) * weight
    };

    Vector3::new(
        adjust(linear.x, mapped.x, delta.x),
        adjust(linear.y, mapped.y, delta.y),
        adjust(linear.z, mapped.z, delta.z),
    )
}

fn refine_blue_shadow(linear: Vector3, mapped: Vector3, luma: f64, peak: f64, minimum: f64) -> Vector3 {
    if peak <= 0.0002 || peak >= 0.33 || luma >= 0.06 {
        return mapped;
    }

    let scale = max(0.0003, peak);
    let weight = smooth((0.06 - luma) / 0.036) * smooth((0.33 - scale) / 0.15) * smooth((scale - 0.0002) / 0.003);
    let relative_red = linear.x / scale;
    let relative_green = linear.y / scale;
    let exposure = clamp(cmath::log2(scale / 0.04), -6.5, 4.0) / 3.0;
    let delta = evaluate(
        &BLUE_SHADOW,
        clamp(relative_red, -0.9, 1.0),
        clamp(relative_green, -0.9, 1.0),
        exposure,
    );
    let chroma = clamp(max(luma, 0.0) / max(0.001, luma - minimum), 0.0, 1.0);
    let axis_weight = clamp(1.0 - max(0.0, relative_red) - max(0.0, relative_green), 0.0, 1.0);
    let red_response = peak * (0.053 - 0.035 * clamp((peak - 0.017) / 0.16, 0.0, 1.0));
    let green_response = peak * (0.019 - 0.011 * clamp((peak - 0.026) / 0.14, 0.0, 1.0));
    let blue_response = peak * (0.48 + 0.16 * clamp((peak - 0.005) / 0.16, 0.0, 1.0));

    let adjust = |original: f64, existing: f64, axis_response: f64, correction: f64| -> f64 {
        let compressed = max(0.0, luma + (original - luma) * chroma);
        let anchor = compressed + (axis_response - compressed) * axis_weight;
        let fitted = anchor + max(0.001, scale) * clamp(correction, -0.7, 0.9);
        existing + (fitted - existing) * weight
    };

    Vector3::new(
        adjust(linear.x, mapped.x, red_response, delta.x),
        adjust(linear.y, mapped.y, green_response, delta.y),
        adjust(linear.z, mapped.z, blue_response, delta.z),
    )
}

fn evaluate(response: &[Vector3], hue: f64, depth: f64, exposure: f64) -> Vector3 {
    let terms: [f64; 20] = [
        1.0,
        hue,
        depth,
        exposure,
        hue * hue,
        hue * depth,
        hue * exposure,
        depth * depth,
        depth * exposure,
        exposure * exposure,
        hue * hue * hue,
        hue * hue * depth,
        hue * hue * exposure,
        hue * depth * depth,
        hue * depth * exposure,
        hue * exposure * exposure,
        depth * depth * depth,
        depth * depth * exposure,
        depth * exposure * exposure,
        exposure * exposure * exposure,
    ];
    let mut r = 0.0;
    let mut g = 0.0;
    let mut b = 0.0;
    for i in 0..terms.len() {
        r += terms[i] * response[i].x;
        g += terms[i] * response[i].y;
        b += terms[i] * response[i].z;
    }

    Vector3::new(r, g, b)
}

fn dot(a: Vector3, b: Vector3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn smooth(weight: f64) -> f64 {
    let x = clamp(weight, 0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Comparisons with the C# through the oracle (see `r5c_output_color::oracle_tests`).
#[cfg(test)]
mod oracle_tests {
    use super::super::r5c_output_color::oracle_tests::{read_cases, same_vector, Tally};
    use super::*;

    #[test]
    fn refine_matches_the_oracle() {
        let Some(cases) = read_cases("bt709_shadows_refine") else {
            return;
        };
        let mut tally = Tally::new("r5c_bt709_shadows::refine");
        for mut case in cases {
            let (scene, linear, mapped, luma, minimum, expected) =
                (case.v(), case.v(), case.v(), case.f(), case.f(), case.v());
            case.finish();
            let actual = refine(scene, linear, mapped, luma, minimum);
            tally.add(same_vector(expected, actual), || {
                format!("{linear:?}: {expected:?} against {actual:?}")
            });
        }
        tally.finish();
    }
}
