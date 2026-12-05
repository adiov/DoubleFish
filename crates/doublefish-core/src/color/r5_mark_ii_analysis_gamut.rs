//! Port of src/DoubleFish.Core/Color/R5MarkIIAnalysisGamut.cs.
//!
//! Generates the BT.709 Log 2 analysis gamut for R5 Mark II Accuracy.

use std::sync::LazyLock;

use super::log_curves::{self, LogCurve};
use super::matrix3x3::{Matrix3x3, Vector3};
use super::numeric::to_u16;
use super::raw_output_transform::RawOutputTransform;
use super::rgb_color_space::RgbColorSpace;
use crate::api::{RawColorSpace, RawGamma};
use crate::support::{cmath, dotnet_math};

const REFLECTANCE_SCALE: f64 = 0.9;

static CINEMA_TO_BT709: LazyLock<Matrix3x3> =
    LazyLock::new(|| RgbColorSpace::create_conversion_matrix(&RgbColorSpace::CINEMA_GAMUT, &RgbColorSpace::BT709));
static BT709_TO_XYZ: LazyLock<Matrix3x3> = LazyLock::new(|| RgbColorSpace::BT709.create_rgb_to_xyz_matrix());
static STANDARD_GAMUT: LazyLock<RawOutputTransform> =
    LazyLock::new(|| match RawOutputTransform::new(RawColorSpace::Bt709, RawGamma::CanonLog2) {
        Ok(transform) => transform,
        // BT.709 with Canon Log 2 is a valid output.
        Err(error) => panic!("{error}"),
    });

// Fitted luminance and chroma responses on a synthetic colour grid.
// Terms are ordered by total degree, then by increasing feature index.
/// (luminance, chroma) per term.
const COEFFICIENTS: [(f64, f64); 84] = [
    (0.12583145961387662, -0.17824794928981302),
    (-0.19714488373270966, 0.3223252471526595),
    (0.07534608246958127, 0.33846791788149155),
    (0.1350091257113416, -0.024874619222885627),
    (0.19915573374618772, -0.43454062455755293),
    (0.003082159488764683, -0.41368293459960764),
    (-0.01338389000442404, -0.5192983103566619),
    (0.16219772729484355, 0.45269422452653835),
    (-0.16790530636957632, -0.6514615159062395),
    (0.07462943939361256, 0.21159896951098506),
    (-0.23113909128327537, -0.7125294585049122),
    (-0.17538466422983376, -0.47002317636737373),
    (0.14563261924405174, 0.10897608563196945),
    (-0.2459274138132744, -0.21995693934924085),
    (0.5301107620367472, 1.223707681312731),
    (-0.238393629223135, 0.2932009100242927),
    (0.2081834488466398, 0.3387666055352334),
    (0.4908694469331804, 0.17987482364797133),
    (-0.34230945909958693, 0.004116630813186183),
    (0.13554703237719246, 0.19572787977443262),
    (0.21603228024201915, 0.2744407897536471),
    (0.11094251984687119, 0.01107312997893172),
    (0.03382300014434631, 0.4393769497073284),
    (0.09161964991070544, -0.2321958386918202),
    (-0.08189006448040649, -0.5058057526499096),
    (0.07788391651524959, -0.26361793235544756),
    (0.09643116959268758, -0.42799454872290443),
    (0.329669179762023, 0.16862012227535964),
    (-0.06658039586192041, -0.32630263813846716),
    (-0.11058318984253648, -0.058913350245873415),
    (0.07749830532029331, -0.09745426002272252),
    (0.1304787995135127, 0.14034526415382112),
    (0.15106923527003133, 0.3791087679863341),
    (-0.07979465448683634, -0.07387695740458233),
    (0.3393889277571368, -0.0389491789146082),
    (-0.09118169099854204, -0.3714842920958237),
    (-0.021973792052967938, 0.018321453495880227),
    (-0.3624956743350591, -0.6379469607991558),
    (-0.061166484710279606, -0.06447323227200777),
    (-0.05678797265694599, -0.07495075234886903),
    (-0.03244153731719141, -0.03242924232944647),
    (-0.25231238730917904, -0.24234279648353835),
    (0.4053708044505859, 0.3303527404273478),
    (0.1762295972502804, 0.08048343691359557),
    (0.295433107335489, 0.22612774814102052),
    (0.11342151358728705, 0.032736571992885585),
    (0.15307955523029249, 0.14284540665413298),
    (-0.27514741857137176, -0.5533015543097943),
    (-0.15235519214309504, -0.06434130049863712),
    (-0.18194873999711883, -0.09838693049344333),
    (0.31859327644150576, 0.05802668527625618),
    (0.10220654894166331, -0.01288250328743178),
    (-0.05660783052702244, -0.057500072017492694),
    (-0.33839269422830726, 0.17599354719137994),
    (-0.376712293839582, 0.039928200956344584),
    (0.3120437336341377, 0.9497010478906048),
    (0.1855293476129685, 0.9907368564842984),
    (0.0867639562211727, -0.2064425203025056),
    (0.4279378780884309, -0.765817064221021),
    (0.09392760601184665, 0.13449169157207322),
    (0.001904484132705842, -0.14364301731962875),
    (0.2616406516188383, 0.2319157145020325),
    (-0.15042738182857793, 0.6650682381902113),
    (-0.07657223091751213, 0.045265281195243444),
    (0.15765187692977817, 0.08976460561796677),
    (0.10531835567455793, 0.4154044927792458),
    (0.018821761668042024, 0.35426842164907124),
    (-0.23821760642308026, -0.27159881137697667),
    (-0.3675004578525631, -1.0393637278858876),
    (-0.025432005253368924, -0.5588388408807083),
    (0.48839683687058727, 0.3138668234687746),
    (0.07210920067631818, 0.148293443653194),
    (0.08622296128470189, -0.11981366900391398),
    (0.06502688026594233, 0.1583593805909156),
    (0.005140191324056867, 0.06872698646423873),
    (-0.05277602761163286, 0.0202280244684634),
    (-0.03011936636194083, -0.527797256723164),
    (-0.07384287340664555, -0.2704679202329801),
    (0.12714991403314438, 0.0848374799089992),
    (0.26831317705561997, -0.1432043673419518),
    (-0.013936526618584275, -0.2410220962739541),
    (0.04582131546136029, 0.40224003923680496),
    (0.33417362860778926, 0.1338557920522189),
    (-0.24540478322243967, -0.073681595408956),
];

/// Encodes a Cinema Gamut scene colour as (red, green, blue) Canon Log 2 codes of the analysis gamut.
pub(crate) fn encode(source: Vector3) -> (u16, u16, u16) {
    let linear = CINEMA_TO_BT709.transform(source);
    let luminance = luminance(linear);
    let scale = dotnet_math::max(
        0.0005,
        dotnet_math::max(source.x.abs(), dotnet_math::max(source.y.abs(), source.z.abs())),
    );
    let normalized = Vector3::new(source.x / scale, source.y / scale, source.z / scale);
    let saturation = maximum(normalized) - minimum(normalized);
    let minimum = dotnet_math::min(linear.x / scale, dotnet_math::min(linear.y / scale, linear.z / scale));

    let peak = decode(pack(peak_compression(linear, luminance)));
    let fitted = decode(pack(fit_chroma(source, linear, luminance, scale, normalized, saturation, minimum)));
    let blend = 0.25 + 0.5 * smooth_step((saturation - 0.50) / 0.45);
    pack(Vector3::new(
        peak.x * (1.0 - blend) + fitted.x * blend,
        peak.y * (1.0 - blend) + fitted.y * blend,
        peak.z * (1.0 - blend) + fitted.z * blend,
    ))
}

fn fit_chroma(
    source: Vector3,
    linear: Vector3,
    luminance_value: f64,
    scale: f64,
    normalized: Vector3,
    saturation: f64,
    minimum: f64,
) -> Vector3 {
    // Keep diffuse and in-gamut values on the linear transform.
    let weight = smooth_step((0.04 - minimum) / 0.25) * smooth_step(saturation / 0.24);
    if weight == 0.0 {
        return linear;
    }

    let features = [
        normalized.x,
        normalized.y,
        normalized.z,
        saturation - 1.0,
        minimum,
        dotnet_math::clamp(cmath::log2(scale / 0.12) / 7.0, -1.0, 1.0),
    ];
    let (luma_shift, chroma_shift) = evaluate(&features);

    let hue = Vector3::new(linear.x - luminance_value, linear.y - luminance_value, linear.z - luminance_value);
    let squared_chroma = dotnet_math::max(1e-12, hue.x * hue.x + hue.y * hue.y + hue.z * hue.z);
    let standard = decode(STANDARD_GAMUT.encode(source));
    let standard_luminance = luminance(standard);
    let standard_chroma = ((standard.x - standard_luminance) * hue.x
        + (standard.y - standard_luminance) * hue.y
        + (standard.z - standard_luminance) * hue.z)
        / squared_chroma;

    let fitted_luminance = (standard_luminance / scale + luma_shift * weight) * scale;
    let fitted_chroma = dotnet_math::clamp(standard_chroma + chroma_shift * weight, 0.0, 1.4);
    Vector3::new(
        fitted_luminance + fitted_chroma * hue.x,
        fitted_luminance + fitted_chroma * hue.y,
        fitted_luminance + fitted_chroma * hue.z,
    )
}

fn peak_compression(linear: Vector3, luminance: f64) -> Vector3 {
    const KNEE: f64 = 0.90;
    let anchor = luminance + (maximum(linear) - luminance) * 0.25;
    if anchor <= 0.0 {
        return linear;
    }

    let distance = (anchor - minimum(linear)) / anchor;
    if distance <= KNEE {
        return linear;
    }

    let limit = 1.0 - (1.0 - KNEE) / (1.0 + (distance - KNEE) / (1.0 - KNEE));
    let amount = limit / distance;
    Vector3::new(
        anchor + (linear.x - anchor) * amount,
        anchor + (linear.y - anchor) * amount,
        anchor + (linear.z - anchor) * amount,
    )
}

/// The (luminance, chroma) polynomial of the features: constant, linear, quadratic and cubic terms.
fn evaluate(features: &[f64]) -> (f64, f64) {
    let mut sum = COEFFICIENTS[0];
    let mut index = 1;
    let mut add = |term: f64| {
        let coefficient = COEFFICIENTS[index];
        index += 1;
        sum.0 += term * coefficient.0;
        sum.1 += term * coefficient.1;
    };
    for feature in features {
        add(*feature);
    }
    for i in 0..features.len() {
        for j in i..features.len() {
            add(features[i] * features[j]);
        }
    }
    for i in 0..features.len() {
        for j in i..features.len() {
            for k in j..features.len() {
                add(features[i] * features[j] * features[k]);
            }
        }
    }
    sum
}

fn luminance(rgb: Vector3) -> f64 {
    BT709_TO_XYZ.m21 * rgb.x + BT709_TO_XYZ.m22 * rgb.y + BT709_TO_XYZ.m23 * rgb.z
}

fn minimum(rgb: Vector3) -> f64 {
    dotnet_math::min(rgb.x, dotnet_math::min(rgb.y, rgb.z))
}

fn maximum(rgb: Vector3) -> f64 {
    dotnet_math::max(rgb.x, dotnet_math::max(rgb.y, rgb.z))
}

fn smooth_step(value: f64) -> f64 {
    let value = dotnet_math::clamp(value, 0.0, 1.0);
    value * value * (3.0 - 2.0 * value)
}

fn pack(rgb: Vector3) -> (u16, u16, u16) {
    (pack_channel(rgb.x), pack_channel(rgb.y), pack_channel(rgb.z))
}

fn pack_channel(scene: f64) -> u16 {
    to_u16(dotnet_math::clamp(
        log_curves::encode(LogCurve::CanonLog2, scene * REFLECTANCE_SCALE) * f64::from(u16::MAX) + 0.5,
        0.0,
        f64::from(u16::MAX),
    ))
}

fn decode(rgb: (u16, u16, u16)) -> Vector3 {
    Vector3::new(decode_channel(rgb.0), decode_channel(rgb.1), decode_channel(rgb.2))
}

fn decode_channel(code: u16) -> f64 {
    log_curves::decode(LogCurve::CanonLog2, f64::from(code) / f64::from(u16::MAX)) / REFLECTANCE_SCALE
}

#[cfg(test)]
mod oracle_tests {
    use super::super::raw_output_transform::oracle_support::{compare_codes, oracle_folder, read_points};
    use super::*;

    /// Every word of `R5MarkIIAnalysisGamut.Encode` on the reference scene values.
    #[test]
    fn encode_matches_the_csharp_oracle() {
        let Some(folder) = oracle_folder() else {
            return;
        };
        let points = read_points(&folder, "points-log.bin");
        let mismatches = compare_codes(&folder, "r5-mark-ii-analysis.bin", &points, &encode);
        assert_eq!(0, mismatches);
    }
}
