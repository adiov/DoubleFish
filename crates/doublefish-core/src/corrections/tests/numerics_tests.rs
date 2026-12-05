//! Not a port of a C# test file: the comparison of `corrections::numerics` with System.Numerics
//! of .NET 10 on x64, bit for bit.
//!
//! Every line of the reference is one call, `operation inputs = outputs`, with each
//! single-precision number as the eight hexadecimal digits of its bits. A small table is part of
//! this file; the full list (3000 rounds of random inputs, 102000 calls) is written by the
//! oracle project (see `stabilization_oracle`) and compared when it is on this machine.

use super::stabilization_oracle;
use crate::corrections::numerics::{Quaternion, Vector3, Vector4};

/// The first three rounds of the oracle's list.
const TABLE: &str = "
    v3dot bf1e096c be20c550 bfd8036c 3e5dbe90 3fd88e42 bff4d96a = 40350c80
    v3length bf1e096c be20c550 bfd8036c = 3fe6e37b
    v3lengthsquared bf1e096c be20c550 bfd8036c = 40503d8b
    v3normalize bf1e096c be20c550 bfd8036c = beaf3990 bdb24193 bf6f81c7
    v3cross bf1e096c be20c550 bfd8036c 3e5dbe90 3fd88e42 bff4d96a = 4049f380 bfc5ee22 bf8155b5
    v3transform bf1e096c be20c550 bfd8036c 3f398bf4 bef1762b 3eb0aa79 3ebadde2 = be9fbf5b 3fe081cb 3e90d7d0
    v3transform beaf3990 bdb24193 bf6f81c7 bd481b6f bdd32e25 bf5a7957 3f023309 = 3ddb9e68 3dfb2df7 bf7c946f
    v3clamp c027f4bc 402387a6 3e8769d8 bf1e096c be20c550 bff4d96a 3e5dbe90 3fd88e42 bfd8036c = bf1e096c 3fd88e42 bfd8036c
    v3distancesquared bf1e096c be20c550 bfd8036c 3e5dbe90 3fd88e42 bff4d96a = 4085422f
    v3add bf1e096c be20c550 bfd8036c 3e5dbe90 3fd88e42 bff4d96a = becd3390 3fc47598 c0666e6b
    v3sub bf1e096c be20c550 bfd8036c 3e5dbe90 3fd88e42 bff4d96a = bf557910 bfeca6ec 3e66aff0
    v3neg bf1e096c be20c550 bfd8036c = 3f1e096c 3e20c550 3fd8036c
    v3mulf bf1e096c be20c550 bfd8036c 3fb9ad35 = bf653f78 be6936bb c01caca0
    fmulv3 3fb9ad35 bf1e096c be20c550 bfd8036c = bf653f78 be6936bb c01caca0
    v3divf bf1e096c be20c550 bfd8036c 3fb9ad35 = bed9e452 bddda94a bf94e9cd
    qmul 3f398bf4 bef1762b 3eb0aa79 3ebadde2 bd481b6f bdd32e25 bf5a7957 3f023309 = 3f49f1d4 3ea5fdc7 be6f5f23 3eef09ff
    qmul 3f4e5d5c be2ca280 bfe93cbc 3fb356b6 bd481b6f bdd32e25 bf5a7957 3f023309 = 3e9853e9 3f0bf7f0 c00daeea bf520b4f
    qnormalize 3f4e5d5c be2ca280 bfe93cbc 3fb356b6 = 3ea909d2 bd8d68cc bf3f0ce3 3f12e696
    qconjugate 3f4e5d5c be2ca280 bfe93cbc 3fb356b6 = bf4e5d5c 3e2ca280 3fe93cbc 3fb356b6
    qdot 3f4e5d5c be2ca280 bfe93cbc 3fb356b6 bd481b6f bdd32e25 bf5a7957 3f023309 = 400fb89d
    qmulf 3f4e5d5c be2ca280 bfe93cbc 3fb356b6 3fb9ad35 = 3f95ad17 be7a6c78 c0292ab2 40021300
    qadd 3f4e5d5c be2ca280 bfe93cbc 3fb356b6 bd481b6f bdd32e25 bf5a7957 3f023309 = 3f41dba5 be8b1cc9 c02b3cb4 3ff4703a
    qaxisangle beaf3990 bdb24193 bf6f81c7 4056da90 = beae356c bdb138ef bf6e1e33 bddc3e17
    qaxisangle beaf3990 bdb24193 bf6f81c7 beb7223a = 3d795d94 3c7dadef 3e2a6c5a 3f7beabb
    qslerp 3f398bf4 bef1762b 3eb0aa79 3ebadde2 bd481b6f bdd32e25 bf5a7957 3f023309 3f1d69e3 = 3edc59f4 be31725a 3f5c9d02 be521bfc
    qslerp 3f398bf4 bef1762b 3eb0aa79 3ebadde2 bd481b6f bdd32e25 bf5a7957 3f023309 3f1d69e3 = 3edc59f4 be31725a 3f5c9d02 be521bfc
    qslerp 3f398bf4 bef1762b 3eb0aa79 3ebadde2 3f398de8 bef17e7b 3eb09b4d 3ebad9b7 3f1d69e3 = 3f398d28 bef17b47 3eb0a124 3ebadb52
    qslerp 3f398bf4 bef1762b 3eb0aa79 3ebadde2 bf398de8 3ef17e7b beb09b4d bebad9b7 3f1d69e3 = 3f398d28 bef17b47 3eb0a124 3ebadb52
    qslerp 00000000 00000000 00000000 3f800000 3f398de8 bef17e7b 3eb09b4d 3ebad9b7 3f1d69e3 = 3f05d22b beae2a1a 3e7ebc63 3f3db528
    qslerp 3f398bf4 bef1762b 3eb0aa79 3ebadde2 bd481b6f bdd32e25 bf5a7957 3f023309 00000000 = 3f398bf3 bef1762a 3eb0aa78 3ebadde1
    qslerp 3f398bf4 bef1762b 3eb0aa79 3ebadde2 bd481b6f bdd32e25 bf5a7957 3f023309 3f800000 = 3d481b6e 3dd32e24 3f5a7956 bf023308
    v4normalize be1dd050 bffeb294 bfcef7aa bfb98230 = bd560a14 bf2cb86e bf0c5a4e befb99ec
    v4mulf be1dd050 bffeb294 bfcef7aa bfb98230 3fb9ad35 = be64eca1 c038bb60 c0161d02 c0068c98
    v4add be1dd050 bffeb294 bfcef7aa bfb98230 bf8d7d9e 3fe00026 3f7b01a4 3f9f0a5a = bfa137a8 be759370 bf22edb0 be53beb0
    v3dot bfa489bc be1bec10 bece2978 3f701754 3fa58bf4 3fbf6102 = c0004a60
    v3length bfa489bc be1bec10 bece2978 = 3fad8505
    v3lengthsquared bfa489bc be1bec10 bece2978 = 3feb3a1c
    v3normalize bfa489bc be1bec10 bece2978 = bf72bfc7 bde609ab be98144b
    v3cross bfa489bc be1bec10 bece2978 3f701754 3fa58bf4 3fbf6102 = 3e9612a8 3fc5abce bfc28604
    v3transform bfa489bc be1bec10 bece2978 bef79f42 beced5be 3e71be58 3f3d5d7a = becaec09 bf9d01a5 bed6d41d
    v3transform bf72bfc7 bde609ab be98144b 3e9fd53b bf217810 bf2bbf1c be6f5730 = 3f46af60 be550004 3f186579
    v3clamp c03b349d c00773c2 3f25ac14 bfa489bc be1bec10 bece2978 3f701754 3fa58bf4 3fbf6102 = bfa489bc be1bec10 3f25ac14
    v3distancesquared bfa489bc be1bec10 bece2978 3f701754 3fa58bf4 3fbf6102 = 412a2716
    v3add bfa489bc be1bec10 bece2978 3f701754 3fa58bf4 3fbf6102 = beb1f848 3f920e72 3f8bd6a4
    v3sub bfa489bc be1bec10 bece2978 3f701754 3fa58bf4 3fbf6102 = c00e4ab3 bfb90976 bff2eb60
    v3neg bfa489bc be1bec10 bece2978 = 3fa489bc 3e1bec10 3ece2978
    v3mulf bfa489bc be1bec10 bece2978 c027a638 = 4057815e 3ecc3877 3f8702e9
    fmulv3 c027a638 bfa489bc be1bec10 bece2978 = 4057815e 3ecc3877 3f8702e9
    v3divf bfa489bc be1bec10 bece2978 c027a638 = 3efb3fc5 3d6e17b7 3e1d6786
    qmul bef79f42 beced5be 3e71be58 3f3d5d7a 3e9fd53b bf217810 bf2bbf1c be6f5730 = 3f438dc2 bf1f76e6 bdf654b6 bdf259b0
    qmul 3f89d9ca bf3c98ec bec5a250 bfb8c8c8 3e9fd53b bf217810 bf2bbf1c be6f5730 = bee73866 3fd7a624 3f1c03a6 bf38f000
    qnormalize 3f89d9ca bf3c98ec bec5a250 bfb8c8c8 = 3f0af92d bebe221a be473e55 bf3a4a03
    qconjugate 3f89d9ca bf3c98ec bec5a250 bfb8c8c8 = bf89d9ca 3f3c98ec 3ec5a250 bfb8c8c8
    qdot 3f89d9ca bf3c98ec bec5a250 bfb8c8c8 3e9fd53b bf217810 bf2bbf1c be6f5730 = 3fb2d931
    qmulf 3f89d9ca bf3c98ec bec5a250 bfb8c8c8 c027a638 = c0348d28 3ff7046d 3f816d35 407205ea
    qadd 3f89d9ca bf3c98ec bec5a250 bfb8c8c8 3e9fd53b bf217810 bf2bbf1c be6f5730 = 3fb1cf19 bfaf087e bf874822 bfd6b3ae
    qaxisangle bf72bfc7 bde609ab be98144b bfbd40d8 = 3f238d51 3d9afcdd 3e4ced33 3f3d2c7e
    qaxisangle bf72bfc7 bde609ab be98144b 3d8812a7 = bd01017e bb748048 bc21a41c 3f7fdbd7
    qslerp bef79f42 beced5be 3e71be58 3f3d5d7a 3e9fd53b bf217810 bf2bbf1c be6f5730 3f4947a6 = bed6a9bd 3ee45b53 3f2af13f 3ed8de3c
    qslerp bef79f42 beced5be 3e71be58 3f3d5d7a 3e9fd53b bf217810 bf2bbf1c be6f5730 3f4947a6 = bed6a9bd 3ee45b53 3f2af13f 3ed8de3c
    qslerp bef79f42 beced5be 3e71be58 3f3d5d7a bef75d67 bece36f4 3e728dce 3f3d8db1 3f4947a6 = bef76b7e bece58e8 3e726178 3f3d8366
    qslerp bef79f42 beced5be 3e71be58 3f3d5d7a 3ef75d67 3ece36f4 be728dce bf3d8db1 3f4947a6 = bef76b7e bece58e8 3e726178 3f3d8366
    qslerp 00000000 00000000 00000000 3f800000 bef75d67 bece36f4 3e728dce 3f3d8db1 3f4947a6 = bec98b83 bea80461 3e45a00c 3f5633b4
    qslerp bef79f42 beced5be 3e71be58 3f3d5d7a 3e9fd53b bf217810 bf2bbf1c be6f5730 00000000 = bef79f41 beced5bd 3e71be57 3f3d5d79
    qslerp bef79f42 beced5be 3e71be58 3f3d5d7a 3e9fd53b bf217810 bf2bbf1c be6f5730 3f800000 = be9fd53a 3f21780f 3f2bbf1b 3e6f572f
    v4normalize bfd578b6 bf0e0770 3dc055c0 3f277220 = bf635f8b be97473d 3d4cdc36 3eb259a7
    v4mulf bfd578b6 bf0e0770 3dc055c0 3f277220 c027a638 = 408bcc5a 3fba0624 be7be9a4 bfdb5057
    v4add bfd578b6 bf0e0770 3dc055c0 3f277220 bfbfbcba 3eec1a10 bf4ec3d4 bfed9200 = c04a9ab8 bdbfd340 bf36b91c bf99d8f0
    v3dot 3f9fc80c 3f2fca44 3f843f78 3d8b4de0 3ff8a508 bf9130e0 = 3e7cc938
    v3length 3f9fc80c 3f2fca44 3f843f78 = 3fe14451
    v3lengthsquared 3f9fc80c 3f2fca44 3f843f78 = 40463928
    v3normalize 3f9fc80c 3f2fca44 3f843f78 = 3f359495 3ec7c5ec 3f164a5e
    v3cross 3f9fc80c 3f2fca44 3f843f78 3d8b4de0 3ff8a508 bf9130e0 = c0324c4d 3fbe3c76 4018338b
    v3transform 3f9fc80c 3f2fca44 3f843f78 be0ed266 3e730588 3f34a2c6 3f272788 = bf325a14 3fc9fc23 3eb2a866
    v3transform 3f359495 3ec7c5ec 3f164a5e 3f0dda54 bf0524bf beef0588 3ee78c8d = bf1fa62e bf3caa33 3e857902
    v3clamp 3fc09048 3f6ee3a8 bfcab6e7 3d8b4de0 3f2fca44 bf9130e0 3f9fc80c 3ff8a508 3f843f78 = 3f9fc80c 3f6ee3a8 bf9130e0
    v3distancesquared 3f9fc80c 3f2fca44 3f843f78 3d8b4de0 3ff8a508 bf9130e0 = 40f56230
    v3add 3f9fc80c 3f2fca44 3f843f78 3d8b4de0 3ff8a508 bf9130e0 = 3fa87cea 40284515 bdcf1680
    v3sub 3f9fc80c 3f2fca44 3f843f78 3d8b4de0 3ff8a508 bf9130e0 = 3f97132e bfa0bfe6 400ab82c
    v3neg 3f9fc80c 3f2fca44 3f843f78 = bf9fc80c bf2fca44 bf843f78
    v3mulf 3f9fc80c 3f2fca44 3f843f78 3ca7eec0 = 3cd1a107 3c66a1c8 3cad817b
    fmulv3 3ca7eec0 3f9fc80c 3f2fca44 3f843f78 = 3cd1a107 3c66a1c8 3cad817b
    v3divf 3f9fc80c 3f2fca44 3f843f78 3ca7eec0 = 427392fc 4205fd33 424999fc
    qmul be0ed266 3e730588 3f34a2c6 3f272788 3f0dda54 bf0524bf beef0588 3ee78c8d = 3f0e0f1d 3dbfb750 bd3701b8 3f534e44
    qmul 3f970d2e bf97d700 bfb21560 bfded524 3f0dda54 bf0524bf beef0588 3ee78c8d = bf19cb60 3e188154 3e68860c c02d4a68
    qnormalize 3f970d2e bf97d700 bfb21560 bfded524 = 3ed8cfd9 bed9f188 beff9cc2 bf1febe7
    qconjugate 3f970d2e bf97d700 bfb21560 bfded524 = bf970d2e 3f97d700 3fb21560 bfded524
    qdot 3f970d2e bf97d700 bfb21560 bfded524 3f0dda54 bf0524bf beef0588 3ee78c8d = 3f910826
    qmulf 3f970d2e bf97d700 bfb21560 bfded524 3ca7eec0 = 3cc62cf1 bcc735ba bce9a40e bd122cdc
    qadd 3f970d2e bf97d700 bfb21560 bfded524 3f0dda54 bf0524bf beef0588 3ee78c8d = 3fddfa58 bfda6960 bfedd6c2 bfa4f201
    qaxisangle 3f359495 3ec7c5ec 3f164a5e c05228a6 = bf351f3d bec744d2 bf15e93e bd916d5a
    qaxisangle 3f359495 3ec7c5ec 3f164a5e bebf2aa0 = be06ced0 bd94507d bddf27d5 3f7b8d4b
    qslerp be0ed266 3e730588 3f34a2c6 3f272788 3f0dda54 bf0524bf beef0588 3ee78c8d 3f412408 = bf071b17 3f07d36d 3f23a610 be353be8
    qslerp be0ed266 3e730588 3f34a2c6 3f272788 3f0dda54 bf0524bf beef0588 3ee78c8d 3f412408 = bf071b17 3f07d36d 3f23a610 be353be8
    qslerp be0ed266 3e730588 3f34a2c6 3f272788 be12f70c 3e70b7db 3f367158 3f2529fb 3f412408 = be11f310 3e714966 3f360054 3f25a79d
    qslerp be0ed266 3e730588 3f34a2c6 3f272788 3e12f70c be70b7db bf367158 bf2529fb 3f412408 = be11f310 3e714966 3f360054 3f25a79d
    qslerp 00000000 00000000 00000000 3f800000 be12f70c 3e70b7db 3f367158 3f2529fb 3f412408 = bdeaa9d0 3e402e4d 3f11a7e4 3f4adbcf
    qslerp be0ed266 3e730588 3f34a2c6 3f272788 3f0dda54 bf0524bf beef0588 3ee78c8d 00000000 = be0ed266 3e730588 3f34a2c6 3f272788
    qslerp be0ed266 3e730588 3f34a2c6 3f272788 3f0dda54 bf0524bf beef0588 3ee78c8d 3f800000 = bf0dda54 3f0524bf 3eef0588 bee78c8d
    v4normalize bf24590c bf53d274 3f949608 3fe56b2a = be8a335b beb21f31 3ef9e499 3f40eb38
    v4mulf bf24590c bf53d274 3f949608 3fe56b2a 3ca7eec0 = bc579eba bc8af3d6 3cc2f0e4 3d167ede
    v4add bf24590c bf53d274 3f949608 3fe56b2a bf7b60dc 3f69a580 bf1e1b2c 3f1e98d0 = bfcfdcf4 3dae9860 3f0b10e4 401a5bc9
";

fn numbers(text: &str) -> Vec<f32> {
    text.split_whitespace()
        .map(|word| f32::from_bits(u32::from_str_radix(word, 16).expect("eight hexadecimal digits")))
        .collect()
}

fn vector3(values: &[f32]) -> Vector3 {
    Vector3::new(values[0], values[1], values[2])
}

fn vector4(values: &[f32]) -> Vector4 {
    Vector4::new(values[0], values[1], values[2], values[3])
}

fn quaternion(values: &[f32]) -> Quaternion {
    Quaternion::new(values[0], values[1], values[2], values[3])
}

fn of_vector3(value: Vector3) -> Vec<f32> {
    vec![value.x, value.y, value.z]
}

fn of_vector4(value: Vector4) -> Vec<f32> {
    vec![value.x, value.y, value.z, value.w]
}

fn of_quaternion(value: Quaternion) -> Vec<f32> {
    vec![value.x, value.y, value.z, value.w]
}

fn evaluate(operation: &str, i: &[f32]) -> Vec<f32> {
    match operation {
        "v3dot" => vec![Vector3::dot(vector3(i), vector3(&i[3..]))],
        "v3length" => vec![vector3(i).length()],
        "v3lengthsquared" => vec![vector3(i).length_squared()],
        "v3normalize" => of_vector3(Vector3::normalize(vector3(i))),
        "v3cross" => of_vector3(Vector3::cross(vector3(i), vector3(&i[3..]))),
        "v3transform" => of_vector3(Vector3::transform(vector3(i), quaternion(&i[3..]))),
        "v3clamp" => of_vector3(Vector3::clamp(vector3(i), vector3(&i[3..]), vector3(&i[6..]))),
        "v3distancesquared" => vec![Vector3::distance_squared(vector3(i), vector3(&i[3..]))],
        "v3add" => of_vector3(vector3(i) + vector3(&i[3..])),
        "v3sub" => of_vector3(vector3(i) - vector3(&i[3..])),
        "v3neg" => of_vector3(-vector3(i)),
        "v3mulf" => of_vector3(vector3(i) * i[3]),
        "fmulv3" => of_vector3(i[0] * vector3(&i[1..])),
        "v3divf" => of_vector3(vector3(i) / i[3]),
        "qmul" => of_quaternion(quaternion(i) * quaternion(&i[4..])),
        "qnormalize" => of_quaternion(Quaternion::normalize(quaternion(i))),
        "qconjugate" => of_quaternion(Quaternion::conjugate(quaternion(i))),
        "qdot" => vec![Quaternion::dot(quaternion(i), quaternion(&i[4..]))],
        "qmulf" => of_quaternion(quaternion(i) * i[4]),
        "qadd" => of_quaternion(quaternion(i) + quaternion(&i[4..])),
        "qaxisangle" => of_quaternion(Quaternion::create_from_axis_angle(vector3(i), i[3])),
        "qslerp" => of_quaternion(Quaternion::slerp(quaternion(i), quaternion(&i[4..]), i[8])),
        "v4normalize" => of_vector4(Vector4::normalize(vector4(i))),
        "v4mulf" => of_vector4(vector4(i) * i[4]),
        "v4add" => of_vector4(vector4(i) + vector4(&i[4..])),
        other => panic!("unknown operation {other}"),
    }
}

/// Compares every line of `text`; returns the number of values compared.
fn compare(text: &str) -> usize {
    let mut values = 0;
    let mut differences = 0;
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let (call, outputs) = line.split_once(" = ").expect("a line of the form `call = outputs`");
        let (operation, inputs) = call.split_once(' ').expect("an operation and its inputs");
        let expected = numbers(outputs);
        let actual = evaluate(operation, &numbers(inputs));
        assert_eq!(expected.len(), actual.len(), "{line}");
        for (expected, actual) in expected.iter().zip(&actual) {
            values += 1;
            if expected.to_bits() != actual.to_bits() {
                differences += 1;
                if differences <= 20 {
                    println!("{line}\n    here {actual:?} ({:08x}), .NET {expected:?}", actual.to_bits());
                }
            }
        }
    }

    assert_eq!(0, differences, "{differences} of {values} values differ from .NET");
    values
}

#[test]
fn matches_system_numerics_on_the_table() {
    assert_eq!(102, TABLE.lines().filter(|line| !line.trim().is_empty()).count());
    compare(TABLE);
}

#[test]
fn matches_system_numerics_on_the_full_oracle_list() {
    let Some(path) = stabilization_oracle::data_file("matches_system_numerics_on_the_full_oracle_list", "numerics.txt")
    else {
        return;
    };
    let values = compare(&std::fs::read_to_string(path).expect("the oracle file can be read"));
    println!("numerics: {values} values compared with .NET, all equal");
}

#[test]
fn constants_are_those_of_system_numerics() {
    assert_eq!(Vector3::new(0.0, 0.0, 0.0), Vector3::ZERO);
    assert_eq!(Vector3::new(1.0, 0.0, 0.0), Vector3::UNIT_X);
    assert_eq!(Vector3::new(0.0, 1.0, 0.0), Vector3::UNIT_Y);
    assert_eq!(Vector3::new(0.0, 0.0, 1.0), Vector3::UNIT_Z);
    assert_eq!(Vector3::new(2.5, 2.5, 2.5), Vector3::splat(2.5));
    assert_eq!(Quaternion::new(0.0, 0.0, 0.0, 1.0), Quaternion::IDENTITY);
    assert_eq!(Vector4::new(0.0, 0.0, 0.0, 0.0), Vector4::ZERO);
}
