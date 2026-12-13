use qristal_codec::{
    decode_soft_grid_with_context, encode_bytes, tables, EcLevel, EncodeOptions,
    ModuleOpticalContext, SoftGrid, Version,
};
use qristal_hal::VerificationLedger;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn index(&mut self, n: usize) -> usize {
        ((self.next() >> 11) % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn gaussian(&mut self) -> f64 {
        (-2.0 * self.unit().ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

fn noisy_frame(
    rng: &mut Rng,
    ec_level: EcLevel,
    sigma: f64,
    glints: usize,
) -> (Vec<u8>, Option<Vec<u8>>) {
    noisy_version(rng, 1, ec_level, sigma, glints)
}

fn noisy_version(
    rng: &mut Rng,
    version: u8,
    ec_level: EcLevel,
    sigma: f64,
    glints: usize,
) -> (Vec<u8>, Option<Vec<u8>>) {
    let len = 4 + rng.index(6);
    let original: Vec<_> = (0..len).map(|_| b'a' + rng.index(26) as u8).collect();
    let version = Version::new(version).unwrap();
    let enc = encode_bytes(
        &original,
        EncodeOptions {
            version: Some(version),
            ec_level,
            mask: None,
            emit_utf8_eci: false,
        },
    )
    .unwrap();
    let n = enc.size;
    let mut llr: Vec<f32> = enc
        .modules
        .iter()
        .map(|&b| if b == 1 { -8. } else { 8. })
        .collect();
    for (i, value) in llr.iter_mut().enumerate() {
        if !tables::is_function_module(version, i / n, i % n) {
            *value = (f64::from(*value) + 8. * sigma * rng.gaussian()) as f32;
        }
    }
    let data = tables::zigzag_data_coords(version);
    for _ in 0..glints {
        let (r, c) = data[rng.index(data.len())];
        let v = &mut llr[usize::from(r) * n + usize::from(c)];
        *v = -v.signum() * (1. + 2. * rng.unit() as f32);
    }
    let grid = SoftGrid::new(n, llr).unwrap();
    let ledger = VerificationLedger::default();
    let decoded = decode_soft_grid_with_context(
        &ModuleOpticalContext::with_ledger(&grid, Some(&ledger)),
        true,
    );
    (original, decoded.map(|d| d.raw_bytes))
}

#[test]
fn v1_noisy_osd_regressions_and_positive_controls() {
    // Pre-change OSD emitted a different payload for these eight recorded RNG states.
    let risks = [
        (2848268784664201325, EcLevel::L, 0.3, 30),
        (5429614474187844066, EcLevel::L, 0.3, 30),
        (9512893376138127759, EcLevel::L, 0.3, 30),
        (7719816675745214054, EcLevel::L, 0.3, 30),
        (18193452349057496948, EcLevel::L, 0.3, 30),
        (8166955238517340130, EcLevel::L, 0.3, 30),
        (17030665404203811226, EcLevel::L, 0.3, 30),
        (16325679005916663669, EcLevel::M, 0.75, 0),
    ];
    for (seed, ec, sigma, glints) in risks {
        let (original, out) = noisy_frame(&mut Rng(seed), ec, sigma, glints);
        assert!(
            out.as_ref().is_none_or(|value| value == &original),
            "seed {seed}"
        );
    }
    for (seed, ec, sigma, glints) in [
        (18294734861832348081, EcLevel::L, 0.75, 0),
        (2381011874238919844, EcLevel::M, 0.75, 0),
        (1557187693969464124, EcLevel::M, 0.3, 30),
    ] {
        let (original, out) = noisy_frame(&mut Rng(seed), ec, sigma, glints);
        assert_eq!(out.as_ref(), Some(&original));
    }
}

#[test]
#[ignore = "80,000-frame release-mode noise campaign"]
fn v1_noisy_population() {
    let mut rng = Rng(0xfeed_beef_1357_2468);
    for ec in [EcLevel::L, EcLevel::M] {
        for (sigma, glints) in [(0.75, 0), (0.3, 30)] {
            let mut exact = 0;
            for _ in 0..20_000 {
                let (original, out) = noisy_frame(&mut rng, ec, sigma, glints);
                if let Some(value) = out {
                    assert_eq!(value, original);
                    exact += 1;
                }
            }
            println!("{ec:?} sigma={sigma} glints={glints} exact={exact}/20000");
        }
    }
}

#[test]
#[ignore = "multiple version noise population"]
fn higher_version_noise() {
    let mut rng = Rng(0xA789_B123_C456_D789);
    for (v, ec) in [(2, EcLevel::M), (3, EcLevel::Q), (5, EcLevel::H)] {
        let mut exact = 0;
        for idx in 0..4000 {
            let (payload, out) = noisy_version(
                &mut rng,
                v,
                ec,
                if idx % 2 == 0 { 0.65 } else { 0.3 },
                if idx % 2 == 0 { 0 } else { 30 },
            );
            if let Some(bytes) = out {
                assert_eq!(bytes, payload, "V{v} case {idx}");
                exact += 1;
            }
        }
        println!("V{v} {ec:?} exact {exact}/4000");
    }
}

#[test]
#[ignore = "1M QR-like impostors with valid structure and random data"]
fn qr_like_impostors() {
    // The reference is a synthetic non-QR distribution, not measured field FPR.
    std::thread::scope(|scope| {
        for (v, weak) in [(1, 0.), (1, 0.35), (2, 0.), (2, 0.35)] {
            scope.spawn(move || {
                let mut rng = Rng(0x41af_1383_65bb_3700 + v as u64 * 2 + u64::from(weak > 0.));
                let version = Version::new(v).unwrap();
                let enc = encode_bytes(
                    b"x",
                    EncodeOptions {
                        version: Some(version),
                        mask: Some(0),
                        ec_level: EcLevel::M,
                        emit_utf8_eci: false,
                    },
                )
                .unwrap();
                let n = enc.size;
                let cells: Vec<_> = (0..n * n)
                    .filter(|i| !tables::is_function_module(version, i / n, i % n))
                    .collect();
                let mut grid = SoftGrid::new(
                    n,
                    enc.modules
                        .iter()
                        .map(|&b| if b == 1 { -8.0 } else { 8.0 })
                        .collect(),
                )
                .unwrap();
                let mut accepted = 0;
                for _ in 0..250_000 {
                    for &i in &cells {
                        let sign = if rng.next() & 1 == 0 { 1. } else { -1. };
                        let mag = if rng.unit() < weak {
                            3. * rng.unit()
                        } else {
                            4. + 4. * rng.unit()
                        };
                        grid.llr[i] = (sign * mag) as f32;
                    }
                    let ledger = VerificationLedger::default();
                    let ctx = ModuleOpticalContext::with_ledger(&grid, Some(&ledger));
                    accepted += usize::from(decode_soft_grid_with_context(&ctx, true).is_some());
                }
                println!("impostors V{v}-M weak={weak} accepted={accepted}/250000");
                assert_eq!(accepted, 0);
            });
        }
    });
}

#[test]
fn reed_solomon_mixed_error_erasure_radius() {
    use qristal_codec::gf_rs::{decode_rs_block_bounded_distance, rs_encode_parity};
    let mut rng = Rng(0x4c22_de02_0202_2513);
    for (n, ec) in [(26, 7), (26, 10), (44, 16), (70, 18), (134, 30), (255, 68)] {
        for trial in 0..128 {
            let mut cw: Vec<u8> = (0..n - ec).map(|_| rng.next() as u8).collect();
            cw.extend(rs_encode_parity(&cw, ec));
            // The public soft decoder reserves two parity symbols on explicit
            // erasure trials. Test that policy separately from algebraic radius.
            let erasures = trial % (ec - 1);
            let errors = if erasures == 0 {
                ec / 2
            } else {
                (ec - 2 - erasures) / 2
            };
            let mut perm: Vec<_> = (0..n).collect();
            let mut mask = vec![0; n];
            let mut rx = cw.clone();
            for i in 0..erasures + errors {
                perm.swap(i, i + rng.index(n - i));
                let p = perm[i];
                rx[p] ^= 1 + rng.index(255) as u8;
                mask[p] = u8::from(i < erasures);
            }
            let result = decode_rs_block_bounded_distance(
                &rx,
                ec,
                &mask,
                &vec![1.; n],
                &vec![0; n],
                &vec![8.; 8 * n],
                true,
            )
            .unwrap();
            assert_eq!(result.corrected, cw);
        }
    }
}

#[test]
fn two_format_copies_correct_three_flips_each() {
    for ec in [EcLevel::L, EcLevel::M, EcLevel::Q, EcLevel::H] {
        for mask in 0..8 {
            let enc = encode_bytes(
                b"test",
                EncodeOptions {
                    ec_level: ec,
                    version: Version::new(2),
                    mask: Some(mask),
                    emit_utf8_eci: false,
                },
            )
            .unwrap();
            let n = enc.size;
            for start in 0..15 {
                let mut g = SoftGrid::new(
                    n,
                    enc.modules
                        .iter()
                        .map(|&b| if b == 1 { -8. } else { 8. })
                        .collect(),
                )
                .unwrap();
                for k in 0..3 {
                    let i = (start + k * 4) % 15;
                    for (y, x) in [
                        tables::FORMAT_COPY1_COORDS[i],
                        tables::format_copy2_coord(n, i),
                    ] {
                        g.llr[y * n + x] *= -1.;
                    }
                }
                let first = qristal_codec::rank_soft_format_candidates(&g)[0];
                assert_eq!((first.ec_level, first.mask), (ec, mask));
            }
        }
    }
}
