use super::*;
use crate::{decode_soft_grid, encode_bytes, EcLevel, EncodeOptions, Version};

fn read(bytes: &[u8], geometry: u16) -> Observation {
    let ec_level = EcLevel::M;
    let mask = 5;
    let enc = encode_bytes(
        bytes,
        EncodeOptions {
            version: Version::new(5),
            ec_level,
            mask: Some(mask),
            emit_utf8_eci: false,
        },
    )
    .unwrap();
    let grid = SoftGrid::new(
        enc.size,
        enc.modules
            .into_iter()
            .map(|b| if b == 1 { -6. } else { 6. })
            .collect(),
    )
    .unwrap();
    Observation {
        grid,
        format: DecodedFormat {
            ec_level,
            mask,
            hamming_errors: 0,
            score: 0.,
        },
        geometry,
    }
}

fn hide(mut o: Observation, side: usize) -> Observation {
    let b = BlockEvidence::measure(&o.grid, o.format, &vec![0; o.grid.llr.len()], || true).unwrap();
    for p in b.sites() {
        if p.stream_bit / 8 % 3 == side || (p.stream_bit / 8 % 3 == 2 && p.symbol % 2 == side) {
            o.grid.llr[p.module] = 0.;
        }
    }
    o
}
fn frame(id: u64, alternatives: Vec<Observation>) -> Frame {
    Frame {
        track: 1001,
        id,
        alternatives,
    }
}

#[test]
fn two_ambiguous_frames_gain_rank_repeat_and_rollback() {
    let mut t = TrackConstraints::new(4, 6);
    let o = read(b"complement", 2);
    let first = hide(o.clone(), 0);
    let second = hide(o.clone(), 1);
    for x in [&first, &second] {
        let mut a = TrackConstraints::new(2, 2);
        assert_eq!(
            a.append(frame(1, vec![x.clone()]), || true),
            Intersection::Consistent
        );
        assert!(a.paths()[0].nullity > 0);
        assert!(decode_soft_grid(&x.grid, true).is_none());
    }
    let a = frame(1, vec![first.clone()]);
    assert_eq!(t.append(a.clone(), || true), Intersection::Consistent);
    let k = t.paths()[0].nullity;
    assert_eq!(t.append(a, || true), Intersection::Duplicate);
    assert_eq!(t.frames().count(), 1);
    assert_eq!(
        t.append(frame(2, vec![first.clone()]), || true),
        Intersection::Consistent
    );
    assert_eq!(t.paths()[0].gain, 0);
    assert_eq!(
        t.append(frame(3, vec![second.clone()]), || true),
        Intersection::Consistent
    );
    let merged = &t.paths()[0];
    assert_eq!((merged.gain, merged.nullity), (k, 0));
    assert_eq!(merged.grid.llr, o.grid.llr);
    for j in merged.data_modules() {
        let frame = if second.grid.llr[j] == 0. { 2 } else { 3 };
        assert_eq!(merged.sources()[j].unwrap().frame, frame);
    }
    let c = decode_soft_grid(merged.grid(), true).unwrap();
    assert_eq!(c.raw_bytes, b"complement");
    assert!(t.unique_in_paths(&c));
    let mut wrong = c.clone();
    wrong.data_codewords[0] ^= 2;
    assert!(!t.unique_in_paths(&wrong));
    assert_eq!(t.remove(3, || true), Intersection::Consistent);
    assert_eq!(t.paths()[0].nullity, k);
    assert!(!t.unique_in_paths(&c));
    assert_eq!(
        t.append(frame(6, vec![second]), || true),
        Intersection::Consistent
    );
    assert_eq!(t.frames().count(), 1);
    assert!(t.paths()[0].nullity > 0);
}
#[test]
fn a_union_per_frame_and_path_limits_never_claim_completeness() {
    let a = read(b"first", 7);
    let b = read(b"other", 8);
    let da = decode_soft_grid(&a.grid, false).unwrap();
    let db = decode_soft_grid(&b.grid, false).unwrap();
    let mut t = TrackConstraints::new(4, 2);
    let ab = frame(1, vec![a.clone(), b.clone()]);
    let mut limited = TrackConstraints::new(4, 1);
    assert_eq!(
        limited.append(ab.clone(), || true),
        Intersection::Incomplete
    );
    assert_eq!(limited.frames().count(), 0);
    assert_eq!(t.append(ab, || true), Intersection::Consistent);
    assert_eq!(t.paths().len(), 2);
    assert!(!t.unique_in_paths(&da));
    assert!(!t.unique_in_paths(&db));
    assert_eq!(t.payload_agreement(|| true), PayloadAgreement::Different);
    assert_eq!(
        t.append(frame(2, vec![b.clone()]), || true),
        Intersection::Consistent
    );
    assert_eq!(t.paths().len(), 1);
    assert_eq!(t.paths()[0].choices[0].geometry, 8);
    assert!(t.unique_in_paths(&db));
    assert_eq!(
        t.append(frame(3, vec![a.clone()]), || false),
        Intersection::Incomplete
    );
    assert_eq!(t.frames().count(), 2);
    assert_eq!(
        t.append(frame(3, vec![a.clone()]), || true),
        Intersection::Conflict
    );
    assert!(!t.unique_in_paths(&db));
    assert_eq!(t.remove(3, || true), Intersection::Consistent);
    assert!(t.unique_in_paths(&db));
    let mut replaced = frame(4, vec![a]);
    replaced.track += 1;
    assert_eq!(t.append(replaced, || true), Intersection::Consistent);
    assert_eq!(t.frames().count(), 1);
    assert!(t.unique_in_paths(&da));
}

#[test]
fn payload_can_be_forced_without_codeword_or_geometry_uniqueness() {
    use crate::syndrome::Feasibility;
    let text = b"v2-m0-0-5eea317c";
    let enc = encode_bytes(
        text,
        EncodeOptions {
            version: Version::new(2),
            ec_level: EcLevel::M,
            mask: Some(0),
            emit_utf8_eci: false,
        },
    )
    .unwrap();
    let to_grid = |modules: Vec<u8>| {
        SoftGrid::new(
            enc.size,
            modules
                .into_iter()
                .map(|b| if b == 1 { -6. } else { 6. })
                .collect(),
        )
        .unwrap()
    };
    let grid = to_grid(enc.modules);
    let dec = decode_soft_grid(&grid, false).unwrap();
    let mut data = dec.data_codewords.clone();
    // Byte mode + 8-bit length + body + terminator. Adding a zero
    // after the byte-aligned terminator shifts the padding sequence.
    let used = text.len() + 2;
    let length = data.len();
    data.copy_within(used..length - 1, used + 1);
    data[used] = 0;
    let shifted = to_grid(
        crate::synthesize_exact_matrix(&data, dec.version, dec.ec_level, dec.mask).unwrap(),
    );
    let second = decode_soft_grid(&shifted, false).unwrap();
    assert_eq!(second.raw_bytes, dec.raw_bytes);
    assert_ne!(second.data_codewords, dec.data_codewords);
    assert_eq!(
        grid.llr
            .iter()
            .zip(&shifted.llr)
            .filter(|(a, b)| a != b)
            .count(),
        134
    );
    let format = DecodedFormat {
        ec_level: dec.ec_level,
        mask: dec.mask,
        hamming_errors: 0,
        score: 0.,
    };
    let mut view = Observation {
        geometry: 1,
        grid,
        format,
    };
    let other = Observation {
        geometry: 2,
        grid: shifted,
        format,
    };
    let mut track = TrackConstraints::new(4, 4);
    assert_eq!(
        track.append(frame(1, vec![view.clone(), other.clone()]), || true),
        Intersection::Consistent
    );
    assert_eq!(track.paths().len(), 2);
    assert!(!track.unique_in_paths(&dec));
    assert_eq!(track.payload_agreement(|| true), PayloadAgreement::Same);
    assert_eq!(
        track.payload_agreement(|| false),
        PayloadAgreement::Incomplete
    );
    // Hide exactly their disagreement. All feasible answers still parse
    // identically even when more than these two words become possible.
    for (a, b) in view.grid.llr.iter_mut().zip(other.grid.llr) {
        if *a != b {
            *a = 0.;
        }
    }
    let block = BlockEvidence::measure(&view.grid, format, &vec![0; 25 * 25], || true).unwrap();
    let Feasibility::Feasible(p) = block.prefix_projection(|| true) else {
        panic!()
    };
    assert!(p.code_dimension() > 0);
    assert_eq!(p.parser_end(), Some(used * 8));
    assert_eq!(p.parser_dimension(), Some(0));
    assert!(p.forces_raw_bytes(text));
    assert_eq!(p.code_dimension(), p.probes(p.data_bits).unwrap().len());
    assert!(p.probes(p.data_bits + 1).is_none());
    assert!(!p.forces_raw_bytes(b"different"));
    track.reset();
    assert_eq!(
        track.append(frame(1, vec![view]), || true),
        Intersection::Consistent
    );
    assert!(!track.unique_in_paths(&dec));
    assert_eq!(track.payload_agreement(|| true), PayloadAgreement::Same);
}

#[test]
fn prefix_basis_targets_are_actual_unknown_modules_across_blocks() {
    use crate::syndrome::Feasibility;
    let original = read(b"multi-block-prefix", 3);
    let mut partial = original.clone();
    let erased = vec![0; original.grid.llr.len()];
    let b = BlockEvidence::measure(&original.grid, original.format, &erased, || true).unwrap();
    let layout = BlockLayout::for_version(b.key().version, b.key().ec_level);
    assert!(layout.total_blocks > 1);
    for p in b.sites() {
        if p.symbol >= layout.block_spec(p.block).0 || p.symbol == 3 || p.symbol == 4 {
            partial.grid.llr[p.module] = 0.;
        }
    }
    let b = BlockEvidence::measure(&partial.grid, partial.format, &erased, || true).unwrap();
    let Feasibility::Feasible(profile) = b.prefix_projection(|| true) else {
        panic!()
    };
    assert_eq!(profile.code_dimension(), 16 * layout.total_blocks);
    assert_eq!(profile.fixed_prefix_bits(), 24);
    assert_eq!(profile.parser_dimension(), Some(16));
    assert!(!profile.forces_payload());
    let targets = profile.probes(profile.parser_end().unwrap()).unwrap();
    for probe in targets {
        let id = probe.site.module;
        assert_eq!(partial.grid.llr[id], 0.);
        partial.grid.llr[id] = original.grid.llr[id];
    }
    let (restored, _) = b
        .update(&partial.grid, partial.format, &erased, false, || true)
        .unwrap();
    let Feasibility::Feasible(revised) = restored.prefix_projection(|| true) else {
        panic!()
    };
    assert_eq!(
        revised.code_dimension(),
        profile.code_dimension() - targets.len()
    );
    assert!(revised.forces_raw_bytes(b"multi-block-prefix"));
    assert!(revised.code_dimension() > 0);
}
