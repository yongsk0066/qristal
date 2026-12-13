use super::*;
use qristal_codec::{encode_str, EcLevel, EncodeOptions};
use qristal_hal::{BudgetPolicy, FixedClock};

fn page(text: &str, sx: usize, sy: usize) -> (SensorScale, [FinderObs; 3], Vec<u8>) {
    let v = Version::new(4).unwrap();
    let n = v.matrix_size();
    let (w, h) = ((n + 8) * sx, (n + 8) * sy);
    let scale = SensorScale {
        sensor_w: w,
        sensor_h: h,
        l0_w: w,
        l0_h: h,
        l0_to_sensor_x: 1.,
        l0_to_sensor_y: 1.,
    };
    let qr = encode_str(
        text,
        EncodeOptions {
            version: Some(v),
            ec_level: EcLevel::Q,
            mask: Some(3),
            emit_utf8_eci: false,
        },
    )
    .unwrap();
    let mut img = alloc::vec![243; w*h];
    for (i, &ink) in qr.modules.iter().enumerate() {
        if ink == 0 {
            continue;
        }
        let (x, y) = ((i % n + 4) * sx, (i / n + 4) * sy);
        for row in y..y + sy {
            img[row * w + x..row * w + x + sx].fill(9);
        }
    }
    let finder = |u, v| {
        let l = ((u + 4) * sx) as f64 - 0.5;
        let t = ((v + 4) * sy) as f64 - 0.5;
        let (r, b) = (l + (7 * sx) as f64, t + (7 * sy) as f64);
        FinderObs {
            cx: (l + r) / 2.,
            cy: (t + b) / 2.,
            size: (r - l + b - t) / 2.,
            score: 1.,
            polarity: 0,
            run_confirmed: true,
            corners: Some([(l, t), (r, t), (r, b), (l, b)]),
        }
    };
    let [tl, tr, bl] = [finder(0, 0), finder(n - 7, 0), finder(0, n - 7)];

    (scale, [tl, tr, bl], img)
}
#[test]
fn recovered_pair_checkpoints_addresses_but_reads_the_next_symbol_from_pixels() {
    let v = Version::new(4).unwrap();
    let n = v.matrix_size();
    let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
    for (sx, sy) in [(10, 5), (5, 10)] {
        let (scale, [tl, tr, bl], gray) = page("before", sx, sy);
        let (w, h) = (scale.l0_w, scale.l0_h);
        let (other, missing) = if sx > sy { (tr, 2) } else { (bl, 1) };

        for retain in [true, false] {
            let mut slot = None;
            let hit = read_coarse_rings(
                None,
                &gray,
                Some(&mut slot),
                &[other, tl],
                (w, h),
                scale,
                &budget,
                retain,
            )
            .unwrap();
            let mut next = slot.unwrap();
            assert!(next.register(&gray, (w, h), &budget));
            assert_eq!(next.pose.est_version, v);
            for (i, f) in [next.pose.tl, next.pose.tr, next.pose.bl]
                .iter()
                .enumerate()
            {
                assert_eq!(f.corners.is_none(), i == missing);
                assert_eq!(next.identity.anchors[i], (f.cx, f.cy));
            }
            let LatticeCheckpoint::Measured { xy, n: side, .. } = next.checkpoint else {
                panic!()
            };
            assert_eq!(side, n);
            assert_eq!(xy.len(), n * n);
            if retain {
                assert_eq!(hit.manifold.module_centers, sensor_centers(&xy, scale));
                assert_eq!(hit.manifold.pose_finders.len(), 3);
                assert!(hit.manifold.pose_finders[missing]
                    .observation
                    .corners
                    .is_empty());
            } else {
                assert!(hit.manifold.module_centers.is_empty());
            }
            // Force reuse of the address proposal even on a replacement.
            let fresh = crate::chart_atlas::read_measured_lattice(
                &page("after", sx, sy).2,
                w,
                h,
                xy.clone(),
                n,
                &budget,
            )
            .unwrap();
            assert_eq!(fresh.payload.raw_bytes, b"after");
            assert!(crate::chart_atlas::read_measured_lattice(
                &alloc::vec![245;w*h],
                w,
                h,
                xy,
                n,
                &budget
            )
            .is_none());
        }
    }
}

#[test]
fn native_lattice_exports_its_verified_samples_without_owning_a_graph_cursor() {
    let (scale, [tl, tr, bl], gray) = page("native", 7, 7);
    let (w, h) = (scale.l0_w, scale.l0_h);
    let pose = ThreeFinderPose {
        tl,
        tr,
        bl,
        avg_finder_px: tl.size,
        est_version: Version::new(4).unwrap(),
    };
    let mut task = HypothesisTask::new(
        HypothesisKind::ThreeFinder(pose),
        SamplePlane::RawL0,
        "native",
        1,
        false,
        0.9,
    );
    task.rung = HypothesisRung::Rung4LatticeChartAtlas;
    assert!(!task.detail_lattice);
    assert!(LatticeContinuation::accepts_grid(&task));
    for plane in [
        SamplePlane::InvertedL0,
        SamplePlane::RetinexL0,
        SamplePlane::HdrL0,
        SamplePlane::AuxDenoisedL0,
    ] {
        task.plane = plane;
        assert!(!LatticeContinuation::accepts_grid(&task));
    }
    task.plane = SamplePlane::RawL0;
    let mut slot = None;
    let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
    let hit = eval_rung4_lattice_chart_atlas(
        LatticePolicy::Analytic,
        &mut task,
        &gray,
        scale,
        w,
        h,
        &budget,
        &qristal_hal::SequentialPool,
        TraceDetail::FULL,
        Some(LatticeSlots {
            input: &mut None,
            output: &mut slot,
        }),
        None,
    )
    .unwrap();
    let LatticeCheckpoint::Measured { n, xy, .. } = slot.unwrap().checkpoint else {
        panic!()
    };
    assert_eq!(n, 33);
    assert_eq!(sensor_centers(&xy, scale), hit.manifold.module_centers);
    assert_eq!(hit.symbol.payload.raw_bytes, b"native");
    assert!(LatticeContinuation::tracking_version(n, &xy[1..], false).is_none());
    assert_eq!(
        LatticeContinuation::tracking_version(n, &xy, false),
        Version::new(4)
    );
    for bad in [20, 22, 26, 58, 61, 177, 181] {
        let points = alloc::vec![[1., 1.]; bad * bad];
        assert!(LatticeContinuation::tracking_version(bad, &points, false).is_none());
        assert_eq!(
            LatticeContinuation::tracking_version(bad, &points, true),
            Version::from_matrix_size(bad)
        );
    }
    assert!(LatticeContinuation::tracking_version(usize::MAX, &[], true).is_none());
    let mut invalid = xy;
    invalid[0][1] = f64::NAN;
    assert!(LatticeContinuation::tracking_version(n, &invalid, false).is_none());
}

#[test]
fn observations_cannot_cross_raw_frame_registration_boundaries() {
    let (scale, [tl, tr, bl], gray) = page("registry", 8, 8);
    let dims = (scale.l0_w, scale.l0_h);
    let pose = ThreeFinderPose {
        tl,
        tr,
        bl,
        avg_finder_px: tl.size,
        est_version: Version::new(4).unwrap(),
    };
    let mut task = HypothesisTask::new(
        HypothesisKind::ThreeFinder(pose),
        SamplePlane::RawL0,
        "coarse",
        1,
        false,
        0.9,
    );
    task.rung = HypothesisRung::Rung4LatticeChartAtlas;
    let mut coverage = observation::Coverage::default();
    coverage.begin(View::Compact);
    let mut job = LatticeContinuation {
        pose,
        checkpoint: LatticeCheckpoint::Observe(coverage),
        identity: LatticeImageKey::capture(
            8.,
            &gray,
            dims,
            [(tl.cx, tl.cy), (tr.cx, tr.cy), (bl.cx, bl.cy)],
        ),
    };
    assert!(!job.can_reobserve(&task, &gray, dims));
    task.detail_lattice = true;
    assert!(job.can_reobserve(&task, &gray, dims));
    assert!(!job.can_reobserve(&task, &gray, (dims.0 - 1, dims.1)));
    assert!(!job.can_reobserve(&task, &vec![255; gray.len()], dims));
    task.plane = SamplePlane::InvertedL0;
    assert!(!job.can_reobserve(&task, &gray, dims));
    task.plane = SamplePlane::RawL0;
    task.kind = HypothesisKind::ThreeFinder(ThreeFinderPose {
        tr: bl,
        bl: tr,
        ..pose
    });
    assert!(!job.can_reobserve(&task, &gray, dims));
    task.kind = HypothesisKind::ThreeFinder(pose);
    job.checkpoint = LatticeCheckpoint::Pose;
    assert!(!job.can_reobserve(&task, &gray, dims));
}

#[test]
fn trace_allowance_does_not_disappear_when_tracking_is_disabled() {
    assert_eq!(search_window_us(42_000), 39_000);
    assert_eq!(search_window_us(43_000), 40_000);
    assert_eq!(search_window_us(16_000), 14_667);
    assert_eq!(search_window_us(650_000), 650_000);
    for t in 1..=70_000 {
        assert!((search_window_us(t - 1)..=t).contains(&search_window_us(t)));
    }
}
