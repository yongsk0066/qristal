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
fn finder_reads_share_the_same_sensor_crop_domain_and_trial_ledger() {
    use qristal_trace::SamplingSource;
    for (pitch, zoom) in [(2, 1), (3, 3), (6, 1)] {
        let (mut scale, [tl, tr, bl], mut gray) = page("finder", pitch, pitch);
        let sensor_pitch = pitch * zoom;
        let (size, _, sensor) = page("finder", sensor_pitch, sensor_pitch);
        let w = size.sensor_w;
        let side = scale.l0_w;
        scale.sensor_w = w;
        scale.sensor_h = w;
        scale.l0_to_sensor_x = zoom as f64;
        scale.l0_to_sensor_y = zoom as f64;
        if zoom > 1 {
            // Only an actual read of the native crop can succeed.
            gray.fill(255);
        }
        let view = ImageView::gray8(&sensor, w, w).unwrap();
        let pose = ThreeFinderPose {
            tl,
            tr,
            bl,
            avg_finder_px: tl.size,
            est_version: Version(4),
        };
        let hom = build_planar_homography(&pose, Version(4), None, None).unwrap();
        let task = || {
            let mut task = HypothesisTask::new(
                HypothesisKind::ThreeFinder(pose),
                SamplePlane::RawL0,
                "test",
                1,
                false,
                1.,
            );
            task.best_hom = Some(hom);
            task
        };
        let fresh = || BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let b = fresh();
        let mut roi = Vec::new();
        let warp = Rectification::select(
            &hom,
            SamplePlane::RawL0,
            &gray,
            view,
            scale,
            side,
            side,
            pitch as f64,
            false,
            &mut roi,
            &b,
        )
        .unwrap();
        let mut dense = Vec::new();
        assert!(warp.render(&mut dense, &b));
        let reference =
            evaluate_rectified_samplers(&dense, hom.geom, true, false, false, &b).unwrap();
        assert_eq!(reference.payload.unwrap().raw_bytes, b"finder");
        for raster in [true, false] {
            let b2 = fresh();
            let RungStepOutcome::Decoded(hit) = eval_rung0_seed_probe(
                task(),
                &gray,
                view,
                scale,
                side,
                side,
                &b2,
                RungContext {
                    raster,
                    ..RungContext::FULL
                },
                None,
                false,
                None,
            ) else {
                panic!("miss with pitch {pitch}, sensor {zoom}")
            };
            assert_eq!(hit.manifold.sampling, SamplingSource::Rectified);
            assert_eq!(hit.symbol.payload.raw_bytes, b"finder");
            assert_eq!(
                b.verification_ledger().trials(),
                b2.verification_ledger().trials()
            );
            assert_eq!(
                b.verification_ledger().spent_alpha_q48(),
                b2.verification_ledger().spent_alpha_q48()
            );
            if raster || pitch >= 4 {
                assert_eq!(hit.rectified, dense)
            } else {
                assert!(hit.rectified.is_empty())
            }
        }
    }
}

#[test]
fn direct_chart_materialization_is_optional_and_cannot_change_the_read() {
    use qristal_trace::{GeometryTraceSink, NullTraceSink, SamplingSource, WinningTraceSink};

    let (scale, _, gray) = page("chart", 6, 6);
    let side = scale.l0_w;
    let read = |detail| {
        let task = HypothesisTask::new(
            HypothesisKind::DirectChart {
                version: Version::new(4).unwrap(),
                img_to_rect: [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                geom: RectifiedGeom {
                    output_size: side,
                    content_offset: 24.,
                    module_pitch: 6.,
                    qr_size: 33,
                },
            },
            SamplePlane::RawL0,
            "test",
            1,
            false,
            1.,
        );
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let RungStepOutcome::Decoded(hit) = eval_rung0_seed_probe(
            task,
            &gray,
            ImageView::gray8(&gray, side, side).unwrap(),
            scale,
            side,
            side,
            &budget,
            detail,
            None,
            false,
            None,
        ) else {
            panic!("identity chart did not decode")
        };
        assert_eq!(hit.manifold.sampling, SamplingSource::Rectified);
        assert_eq!(hit.symbol.payload.raw_bytes, b"chart");
        hit
    };
    let full = read(RungContext::for_sink(&WinningTraceSink::default()));
    assert_eq!(full.rectified_size, side);
    assert_eq!(full.rectified, gray);
    for detail in [
        RungContext::for_sink(&NullTraceSink),
        RungContext::for_sink(&GeometryTraceSink::default()),
    ] {
        let sparse = read(detail);
        assert_eq!(sparse.rectified_size, 0);
        assert!(sparse.rectified.is_empty());
        assert_eq!(sparse.soft.llr, full.soft.llr);
        assert_eq!(sparse.manifold.corners, full.manifold.corners);
    }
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
                #[cfg(feature = "observation-study")]
                None,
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
            let HypothesisKind::ThreeFinder(p) = next.seed else {
                panic!()
            };
            assert_eq!(p.est_version, v);
            for (i, f) in [p.tl, p.tr, p.bl].iter().enumerate() {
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
    // A preceding trial spent one unit. A clean read may need no new
    // search, but the detector must still inherit the original account.
    let ledger = budget.verification_ledger();
    assert!(ledger.try_admit_trial(0, 52).is_some());
    let before = ledger.spent_alpha_q48();
    let mut receipt = qristal_trace::WinningTraceSink::with_recovery();
    let dispatch = transport::Dispatch {
        frame: 12,
        preparation_us: 0,
        offer: crate::scheduler::Offer {
            seq: 29,
            horizon_us: 39_000,
            eval_limit: 36,
        },
    };
    let hit = eval_rung4_lattice_chart_atlas(
        LatticePolicy::Analytic,
        &mut task,
        &gray,
        scale,
        w,
        h,
        &budget,
        &qristal_hal::SequentialPool,
        RungContext {
            dispatch: Some(&dispatch),
            ..RungContext::FULL
        },
        Some(LatticeSlots {
            input: &mut None,
            output: &mut slot,
        }),
        Some(&mut receipt),
    )
    .unwrap();
    // A native solve without a portfolio begins with the detector. An
    // advance/resume source would refer to a nonexistent earlier graph.
    let first = receipt.0.decisions[0].step.as_deref().unwrap();
    assert_eq!((first.root_frame, first.root_seq), (12, 29));
    assert_eq!((first.graph, first.predecessor), (1, 0));
    assert_eq!((first.source, first.scale_eighths), ("detector", 8));
    assert_eq!(first.trials, [1, ledger.trials() as u64]);
    assert_eq!(first.spent_q48, [before, ledger.spent_alpha_q48()]);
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
        seed: HypothesisKind::ThreeFinder(pose),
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

#[test]
fn inferred_position_cannot_supply_a_finder_or_resume_another_role() {
    use crate::engine::lattice::anchors::Anchors;
    let (scale, [tl, tr, bl], gray) = page("two roles", 8, 8);
    let dims = (scale.l0_w, scale.l0_h);
    let pair = Anchors::Two([(0, tl), (1, tr)]);
    let support = pair.support().unwrap();
    assert_eq!(support.mask, 0b011);
    assert_eq!(support.points[2], (bl.cx, bl.cy));
    let key = LatticeImageKey::capture_support(8., &gray, dims, support);
    assert!(key.finder_checks[2].is_empty());
    assert!(key.stationary(&gray, dims));
    for other in [
        Anchors::Two([(0, tl), (2, bl)]),
        Anchors::Two([(1, tr), (2, bl)]),
        Anchors::Three([(0, tl), (1, tr), (2, bl)]),
    ] {
        let alt = other.support().unwrap();
        for (a, b) in support.points.into_iter().zip(alt.points) {
            assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-8);
        }
        assert!(!key.matches_support(&gray, dims, alt));
    }
    let mut occluded = gray.clone();
    for &(i, _) in &key.finder_checks[1] {
        occluded[i] = 127;
    }
    assert!(!key.stationary(&occluded, dims));
    assert!(Anchors::Two([(0, tl), (0, tr)]).support().is_none());
}

#[cfg(feature = "observation-study")]
#[test]
fn two_roles_share_only_sensor_work_and_never_cross_exposures() {
    use crate::{
        lattice_transport::{observation::ObservedScales, prepare_lattice_sites},
        study::{Evidence, Settings, Study, Window},
    };
    let (scale, [tl, tr, _], gray) = page("coincident physical sites", 8, 8);
    let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
    let pool = qristal_hal::SequentialPool;
    let mut study = Study::new(Settings {
        record: true,
        share: true,
        ..Default::default()
    });
    study.begin(1);
    let views = [[(0, tl), (1, tr)], [(0, tr), (2, tl)]];
    for (i, anchors) in views.iter().cycle().take(3).enumerate() {
        let mut phases = ObservedScales::default();
        phases.window = Window::Symmetric;
        let prepared = prepare_lattice_sites(
            &gray,
            scale.l0_w,
            scale.l0_h,
            anchors,
            &budget,
            None,
            &mut phases,
        )
        .unwrap();
        if i == 2 {
            study.begin(2);
        }
        let cached = prepared.detect_pair(&study, &budget, &pool, false).unwrap();
        let separate = prepared.detect(&budget, &pool, false).unwrap();
        let a = prepared.complete(&cached, &budget, &pool).unwrap();
        let b = prepared.complete(&separate, &budget, &pool).unwrap();
        a.assert_same_observation(&b);
        let frame = study.take();
        let Evidence::Detector { source, bytes, .. } = frame.events[0].evidence else {
            panic!()
        };
        assert_eq!(source, if i == 1 { Some(0) } else { None });
        assert!(bytes <= 4 * 1024 * 1024);
    }
}

#[test]
fn a_resolved_run_can_protect_a_probe_without_completing_a_quad() {
    for pitch in [5, 7] {
        let (_, mut pair, _) = page("queued native evidence", pitch, pitch);
        pair[2].corners = None;
        let [tl, tr, bl] = pair;
        let pose = ThreeFinderPose {
            tl,
            tr,
            bl,
            avg_finder_px: tl.size,
            est_version: Version(4),
        };
        let needs = |p, rung| {
            let mut queue = AnytimeScheduler::new();
            let mut task = HypothesisTask::new(
                HypothesisKind::ThreeFinder(p),
                SamplePlane::RawL0,
                "probe",
                1,
                false,
                0.9,
            );
            task.rung = rung;
            queue.push_hypothesis(task);
            needs_native_pair(&pair, &queue)
        };
        let graph = HypothesisRung::Rung4LatticeChartAtlas;
        assert!(!completes_pair(&pair, &pose));
        assert_eq!(needs(pose, graph), pitch == 5);
        assert!(needs(pose, HypothesisRung::Rung0SeedProbe));
        assert!(needs(
            ThreeFinderPose {
                bl: FinderObs {
                    run_confirmed: false,
                    ..bl
                },
                ..pose
            },
            graph
        ));
        assert!(needs(
            ThreeFinderPose {
                tr: FinderObs {
                    cx: tr.cx + tr.size,
                    ..tr
                },
                ..pose
            },
            graph
        ));
        assert!(needs(
            ThreeFinderPose {
                tl: FinderObs {
                    corners: None,
                    ..tl
                },
                ..pose
            },
            graph
        ));
        assert!(needs(
            ThreeFinderPose {
                bl: FinderObs { polarity: 1, ..bl },
                ..pose
            },
            graph
        ));
    }
}

#[test]
fn two_measured_rings_need_a_new_matching_quad_regardless_of_role() {
    let (_, observed, _) = page("independent", 5, 5);
    let [tl, tr, bl] = observed;
    let mut proposed = [tl, bl, tr];
    proposed[2].corners = None;
    let mut pose = ThreeFinderPose {
        tl,
        tr,
        bl,
        avg_finder_px: 35.,
        est_version: Version::new(4).unwrap(),
    };
    assert!(unresolved_pair(&observed).is_none());
    assert!(completes_pair(&proposed, &pose));
    pose.bl.cx += 35.;
    assert!(!completes_pair(&proposed, &pose));
    pose.bl = bl;
    pose.tr.corners = None;
    assert!(!completes_pair(&proposed, &pose));
    proposed[0].run_confirmed = false;
    assert!(unresolved_pair(&proposed).is_none());
    proposed[0] = bl;
    assert!(unresolved_pair(&proposed).is_none());
    proposed[0] = tl;
    proposed[1].polarity = 1;
    assert!(unresolved_pair(&proposed).is_none());
}

#[test]
fn two_measured_vertices_survive_a_boxed_run_inside_a_larger_field() {
    let (_, [tl, tr, bl], _) = page("partial", 5, 5);
    let packed = ThreeFinderPose {
        tl,
        tr,
        bl,
        avg_finder_px: 35.,
        est_version: Version::new(4).unwrap(),
    };
    let run = FinderObs {
        corners: None,
        ..tr
    };
    let other = FinderObs {
        cx: tl.cx + 300.,
        ..tl
    };
    let mut nodes = [other, bl, run, tl];
    assert_eq!(measured_subset(&packed, &nodes), Some([tl, bl]));
    assert_eq!(measured_subset(&packed, &[tl, bl]), None);
    nodes[2].polarity = 1;
    assert_eq!(measured_subset(&packed, &nodes), None);
    nodes[2] = tr;
    assert_eq!(measured_subset(&packed, &nodes), None);
    nodes[2] = run;
    nodes[3].corners = None;
    assert_eq!(measured_subset(&packed, &nodes), None);
}

#[test]
fn field_lattices_require_disjoint_observed_quads_even_if_a_run_has_a_box() {
    let (_, [tl, tr, bl], _) = page("separate", 5, 5);
    let lead = ThreeFinderPose {
        tl,
        tr,
        bl,
        avg_finder_px: 35.,
        est_version: Version::new(4).unwrap(),
    };
    let shift = |mut f: FinderObs| {
        f.cy += 300.;
        if let Some(corners) = &mut f.corners {
            for p in corners {
                p.1 += 300.;
            }
        }
        f
    };
    let [a, b, c] = [tl, tr, bl].map(shift);
    let second = ThreeFinderPose {
        tl: a,
        tr: b,
        bl: c,
        ..lead
    };
    let leaders = [Some(lead), None];
    let mut nodes = [tl, tr, bl, a, b, c];
    assert!(independent_support(&second, &leaders, &nodes));
    assert!(!independent_support(&lead, &leaders, &nodes));
    assert!(!independent_support(
        &ThreeFinderPose { tr: bl, ..second },
        &leaders,
        &nodes
    ));
    nodes[4].corners = None;
    assert!(!independent_support(&second, &leaders, &nodes));
    nodes[4] = b;
    nodes[4].polarity = 1;
    assert!(!independent_support(&second, &leaders, &nodes));
}

#[test]
fn exhausted_transfer_does_no_search_and_does_not_poison_the_next_frame() {
    let (scale, _, gray) = page("control", 5, 5);
    let view = ImageView::gray8(&gray, scale.sensor_w, scale.sensor_h).unwrap();
    let mut engine = VisionEngine::new();
    for ms in [16, 20, 21, 42, 43, 45, 46, 60] {
        let cfg = DecodeConfig {
            budget: BudgetPolicy::from_deadline_ms(ms, 1),
            ..Default::default()
        };
        let result = engine.decode_with_control(
            view,
            &cfg,
            &FixedClock(100),
            &qristal_hal::SequentialPool,
            &mut qristal_trace::NullTraceSink,
            FrameControl {
                abort_flag: None,
                preparation_us: search_window_us(cfg.budget.deadline_us),
            },
        );
        assert_eq!(result.status, SearchStatus::DeadlineReached);
        assert!(result.symbols.is_empty());
        assert_eq!(
            (result.timings.total_us, result.hypothesis_evaluations),
            (0, 0)
        );
    }
    let result = engine.decode_with_control(
        view,
        &DecodeConfig::realtime_42ms(),
        &FixedClock(100),
        &qristal_hal::SequentialPool,
        &mut qristal_trace::NullTraceSink,
        FrameControl {
            abort_flag: None,
            preparation_us: 2500,
        },
    );
    assert_eq!(result.symbols.len(), 1);
    assert_eq!(result.timings.total_us, 0);
}
