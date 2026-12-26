//! Resolve finder roles before tracing or coalescing a seed. Pixel
//! proximity is not evidence that the proposed measurements coincide.
use super::*;

#[derive(PartialEq)]
struct SeedRead {
    plane: SamplePlane,
    pose: ThreeFinderPose,
    landmark: bool,
    scope: ProbeScope,
}

/// The input to the mesh solver, after the projective search. Two
/// detectors may have taken different direct paths. They can only share
/// subsequent work if the actual measurements and the remaining search
/// coincide. Channel and generation identify origin, not solver inputs.
#[derive(PartialEq)]
struct MeshSeed {
    plane: SamplePlane,
    pose: ThreeFinderPose,
    hom: PlanarHomography,
    radial: Option<(f64, Version, [(f64, f64); 4])>,
    locked: bool,
    structure: f64,
    corner: f64,
    align: Option<((f64, f64), (f64, f64))>,
    tried_lattice: bool,
}

impl MeshSeed {
    fn from_task(task: &HypothesisTask) -> Option<Self> {
        let HypothesisKind::ThreeFinder(pose) = task.kind else {
            return None;
        };
        if task.rung != HypothesisRung::Rung2UnifiedMeshHingeDeblur
            || task.detail_lattice
            || task.window.is_some()
            || !task.recorded_eval
            || !task.best_mesh_coords.is_empty()
        {
            return None;
        }
        Some(Self {
            plane: task.plane,
            pose,
            hom: task.best_hom?,
            radial: task.collinear_seed,
            locked: task.golay_locked,
            structure: task.best_struct_ratio,
            corner: task.best_corner_ratio,
            align: task.best_align_corr,
            tried_lattice: task.tried_lattice_chart,
        })
    }
}

/// Lives on the stack of the decoder invocation. It holds no references
/// to pixels and is never shared with other frames or resized views.
#[derive(Default)]
pub(in crate::engine) struct Visits {
    seen: Vec<SeedRead>,
    promoted: Vec<MeshSeed>,
}
impl Visits {
    /// Only a returned continuation owns the rest of this search. A
    /// rejected or interrupted attempt must not consume another chance.
    pub(in crate::engine) fn mesh(
        &mut self,
        task: HypothesisTask,
        run: impl FnOnce(HypothesisTask) -> RungStepOutcome,
    ) -> RungStepOutcome {
        let Some(key) = MeshSeed::from_task(&task) else {
            return run(task);
        };
        if self.promoted.contains(&key) {
            return RungStepOutcome::Pruned;
        }
        let out = run(task);
        if self.promoted.len() < 16 && matches!(out, RungStepOutcome::Promote(_)) {
            self.promoted.push(key);
        }
        out
    }

    pub(in crate::engine) fn first(&mut self, task: &HypothesisTask, scope: ProbeScope) -> bool {
        let HypothesisKind::ThreeFinder(pose) = task.kind else {
            return true;
        };
        let key = SeedRead {
            plane: task.plane,
            pose,
            landmark: task.allow_landmark_fast_path,
            scope,
        };
        if self.seen.contains(&key) {
            return false;
        }
        // At capacity, prefer redundant work over a possible false match.
        if self.seen.len() < 64 {
            self.seen.push(key);
        }
        true
    }
}

/// The runner-up was measured and ranked in the same observation. It
/// must run with those roles exactly once, without returning to the winner.
pub(in crate::engine) fn resolve(
    task: &mut HypothesisTask,
    gray: &[u8],
    w: usize,
    h: usize,
) -> Option<ThreeFinderPose> {
    let HypothesisKind::ThreeFinder(raw) = task.kind else {
        return None;
    };
    if task.roles_fixed {
        return None;
    }
    let mut obs = [raw.tl, raw.tr, raw.bl];
    if matches!(
        task.channel,
        "coarse-octaves-l3l2l1" | "pose-graph-interior" | "pose-graph-envelope"
    ) || task.window.is_some()
    {
        for f in &mut obs {
            // This refinement sees the current sampling plane, whereas
            // FinderObs retains the sign of the physical detector.
            let polarity = f.polarity;
            if task.plane == SamplePlane::InvertedL0 {
                f.polarity ^= 1;
            }
            *f = refine_coarse_finder_on_l0(*f, gray, w, h);
            f.polarity = polarity;
        }
    }
    let ranked = rank_three_finder_poses(&obs, Some((gray, w, h)));
    let &(s0, first) = ranked.first()?;
    task.kind = HypothesisKind::ThreeFinder(first);
    task.roles_fixed = true;
    ranked
        .get(1)
        .and_then(|&(s1, p)| (s0 - s1 < 1.30).then_some(p))
}
pub(in crate::engine) fn alternative(
    task: &HypothesisTask,
    pose: ThreeFinderPose,
) -> HypothesisTask {
    let mut alt = HypothesisTask::new(
        HypothesisKind::ThreeFinder(pose),
        task.plane,
        task.channel,
        task.generation_tag.wrapping_add(7),
        false,
        (task.hit_prob * 0.72).max(0.18),
    );
    alt.window = task.window.clone();
    alt.roles_fixed = true;
    alt
}
#[cfg(test)]
mod tests {
    use super::*;
    fn pose() -> ThreeFinderPose {
        let f = |x: f64, y: f64| FinderObs {
            cx: x,
            cy: y,
            size: 35.,
            score: 0.9,
            polarity: 0,
            run_confirmed: true,
            corners: Some([
                (x - 17., y - 17.),
                (x + 17., y - 17.),
                (x + 17., y + 17.),
                (x - 17., y + 17.),
            ]),
        };
        ThreeFinderPose {
            tl: f(25., 25.),
            tr: f(95., 25.),
            bl: f(25., 95.),
            avg_finder_px: 35.,
            est_version: Version::new(1).unwrap(),
        }
    }
    #[test]
    fn exact_duplicate_is_local_to_sampler_plane_and_invocation() {
        let mut v = Visits::default();
        let mut p = pose();
        let mut task = HypothesisTask::new(
            HypothesisKind::ThreeFinder(p),
            SamplePlane::RawL0,
            "probe",
            1,
            true,
            0.8,
        );
        assert!(v.first(&task, ProbeScope::Independent));
        assert!(!v.first(&task, ProbeScope::Independent));
        assert!(v.first(&task, ProbeScope::Competing));
        assert!(v.first(&task, ProbeScope::Precursor));
        assert!(!v.first(&task, ProbeScope::Precursor));
        task.plane = SamplePlane::RetinexL0;
        assert!(v.first(&task, ProbeScope::Independent));
        task.plane = SamplePlane::RawL0;
        p.tl.corners.as_mut().unwrap()[1].0 += 0.2;
        task.kind = HypothesisKind::ThreeFinder(p);
        assert!(v.first(&task, ProbeScope::Independent));
        task.allow_landmark_fast_path = false;
        assert!(v.first(&task, ProbeScope::Independent));
        assert!(Visits::default().first(&task, ProbeScope::Independent));
    }
    #[test]
    fn only_identical_promoted_mesh_work_is_shared() {
        let p = pose();
        let mut task = HypothesisTask::new(
            HypothesisKind::ThreeFinder(p),
            SamplePlane::RawL0,
            "first",
            1,
            true,
            0.8,
        );
        task.rung = HypothesisRung::Rung2UnifiedMeshHingeDeblur;
        task.best_hom = build_planar_homography(&p, p.est_version, None, None);
        task.recorded_eval = true;
        let mut v = Visits::default();
        let promote = |mut t: HypothesisTask| {
            t.rung = HypothesisRung::Rung3PhaseFieldAndCylinder;
            RungStepOutcome::Promote(t)
        };
        let _ = v.mesh(task.clone(), |_| RungStepOutcome::Pruned);
        assert!(matches!(
            v.mesh(task.clone(), promote),
            RungStepOutcome::Promote(_)
        ));
        task.generation_tag += 1;
        task.channel = "second";
        task.allow_landmark_fast_path = false;
        assert!(matches!(
            v.mesh(task.clone(), |_| panic!("duplicate")),
            RungStepOutcome::Pruned
        ));
        for i in 0..10 {
            let mut other = task.clone();
            match i {
                0 => other.plane = SamplePlane::RetinexL0,
                1 => other.best_struct_ratio += 0.001,
                2 => other.best_corner_ratio += 0.001,
                3 => other.best_hom.as_mut().unwrap().rect_to_img[4] += f64::EPSILON * 64.,
                4 => other.best_align_corr = Some(((2., 1.), (5., 8.))),
                5 => other.tried_lattice_chart = true,
                6 => other.recorded_eval = false,
                7 => other.golay_locked = true,
                8 => other.collinear_seed = Some((0.1, p.est_version, [(1., 1.); 4])),
                _ => other.best_mesh_coords.push(1.),
            }
            assert!(matches!(
                v.mesh(other, promote),
                RungStepOutcome::Promote(_)
            ));
        }
        assert!(matches!(
            Visits::default().mesh(task, promote),
            RungStepOutcome::Promote(_)
        ));
    }

    #[test]
    fn alternate_roles_are_not_refined_twice_or_silently_replaced() {
        let p = pose();
        let mut task = HypothesisTask::new(
            HypothesisKind::ThreeFinder(p),
            SamplePlane::RawL0,
            "probe",
            1,
            true,
            0.8,
        );
        let gray = vec![200; 128 * 128];
        let _ = resolve(&mut task, &gray, 128, 128);
        let alt = ThreeFinderPose {
            tl: p.tr,
            tr: p.bl,
            bl: p.tl,
            ..p
        };
        let mut trial = alternative(&task, alt);
        assert!(resolve(&mut trial, &gray, 128, 128).is_none());
        assert!(matches!(trial.kind,HypothesisKind::ThreeFinder(actual) if actual==alt));
    }
}
