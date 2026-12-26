//! Inverted finder measurements live only until the current frame returns.
//! A second pass on L0 can add observations but cannot replace L1 seed jobs.
use super::*;
#[derive(Default)]
pub(in crate::engine) struct Inverted {
    half: Vec<FinderObs>,
}
impl Inverted {
    fn half_view(
        gray: &[u8],
        width: usize,
        height: usize,
        gen: u64,
        budget: &BudgetTracker<'_>,
    ) -> Vec<FinderObs> {
        PYRAMID.with_borrow_mut(|pyr| {
            if !pyr.ensure_raw_octaves_until(gray, width, height, gen, Some(budget))
                || pyr.half_w < 16
                || pyr.half_h < 16
                || pyr.raw_bin_half.len() != pyr.half_w * pyr.half_h
            {
                return Vec::new();
            }
            let binary: Vec<u8> = pyr.raw_bin_half.iter().map(|b| !*b).collect();
            let mut half = harvest_single_plane_finders(&binary, pyr.half_w, pyr.half_h, 1, budget);
            // Pose ranking uses at most the first eighteen observations.
            half.truncate(18);
            for finder in &mut half {
                focus::lift(finder, [0, 0, width, height]);
            }
            half
        })
    }

    pub(in crate::engine) fn enqueue<S: TraceSink>(
        &mut self,
        engine: &mut VisionEngine,
        full: bool,
        (w, h): (usize, usize),
        tile: usize,
        gen: u64,
        allow_landmark: bool,
        scale: SensorScale,
        budget: &BudgetTracker<'_>,
        trace: &mut S,
    ) {
        let (observed, label, offset) = if full {
            if !engine.ensure_inverted(w, h, tile, budget) {
                return;
            }
            let higher = harvest_single_plane_finders(&engine.inv_bin, w, h, 1, budget);
            if higher.is_empty() {
                return;
            }
            (supplement(higher, &self.half), "inverted-l0l1", 155_000)
        } else {
            self.half = Self::half_view(&engine.gray, w, h, gen, budget);
            let high_support = self.half.iter().any(|p| p.corners.is_some());
            engine.scheduler.push_channel_for_pixels(
                SensorChannel::InvertedComplement,
                if high_support { 0.67 } else { 0.27 },
                w * h,
            );
            // f.polarity already encodes the sign of the edge. Keep the
            // original gray plane until the actual sampling task is run.
            let refined = self
                .half
                .iter()
                .map(|&f| {
                    if f.corners.is_some() {
                        f
                    } else {
                        refine_coarse_finder_on_l0(f, &engine.gray, w, h)
                    }
                })
                .collect();
            (refined, "inverted-l1", 150_000)
        };
        if trace.wants_finders() && !observed.is_empty() {
            trace.on_finders(label, &finders_to_trace(&observed, scale));
        }
        let poses = select_top_three_finder_poses_with_frame_until(
            &observed,
            Some((&engine.gray, w, h)),
            4,
            Some(budget),
        );
        for (i, pose) in poses.into_iter().enumerate() {
            engine.scheduler.push_hypothesis(HypothesisTask::new(
                HypothesisKind::ThreeFinder(pose),
                SamplePlane::InvertedL0,
                label,
                gen.wrapping_add(offset + i as u64 * 23),
                allow_landmark,
                0.74 - i as f64 * 0.06,
            ));
        }
    }
}

/// Keep distinct scales and corner measurements even for concentric
/// patterns. Equivalence requires all inputs of this observation to agree.
/// The downstream top-k is a ranking decision, never an identity test.
fn supplement(mut full: Vec<FinderObs>, half: &[FinderObs]) -> Vec<FinderObs> {
    for f in half {
        if !full.contains(f) {
            full.push(*f);
        }
    }
    full.sort_by(|a, b| {
        b.corners
            .is_some()
            .cmp(&a.corners.is_some())
            .then(b.run_confirmed.cmp(&a.run_confirmed))
            .then(b.score.total_cmp(&a.score))
    });
    full.truncate(18);
    full
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn concentric_runs_cannot_remove_larger_measured_rings() {
        let make = |x: f64, size: f64| FinderObs {
            cx: x,
            cy: 60.,
            corners: None,
            size,
            score: 0.8,
            run_confirmed: true,
            polarity: 1,
        };
        let mut ring = make(62., 48.);
        ring.corners = Some([(38., 36.), (86., 36.), (86., 84.), (38., 84.)]);
        let mut low = ring;
        low.corners.as_mut().unwrap()[2].0 -= 0.5;
        let multiple = supplement(vec![make(63., 12.), low], &[ring, low, ring]);
        assert_eq!(multiple.len(), 3);
        assert!(multiple.contains(&ring) && multiple.contains(&low));
        assert!(
            supplement((0..40).map(|i| make(i as f64, 10.)).collect(), &[ring]).contains(&ring)
        );
    }
}
