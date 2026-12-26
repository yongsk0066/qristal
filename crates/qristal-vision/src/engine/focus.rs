//! Propose a bounded search window from connected two-directional ink.
//! The proposal never excludes observations elsewhere on the sensor.
use super::*;
use alloc::vec;
const CELL: usize = 32;

use qristal_trace::SearchWindow;
#[inline]
fn density(gray: &[u8], w: usize, s: usize) -> f32 {
    // det / trace of a strided structure tensor. Isolated straight
    // edges have very little energy in the second direction.
    let (mut xx, mut yy, mut xy) = (0i32, 0i32, 0i32);
    for k in (2..CELL).step_by(4) {
        let i = s + k * w;
        let r = &gray[i..i + CELL];
        let above = &gray[i - 2 * w..i - 2 * w + CELL];
        let below = &gray[i + w..i + w + CELL];
        for j in (2..CELL).step_by(4) {
            let gx = i32::from(r[j + 1]) - i32::from(r[j - 2]);
            let gy = i32::from(below[j]) - i32::from(above[j]);
            xx += gx * gx;
            xy += gx * gy;
            yy += gy * gy;
        }
    }
    let (a, b, d) = (xx as f32, xy as f32, yy as f32);
    ((a * d - b * b) / (a + d + 1.)).max(0.)
}

fn region(gray: &[u8], w: usize, h: usize, budget: &BudgetTracker<'_>) -> Option<[usize; 4]> {
    let cw = w / CELL;
    let ch = h / CELL;
    if cw < 6 || ch < 6 || w.checked_mul(h) != Some(gray.len()) {
        return None;
    }
    let mut values = vec![0.; cw * ch];
    let mut peak = 0f32;
    let mut start = 0;
    for y in 0..ch {
        if y % 6 == 0 && !budget.can_afford_us(550) {
            return None;
        }
        for x in 0..cw {
            let e = density(gray, w, CELL * (y * w + x));
            values[y * cw + x] = e;
            if e > peak {
                peak = e;
                start = y * cw + x
            }
        }
    }
    if peak < 1600. {
        return None;
    }
    let mut sample = values.clone();
    let bg = *sample
        .select_nth_unstable_by(values.len() / 2, f32::total_cmp)
        .1;
    if peak < bg * 3. {
        return None;
    }
    let level = bg + (peak - bg) * 0.07;
    let total = values.iter().map(|&x| (x - level).max(0.)).sum::<f32>();
    let mut stack = vec![start];
    let mut seen = vec![false; values.len()];
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (cw, 0, ch, 0);
    let mut weight = 0.;
    let mut area = 0;
    while let Some(i) = stack.pop() {
        if seen[i] {
            continue;
        }
        seen[i] = true;
        if values[i] < level {
            continue;
        }
        let (x, y) = (i % cw, i / cw);
        weight += values[i] - level;
        area += 1;
        xmin = xmin.min(x);
        ymin = ymin.min(y);
        xmax = xmax.max(x);
        ymax = ymax.max(y);
        for v in y.saturating_sub(1)..=(y + 1).min(ch - 1) {
            for u in x.saturating_sub(1)..=(x + 1).min(cw - 1) {
                let k = v * cw + u;
                if !seen[k] {
                    stack.push(k);
                }
            }
        }
    }
    if area < 3 || weight < 0.25 * total {
        return None;
    }
    let dx = xmax + 1 - xmin;
    let dy = ymax + 1 - ymin;
    if dx > dy * 3 || dy > dx * 3 {
        return None;
    }
    let margin = 2 + dx.max(dy) / 9;
    let x = xmin.saturating_sub(margin) * CELL;
    let y = ymin.saturating_sub(margin) * CELL;
    let rw = ((xmax + 1 + margin) * CELL).min(w) - x;
    let rh = ((ymax + 1 + margin) * CELL).min(h) - y;
    if rw * rh * 5 > w * h * 4 {
        return Some([0, 0, w, h]);
    }
    Some([x, y, rw, rh])
}
/// Lift HALF-pixel-centered detections from a 2 by 2 average. Do not
/// promote a synthetic corner set or change the measured polarity.
pub(super) fn lift(f: &mut FinderObs, [left, top, _, _]: [usize; 4]) {
    let point = |(x, y): (f64, f64)| (left as f64 + 2. * x + 0.5, top as f64 + 2. * y + 0.5);
    (f.cx, f.cy) = point((f.cx, f.cy));
    f.size *= 2.;
    if let Some(q) = &mut f.corners {
        *q = q.map(point);
    }
}
struct Seeds {
    window: SearchWindow,
    observed: Vec<FinderObs>,
}

fn extract(
    plane: &[u8],
    (w, h): (usize, usize),
    rect: [usize; 4],
    grid: &mut ThresholdGrid,
    budget: &BudgetTracker<'_>,
) -> Vec<Seeds> {
    let [_, _, rw, rh] = rect;
    if rw * rh * 5 > w * h * 4 {
        return Vec::new();
    }
    let Some(view) = crate::arena_pyramid::half_window(plane, w, rect, budget) else {
        return Vec::new();
    };
    let (u, v) = (rw / 2, rh / 2);
    let mut binary = vec![255; u * v];
    if !grid.binary_until(&view, u, l0_tile_size(u, v), &mut binary, Some(budget)) {
        return Vec::new();
    }
    let mut result = Vec::new();
    // Connectivity of white holes and dark ink differ. Reuse the same
    // threshold map, with one partition per foreground convention.
    for closed in [false, true] {
        if !result.is_empty() {
            break;
        }
        let mut tmp = Vec::new();
        let mut aux = Vec::new();
        let mut expanded = Vec::new();
        for inverted in [false, true] {
            if !budget.can_afford_us(950) {
                break;
            }
            if inverted {
                invert_u8_in_place(&mut binary);
            }
            let components = if closed {
                expanded.resize(u * v, 0);
                morph_close_dark(&binary, &mut tmp, &mut aux, &mut expanded, u, v, 1);
                &expanded
            } else {
                &binary
            };
            let mut observed = CCL.with_borrow_mut(|ccl| {
                let n = ccl.detect_partition(components, u, v, false, Some(budget));
                combine_finder_evidence(&ccl.output_slice()[..n * 12], &[], &[], u8::from(inverted))
            });
            if inverted {
                invert_u8_in_place(&mut binary);
            }
            observed.retain(|f| f.corners.is_some() && f.score >= 0.70);
            if observed.len() < 2 {
                continue;
            }
            for f in &mut observed {
                lift(f, rect);
            }
            result.push(Seeds {
                window: SearchWindow {
                    plane: [w, h],
                    rect,
                    stride: 2,
                    closed,
                    inverted,
                },
                observed,
            });
        }
    }
    result.sort_by_key(|s| core::cmp::Reverse(s.observed.len().min(3)));
    result
}

impl VisionEngine {
    /// Only detector work is clipped. Geometry and all LLRs use the
    /// full-size current plane. A bounded failure leaves coarser channels
    /// and the address solver in the common queue.
    pub(super) fn focus<S: TraceSink>(
        &mut self,
        (w, h): (usize, usize),
        scale: SensorScale,
        gen: u64,
        allow_landmark: bool,
        allow_continuation: bool,
        single_mode: bool,
        scene: &SceneSignature,
        accepted_l0_quads: &[[Point2f; 4]],
        budget: &BudgetTracker<'_>,
        trace: &mut S,
    ) -> Option<HitDetails> {
        let rect = region(&self.gray, w, h, budget).unwrap_or([0, 0, w, h]);
        if rect == [0, 0, w, h] && w * h < 614_400 {
            return None;
        }
        let seeds = extract(&self.gray, (w, h), rect, &mut self.grid, budget);
        let mut offer_phase = true;
        let mut triple = None;
        for Seeds { window, observed } in seeds {
            if !budget.can_afford_us(650) {
                break;
            }
            if window.inverted {
                self.ensure_inverted_gray_only(w, h);
            }
            let img = if window.inverted {
                &self.inv_gray
            } else {
                &self.gray
            };
            let plane = if window.inverted {
                SamplePlane::InvertedL0
            } else {
                SamplePlane::RawL0
            };
            let channel = if window.inverted {
                "window-inverted"
            } else {
                "window-raw"
            };
            // Only original L0 measurements are eligible as proposals
            // for registration. The next frame samples all ink again.
            let slot =
                (allow_continuation && !window.inverted).then_some(&mut self.pending_lattice);
            if let Some(hit) = observations::read_coarse_rings(
                #[cfg(feature = "observation-study")]
                self.study.as_deref(),
                Some(window),
                img,
                slot,
                &observed,
                (w, h),
                scale,
                budget,
                trace.wants_geometry(),
            ) {
                return Some(hit);
            }
            // The ring fit inspects a projective model first. Its failure
            // cannot eliminate a native R0 seed from these same L1 quads.
            if observed.len() >= 3 && budget.can_afford_us(650) {
                if let Some(pose) = select_top_three_finder_poses_with_frame_until(
                    &observed[..observed.len().min(6)],
                    Some((img, w, h)),
                    1,
                    Some(budget),
                )
                .into_iter()
                .next()
                {
                    let mut task = HypothesisTask::new(
                        HypothesisKind::ThreeFinder(pose),
                        plane,
                        channel,
                        gen.wrapping_add(87_490 + u64::from(window.inverted)),
                        allow_landmark,
                        0.81,
                    );
                    task.window = Some(Box::new(window));
                    if is_task_spatially_distinct(&task, accepted_l0_quads) {
                        self.scheduler.push_hypothesis(task);
                        if !window.inverted {
                            triple = Some((window, pose));
                        }
                    }
                }
            }
            if observed.len() == 2 && budget.can_afford_us(1800) {
                for (j, pair) in propose_two_finder_poses(&observed, img, w, h, 4)
                    .into_iter()
                    .enumerate()
                {
                    let mut task = HypothesisTask::new(
                        HypothesisKind::TwoFinder(pair),
                        plane,
                        channel,
                        gen.wrapping_add(87_500 + 2 * j as u64 + u64::from(window.inverted)),
                        false,
                        0.75 - 0.11 * j as f64,
                    );
                    task.window = Some(Box::new(window));
                    self.scheduler.push_hypothesis(task);
                }
            }
            if observed.len() >= 3 && observed[0].size >= 28. {
                offer_phase = false;
            }
        }
        if let Some((window, pose)) = triple {
            self.offer_lattice(
                pose,
                0,
                gen,
                (w, h),
                single_mode,
                allow_continuation,
                scene,
                accepted_l0_quads,
                budget,
                observations::Detector::Window(window),
            );
        }
        if rect != [0, 0, w, h] || w * h >= 614_400 {
            self.scheduler.push_channel_for_pixels(
                SensorChannel::SignedBoundary(rect),
                if rect == [0, 0, w, h] { 0.25 } else { 0.81 },
                w * h,
            );
        }
        if offer_phase {
            self.scheduler
                .push_channel_for_pixels(SensorChannel::CarrierPhase(rect), 0.72, w * h);
        }
        None
    }
}

pub(super) fn carrier(
    gray: &[u8],
    dims: (usize, usize),
    rect: [usize; 4],
    scale: SensorScale,
    budget: &BudgetTracker<'_>,
    retain: bool,
) -> Option<HitDetails> {
    let located = crate::geometry::rings::carrier::discover(gray, dims, rect, budget, retain)?;
    let mut hit = observations::projection(located.read, scale, "carrier-phase", budget);
    hit.manifold.window = Some(located.window);
    if retain {
        hit.manifold.carrier = Some(Box::new(located.carrier));
        hit.manifold.pose_finders = observations::pose_roles(&located.finders, scale);
    }
    Some(hit)
}

pub(super) fn boundary(
    gray: &[u8],
    dims: (usize, usize),
    rect: [usize; 4],
    scale: SensorScale,
    budget: &BudgetTracker<'_>,
    retain: bool,
) -> Option<HitDetails> {
    let support = crate::geometry::rings::sides::observe(gray, dims, rect, budget, retain)?;
    let mut hit = observations::projection(support.read, scale, "signed-boundary", budget);
    if retain {
        hit.manifold.pose_finders = observations::pose_roles(&support.finders, scale);
        hit.manifold.boundary = Some(Box::new(support.evidence));
    }
    Some(hit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_hal::{BudgetPolicy, FixedClock};

    #[test]
    fn two_dimensional_structure_finds_one_interior_patch_without_using_partial_cells() {
        let clock = FixedClock(0);
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_16ms());
        let (w, h) = (701, 517);
        let mut data = vec![255; w * h];
        let scan = |pixels: &[u8]| region(pixels, w, h, &budget);
        assert!(scan(&data).is_none() && scan(&data[1..]).is_none());
        for row in data.chunks_exact_mut(w) {
            row[288..416].fill(0);
        }
        assert!(scan(&data).is_none());
        data.fill(255);
        for y in 192..320 {
            for x in 288..416 {
                data[y * w + x] = if ((x / 7) ^ (y / 7)) & 1 == 0 { 0 } else { 255 };
            }
        }
        assert_eq!(scan(&data), Some([224, 128, 256, 256]));
        for byte in &mut data {
            *byte = !*byte;
        }
        assert_eq!(scan(&data), Some([224, 128, 256, 256]));
    }

    #[test]
    fn half_pixel_lift_preserves_measured_polarity_and_optional_quad() {
        let mut f = FinderObs {
            cx: 7.,
            cy: 8.25,
            score: 0.8,
            size: 10.,
            run_confirmed: true,
            polarity: 1,
            corners: Some([(2., 3.25), (12., 3.25), (12., 13.25), (2., 13.25)]),
        };
        let mut run = f;
        run.corners = None;
        for seed in [&mut f, &mut run] {
            lift(seed, [7, 11, 33, 35]);
            assert_eq!(
                (seed.cx, seed.cy, seed.size, seed.polarity),
                (21.5, 28., 20., 1)
            );
        }
        assert!(run.corners.is_none());
        assert_eq!(f.corners.unwrap()[2], (31.5, 38.));
    }
}
