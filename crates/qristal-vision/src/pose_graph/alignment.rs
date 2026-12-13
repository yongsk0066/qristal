//! Alignment rings from the same run partition used for the finders.
//! Dark 8-connectivity and light 4-connectivity are intentionally dual.
//! Raster order is preserved within each colour, including equal-cost rings.
use crate::finder_ccl::{components::Partition, convex_hull, reduce_hull_to_quad, Pt, CCL};
use qristal_hal::BudgetTracker;

pub(super) type Ring = (f64, f64, f64, [(f64, f64); 4]);

/// A cancelled observation is distinct from a completed pass with no rings.
/// Only the ring geometry survives the borrow of the shared CCL workspace.
pub(super) fn detect(
    binary: &[u8],
    width: usize,
    height: usize,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<Vec<Ring>> {
    if width < 16 || height < 16 || binary.len() < width.saturating_mul(height) {
        return Some(Vec::new());
    }
    if budget.is_some_and(|b| !b.can_afford_us(200)) {
        return None;
    }
    CCL.with_borrow_mut(|ccl| {
        if !ccl.partition.build(binary, width, height, true, budget) {
            return None;
        }
        extract(&ccl.partition, binary, width, height, budget)
    })
}

fn extract(
    part: &Partition,
    binary: &[u8],
    width: usize,
    height: usize,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<Vec<Ring>> {
    let expired = || budget.is_some_and(|b| !b.has_time_budget());
    let labels = &part.labels;
    let regions = &part.regions;
    // Each candidate is a compact dark core surrounded by a sealed light
    // separator. Its outer dark ring can merge with adjacent data modules.
    let max_mod = (width.min(height) as f64 * 0.14).max(4.0);
    let mut best_for_sep: Vec<(usize, f64)> = vec![(0, f64::INFINITY); regions.len()];
    for (core_id, &core) in regions.iter().enumerate().skip(1) {
        if core_id % 128 == 0 && expired() {
            return None;
        }
        if !core.dark || core.border || core.area < 3 {
            continue;
        }
        let cbw = (core.max_x - core.min_x + 1) as f64;
        let cbh = (core.max_y - core.min_y + 1) as f64;
        if cbw.max(cbh) > max_mod * 2.2 || cbw.max(cbh) / cbw.min(cbh).max(1.0) > 2.6 {
            continue;
        }
        if f64::from(core.area) < 0.36 * cbw * cbh {
            continue;
        }
        let acx = core.sum_x / f64::from(core.area);
        let acy = core.sum_y / f64::from(core.area);
        let sx = acx.round().clamp(1.0, (width - 2) as f64) as isize;
        let sy = acy.round().clamp(1.0, (height - 2) as f64) as isize;
        if labels[sy as usize * width + sx as usize] != core_id as u32 {
            continue;
        }

        // Cast 4 orthogonal rays: `core_id` -> single white `sep_id` -> single dark `ring_id != core_id`
        let max_ray = ((cbw.max(cbh) * 3.6).ceil() as isize).max(6);
        let mut sep_hits = [0u32; 4];
        let mut ring_hits = [0u32; 4];
        for (di, &(dx, dy)) in [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)]
            .iter()
            .enumerate()
        {
            let mut state = 0u8; // 0 = in core, 1 = in white sep
            for step in 1..=max_ray {
                let nx = sx + dx * step;
                let ny = sy + dy * step;
                if nx <= 0 || ny <= 0 || nx >= (width - 1) as isize || ny >= (height - 1) as isize {
                    break;
                }
                let idx = ny as usize * width + nx as usize;
                let id = labels[idx];
                let (dl, wl) = if binary[idx] == 0 { (id, 0) } else { (0, id) };
                if state == 0 {
                    if dl != core_id as u32 {
                        if wl != 0 {
                            sep_hits[di] = wl;
                            state = 1;
                        } else {
                            break;
                        }
                    }
                } else if wl != sep_hits[di] {
                    if dl != 0 && dl != core_id as u32 {
                        ring_hits[di] = dl;
                    }
                    break;
                }
            }
        }
        let sep_id = sep_hits[0];
        if sep_id == 0 || sep_hits.iter().any(|&h| h != sep_id) {
            continue;
        }
        let sep = regions[sep_id as usize];
        if sep.border
            || sep.min_x >= core.min_x
            || sep.max_x <= core.max_x
            || sep.min_y >= core.min_y
            || sep.max_y <= core.max_y
        {
            continue;
        }
        // Require >= 3 of 4 orthogonal rays to hit the same enclosing dark `ring_id`
        let mut ring_ok = false;
        for &rh in &ring_hits {
            if rh != 0 && ring_hits.iter().filter(|&&x| x == rh).count() >= 3 {
                ring_ok = true;
                break;
            }
        }
        if !ring_ok {
            continue;
        }

        let total_3x3 = f64::from(sep.area + core.area);
        let ratio = total_3x3 / f64::from(core.area);
        if !(4.0..=19.5).contains(&ratio) {
            continue;
        }
        let mod_est = (total_3x3 / 9.0).sqrt();
        if !(1.8..=max_mod).contains(&mod_est) {
            continue;
        }
        let sbw = (sep.max_x - sep.min_x + 1) as f64;
        let sbh = (sep.max_y - sep.min_y + 1) as f64;
        if sbw.max(sbh) / sbw.min(sbh).max(1.0) > 2.4 {
            continue;
        }
        let scx = (sep.sum_x + core.sum_x) / total_3x3;
        let scy = (sep.sum_y + core.sum_y) / total_3x3;
        let conc = (acx - scx).hypot(acy - scy);
        if conc > 0.60 * mod_est {
            continue;
        }
        // Check 8-point `5x5` outer dark ring perimeter (`r = 2.0 * mod_est`) to separate true
        // Annex E `5x5` alignment patterns (`16/16` dark outer ring) from random `1x1`-in-`3x3` data pockets!
        let mut outer_dark = 0usize;
        let r2 = 2.0 * mod_est;
        for &(ox, oy) in &[
            (r2, 0.0),
            (-r2, 0.0),
            (0.0, r2),
            (0.0, -r2),
            (r2 * 0.85, r2 * 0.85),
            (-r2 * 0.85, r2 * 0.85),
            (r2 * 0.85, -r2 * 0.85),
            (-r2 * 0.85, -r2 * 0.85),
        ] {
            let px = (scx + ox).round() as isize;
            let py = (scy + oy).round() as isize;
            if px >= 0
                && py >= 0
                && px < width as isize
                && py < height as isize
                && binary[py as usize * width + px as usize] == 0
            {
                outer_dark += 1;
            }
        }
        if outer_dark < 5 {
            continue;
        }
        let ring_pen = (8 - outer_dark) as f64 * 0.45;
        let cost = (ratio / 9.0).ln().abs() + conc / mod_est + ring_pen;
        if cost < best_for_sep[sep_id as usize].1 {
            best_for_sep[sep_id as usize] = (core_id, cost);
        }
    }

    let mut results: Vec<(f64, Ring)> = Vec::new();
    let mut boundary: Vec<Pt> = Vec::new();
    for (sep_idx, &(core_id, base_cost)) in best_for_sep.iter().enumerate() {
        if sep_idx % 256 == 0 && expired() {
            return None;
        }
        if core_id == 0 {
            continue;
        }
        let sep = regions[sep_idx];
        let core = regions[core_id];
        let sep_u32 = sep_idx as u32;
        boundary.clear();
        let min_x = sep.min_x as usize;
        let max_x = sep.max_x as usize;
        let min_y = sep.min_y as usize;
        let max_y = sep.max_y as usize;
        for y in min_y..=max_y {
            if y % 32 == 0 && expired() {
                return None;
            }
            let row = y * width;
            for x in min_x..=max_x {
                let idx = row + x;
                if labels[idx] != sep_u32 {
                    continue;
                }
                if labels[idx - 1] != sep_u32
                    || labels[idx + 1] != sep_u32
                    || labels[idx - width] != sep_u32
                    || labels[idx + width] != sep_u32
                {
                    boundary.push(Pt {
                        x: x as f64,
                        y: y as f64,
                    });
                }
            }
        }
        let hull = convex_hull(&mut boundary);
        let Some(mut quad) = reduce_hull_to_quad(hull) else {
            continue;
        };
        let mut area2 = 0.0;
        let mut edge_sum = 0.0;
        let mut min_edge = f64::INFINITY;
        let mut max_edge = 0.0_f64;
        for i in 0..4 {
            let p = quad[i];
            let q = quad[(i + 1) % 4];
            area2 += p.x * q.y - q.x * p.y;
            let len = (q.x - p.x).hypot(q.y - p.y);
            min_edge = min_edge.min(len);
            max_edge = max_edge.max(len);
            edge_sum += len;
        }
        let quad_area = 0.5 * area2.abs();
        if quad_area < 6.0 || max_edge < 1e-6 || min_edge < 0.35 * max_edge {
            continue;
        }
        let total_3x3 = f64::from(sep.area + core.area);
        let expanded_area = quad_area + 0.5 * edge_sum + 1.0;
        let fill = total_3x3 / expanded_area;
        if !(0.48..=1.24).contains(&fill) {
            continue;
        }
        let cx = 0.5 * (core.sum_x / f64::from(core.area) + (sep.sum_x + core.sum_x) / total_3x3);
        let cy = 0.5 * (core.sum_y / f64::from(core.area) + (sep.sum_y + core.sum_y) / total_3x3);
        for corner in &mut quad {
            let dx = corner.x - cx;
            let dy = corner.y - cy;
            let d = dx.hypot(dy);
            if d > 1e-6 {
                corner.x += (dx / d) * 0.5;
                corner.y += (dy / d) * 0.5;
            }
        }
        let mod_est = (total_3x3 / 9.0).sqrt();
        let out_quad = [
            (quad[0].x, quad[0].y),
            (quad[1].x, quad[1].y),
            (quad[2].x, quad[2].y),
            (quad[3].x, quad[3].y),
        ];
        results.push((base_cost + (fill - 1.0).abs(), (cx, cy, mod_est, out_quad)));
    }

    results.sort_by(|a, b| a.0.total_cmp(&b.0));
    Some(results.into_iter().map(|(_, v)| v).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_hal::{BudgetPolicy, FixedClock};
    #[test]
    fn cancellation_is_not_evidence_of_an_empty_plane() {
        let side = 101usize;
        let mut pixels = vec![255; side * side];
        for (cx, cy) in [(25usize, 29usize), (75, 71)] {
            for y in cy - 12..=cy + 12 {
                for x in cx - 12..=cx + 12 {
                    if !(3..=7).contains(&x.abs_diff(cx).max(y.abs_diff(cy))) {
                        pixels[y * side + x] = 0;
                    }
                }
            }
        }
        let first = detect(&pixels, side, side, None).unwrap();
        assert_eq!(first.len(), 2);
        assert_eq!((first[0].0, first[0].1), (25., 29.));
        assert_eq!((first[1].0, first[1].1), (75., 71.));
        let flag = std::sync::atomic::AtomicBool::new(true);
        let stop =
            BudgetTracker::with_abort(&FixedClock(0), BudgetPolicy::realtime_42ms(), Some(&flag));
        assert!(detect(&pixels, side, side, Some(&stop)).is_none());
        assert_eq!(detect(&[255; 101 * 101], side, side, None), Some(vec![]));
        assert_eq!(detect(&pixels, side, side, None).unwrap(), first);
    }
}
