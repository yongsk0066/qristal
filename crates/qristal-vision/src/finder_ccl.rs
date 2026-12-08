use std::cell::RefCell;

const MAX_CANDIDATES: usize = 256;
pub const RECORD_STRIDE: usize = 12;

#[derive(Clone, Copy)]
struct Component {
    area: u32,
    sum_x: f64,
    sum_y: f64,
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Pt {
    pub(crate) x: f64,
    pub(crate) y: f64,
}

#[derive(Default)]
pub struct CclDetector {
    width: usize,
    height: usize,
    binary: Vec<u8>,
    labels: Vec<u32>,
    parent: Vec<u32>,
    pub(crate) output: Vec<f64>,
}

#[inline]
pub(crate) fn find_root(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        let gp = parent[p as usize];
        parent[x as usize] = gp;
        x = gp;
    }
    x
}

#[inline]
pub(crate) fn union_roots(parent: &mut [u32], a: u32, b: u32) -> u32 {
    let ra = find_root(parent, a);
    let rb = find_root(parent, b);
    if ra == rb {
        return ra;
    }
    if ra < rb {
        parent[rb as usize] = ra;
        ra
    } else {
        parent[ra as usize] = rb;
        rb
    }
}

#[inline]
fn cross2(o: Pt, a: Pt, b: Pt) -> f64 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

pub(crate) fn convex_hull(points: &mut [Pt]) -> Vec<Pt> {
    if points.len() <= 3 {
        return points.to_vec();
    }
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    let mut lower: Vec<Pt> = Vec::with_capacity(points.len());
    for &p in points.iter() {
        while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<Pt> = Vec::with_capacity(points.len());
    for &p in points.iter().rev() {
        while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

pub(crate) fn reduce_hull_to_quad(mut hull: Vec<Pt>) -> Option<[Pt; 4]> {
    if hull.len() < 4 {
        return None;
    }
    while hull.len() > 4 {
        let n = hull.len();
        let mut min_idx = 0usize;
        let mut min_area2 = f64::INFINITY;
        for i in 0..n {
            let prev = hull[(i + n - 1) % n];
            let curr = hull[i];
            let next = hull[(i + 1) % n];
            let area2 = cross2(prev, curr, next).abs();
            if area2 < min_area2 {
                min_area2 = area2;
                min_idx = i;
            }
        }
        hull.remove(min_idx);
    }
    Some([hull[0], hull[1], hull[2], hull[3]])
}

fn diagonal_intersection(q: [Pt; 4]) -> Option<Pt> {
    let (a, c, b, d) = (q[0], q[2], q[1], q[3]);
    let r = Pt {
        x: c.x - a.x,
        y: c.y - a.y,
    };
    let s = Pt {
        x: d.x - b.x,
        y: d.y - b.y,
    };
    let denom = r.x * s.y - r.y * s.x;
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = ((b.x - a.x) * s.y - (b.y - a.y) * s.x) / denom;
    Some(Pt {
        x: a.x + t * r.x,
        y: a.y + t * r.y,
    })
}

impl CclDetector {
    pub fn prepare(&mut self, width: usize, height: usize) -> bool {
        let Some(pixels) = width.checked_mul(height) else {
            return false;
        };
        if pixels == 0 || pixels > 4096 * 2400 || width > 4096 || height > 4096 {
            return false;
        }
        self.width = width;
        self.height = height;
        self.binary.resize(pixels, 255);
        true
    }

    pub fn detect_on(&mut self, binary: &[u8], width: usize, height: usize) -> usize {
        let pixels = width * height;
        if width < 7 || height < 7 || binary.len() < pixels {
            self.output.clear();
            return 0;
        }
        self.labels.resize(pixels, 0);
        self.labels.fill(0);
        self.parent.clear();
        self.parent.push(0);

        // Pass 1: 8-connected labeling of dark (0) pixels.
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let idx = row + x;
                if binary[idx] != 0 {
                    continue;
                }
                let mut best = 0u32;
                let mut merge = |neighbor: u32, parent: &mut Vec<u32>| {
                    if neighbor == 0 {
                        return;
                    }
                    let root = find_root(parent, neighbor);
                    if best == 0 {
                        best = root;
                    } else if best != root {
                        best = union_roots(parent, best, root);
                    }
                };
                if y > 0 {
                    let prev_row = row - width;
                    if x > 0 {
                        merge(self.labels[prev_row + x - 1], &mut self.parent);
                    }
                    merge(self.labels[prev_row + x], &mut self.parent);
                    if x + 1 < width {
                        merge(self.labels[prev_row + x + 1], &mut self.parent);
                    }
                }
                if x > 0 {
                    merge(self.labels[idx - 1], &mut self.parent);
                }
                if best == 0 {
                    let next = self.parent.len() as u32;
                    self.parent.push(next);
                    self.labels[idx] = next;
                } else {
                    self.labels[idx] = best;
                }
            }
        }

        // Compact canonical labels 1..=comp_count.
        let mut remap = vec![0u32; self.parent.len()];
        let mut comp_count = 0usize;
        for i in 1..self.parent.len() {
            let root = find_root(&mut self.parent, i as u32) as usize;
            if remap[root] == 0 {
                comp_count += 1;
                remap[root] = comp_count as u32;
            }
            remap[i] = remap[root];
        }

        if comp_count < 2 {
            self.output.clear();
            return 0;
        }

        let mut comps = vec![
            Component {
                area: 0,
                sum_x: 0.0,
                sum_y: 0.0,
                min_x: u32::MAX,
                min_y: u32::MAX,
                max_x: 0,
                max_y: 0,
            };
            comp_count + 1
        ];

        // Pass 2: relabel + accumulate Paper §3.2 raw moments M00, M10, M01 and bbox.
        for y in 0..height {
            let row = y * width;
            let yf = y as f64;
            let yu = y as u32;
            for x in 0..width {
                let idx = row + x;
                let raw = self.labels[idx];
                if raw == 0 {
                    continue;
                }
                let id = remap[raw as usize];
                self.labels[idx] = id;
                let c = &mut comps[id as usize];
                let xu = x as u32;
                c.area += 1;
                c.sum_x += x as f64;
                c.sum_y += yf;
                if xu < c.min_x {
                    c.min_x = xu;
                }
                if xu > c.max_x {
                    c.max_x = xu;
                }
                if yu < c.min_y {
                    c.min_y = yu;
                }
                if yu > c.max_y {
                    c.max_y = yu;
                }
            }
        }

        // Paper §3.2 Eq. (4): find concentric dark core R_A inside dark outer frame R_C
        // via O(1) 4-directional ray casts from each solid core centroid.
        let min_dim = width.min(height) as f64;
        let max_outer_side = (min_dim * 0.72).max(16.0);
        let mut best_core_for_outer: Vec<(u32, f64)> = vec![(0, -1.0); comp_count + 1];

        for core_id in 1..=comp_count {
            let a = comps[core_id];
            if a.area < 4 {
                continue;
            }
            let a_bw = (a.max_x - a.min_x + 1) as f64;
            let a_bh = (a.max_y - a.min_y + 1) as f64;
            let a_max = a_bw.max(a_bh);
            let a_min = a_bw.min(a_bh);
            if a_max > max_outer_side * 0.55 || a_min < 2.0 || a_max / a_min > 3.5 {
                continue;
            }
            if f64::from(a.area) < 0.38 * a_bw * a_bh {
                continue;
            }
            let acx = a.sum_x / f64::from(a.area);
            let acy = a.sum_y / f64::from(a.area);
            let sx = acx.round().clamp(0.0, (width - 1) as f64) as isize;
            let sy = acy.round().clamp(0.0, (height - 1) as f64) as isize;
            if self.labels[sy as usize * width + sx as usize] != core_id as u32 {
                continue;
            }

            let max_ray = ((a_max * 2.6).ceil() as isize).max(6);
            let dirs: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
            let mut hits = [0u32; 4];
            for (d_idx, &(dx, dy)) in dirs.iter().enumerate() {
                let mut left_core = false;
                let mut saw_white = false;
                for step in 1..=max_ray {
                    let nx = sx + dx * step;
                    let ny = sy + dy * step;
                    if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                        break;
                    }
                    let lbl = self.labels[ny as usize * width + nx as usize];
                    if !left_core {
                        if lbl != core_id as u32 {
                            left_core = true;
                            if lbl == 0 {
                                saw_white = true;
                            } else {
                                break;
                            }
                        }
                    } else if saw_white && lbl != 0 {
                        if lbl != core_id as u32 {
                            hits[d_idx] = lbl;
                        }
                        break;
                    }
                }
            }

            // Pick an outer component hit by at least 3 of 4 orthogonal rays.
            let mut outer_id = 0u32;
            for &h in &hits {
                if h == 0 {
                    continue;
                }
                let count = hits.iter().filter(|&&x| x == h).count();
                if count >= 3 {
                    outer_id = h;
                    break;
                }
            }
            if outer_id == 0 {
                continue;
            }

            let c = comps[outer_id as usize];
            if c.area < 12 {
                continue;
            }
            let c_bw = (c.max_x - c.min_x + 1) as f64;
            let c_bh = (c.max_y - c.min_y + 1) as f64;
            let c_max = c_bw.max(c_bh);
            if c_max > max_outer_side || c_bw < 5.0 || c_bh < 5.0 {
                continue;
            }
            if f64::from(c.area) >= 0.85 * c_bw * c_bh {
                continue;
            }
            if c.min_x > a.min_x || c.max_x < a.max_x || c.min_y > a.min_y || c.max_y < a.max_y {
                continue;
            }
            if a_bw >= c_bw * 0.72
                || a_bh >= c_bh * 0.72
                || a_bw < c_bw * 0.12
                || a_bh < c_bh * 0.12
                || f64::from(c.area + a.area) < 0.08 * c_bw * c_bh
            {
                continue;
            }

            let area_ratio = f64::from(c.area) / f64::from(a.area);
            if !(1.1..=6.5).contains(&area_ratio) {
                continue;
            }
            let ccx = c.sum_x / f64::from(c.area);
            let ccy = c.sum_y / f64::from(c.area);
            let center_dist = (acx - ccx).hypot(acy - ccy);
            if center_dist > 0.25 * c_max {
                continue;
            }

            let ratio_score = (-(area_ratio / (24.0 / 9.0)).ln().abs() * 1.4).exp();
            let center_score = (1.0 - center_dist / (0.25 * c_max)).max(0.0);
            let pair_score = 0.55 * ratio_score + 0.45 * center_score;
            let entry = &mut best_core_for_outer[outer_id as usize];
            if pair_score > entry.1 {
                *entry = (core_id as u32, pair_score);
            }
        }

        // Extract exact 4 outer corners via convex hull + minimum-triangle reduction.
        struct Candidate {
            cx: f64,
            cy: f64,
            size: f64,
            score: f64,
            area: u32,
            quad: [Pt; 4],
        }
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut boundary: Vec<Pt> = Vec::new();

        for (outer_idx, &(core_id, pair_score)) in best_core_for_outer.iter().enumerate() {
            if core_id == 0 {
                continue;
            }
            let a = comps[core_id as usize];
            let c = comps[outer_idx];
            let outer_label = outer_idx as u32;

            boundary.clear();
            let min_x = c.min_x as usize;
            let max_x = c.max_x as usize;
            let min_y = c.min_y as usize;
            let max_y = c.max_y as usize;
            for y in min_y..=max_y {
                let row = y * width;
                for x in min_x..=max_x {
                    let idx = row + x;
                    if self.labels[idx] != outer_label {
                        continue;
                    }
                    let on_edge = x == min_x
                        || x == max_x
                        || y == min_y
                        || y == max_y
                        || self.labels[idx - 1] != outer_label
                        || self.labels[idx + 1] != outer_label
                        || self.labels[idx - width] != outer_label
                        || self.labels[idx + width] != outer_label;
                    if on_edge {
                        boundary.push(Pt {
                            x: x as f64,
                            y: y as f64,
                        });
                    }
                }
            }

            let hull = convex_hull(&mut boundary);
            let Some(quad) = reduce_hull_to_quad(hull) else {
                continue;
            };

            let mut area2 = 0.0;
            let mut min_edge = f64::INFINITY;
            let mut max_edge = 0.0f64;
            let mut edge_sum = 0.0;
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
            if quad_area < 16.0 || max_edge < 1e-6 || min_edge < 0.25 * max_edge {
                continue;
            }
            // Account for outer 0.5px pixel-center inset when measuring discrete fill fraction.
            let expanded_area = quad_area + 0.5 * edge_sum + 1.0;
            let fill = f64::from(a.area + c.area) / expanded_area;
            if !(0.35..=1.18).contains(&fill) {
                continue;
            }

            let fill_score = (-(fill - 33.0 / 49.0).abs() * 3.0).exp();
            let score = (0.72 * pair_score + 0.28 * fill_score).clamp(0.0, 1.0);
            let fallback_center = Pt {
                x: a.sum_x / f64::from(a.area),
                y: a.sum_y / f64::from(a.area),
            };
            let diag_center = diagonal_intersection(quad).unwrap_or(fallback_center);
            let center = if (diag_center.x - fallback_center.x)
                .hypot(diag_center.y - fallback_center.y)
                <= 0.35 * max_edge
            {
                diag_center
            } else {
                fallback_center
            };
            // Expand pixel-center corners outward by 0.5px along the outward diagonal from center
            // so corners align with the white-to-black outer module boundary (matching OpenCV contours).
            let mut outer_quad = quad;
            for corner in &mut outer_quad {
                let dx = corner.x - center.x;
                let dy = corner.y - center.y;
                let d = dx.hypot(dy);
                if d > 1e-6 {
                    corner.x += (dx / d) * 0.5;
                    corner.y += (dy / d) * 0.5;
                }
            }
            let size = (edge_sum / 4.0) + 1.0;

            candidates.push(Candidate {
                cx: center.x,
                cy: center.y,
                size,
                score,
                area: a.area + c.area,
                quad: outer_quad,
            });
        }

        candidates.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.area.cmp(&a.area))
                .then_with(|| a.cy.total_cmp(&b.cy))
                .then_with(|| a.cx.total_cmp(&b.cx))
        });
        candidates.truncate(MAX_CANDIDATES);

        self.output.clear();
        self.output.reserve(candidates.len() * RECORD_STRIDE);
        for cand in &candidates {
            self.output.extend_from_slice(&[
                cand.cx,
                cand.cy,
                cand.size,
                cand.score,
                cand.quad[0].x,
                cand.quad[0].y,
                cand.quad[1].x,
                cand.quad[1].y,
                cand.quad[2].x,
                cand.quad[2].y,
                cand.quad[3].x,
                cand.quad[3].y,
            ]);
        }
        candidates.len()
    }
    pub fn output_slice(&self) -> &[f64] {
        &self.output
    }
}

thread_local! {
    pub static CCL: RefCell<CclDetector> = RefCell::new(CclDetector::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw_finder(buf: &mut [u8], width: usize, x0: usize, y0: usize, scale: usize) {
        for r in 0..7 {
            for c in 0..7 {
                let dark = r == 0
                    || r == 6
                    || c == 0
                    || c == 6
                    || (2..=4).contains(&r) && (2..=4).contains(&c);
                let val = if dark { 0 } else { 255 };
                for dy in 0..scale {
                    for dx in 0..scale {
                        buf[(y0 + r * scale + dy) * width + (x0 + c * scale + dx)] = val;
                    }
                }
            }
        }
    }

    #[test]
    fn detects_three_concentric_finders() {
        let (w, h) = (120, 120);
        let mut binary = vec![255u8; w * h];
        draw_finder(&mut binary, w, 10, 10, 3);
        draw_finder(&mut binary, w, 85, 10, 3);
        draw_finder(&mut binary, w, 10, 85, 3);

        let mut det = CclDetector::default();
        let count = det.detect_on(&binary, w, h);
        assert_eq!(count, 3);
        for i in 0..3 {
            let base = i * RECORD_STRIDE;
            let size = det.output[base + 2];
            let score = det.output[base + 3];
            assert!((size - 21.0).abs() < 1.5, "unexpected size {size}");
            assert!(score > 0.85, "unexpected score {score}");
        }
    }
}
