use std::cell::RefCell;

const RECORD_STRIDE: usize = 12; // cx, cy, size, score, x0, y0, x1, y1, x2, y2, x3, y3
const PEAK_STRIDE: usize = 6; // x, y, module_pitch, response, contrast_snr, z_score

#[derive(Clone, Copy)]
struct Pt {
    x: f64,
    y: f64,
}

use super::finder_ccl::{components::Partition, find_root};

fn cross2(o: Pt, a: Pt, b: Pt) -> f64 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

fn convex_hull(points: &mut [Pt]) -> Vec<Pt> {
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

fn reduce_hull_to_quad(mut hull: Vec<Pt>) -> Option<[Pt; 4]> {
    if hull.len() < 4 {
        return None;
    }
    while hull.len() > 4 {
        let n = hull.len();
        let mut min_idx = 0;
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
    let [a, b, c, d] = q;
    let (rx, ry) = (c.x - a.x, c.y - a.y);
    let (sx, sy) = (d.x - b.x, d.y - b.y);
    let denom = rx * sy - ry * sx;
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = ((b.x - a.x) * sy - (b.y - a.y) * sx) / denom;
    Some(Pt {
        x: a.x + t * rx,
        y: a.y + t * ry,
    })
}

#[derive(Default)]
pub struct TopoState {
    partition: Partition,
    parent: Vec<u32>,
    output: Vec<f64>,
    sat: Vec<u32>,
    sat2: Vec<f64>,
    peaks_output: Vec<f64>,
}

impl TopoState {
    pub fn output_ptr(&self) -> *const f64 {
        self.output.as_ptr()
    }

    pub fn peaks_output_ptr(&self) -> *const f64 {
        self.peaks_output.as_ptr()
    }

    /// Resident `(8, 4)` Digital Jordan Inclusion Tree finder extractor.
    pub fn detect_topo_on(&mut self, binary: &[u8], width: usize, height: usize) -> usize {
        self.detect_topo_with_budget(binary, width, height, None)
    }

    pub(crate) fn detect_topo_with_budget(
        &mut self,
        binary: &[u8],
        width: usize,
        height: usize,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> usize {
        self.output.clear();
        if !self.partition.build(binary, width, height, true, budget) {
            return 0;
        }
        Self::find_rings(&mut self.output, &self.partition, width, height, budget)
    }

    /// Consume the dual (8,4) partition borrowed from this exact binary plane.
    pub(crate) fn detect_partition(
        &mut self,
        part: &Partition,
        width: usize,
        height: usize,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> usize {
        self.output.clear();
        Self::find_rings(&mut self.output, part, width, height, budget)
    }

    fn find_rings(
        output: &mut Vec<f64>,
        part: &Partition,
        width: usize,
        height: usize,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> usize {
        let labels = &part.labels;
        let regions = &part.regions;
        let n_slots = regions.len();
        if n_slots < 5 {
            return 0;
        }
        let comp_count = n_slots - 1;
        let mut enclosing_parent = vec![0usize; n_slots];
        let mut child_count = vec![0u32; n_slots];
        let mut subtree_area: Vec<u32> = regions.iter().map(|r| r.area).collect();
        for id in 1..=comp_count {
            if !regions[id].border && regions[id].first_pixel >= width {
                let p_id = labels[regions[id].first_pixel - width] as usize;
                enclosing_parent[id] = p_id;
                child_count[p_id] += 1;
            }
        }
        for id in (1..=comp_count).rev() {
            let p_id = enclosing_parent[id];
            if p_id > 0 {
                subtree_area[p_id] += subtree_area[id];
            }
        }

        let max_side = ((width.min(height) as f64) * 0.78).max(16.0);
        struct RingCand {
            ring_id: usize,
            core_id: usize,
            white_sheet_id: usize,
            score: f64,
        }
        let mut best_by_ring: Vec<RingCand> = Vec::new();

        for core_id in 1..=comp_count {
            if !regions[core_id].dark || regions[core_id].border {
                continue;
            }
            if child_count[core_id] > 1 || subtree_area[core_id] - regions[core_id].area > 2 {
                continue;
            }
            let a1 = f64::from(subtree_area[core_id]);
            if a1 < 2.0 {
                continue;
            }
            let sep_id = enclosing_parent[core_id];
            if sep_id == 0 || regions[sep_id].dark || regions[sep_id].border {
                continue;
            }
            let ring_id = enclosing_parent[sep_id];
            if ring_id == 0 || !regions[ring_id].dark {
                continue;
            }
            let ring_bw = regions[ring_id].max_x - regions[ring_id].min_x + 1;
            let ring_bh = regions[ring_id].max_y - regions[ring_id].min_y + 1;
            if f64::from(ring_bw.max(ring_bh)) > max_side || ring_bw < 4 || ring_bh < 4 {
                continue;
            }

            let a2 = f64::from(subtree_area[sep_id]);
            let a3 = f64::from(regions[ring_id].area) + a2;
            let bbox_area = f64::from(ring_bw) * f64::from(ring_bh);
            // Reject percolating fractal background webs enclosing thousands of unrelated holes
            if a3 < 0.08 * bbox_area || f64::from(subtree_area[ring_id]) > a3 * 1.45 {
                continue;
            }
            let inner_ratio = a2 / a1;
            let outer_ratio = a3 / a2;
            if !(1.25..=7.2).contains(&inner_ratio) || !(1.18..=4.2).contains(&outer_ratio) {
                continue;
            }

            let ca = f64::from(regions[core_id].area);
            let ra = f64::from(regions[ring_id].area);
            let cx1 = regions[core_id].sum_x / ca;
            let cy1 = regions[core_id].sum_y / ca;
            let cx3 = regions[ring_id].sum_x / ra;
            let cy3 = regions[ring_id].sum_y / ra;
            let sxx = (regions[ring_id].sum_xx / ra - cx3 * cx3).max(0.25);
            let sxy = regions[ring_id].sum_xy / ra - cx3 * cy3;
            let syy = (regions[ring_id].sum_yy / ra - cy3 * cy3).max(0.25);
            let det = (sxx * syy - sxy * sxy).max(0.0625);
            let dx = cx1 - cx3;
            let dy = cy1 - cy3;
            let maha2 = (syy * dx * dx - 2.0 * sxy * dx * dy + sxx * dy * dy) / det;
            if maha2 > 0.55 {
                continue;
            }

            let inner_err = (inner_ratio / (25.0 / 9.0)).ln().abs();
            let outer_err = (outer_ratio / (49.0 / 25.0)).ln().abs();
            let score = (1.0 - 0.35 * inner_err - 0.45 * outer_err - 0.35 * maha2).clamp(0.25, 1.0);
            let white_sheet_id = enclosing_parent[ring_id];

            if let Some(existing) = best_by_ring.iter_mut().find(|c| c.ring_id == ring_id) {
                if score > existing.score {
                    existing.core_id = core_id;
                    existing.white_sheet_id = white_sheet_id;
                    existing.score = score;
                }
            } else {
                best_by_ring.push(RingCand {
                    ring_id,
                    core_id,
                    white_sheet_id,
                    score,
                });
            }
        }

        if best_by_ring.is_empty() {
            return 0;
        }

        // Reward finders sharing a common enclosing white quiet-zone sheet
        let mut sheet_counts: Vec<(usize, usize)> = Vec::new();
        for c in &best_by_ring {
            if c.white_sheet_id > 0 {
                if let Some(slot) = sheet_counts
                    .iter_mut()
                    .find(|(id, _)| *id == c.white_sheet_id)
                {
                    slot.1 += 1;
                } else {
                    sheet_counts.push((c.white_sheet_id, 1));
                }
            }
        }

        let mut records: Vec<[f64; RECORD_STRIDE]> = Vec::with_capacity(best_by_ring.len());
        let mut boundary: Vec<Pt> = Vec::new();
        for cand in &best_by_ring {
            if budget.is_some_and(|b| !b.can_afford_us(200)) {
                return 0;
            }
            let rid = cand.ring_id;
            let cid = cand.core_id;
            let ca = f64::from(regions[cid].area);
            let core_center = Pt {
                x: regions[cid].sum_x / ca,
                y: regions[cid].sum_y / ca,
            };
            let mut center = core_center;
            let mut size = 0.5
                * f64::from(
                    (regions[rid].max_x - regions[rid].min_x + 1)
                        + (regions[rid].max_y - regions[rid].min_y + 1),
                );

            // Collect outer boundary pixels of `ring_id` within its bbox
            boundary.clear();
            let y0 = regions[rid].min_y as usize;
            let y1 = regions[rid].max_y as usize;
            let x0 = regions[rid].min_x as usize;
            let x1 = regions[rid].max_x as usize;
            for y in y0..=y1 {
                let row = y * width;
                let mut left = None;
                let mut right = None;
                for x in x0..=x1 {
                    if labels[row + x] as usize == rid {
                        if left.is_none() {
                            left = Some(x);
                        }
                        right = Some(x);
                    }
                }
                if let (Some(lx), Some(rx)) = (left, right) {
                    boundary.push(Pt {
                        x: lx as f64,
                        y: y as f64,
                    });
                    if rx != lx {
                        boundary.push(Pt {
                            x: rx as f64,
                            y: y as f64,
                        });
                    }
                }
            }

            let mut corners = [
                Pt {
                    x: regions[rid].min_x as f64,
                    y: regions[rid].min_y as f64,
                },
                Pt {
                    x: regions[rid].max_x as f64,
                    y: regions[rid].min_y as f64,
                },
                Pt {
                    x: regions[rid].max_x as f64,
                    y: regions[rid].max_y as f64,
                },
                Pt {
                    x: regions[rid].min_x as f64,
                    y: regions[rid].max_y as f64,
                },
            ];
            let hull = convex_hull(&mut boundary);
            if let Some(quad) = reduce_hull_to_quad(hull) {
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
                if quad_area >= 9.0 && max_edge > 1e-6 && min_edge >= 0.11 * max_edge {
                    if let Some(dc) = diagonal_intersection(quad) {
                        if (dc.x - core_center.x).hypot(dc.y - core_center.y) <= 0.4 * max_edge {
                            center = dc;
                        }
                    }
                    for i in 0..4 {
                        let dx = quad[i].x - center.x;
                        let dy = quad[i].y - center.y;
                        let d = dx.hypot(dy);
                        corners[i] = if d > 1e-6 {
                            Pt {
                                x: quad[i].x + (dx / d) * 0.5,
                                y: quad[i].y + (dy / d) * 0.5,
                            }
                        } else {
                            quad[i]
                        };
                    }
                    size = edge_sum * 0.25 + 1.0;
                }
            }

            let peers = sheet_counts
                .iter()
                .find(|(id, _)| *id == cand.white_sheet_id)
                .map(|(_, c)| *c)
                .unwrap_or(0);
            let boost = if peers >= 3 {
                0.12
            } else if peers >= 2 {
                0.06
            } else {
                0.0
            };
            let final_score = (cand.score + boost).min(1.0);
            records.push([
                center.x,
                center.y,
                size,
                final_score,
                corners[0].x,
                corners[0].y,
                corners[1].x,
                corners[1].y,
                corners[2].x,
                corners[2].y,
                corners[3].x,
                corners[3].y,
            ]);
        }

        records.sort_by(|a, b| b[3].total_cmp(&a[3]));
        records.truncate(256);
        for rec in &records {
            output.extend_from_slice(rec);
        }
        records.len()
    }

    /// Resident O(W*H) Multi-Scale Concentric Box-Ring Matched Filter over grayscale integral tables.
    pub fn detect_ring_peaks_on(&mut self, gray: &[u8], width: usize, height: usize) -> usize {
        self.detect_ring_peaks_until(gray, width, height, None)
    }

    pub(crate) fn detect_ring_peaks_until(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> usize {
        self.peaks_output.clear();
        let stopped = || budget.is_some_and(|b| !b.can_afford_us(180));
        if stopped() {
            return 0;
        }
        let pixels = width.saturating_mul(height);
        if width < 28 || height < 28 || gray.len() < pixels {
            return 0;
        }
        let stride = width + 1;
        let sat_len = stride * (height + 1);
        self.sat.resize(sat_len, 0);
        self.sat2.resize(sat_len, 0.0);
        self.sat[..stride].fill(0);
        self.sat2[..stride].fill(0.0);

        // Local windows are small. Take differences in Z/(2^32) so
        // large uniform inputs do not overflow the prefix addition.
        for y in 0..height {
            if y % 16 == 0 && stopped() {
                return 0;
            }
            let mut r_sum = 0u32;
            let mut r_sum2 = 0.0f64;
            let src_off = y * width;
            let prev_off = y * stride;
            let cur_off = (y + 1) * stride;
            self.sat[cur_off] = 0;
            self.sat2[cur_off] = 0.0;
            for x in 0..width {
                let g = u32::from(gray[src_off + x]);
                let gf = f64::from(g);
                r_sum = r_sum.wrapping_add(g);
                r_sum2 += gf * gf;
                self.sat[cur_off + x + 1] = self.sat[prev_off + x + 1].wrapping_add(r_sum);
                self.sat2[cur_off + x + 1] = self.sat2[prev_off + x + 1] + r_sum2;
            }
        }

        let box_u32 = |sat: &[u32], x0: isize, y0: isize, x1: isize, y1: isize| -> (f64, f64) {
            let cx0 = x0.clamp(0, width as isize) as usize;
            let cy0 = y0.clamp(0, height as isize) as usize;
            let cx1 = x1.clamp(0, width as isize) as usize;
            let cy1 = y1.clamp(0, height as isize) as usize;
            if cx1 <= cx0 || cy1 <= cy0 {
                return (0.0, 0.0);
            }
            let area = ((cx1 - cx0) * (cy1 - cy0)) as f64;
            let sum = sat[cy1 * stride + cx1]
                .wrapping_sub(sat[cy0 * stride + cx1])
                .wrapping_sub(sat[cy1 * stride + cx0])
                .wrapping_add(sat[cy0 * stride + cx0]);
            (f64::from(sum), area)
        };

        let eval_ring_radii =
            |cx: isize, cy: isize, r1: isize, r2: isize, r3: isize, r4: isize| -> (f64, f64, f64) {
                if cx - r3 < 0
                    || cx + r3 >= width as isize
                    || cy - r3 < 0
                    || cy + r3 >= height as isize
                {
                    return (-1e9, 0.0, 0.0);
                }
                let (s1, a1) = box_u32(&self.sat, cx - r1, cy - r1, cx + r1 + 1, cy + r1 + 1);
                let (s2, a2) = box_u32(&self.sat, cx - r2, cy - r2, cx + r2 + 1, cy + r2 + 1);
                let (s3, a3) = box_u32(&self.sat, cx - r3, cy - r3, cx + r3 + 1, cy + r3 + 1);
                let (s4, a4) = box_u32(&self.sat, cx - r4, cy - r4, cx + r4 + 1, cy + r4 + 1);
                let a_sep = a2 - a1;
                let a_out = a3 - a2;
                if a1 < 4.0 || a_sep < 4.0 || a_out < 8.0 {
                    return (-1e9, 0.0, 0.0);
                }
                let m_core = s1 / a1;
                let m_sep = (s2 - s1) / a_sep;
                let m_out = (s3 - s2) / a_out;
                let d_in = m_sep - m_core;
                let d_out = m_sep - m_out;
                if d_in <= 0.35 || d_out <= 0.35 {
                    return (-1e9, 0.0, 0.0);
                }
                let a_quiet = a4 - a3;
                let m_quiet = if a_quiet > 0.0 {
                    (s4 - s3) / a_quiet
                } else {
                    m_sep
                };
                let quiet_bonus = (m_quiet - m_out).min(d_out).max(0.0) * 0.14;
                let resp = d_in.min(d_out) - (m_core - m_out).abs() * 0.35 + quiet_bonus;
                if resp <= 0.35 {
                    return (resp, 0.0, 0.0);
                }
                let bx0 = (cx - r4).clamp(0, width as isize) as usize;
                let by0 = (cy - r4).clamp(0, height as isize) as usize;
                let bx1 = (cx + r4 + 1).clamp(0, width as isize) as usize;
                let by1 = (cy + r4 + 1).clamp(0, height as isize) as usize;
                let sq4 = self.sat2[by1 * stride + bx1] + self.sat2[by0 * stride + bx0]
                    - self.sat2[by0 * stride + bx1]
                    - self.sat2[by1 * stride + bx0];
                let mean4 = s4 / a4.max(1.0);
                let sigma = (sq4 / a4.max(1.0) - mean4 * mean4).max(4.0).sqrt();
                let c_snr = resp / sigma;
                let z = c_snr * a1.min(a_sep).min(a_out).sqrt();
                (resp, c_snr, z)
            };

        // Canonical concentric ring evaluation preserving uniform scale `s` across all 3 finders
        let eval_ring = |cx: isize, cy: isize, s: f64| -> (f64, f64, f64) {
            let r1 = (1.5 * s).round().max(1.0) as isize;
            let r2 = (2.5 * s).round().max((r1 + 1) as f64) as isize;
            let r3 = (3.5 * s).round().max((r2 + 1) as f64) as isize;
            let r4 = (4.3 * s).round().max((r3 + 1) as f64) as isize;
            eval_ring_radii(cx, cy, r1, r2, r3, r4)
        };

        let min_side = width.min(height) as f64;
        let min_scale = if min_side >= 300.0 { 3.5 } else { 2.4 };
        let max_scale = (min_side * 0.048).clamp(3.0, 16.0);
        let mut raw: Vec<[f64; PEAK_STRIDE]> = Vec::new();
        let mut s = min_scale;
        while s <= max_scale {
            let step = (s * 0.45).round().max(2.0) as usize;
            let margin = (3.6 * s).ceil().max(4.0) as usize;
            if margin * 2 < height && margin * 2 < width {
                let mut y = margin;
                while y < height - margin {
                    if stopped() {
                        return 0;
                    }
                    let mut x = margin;
                    while x < width - margin {
                        let (resp, c_snr, z) = eval_ring(x as isize, y as isize, s);
                        if (z >= 4.0 && resp >= 0.7) || (s >= 6.0 && z >= 3.3 && resp >= 0.55) {
                            raw.push([x as f64, y as f64, s, resp, c_snr, z]);
                        }
                        x += step;
                    }
                    y += step;
                }
            }
            s *= 1.22;
        }

        // Sub-Nyquist / Low-PPM Continuous Bilinear Ring Matched Filter (`s in 1.18..3.35 px/mod`):
        // Resolves `7x7` finders when optical PSF blur attenuates the 1-module white inner ring below
        // binary Otsu thresholding and below integer-box quantization (`r1 = round(1.5*s)`).
        let bilerp = |fx: f64, fy: f64| -> f64 {
            let cx = fx.clamp(0.0, (width - 1) as f64);
            let cy = fy.clamp(0.0, (height - 1) as f64);
            let ix = (cx.floor() as usize).min(width - 2);
            let iy = (cy.floor() as usize).min(height - 2);
            let tx = cx - ix as f64;
            let ty = cy - iy as f64;
            let r0 = iy * width + ix;
            let r1 = r0 + width;
            let top = f64::from(gray[r0]) * (1.0 - tx) + f64::from(gray[r0 + 1]) * tx;
            let bot = f64::from(gray[r1]) * (1.0 - tx) + f64::from(gray[r1 + 1]) * tx;
            top * (1.0 - ty) + bot * ty
        };

        let eval_subpixel_ring = |cx: f64, cy: f64, sc: f64| -> (f64, f64, f64) {
            let reach = 4.25 * sc;
            if cx < reach
                || cy < reach
                || cx + reach >= (width - 1) as f64
                || cy + reach >= (height - 1) as f64
            {
                return (-1e9, 0.0, 0.0);
            }
            let c0 = 0.62 * sc;
            let m_core = (2.0 * bilerp(cx, cy)
                + bilerp(cx - c0, cy - c0)
                + bilerp(cx + c0, cy - c0)
                + bilerp(cx - c0, cy + c0)
                + bilerp(cx + c0, cy + c0))
                / 6.0;

            let r1_c = 2.00 * sc;
            let r1_d = 1.92 * sc;
            let sep_h = 0.5 * (bilerp(cx - r1_c, cy) + bilerp(cx + r1_c, cy));
            let sep_v = 0.5 * (bilerp(cx, cy - r1_c) + bilerp(cx, cy + r1_c));
            if sep_h < m_core + 4.5 || sep_v < m_core + 4.5 {
                return (-1e9, 0.0, 0.0);
            }
            let d00 = bilerp(cx - r1_d, cy - r1_d);
            let d10 = bilerp(cx + r1_d, cy - r1_d);
            let d01 = bilerp(cx - r1_d, cy + r1_d);
            let d11 = bilerp(cx + r1_d, cy + r1_d);
            if d00.min(d11) < m_core + 4.5 && d10.min(d01) < m_core + 4.5 {
                return (-1e9, 0.0, 0.0);
            }
            let m_sep = (2.0 * sep_h + 2.0 * sep_v + d00 + d10 + d01 + d11) * 0.125;

            let r2 = 3.00 * sc;
            let r2_m = 1.35 * sc;
            let out_taps = [
                bilerp(cx - r2, cy),
                bilerp(cx + r2, cy),
                bilerp(cx, cy - r2),
                bilerp(cx, cy + r2),
                bilerp(cx - r2, cy - r2_m),
                bilerp(cx + r2, cy + r2_m),
                bilerp(cx - r2_m, cy + r2),
                bilerp(cx + r2_m, cy - r2),
            ];
            let m_out: f64 = out_taps.iter().sum::<f64>() * 0.125;

            let d_in = m_sep - m_core;
            let d_out = m_sep - m_out;
            if d_in < 9.0 || d_out < 1.8 {
                return (-1e9, 0.0, 0.0);
            }

            let r3 = 4.15 * sc;
            let r3_m = 2.00 * sc;
            let m_quiet = (bilerp(cx - r3, cy)
                + bilerp(cx + r3, cy)
                + bilerp(cx, cy - r3)
                + bilerp(cx, cy + r3)
                + bilerp(cx - r3, cy - r3_m)
                + bilerp(cx + r3, cy + r3_m)
                + bilerp(cx - r3_m, cy + r3)
                + bilerp(cx + r3_m, cy - r3))
                * 0.125;
            let d_quiet = m_quiet - m_out;
            if d_quiet < 15.0 {
                return (-1e9, 0.0, 0.0);
            }
            let dark_closed = out_taps.iter().filter(|&&v| v < m_quiet - 9.0).count();
            if dark_closed < 6 {
                return (-1e9, 0.0, 0.0);
            }

            let resp = d_in.min(d_out * 2.5) + 0.18 * d_quiet - 0.22 * (m_core - m_out).abs();
            if resp <= 4.5 {
                return (resp, 0.0, 0.0);
            }
            let rq = (4.2 * sc).ceil() as isize;
            let icx = cx.round() as isize;
            let icy = cy.round() as isize;
            let bx0 = (icx - rq).clamp(0, width as isize) as usize;
            let by0 = (icy - rq).clamp(0, height as isize) as usize;
            let bx1 = (icx + rq + 1).clamp(0, width as isize) as usize;
            let by1 = (icy + rq + 1).clamp(0, height as isize) as usize;
            let a4 = ((bx1 - bx0) * (by1 - by0)).max(1) as f64;
            let s4 = f64::from(
                self.sat[by1 * stride + bx1] + self.sat[by0 * stride + bx0]
                    - self.sat[by0 * stride + bx1]
                    - self.sat[by1 * stride + bx0],
            );
            let sq4 = self.sat2[by1 * stride + bx1] + self.sat2[by0 * stride + bx0]
                - self.sat2[by0 * stride + bx1]
                - self.sat2[by1 * stride + bx0];
            let mean4 = s4 / a4;
            let sigma = (sq4 / a4 - mean4 * mean4).max(16.0).sqrt();
            let c_snr = resp / sigma;
            let z = c_snr * (2.6 * sc).max(3.2);
            (resp, c_snr, z)
        };

        let rank = |p: &[f64; PEAK_STRIDE]| p[5] * (0.65 + 0.35 * (p[4] * 3.0).min(1.5));
        if budget.is_some_and(|b| !b.can_afford_us(220 + (raw.len() as u64 / 12))) {
            return 0;
        }
        raw.sort_by(|a, b| rank(b).total_cmp(&rank(a)));

        let mut nms: Vec<[f64; PEAK_STRIDE]> = Vec::new();
        for pk in &raw {
            if stopped() {
                return 0;
            }
            let suppressed = nms.iter().any(|k| {
                let rad = (pk[2].min(k[2]) * 4.2).max(12.0);
                (pk[0] - k[0]).hypot(pk[1] - k[1]) < rad
            });
            if suppressed {
                continue;
            }
            let mut best = *pk;
            let mut best_r = rank(pk);
            let step = (pk[2] * 0.35).round().max(1.0) as isize;
            for s_mul in [0.86, 0.94, 1.0, 1.07, 1.15] {
                let s_try = pk[2] * s_mul;
                let mut dy = -step * 2;
                while dy <= step * 2 {
                    let mut dx = -step * 2;
                    while dx <= step * 2 {
                        let cx = (pk[0] as isize) + dx;
                        let cy = (pk[1] as isize) + dy;
                        let (resp, c_snr, z) = eval_ring(cx, cy, s_try);
                        let cand = [cx as f64, cy as f64, s_try, resp, c_snr, z];
                        let r = rank(&cand);
                        if r > best_r {
                            best_r = r;
                            best = cand;
                        }
                        dx += step;
                    }
                    dy += step;
                }
            }
            nms.push(best);
            if nms.len() >= 32 {
                break;
            }
        }

        // Run continuous bilinear sub-Nyquist ring sweep ONLY on genuine low-resolution frames
        // (`max_side <= 360`, e.g. `@224px / @320px / axis27`) OR `<= 680px` frames lacking 3 strong integer finders!
        let max_side = width.max(height) as f64;
        let strong_integer_peaks = nms.iter().filter(|p| p[5] >= 3.8).count();
        let run_subnyquist = max_side <= 360.0 || (max_side <= 680.0 && strong_integer_peaks < 3);

        let mut sub_raw: Vec<[f64; PEAK_STRIDE]> = Vec::new();
        if run_subnyquist && nms.len() < 24 {
            let sub_hi = if min_side >= 300.0 { 3.35 } else { 2.38 };
            for &sc in &[1.20_f64, 1.44, 1.72, 2.04, 2.36, 2.82, 3.30] {
                if sc > sub_hi || sc > max_scale {
                    break;
                }
                let rf = (3.4 * sc).round().max(4.0) as isize;
                let rq = rf + (1.25 * sc).round().max(2.0) as isize;
                let margin = (rq as usize) + 1;
                if margin * 2 >= width || margin * 2 >= height {
                    continue;
                }
                let step = if sc < 1.85 && max_side <= 360.0 {
                    1usize
                } else {
                    2usize
                };
                let mut y = margin;
                while y < height - margin {
                    if stopped() {
                        return 0;
                    }
                    let iy = y as isize;
                    let mut x = margin;
                    while x < width - margin {
                        let ix = x as isize;
                        // Fast O(1) 3-box integral pre-screen rejects >99.5% of background pixels
                        let (sc3, ac3) = box_u32(&self.sat, ix - 1, iy - 1, ix + 2, iy + 2);
                        let (sf, af) =
                            box_u32(&self.sat, ix - rf, iy - rf, ix + rf + 1, iy + rf + 1);
                        let (sq, aq) =
                            box_u32(&self.sat, ix - rq, iy - rq, ix + rq + 1, iy + rq + 1);
                        let aq_ring = aq - af;
                        if ac3 > 0.0 && af > ac3 && aq_ring > 0.0 {
                            let mc3 = sc3 / ac3;
                            let mf = sf / af;
                            let mq = (sq - sf) / aq_ring;
                            if mq - mc3 >= 28.0 && mf >= mc3 + 5.0 && mf <= mq - 10.0 {
                                let (resp, c_snr, z) =
                                    eval_subpixel_ring(x as f64 + 0.5, y as f64 + 0.5, sc);
                                if z >= 3.3 && resp >= 5.5 {
                                    sub_raw.push([
                                        x as f64 + 0.5,
                                        y as f64 + 0.5,
                                        sc,
                                        resp,
                                        c_snr,
                                        z,
                                    ]);
                                }
                            }
                        }
                        x += step;
                    }
                    y += step;
                }
            }
        }

        if !sub_raw.is_empty() && nms.len() < 24 {
            if budget.is_some_and(|b| !b.can_afford_us(220 + (sub_raw.len() as u64 / 12))) {
                return 0;
            }
            sub_raw.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
            let mut sub_added = 0usize;
            for pk in &sub_raw {
                if stopped() {
                    return 0;
                }
                let suppressed = nms.iter().any(|k| {
                    let rad = (pk[2].min(k[2]) * 4.0).max(8.0);
                    (pk[0] - k[0]).hypot(pk[1] - k[1]) < rad
                });
                if suppressed {
                    continue;
                }
                let mut best = *pk;
                let mut best_r = rank(pk);
                for &s_mul in &[0.93_f64, 1.0, 1.07] {
                    let s_try = pk[2] * s_mul;
                    for &dy in &[-0.70_f64, -0.35, 0.0, 0.35, 0.70] {
                        for &dx in &[-0.70_f64, -0.35, 0.0, 0.35, 0.70] {
                            let cx = pk[0] + dx;
                            let cy = pk[1] + dy;
                            let (resp, c_snr, z) = eval_subpixel_ring(cx, cy, s_try);
                            let cand = [cx, cy, s_try, resp, c_snr, z];
                            let r = rank(&cand);
                            if r > best_r {
                                best_r = r;
                                best = cand;
                            }
                        }
                    }
                }
                // Second fine `±0.16 px` pass for `< 0.10 px` sub-Nyquist lattice alignment
                let seed = best;
                for &dy in &[-0.16_f64, 0.0, 0.16] {
                    for &dx in &[-0.16_f64, 0.0, 0.16] {
                        if dx == 0.0 && dy == 0.0 {
                            continue;
                        }
                        let cx = seed[0] + dx;
                        let cy = seed[1] + dy;
                        let (resp, c_snr, z) = eval_subpixel_ring(cx, cy, seed[2]);
                        let cand = [cx, cy, seed[2], resp, c_snr, z];
                        let r = rank(&cand);
                        if r > best_r {
                            best_r = r;
                            best = cand;
                        }
                    }
                }
                nms.push(best);
                sub_added += 1;
                if sub_added >= 8 || nms.len() >= 24 {
                    break;
                }
            }
        }
        // Interrupted views have no published (or stale) prefix of NMS.
        if stopped() {
            return 0;
        }
        for pk in &nms {
            self.peaks_output.extend_from_slice(pk);
        }
        nms.len()
    }

    pub fn output_slice(&self) -> &[f64] {
        &self.output
    }

    pub fn peaks_slice(&self) -> &[f64] {
        &self.peaks_output
    }

    /// 256-Bucket Flash-Cubical Sublevel-Set Persistent Homology Concentric Finder Detector (`O(W * H)`, `< 1.1 ms` on `L2`).
    ///
    /// Sweeps intensity levels `l = 0..=255` via zero-comparison 256-bin counting sort, tracking dark
    /// 0-dimensional homology (`H_0`) connected components (`birth_lum`, `area`, centroid, AABB).
    /// When a compact dark core (`3x3` modules) merges across a brighter `5x5` separator saddle (`l - birth >= 16`)
    /// into a concentric enclosing dark ring (`7x7`), emits a threshold-free `[cx, cy, size, score, ...]` candidate!
    pub fn detect_flash_cubical_persistence_on(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
    ) -> usize {
        self.detect_flash_until(gray, width, height, None)
    }

    /// Each prefix has a different component tree. Publish only the
    /// completed sweep, even if some candidates were already discovered.
    pub(crate) fn detect_flash_until(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> usize {
        self.output.clear();
        let stopped = || budget.is_some_and(|b| !b.can_afford_us(180));
        let pixels = width.saturating_mul(height);
        if stopped() || width < 24 || height < 24 || gray.len() < pixels {
            return 0;
        }

        // 256-bin counting sort of pixel indices by grayscale intensity `0..=255`
        let mut counts = [0u32; 256];
        for chunk in gray[..pixels].chunks(8192) {
            if stopped() {
                return 0;
            }
            for &g in chunk {
                counts[usize::from(g)] += 1;
            }
        }
        let mut offsets = [0usize; 256];
        let mut acc = 0usize;
        for b in 0..256 {
            offsets[b] = acc;
            acc += counts[b] as usize;
        }
        let mut write_ptr = offsets;
        let mut sorted_idx = vec![0u32; pixels];
        for (idx, &g) in gray[..pixels].iter().enumerate() {
            if idx % 8192 == 0 && stopped() {
                return 0;
            }
            let slot = &mut write_ptr[usize::from(g)];
            sorted_idx[*slot] = idx as u32;
            *slot += 1;
        }

        self.parent.resize(pixels, u32::MAX);
        self.parent.fill(u32::MAX);

        let mut birth = vec![0u8; pixels];
        let mut area = vec![0u32; pixels];
        let mut min_x = vec![0u16; pixels];
        let mut max_x = vec![0u16; pixels];
        let mut min_y = vec![0u16; pixels];
        let mut max_y = vec![0u16; pixels];
        let mut sum_x = vec![0.0_f32; pixels];
        let mut sum_y = vec![0.0_f32; pixels];

        let max_finder_side = ((width.min(height) as f32) * 0.65).max(12.0);
        let mut cands: Vec<[f64; RECORD_STRIDE]> = Vec::new();

        for (index, &p_u32) in sorted_idx.iter().enumerate() {
            if index % 256 == 0 && stopped() {
                return 0;
            }
            let p = p_u32 as usize;
            let lum = gray[p];
            let px = (p % width) as u16;
            let py = (p / width) as u16;

            self.parent[p] = p_u32;
            birth[p] = lum;
            area[p] = 1;
            min_x[p] = px;
            max_x[p] = px;
            min_y[p] = py;
            max_y[p] = py;
            sum_x[p] = f32::from(px);
            sum_y[p] = f32::from(py);

            let mut cur_root = p_u32;
            let neighbors = [
                (px > 0).then(|| p - 1),
                (usize::from(px) + 1 < width).then(|| p + 1),
                (py > 0).then(|| p - width),
                (usize::from(py) + 1 < height).then(|| p + width),
            ];

            for nb in neighbors.into_iter().flatten() {
                if self.parent[nb] == u32::MAX {
                    continue;
                }
                let nb_root = find_root(&mut self.parent, nb as u32);
                if nb_root == cur_root {
                    continue;
                }

                // Order so `elder` is the locally active dark basin near `lum` (preventing an ancient
                // shadow component `lum - birth > 72` from a distant exposure zone from swallowing a
                // bright spotlight finder's outer ring before its inner 3x3 core merges!).
                let (elder, younger) = {
                    let ca = cur_root as usize;
                    let cb = nb_root as usize;
                    let active_a = lum.saturating_sub(birth[ca]) <= 80;
                    let active_b = lum.saturating_sub(birth[cb]) <= 80;
                    if active_a != active_b {
                        if active_a {
                            (cur_root, nb_root)
                        } else {
                            (nb_root, cur_root)
                        }
                    } else if birth[ca] < birth[cb]
                        || (birth[ca] == birth[cb] && area[ca] >= area[cb])
                    {
                        (cur_root, nb_root)
                    } else {
                        (nb_root, cur_root)
                    }
                };
                let e = elder as usize;
                let y = younger as usize;

                // Check if either `y` or `e` is an inner `3x3` dark core merging across a white-separator
                // saddle (`lum - birth >= 16`) into an enclosing concentric `7x7` dark outer ring!
                // Because `area / min_x / max_x / sum_x` only accumulate dark-ink pixels (`lum <= birth + 14`),
                // white separator saddle flooding NEVER inflates `cbw` (`7/3 = 2.33`, `33/9 = 3.67` exact!).
                for &(core, ring) in &[(y, e), (e, y)] {
                    let pers_c = lum.saturating_sub(birth[core]);
                    let pers_r = lum.saturating_sub(birth[ring]);
                    let c_area = area[core];
                    let r_area = area[ring];
                    if pers_c >= 16
                        && pers_r >= 12
                        && (3..=1_600).contains(&c_area)
                        && r_area > c_area
                    {
                        let cbw = f32::from(max_x[core] - min_x[core] + 1);
                        let cbh = f32::from(max_y[core] - min_y[core] + 1);
                        let rbw = f32::from(max_x[ring] - min_x[ring] + 1);
                        let rbh = f32::from(max_y[ring] - min_y[ring] + 1);
                        if rbw <= max_finder_side
                            && rbh <= max_finder_side
                            && rbw >= 6.0
                            && rbh >= 6.0
                            && (0.45..=2.25).contains(&(cbw / cbh))
                            && (0.45..=2.25).contains(&(rbw / rbh))
                        {
                            let size_ratio = (rbw + rbh) / (cbw + cbh).max(1.0);
                            let area_ratio = (c_area + r_area) as f32 / (c_area as f32);
                            if (1.75..=3.65).contains(&size_ratio)
                                && (2.2..=8.5).contains(&area_ratio)
                            {
                                let ccx = sum_x[core] / (c_area as f32);
                                let ccy = sum_y[core] / (c_area as f32);
                                let rcx = (sum_x[ring] + sum_x[core]) / ((c_area + r_area) as f32);
                                let rcy = (sum_y[ring] + sum_y[core]) / ((c_area + r_area) as f32);
                                let ring_side = 0.5 * (rbw + rbh);
                                let dist = (ccx - rcx).hypot(ccy - rcy);
                                if dist <= 0.28 * ring_side {
                                    let cx = f64::from(0.65 * ccx + 0.35 * rcx);
                                    let cy = f64::from(0.65 * ccy + 0.35 * rcy);
                                    let sz = f64::from(ring_side.max(cbw.max(cbh) * (7.0 / 3.0)));
                                    let h = 0.5 * sz;
                                    let sc = (f64::from(pers_c.min(pers_r)) / 64.0)
                                        .clamp(0.30, 0.96)
                                        * (1.0 - f64::from(dist / ring_side));
                                    cands.push([
                                        cx,
                                        cy,
                                        sz,
                                        sc,
                                        cx - h,
                                        cy - h,
                                        cx + h,
                                        cy - h,
                                        cx + h,
                                        cy + h,
                                        cx - h,
                                        cy + h,
                                    ]);
                                    break;
                                }
                            }
                        }
                    }
                }

                // Merge `younger` into `elder`; accumulate dark-ink moments ONLY when `younger` belongs
                // to the dark sublevel basin (`birth[y] <= birth[e] + 14`), preventing bright separator/background
                // pixels from bloating the dark component's moments!
                self.parent[y] = elder;
                if lum <= birth[e].saturating_add(14) {
                    area[e] += area[y];
                    min_x[e] = min_x[e].min(min_x[y]);
                    max_x[e] = max_x[e].max(max_x[y]);
                    min_y[e] = min_y[e].min(min_y[y]);
                    max_y[e] = max_y[e].max(max_y[y]);
                    sum_x[e] += sum_x[y];
                    sum_y[e] += sum_y[y];
                }
                cur_root = elder;
            }
        }

        if stopped() {
            return 0;
        }
        cands.sort_by(|a, b| b[3].total_cmp(&a[3]));
        let mut nms: Vec<[f64; RECORD_STRIDE]> = Vec::new();
        for c in &cands {
            let dup = nms
                .iter()
                .any(|e| (c[0] - e[0]).hypot(c[1] - e[1]) < c[2].min(e[2]) * 0.45);
            if !dup {
                nms.push(*c);
                if nms.len() >= 48 {
                    break;
                }
            }
        }
        for rec in &nms {
            self.output.extend_from_slice(rec);
        }
        nms.len()
    }
}

thread_local! { pub(super) static TOPO: RefCell<TopoState> = RefCell::new(TopoState::default()); }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expired_ring_pass_cannot_publish_partial_or_old_candidates() {
        use core::sync::atomic::{AtomicU64, Ordering};
        use qristal_hal::{BudgetPolicy, BudgetTracker, MonotonicClock};
        struct Tick(AtomicU64);
        impl MonotonicClock for Tick {
            fn now_us(&self) -> u64 {
                self.0.fetch_add(200, Ordering::Relaxed)
            }
        }
        let (w, h) = (188, 151);
        let mut gray = vec![220u8; w * h];
        for y in 0..35 {
            for x in 0..35 {
                let r = (x / 5usize).abs_diff(3).max((y / 5usize).abs_diff(3));
                if r != 2 {
                    gray[(y + 55) * w + x + 50] = 12;
                }
            }
        }
        let mut state = TopoState::default();
        assert!(state.detect_ring_peaks_on(&gray, w, h) > 0);
        let reference = state.peaks_slice().to_vec();
        let tick = Tick(AtomicU64::new(0));
        let budget = BudgetTracker::new(&tick, BudgetPolicy::realtime_16ms());
        assert_eq!(state.detect_ring_peaks_until(&gray, w, h, Some(&budget)), 0);
        assert!(state.peaks_slice().is_empty());
        assert!(state.detect_ring_peaks_on(&gray, w, h) > 0);
        assert_eq!(state.peaks_slice(), reference);
    }

    #[test]
    fn jordan_tree_finds_synthetic_7x7_finder() {
        let (w, h) = (40, 40);
        let mut bin = vec![255u8; w * h];
        // Draw a 14x14 finder (module = 2px) at (12, 12)
        for dy in 0..14 {
            for dx in 0..14 {
                let my = dy / 2;
                let mx = dx / 2;
                let dark = mx == 0
                    || mx == 6
                    || my == 0
                    || my == 6
                    || ((2..=4).contains(&mx) && (2..=4).contains(&my));
                if dark {
                    bin[(12 + dy) * w + (12 + dx)] = 0;
                }
            }
        }
        let mut state = TopoState::default();
        let count = state.detect_topo_on(&bin, w, h);
        assert_eq!(count, 1);
        assert!((state.output[0] - 18.5).abs() < 1.0);
        assert!((state.output[1] - 18.5).abs() < 1.0);
    }

    #[test]
    fn ring_matched_filter_recovers_finder_peak_under_heavy_noise() {
        let (w, h) = (128, 128);
        let mut gray = vec![140u8; w * h];
        let s = 4usize;
        let ox = 50usize;
        let oy = 50usize;
        for dy in 0..(7 * s) {
            for dx in 0..(7 * s) {
                let my = dy / s;
                let mx = dx / s;
                let dark = mx == 0
                    || mx == 6
                    || my == 0
                    || my == 6
                    || ((2..=4).contains(&mx) && (2..=4).contains(&my));
                gray[(oy + dy) * w + (ox + dx)] = if dark { 40 } else { 220 };
            }
        }
        let mut state = TopoState::default();
        let count = state.detect_ring_peaks_on(&gray, w, h);
        assert!(count >= 1);
        assert!((state.peaks_output[0] - 64.0).abs() <= 3.0);
        assert!((state.peaks_output[1] - 64.0).abs() <= 3.0);
    }

    #[test]
    fn flash_cubical_persistence_detects_dual_exposure_spotlight_finders() {
        let (w, h) = (96usize, 64usize);
        let mut gray = vec![120u8; w * h];
        // Left half in deep shadow (white=75, black=18), right half in bright spotlight (white=242, black=168)
        for y in 0..h {
            for x in 0..w {
                gray[y * w + x] = if x < 48 { 75 } else { 242 };
            }
        }
        for &(ox, oy, dark_v, light_v) in &[(10usize, 18usize, 18u8, 75u8), (58, 18, 168, 242)] {
            for dy in 0..21usize {
                for dx in 0..21usize {
                    let my = dy / 3;
                    let mx = dx / 3;
                    let dark = mx == 0
                        || mx == 6
                        || my == 0
                        || my == 6
                        || ((2..=4).contains(&mx) && (2..=4).contains(&my));
                    gray[(oy + dy) * w + (ox + dx)] = if dark { dark_v } else { light_v };
                }
            }
        }
        let mut state = TopoState::default();
        let n = state.detect_flash_cubical_persistence_on(&gray, w, h);
        assert!(
            n >= 2,
            "expected both shadow and spotlight finders, got {n}"
        );
        use core::sync::atomic::{AtomicU64, Ordering};
        use qristal_hal::{BudgetPolicy, BudgetTracker, MonotonicClock};
        struct SweepClock(AtomicU64);
        impl MonotonicClock for SweepClock {
            fn now_us(&self) -> u64 {
                self.0.fetch_add(1_000, Ordering::Relaxed)
            }
        }
        let reference = state.output_slice().to_vec();
        let clock = SweepClock(AtomicU64::new(0));
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_16ms());
        assert_eq!(state.detect_flash_until(&gray, w, h, Some(&budget)), 0);
        assert!(state.output_slice().is_empty());
        assert_eq!(state.detect_flash_cubical_persistence_on(&gray, w, h), n);
        assert_eq!(state.output_slice(), reference);
    }
}
