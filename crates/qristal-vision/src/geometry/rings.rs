//! Projective resection from three observed finders. A clipped image edge
//! cannot supply a corner. Interior ring transitions still constrain its
//! supporting lines without requiring a bottom-right alignment detection.
pub(crate) mod carrier;
mod pair;
pub(crate) mod sides;
use super::{
    compute_dlt_homography, map_homography, orient_finder_quad_corners,
    sample_gray_bilinear_clamped, PlanarHomography, ProjectedRead, ThreeFinderPose,
};
use alloc::vec::Vec;
pub(crate) use pair::recover_adjacent;
use qristal_codec::{probe_format_plausibility, Version};
use qristal_hal::{linalg::householder_qr_rank_and_solve, BudgetTracker};

type Pt = (f64, f64);
type Hom = [f64; 9];

use super::module_quad as quad;

fn trimmed_seed(quads: &[[Pt; 4]; 3], n: f64) -> Option<(f64, Hom)> {
    let mut all = [((0., 0.), (0., 0.)); 12];
    for ((row, q), (x, y)) in
        all.chunks_exact_mut(4)
            .zip(quads)
            .zip([(0., 0.), (n - 7., 0.), (0., n - 7.)])
    {
        for ((a, &b), (u, v)) in row
            .iter_mut()
            .zip(q)
            .zip([(0., 0.), (7., 0.), (7., 7.), (0., 7.)])
        {
            *a = ((x + u, y + v), b);
        }
    }
    let mut best = None;
    // One omitted observation, or the full set. Score the same ten inlier
    // distances for every model so an out-of-frame corner has bounded influence.
    for skip in 0..=12 {
        let mut subset = all;
        if skip < 12 {
            subset[skip] = all[11];
        }
        let Some(m) = compute_dlt_homography(&subset[..if skip < 12 { 11 } else { 12 }]) else {
            continue;
        };
        if quad(&m, n).is_none() {
            continue;
        }
        let mut residual = [0.; 12];
        for (e, &((u, v), (x, y))) in residual.iter_mut().zip(&all) {
            let (a, b) = map_homography(&m, u, v)?;
            *e = (a - x).powi(2) + (b - y).powi(2);
        }
        residual.sort_unstable_by(f64::total_cmp);
        let cost = residual[..10].iter().sum::<f64>() / 10.;
        if cost.is_finite() && best.is_none_or(|(c, _)| cost < c) {
            best = Some((cost, m));
        }
    }
    best
}

struct Source<'a> {
    img: &'a [u8],
    w: usize,
    h: usize,
    focused: bool,
}
impl Source<'_> {
    // Fit a signed edge centroid along the true image normal. The projected
    // transverse step controls the window even on a strongly skewed finder.
    fn constraint(&self, m: &Hom, (u, v): Pt, (du, dv): Pt, sign: f64) -> Option<[f64; 9]> {
        let (x, y) = map_homography(m, u, v)?;
        let (tx, ty) = map_homography(m, u + dv, v + du)?;
        let (sx, sy) = map_homography(m, u + du, v + dv)?;
        let (nx, ny) = (ty - y, x - tx);
        let len = nx.hypot(ny);
        let projection = nx * (sx - x) + ny * (sy - y);
        if len < 1. || projection.abs() < 1.8 * len {
            return None;
        }
        let (dx, dy) = (nx * projection / (len * len), ny * projection / (len * len));
        if !(x >= dx.abs()
            && y >= dy.abs()
            && x + dx.abs() < (self.w - 1) as f64
            && y + dy.abs() < (self.h - 1) as f64)
        {
            return None;
        }
        let mut luma = [0.; 21];
        for (i, l) in luma.iter_mut().enumerate() {
            let t = (i as f64 - 10.) * 0.095;
            *l = sample_gray_bilinear_clamped(self.img, self.w, self.h, x + t * dx, y + t * dy);
        }
        let (mut mass, mut moment, mut peak) = (0., 0., 0.0f64);
        for i in 0..17 {
            let g = (sign * (luma[i + 4] - luma[i])).max(0.);
            let wt = g * g.sqrt();
            mass += wt;
            moment += wt * (i as f64 - 8.);
            peak = peak.max(g);
        }
        // A localized component or coherent carrier has already supplied
        // structural evidence. A weak normal still requires full column
        // rank, a valid projective chart and the ordinary code verifier.
        let floor = if self.focused { 5. } else { 36. };
        if peak < floor {
            return None;
        }
        let shift = 0.095 * moment / mass;
        // A normal measurement supplies ONE equation. It gives no information
        // about tangential position. Normalize by the local module spacing.
        let (a, b) = (nx / projection, ny / projection);
        let c = a * (x + shift * dx) + b * (y + shift * dy);
        Some([a * u, a * v, a, b * u, b * v, b, -c * u, -c * v, c])
    }

    fn refine(&self, m: &Hom, n: f64, budget: &BudgetTracker<'_>) -> Option<Hom> {
        self.refine_with(m, &[(3.5, 3.5), (n - 3.5, 3.5), (3.5, n - 3.5)], budget)
    }

    fn refine_with(&self, m: &Hom, centers: &[Pt], budget: &BudgetTracker<'_>) -> Option<Hom> {
        let mut design = Vec::with_capacity(216 * 8);
        let mut rhs = Vec::with_capacity(216);
        for &(x, y) in centers {
            if !budget.has_time_budget() {
                return None;
            }
            let before = rhs.len();
            for (width, sign) in [(3, 1.), (5, -1.), (7, 1.)] {
                let r = width as f64 / 2.;
                for i in 0..=width {
                    let t = (r - 0.75) * (2. * i as f64 / width as f64 - 1.);
                    for s in [-1., 1.] {
                        for (p, d) in [((x + s * r, y + t), (s, 0.)), ((x + t, y + s * r), (0., s))]
                        {
                            if let Some(row) = self.constraint(m, p, d, sign) {
                                design.extend_from_slice(&row[..8]);
                                rhs.push(row[8]);
                            }
                        }
                    }
                }
            }
            if rhs.len() - before < 10 {
                return None;
            }
        }
        let (rank, h) = householder_qr_rank_and_solve(&design, rhs.len(), 8, &rhs, 1e-9);
        if rank != 8 || !h.iter().all(|x| x.is_finite()) {
            return None;
        }
        Some([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.])
    }
    fn verify(
        &self,
        ver: Version,
        m: Hom,
        min_corners: f64,
        budget: &BudgetTracker<'_>,
        collect: bool,
    ) -> Option<ProjectedRead> {
        let n = ver.matrix_size();
        let hom = PlanarHomography::from_module_map(ver, m)?;
        if !budget.can_afford_us(220 + (n * n / 9) as u64) {
            return None;
        }
        let xy = (0..n * n)
            .map(|i| {
                let (x, y) = map_homography(&m, (i % n) as f64 + 0.5, (i / n) as f64 + 0.5)?;
                Some([x, y])
            })
            .collect::<Option<Vec<_>>>()?;
        let soft =
            crate::chart_atlas::sample_adaptive_soft_grid(self.img, self.w, self.h, &xy, n, None);
        let support = soft.corner_finder_match_ratio(0.2);
        if support < 0.60 || !budget.can_afford_us(250) {
            return None;
        }
        if support >= min_corners && probe_format_plausibility(&soft) {
            // A failed payload need not invalidate the chart. Normal-edge
            // refinement needs a clean initial phase across the symbol.
            let (good, total) = soft.structure_match_ratio(0.2);
            let pilot = (total > 0 && good * 100 >= total * 98).then(|| soft.clone());
            if let Some(hit) = super::verify_center_grid(hom, soft, xy, Some(budget), collect) {
                return Some(hit);
            }
            if let Some(hit) = pilot
                .as_ref()
                .and_then(|g| self.aperture(hom, Some(g), budget, collect))
            {
                return Some(hit);
            }
        }
        // A complicated retinal response cannot fix an address error.
        // Only offer it with a localized independent proposal. A coarse
        // miss retains its budget for non-planar transport.
        if self.focused {
            self.aperture(hom, None, budget, collect)
        } else {
            None
        }
    }

    // Initial and resumed projective jobs must use the same sampling
    // operator. Only this frame's image is accessible here.
    fn aperture(
        &self,
        hom: PlanarHomography,
        pilot: Option<&qristal_codec::SoftGrid>,
        budget: &BudgetTracker<'_>,
        collect: bool,
    ) -> Option<ProjectedRead> {
        let project = |[x, y]: [f64; 2]| {
            let (u, v) = map_homography(&hom.rect_to_img, x, y)?;
            (u >= 0. && v >= 0. && u <= (self.w - 1) as f64 && v <= (self.h - 1) as f64)
                .then_some([u, v])
        };
        let sample = |point| {
            let [x, y] = project(point)?;
            Some(sample_gray_bilinear_clamped(self.img, self.w, self.h, x, y) as f32)
        };
        use crate::llr_sampler::conditional;
        let mut out = match pilot {
            Some(g) => conditional::observe(sample, hom.geom, g, budget)?,
            None => conditional::illumination::observe(sample, hom.geom, budget)?,
        };
        let evidence = out.aperture.as_mut()?;
        evidence.source = Some(qristal_trace::OpticalPlane {
            chart_to_plane: hom.rect_to_img,
            width: self.w,
            height: self.h,
        });
        let centers = if collect {
            evidence
                .centers
                .iter()
                .copied()
                .map(project)
                .collect::<Option<Vec<_>>>()?
        } else {
            Vec::new()
        };
        Some(ProjectedRead {
            hit: (out.payload?, hom, out.soft, centers),
            sampling: qristal_trace::SamplingSource::Direct,
            aperture: out.aperture,
        })
    }
}

/// Only geometry and the operator family survive to the next frame.
/// An old RGB value, likelihood, format or gradient is never a new sample.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AperturePlan {
    pub chart: PlanarHomography,
    pub fixed: bool,
}

/// Revisit the last sampling chart after track registration. The old
/// centers only propose the pilot locations. Re-estimate boundary phase,
/// re-read every tap, recompute the soft grid, and verify all blocks anew.
/// Never store the pilot signs or a decoded prefix in the continuation.
pub(crate) fn remeasure(
    gray: &[u8],
    (w, h): (usize, usize),
    plan: AperturePlan,
    xy: &[[f64; 2]],
    budget: &BudgetTracker<'_>,
) -> Option<ProjectedRead> {
    let hom = plan.chart;
    let n = hom.version.matrix_size();
    if hom.geom.qr_size != n
        || xy.len() != n * n
        || w < 2
        || h < 2
        || w.checked_mul(h) != Some(gray.len())
        || !budget.can_afford_us(200)
    {
        return None;
    }
    let src = Source {
        img: gray,
        w,
        h,
        focused: false,
    };
    if plan.fixed {
        return src.aperture(hom, None, budget, true);
    }
    let pilot = crate::chart_atlas::sample_adaptive_soft_grid(gray, w, h, xy, n, None);
    let (good, total) = pilot.structure_match_ratio(0.2);
    if total == 0 || good * 100 < total * 98 || !probe_format_plausibility(&pilot) {
        return None;
    }
    src.aperture(hom, Some(&pilot), budget, true)
}

pub(crate) fn measured_seed(
    focused: bool,
    pose: &ThreeFinderPose,
    gray: &[u8],
    w: usize,
    h: usize,
    budget: &BudgetTracker<'_>,
    collect: bool,
) -> Option<ProjectedRead> {
    if w < 2 || h < 2 || w.checked_mul(h) != Some(gray.len()) || !budget.can_afford_us(1150) {
        return None;
    }
    let f = [pose.tl, pose.tr, pose.bl];
    let [a, b, c] = f;
    let normalize = |x: f64, y: f64| {
        let d = x.hypot(y).max(1.);
        (x / d, y / d)
    };
    let ux = normalize(b.cx - a.cx, b.cy - a.cy);
    let vy = normalize(c.cx - a.cx, c.cy - a.cy);
    let mut q = [[(0., 0.); 4]; 3];
    for (i, v) in f.iter().enumerate() {
        q[i] = orient_finder_quad_corners(v, ux, vy)?;
    }
    let pitch = pose.avg_finder_px / 7.;
    if !(3.0..=120.).contains(&pitch) || !budget.can_afford_us(1150) {
        return None;
    }
    let mut candidates = Vec::new();
    for diff in [0i16, -1, 1, -2, 2] {
        if !budget.can_afford_us(600) {
            break;
        }
        let Some(v) = Version::new((i16::from(pose.est_version.0) + diff).clamp(0, 41) as u8)
        else {
            continue;
        };
        let n = v.matrix_size() as f64;
        if n > 81. && (!focused || !budget.can_afford_us(800 + (n * n * 0.24) as u64)) {
            continue;
        }
        if let Some((cost, m)) = trimmed_seed(&q, n) {
            if cost < (pitch * 0.9).powi(2) {
                candidates.push((cost, v, m));
            }
        }
    }
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let sensor = Source {
        img: gray,
        w,
        h,
        focused,
    };
    for (_, ver, seed) in candidates.into_iter().take(2) {
        if !budget.can_afford_us(700) {
            break;
        }
        let n = ver.matrix_size();
        let Some(m) = sensor.refine(&seed, n as f64, budget) else {
            continue;
        };
        if let Some(read) = sensor.verify(ver, m, 0.84, budget, collect) {
            return Some(read);
        }
    }
    None
}

/// Condition on an explicit pair of *measured* roles. The absent finder
/// contributes neither a synthetic correspondence nor a rank increment.
/// Two independent boundary-normal fits control extrapolation to the
/// opposite side. Neighbouring dimensions are separate code hypotheses.
pub(crate) fn measured_pair(
    pose: &crate::scheduler::TwoFinderPose,
    gray: &[u8],
    (w, h): (usize, usize),
    budget: &BudgetTracker<'_>,
    collect: bool,
) -> Option<ProjectedRead> {
    use crate::scheduler::TwoFinderRole::*;
    let (u, v) = crate::landmark_mesh::two_finder_axes(pose);
    let a = orient_finder_quad_corners(&pose.first, u, v)?;
    let b = orient_finder_quad_corners(&pose.second, u, v)?;
    if w < 2 || h < 2 || w.checked_mul(h)? != gray.len() {
        return None;
    }
    let src = Source {
        img: gray,
        w,
        h,
        focused: true,
    };
    let va = pose.est_version;

    for delta in [0i16, -1, 1] {
        if !budget.can_afford_us(1600) {
            return None;
        }
        let Some(ver) = Version::new((va.0 as i16 + delta).clamp(0, 41) as u8) else {
            continue;
        };
        let n = ver.matrix_size() as f64;
        if !budget.can_afford_us(760 + (n * n * 0.32) as u64) {
            return None;
        }
        let e = n - 7.;
        let labels = match pose.role {
            TlTr => [(0., 0.), (e, 0.)],
            TlBl => [(0., 0.), (0., e)],
            TrBl => [(e, 0.), (0., e)],
        };
        let corners = [a, b];
        let pts: [(Pt, Pt); 8] = core::array::from_fn(|i| {
            let (x, y) = labels[i / 4];
            let (r, t) = [(0., 0.), (7., 0.), (7., 7.), (0., 7.)][i % 4];
            ((x + r, y + t), corners[i / 4][i % 4])
        });
        let Some(dlt) = compute_dlt_homography(&pts) else {
            continue;
        };
        let ctr = labels.map(|(x, y)| (x + 3.5, y + 3.5));
        let Some(h) = src.refine_with(&dlt, &ctr, budget) else {
            continue;
        };
        let m = src.refine_with(&h, &ctr, budget).unwrap_or(h);
        if quad(&m, n).is_none() {
            continue;
        }
        let read = src.verify(ver, m, 0.7, budget, collect);
        if read.is_some() {
            return read;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::FinderObs;
    use core::sync::atomic::AtomicBool;
    use qristal_codec::{encode_str, EcLevel, EncodeOptions};
    use qristal_hal::{BudgetPolicy, FixedClock};

    #[test]
    fn one_clipped_corner_and_an_adjacent_version_do_not_fix_the_pose() {
        let version = Version::new(3).unwrap();
        let qr = encode_str(
            "projective",
            EncodeOptions {
                version: Some(version),
                ec_level: EcLevel::Q,
                mask: Some(4),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = qr.size;
        let w = (n + 8) * 8;
        let mut image = vec![245; w * w];
        for (i, &dark) in qr.modules.iter().enumerate() {
            if dark != 0 {
                let x = (i % n + 4) * 8;
                let y = (i / n + 4) * 8;
                for j in y..y + 8 {
                    image[j * w + x..j * w + x + 8].fill(12);
                }
            }
        }
        let finder = |x: usize, y: usize| {
            let a = (x + 4) as f64 * 8. - 0.5;
            let b = (y + 4) as f64 * 8. - 0.5;
            FinderObs {
                cx: a + 28.,
                cy: b + 28.,
                size: 56.,
                score: 1.,
                polarity: 0,
                run_confirmed: true,
                corners: Some([(a, b), (a + 56., b), (a + 56., b + 56.), (a, b + 56.)]),
            }
        };
        let mut pose = ThreeFinderPose {
            tl: finder(0, 0),
            tr: finder(n - 7, 0),
            bl: finder(0, n - 7),
            avg_finder_px: 56.,
            est_version: Version::new(4).unwrap(),
        };
        pose.tr.corners.as_mut().unwrap()[1].0 = w as f64 + 20.;
        let clock = FixedClock(0);
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        let (payload, hom, soft, xy) = measured_seed(false, &pose, &image, w, w, &budget, true)
            .unwrap()
            .hit;
        assert_eq!(payload.raw_bytes, b"projective");
        assert_eq!(hom.version, version);
        assert_eq!(soft.size, n);
        assert_eq!(xy.len(), n * n);
        for (i, &[x, y]) in xy.iter().enumerate() {
            assert!((x - ((i % n + 4) * 8) as f64 - 3.5).abs() < 0.5);
            assert!((y - ((i / n + 4) * 8) as f64 - 3.5).abs() < 0.5);
        }
        let sampled = crate::chart_atlas::sample_adaptive_soft_grid(&image, w, w, &xy, n, None);
        assert_eq!(sampled.llr, soft.llr);
        let stop = AtomicBool::new(true);
        let abort = BudgetTracker::with_abort(&clock, BudgetPolicy::realtime_42ms(), Some(&stop));
        assert!(measured_seed(false, &pose, &image, w, w, &abort, true).is_none());
        assert!(measured_seed(false, &pose, &image[1..], w, w, &budget, true).is_none());
        image.fill(140);
        assert!(measured_seed(false, &pose, &image, w, w, &budget, true).is_none());
    }

    #[test]
    fn reject_a_horizon_through_the_symbol_and_singular_seeds() {
        assert!(quad(&[1., 0., 0., 0., 1., 0., -0.1, 0., 1.], 21.).is_none());
        assert!(trimmed_seed(&[[(0., 0.); 4]; 3], 21.).is_none());
    }

    #[test]
    fn translation_updates_both_operators_and_source_corners() {
        let ver = Version::new(4).unwrap();
        let mut h = PlanarHomography::from_module_map(
            ver,
            [6., 0.033, 30., -0.07, 7., 28., 0.001, -0.0005, 1.],
        )
        .unwrap();
        let before = h;
        h.translate_image(9., -6.);
        for &(x, y) in &[(4., 2.), (15., 15.), (127., 391.)] {
            let p = map_homography(&before.rect_to_img, x, y).unwrap();
            let q = map_homography(&h.rect_to_img, x, y).unwrap();
            assert!((p.0 + 9. - q.0).hypot(p.1 - 6. - q.1) < 1e-9);
            let z = map_homography(&h.img_to_rect, q.0, q.1).unwrap();
            assert!((x - z.0).hypot(y - z.1) < 1e-9);
        }
        for ((x, y), (a, b)) in before.source_quad.into_iter().zip(h.source_quad) {
            assert_eq!((x + 9., y - 6.), (a, b));
        }
    }

    #[test]
    fn repeated_aperture_reconstructs_different_content_and_abstains_on_a_blank_frame() {
        let v = Version::new(2).unwrap();
        let n = v.matrix_size();
        let w = (n + 8) * 8;
        let hom =
            PlanarHomography::from_module_map(v, [8., 0., 31.5, 0., 8., 31.5, 0., 0., 1.]).unwrap();
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        let mut proposal = (0..n * n)
            .map(|i| [35.5 + (i % n) as f64 * 8., 35.5 + (i / n) as f64 * 8.])
            .collect::<Vec<_>>();
        for msg in ["sample/A", "sample/B"] {
            let qr = encode_str(
                msg,
                EncodeOptions {
                    version: Some(v),
                    ec_level: EcLevel::M,
                    mask: Some(0),
                    emit_utf8_eci: false,
                },
            )
            .unwrap();
            let mut gray = vec![224; w * w];
            for (i, &dark) in qr.modules.iter().enumerate() {
                let x = (i % n + 4) * 8;
                let y = (i / n + 4) * 8;
                if dark != 0 {
                    for j in y..y + 8 {
                        gray[j * w + x..j * w + x + 8].fill(17);
                    }
                }
            }
            let fixed = AperturePlan {
                chart: hom,
                fixed: true,
            };
            let current = remeasure(&gray, (w, w), fixed, &proposal, &budget).unwrap();
            assert_eq!(current.hit.0.raw_bytes, msg.as_bytes());
            let receipt = current.aperture.unwrap();
            assert_eq!(receipt.centers.len(), n * n);
            assert_eq!(receipt.response.unwrap().model, "local-envelope");
            assert_eq!(receipt.source.unwrap().chart_to_plane, hom.rect_to_img);
            let read = remeasure(
                &gray,
                (w, w),
                AperturePlan {
                    chart: hom,
                    fixed: false,
                },
                &proposal,
                &budget,
            )
            .unwrap();
            assert_eq!(read.hit.0.raw_bytes, msg.as_bytes());
            let trace = read.aperture.unwrap();
            assert_eq!(trace.source.unwrap().chart_to_plane, hom.rect_to_img);
            assert_eq!(read.hit.3.len(), n * n);
            proposal = read.hit.3;
        }
        assert!(remeasure(
            &vec![224; w * w],
            (w, w),
            AperturePlan {
                chart: hom,
                fixed: true
            },
            &proposal,
            &budget
        )
        .is_none());
        assert!(remeasure(
            &vec![224; w * w],
            (w, w),
            AperturePlan {
                chart: hom,
                fixed: false
            },
            &proposal,
            &budget
        )
        .is_none());
        assert!(remeasure(
            &[0; 8],
            (w, w),
            AperturePlan {
                chart: hom,
                fixed: false
            },
            &proposal,
            &budget
        )
        .is_none());
    }
}
