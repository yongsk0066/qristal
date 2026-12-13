//! Estimate the *diffuse* intensity of a white module conditional on its
//! neighbours and location in the chart. An additive optical contaminant
//! can survive re-exposure with no samples near sensor clipping. The model
//! supplies a weak order only. It never edits a sign, header or LLR.
pub(crate) mod illumination;
use super::RectifiedGeom;
use alloc::{vec, vec::Vec};
use qristal_codec::{decode_punctured_grid_with_budget, SoftGrid};
use qristal_hal::BudgetTracker;
use qristal_trace::{ApertureEvidence, OrderedFormat};

const CELLS: usize = 4;
const SIDE: usize = CELLS + 1;
const GLOBAL: usize = 6;
const LOCAL: usize = GLOBAL + 8;
const DIM: usize = LOCAL + SIDE * SIDE;
const ACTIVE: usize = LOCAL + 4;

struct Row {
    module: usize,
    // Only four neighbouring hats are nonzero, irrespective of knot count.
    column: [u8; ACTIVE],
    x: [f64; ACTIVE],
    length: usize,
    y: f64,
    error: f64,
    weight: f64,
}
impl Row {
    fn new(grid: &SoftGrid, module: usize, y: f64) -> Self {
        let n = grid.size;
        let (r, c) = (module / n, module % n);
        let u = (c as f64 + 0.5) / n as f64;
        let v = (r as f64 + 0.5) / n as f64;
        let (a, b) = (2. * u - 1., 2. * v - 1.);
        let mut row = Self {
            module,
            column: [0; ACTIVE],
            x: [0.; ACTIVE],
            length: 0,
            y,
            error: 0.,
            weight: 1.,
        };
        for (i, x) in [1., a, b, a * a, b * b, a * b].into_iter().enumerate() {
            row.push(i, x);
        }
        // The camera ISP and resampling footprint need not be symmetric.
        for (i, (dr, dc)) in [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let rr = r.wrapping_add_signed(dr);
            let cc = c.wrapping_add_signed(dc);
            if rr < n && cc < n && grid.llr[rr * n + cc] < 0. {
                row.push(GLOBAL + i, 1.);
            }
        }
        let (x, y) = (u * CELLS as f64, v * CELLS as f64);
        let (i, j) = (x as usize, y as usize);
        let (dx, dy) = (x - i as f64, y - j as f64);
        let id = LOCAL + j * SIDE + i;
        row.push(id, (1. - dx) * (1. - dy));
        row.push(id + 1, dx * (1. - dy));
        row.push(id + SIDE, (1. - dx) * dy);
        row.push(id + SIDE + 1, dx * dy);
        row
    }
    fn push(&mut self, i: usize, x: f64) {
        self.column[self.length] = i as u8;
        self.x[self.length] = x;
        self.length += 1;
    }
}

// Regularised nuisance regression, never used for an observability rank.
// Symmetric lower triangle, with a separate positive ridge in each group.
fn fit(rows: &[Row], budget: &BudgetTracker<'_>) -> Option<[f64; DIM]> {
    let mut a = vec![[0.; DIM]; DIM];
    let mut b = [0.; DIM];
    for (i, r) in a.iter_mut().enumerate() {
        r[i] = if i < GLOBAL {
            2e-4
        } else if i < LOCAL {
            0.2
        } else {
            0.16
        };
    }
    for (k, row) in rows.iter().enumerate() {
        if k % 128 == 0 && !budget.has_time_budget() {
            return None;
        }
        if row.weight == 0. {
            continue;
        }
        for i in 0..row.length {
            let id = row.column[i] as usize;
            let w = row.weight * row.x[i];
            b[id] += w * row.y;
            let line = &mut a[id];
            for j in 0..=i {
                line[row.column[j] as usize] += w * row.x[j];
            }
        }
    }
    // Cholesky and forward solve, then back substitution.
    for i in 0..DIM {
        for j in 0..=i {
            let mut s = a[i][j];
            for k in 0..j {
                s -= a[i][k] * a[j][k];
            }
            if i == j {
                if !s.is_finite() || s <= 1e-10 {
                    return None;
                }
                a[i][i] = s.sqrt();
                b[i] /= a[i][i];
            } else {
                a[i][j] = s / a[j][j];
                b[i] -= a[i][j] * b[j];
            }
        }
    }
    for i in (0..DIM).rev() {
        for j in i + 1..DIM {
            b[i] -= a[j][i] * b[j];
        }
        b[i] /= a[i][i];
    }
    Some(b)
}

fn median(v: &mut [f64]) -> f64 {
    let k = v.len() / 2;
    *v.select_nth_unstable_by(k, f64::total_cmp).1
}

fn order(intensity: &[f32], grid: &SoftGrid, budget: &BudgetTracker<'_>) -> Option<Vec<u8>> {
    let mut white = Vec::with_capacity(intensity.len() / 2);
    let mut black = Vec::with_capacity(intensity.len() / 2);
    for (&y, &l) in intensity.iter().zip(&grid.llr) {
        if l > 0. {
            white.push(f64::from(y));
        } else if l < 0. {
            black.push(f64::from(y));
        }
    }
    if white.len() < DIM * 2 || black.len() < DIM {
        return None;
    }
    let level = median(&mut white);
    let separation = level - median(&mut black);
    if separation < 32. || !separation.is_finite() {
        return None;
    }
    let mut rows = intensity
        .iter()
        .enumerate()
        .filter(|(i, _)| grid.llr[*i] > 0.)
        .map(|(i, &y)| Row::new(grid, i, f64::from(y) - level))
        .collect::<Vec<_>>();
    let mut scale = 0.;
    for pass in 0..3 {
        let beta = fit(&rows, budget)?;
        for (row, d) in rows.iter_mut().zip(&mut white) {
            let mut e = row.y;
            for i in 0..row.length {
                e -= row.x[i] * beta[row.column[i] as usize];
            }
            row.error = e;
            *d = e.abs();
        }
        scale = (1.4826 * median(&mut white)).max(0.5);
        if !scale.is_finite() || scale > separation * 0.12 {
            return None;
        }
        if pass < 2 {
            for row in &mut rows {
                let z = row.error / (scale * if row.error > 0. { 2.5 } else { 4. });
                let h = (1. - z * z).max(0.);
                row.weight = h * h;
            }
        }
    }
    let mut costs = vec![u8::MAX; grid.llr.len()];
    let mut excess = 0;
    for row in rows {
        let z = row.error / scale;
        if z > 2.5 {
            excess += 1;
        }
        if z > 0. {
            // Ties deliberately remain ties in the binary filtration.
            costs[row.module] = 1 + (253. / (1. + z)).round() as u8;
        }
    }
    (excess >= 3 || grid.llr.contains(&0.)).then_some(costs)
}

fn aperture(
    read: impl Fn([f64; 2]) -> Option<f32> + Copy,
    geom: RectifiedGeom,
    step: Option<&super::phase::Step>,
    receipt: &mut ApertureEvidence,
    mut phases: Option<&mut Vec<[f32; 9]>>,
    budget: &BudgetTracker<'_>,
) -> Option<()> {
    let n = geom.qr_size;
    let d = receipt.radius;
    for r in 0..n {
        if r % 8 == 0 && !budget.has_time_budget() {
            return None;
        }
        for c in 0..n {
            let base = [c as f64 + 0.5, r as f64 + 0.5];
            let delta = step.map_or([0.; 2], |s| s.offset(base.map(|v| v / n as f64 - 0.5)));
            if delta.iter().any(|x| x.abs() > 0.7) {
                return None;
            }
            let p = core::array::from_fn(|i| {
                geom.content_offset + (base[i] + delta[i]) * geom.module_pitch
            });
            receipt.centers.push(p);
            let mut taps = [0.; 9];
            let mut at = 0;
            let mut sum = 0.;
            for dy in [-d, 0., d] {
                for dx in [-d, 0., d] {
                    let value = read([p[0] + dx, p[1] + dy])?;
                    sum += value;
                    taps[at] = value;
                    at += 1;
                }
            }
            if let Some(out) = phases.as_deref_mut() {
                out.push(taps);
            }
            receipt.luma.push(sum / 9.);
        }
    }
    Some(())
}

pub(crate) fn observe(
    read: impl Fn([f64; 2]) -> Option<f32> + Copy,
    geom: RectifiedGeom,
    grid: &SoftGrid,
    budget: &BudgetTracker<'_>,
) -> Option<super::RectifiedOutcome> {
    let size = grid.llr.len();
    if !budget.can_afford_us(220 + size as u64 * 2 / 3) || grid.llr.iter().any(|&x| !x.is_finite())
    {
        return None;
    }
    let start = budget.elapsed_us();
    let step = super::phase::estimate(read, geom, grid, budget)?;
    let phase_end = budget.elapsed_us();
    let mut receipt = ApertureEvidence {
        ordered_format: None,
        transfer: None,
        rail: None,
        visibility: None,
        response: None,
        source: None,
        boundaries: step.count,
        condition: step.condition,
        phase_rms: step.rms,
        tangent: step.delta,
        radius: geom.module_pitch * 0.14,
        centers: Vec::with_capacity(size),
        luma: Vec::with_capacity(size),
        costs: Vec::new(),
        thresholds: Vec::new(),
        admitted: Vec::new(),
        changed: Vec::new(),
        filled: Vec::new(),
        phase_us: phase_end.saturating_sub(start),
        sampling_us: 0,
        regression_us: 0,
        verification_us: 0,
    };
    aperture(read, geom, Some(&step), &mut receipt, None, budget)?;
    let soft = super::calibrate_raw_modules_to_llr(&receipt.luma, geom.qr_size, 1)?;
    let (m, t) = soft.structure_match_ratio(0.2);
    if t == 0 || m * 100 < t * 98 || !budget.has_time_budget() {
        return None;
    }
    let sampled = budget.elapsed_us();
    receipt.sampling_us = sampled.saturating_sub(phase_end);
    let ctx = super::ModuleOpticalContext::with_ledger(&soft, Some(budget.verification_ledger()));
    let payload = if let Some(hit) = super::decode_soft_grid_with_budget(&ctx, false, Some(budget))
    {
        hit
    } else {
        let first = budget.elapsed_us();
        receipt.costs = order(&receipt.luma, &soft, budget)?;
        receipt.regression_us = budget.elapsed_us().saturating_sub(first);
        // Use the measured format scores once. One exact copy must anchor
        // the other, and its support charge reduces the same parity budget
        // used by the ranked data columns. No trial with a patched header.
        let (read, support) = decode_punctured_grid_with_budget(&soft, &receipt.costs, budget)?;
        receipt.ordered_format = Some(OrderedFormat {
            distances: support.distances,
            reserve_bits: support.reserve_bits,
            anchor: support.masked_word,
            erased: support.erased,
        });
        receipt.thresholds = read.thresholds;
        receipt.admitted = read.admitted;
        receipt.changed = read.changed;
        receipt.filled = read.filled;
        read.payload
    };
    receipt.verification_us = budget
        .elapsed_us()
        .saturating_sub(sampled)
        .saturating_sub(receipt.regression_us);
    if !budget.has_time_budget() {
        return None;
    }
    Some(super::RectifiedOutcome {
        soft,
        payload: Some(payload),
        struct_matches: m,
        struct_max: t,
        aperture: Some(alloc::boxed::Box::new(receipt)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicBool;
    use qristal_codec::{
        encode_bytes, tables::zigzag_data_coords, EcLevel, EncodeOptions, Version,
    };
    use qristal_hal::{BudgetPolicy, FixedClock};

    #[test]
    fn a_signed_edge_step_and_a_ranked_repair_share_the_same_measurements() {
        for (v, mask, ecc, count, weak_copies) in [
            (1, 0, EcLevel::L, 8, 0),
            (2, 3, EcLevel::M, 19, 0),
            (4, 5, EcLevel::Q, 53, 0),
            (6, 6, EcLevel::H, 89, 0),
            (4, 5, EcLevel::Q, 53, 1),
            (4, 5, EcLevel::Q, 53, 2),
        ] {
            let version = Version::new(v).unwrap();
            let enc = encode_bytes(
                b"ray",
                EncodeOptions {
                    version: Some(version),
                    mask: Some(mask),
                    ec_level: ecc,
                    emit_utf8_eci: false,
                },
            )
            .unwrap();
            let n = enc.size;
            let geom = RectifiedGeom {
                qr_size: n,
                module_pitch: 10.,
                content_offset: 20.,
                output_size: (n + 4) * 10,
            };
            let mut intensities: Vec<_> = enc
                .modules
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    if d == 0 {
                        221. + 3. * ((i / n) as f32 / n as f32)
                    } else {
                        20.
                    }
                })
                .collect();
            let mut affected = Vec::new();
            for chunk in zigzag_data_coords(version).chunks_exact(8) {
                if affected.len() == count {
                    break;
                }
                if let Some(i) = chunk
                    .iter()
                    .map(|&(r, c)| usize::from(r) * n + usize::from(c))
                    .find(|&i| enc.modules[i] == 1)
                {
                    intensities[i] = if affected.len() % 5 == 1 { 254. } else { 233. };
                    affected.push(i as u16);
                }
            }
            // Place the first printed bit near the local decision boundary
            // in zero, one, or both format copies. Keep the same data damage.
            let copies = [
                qristal_codec::tables::FORMAT_COPY1_COORDS[0],
                qristal_codec::tables::format_copy2_coord(n, 0),
            ];
            for &(row, col) in &copies[..weak_copies] {
                let i = row * n + col;
                let (mut low, mut high) = (20., 221.);
                for _ in 0..12 {
                    intensities[i] = 0.5 * (low + high);
                    let grid =
                        super::super::calibrate_raw_modules_to_llr(&intensities, n, 1).unwrap();
                    if grid.llr[i] < 0. {
                        low = intensities[i];
                    } else {
                        high = intensities[i];
                    }
                }
            }
            let sample = |[x, y]: [f64; 2]| {
                let c = ((x - 20.) / 10. - 0.15).floor();
                let r = ((y - 20.) / 10. + 0.25).floor();
                (c >= 0. && r >= 0. && c < n as f64 && r < n as f64)
                    .then(|| intensities[r as usize * n + c as usize])
            };
            let probe = super::super::calibrate_raw_modules_to_llr(&intensities, n, 1).unwrap();
            let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
            let result = observe(sample, geom, &probe, &budget);
            if weak_copies == 2 {
                assert!(result.is_none());
                continue;
            }
            let result = result.unwrap();
            assert_eq!(result.payload.unwrap().raw_bytes, b"ray");
            let trace = result.aperture.unwrap();
            let support = trace.ordered_format.unwrap();
            assert_eq!(support.erased, [(weak_copies as u16) << 14, 0]);
            assert_eq!(support.distances, [0; 2]);
            assert_eq!(support.reserve_bits, if weak_copies == 0 { 1 } else { 29 });
            assert!(trace
                .luma
                .iter()
                .zip(&intensities)
                .all(|(l, r)| (l - r).abs() < 0.00007));
            let measured = super::super::calibrate_raw_modules_to_llr(&trace.luma, n, 1).unwrap();
            assert_eq!(result.soft.llr, measured.llr);
            assert!(trace.phase_rms[1] < 1e-5);
            let mut corrections = trace.changed.clone();
            for &(cell, dark) in &trace.filled {
                assert_eq!(result.soft.llr[usize::from(cell)], 0.);
                assert_eq!(dark, enc.modules[usize::from(cell)] != 0);
                if dark {
                    corrections.push(cell);
                }
            }
            affected.sort_unstable();
            corrections.sort_unstable();
            assert_eq!(corrections, affected);
            for (j, &[x, y]) in trace.centers.iter().enumerate() {
                assert!((x - (20. + (j % n) as f64 * 10. + 6.5)).abs() < 1e-4);
                assert!((y - (20. + (j / n) as f64 * 10. + 2.5)).abs() < 1e-4);
            }
            let stop = AtomicBool::new(true);
            let canceled = BudgetTracker::with_abort(
                &FixedClock(0),
                BudgetPolicy::realtime_42ms(),
                Some(&stop),
            );
            assert!(observe(
                |_| panic!("no read after cancellation"),
                geom,
                &probe,
                &canceled
            )
            .is_none());
            assert!(observe(|_| Some(100.), geom, &probe, &budget).is_none());
        }
    }
}
