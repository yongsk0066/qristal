//! Low-rank projective response of the existing 65 by 65 phase PDE.
//! Each sample is a displacement in *module* coordinates. Transport the
//! sensor tangent through the differential of the current warp, rather
//! than adding an image pixel displacement to a phase in modules.
use super::{
    profile::{Linearization, Stencil, Step},
    sample_grid_coord, SURFACE_GRID_N,
};
use crate::chart_atlas::joint::{Coupling, Tangent};
use qristal_hal::BudgetTracker;
use qristal_trace::SurfaceFitEvidence;

pub(crate) struct Context<'a, 'c> {
    pub chart: Option<&'a mut Coupling>,
    pub report: Option<&'a mut SurfaceFitEvidence>,
    pub budget: &'a BudgetTracker<'c>,
}

impl<'a, 'c> Context<'a, 'c> {
    pub(crate) fn phase_only(budget: &'a BudgetTracker<'c>) -> Self {
        Self {
            chart: None,
            report: None,
            budget,
        }
    }
}

pub(super) struct Phase<'a> {
    pub grid: &'a [f32],
    pub side: usize,
    pub offset: f64,
    pub pitch: f64,
    pub w: [&'a [f32]; 2],
    pub dx: [&'a [f32]; 2],
    pub dy: [&'a [f32]; 2],
    pub data: [&'a [f32]; 2],
}
pub(super) struct Update {
    step: Step,
    pub flow: [Vec<f32>; 2],
}
impl Update {
    pub fn record(self, ctx: &mut Context<'_, '_>, gain: f32) {
        if let Some(c) = &mut ctx.chart {
            c.tangent.advance(&self.step.delta, f64::from(gain));
        }
        if let Some(r) = &mut ctx.report {
            r.phase_steps += 1;
            r.record(
                self.step.condition,
                self.step.relative_defect,
                self.step.iterations,
            );
        }
    }
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}
impl Phase<'_> {
    fn row(
        &self,
        chart: &Coupling,
        t: &Tangent,
        i: usize,
        a: &mut [f64],
        b: &mut [f64],
    ) -> Option<()> {
        let span = (self.side - 1) as f64;
        let n = chart.n;
        let x = (i % self.side) as f64;
        let y = (i / self.side) as f64;
        let p = [x, y].map(|q| (q / span - self.offset) / self.pitch);
        if !p.iter().all(|&z| (0.0..n as f64).contains(&z)) {
            return None;
        }
        let f = usize::from(chart.faces[p[1] as usize * n + p[0] as usize]);
        t.jacobian(f, p, a, b)?;
        let gn = SURFACE_GRID_N;
        let sample = |u: f64, v: f64| {
            sample_grid_coord(
                self.grid,
                gn,
                (u * (gn - 1) as f64 / span) as f32,
                (v * (gn - 1) as f64 / span) as f32,
            )
        };
        let jac = |u: f64, v: f64| {
            let left = sample(x - u, y - v);
            let right = sample(x + u, y + v);
            let m = 0.5 / (self.pitch * span);
            [
                f64::from(right.0 - left.0) * m,
                f64::from(right.1 - left.1) * m,
            ]
        };
        let [xx, yx] = jac(1., 0.);
        let [xy, yy] = jac(0., 1.);
        let det = xx * yy - xy * yx;
        if !det.is_finite() || det.abs() <= 0.01 * (xx * xx + xy * xy + yx * yx + yy * yy).max(0.1)
        {
            return None;
        }
        for (sx, sy) in a.iter_mut().zip(b) {
            (*sx, *sy) = ((yy * *sx - xy * *sy) / det, (xx * *sy - yx * *sx) / det);
        }
        Some(())
    }
    pub fn solve(&self, context: &Context<'_, '_>) -> Option<Update> {
        let chart = context.chart.as_deref()?;
        let budget = context.budget;
        let t = &chart.tangent;
        let d = t.dim();
        let len = self.side * self.side;
        if d > 24 || !budget.can_afford_us(1800 + len as u64 * d as u64 / 14) {
            return None;
        }
        let mut model = Linearization::new(d, 2 * len, 2 * len);
        let mut a = vec![0.; d];
        let mut b = vec![0.; d];
        let mut supported = vec![false; len];
        for (i, present) in supported.iter_mut().enumerate() {
            if i % 128 == 0 && !budget.can_afford_us(900) {
                return None;
            }
            // Zero-weight cells do not participate in the rank. A cell
            // with an unusable pullback does not invent a projective row.
            if (self.w[0][i] > 0. || self.w[1][i] > 0.)
                && self.row(chart, t, i, &mut a, &mut b).is_some()
            {
                *present = true;
                for k in 0..2 {
                    let row = Stencil {
                        node: [2 * i + k; 4],
                        weight: [1., 0., 0., 0.],
                    };
                    model.add(
                        if k == 0 { &a } else { &b },
                        row,
                        f64::from(self.data[k][i]),
                        f64::from(self.w[k][i]),
                    );
                }
            }
            // Use exactly the lagged diffusivities and cuts of this SOR
            // sweep, with no isotropic shortcut across a measured crease.
            for k in 0..2 {
                let j = 2 * i + k;
                if i % self.side + 1 < self.side {
                    model.link(j, j + 2, f64::from(self.dx[k][i]));
                }
                if i + self.side < len {
                    model.link(j, j + 2 * self.side, f64::from(self.dy[k][i]));
                }
            }
        }
        let step = model.solve(0.018, 0.001, 64, budget)?;
        #[cfg(test)]
        eprintln!(
            "phase check defect {} gain {}",
            step.relative_defect, step.predicted_gain
        );
        if step.relative_defect > 0.03 || !budget.can_afford_us(700) {
            return None;
        }
        let mut flow = [vec![0f32; len], vec![0f32; len]];
        let mut base = 0.;
        let mut after = 0.;
        for (i, &present) in supported.iter().enumerate() {
            if i % 128 == 0 && !budget.can_afford_us(350) {
                return None;
            }
            let have = self.row(chart, t, i, &mut a, &mut b).is_some();
            for k in 0..2 {
                let projective = if have {
                    dot(if k == 0 { &a } else { &b }, &step.delta)
                } else {
                    0.
                };
                let v = step.residual[2 * i + k] + projective;
                // No independent clamp on a projective coefficient. A
                // failed trust-region test returns the old PDE proposal.
                if !v.is_finite() || v.abs() > 4. {
                    return None;
                }
                flow[k][i] = v as f32;
                if present {
                    let r = f64::from(self.data[k][i]);
                    let w = f64::from(self.w[k][i]);
                    base += w * r * r;
                    after += w * (r - v).powi(2);
                }
            }
        }
        (after < base).then_some(Update { step, flow })
    }
}

#[cfg(test)]
mod tests {
    use super::super::SurfaceFieldSolver;
    use super::*;
    use qristal_hal::{BudgetPolicy, FixedClock};
    #[test]
    fn real_phase_rows_use_pullback_and_reject_missing_axes() {
        let n = 33;
        let side = 65;
        let len = side * side;
        let pitch = 1. / (n + 4) as f64;
        let offset = 2. * pitch;
        let gn = SURFACE_GRID_N;
        let coords = (0..gn * gn)
            .flat_map(|i| {
                let q = |u: usize| ((u as f64 / (gn - 1) as f64 - offset) / pitch) as f32;
                [7. * q(i % gn) + 42., 5. * q(i / gn) + 31.]
            })
            .collect::<Vec<_>>();
        let linear = Tangent::from_fit(&[], &[], &[vec![]], &[7., 0., 42., 0., 5., 31., 0., 0.]);
        let mut c = Coupling {
            n,
            faces: vec![0; n * n],
            tangent: linear,
        };
        let clock = FixedClock(0);
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        let mut stats = SurfaceFitEvidence::default();
        let mut context = Context {
            chart: Some(&mut c),
            report: Some(&mut stats),
            budget: &budget,
        };
        let w = vec![1f32; len];
        let zero = vec![0f32; len];
        let wx = vec![0.6f32; len];
        let mut x = vec![0f32; len];
        let mut y = x.clone();
        for i in 0..len {
            x[i] = 0.15 + 0.0005 * (i % side) as f32;
            y[i] = -0.21 + 0.001 * (i / side) as f32;
        }
        let mut phase = Phase {
            grid: &coords,
            side,
            pitch,
            offset,
            w: [&w, &w],
            dx: [&wx, &wx],
            dy: [&wx, &wx],
            data: [&x, &y],
        };
        let update = phase.solve(&context).unwrap();
        let mut err = 0.;
        let mut num = 0;
        for i in 0..len {
            if !(6..=58).contains(&(i % side)) || !(6..=58).contains(&(i / side)) {
                continue;
            }
            err += (update.flow[0][i] - x[i]).powi(2) + (update.flow[1][i] - y[i]).powi(2);
            num += 1;
        }
        let rms = (err / num as f32).sqrt();
        eprintln!(
            "phase flow RMS {rms:e} module defect {:?} iters {}",
            update.step.relative_defect, update.step.iterations
        );
        assert!(rms < 0.004);
        update.record(&mut context, 0.85);
        phase.w = [&w, &zero];
        assert!(phase.solve(&context).is_none());
        assert_eq!(stats.phase_steps, 1);
    }
    #[test]
    fn invalid_bilinear_retraction_is_atomic() {
        let n = SURFACE_GRID_N;
        let mut solver = SurfaceFieldSolver::default();
        let coords = (0..n * n)
            .flat_map(|i| [(i % n) as f32, (i / n) as f32])
            .collect::<Vec<_>>();
        solver.set_existing_grid(&coords);
        let mut shift = vec![0.; n * n];
        shift[n * 12 + 13] = -2.;
        let zero = vec![0.; n * n];
        let base = vec![1.; (n - 1) * (n - 1)];
        assert!(!solver.try_joint_shift(&shift, &zero, 1., n, 1., &base));
        assert_eq!(solver.grid_coords_slice(), coords);
        assert!(solver.try_joint_shift(&shift, &zero, 1., n, 0.25, &base));
    }
}
