//! Use transitions, independent of their sign, to observe chart parameters.
//! Inverse chart Jacobians express each optical residual in module units.
use super::{
    fit::{dot, System, DIM},
    Map, Point, Raster, Tracker,
};
use alloc::vec::Vec;

struct Edge {
    row: [f64; DIM],
    weight: f64,
    offset: f64,
}

impl Map {
    fn edge(&self, img: Raster<'_>, center: Point, axis: usize) -> Option<Edge> {
        let pos = self.local(center);
        let phi = self.basis(pos);
        let (q, w) = self.eval(&phi)?;
        let mut gradient = [self.coef[0], self.coef[1]];
        for k in 0..self.count {
            if phi[3 + k] <= 0. {
                continue;
            }
            for (j, row) in gradient.iter_mut().enumerate() {
                for (x, s) in row.iter_mut().zip(self.coef[3 + k]) {
                    *x += s * self.lines[k][j];
                }
            }
        }
        let jac = gradient.map(|[x, y, g]| {
            [
                (x - q[0] * g) / (w * self.n as f64),
                (y - q[1] * g) / (w * self.n as f64),
            ]
        });
        let [[a, b], [c, d]] = jac;
        let det = a * d - b * c;
        if det <= 1e-7 {
            return None;
        }
        let normal = if axis == 0 {
            [d / det, -c / det]
        } else {
            [-b / det, a / det]
        };
        let dir = jac[axis].map(|v| v * self.scale);
        let origin = self.sensor(q);
        let at = |i: i32| {
            let depth = f64::from(i) / 6.;
            f64::from(img.value([origin[0] + depth * dir[0], origin[1] + depth * dir[1]]))
        };
        let first = at(-3);
        let last = at(3);
        let gap = last - first;
        if first < 0. || last < 0. || gap.abs() < 2. {
            return None;
        }
        let vals = [first, at(-2), at(-1), at(0), at(1), at(2), last];
        if vals.iter().any(|&v| v < 0.) {
            return None;
        }
        let weight = (gap.abs() / 110.).min(1.).powi(2)
            * ((vals[1] - vals[5]).abs() / 105.).clamp(0.2, 1.)
            * (self.scale / dot(normal, normal).sqrt() / 1.6).min(1.);
        let mut sum = 0.;
        let mut mag = 0.;
        for (j, pair) in vals.windows(2).enumerate() {
            let g = ((pair[1] - pair[0]) * gap.signum()).max(0.);
            let eff = g * g.sqrt();
            sum += eff * (j as f64 - 2.5);
            mag += eff;
        }
        if mag <= 0. {
            return None;
        }
        let offset = sum / (6. * mag);
        let [dx, dy] = self.derivative(pos, &phi, q, w, false);
        let row = core::array::from_fn(|j| normal[0] * dx[j] + normal[1] * dy[j]);
        Some(Edge {
            row,
            weight,
            offset,
        })
    }

    pub fn align(&self, img: Raster<'_>, b: &Tracker<'_>) -> Option<Self> {
        if self.count == 2 {
            self.refine_phase::<18>(img, b)
        } else {
            self.refine_phase::<DIM>(img, b)
        }
    }

    fn refine_phase<const D: usize>(&self, img: Raster<'_>, b: &Tracker<'_>) -> Option<Self> {
        let mut steps = Vec::with_capacity(384);
        let mut mass = 0.;
        let mut probes = 0;
        let stride = (2 * self.n * self.n).div_ceil(680);
        for axis in 0..2 {
            for (idx, t) in (0..self.n * self.n).step_by(stride).enumerate() {
                if idx % 96 == 0 && !b.can_afford_us(350) {
                    return None;
                }
                let x = (t % self.n) as f64 + 1.;
                let y = (t / self.n) as f64 + 0.5;
                if self.count < 3 && x + y > self.n as f64 * 1.2 {
                    continue;
                }
                let pt = if axis == 0 { [x, y] } else { [y, x] };
                probes += 1;
                if let Some(edge) = self.edge(img, pt, axis) {
                    mass += edge.weight;
                    steps.push(edge);
                }
            }
        }
        if mass < 2. {
            return None;
        }
        let damp = 0.03 * mass / probes as f64;
        let mut sys = System::<D>::new();
        for e in &steps {
            let w = e.weight / (1. + (e.offset / 0.35).powi(2));
            sys.add(&e.row, e.offset, w, w + damp);
        }
        let delta = sys.solve(|_| (0.25, 0.))?;
        let mut limit = 1.0f64;
        for p in delta[8 + 3 * self.count..].chunks_exact(2) {
            limit = limit.max(p[0].abs() / 0.07).max(p[1].abs() / 0.042);
        }
        for e in steps {
            let d = delta.iter().zip(e.row).map(|(x, y)| x * y).sum::<f64>();
            limit = limit.max(d.abs() / 0.6);
        }
        let mut m = *self;
        m.update(&delta, 1. / limit);
        Some(m)
    }
}
