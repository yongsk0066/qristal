//! Minimum-motion correction constrained by finder centers. Lines and
//! projective denominators are fixed, so the sensor displacement is
//! *linear* in the five vector coefficients. The two components share
//! the same Gram matrix.
use super::{Map, Point};
use qristal_hal::linalg::solve_damped_linear_system;
impl Map {
    pub(super) fn pin(&self, anchors: &[(u8, Point)], strength: f64) -> Option<(Self, f64)> {
        if self.count != 2 || anchors.len() != 3 {
            return None;
        }
        let mut gram = [[0.; 5]; 5];
        let mut rhs = [[0.; 5]; 2];
        let mut count = 0;
        let mut seen = 0_u8;
        let mut max_d = 0.0_f64;
        let n = self.n as f64;
        let feature = |z| {
            let phi = self.basis(self.local(z));
            let (value, w) = self.eval(&phi)?;
            Some((value, core::array::from_fn::<_, 5, _>(|i| phi[i] / w)))
        };
        for i in 0..10 {
            for j in 0..10 {
                if i + j >= 12 {
                    continue;
                }
                let z = [(i as f64 + 0.5) * n * 0.1, (j as f64 + 0.5) * n * 0.1];
                let (_, phi) = feature(z)?;
                for a in 0..5 {
                    for b in 0..5 {
                        gram[a][b] += phi[a] * phi[b];
                    }
                }
                count += 1;
            }
        }
        let w = count as f64 * strength;
        for &(role, target) in anchors {
            let at = match role {
                0 => [3.5, 3.5],
                1 => [n - 3.5, 3.5],
                2 => [3.5, n - 3.5],
                _ => return None,
            };
            seen |= 1 << role;
            let (q, phi) = feature(at)?;
            let delta = [0, 1].map(|i| (target[i] - self.center[i]) / self.scale - q[i]);
            max_d = max_d.max(super::fit::dot(delta, delta).sqrt() * n);
            for a in 0..5 {
                for b in 0..5 {
                    gram[a][b] += w * phi[a] * phi[b];
                }
                for i in 0..2 {
                    rhs[i][a] += w * phi[a] * delta[i];
                }
            }
        }
        if seen != 7 {
            return None;
        }
        let mut out = *self;
        for (k, b) in rhs.iter().enumerate() {
            let sol = solve_damped_linear_system(gram.as_flattened(), b, 5, 0.002 * count as f64)?;
            for (x, &v) in out.coef.iter_mut().zip(&sol) {
                if !v.is_finite() {
                    return None;
                }
                x[k] += v;
            }
        }
        Some((out, max_d))
    }
}

pub(super) fn centers(state: &super::LatticeTransportState) -> Option<[(u8, Point); 3]> {
    if state.finder_rings.len() != 3 {
        return None;
    }
    let mut points = [(0, [0.; 2]); 3];
    for (r, slot) in state.finder_rings.iter().zip(&mut points) {
        let [a, b, c, d] = r.rings[0];
        let cross = |[x, y]: Point, [u, v]: Point| x * v - y * u;
        let sub = |[x, y]: Point, [u, v]: Point| [x - u, y - v];
        let (u, v) = (sub(c, a), sub(d, b));
        let ratio = cross(sub(b, a), v) / cross(u, v);
        if !(0.0..1.0).contains(&ratio) {
            return None;
        }
        *slot = (r.role, [a[0] + ratio * u[0], a[1] + ratio * u[1]]);
    }
    Some(points)
}
