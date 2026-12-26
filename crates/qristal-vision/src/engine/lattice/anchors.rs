//! Measured observations indexed by *assigned* role. A projected location
//! can position the image-key grid, but cannot contribute a finder sample.
use super::*;

#[derive(Clone, Copy)]
pub(in crate::engine) enum Anchors {
    Three([(u8, FinderObs); 3]),
    Two([(u8, FinderObs); 2]),
}

impl Anchors {
    pub(in crate::engine) fn from_seed(kind: &HypothesisKind) -> Option<Self> {
        match kind {
            HypothesisKind::ThreeFinder(p) => Some(Self::Three([(0, p.tl), (1, p.tr), (2, p.bl)])),
            HypothesisKind::TwoFinder(p) => Some(Self::Two(
                crate::lattice_transport::two_finder_pairs(p.first, p.second, p.role),
            )),
            HypothesisKind::DirectChart { .. } => None,
        }
    }
    pub(in crate::engine) fn measured(&self) -> &[(u8, FinderObs)] {
        match self {
            Self::Three(x) => x,
            Self::Two(x) => x,
        }
    }
    pub(super) fn refine(&mut self, gray: &[u8], w: usize, h: usize) {
        let slice: &mut [(u8, FinderObs)] = match self {
            Self::Three(x) => x,
            Self::Two(x) => x,
        };
        for (_, f) in slice {
            *f = crate::arena_pyramid::refine_coarse_finder_on_l0(*f, gray, w, h);
        }
    }
    pub(super) fn order(&self, triple: Option<&ThreeFinderPose>, remaining: u64) -> [View; 3] {
        if let Some(p) = triple {
            return observation::order(p, remaining);
        }
        // The median of two measured widths is their midpoint. No
        // three-ring classifier is run on this extrapolated coordinate frame.
        let a = self.measured()[0].1.size;
        let b = self.measured()[1].1.size;
        let mean = 0.5 * (a + b);
        observation::order_for_widths([a.min(b), mean, a.max(b)], mean, remaining)
    }
    pub(in crate::engine) fn support(&self) -> Option<Support> {
        let mut points = match self {
            Self::Three(t) => t.map(|(_, f)| (f.cx, f.cy)),
            Self::Two(pair) => {
                let ([x, y], [ux, vx, uy, vy], n, pitch) =
                    crate::lattice_transport::finder_basis(pair)?;
                if pitch < 2.6 || !pitch.is_finite() {
                    return None;
                }
                let s = (n - 7) as f64;
                [(x, y), (x + s * ux, y + s * uy), (x + s * vx, y + s * vy)]
            }
        };
        let mut mask = 0;
        for &(role, f) in self.measured() {
            points[role as usize] = (f.cx, f.cy);
            mask |= 1u8 << role;
        }
        points
            .iter()
            .all(|(x, y)| x.is_finite() && y.is_finite())
            .then_some(Support { points, mask })
    }
}

#[derive(Clone, Copy)]
pub(in crate::engine) struct Support {
    pub(in crate::engine) points: [(f64, f64); 3],
    pub(in crate::engine) mask: u8,
}
