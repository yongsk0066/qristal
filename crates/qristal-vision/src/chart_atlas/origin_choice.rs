//! Compare two gauges at the *same* sensor samples. Each corner contributes
//! at most one 2x2 stencil, even if both branches assign that corner.
//! This ranks possible reads. Only LatticeRead and the codec can accept one.
use super::{sample_luma, BudgetTracker, LabeledLatticeSet, LatticeTransportState};
use qristal_codec::{tables::fixed_function_bit, Version};

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub(super) enum Support {
    #[default]
    Missing,
    Measured {
        signal: f32,
        mass: f32,
    },
}
impl Support {
    pub(super) fn measured(signal: f32, mass: f32) -> Self {
        if mass > 0. && mass.is_finite() && signal.is_finite() {
            Self::Measured { signal, mass }
        } else {
            Self::Missing
        }
    }
    pub(super) fn score(self) -> Option<f32> {
        match self {
            Self::Missing => None,
            Self::Measured { signal, mass } => Some(signal / mass),
        }
    }
    #[cfg(test)]
    pub(super) fn observe(&mut self, signal: f32, mass: f32) {
        let candidate = Self::measured(signal, mass);
        if candidate.score() > self.score() {
            *self = candidate;
        }
    }
}

/// An untried origin carries geometry only. Optical evidence expires on the
/// first return to the scheduler. Do not exclude a branch on a missing score.
pub(super) struct PendingOrigin {
    pub labels: LabeledLatticeSet,
    pub from_anchor: bool,
    pub tag: &'static str,
    pub reliable: Option<Vec<bool>>,
    pub sparse_tag: &'static str,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Comparison {
    pub common: [Support; 2],
    pub separate: [Support; 2],
    pub paired: u32,
    pub cost_us: u64,
    pub interrupted: bool,
}

impl Comparison {
    fn prefer_second(&self) -> bool {
        if let [Some(first), Some(second)] = self.common.map(Support::score) {
            // Ambiguous cell polarity cannot displace the gauge of the solve.
            if self.paired >= 4 {
                return second > first;
            }
        }
        false
    }
}

fn stencil(
    state: &LatticeTransportState,
    i: usize,
    gray: &[u8],
    w: usize,
    h: usize,
) -> Option<[f32; 4]> {
    let [x, y] = state.pts[i];
    let &[a, b, c, d] = state.local_frames.get(i)?;
    let [e, f, g, j] = state.basis;
    let p = [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)].map(|(u, v)| {
        let du = a * u + b * v;
        let dv = c * u + d * v;
        sample_luma(gray, w, h, [x + e * du + f * dv, y + g * du + j * dv])
    });
    if p.iter().any(|&v| v < 0.) {
        return None;
    }
    let mean = p.iter().sum::<f32>() * 0.25;
    Some(p.map(|x| x - mean))
}

/// A common observable has the same vertex and physical quadrant in both
/// hypotheses, and a known expected polarity in *both* QR layouts.
fn compare(
    gray: &[u8],
    w: usize,
    h: usize,
    state: &LatticeTransportState,
    a: &LabeledLatticeSet,
    b: &LabeledLatticeSet,
    budget: &BudgetTracker<'_>,
) -> Comparison {
    let start = budget.elapsed_us();
    let mut result = Comparison::default();
    let versions = [a, b].map(|l| Version::from_matrix_size(l.qr_size));
    if !budget.can_afford_us(900 + state.pts.len() as u64 / 3) {
        result.interrupted = true;
        return result;
    }
    let mut labels = vec![[None; 2]; state.pts.len()];
    for (idx, l) in [a, b].iter().enumerate() {
        for (&i, &z) in l.vertex_ids.iter().zip(&l.z_int) {
            labels[i][idx] = Some(z);
        }
    }
    let mut common = [0f32; 2];
    let mut mass = 0f32;
    let mut personal = [[0f32; 2]; 2];
    for (i, pair) in labels.into_iter().enumerate() {
        if i % 128 == 0 && !budget.can_afford_us(800) {
            return Comparison {
                interrupted: true,
                cost_us: budget.elapsed_us().saturating_sub(start),
                ..Comparison::default()
            };
        }
        if a.qr_size == b.qr_size && pair[0] == pair[1] {
            continue;
        }
        let mut contrast = None;
        for (cell, (du, dv)) in [(-1, -1), (0, -1), (-1, 0), (0, 0)].into_iter().enumerate() {
            let bits = [0, 1].map(|k| {
                let [x, y] = pair[k]?;
                let (r, c) = ((y + dv) as usize, (x + du) as usize);
                let v = versions[k]?;
                if r >= v.matrix_size() || c >= v.matrix_size() {
                    return None;
                }
                fixed_function_bit(v, r, c)
            });
            if bits == [None, None] {
                continue;
            }
            let Some(values) = *contrast.get_or_insert_with(|| stencil(state, i, gray, w, h))
            else {
                break;
            };
            let l = values[cell];
            if l == 0. {
                continue;
            }
            for (k, bit) in bits.iter().enumerate() {
                if let Some(truth) = bit {
                    let s = if *truth == 0 { l } else { -l };
                    personal[k][0] += s;
                    personal[k][1] += l.abs();
                    if bits[1 - k].is_some() && bits[0] != bits[1] {
                        common[k] += s;
                    }
                }
            }
            if matches!(bits, [Some(0), Some(1)] | [Some(1), Some(0)]) {
                mass += l.abs();
                result.paired += 1;
            }
        }
    }
    result.common = common.map(|v| Support::measured(v, mass));
    result.separate = personal.map(|[x, m]| Support::measured(x, m));
    result.cost_us = budget.elapsed_us().saturating_sub(start);
    result
}

pub(super) struct Decision {
    pub primary: LabeledLatticeSet,
    pub second: Option<PendingOrigin>,
    pub comparison: Comparison,
    pub anchored: bool,
}

pub(super) fn select(
    gray: &[u8],
    width: usize,
    height: usize,
    state: &LatticeTransportState,
    anchor: Option<LabeledLatticeSet>,
    vote: LabeledLatticeSet,
    tag: &'static str,
    budget: &BudgetTracker<'_>,
) -> Decision {
    let single = |primary, anchored| Decision {
        primary,
        anchored,
        second: None,
        comparison: Comparison::default(),
    };
    let Some(anchor) = anchor else {
        return single(vote, false);
    };
    if anchor.z_int.len() < 24 {
        return single(vote, false);
    }
    if vote.z_int.len() < 24 || anchor.same_assignment(&vote) {
        return single(anchor, true);
    }
    let comparison = compare(gray, width, height, state, &anchor, &vote, budget);
    let anchored = !comparison.prefer_second();
    let (primary, labels) = if anchored {
        (anchor, vote)
    } else {
        (vote, anchor)
    };
    Decision {
        primary,
        anchored,
        comparison,
        second: Some(PendingOrigin {
            labels,
            from_anchor: !anchored,
            reliable: None,
            sparse_tag: tag,
            tag,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn absence_does_not_outscore_negative_evidence() {
        let mut s = Support::default();
        s.observe(-4., 8.);
        s.observe(0., 0.);
        s.observe(f32::NAN, 1.);
        assert_eq!(s.score(), Some(-0.5));
        assert_eq!(Support::measured(0., 10.).score(), Some(0.));
    }
    #[test]
    fn order_of_symmetric_measurements_has_no_effect_on_physical_winner() {
        let mut c = Comparison {
            paired: 12,
            common: [Support::measured(-3., 5.), Support::measured(3., 5.)],
            ..Comparison::default()
        };
        assert!(c.prefer_second());
        c.common.reverse();
        assert!(!c.prefer_second());
        c.common = [Support::Missing, Support::measured(1., 1.)];
        assert!(!c.prefer_second());
    }
}
