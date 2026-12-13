//! Parameters and observations for the accepted full-line CHART fit.
//! Independent of the interpolation mesh. Never regenerate these from
//! displayed quadrilaterals or the output bits.
use alloc::vec::Vec;

/// For q = (u/N - 1/2, v/N - 1/2, 1), the homogeneous image point is
/// `sum(q_i * terms[i]) + sum(max(0, lines[j] · q) * terms[3+j])`.
/// The first two output components refer to sensor pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct CreaseMap {
    pub lines: Vec<[f64; 3]>,
    pub terms: Vec<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PinComparison {
    /// Centers of the observed finder quadrilaterals in TL, TR, BL order.
    pub centers: [[f64; 2]; 3],
    /// Seed after the minimum-motion update and before any phase steps.
    pub proposed: CreaseMap,
    pub original_score: f64,
    pub proposed_score: f64,
    pub compared_steps: usize,
    pub selected: bool,
}

/// A row-major sample of the 5 × 5 far alignment pattern during search.
/// These taps rank a candidate and do not replace its final module reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreaseTap {
    pub sensor: [f64; 2],
    pub luma: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CreaseFit {
    pub transferred: bool,
    pub interior: bool,
    pub initial: CreaseMap,
    pub pins: Option<PinComparison>,
    pub seed: CreaseMap,
    pub proposal: CreaseMap,
    pub fitted: CreaseMap,
    /// Each entry is (low facet, high facet, line index).
    pub edges: Vec<[usize; 3]>,
    pub taps: Vec<CreaseTap>,
    pub seed_score: f64,
    pub sibling_score: Option<f64>,
    pub target_score: f32,
    pub rank_score: f32,
    pub trials: usize,
    pub shortlist: usize,
    pub selected_index: usize,
    pub interior_steps: usize,
    pub final_steps: usize,
    pub fit_us: u64,
    pub search_us: u64,
    pub refine_us: u64,
}

impl CreaseFit {
    /// Compose an axis-aligned crop or sensor resize with every
    /// intermediate map. Module addresses and normalized lines stay fixed.
    pub fn remap(&mut self, offset: [f64; 2], scale: [f64; 2]) {
        let transform = |m: &mut CreaseMap| {
            for h in &mut m.terms {
                for i in 0..2 {
                    h[i] = scale[i] * h[i] + offset[i] * h[2];
                }
            }
        };
        let point = |p: &mut [f64; 2]| {
            for i in 0..2 {
                p[i] = scale[i] * p[i] + offset[i];
            }
        };
        transform(&mut self.initial);
        transform(&mut self.seed);
        transform(&mut self.proposal);
        transform(&mut self.fitted);
        if let Some(pin) = &mut self.pins {
            transform(&mut pin.proposed);
            for p in &mut pin.centers {
                point(p);
            }
        }
        for tap in &mut self.taps {
            point(&mut tap.sensor);
        }
    }
}

/// One bounded observation, in the *frame* clock of its parent. A
/// completed miss describes only the selected beam and enabled verifier.
/// It is not a proof about the scene or about all address hypotheses.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProjectionWork {
    pub interior: bool,
    /// Bit zero is the selected address field, bit one the transported tree.
    /// No optical sample or result is cached between exposures.
    pub reused: u8,
    pub fitted: u8,
    pub stage: &'static str,
    pub outcome: &'static str,
    pub reason: &'static str,
    pub reserve_us: u64,
    pub start_us: u64,
    pub limit_us: u64,
    pub elapsed_us: u64,
    pub spill_us: u64,
    pub shortlist: u8,
    pub selected: u8,
    pub tried: u8,
    pub evaluations: [u64; 2],
    pub trials: [u64; 2],
    pub spent_q48: [u64; 2],
}
