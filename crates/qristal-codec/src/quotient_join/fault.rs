//! Same assignment in every shortened RS block. The 128-bit key is a
//! necessary filter for t=0. It is never used to rule out t>0.
use super::*;
use crate::syndrome::{BlockQuotient, Feasibility, Syndrome};
use qristal_hal::BudgetTracker;

#[derive(Clone, Copy, Debug)]
pub struct JoinLimits {
    /// Per-block radius in known symbols. 0=strict. Up to four.
    pub radius: usize,
    /// Fuel for full checks, quotient probes and witness branching.
    pub work: usize,
    pub retain: usize,
    pub verify: usize,
}
impl Default for JoinLimits {
    fn default() -> Self {
        Self {
            radius: 1,
            work: 32768,
            retain: 64,
            verify: 12,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JoinStatus {
    /// A joint assignment was feasible. Does not imply a payload.
    Feasible,
    /// No assignment in the fully searched finite formats and explicit
    /// erasure/error model. Says nothing about unexplored QR hypotheses.
    Inconsistent,
    #[default]
    Incomplete,
}
/// Diagnostic counts include failures. Counts for each tried format are
/// accumulated. On a stop, counts of visited assignments are lower bounds.
#[derive(Clone, Debug, Default)]
pub struct JoinReport {
    pub status: JoinStatus,
    pub formats: usize,
    pub combinations: usize,
    pub max_key_bits: usize,
    pub strict_matches: usize,
    pub strict_collisions: usize,
    /// Fully determined data projections checked with the shared parser.
    pub syntax_checked: usize,
    /// Infeasible syntax in the entire admitted error ball, before truncation.
    pub syntax_rejected: usize,
    pub legacy_unretained: usize,
    pub legacy_unverified: usize,
    pub exact_matches: usize,
    pub one_error_matches: usize,
    pub higher_matches: usize,
    pub probes: usize,
    /// Supports rejected for the entire affine relaxation of the assignments.
    pub supports_pruned: usize,
    pub supports_tested: usize,
    pub checked: usize,
    pub dropped: usize,
    pub unverified: usize,
    pub verified: usize,
    pub work: usize,
    pub budget_stop: bool,
    pub ledger_stop: bool,
    pub clipped: bool,
    pub search_complete: bool,
}
impl JoinReport {
    pub(super) fn more(&mut self, limits: JoinLimits, budget: Option<&BudgetTracker<'_>>) -> bool {
        if self.work >= limits.work || budget.is_some_and(|b| !b.has_time_budget()) {
            self.budget_stop = true;
            return false;
        }
        self.work += 1;
        true
    }
    pub(super) fn finish(&mut self) {
        self.search_complete =
            self.formats > 0 && !self.budget_stop && !self.ledger_stop && !self.clipped;
        if self.search_complete && self.status != JoinStatus::Feasible {
            self.status = JoinStatus::Inconsistent;
        }
    }
}

/// A zero log-likelihood is an unknown observation. Project using the
/// union over alternatives, then remove the inactive erasures for each
/// survivor. Treating this superset as the exact erasure mask is unsound.
pub(super) struct Block {
    pub q: BlockQuotient,
    pub base: Syndrome,
    pub deltas: Vec<Vec<Syndrome>>,
    pub unknown: Vec<u8>,
    pub conditional: Vec<(usize, usize, u8, u16)>, // island, symbol, bit, options with a zero LLR
}
impl Block {
    pub fn syndrome(
        &self,
        choice: u64,
        range: core::ops::Range<usize>,
        mut s: Syndrome,
    ) -> Syndrome {
        for ii in range {
            s ^= self.deltas[ii][digit(choice, ii)];
        }
        s
    }
    pub fn mask(&self, choice: u64) -> Vec<u8> {
        let mut u = self.unknown.clone();
        for &(ii, j, bit, zero) in &self.conditional {
            if zero & (1 << digit(choice, ii)) == 0 {
                u[j] &= !bit;
            }
        }
        u
    }
    /// Ceiling of log2 of a union bound for known-symbol supports.
    /// Include partial symbols too, conservatively counting all 255 changes.
    fn remaining(&self, radius: usize) -> usize {
        let n = self.q.known_positions().count() + self.conditional.len();
        let n = n.min(self.q.n);
        let mut count = 1u128;
        let mut combinations = 1u128;
        for t in 1..=radius.min(n) {
            combinations = combinations * (n + 1 - t) as u128 / (t as u128);
            count += combinations * 255u128.pow(t as u32);
        }
        self.q
            .dimension()
            .saturating_sub((128 - (count - 1).leading_zeros()) as usize)
    }
}

pub(super) fn admit(
    ctx: &ModuleOpticalContext<'_>,
    blocks: &[Block],
    pairs: usize,
    radius: usize,
) -> bool {
    let rv = blocks.iter().map(|b| b.remaining(radius)).sum();
    ctx.ledger
        .is_none_or(|led| led.try_admit_trials(0, rv, pairs as u64).is_some())
}

#[inline]
pub(super) fn digit(code: u64, ii: usize) -> usize {
    ((code >> (4 * ii)) & 15) as usize
}

#[derive(Clone, Copy)]
pub(super) struct Half {
    pub code: u64,
    pub cost: f32,
    pub key: u128,
}
pub(super) fn halves(
    islands: &[DisconnectedIsland<'_>],
    keys: &[Vec<u128>],
    size: usize,
    range: core::ops::Range<usize>,
    base: u128,
) -> Vec<Half> {
    (0..size)
        .map(|mut i| {
            let mut h = Half {
                code: 0,
                cost: 0.,
                key: base,
            };
            for ii in range.clone().rev() {
                let k = islands[ii].options.len();
                let oi = i % k;
                i /= k;
                h.code |= (oi as u64) << (4 * ii);
                h.cost += islands[ii].options[oi].prior_cost;
                h.key ^= keys[ii][oi];
            }
            h
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(super) struct Candidate {
    pub code: u64,
    pub cost: f32,
    pub radius: usize,
}

pub(super) struct Search<'a, 'b> {
    pub projection: Option<syntax::Projection<'a>>,
    pub blocks: &'a [Block],
    pub left: &'a [Half],
    pub right: &'a [Half],
    pub split: usize,
    pub limits: JoinLimits,
    pub budget: Option<&'a BudgetTracker<'b>>,
    pub stats: &'a mut JoinReport,
    pub found: Vec<Candidate>,
}

impl Search<'_, '_> {
    pub(super) fn more(&mut self) -> bool {
        self.stats.more(self.limits, self.budget)
    }
    pub(super) fn check(&mut self, l: Half, r: Half, t: usize) -> bool {
        self.check_seeded(l, r, t, None)
    }
    pub(super) fn check_seeded(
        &mut self,
        l: Half,
        r: Half,
        t: usize,
        seed: Option<sieve::Seed>,
    ) -> bool {
        if !self.more() {
            return false;
        }
        self.stats.checked += 1;
        let code = l.code | r.code;
        let mut radius = 0;
        let mut corrections = Vec::new();
        for (index, b) in self.blocks.iter().enumerate() {
            let s = b.syndrome(code, 0..b.deltas.len(), b.base);
            let mut q = &b.q;
            let specific;
            if !b.conditional.is_empty() {
                let Some(matched) = BlockQuotient::new_until(b.q.ec, &b.mask(code), || self.more())
                else {
                    return false;
                };
                specific = matched;
                q = &specific;
            }
            if q.remainder(s).is_zero() {
                continue;
            }
            if t == 0 {
                self.stats.strict_collisions += 1;
                return true;
            }
            // A hash collision or a tightened erasure mask may invalidate
            // this support. Fall back to the full search on the same ID.
            if let Some(h) = seed.filter(|h| h.block == index) {
                if let Some(v) = h.verify(q, s) {
                    radius = radius.max(v.len());
                    if self.projection.is_some() {
                        corrections.push((index, v));
                    }
                    continue;
                }
            }
            match q.search(s, 1, || self.more()) {
                Feasibility::Feasible(locations) => {
                    if self.projection.is_some() {
                        corrections.push((index, locations));
                    }
                    radius = radius.max(1);
                    continue;
                }
                Feasibility::Incomplete => return false,
                Feasibility::Inconsistent if t == 1 => return true,
                Feasibility::Inconsistent => {}
            }
            match q.search(s, t, || self.more()) {
                Feasibility::Feasible(v) => {
                    radius = radius.max(v.len());
                    if self.projection.is_some() {
                        corrections.push((index, v));
                    }
                }
                Feasibility::Incomplete => return false,
                Feasibility::Inconsistent => return true,
            }
        }
        // Strict and t=1 passes have already visited all lower shells.
        if radius < t.min(2) {
            return true;
        }
        self.stats.status = JoinStatus::Feasible;
        match radius {
            0 => self.stats.exact_matches += 1,
            1 => self.stats.one_error_matches += 1,
            _ => self.stats.higher_matches += 1,
        }
        if let Some(p) = &self.projection {
            let verdict = p.inspect(code, self.blocks, &corrections, || {
                self.stats.more(self.limits, self.budget)
            });
            if self.stats.budget_stop {
                return false;
            }
            if verdict != syntax::Verdict::Undetermined {
                self.stats.syntax_checked += 1;
                if verdict == syntax::Verdict::Invalid {
                    self.stats.syntax_rejected += 1;
                    return true;
                }
            }
        }
        let cand = Candidate {
            code,
            cost: l.cost + r.cost,
            radius,
        };
        let idx = self
            .found
            .partition_point(|c| (c.radius, c.cost, c.code) < (cand.radius, cand.cost, cand.code));
        if self.found.len() == self.limits.retain {
            self.stats.clipped = true;
            self.stats.dropped += 1;
            if idx == self.found.len() {
                return true;
            }
            self.found.pop();
        }
        self.found.insert(idx, cand);
        true
    }

    pub fn strict(&mut self, key_bits: usize) -> bool {
        let mut count = 0;
        for &r in self.right {
            if !self.more() {
                return false;
            }
            let start = self.left.partition_point(|l| l.key < r.key);
            let end = self.left.partition_point(|l| l.key <= r.key);
            count += end - start;
            self.stats.strict_matches += end - start;
            for &l in &self.left[start..end] {
                if !self.check(l, r, 0) {
                    return false;
                }
            }
        }
        let kept = if key_bits < 16 { 0 } else { count.min(64) };
        self.stats.legacy_unretained += count - kept;
        self.stats.legacy_unverified += kept.saturating_sub(12);
        true
    }

    pub fn full(&mut self, t: usize) -> bool {
        for &r in self.right {
            for &l in self.left {
                if !self.check(l, r, t) {
                    return false;
                }
            }
        }
        true
    }

    pub fn pairs(&mut self) -> bool {
        if let Some(ok) = sieve::minors(self, 2) {
            return ok;
        }
        let Some((index, b)) = self
            .blocks
            .iter()
            .enumerate()
            .max_by_key(|(_, b)| b.q.dimension())
        else {
            return false;
        };
        if b.q.dimension() == 0 && self.blocks.iter().all(|b| b.conditional.is_empty()) {
            return true;
        }
        sieve::probe(self, index, 2)
    }

    /// Probe one informative block. For any valid common assignment its
    /// residual on that block is zero or lies in one of the V_j. Other
    /// blocks must pass with exactly the same choice, never independent IDs.
    pub fn one(&mut self) -> bool {
        if let Some(ok) = sieve::minors(self, 1) {
            return ok;
        }
        let Some((index, b)) = self
            .blocks
            .iter()
            .enumerate()
            .max_by_key(|(_, b)| b.q.dimension())
        else {
            return false;
        };
        if b.q.dimension() == 0 && self.blocks.iter().all(|b| b.conditional.is_empty()) {
            return true;
        }
        // Direct recurrence on small sets avoids sorting a table per position.
        let count = self.left.len() * self.right.len();
        if count <= 4 || (b.q.whole_symbols() && count <= b.q.n * 4) || b.q.dimension() == 0 {
            return self.full(1);
        }
        let q = &b.q;
        if !q.whole_symbols() || b.q.dimension() < 16 {
            return sieve::probe(self, index, 1);
        }
        let left = self
            .left
            .iter()
            .map(|l| b.syndrome(l.code, 0..self.split, b.base));
        let right = self
            .right
            .iter()
            .map(|r| b.syndrome(r.code, self.split..b.deltas.len(), Syndrome::default()));
        let residuals: Vec<_> = left.chain(right).map(|s| q.remainder(s)).collect();
        // For a whole-symbol erasure the shortened recurrence kills
        // exactly the erased sequence and the candidate impulse at j.
        let seq: Vec<_> = residuals.iter().map(|&s| q.annihilate(s)).collect();
        let mut table = Vec::with_capacity(self.left.len());
        for (trial, j) in q.known_positions().enumerate() {
            if !self.more() {
                return false;
            }
            let key = |i: usize| q.recurrence_key(&seq[i], j);
            table.clear();
            for i in 0..self.left.len() {
                if i % 128 == 0 && !self.more() {
                    return false;
                }
                table.push((key(i), i));
            }
            table.sort_unstable();
            for (ri, &r) in self.right.iter().enumerate() {
                if ri % 64 == 0 && !self.more() {
                    return false;
                }
                self.stats.probes += 1;
                let right = self.left.len() + ri;
                let k = key(right);
                let start = table.partition_point(|x| x.0 < k);
                for &(p, i) in &table[start..] {
                    if p != k {
                        break;
                    }
                    let z = residuals[i] ^ residuals[right];
                    // At least two effective check bytes remain. Nonzero
                    // impulses at different positions cannot agree.
                    if trial > 0 && z.is_zero() {
                        continue;
                    }
                    if !self.check(self.left[i], r, 1) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn block(
        slots: usize,
        mask: Vec<u8>,
        base: &[(usize, u8)],
        variants: &[Vec<Vec<(usize, u8)>>],
    ) -> Block {
        let q = BlockQuotient::new(slots, &mask).unwrap();
        let fold = |v: &[(usize, u8)]| {
            v.iter().fold(Syndrome::default(), |s, &(j, x)| {
                s ^ q.column(j, x).unwrap()
            })
        };
        Block {
            base: fold(base),
            deltas: variants
                .iter()
                .map(|v| v.iter().map(|a| fold(a)).collect())
                .collect(),
            unknown: mask,
            conditional: vec![],
            q,
        }
    }

    #[test]
    fn disjoint_block_winners_cannot_be_spliced() {
        let a = block(
            7,
            vec![0; 26],
            &[(2, 3)],
            &[vec![vec![], vec![(1, 1), (5, 8)]]],
        );
        let b = block(
            7,
            vec![0; 26],
            &[(2, 3), (1, 1), (5, 8)],
            &[vec![vec![], vec![(1, 1), (5, 8)]]],
        );
        let halves = [
            Half {
                code: 0,
                cost: 0.,
                key: 0,
            },
            Half {
                code: 1,
                cost: 1.,
                key: 1,
            },
        ];
        let mut r = JoinReport::default();
        let mut search = Search {
            projection: None,
            blocks: &[a, b],
            left: &halves,
            right: &halves[..1],
            split: 1,
            limits: JoinLimits::default(),
            budget: None,
            stats: &mut r,
            found: Vec::new(),
        };
        assert!(search.one());
        assert!(search.found.is_empty());
    }

    #[test]
    fn quotient_keys_match_full_cross_product_even_with_partial_erasures() {
        for u in [0, 1, 255] {
            let mut mask = vec![0; 26];
            mask[4] = u;
            mask[5] = 255;
            let v: Vec<Vec<_>> = (0..2)
                .map(|j| (0..16).map(|i| vec![(j + 6, i), (4, i & u)]).collect())
                .collect();
            let b = block(7, mask, &[(5, 24), (4, u), (6, 9)], &v);
            let side = |i| {
                (0..16u64)
                    .map(|x| Half {
                        code: x << i,
                        cost: 0.,
                        key: 0,
                    })
                    .collect::<Vec<_>>()
            };
            let left = side(0);
            let right = side(4);
            let mut r = JoinReport::default();
            let mut s = Search {
                projection: None,
                blocks: &[b],
                left: &left,
                right: &right,
                split: 1,
                limits: JoinLimits {
                    retain: 256,
                    ..JoinLimits::default()
                },
                budget: None,
                stats: &mut r,
                found: Vec::new(),
            };
            assert!(s.one());
            assert!(s.stats.probes > 0);
            let ids: Vec<_> = s.found.iter().map(|c| c.code).collect();
            s.found.clear();
            assert!(s.full(1));
            assert_eq!(ids, s.found.iter().map(|c| c.code).collect::<Vec<_>>());
            assert_eq!(ids.len(), 30);
        }
    }

    #[test]
    fn caps_are_measured_and_collisions_have_no_certification_power() {
        let mut b = block(30, vec![0; 80], &[], &[vec![vec![]; 10], vec![vec![]; 10]]);
        b.deltas[0][0] = b.q.column(0, 128).unwrap();
        let side = |i| {
            (0..10u64)
                .map(|x| Half {
                    code: x << i,
                    cost: (10 - x) as f32,
                    key: 0,
                })
                .collect::<Vec<_>>()
        };
        let mut r = JoinReport::default();
        let mut s = Search {
            projection: None,
            blocks: &[b],
            left: &side(0),
            right: &side(4),
            split: 1,
            limits: JoinLimits::default(),
            budget: None,
            stats: &mut r,
            found: Vec::new(),
        };
        assert!(s.strict(128));
        assert_eq!(s.stats.strict_matches, 100);
        assert_eq!(s.stats.strict_collisions, 10);
        assert_eq!(
            (s.stats.legacy_unretained, s.stats.legacy_unverified),
            (36, 52)
        );
        assert_eq!((s.found.len(), s.stats.dropped), (64, 26));
        assert_eq!(s.found[0].code, 0x99);
        s.stats.finish();
        assert!(!s.stats.search_complete);
    }

    #[cfg(feature = "encode")]
    #[test]
    fn noisy_shift_reaches_the_actual_verifier_with_ledger() {
        use crate::{encode_str, EncodeOptions};
        let enc = encode_str(
            "fault tolerant",
            EncodeOptions {
                version: Version::new(5),
                mask: Some(4),
                ..Default::default()
            },
        )
        .unwrap();
        let n = enc.size;
        let mut correct = SoftGrid {
            size: n,
            llr: enc
                .modules
                .iter()
                .map(|x| if *x != 0 { -8. } else { 8. })
                .collect(),
        };
        let mut erased = vec![0; n * n];
        let mut island = vec![0; n * n];
        let coords = zigzag_data_coords(enc.version);
        let cell = |k: usize| coords[k].0 as usize * n + coords[k].1 as usize;
        // Single optical error, a partial seam on a different symbol and
        // twenty bytes with a systematic geometric sign error.
        correct.llr[cell(8)] = -correct.llr[cell(8)];
        erased[cell(48)] = 1;
        let mut shifted = correct.clone();
        for j in 10..30 {
            let i = cell(8 * j);
            shifted.llr[i] = -shifted.llr[i];
            island[i] = 1;
        }
        let opts = [
            IslandShiftOption {
                du: 0,
                dv: 0,
                grid: &shifted,
                prior_cost: 0.,
            },
            IslandShiftOption {
                du: 1,
                dv: 0,
                grid: &correct,
                prior_cost: 0.2,
            },
        ];
        let list = [DisconnectedIsland {
            mask: &island,
            options: &opts,
        }];
        let led = qristal_hal::VerificationLedger::default();
        let ctx = ModuleOpticalContext::with_ledger(&shifted, Some(&led));
        let mut r = JoinReport::default();
        assert!(search_quotient_join(
            &ctx,
            &erased,
            &list,
            JoinLimits {
                radius: 0,
                ..Default::default()
            },
            None,
            &mut r
        )
        .is_none());
        assert_eq!(r.status, JoinStatus::Inconsistent);
        assert!(search_quotient_join(
            &ctx,
            &erased,
            &list,
            JoinLimits {
                work: 3,
                ..Default::default()
            },
            None,
            &mut r
        )
        .is_none());
        assert_eq!(r.status, JoinStatus::Incomplete);
        assert!(r.budget_stop);
        let hit = search_quotient_join(&ctx, &erased, &list, JoinLimits::default(), None, &mut r)
            .unwrap();
        assert_eq!(hit.choices, [1]);
        assert_eq!(hit.payload.raw_bytes, b"fault tolerant");
        assert_eq!(r.one_error_matches, 1);
        assert!(!r.search_complete);
    }
}

#[cfg(test)]
mod differential;
