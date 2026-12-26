//! Compare integer translations on the existing likelihood grid. The
//! fixed-pattern evidence is a ranking statistic, not independent evidence
//! for a second verification. No candidate supplies a new sample.
use super::SoftGrid;

// Common denominator for (t+1)*binom(t,m), t <= 25. The numerator
// evaluates a Binomial(t+1, 1/2) tail for a uniform bit error rate in
// [0, 1/2], relative to independent uniform signs.
const UNIT: u128 = 26_771_144_400;
const fn ratios() -> [[u64; 26]; 26] {
    let mut result = [[0; 26]; 26];
    let mut t = 0;
    while t <= 25 {
        let mut m = 0;
        let mut mass = 0;
        let mut coeff = 1u128;
        let mut row = 1u128;
        while m <= t {
            let denom = (t + 1) as u128 * row;
            assert!(UNIT % denom == 0);
            mass += coeff;
            let v = ((1u128 << (t + 1)) - mass) * (UNIT / denom);
            assert!(v <= u64::MAX as u128);
            result[t][m] = v as u64;
            coeff = coeff * (t + 1 - m) as u128 / (m + 1) as u128;
            row = row * (t - m) as u128 / (m + 1) as u128;
            m += 1;
        }
        t += 1;
    }
    result
}
static RATIOS: [[u64; 26]; 26] = ratios();

/// Quotient, remainder and denominator. Multiplying complete volume
/// numerators would overflow u128. Two proper u64 fractions fit exactly.
pub(super) fn compare((a, b): (u128, u64), (x, y): (u128, u64)) -> core::cmp::Ordering {
    let (b, y) = (b as u128, y as u128);
    (a / b, (a % b) * y).cmp(&(x / y, (x % y) * b))
}

pub(super) fn score(
    grid: &SoftGrid,
    module: usize,
    cells: impl Iterator<Item = usize>,
    volume: bool,
) -> (u128, u64) {
    let n = grid.size;
    let (x, y) = (module % n, module / n);
    let mut area = [0, 1, 1, 1];
    let radius = (n / 3).clamp(6, 12);
    if volume {
        // Same spans as the optical fitter. A cell contributes when the
        // ideal displacement can reach at least half a module.
        area = [0; 4];
        // span <= 18 and step <= 3. The farthest contributing site is
        // 18 + 2 - ceil(18/6) = 17, regardless of the symbol version.
        let mut hist = [0u128; 18];
        for p in cells {
            let d = (p % n).abs_diff(x).max((p / n).abs_diff(y));
            if let Some(count) = hist.get_mut(d) {
                *count += 1;
            }
        }
        for (step, area) in area.iter_mut().enumerate().skip(1) {
            for span in [radius, radius.div_ceil(2), radius + radius / 2] {
                let last = span + 2 - span.div_ceil(2 * step);
                *area += hist[..=last].iter().sum::<u128>();
            }
        }
    }
    let mut num = 0;
    let mut den = 49 * UNIT;
    for u in y - 3..=y + 3 {
        for v in x - 3..=x + 3 {
            let mut t = 0;
            let mut m = 0;
            for r in u - 2..=u + 2 {
                for c in v - 2..=v + 2 {
                    let l = grid.llr[r * n + c];
                    if l == 0. || !l.is_finite() {
                        continue;
                    }
                    t += 1;
                    m += usize::from((l < 0.) != (r.abs_diff(u).max(c.abs_diff(v)) != 1));
                }
            }
            let weight = RATIOS[t][m] as u128;
            den += weight;
            num += weight.saturating_sub(UNIT) * area[u.abs_diff(y).max(v.abs_diff(x))];
        }
    }
    // 49 * (1 + max likelihood ratio) * UNIT < 2^64.
    (num, u64::try_from(den).expect("25-bit translation bound"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distant_data_sites_do_not_change_a_local_alignment_score() {
        for n in [61, 177] {
            let grid = SoftGrid::new(n, vec![1.; n * n]).unwrap();
            let a = 6 * n + 6;
            let near = [a, a + 17];
            let far = [a + 18, a + 18 * n, n * n - 1];
            let local = score(&grid, a, near.into_iter(), true);
            assert_eq!(local, score(&grid, a, near.into_iter().chain(far), true));
        }
    }

    #[test]
    fn ratios_and_area_are_bounded_and_truly_fractional() {
        let peak = *RATIOS.iter().flatten().max().unwrap();
        assert!(49 * (UNIT + peak as u128) < u64::MAX as u128);
        assert_eq!(RATIOS[0][0], UNIT as u64);
        assert_eq!(RATIOS[1][0], (3 * UNIT / 2) as u64);
        assert_eq!(RATIOS[1][1], (UNIT / 2) as u64);
        assert!(compare((u128::MAX, u64::MAX), (u128::MAX - 1, u64::MAX)).is_gt());
        assert!(compare((3, 9), (2, 6)).is_eq());
        for radius in 6usize..=12 {
            for span in [radius, radius.div_ceil(2), radius + radius / 2] {
                for step in 1..=3 {
                    for d in 0usize..177 {
                        assert_eq!(
                            2 * step * span.saturating_sub(d.saturating_sub(2)) >= span,
                            d <= span + 2 - span.div_ceil(2 * step)
                        );
                    }
                }
            }
        }
    }
}
