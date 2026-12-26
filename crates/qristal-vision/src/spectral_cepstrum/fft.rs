//! Batched radix-2 DIT in the workspace of the optical operators.
//! Every lane of a row is an independent transform with the same twiddle.
//! One permutation per axis performs both the transpose and bit reversal.
use qristal_hal::BudgetTracker;

const MAX_SIDE: usize = 512;

#[inline]
pub(super) fn checkpoint(budget: Option<&BudgetTracker<'_>>) -> Option<()> {
    budget
        .is_none_or(BudgetTracker::has_time_budget)
        .then_some(())
}

/// Transform columns of the transposed source and leave them transposed.
/// Both passes apply the inverse scaling separately, preserving the order of
/// floating point arithmetic of the original scalar kernel.
fn axis(
    real: &[f32],
    imaginary: &[f32],
    re: &mut [f32],
    im: &mut [f32],
    order: &[usize],
    inverse: bool,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<()> {
    let n = order.len();
    // Tile along the source rows. Long strided reads at powers of two
    // otherwise evict the next column on set-associative caches.
    for row in (0..n).step_by(16) {
        checkpoint(budget)?;
        let end = n.min(row + 16);
        for (col, &offset) in order.iter().enumerate() {
            for i in row..end {
                re[offset + i] = real[i * n + col];
                im[offset + i] = imaginary[i * n + col];
            }
        }
    }

    let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
    let mut len = 2;
    while len <= n {
        checkpoint(budget)?;
        let half = len / 2;
        let (step_i, step_r) = (sign * core::f32::consts::TAU / len as f32).sin_cos();
        for base in (0..n).step_by(len) {
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for j in base..base + half {
                // Butterfly row pairs are independent within a stage.
                // Small transforms need only the stage-level check.
                if n >= 256 && j % 64 == 0 {
                    checkpoint(budget)?;
                }
                let upper = j * n;
                let lower = (j + half) * n;
                let (a, b) = re.split_at_mut(lower);
                let (c, d) = im.split_at_mut(lower);
                let (ur, vr) = (&mut a[upper..upper + n], &mut b[..n]);
                let (ui, vi) = (&mut c[upper..upper + n], &mut d[..n]);
                for k in 0..n {
                    let r = vr[k] * wr - vi[k] * wi;
                    let i = vr[k] * wi + vi[k] * wr;
                    vr[k] = ur[k] - r;
                    vi[k] = ui[k] - i;
                    ur[k] += r;
                    ui[k] += i;
                }
                (wr, wi) = (wr * step_r - wi * step_i, wr * step_i + wi * step_r);
            }
        }
        len *= 2;
    }
    if inverse {
        let factor = 1. / n as f32;
        for channel in [re, im] {
            for x in channel {
                *x *= factor;
            }
        }
    }
    Some(())
}

/// Square, power-of-two optical windows, through 512. No allocation.
/// Buffers are reusable and any suffix past the window is left untouched.
pub(crate) fn fft2d_in_place(
    re: &mut [f32],
    im: &mut [f32],
    scratch_re: &mut [f32],
    scratch_im: &mut [f32],
    n: usize,
    inverse: bool,
) {
    fft2d_until(re, im, scratch_re, scratch_im, n, inverse, None)
        .expect("a transform without a clock cannot expire");
}

/// On interruption the four slices contain scratch data only. No
/// consumer may treat a partially transposed plane as a measurement.
pub(super) fn fft2d_until(
    re: &mut [f32],
    im: &mut [f32],
    scratch_re: &mut [f32],
    scratch_im: &mut [f32],
    n: usize,
    inverse: bool,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<()> {
    assert!((2..=MAX_SIDE).contains(&n) && n.is_power_of_two());
    let mut offsets = [0usize; MAX_SIDE];
    let order = &mut offsets[..n];
    for (i, offset) in order.iter_mut().enumerate() {
        *offset = (i.reverse_bits() >> (usize::BITS - n.trailing_zeros())) * n;
    }
    let t = n * n;
    let (r, i) = (&mut re[..t], &mut im[..t]);
    let (sr, si) = (&mut scratch_re[..t], &mut scratch_im[..t]);
    axis(r, i, sr, si, order, inverse, budget)?;
    axis(sr, si, r, i, order, inverse, budget)?;
    checkpoint(budget)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = re.len();
        for i in 0..n {
            let j = i.reverse_bits() >> (usize::BITS - n.trailing_zeros());
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        for power in 1..=n.trailing_zeros() {
            let len = 1usize << power;
            let sign = if inverse { 1.0 } else { -1.0 };
            let (di, dr) = (sign * core::f32::consts::TAU / len as f32).sin_cos();
            for start in (0..n).step_by(len) {
                let (mut wr, mut wi) = (1f32, 0f32);
                for u in start..start + len / 2 {
                    let v = u + len / 2;
                    let vr = re[v] * wr - im[v] * wi;
                    let vi = re[v] * wi + im[v] * wr;
                    let (ur, ui) = (re[u], im[u]);
                    re[u] = ur + vr;
                    im[u] = ui + vi;
                    re[v] = ur - vr;
                    im[v] = ui - vi;
                    (wr, wi) = (wr * dr - wi * di, wr * di + wi * dr);
                }
            }
        }
        if inverse {
            for x in re.iter_mut().chain(im) {
                *x /= n as f32;
            }
        }
    }
    #[test]
    fn every_size_both_directions_matches_original_butterflies() {
        for n in [2, 4, 8, 16, 32, 64, 128, 256, 512] {
            let k = n * n;
            for inverse in [false, true] {
                let mut seed = 31_u32;
                let mut channel = || -> Vec<f32> {
                    (0..k + 7)
                        .map(|_| {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            (seed as i32) as f32 * 2.33e-9
                        })
                        .collect()
                };
                let (mut re, mut im) = (channel(), channel());
                let (mut r, mut i) = (re.clone(), im.clone());
                let (mut sr, mut si) = (vec![31.; k + 7], vec![97.; k + 7]);
                fft2d_in_place(&mut re, &mut im, &mut sr, &mut si, n, inverse);
                for _ in 0..2 {
                    for (row, icol) in r[..k].chunks_exact_mut(n).zip(i[..k].chunks_exact_mut(n)) {
                        reference(row, icol, inverse);
                    }
                    for row in 0..n {
                        for col in 0..row {
                            r.swap(row * n + col, col * n + row);
                            i.swap(row * n + col, col * n + row);
                        }
                    }
                }
                assert!(r.iter().zip(re).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(i.iter().zip(im).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert_eq!(&sr[k..], &[31.; 7]);
                assert_eq!(&si[k..], &[97.; 7]);
            }
        }
    }
}
