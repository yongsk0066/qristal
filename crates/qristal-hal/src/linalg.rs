//! Pure `#![no_std] + alloc` dense small-matrix linear algebra primitives for CHART cohomological
//! hinge synchronization, rank-deficient cycle closure (`rank(L_Gamma)`), and damped Gauss-Newton
//! bundle adjustment (`0` external crates).

use alloc::vec;
use alloc::vec::Vec;

/// Newton approximation of a positive finite square root without libm.
/// Invalid inputs and non-positive values return zero.
#[inline]
pub fn sqrt_f64_nostd(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    if x < f64::MIN_POSITIVE {
        // Lift a subnormal by an even power before the exponent seed.
        return sqrt_f64_nostd(x * ((1u64 << 54) as f64)) / ((1u64 << 27) as f64);
    }
    let bits = x.to_bits();
    let init_bits = (bits >> 1) + (0x3FF0_0000_0000_0000_u64 >> 1);
    let mut g = f64::from_bits(init_bits);
    for _ in 0..6 {
        g = 0.5 * (g + x / g);
    }
    g
}

/// Column-pivoted Householder QR of a row-major matrix, returning its
/// numerical rank and a basic least-squares solution. For dependent
/// columns the non-pivot coefficients are zero. No minimum-norm claim.
pub fn householder_qr_rank_and_solve(
    a: &[f64],
    m: usize,
    n: usize,
    b: &[f64],
    rel_tol: f64,
) -> (usize, Vec<f64>) {
    if m == 0 || n == 0 || m.checked_mul(n).is_none_or(|size| a.len() < size) || b.len() < m {
        return (0, vec![0.; n]);
    }
    let mut r = a[..m * n].to_vec();
    if !b[..m].iter().all(|x| x.is_finite()) {
        return (0, vec![0.; n]);
    }
    let mut qtb = b[..m].to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    let rank = reduce(&mut r, m, n, rel_tol, Some((&mut qtb, &mut perm)));
    let mut x = vec![0.; n];
    for i in (0..rank).rev() {
        let mut sum = qtb[i];
        for j in i + 1..rank {
            sum -= r[i * n + j] * x[perm[j]];
        }
        let d = r[i * n + i];
        x[perm[i]] = if d.abs() > 1e-15 { sum / d } else { 0. };
    }
    (rank, x)
}

/// Rank-only path for a disposable design. Stores Householder vectors
/// below the diagonal and leaves any storage after the matrix untouched.
/// The same pivots, ordered products and relative tolerance are used for
/// a solve. Auxiliary storage scales with the number of columns.
pub fn matrix_rank_qr_in_place(a: &mut [f64], m: usize, n: usize, rel_tol: f64) -> usize {
    if m == 0 || n == 0 || m.checked_mul(n).is_none_or(|size| a.len() < size) {
        return 0;
    }
    reduce(&mut a[..m * n], m, n, rel_tol, None)
}

pub fn matrix_rank_qr(a: &[f64], m: usize, n: usize, rel_tol: f64) -> usize {
    if m == 0 || n == 0 || m.checked_mul(n).is_none_or(|size| a.len() < size) {
        return 0;
    }
    matrix_rank_qr_in_place(&mut a[..m * n].to_vec(), m, n, rel_tol)
}

fn reduce(
    r: &mut [f64],
    m: usize,
    n: usize,
    rel_tol: f64,
    mut solve: Option<(&mut [f64], &mut [usize])>,
) -> usize {
    let mut norms = vec![0.; n];
    let mut coeffs = vec![0.; n];
    for row in r.chunks_exact(n) {
        for (s, &v) in norms.iter_mut().zip(row) {
            *s += v * v;
        }
    }
    if !rel_tol.is_finite() || rel_tol < 0. || !norms.iter().all(|v: &f64| v.is_finite()) {
        return 0;
    }
    let mut largest = 0.;
    for k in 0..m.min(n) {
        let mut pivot = k;
        for j in k + 1..n {
            if norms[j] > norms[pivot] {
                pivot = j;
            }
        }
        let norm = sqrt_f64_nostd(norms[pivot]);
        if k == 0 {
            largest = norm;
        }
        if norm <= rel_tol * largest.max(1.) || norm <= 1e-15 {
            return k;
        }
        if k != pivot {
            if let Some((_, p)) = &mut solve {
                p.swap(k, pivot);
            }
            for row in r.chunks_exact_mut(n) {
                row.swap(k, pivot);
            }
        }
        let panel = &mut r[k * n..];
        let alpha = if panel[k] >= 0. { -norm } else { norm };
        panel[k] -= alpha;
        let mut v2 = 0.;
        let mut rhs = 0.;
        coeffs[k + 1..].fill(0.);
        // Accumulate down each column in the original order. The
        // independent trailing columns are adjacent, even on tall charts.
        for (i, row) in panel.chunks_exact(n).enumerate() {
            let v = row[k];
            v2 += v * v;
            for (d, &a) in coeffs[k + 1..].iter_mut().zip(&row[k + 1..]) {
                *d += v * a;
            }
            if let Some((b, _)) = &solve {
                rhs += v * b[k + i];
            }
        }
        let beta = 2. / v2;
        for x in &mut coeffs[k + 1..] {
            *x *= beta;
        }
        rhs *= beta;
        norms[k + 1..].fill(0.);
        // Refresh norms from the actual trailing data, avoiding a
        // subtraction of nearly equal squared norms at a dependent pivot.
        for (i, row) in panel.chunks_exact_mut(n).enumerate() {
            let v = row[k];
            if let Some((b, _)) = &mut solve {
                b[k + i] -= rhs * v;
            }
            let entries = row[k + 1..].iter_mut().zip(&coeffs[k + 1..]);
            if i == 0 {
                for (a, &c) in entries {
                    *a -= c * v;
                }
            } else {
                for ((a, &c), h) in entries.zip(&mut norms[k + 1..]) {
                    *a -= c * v;
                    *h += *a * *a;
                }
            }
        }
        panel[k] = alpha;
    }
    m.min(n)
}

/// Solves damped symmetric positive-definite normal equations `(A^T A + lambda I) x = A^T b`
/// via Gaussian elimination with partial pivoting (falls back cleanly to `None` if singular).
pub fn solve_damped_linear_system(
    mat: &[f64],
    rhs: &[f64],
    n: usize,
    damping: f64,
) -> Option<Vec<f64>> {
    let count = n.checked_mul(n)?;
    let mut b = rhs.get(..n)?.to_vec();
    let mut a = mat.get(..count)?.to_vec();
    solve_damped_columns(&mut a, [&mut b], n, damping)?;
    Some(b)
}

/// Fit two coordinates with the same damped matrix and pivot sequence.
/// No heap allocation. On success both right-hand sides have been solved.
#[inline]
pub fn solve_damped_pair_3(
    mut matrix: [f64; 9],
    mut x: [f64; 3],
    mut y: [f64; 3],
    damping: f64,
) -> Option<([f64; 3], [f64; 3])> {
    solve_damped_columns(&mut matrix, [&mut x, &mut y], 3, damping)?;
    Some((x, y))
}

#[inline]
fn solve_damped_columns<const COLS: usize>(
    a: &mut [f64],
    mut columns: [&mut [f64]; COLS],
    n: usize,
    damping: f64,
) -> Option<()> {
    if n == 0 {
        return None;
    }
    for i in 0..n {
        a[i * n + i] += damping;
    }

    for k in 0..n {
        let mut piv = k;
        let mut best = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if best < 1e-15 || !best.is_finite() {
            return None;
        }
        if piv != k {
            for j in k..n {
                a.swap(k * n + j, piv * n + j);
            }
            for b in &mut columns {
                b.swap(k, piv);
            }
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let f = a[i * n + k] / diag;
            if f == 0.0 {
                continue;
            }
            a[i * n + k] = 0.0;
            for j in (k + 1)..n {
                a[i * n + j] -= f * a[k * n + j];
            }
            for b in &mut columns {
                b[i] -= f * b[k];
            }
        }
    }

    for b in columns {
        for i in (0..n).rev() {
            let mut sum = b[i];
            for j in i + 1..n {
                sum -= a[i * n + j] * b[j];
            }
            b[i] = sum / a[i * n + i];
            if !b[i].is_finite() {
                return None;
            }
        }
    }
    Some(())
}

/// Cyclic Jacobi eigensolver for a real symmetric `n x n` matrix `a` (`n <= 32`).
///
/// Returns `(eigenvalues_ascending, eigenvectors_col_major)` where column `c` (`v[row * n + c]`)
/// is the unit eigenvector corresponding to `eigenvalues[c]`.
pub fn jacobi_symmetric_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 || a_in.len() < n * n {
        return (Vec::new(), Vec::new());
    }
    let mut a = a_in[..(n * n)].to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut off_max = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q].abs();
                if apq > off_max {
                    off_max = apq;
                }
            }
        }
        if off_max <= 1e-13 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + sqrt_f64_nostd(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + sqrt_f64_nostd(1.0 + tau * tau))
                };
                let c = 1.0 / sqrt_f64_nostd(1.0 + t * t);
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    // Sort eigenpairs in ascending eigenvalue order
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0_f64; n * n];
    for (new_c, &old_c) in order.iter().enumerate() {
        evals.push(a[old_c * n + old_c]);
        for r in 0..n {
            evecs[r * n + new_c] = v[r * n + old_c];
        }
    }
    (evals, evecs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_and_solve_use_the_same_pivots_and_respect_the_storage_boundary() {
        let cases = [
            (2, 4, 2, vec![0., 1., 0., 0., 0., 0., -5., 0.]),
            (3, 3, 1, vec![1., -2., 3., 2., -4., 6., 3., -6., 9.]),
            (
                4,
                3,
                2,
                vec![1., 2., 5., 1., 4., 9., 4., 2., 8., 1., 2., 5.],
            ),
            (2, 2, 0, vec![0.; 4]),
        ];
        for (m, n, expected, a) in cases {
            let b: Vec<_> = a
                .chunks_exact(n)
                .map(|row| row.iter().sum::<f64>())
                .collect();
            let (rank, x) = householder_qr_rank_and_solve(&a, m, n, &b, 1e-8);
            assert_eq!(rank, expected);
            assert_eq!(matrix_rank_qr(&a, m, n, 1e-8), expected);
            for (row, target) in a.chunks_exact(n).zip(&b) {
                let y = row.iter().zip(&x).map(|(u, v)| u * v).sum::<f64>();
                assert!((y - target).abs() < 1e-10);
            }
            let mut r = a.clone();
            r.push(99.);
            assert_eq!(matrix_rank_qr_in_place(&mut r, m, n, 1e-8), expected);
            assert_eq!(r[m * n], 99.);
        }
        assert_eq!(matrix_rank_qr(&[1., 0., 0., 1e-10], 2, 2, 1e-8), 1);
        assert_eq!(matrix_rank_qr(&[1., 0., 0., 1e-10], 2, 2, 1e-11), 2);
        assert_eq!(matrix_rank_qr(&[1., 0., 0., f64::NAN], 2, 2, 1e-8), 0);
        assert_eq!(matrix_rank_qr(&[], usize::MAX, 3, 1e-8), 0);
        assert_eq!(matrix_rank_qr(&[1.], 1, 1, f64::NAN), 0);
        assert_eq!(
            sqrt_f64_nostd(f64::from_bits(1)),
            f64::from_bits((1023 - 537) << 52)
        );
    }

    #[test]
    fn shared_pivots_match_both_individual_solves() {
        let x = [5., -4., 11.];
        let y = [0., 2., 4.];
        for mat in [
            [1., 2., 0., 2., 8., 1., 0., 1., 3.],
            [0., 4., 5., 5., 6., 1., 1., 0., 0.],
            [1.; 9],
            [0.; 9],
            [f64::NAN; 9],
        ] {
            for damping in [0., 1e-6] {
                let solve = |b: &[f64]| {
                    solve_damped_linear_system(&mat, b, 3, damping)
                        .map(|v| <[f64; 3]>::try_from(v).unwrap())
                };
                assert_eq!(
                    solve_damped_pair_3(mat, x, y, damping),
                    solve(&x).zip(solve(&y))
                );
            }
        }
        assert_eq!(solve_damped_linear_system(&[], &[], usize::MAX, 1.), None);
    }

    #[test]
    fn qr_reveals_exact_rank_and_solves_overdetermined_system() {
        // Rank-2 4x3 system: col2 = col0 + 2 * col1
        let a = [
            1.0, 0.0, 1.0, //
            0.0, 1.0, 2.0, //
            1.0, 1.0, 3.0, //
            2.0, -1.0, 0.0, //
        ];
        let b = [3.0, 5.0, 8.0, 1.0]; // exact x = [3, 5, 0]
        let (rank, x) = householder_qr_rank_and_solve(&a, 4, 3, &b, 1e-9);
        assert_eq!(rank, 2);
        for i in 0..4 {
            let pred = a[i * 3] * x[0] + a[i * 3 + 1] * x[1] + a[i * 3 + 2] * x[2];
            assert!((pred - b[i]).abs() < 1e-10);
        }
    }

    #[test]
    fn jacobi_recovers_exact_null_eigenvector_of_rank1_gram_matrix() {
        // A = [1, 2, 3]^T [1, 2, 3] has eigenvalues [0, 0, 14]
        let a = [
            1.0, 2.0, 3.0, //
            2.0, 4.0, 6.0, //
            3.0, 6.0, 9.0, //
        ];
        let (evals, evecs) = jacobi_symmetric_eigen(&a, 3);
        assert!(evals[0].abs() < 1e-11);
        assert!(evals[1].abs() < 1e-11);
        assert!((evals[2] - 14.0).abs() < 1e-11);
        // Dominant eigenvector proportional to [1, 2, 3] / sqrt(14)
        let inv = 1.0 / sqrt_f64_nostd(14.0);
        let sign = if evecs[2] >= 0.0 { 1.0 } else { -1.0 };
        assert!((evecs[2] * sign - inv).abs() < 1e-10);
        assert!((evecs[5] * sign - 2.0 * inv).abs() < 1e-10);
        assert!((evecs[8] * sign - 3.0 * inv).abs() < 1e-10);
    }
}
