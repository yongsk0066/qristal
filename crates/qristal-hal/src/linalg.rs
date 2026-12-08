//! Pure `#![no_std] + alloc` dense small-matrix linear algebra primitives for CHART cohomological
//! hinge synchronization, rank-deficient cycle closure (`rank(L_Gamma)`), and damped Gauss-Newton
//! bundle adjustment (`0` external crates).

use alloc::vec;
use alloc::vec::Vec;

/// Exact 53-bit IEEE-754 square root in pure `#![no_std]` via Newton-Raphson (`0` libm dependency).
#[inline]
pub fn sqrt_f64_nostd(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let bits = x.to_bits();
    let init_bits = (bits >> 1) + (0x3FF0_0000_0000_0000_u64 >> 1);
    let mut g = f64::from_bits(init_bits);
    for _ in 0..6 {
        g = 0.5 * (g + x / g);
    }
    g
}

/// Column-pivoted Householder QR decomposition of an `m x n` row-major matrix `A` (`m >= n` or `m < n`),
/// returning `(numerical_rank, least_squares_solution)` solving `min_x ||A x - b||_2` in the
/// minimum-norm subspace spanned by the `numerical_rank` pivot columns.
pub fn householder_qr_rank_and_solve(
    a: &[f64],
    m: usize,
    n: usize,
    b: &[f64],
    rel_tol: f64,
) -> (usize, Vec<f64>) {
    if m == 0 || n == 0 || a.len() < m * n || b.len() < m {
        return (0, vec![0.0; n]);
    }

    let mut r = a[..(m * n)].to_vec();
    let mut qtb = b[..m].to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut col_norms_sq = vec![0.0_f64; n];
    for j in 0..n {
        let mut s = 0.0_f64;
        for i in 0..m {
            let v = r[i * n + j];
            s += v * v;
        }
        col_norms_sq[j] = s;
    }

    let k_max = m.min(n);
    let mut v_buf = vec![0.0_f64; m];
    let mut max_diag = 0.0_f64;
    let mut rank = 0usize;

    for k in 0..k_max {
        // Select column with largest remaining 2-norm for rank-revealing pivoting
        let mut best_col = k;
        let mut best_norm_sq = col_norms_sq[k];
        for j in (k + 1)..n {
            if col_norms_sq[j] > best_norm_sq {
                best_norm_sq = col_norms_sq[j];
                best_col = j;
            }
        }
        if best_col != k {
            perm.swap(k, best_col);
            col_norms_sq.swap(k, best_col);
            for i in 0..m {
                r.swap(i * n + k, i * n + best_col);
            }
        }

        // Compute Householder vector for column `k` rows `k..m`
        let mut norm_sq = 0.0_f64;
        for i in k..m {
            let val = r[i * n + k];
            v_buf[i] = val;
            norm_sq += val * val;
        }
        let norm = sqrt_f64_nostd(norm_sq);
        if k == 0 {
            max_diag = norm;
        }
        if norm <= rel_tol * max_diag.max(1.0) || norm <= 1e-15 {
            break;
        }
        rank = k + 1;

        let alpha = if v_buf[k] >= 0.0 { -norm } else { norm };
        v_buf[k] -= alpha;
        let mut v_norm_sq = 0.0_f64;
        for val in &v_buf[k..m] {
            v_norm_sq += val * val;
        }
        if v_norm_sq <= 1e-30 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply reflector `I - beta v v^T` to trailing columns `k..n`
        r[k * n + k] = alpha;
        for i in (k + 1)..m {
            r[i * n + k] = 0.0;
        }
        for j in (k + 1)..n {
            let mut dot = 0.0_f64;
            for i in k..m {
                dot += v_buf[i] * r[i * n + j];
            }
            let scale = beta * dot;
            for i in k..m {
                r[i * n + j] -= scale * v_buf[i];
            }
            // Refresh trailing column norm accurately to avoid catastrophic cancellation
            let mut ns = 0.0_f64;
            for i in (k + 1)..m {
                let rv = r[i * n + j];
                ns += rv * rv;
            }
            col_norms_sq[j] = ns;
        }

        // Apply reflector to RHS `qtb`
        let mut dot_b = 0.0_f64;
        for i in k..m {
            dot_b += v_buf[i] * qtb[i];
        }
        let scale_b = beta * dot_b;
        for i in k..m {
            qtb[i] -= scale_b * v_buf[i];
        }
    }

    // Back-substitute on upper-triangular `rank x rank` system
    let mut y = vec![0.0_f64; n];
    for i in (0..rank).rev() {
        let mut sum = qtb[i];
        for j in (i + 1)..rank {
            sum -= r[i * n + j] * y[j];
        }
        let diag = r[i * n + i];
        y[i] = if diag.abs() > 1e-15 { sum / diag } else { 0.0 };
    }

    let mut x = vec![0.0_f64; n];
    for j in 0..n {
        x[perm[j]] = y[j];
    }
    (rank, x)
}

/// Computes numerical rank of an `m x n` row-major matrix via column-pivoted Householder QR.
#[inline]
pub fn matrix_rank_qr(a: &[f64], m: usize, n: usize, rel_tol: f64) -> usize {
    if m == 0 || n == 0 || a.len() < m * n {
        return 0;
    }
    let zeros = vec![0.0_f64; m];
    householder_qr_rank_and_solve(a, m, n, &zeros, rel_tol).0
}

/// Solves damped symmetric positive-definite normal equations `(A^T A + lambda I) x = A^T b`
/// via Gaussian elimination with partial pivoting (falls back cleanly to `None` if singular).
pub fn solve_damped_linear_system(
    mat: &[f64],
    rhs: &[f64],
    n: usize,
    damping: f64,
) -> Option<Vec<f64>> {
    if n == 0 || mat.len() < n * n || rhs.len() < n {
        return None;
    }
    let mut a = mat[..(n * n)].to_vec();
    let mut b = rhs[..n].to_vec();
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
            b.swap(k, piv);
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
            b[i] -= f * b[k];
        }
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        x[i] = sum / a[i * n + i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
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
