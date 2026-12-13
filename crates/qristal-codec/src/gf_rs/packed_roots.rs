//! Shortened Chien evaluation for locator polynomials with lambda(0) = 1.
//! QR Model 2 uses at most 30 check symbols per block. Larger general
//! RS problems retain the scalar evaluator. Both use increasing RS positions.
use super::{build_gf256_tables, gf_exp, gf_mul};

// At position p the j-th Chien summand is alpha^(k-j*p). Its orbit has
// period 255/gcd(j,255). Store one periodic row per residue of k mod the
// gcd, with enough tail for any shortened word and a padded final chunk.
// Every nonzero coefficient selects a starting offset, even when j and
// 255 are not coprime. Zero selects the all-zero prefix.
const PACKED_DEGREE: usize = 15;
const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
const fn orbit_bytes() -> usize {
    let mut bytes = 256;
    let mut i = 1;
    while i <= PACKED_DEGREE {
        bytes += 255 * (1 + gcd(i, 255));
        i += 1;
    }
    bytes
}
struct Orbits {
    at: [[u16; 256]; PACKED_DEGREE],
    bytes: [u8; orbit_bytes()],
}
const fn build_orbits() -> Orbits {
    let exp = build_gf256_tables().0;
    let mut data = Orbits {
        at: [[0; 256]; PACKED_DEGREE],
        bytes: [0; orbit_bytes()],
    };
    let mut base = 256;
    let mut j = 1;
    while j <= PACKED_DEGREE {
        let g = gcd(j, 255);
        let period = 255 / g;
        let mut r = 0;
        while r < g {
            let mut p = 0;
            while p < period + 255 {
                let v = exp[r + 255 - (p * j) % 255];
                data.bytes[base + p] = v;
                if p < period {
                    data.at[j - 1][v as usize] = (base + p) as u16;
                }
                p += 1;
            }
            base += period + 255;
            r += 1;
        }
        j += 1;
    }
    assert!(base == data.bytes.len() && base <= u16::MAX as usize);
    data
}
static ORBITS: Orbits = build_orbits();

pub(super) fn chien_search(
    lambda: &[u8; 68],
    deg: usize,
    block_len: usize,
    positions: &mut [usize; 68],
) -> usize {
    if deg > PACKED_DEGREE || block_len > 255 {
        return scalar_chien(lambda, deg, block_len, positions);
    }
    const ONE: u128 = u128::from_ne_bytes([1; 16]);
    let chunks = block_len.div_ceil(16);
    let mut lanes = [ONE; 16];
    for (offsets, &coefficient) in ORBITS.at.iter().zip(&lambda[1..=deg]) {
        let pos = usize::from(offsets[coefficient as usize]);
        let terms = &ORBITS.bytes[pos..pos + 256];
        for (word, b) in lanes[..chunks].iter_mut().zip(terms.chunks_exact(16)) {
            *word ^= u128::from_ne_bytes(b.try_into().expect("exact 16-byte chunk"));
        }
    }
    let mut count = 0;
    for (i, &word) in lanes[..chunks].iter().enumerate() {
        // May borrow across bytes. Use this only as a fast no-zero test,
        // then check the actual roots in their original position order.
        if word.wrapping_sub(ONE) & !word & (ONE << 7) == 0 {
            continue;
        }
        for (j, b) in word.to_ne_bytes().iter().enumerate() {
            let pos = i * 16 + j;
            if *b == 0 && pos < block_len {
                positions[count] = pos;
                count += 1;
                if count > deg {
                    return count;
                }
            }
        }
    }
    count
}

fn scalar_chien(
    lambda: &[u8; 68],
    deg: usize,
    block_len: usize,
    positions: &mut [usize; 68],
) -> usize {
    let mut count = 0usize;
    for pos in 0..block_len {
        let x_inv = if pos == 0 {
            1
        } else {
            gf_exp(255 - (pos % 255))
        };
        let mut acc = 1u8;
        let mut x_pow = 1u8;
        for &coef in &lambda[1..=deg] {
            x_pow = gf_mul(x_pow, x_inv);
            acc ^= gf_mul(coef, x_pow);
        }
        if acc == 0 {
            positions[count] = pos;
            count += 1;
            if count > deg {
                break;
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortened_orbit_lookup_equals_each_field_product() {
        for j in 1..=PACKED_DEGREE {
            for coef in 0..=u8::MAX {
                let offset = usize::from(ORBITS.at[j - 1][coef as usize]);
                for p in 0..256 {
                    let value = gf_mul(coef, gf_exp(255 - (j * p) % 255));
                    assert_eq!(ORBITS.bytes[offset + p], value, "j={j}, coef={coef}, p={p}");
                }
            }
        }
    }

    fn check(lambda: &[u8; 68], degree: usize, n: usize) {
        let mut got = [usize::MAX; 68];
        let mut reference = got;
        let count = chien_search(lambda, degree, n, &mut got);
        assert_eq!(count, scalar_chien(lambda, degree, n, &mut reference));
        assert_eq!(got, reference, "degree={degree}, n={n}");
    }

    #[test]
    fn root_order_tail_mask_and_equal_roots() {
        let mut lambda = [0; 68];
        lambda[0] = 1;
        for d in 0..=16 {
            for n in 0..=255 {
                check(&lambda, d, n);
            }
            let pos = [
                0, 1, 15, 16, 17, 31, 32, 47, 48, 128, 129, 240, 241, 253, 254, 15, 15,
            ][d];
            for j in (1..=d + 1).rev() {
                lambda[j] ^= gf_mul(lambda[j - 1], gf_exp(pos));
            }
        }
    }

    #[test]
    fn compare_non_splitting_polynomials_with_scalar() {
        let mut seed = 41u32;
        let mut lambda = [0; 68];
        lambda[0] = 1;
        for n in 1..=255 {
            for d in 1..=PACKED_DEGREE {
                for value in &mut lambda[1..=d] {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *value = (seed >> 24) as u8;
                }
                check(&lambda, d, n);
            }
        }
    }
}
