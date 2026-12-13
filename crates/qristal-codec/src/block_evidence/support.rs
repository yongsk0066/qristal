//! Evidence for an already-verified codeword. No re-encoding of text or
//! inferred fill is allowed to become an optical observation.
use super::*;
use crate::{gf_rs::rs_encode_parity, quotient_join::stream_block_positions, DecodedQrPayload};

/// Dot product with a unit-amplitude sign sequence, and squared norm.
/// Zero weight contributes no signal. Use the complete block size even
/// when many parity modules have zero weight.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Contrast {
    pub dot: f32,
    pub energy: f32,
    pub bits: usize,
}
impl Contrast {
    fn add(&mut self, x: f32) {
        self.dot += x;
        self.energy += x * x;
        self.bits += 1;
    }
}
#[derive(Clone, Debug)]
pub struct OpticalSupport {
    /// All stream bits, excluding fixed modules, BCH and remainder cells.
    pub stream: Contrast,
    /// Only the parity bits of each block in standard block order.
    pub parity: Vec<Contrast>,
}

/// Visit the precise source bytes and systematic parity of each block.
/// Both hard intersections and optical cross-checks use this layout.
pub(crate) fn visit_blocks(
    d: &DecodedQrPayload,
    mut visit: impl FnMut(usize, &[u8], &[u8]) -> bool,
) -> bool {
    let layout = BlockLayout::for_version(d.version, d.ec_level);
    if d.mask > 7 || d.data_codewords.len() != layout.total_data_codewords {
        return false;
    }
    let mut offset = 0;
    for b in 0..layout.total_blocks {
        let next = offset + layout.block_spec(b).0;
        let bytes = &d.data_codewords[offset..next];
        let checks = rs_encode_parity(bytes, layout.ec_per_block);
        if !visit(b, bytes, &checks) {
            return false;
        }
        offset = next;
    }
    true
}

/// A stream mask is a function of the logical address. Transpose only
/// after mask evaluation to address the original sampling grid.
pub struct WordProjection {
    n: usize,
    sites: Vec<(u16, u8, i8)>,
    blocks: usize,
}
impl WordProjection {
    pub fn new(d: &DecodedQrPayload, mut more: impl FnMut() -> bool) -> Option<Self> {
        let layout = BlockLayout::for_version(d.version, d.ec_level);
        let mut words = Vec::with_capacity(layout.total_blocks);
        if !visit_blocks(d, |_, data, checks| {
            words.push([data, checks].concat());
            more()
        }) {
            return None;
        }
        let n = d.version.matrix_size();
        let mut sites = Vec::with_capacity(8 * layout.total_codewords);
        let mut coords = zigzag_data_coords(d.version).into_iter();
        for (block, symbol) in stream_block_positions(&layout) {
            if sites.len() % 512 == 0 && !more() {
                return None;
            }
            let byte = words[block][symbol];
            let check = if symbol >= layout.block_spec(block).0 {
                block as u8
            } else {
                u8::MAX
            };
            for j in 0..8 {
                let (r, c) = coords.next()?;
                let (r, c) = (usize::from(r), usize::from(c));
                let dark = (byte & (128 >> j) != 0) ^ mask_bit(d.mask, r, c);
                let i = if d.transposed { c * n + r } else { r * n + c };
                sites.push((i as u16, check, if dark { -1 } else { 1 }));
            }
        }
        Some(Self {
            n,
            sites,
            blocks: layout.total_blocks,
        })
    }
    pub fn compare(&self, grid: &SoftGrid) -> Option<OpticalSupport> {
        if grid.size != self.n || grid.llr.len() != self.n * self.n {
            return None;
        }
        let mut result = OpticalSupport {
            stream: Contrast::default(),
            parity: vec![Contrast::default(); self.blocks],
        };
        for &(i, b, sign) in &self.sites {
            let value = grid.llr[usize::from(i)] * f32::from(sign);
            if !value.is_finite() {
                return None;
            }
            result.stream.add(value);
            if b != u8::MAX {
                result.parity[usize::from(b)].add(value);
            }
        }
        result.stream.energy.is_finite().then_some(result)
    }
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::{decode_soft_grid, encode_bytes, EncodeOptions};
    #[test]
    fn recovered_block_order_survives_masks_mirrors_and_unequal_groups() {
        for (v, ec_level) in [
            (1, EcLevel::L),
            (5, EcLevel::Q),
            (12, EcLevel::M),
            (40, EcLevel::H),
        ] {
            for mask in [0, 3, 7] {
                let enc = encode_bytes(
                    b"d",
                    EncodeOptions {
                        version: Version::new(v),
                        ec_level,
                        mask: Some(mask),
                        emit_utf8_eci: false,
                    },
                )
                .unwrap();
                let n = enc.size;
                let layout = BlockLayout::for_version(enc.version, ec_level);
                let mut g = SoftGrid::new(
                    n,
                    enc.modules
                        .iter()
                        .map(|&z| if z == 0 { 4. } else { -4. })
                        .collect(),
                )
                .unwrap();
                let mut payload = decode_soft_grid(&g, false).unwrap();
                assert!(WordProjection::new(&payload, || false).is_none());
                for tr in [false, true] {
                    if tr {
                        for i in 0..n {
                            for j in 0..i {
                                g.llr.swap(i * n + j, j * n + i);
                            }
                        }
                    }
                    payload.transposed = tr;
                    let projection = WordProjection::new(&payload, || true).unwrap();
                    let first = projection.compare(&g).unwrap();
                    assert_eq!(first.stream.bits, 8 * layout.total_codewords);
                    assert_eq!(first.stream.dot, 4. * first.stream.bits as f32);
                    assert_eq!(first.parity.len(), layout.total_blocks);
                    assert!(first
                        .parity
                        .iter()
                        .all(|e| e.bits == 8 * layout.ec_per_block && e.dot == 4. * e.bits as f32));
                    let (k, b, _) = projection.sites.last().copied().unwrap();
                    let q = usize::from(k);
                    g.llr[q] *= -1.;
                    let second = projection.compare(&g).unwrap();
                    for (i, (old, new)) in first.parity.iter().zip(second.parity).enumerate() {
                        assert_eq!(old.dot - new.dot, if i == usize::from(b) { 8. } else { 0. });
                    }
                    g.llr[q] *= -1.;
                }
                payload.data_codewords.pop();
                assert!(WordProjection::new(&payload, || true).is_none());
            }
        }
    }
}
