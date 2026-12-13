//! Component frames of the integer corner lattice. The graph has already
//! resolved the finder axes when its basis is built. A change of relative
//! origin (unlike a different physical assignment) is a gauge operation.
use super::LabeledLatticeSet;

/// A signed permutation in D4 and a translation, in module units.
/// Coordinates are accumulated in i64, including negation of i32::MIN.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentFrame {
    pub swap: bool,
    pub negative: [bool; 2],
    pub origin: [i32; 2],
}
impl ComponentFrame {
    pub fn aligned(origin: [i32; 2]) -> Self {
        Self {
            swap: false,
            negative: [false; 2],
            origin,
        }
    }

    fn rotate(self, z: [i32; 2]) -> [i64; 2] {
        [0, 1].map(|i| {
            let p = i64::from(z[i ^ usize::from(self.swap)]);
            if self.negative[i] {
                -p
            } else {
                p
            }
        })
    }

    /// Physical corner x = R z + o. Failure means the address is unrepresentable.
    pub fn physical(self, z: [i32; 2]) -> Option<[i32; 2]> {
        let d = self.rotate(z);
        Some([
            i32::try_from(i64::from(self.origin[0]) + d[0]).ok()?,
            i32::try_from(i64::from(self.origin[1]) + d[1]).ok()?,
        ])
    }

    /// Use z' = z + h with this returned frame. Never saturate a coordinate.
    pub fn rebase(self, h: [i32; 2]) -> Option<Self> {
        let d = self.rotate(h);
        Some(Self {
            origin: [
                i32::try_from(i64::from(self.origin[0]) - d[0]).ok()?,
                i32::try_from(i64::from(self.origin[1]) - d[1]).ok()?,
            ],
            ..self
        })
    }
}

impl LabeledLatticeSet {
    /// Both branches must belong to the same graph. Component IDs and vote
    /// counts are not observations. A changed assigned subset matters.
    pub(crate) fn same_assignment(&self, other: &Self) -> bool {
        if self.qr_size != other.qr_size || self.vertex_ids.len() != other.vertex_ids.len() {
            return false;
        }
        if self.vertex_ids == other.vertex_ids {
            return self.z_int == other.z_int;
        }
        fn key(l: &LabeledLatticeSet) -> alloc::vec::Vec<(usize, [i32; 2])> {
            let mut a: alloc::vec::Vec<_> = l
                .vertex_ids
                .iter()
                .copied()
                .zip(l.z_int.iter().copied())
                .collect();
            a.sort_unstable();
            a
        }
        key(self) == key(other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gauge_cancellation_in_all_eight_frames() {
        for d in 0..8 {
            let f = ComponentFrame {
                swap: d & 1 != 0,
                negative: [d & 2 != 0, d & 4 != 0],
                origin: [3, -4],
            };
            for i in -12..13 {
                for j in -12..13 {
                    let z = [19 - i, -7 + j];
                    let h = [i, j];
                    assert_eq!(
                        f.physical(z),
                        f.rebase(h).unwrap().physical([z[0] + i, z[1] + j])
                    );
                }
            }
        }
        let mut f = ComponentFrame::aligned([i32::MAX, 0]);
        assert!(f.physical([1, 0]).is_none());
        assert!(f.rebase([-1, 0]).is_none());
        f.origin[0] = i32::MIN;
        f.negative[0] = true;
        assert_eq!(f.physical([i32::MIN, 0]), Some([0, 0]));
    }
    #[test]
    fn physical_equality_uses_actual_vertex_mapping() {
        let l = LabeledLatticeSet {
            qr_size: 21,
            vote_support: 5,
            z_int: alloc::vec![[1, 1], [1, 2]],
            p_px: alloc::vec![[5., 6.], [5., 9.]],
            vertex_ids: alloc::vec![15, 3],
            component_shifts: alloc::vec![(0, [2, 0], 1)],
        };
        let mut r = l.clone();
        r.z_int.reverse();
        r.p_px.reverse();
        r.vertex_ids.reverse();
        r.component_shifts[0].1 = [1, 2];
        assert!(l.same_assignment(&r));
        r.z_int[0] = [1, 1];
        assert!(!l.same_assignment(&r));
        r = l.clone();
        r.qr_size = 25;
        assert!(!l.same_assignment(&r));
    }
}
