//! Version and origin votes for integer lattice coordinates.
//! A local finder projection is independent of N up to a translation:
//! TL: 0, TR: (N-7,0), BL: (0,N-7). Fitting the same local DLT seven
//! times is unnecessary. Keep each vote in the finder's own coordinates,
//! combine at each candidate N, then materialize only the winning field.
use super::{compute_dlt_homography, CellGrid2D, LabeledLatticeSet, LatticeTransportState};
use alloc::vec::Vec;

fn offset(role: u8, n: i32) -> [i32; 2] {
    match role {
        0 => [0, 0],
        1 => [n - 7, 0],
        _ => [0, n - 7],
    }
}
struct Component {
    id: usize,
    votes: Vec<([i32; 2], usize, u8)>,
}
#[derive(Clone, Debug)]
pub(crate) struct Origins {
    pub(super) n: usize,
    support: usize,
    pub(super) shifts: Vec<(usize, [i32; 2], usize)>,
}

fn collect(state: &LatticeTransportState, addresses: &[[i32; 2]]) -> Vec<Component> {
    // The 7.8-module window centered at 3.5 cannot reach the
    // opposite boundary even at the smallest allowed N = 21.
    let n = 21;
    let p_grid = CellGrid2D::build(&state.pts, (state.pitch_px * 1.2).max(4.0));
    let mut result: Vec<Component> = Vec::new();
    let mut add = |id: usize, origin: [i32; 2], role: u8| {
        let v = match result.iter_mut().find(|x| x.id == id) {
            Some(x) => x,
            None => {
                result.push(Component {
                    id,
                    votes: Vec::new(),
                });
                result.last_mut().unwrap()
            }
        };
        let off = offset(role, n);
        let local = [origin[0] - off[0], origin[1] - off[1]];
        if let Some(x) = v.votes.iter_mut().find(|x| x.0 == local && x.2 == role) {
            x.1 += 1
        } else {
            v.votes.push((local, 1, role));
        }
    };
    let thresh_d = state.pitch_px * 0.48;
    let thresh_d2 = thresh_d * thresh_d;

    for fr in &state.finder_rings {
        let [dx, dy] = offset(fr.role, n);
        let mut corrs = Vec::with_capacity(12);
        let mut center_u = 0.0_f64;
        let mut center_v = 0.0_f64;

        for (inset, poly) in fr.rings.iter().enumerate() {
            let lo = inset as i32;
            let hi = 7 - inset as i32;
            let locs = [
                [dx + lo, dy + lo],
                [dx + hi, dy + lo],
                [dx + hi, dy + hi],
                [dx + lo, dy + hi],
            ];
            for (loc, obs_p) in locs.iter().zip(poly.iter()) {
                corrs.push(((obs_p[0], obs_p[1]), (f64::from(loc[0]), f64::from(loc[1]))));
                center_u += f64::from(loc[0]);
                center_v += f64::from(loc[1]);

                let mut best_d2 = thresh_d2;
                let mut best_v = usize::MAX;
                p_grid.for_each_in_radius(obs_p[0], obs_p[1], thresh_d, |vi| {
                    let vx = state.pts[vi][0] - obs_p[0];
                    let vy = state.pts[vi][1] - obs_p[1];
                    let d2 = vx * vx + vy * vy;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_v = vi;
                    }
                });
                if best_v != usize::MAX {
                    let sh = [loc[0] - addresses[best_v][0], loc[1] - addresses[best_v][1]];
                    add(state.component[best_v], sh, fr.role);
                }
            }
        }

        // Local finder-neighborhood homography projection votes (`<= 7.8` modules from finder center)
        if let Some(h) = compute_dlt_homography(&corrs) {
            let cu = center_u / 12.0;
            let cv = center_v / 12.0;
            for (vi, p) in state.pts.iter().enumerate() {
                let w = h[6] * p[0] + h[7] * p[1] + h[8];
                if w.abs() < 1e-10 {
                    continue;
                }
                let pu = (h[0] * p[0] + h[1] * p[1] + h[2]) / w;
                let pv = (h[3] * p[0] + h[4] * p[1] + h[5]) / w;
                if (pu - cu).abs().max((pv - cv).abs()) >= 7.8 {
                    continue;
                }
                let qu = pu.round() as i32;
                let qv = pv.round() as i32;
                if (pu - f64::from(qu)).abs().max((pv - f64::from(qv)).abs()) < 0.23
                    && qu >= 0
                    && qu <= n
                    && qv >= 0
                    && qv <= n
                {
                    let sh = [qu - addresses[vi][0], qv - addresses[vi][1]];
                    add(state.component[vi], sh, fr.role);
                }
            }
        }
    }

    result
}

fn combine(components: &[Component], qr_size: usize) -> Origins {
    let mut shifts = Vec::new();
    let mut support = 0;
    let mut merged: Vec<([i32; 2], usize, usize)> = Vec::new();
    for comp in components {
        merged.clear();
        for &(local, cnt, role) in &comp.votes {
            let [dx, dy] = offset(role, qr_size as i32);
            let sh = [local[0] + dx, local[1] + dy];
            let tl = if role == 0 { cnt } else { 0 };
            if let Some(x) = merged.iter_mut().find(|x| x.0 == sh) {
                x.1 += cnt;
                x.2 += tl;
            } else {
                merged.push((sh, cnt, tl));
            }
        }
        // Prefer the absolute anchor only when it can survive the
        // component admission rule on its own. A lone TL corner cannot
        // veto a coherent vote from the other observed rings.
        let prefer_tl = merged.iter().any(|x| x.2 >= 2);
        let weight = |x: &([i32; 2], usize, usize)| if prefer_tl { x.2 } else { x.1 };
        let Some(best) = merged.iter().max_by_key(|&x| weight(x)) else {
            continue;
        };
        let best_sh = best.0;
        support += merged
            .iter()
            .filter(|(s, _, _)| s[0].abs_diff(best_sh[0]).max(s[1].abs_diff(best_sh[1])) <= 1)
            .map(|x| x.1)
            .sum::<usize>();
        if weight(best) >= 2 {
            shifts.push((comp.id, best_sh, weight(best)));
        }
    }
    Origins {
        n: qr_size,
        support,
        shifts,
    }
}

pub(super) fn select(state: &LatticeTransportState, addresses: &[[i32; 2]]) -> Origins {
    choose(&collect(state, addresses), state.rough_n)
}

fn choose(votes: &[Component], n: usize) -> Origins {
    let mut best = combine(votes, n);

    for distance in [4, 8, 12] {
        for m in [n.saturating_sub(distance), n + distance] {
            if !(21..=177).contains(&m) {
                continue;
            }
            let c = combine(votes, m);
            if c.support > best.support {
                best = c;
            }
        }
    }
    best
}

pub(super) fn materialize(
    state: &LatticeTransportState,
    addresses: &[[i32; 2]],
    origins: Origins,
) -> LabeledLatticeSet {
    let Origins {
        n: qr_size,
        support: vote_support,
        shifts: component_shifts,
    } = origins;
    let n = qr_size as i32;
    let mut z_int = Vec::new();
    let mut p_px = Vec::new();
    let mut vertex_ids = Vec::new();
    for &(comp, best_sh, _) in &component_shifts {
        for (vi, &c_id) in state.component.iter().enumerate() {
            if c_id != comp {
                continue;
            }
            let Some([zu, zv]) = super::ComponentFrame::aligned(best_sh).physical(addresses[vi])
            else {
                continue;
            };
            if zu >= 0 && zu <= n && zv >= 0 && zv <= n {
                z_int.push([zu, zv]);
                p_px.push(state.pts[vi]);
                vertex_ids.push(vi);
            }
        }
    }

    LabeledLatticeSet {
        qr_size,
        vote_support,
        z_int,
        p_px,
        vertex_ids,
        component_shifts,
    }
}

/// Labels connected component origins by voting integer translations against all available
/// (`1..=3`) finder anchor rings (`12` corner anchors + finder-local homography projection per finder).
pub fn label_lattice_vertices(
    state: &LatticeTransportState,
    addresses: &[[i32; 2]],
    qr_size: usize,
) -> LabeledLatticeSet {
    materialize(
        state,
        addresses,
        combine(&collect(state, addresses), qr_size),
    )
}

pub(crate) fn label_nearby_sizes(
    state: &LatticeTransportState,
    addresses: &[[i32; 2]],
) -> LabeledLatticeSet {
    let votes = collect(state, addresses);
    materialize(state, addresses, choose(&votes, state.rough_n))
}

/// Transport observed physical addresses to a different relative field on
/// the same vertices. Translation is a mode of *paired* displacements per
/// component. A component with no unique mode supplies no restored site.
/// This generates a sibling, never overwriting its source observations.
#[cfg(feature = "learned-lattice")]
impl LabeledLatticeSet {
    pub(crate) fn transport_origin(
        &self,
        state: &LatticeTransportState,
        relative: &[[i32; 2]],
    ) -> Option<Self> {
        if relative.len() != state.pts.len()
            || relative.len() != state.component.len()
            || self.vertex_ids.len() != self.z_int.len()
        {
            return None;
        }
        let mut votes = Vec::with_capacity(self.vertex_ids.len());
        for (&i, &p) in self.vertex_ids.iter().zip(&self.z_int) {
            let component = *state.component.get(i)?;
            if let Some(frame) = super::ComponentFrame::aligned(p).rebase(*relative.get(i)?) {
                votes.push((component, frame.origin));
            }
        }
        votes.sort_unstable();
        let mut shifts = Vec::new();
        for part in votes.chunk_by(|a, b| a.0 == b.0) {
            let mut winner = None;
            let mut best = 0;
            for run in part.chunk_by(|a, b| a.1 == b.1) {
                match run.len().cmp(&best) {
                    core::cmp::Ordering::Greater => {
                        best = run.len();
                        winner = Some(run[0].1);
                    }
                    core::cmp::Ordering::Equal => winner = None,
                    _ => {}
                }
            }
            if let Some(d) = winner.filter(|_| best >= 2) {
                shifts.push((part[0].0, d, best));
            }
        }
        if shifts.is_empty() {
            return None;
        }
        let support = shifts.iter().map(|v| v.2).sum();
        let sibling = materialize(
            state,
            relative,
            Origins {
                n: self.qr_size,
                support,
                shifts,
            },
        );
        (!sibling.same_assignment(self)).then_some(sibling)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice_transport::FinderAnchorRings;

    #[test]
    fn an_isolated_tl_vote_cannot_discard_a_supported_component() {
        let votes = |a, b| Component {
            id: 8,
            votes: vec![([23, 9], a, 0), ([1, 9], b, 1)],
        };
        assert_eq!(combine(&[votes(1, 25)], 29).shifts, vec![(8, [23, 9], 26)]);
        assert!(combine(&[votes(1, 0)], 29).shifts.is_empty());
        // An independently supported TL anchor still wins a conflict.
        let c = Component {
            id: 5,
            votes: vec![([13, 6], 2, 0), ([1, 9], 25, 1)],
        };
        assert_eq!(combine(&[c], 29).shifts, vec![(5, [13, 6], 2)]);
    }

    #[cfg(feature = "learned-lattice")]
    #[test]
    fn paired_transport_abstains_on_ties_and_preserves_measurements() {
        let s = LatticeTransportState {
            rough_n: 25,
            pitch_px: 6.,
            tl_center: [20., 20.],
            basis: [6., 0., 0., 6.],
            finder_rings: vec![],
            component: vec![0, 0, 0, 0, 4, 4, 4],
            pts: (0..7).map(|i| [i as f64, 2.]).collect(),
            z_norm: vec![],
            local_frames: vec![],
            edges: vec![],
            tree_addresses: vec![[0, 0], [1, 0], [2, 0], [3, 0], [0, 0], [0, 1], [0, 2]],
            tree_conflicts: 0,
        };
        let a = LabeledLatticeSet {
            qr_size: 25,
            vote_support: 6,
            z_int: vec![[2, 2], [3, 2], [5, 2], [6, 2], [6, 6], [6, 7]],
            p_px: s.pts[..6].to_vec(),
            vertex_ids: (0..6).collect(),
            component_shifts: vec![(0, [2, 2], 2), (4, [6, 6], 2)],
        };
        let out = a.transport_origin(&s, &s.tree_addresses).unwrap();
        assert_eq!(out.component_shifts, vec![(4, [6, 6], 2)]);
        assert_eq!(out.z_int, vec![[6, 6], [6, 7], [6, 8]]);
        assert_eq!(out.vertex_ids, vec![4, 5, 6]);
        assert_eq!(out.p_px, s.pts[4..]);
        assert!(out.transport_origin(&s, &s.tree_addresses).is_none());
        assert!(a.transport_origin(&s, &s.tree_addresses[1..]).is_none());
        assert_eq!(a.z_int.len(), 6);
    }

    #[test]
    fn only_shared_components_constrain_size_and_ambiguous_ties_keep_the_seed() {
        for n in [21, 25, 33, 45, 177] {
            let shift = [7, -4];
            let span = n as i32 - 7;
            let all = vec![
                (shift, 16, 0),
                ([shift[0] - span, shift[1]], 12, 1),
                ([shift[0], shift[1] - span], 10, 2),
            ];
            let separate: Vec<_> = all
                .iter()
                .enumerate()
                .map(|(id, &vote)| Component {
                    id,
                    votes: vec![vote],
                })
                .collect();
            let wrong = if n == 177 { 165 } else { n + 4 };
            assert_eq!(choose(&separate, wrong).n, wrong);
            let chosen = choose(&[Component { id: 7, votes: all }], wrong);
            assert_eq!(chosen.n, n);
            assert_eq!(chosen.support, 38);
            assert_eq!(chosen.shifts, vec![(7, shift, 16)]);
        }
    }

    #[test]
    fn origin_votes_translate_without_reprojecting_finder_windows() {
        let n = 33;
        let mut rings = Vec::new();
        let mut points = Vec::new();
        let mut addresses = Vec::new();
        let mut truth = Vec::new();
        for role in 0..3 {
            let [du, dv] = offset(role, n);
            rings.push(FinderAnchorRings {
                role,
                rings: [0, 1, 2].map(|d| {
                    let u = 7 - d;
                    [[d, d], [u, d], [u, u], [d, u]].map(|[x, y]| {
                        let (x, y) = (x + du, y + dv);
                        let p = [13. + 6. * x as f64, 15. + 8. * y as f64];
                        points.push(p);
                        addresses.push([x - 5, y + 8]);
                        truth.push([x, y]);
                        p
                    })
                }),
            });
        }
        let state = LatticeTransportState {
            rough_n: 29,
            pitch_px: 7.,
            tl_center: [34., 43.],
            basis: [6., 0., 0., 8.],
            finder_rings: rings,
            component: vec![0; points.len()],
            pts: points.clone(),
            z_norm: vec![],
            local_frames: vec![],
            edges: vec![],
            tree_addresses: addresses.clone(),
            tree_conflicts: 0,
        };
        let best = label_nearby_sizes(&state, &addresses);
        assert_eq!(best.qr_size, 33);
        assert_eq!(best.z_int, truth);
        assert_eq!(best.p_px, points);
        assert_eq!(best.vertex_ids, (0..36).collect::<Vec<_>>());
        for m in (21..=45).step_by(4) {
            let single = label_lattice_vertices(&state, &addresses, m);
            if m == 33 {
                assert_eq!(single.vote_support, best.vote_support);
                assert_eq!(single.component_shifts, best.component_shifts);
            } else {
                assert!(single.vote_support < best.vote_support);
            }
        }
    }
}
