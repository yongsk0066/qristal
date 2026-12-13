//! One phase solver and one sampling contract for R3 and the R4 handoff.
//! A cancelled iteration never becomes an optical observation. Keep the
//! dense buffers in the solver until a payload has actually verified.
use super::*;
use crate::surface_field::coupled::Context;

pub(super) enum Seed<'a> {
    Projective(&'a [f64; 9]),
    Mesh(&'a [f32]),
    Calibrated { grid: &'a [f32], fast: bool },
}

pub(super) struct Verified {
    pub payload: DecodedQrPayload,
    pub samples: ReadSamples,
    pub pixels: Vec<u8>,
    pub coords: Vec<f32>,
}

pub(super) fn read(
    gray: &[u8],
    width: usize,
    height: usize,
    geom: RectifiedGeom,
    seed: Seed<'_>,
    iterations: usize,
    missing_finders: bool,
    context: Context<'_, '_>,
) -> Option<Verified> {
    let budget = context.budget;
    let sample_us = crate::scheduler::sampling_cost_us(geom).max(200);
    if !budget.can_afford_us(sample_us + 1450) {
        return None;
    }
    SURFACE_FIELD.with_borrow_mut(|sf| {
        let (existing, fast, deconvolve) = match seed {
            Seed::Projective(inverse) => {
                sf.set_inv_hom(inverse);
                (false, false, true)
            }
            Seed::Mesh(coords) => {
                sf.set_existing_grid(coords);
                (true, false, true)
            }
            Seed::Calibrated { grid, fast } => {
                sf.set_existing_grid(grid);
                (true, fast, false)
            }
        };
        let ptr = sf.solve_profiled(
            gray,
            width,
            height,
            geom.qr_size,
            geom.output_size,
            geom.content_offset,
            geom.module_pitch,
            existing,
            iterations,
            Some(context),
        );
        if ptr.is_null() || !budget.can_afford_us(sample_us) {
            return None;
        }
        let (basins, topo_code) = sf.extract_topological_basins_and_code(geom.qr_size);
        let out = evaluate_rectified_samplers_with_basins_and_code(
            sf.warped_slice(),
            geom,
            fast,
            deconvolve,
            missing_finders,
            budget,
            &basins,
            topo_code,
        )?;
        Some(Verified {
            payload: out.payload?,
            samples: (out.soft, out.aperture),
            pixels: sf.warped_slice().to_vec(),
            coords: sf.grid_coords_slice().to_vec(),
        })
    })
}
