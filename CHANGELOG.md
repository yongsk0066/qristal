# Changelog

All notable changes to `qristal` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-08

### Added
- **Unified Anytime Hypothesis Scheduler (`qristal-vision/scheduler.rs`)**: Replaced all modal `fast_mode` branches with a unified marginal-utility (`hit_prob / est_cost_us`) priority queue and 4-rung state machine (`Rung0SeedProbe` through `Rung3PhaseFieldAndCylinder`), enforcing deterministic deadline convergence via `BudgetTracker::can_afford_us`.
- **Coarse-to-Fine `SensorPyramid<'a>` & Streaming SIMD Dyadic Ingest (`qristal-vision/arena_pyramid.rs`, `qristal-hal`)**: Bottom-up `L3 -> L2 -> L1 -> L0` scale-space seeding (`~3.2 ms`) paired with zero-copy strided `L_sensor` ROI crops up to `12.2 MP` (`4032x3024`) and streaming `8 KB` L1-cached SIMD `2x2` box downsampling.
- **Unified Landmark Correspondence Graph & $C^0$ Planar Hinge Homology (`qristal-vision/landmark_mesh.rs`)**:
  - Single-finder local Golay(18,6) version locking (`V7..V40`) for partial `k in {3, 2, 1}` poses.
  - Full-rank off-diagonal 7-module shoulder DLT + camera-space alignment ring closure (`m in [0..46]`) for `k = 2` glare/damaged symbols (`8/8` on destroyed-finder sweep).
  - Hierarchical `9x9 -> 17x17 -> 33x33` biharmonic multigrid alignment mesh across `V1..V40`.
  - Closed-form 3-DoF $C^0$ Planar Perspective Homology for sharp paper folds composed orthogonally with $65 \times 65$ quadrature phase-locked surface PDEs.
- **Pose-Local Spectral Deblurring (`qristal-vision/spectral_cepstrum.rs`)**: Candidate-ROI (`<= 256x256`) `(Linear-Motion sinc x Circular-Defocus J1)` OTF Wiener restoration and screen-Moiré notch filtering (`< 0.9 ms`).

### Changed
- **257-Phase Lanczos-3 Lookup Table (`qristal-vision/warp_nonrigid.rs`)**: Eliminated live per-pixel `f32::sin()` calls (`> 40x` speedup on high-density non-rigid warps).
- **MSE-Gated 5-Tap PSF Dealiasing LLR (`qristal-vision/llr_sampler.rs`)**: Preserved uniform-polarity `3x3` finder/module cores against Gibbs ringing (`8/8` on soft-glint specular reflection sweep).
- **Strict ISO/IEC 18004 §7.9.2 BCH(15,5) Bounded-Distance Uniqueness (`qristal-codec/decode.rs`)**: Enforced `err <= 3 && 2 * err + er <= 6` (`d_min = 7`), guaranteeing **`0 / 374 (0.0%)`** false positives across all real-world, cross-symbology, and adversarial near-QR negatives.
- **Percolating Background Topology Guard (`topo_finder.rs`, `finder_ccl.rs`, `pose_graph.rs`)**: Added $O(1)$ bounding-box fill ratio and `L1` `cached_half_bin` cross-symbol gap guards, unlocking `5.15x` faster offline `P50` (`39.97 ms`) and `13.2x` tighter `42 ms` realtime `P95` (`65.2 ms` on unresized `12.2 MP` frames) while reaching **`649 / 703 (92.3%)`** real-world photo accuracy.

## [0.1.0] - 2026-12-08

### Added
- Initial standalone pure-Rust workspace (`0` external crates, `0 B` ML weights) across 7 crates (`qristal-trace`, `qristal-hal`, `qristal-codec`, `qristal-vision`, `qristal-wasm`, `qristal-ffi`, `qristal-cli`) and TypeScript Web SDK (`@qristal/web`).
- `#![no_std] + alloc` ISO/IEC 18004 Model 2 encoder (`V1..V40`, 8-mask penalty optimizer), soft-decision `GF(2^8)` Reed-Solomon decoder (`BM/Forney`, `GMD`, `GrayChaseII`, `OSD-2`), embedded JIS X 0208 Kanji/Shift_JIS table, ECI SBCS tables, and MDL Bayesian charset automaton.
- Multi-ISA SIMD kernels (`aarch64-neon`, `wasm32-simd128`, `x86_64-avx2`, scalar fallback), `NativeWorkStealingPool`, stable C99 header (`include/qristal.h`), and single-call Wasm binary wire protocol (`QRS1`).
