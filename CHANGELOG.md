# Changelog

All notable changes to `qristal` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-12-26

Download native binaries, Android AARs and Web packages from the [0.6.0 release](https://github.com/yongsk0066/qristal/releases/tag/v0.6.0). See the [installation guide](docs/INTEGRATION.md) and [paired measurements](docs/BENCHMARKS.md). The default policy remains Analytic. The host and phone comparisons use Adaptive. A requested deadline is a cooperative limit.

### Measurement scope

On paired host inputs the 0.6.0 reader returned more matches within 42 ms on both Native and Web. The field app acquired 24 of 24 fast-moving presentations, up from 14. The same frame sequence replayed through each SDK gave 19 of 24, down from 21. A live SDK call returned late at 42.927 ms. The external photo comparison lost eight on-time matches across two passes. Fresh and Holdout lost matches in separate sweeps and gained matches in short alternating blocks. See the [remaining limitations](docs/ROADMAP.md).

### Changed

- Pose packing measures timing evidence on demand. Two measured finders can support a separate read when the third finder is uncertain. The codec gathers the next Reed–Solomon block directly from measured samples.
- The finder scanner packs zero bytes in groups and enumerates run boundaries in image order. Wasm retains its SIMD comparison.
- Adaptive lattice acquisition and metric retries share a price window with the scheduler. A compact observation that reaches the site limit and exceeds the graph conflict threshold reserves a chance to try its displaced unscaled view. The verification ledger and expiry rules still apply.
- Independent finder sets can reach lattice recovery earlier. An alternative outer contour can propose a missing ring without shifting the shared full-resolution pose. A supported address repair competes with a speculative third acquisition using the cost of its own graph.
- R1 priorities account for possible version retries. Local views keep independent histories of tried poses. R0 and R1 use the same projective sampler for high-order reads. Alignment search reuses samples on a half-module grid.
- The engine checks the clock during image conversion, finder scans, pose enumeration, alignment and graph construction. Projected reads share one sampler with optional raster output. The Wasm SIMD path reduces the cost of luma extraction.
- Pose sampling and optical calibration reuse projected measurements and fixed QR roles. Spectral blur recovery now checks the caller's clock inside transforms and discards incomplete output.
- A direct probe and its matching lattice share queue priority. A stale continuation cannot block a new periodic probe after registration fails. The Web adapter charges input preparation against positive deadlines and preserves the raw decode ABI.
- The Android field app observes local motion before throttling camera callbacks and distinguishes rectified samples from an available full raster.
- Benchmark runners check the requested observation policy against the actual Native and Wasm builds. The standard Web binary remains Analytic. Arena records late calls and on-time matches for Native, Wasm and the synchronous Web call alongside the original scores.

### Added

- The [observation study](docs/OBSERVATION_DESIGN.md) records decision costs, ownership of interrupted work, actual optical samples and block constraints. Its replay tools flag missing prices and distinguish an interrupted attempt from a completed miss.
- Reader-local controls compare two-finder measurements, exposure calibration and alignment proposals with the same verifier. These experiments add no public SDK trace sections.

## [0.5.0] - 2026-12-13

This source milestone includes the previously unreleased 0.4 development cycle. See the [measurements and limitations](docs/BENCHMARKS_0_5.md) for the tested configuration.

The [release workflow](.github/workflows/release.yml) builds native archives. The Rust registry step covers six crates. `qristal-wasm` supplies the module for the Web package. The [Android AAR](packages/android/README.md) is available as a source build or through local Maven publication. A source commit does not publish those packages.

### Added

- The fifth scheduler stage reconstructs module addresses with integer lattice transport, fits piecewise charts and checks bounded assignments against Reed–Solomon constraints. It can revisit uncertain regions and continue work on a registered track.
- Optional Learned and Adaptive policies rank edge, address, view and remeasurement proposals. The default remains Analytic. All policies use the same acceptance checks.
- Reciprocal-lattice estimates, graph dual certificates, crease pursuit and local sampling along a moving edge provide additional evidence for difficult reads. Compatible exposures can constrain the same codeword.
- The Android AAR supports direct camera planes, cooperative shutdown and explicit policy selection. The field app archives actual samples, camera information, optional location and separate offline replay results.
- QRS1 includes sampling and transpose information. Native modes 4 and 5 can also return QRT2 recovery records for successful reads and misses. A read can expose the initial and accepted sample grids, or the constraints used for an ordered optical correction.
- Added proofs and finite controls for recovery, integer optimal faces, candidate ownership and observation order. See [verification scope](docs/ARCHITECTURE.md#verification).

### Changed

- The engine accounts for follow-up observations during discovery and distinguishes paused work from a completed attempt. Native-resolution observations can retain priority over expensive rectifications.
- The C interface exposes policy selection, cancellation preparation, shutdown and engine failure. The Web SDK reports the active policy, search status and the winning sampling method.
- Benchmark output defaults to `bench/.cache/reports/`. Grand hides ungraded payloads by default. Their text and raw bytes were removed from the older public Grand report without changing its scores.
- Polygon grading maximizes one-to-one matches before spatial score. QR-DN targets use independently checked labels. Arena and Grand record the policy used for each measurement.

### Fixed

- Added an image-based second measurement for extreme extrapolation on curved symbols. The replacement must improve optical agreement and decode to the same code. The trace retains the original measurement when requested.
- Corrected rank accounting for crease constraints, observation support, partial-bit erasures and codeword ambiguity. Version 1 ordered-statistics recovery now checks the terminator, alignment and padding.
- Fixed Android lifetime and input checks, preserved sample order on transposition and stopped substituting a rendered raster for direct measurements.
- Extended the Reed–Solomon locator workspace at maximum erasure degree.
- Large regions can use a smaller detector image and sample the original sensor plane. Phase correction, finder scans and resampling now check for cancellation during processing. The engine discards incomplete warps.
- The field app records stage intervals and admission decisions on misses as well as hits. The 42 ms search remains cooperative.

## [0.3.1] - 2026-12-08

### Added
- **Machine-Checked Formal Verification Suite (`formal/`, `.github/workflows/ci.yml`)**:
  - **Lean 4 (`leanprover/lean4:v4.36.0`, `formal/lean4/GictProofs.lean`)**: 16 constructive machine-checked theorems (`0 sorryAx`, `0` custom axioms) proving MDS Spatial Witness uniqueness, Codeword Gauge Invariance, General Codeword Quotient Identifiability ($k_{\text{alias}} = \operatorname{rank}(F N_K)$), 0-Cochain Triangle Coboundary Exactness ($d_1(d_0 z) \equiv 0$), Affine Fiber Kernel Bijection ($|W^{-1}(y)| = |\ker W|$), Finite Boole Union Bound, Punctured Geometric Syndrome Distance Lower Bound, Joint Algebraic–Optical Dual Separation, and Multi-Block Trial Ledger Conservation.
  - **TLA+ (`TLC v1.7.4`, `formal/tla/`)**: Exhaustive finite-state model checking of `GictBlockSchurEquivalence.tla` (`1,024` CI / `262,144` full states verifying Quotient-First Block-Schur projection against joint parity elimination) and `GictUnifiedKernel.tla` (`309,136` distinct states / `478,496` transitions verifying concurrent multi-thread `VerificationLedger` safety, `rank(F N_K) == 0` uniqueness, non-rejecting `d_G` certification, and consistent-wrong Tier-1 $\to$ Tier-2 unpinned fallback).
- **Geometry-Induced Coding Theory (GICT) & 2nd-Gen GASI Unified Kernel (`qristal-codec`, `qristal-hal`, `qristal-vision`)**:
  - **Full `1..=81`-Block `BlockSchurQuotientSolver` (`binary_nullspace.rs`)**: Eliminates `MAX_COUPLED_PARITY_ROWS` truncation by projecting local erasures $E_b$ per RS block into a `256`-byte `[u64; 32]` global RREF spatial quotient basis with exact Parity Information Conservation (`ParityBudgetDecomposition`: $m = r_e + r_g + r_v$), `[u64; 4]` symbol-footprint MDS Spatial Witness fast-paths, and word-packed exact `k_alias = rank(F N_K)` codeword quotient enumeration (`refinement_rust_kernel_matches_exhaustive_codeword_quotient_and_consistent_wrong_topo_fallback`).
  - **0-Cochain Physical Topological Geometry Code (`TopologicalConstraintSet`, `surface_field.rs`)**: Extracts heuristic Dirichlet anchor zero-pins (`Rule T1`) and smooth 0-cochain coboundaries $(d_0 z)(a, b) = z_a \oplus z_b = 0$ (`Rule T2`, excluding unsound 0-cell triple loops per Lean 4 Theorem 8) with mandatory end-to-end Tier-1 $\to$ Tier-2 unpinned recovery.
  - **4-Lane Sparse SIMD128 `Walsh–Quotient` 2D PSF Optical Solver & `VerificationLedger`**: Added `fwht_f32x4_inplace` (`aarch64-neon`, `wasm32-simd128`, `x86_64-sse2`, scalar), `VerificationLedger` (`Q48` atomic Boole Union-Bound ledger), pose-local 8-kernel `5x5` finder PSF & reflectance calibration (`estimate_module_psf_5x5_and_reflectance`), `try_rs_walsh_quotient_optical_block` (`3 / 7` at `13.6 ms` `16ms`-realtime on `Axis 27`), and post-NMS low-resolution continuous bilinear sub-Nyquist ring detection (`topo_finder.rs`).
- **`20,689`-Frame `QRB3` Grand Benchmark & `AffinePayloadObservabilityAnalyzer` (`bench/`)**:
  - Added `bench/run-grand.mjs`, `bench/grand-datasets.lock.json`, `QRB3` `Gray8`/`RGBA8` streaming, `qristal-bench stress-fpr` (`10,000` adversarial non-QR & 3-finder BCH-valid impostors: `0 / 10,000` FP, 95% Clopper-Pearson UB $\le 0.02995\%$), `qristal-bench gict-analyze` (exact $\mathbb{F}_2$-affine ISO Byte-mode $q(p) = a \oplus L p$ rank & Monte Carlo verifier), and `Axes 26..27` 2nd-Gen GASI ablation suite (`bench/baselines/v0.3.1-grand-standard.json`).

### Fixed
- **Cross-Instance `PyramidArena` & `Projection` Generation Isolation (`engine.rs`, `arena_pyramid.rs`, `projection.rs`)**: Replaced per-instance `generation += 1` counters with a process-wide monotonic `AtomicU64` generation stride (`+2,000,000` per frame) and dimension-change cache invalidation so multiple `VisionEngine` instances interleaved on the same thread never collide on thread-local pyramid buffers.
- **Out-of-Order Trailing-Pivot RREF Reduction (`GlobalSpatialQuotientBasis::fold_quotient_row`)**: Reduced newly inserted quotient pivots against pre-existing lower-row pivots before upward elimination, preserving exact canonical RREF regardless of row insertion order.

## [0.3.0] - 2026-12-08

### Added
- **Unified Optical–Topological–Algebraic Nullspace Codec (`qristal-codec/binary_nullspace.rs`)**:
  - **Bit-Level Binary-Image Reed-Solomon Nullspace Solver (`try_rs_binary_nullspace_block`)**: Expands $\text{GF}(2^8)$ syndrome equations into packed 128-bit $\text{GF}(2)$ linear systems $H_U x_U = s$ (`< 20 us` with `< 0.2 us` $O(n_{\text{bits}})$ weak-bit pre-gate), recovering scattered single-bit specular glints across $> 2t$ distinct bytes (`7 / 7` offline and `5 / 7` at `42 ms` on `Axis 23`, vs. `1 / 7` and `0 / 7` in `v0.2.0`).
  - **Coupled Multi-Block Interleaved Disjoint Phase-Basin Solver (`decode_coupled_disjoint_basins`, `try_disjoint_phase_slip_recovery`)**: Couples interleaved Reed-Solomon blocks simultaneously via $[H D \;\; H E][z; x]^\top = H c_0$ over pairwise-disjoint spatial phase basins (`7 / 7` on `Axis 24`), bounding coupled parity rows to `MAX_COUPLED_PARITY_ROWS = 1,024` across `V1..V40` (`81` blocks on `V40-H` solved in `< 0.18 ms` and verified across all blocks).
  - **Adaptive Multi-Trial Boole Union-Bound FPR Gate (`RecoveryCertificate`)**: Enforces `MIN_BLOCK_CODIMENSION_BITS = 32`, `MIN_COUPLED_CODIMENSION_BITS = 40`, explicit multi-trial union-bound log-FPR accounting ($\log_2 P_{\text{FP, frame}} \le \log_2 N_{\text{trials}} - (m - \operatorname{rank}(M)) \le -24$), and $\ge 76\%$ confident unslipped optical anchor agreement.
- **Discrete Hodge Curl + Global $H^1(\Omega_{\text{act}}; \mathbb{Z})$ Cycle Holonomy (`qristal-vision/surface_field.rs`)**:
  - Added `compute_hodge_curl_and_holonomy` & `HodgeHolonomyReport`, combining local $2 \times 2$ plaquette curl ($d_1 \omega \neq 0$) with spanning-forest fundamental cycle integration and Jordan-dual 8-connected exterior flood-fill to detect **curl-free ($d_1 \omega = 0$) global integer phase slips winding around occluded/glare interior holes** (`interior_hole_count > 0`) as well as disconnected anchor islands (`active_island_count > 1`).
- **`L1/L2` Multi-Scale Channel Decoupling, `L2` Blind Pre-Deblur & Flash-Cubical Persistent Homology (`arena_pyramid.rs`, `topo_finder.rs`)**:
  - Added `SensorChannel::CoarseL2BlindDeblurAndTopo` combining `L2` (`1/4x`, `<= 512 px`) 2D cepstral blind PSF Wiener pre-deblurring with 256-bucket grayscale sublevel-set persistent homology (`detect_flash_cubical_persistence_on`, dark-ink moment freeze + local-exposure elder ordering), lifting `Axis 25` steep-tilt + motion-blur recovery to `7 / 7` (`100%`).
- **Cooperative Sub-Millisecond Preemption & Canonical Deadline Policy (`qristal-hal`, `qristal-wasm`, `qristal-ffi`, `qristal-cli`)**:
  - Added `BudgetPolicy::from_deadline_ms` and `BudgetPolicy::realtime_16ms()`, plus `AtomicBool` cooperative cancellation across Rust (`VisionEngine::decode_with_pool_trace_and_abort`), WebAssembly (`qristal_request_abort` / `QristalWebEngine.requestAbort()`), and C99 FFI (`qristal_engine_request_abort`).
- **Standalone Cryptographically Pinned Benchmark & Ablation Platform (`bench/`)**:
  - Zero-crate Rust simulator (`qristal-sim`) and objective grader/daemon (`qristal-bench`) paired with `bench/run-arena.mjs`, SHA-256 merkle dataset pins (`datasets.lock.json`, `synthetic-514.lock.json`), zero-copy `SharedArrayBuffer` `RGBA8` parity across Native & Wasm, 8-worker sharded `QRB2` streaming daemons, bipartite maximum-weight 4-corner polygon matching (`match_polygons_bipartite`), `UNREACHED` observation-completeness grading, exact Clopper-Pearson 95% confidence bounds, and 4-way factorized PDE ablation (`PdeRegularizerConfig`, `with_thread_pde_config`).
- **Multi-Ecosystem Release Packaging & Pipelines**:
  - `@qristal/web` prebuilt ESM `dist/*.js` + `dist/*.d.ts` declarations and `jsr.json`, `qristal-cli` `cargo-binstall` metadata, C99 FFI `qristal.pc.in` (`pkg-config`) and `qristalConfig.cmake`, bare-metal `wasm32-unknown-unknown` `#![no_std]` CI verification, and tag-triggered 7-target + macOS `universal2` `.github/workflows/release.yml` with build provenance attestations.

### Changed
- **Conditional Right-Censored Tobit Log-Survival Glare LLR (`qristal-vision/llr_sampler.rs`)**: Uses each `7x7` tile's local 68th-percentile diffuse white baseline (`tile_med_white`, 15-glint breakdown point) so clean `0/255` digital bitmaps and brightly lit 3D Lambertian origami facets retain full positive white LLR while super-white specular glints and broad veiling glare attenuate smoothly toward `LLR = 0`.
- **True Geman-McClure + Damped Lexicographic SOR Surface PDE (`qristal-vision/surface_field.rs`)**: Upgraded from `O(delta^-2)` Cauchy weights to `O(delta^-4)` Geman-McClure `(1 + (g/0.46)^2)^-2` (`floor = 0.032`) with `14` sweeps of `omega = 1.28` lexicographic SOR + `2` Gauss-Seidel polish sweeps (avoiding `(2*gx, 2*gy)` Red-Black checkerboard aliasing).
- **Fixed `16 ms` Host Deadline Rounding Bug (`qristal-wasm`, `qristal-ffi`, `qristal-cli`)**: Eliminated `if deadline_ms <= 45 { realtime_42ms() }` host branches that previously overwrote `16 ms` (60 fps) requests to `42 ms`.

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
- **Percolating Background Topology Guard (`topo_finder.rs`, `finder_ccl.rs`, `pose_graph.rs`)**: Added $O(1)$ bounding-box fill ratio and `L1` `cached_half_bin` cross-symbol gap guards.

## [0.1.0] - 2026-12-08

### Added
- Initial standalone pure-Rust workspace (`0` external crates, `0 B` ML weights) across 7 crates (`qristal-trace`, `qristal-hal`, `qristal-codec`, `qristal-vision`, `qristal-wasm`, `qristal-ffi`, `qristal-cli`) and TypeScript Web SDK (`@qristal/web`).
- `#![no_std] + alloc` ISO/IEC 18004 Model 2 encoder (`V1..V40`, 8-mask penalty optimizer), soft-decision `GF(2^8)` Reed-Solomon decoder (`BM/Forney`, `GMD`, `GrayChaseII`, `OSD-2`), embedded JIS X 0208 Kanji/Shift_JIS table, ECI SBCS tables, and MDL Bayesian charset automaton.
- Multi-ISA SIMD kernels (`aarch64-neon`, `wasm32-simd128`, `x86_64-avx2`, scalar fallback), `NativeWorkStealingPool`, stable C99 header (`include/qristal.h`), and single-call Wasm binary wire protocol (`QRS1`).
