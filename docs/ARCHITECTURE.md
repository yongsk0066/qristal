# `qristal` Architecture Specification

`qristal` is built around a single guiding principle: **Zero-Patchwork Architectural Unification**. Rather than maintaining separate fast vs. slow codepaths (`if !fast_mode`), ad-hoc per-dataset patches, or heavyweight external dependencies, `qristal` decomposes QR recovery under severe optical degradation into **four orthogonal mathematical & systems abstractions**.

---

## 1. Crate Dependency DAG & Memory Model

```text
                ┌─────────────────────┐
                │    qristal-trace    │  #![no_std] — Generic zero-cost TraceSink
                └──────────┬──────────┘
            ┌──────────────┴──────────────┐
            ▼                             ▼
  ┌───────────────────┐         ┌───────────────────┐
  │    qristal-hal    │         │   qristal-codec   │  #![no_std] + alloc — ISO/IEC 18004
  │  ImageView, SIMD, │         │  BCH/Golay, OSD-2 │  Encoder, GF(2^8) Soft RS, JIS/ECI,
  │  Pool, Clock/Budg │         │  RS, MDL Charset  │  MDL Bayesian Charset Automaton
  └─────────┬─────────┘         └─────────┬─────────┘
            └──────────────┬──────────────┘
                           ▼
                ┌─────────────────────┐
                │   qristal-vision    │  Pure-Rust Unified Anytime Vision Engine
                └──────────┬──────────┘
         ┌─────────────────┼─────────────────┐
         ▼                 ▼                 ▼
┌─────────────────┐ ┌─────────────┐ ┌─────────────────┐
│  qristal-wasm   │ │ qristal-ffi │ │   qristal-cli   │
│  Wasm SIMD128   │ │  C99 ABI    │ │  Multi-Core CLI │
└────────┬────────┘ └─────────────┘ └─────────────────┘
         ▼
┌─────────────────┐
│  @qristal/web   │  TypeScript ESM + Web Worker + Optional WebGPU Pre-Pass
└─────────────────┘
```

### Key Systems Invariants
1. **Strict Acyclic Workspace (`0` Third-Party Crates)**: Every crate depends exclusively on lower layers in the DAG above.
2. **Zero-Cost Diagnostic Telemetry (`TraceSink`)**: `VisionEngine::decode_with_pool_and_trace<T: TraceSink>` is monomorphized over `T`. Production callers pass `NullTraceSink`, compiling every telemetry hook down to **zero machine instructions**, while debuggers and visualizers pass `RecordingTraceSink` to inspect pyramid planes, finder cliques, manifold meshes, and Reed-Solomon block syndromes.
3. **Zero-Copy Strided Host Views & Resident Thread-Local Arenas**:
   - Host frames enter via `ImageView<'a>` (`Gray8`, `Rgba8`, `Bgra8`, `Nv12Y` with arbitrary row stride up to `12.2 MP+`).
   - Heavy working buffers (`PyramidArena`, `PoseGraphState`, `Warp`, `NonRigidWarp`, `SurfaceFieldSolver`, `CepstrumArena`) live in reusable per-worker scratchpad arenas keyed by monotonic `generation` IDs—eliminating per-frame heap churn across both single-threaded Wasm and multi-core `NativeWorkStealingPool` runs.

---

## 2. Pillar I: `SensorPyramid<'a>` & Pose-Local OTF Restoration

### Bottom-Up Dyadic Scale Space (`L_sensor -> L0 -> L1 -> L2 -> L3`)
- High-resolution smartphone frames (e.g., `4032x3024` `12.2 MP`) suffer from two opposing failure modes when processed at a single fixed resolution:
  1. **Macro finder hollowing (`close` / `monitor`)**: A close-up QR filling a `2000px` frame has a `~180px`-wide central `3x3` finder core; fixed-window local adaptive binarizers hollow out the center into white background.
  2. **Far-field aliasing (`lots` 60-QR walls)**: Downscaling the entire frame to `640px` or `1280px` destroys `1.4 px/module` tiny symbols beyond the Nyquist limit.
- `SensorPyramid<'a>` (`crates/qristal-vision/src/arena_pyramid.rs`) resolves both simultaneously:
  - **Streaming Hardware-SIMD `2x2` Dyadic Ingest**: For `> 2048px` frames, `qristal-hal::extract_luma_scaled_and_histogram` streams row pairs through an `8 KB` L1-cached buffer using `aarch64-neon` / `wasm32-simd128` / `x86_64-avx2` BT.601 luma extraction fused with `2x2` box downsampling to materialize `L0 (<= 2048px)` plus `L1 (1/2x)`, `L2 (1/4x)`, and `L3 (1/8x)` in `< 1.8 ms`.
  - **Coarse-First Seeding (`L3 + L2 + L1`)**: Initial Connected-Component Labeling (`CCL`), 5-run `1:1:3:1:1` scanning (`RUNS`), and Jordan contour topology (`TOPO`) execute on `L3..L1` first (`~3.2 ms`), where macro and blurred finders naturally contract into their optimal `14..90 px` passband, followed by `+-6 px` subpixel edge re-locking on `L0`.
  - **Zero-Copy Strided `L_sensor` ROI Crops**: Whenever a coarse or `L0` hypothesis exhibits sub-Nyquist module pitch (`< 3.0 px/module` on `L0`), `extract_native_sensor_quad_roi` slices the candidate's bounding box directly from the unresized `12.2 MP` `ImageView<'a>` without copying or allocating a full-frame `12.2 MP` luma buffer.

### Pose-Local `<= 256x256` `(Motion × Defocus)` OTF Wiener Deblurring
Instead of computing a costly `2048x2048` full-frame 2D FFT (`~80 ms`) polluted by background clutter, `analyze_and_deblur_pose_roi` (`spectral_cepstrum.rs`) crops only the candidate symbol's Hanning-windowed `<= 256x256` ROI (`< 0.85 ms`) and estimates the joint linear-motion + circular-defocus optical transfer function:

$$H(u, v; \mathbf{v}, R) = \operatorname{sinc}(u v_x + v v_y)\cdot \frac{2 J_1\!\bigl(2\pi R\sqrt{u^2 + v^2}\bigr)}{2\pi R\sqrt{u^2 + v^2}}$$

paired with non-harmonic screen-Moiré notch filtering before regularized Wiener deconvolution.

---

## 3. Pillar II: `AnytimeScheduler` & Strict Monotonic Deadlines

`qristal` contains **zero `fast_mode` branches**. Every candidate pose enters a max-utility `BinaryHeap` (`crates/qristal-vision/src/scheduler.rs`) prioritized by marginal decode probability per microsecond:

$$\operatorname{Priority}(H, r) = \frac{\hat{P}_{\text{decode}}(H \mid \text{evidence}_r)}{\mathbb{E}[\operatorname{Cost}_{\mu s}(r \to r+1)]}$$

### 4-Rung Hypothesis State Machine

| Rung | Typical Cost | Operations Executed | Promotion / Pruning Gate |
| :--- | :---: | :--- | :--- |
| **`Rung 0`** | `~0.18 ms` | Unrefined seed DLT + local single-finder Golay(18,6) (`V7..V40`) + MSE-gated 5-tap LLR + algebraic `BM/Forney/GMD` RS | Decodes clean planar & dense multi-QR cliques immediately; background noise with low structural match is permanently pruned in `< 0.2 ms`. |
| **`Rung 1`** | `~2.2 ms` | Camera-space topological alignment locking + unanchored corner ($P_4$ / `k=2` shoulder) subpixel edge projection + `GrayChaseII` soft RS | Solves perspective tilt, moderate occlusion, and specular glare within realtime `16..42 ms` budgets. |
| **`Rung 2`** | `~4.5 ms` | Unified `V1..V40` multi-alignment `33x33` multigrid mesh + 2D Viterbi timing bridges + closed-form $C^0$ Planar Hinge Homology + pose-local OTF deblur + `OSD-2` | Entered only when `Rung 1` structural correlation confirms a genuine distorted symbol; solves high-density barrel distortion, blur, and sharp folds. |
| **`Rung 3`** | `~9.0 ms` | `65x65` Quadrature Itoh Phase-Locked Surface PDE (`SurfaceFieldSolver`, up to 8 iterations with per-iteration clock check) + `SO(2)` cylindrical calibrator | Unwraps severe 2D paper crumples and steep oblique bottles/cans without allowing any single decoy pose to monopolize the frame budget. |

Lazy auxiliary sensor channels (`Inverted`, `GL(2)` Anisotropic Tilt Stretch, Dual-Tone Q8 Log-Retinex HDR, `12MP` Saliency Tiles, `5dB` Low-Contrast Ring, `2x` Sub-Nyquist, Morphological Dot-Matrix) compete in the exact same utility queue, gated by `BudgetTracker::can_afford_us(estimated_us)`.

---

## 4. Pillar III: Unified `LandmarkCorrespondenceGraph` (`k ∈ {3, 2, 1, 0}` × `V1..V40`)

1. **Single-Finder Local Golay(18,6) Version Locking**: From any single surviving `7x7` finder quad (`TR` or `BL`), `probe_single_finder_golay` samples the adjacent `6x3` version block (`36` points, `< 2 us`) to lock exact `V7..V40` dimensions even when 1 or 2 finders are destroyed.
2. **Full-Rank `k = 2` Shoulder DLT & Alignment Closure**: When one finder is wiped out by specular glare (`k = 2`), using only diagonal centers `(0,0)`, `(3.5,3.5)`, and `(N-3.5, N-3.5)` would fall onto the $u = v$ reducible conic nullspace. `refine_two_finder_pose_in_camera_space` pairs surviving off-diagonal `7`-module finder shoulders `(0,7)/(7,0)` with camera-space Annex E `5x5` concentric alignment rings and quiet-zone edge projection to lock full-baseline geometry (`8/8` on the destroyed-finder sweep).
3. **12-Corner Fitzgibbon Radial Chart & $O(33^2 + K)$ Multigrid Mesh**:
   - Subpixel `12`-corner concentric finder rays estimate radial lens barrel distortion $k_1$ in closed form (`< 15 us`).
   - All camera-space Annex E alignment patterns (`m ∈ [0..46]` up to `V40` `177x177`) and `row 6.5 / col 6.5` 2D Viterbi timing-bridge knots diffuse onto a `33x33` displacement mesh via hierarchical `9x9 -> 17x17 -> 33x33` biharmonic Gauss-Seidel relaxation (`< 0.12 ms`, replacing $O(K^3)$ dense TPS inversion) and warp through a **257-phase normalized Lanczos-3 LUT**.
4. **Zero-Finder (`k = 0`) Bragg Spectral-Lattice Seeding**: When all 3 finders are destroyed, 2D carrier spectral peaks and timing/alignment lattice intersections seed candidate charts directly (`3/4` on the zero-finder sweep).

---

## 5. Pillar IV: Closed-Form $C^0$ Planar Hinge Homology $\circ$ $C^2$ Phase-Locked PDE

When paper is sharply creased along a line $\ell(u, v) = n_u u + n_v v - d = 0$, the pinhole-camera projection of the two half-planes is an exact **Rank-1 Planar Perspective Homology** continuous across $\ell$:

$$\mathbf{x}_{\text{hinge}}(u, v) = \Pi\!\left( H_- \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} + \max\bigl(0,\, n_u u + n_v v - d\bigr)\begin{bmatrix} a_x \\ a_y \\ a_w \end{bmatrix} \right), \quad \Pi(X, Y, W) = \left(\frac{X}{W}, \frac{Y}{W}\right)$$

1. Piecewise-linear slope-discontinuity detection on the `row 6.5` and `col 6.5` Viterbi timing trajectories locates the crease line $\boldsymbol{\ell} = (n_u, n_v, -d)$ in `< 0.02 ms`.
2. Landmarks on the folded half-plane ($n_u u + n_v v - d > 0$) solve the 3-DoF flap vector $\mathbf{a} = (a_x, a_y, a_w)^\top$ via a single $3 \times 3$ linear least-squares system (`< 0.03 ms`).
3. Removing the discontinuous `2..10`-module $C^0$ hinge jump first leaves only smooth `< 0.45`-module $C^2$ residual waves, allowing the `65x65` anisotropic Geman-McClure Itoh phase-locked PDE (`surface_field.rs`, constrained by $\det J > 0.15 \det J_0$ to prevent mesh self-folding) to converge without cycle slips.

---

## 6. Soft-Decision Algebraic Codec (`qristal-codec`)

- **Strict Bounded-Distance Header Verification**:
  - Format Information uses ISO/IEC 18004 §7.9.2 $\text{BCH}(15, 5)$ (`d_min = 7`) enforcing strict bounded-distance uniqueness `2 * err + er <= 6` (`err <= 3`), rejecting near-codeword corruptions with `0.0%` false positives.
  - Version Information (`V7..V40`) uses $\text{Golay}(18, 6)$ (`d_min = 8`).
- **MSE-Gated 5-Tap PSF Dealiasing Module LLRs**: Estimates sub-module optical crosstalk $\alpha$ only when 5-tap Jacobi deconvolution reduces structural template MSE by $\ge 5\%$ while preserving uniform-polarity `3x3` cores against Gibbs ringing, converting continuous intensity and local glare confidence into calibrated log-likelihood ratios.
- **4-Stage $\text{GF}(2^8)$ Reed-Solomon Cascade (`gf_rs.rs`)**:
  1. Algebraic Berlekamp-Massey + Chien + Forney (`t = \lfloor n_{\text{ec}} / 2 \rfloor`),
  2. Generalized Minimum Distance (GMD) progressive reliability erasures (`2e + s <= n_{\text{ec}}`),
  3. Gray-code `Chase-II` bit-flip decoding over the least-reliable symbol positions,
  4. Binary-Image **Order-2 Ordered Statistics Decoding (`OSD-2`)** via 64-bit bit-packed Gaussian elimination to the Most Reliable Basis (MRB).
- **MDL Bayesian Character-Set Automaton (`charset.rs`)**: Decodes all ISO/IEC 18004 Model 2 modes (`Numeric`, `Alphanumeric`, `Byte`, `Kanji` via embedded 11,280-entry JIS X 0208 / CP932 table, `ECI` single-byte tables & UTF-8/UTF-16BE, `Structured Append`, `FNC1`), automatically resolving unlabeled non-ECI UTF-8 vs. Shift_JIS vs. Latin-1 byte streams via Minimum Description Length log-odds while always preserving lossless `raw_bytes`.
