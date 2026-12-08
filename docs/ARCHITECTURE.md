# `qristal` Architecture Specification (`v0.3.0`)

`qristal` is built around a single guiding principle: **Zero-Patchwork Architectural Unification**. Rather than maintaining separate fast vs. slow codepaths (`if !fast_mode`), per-dataset patches, or heavyweight external dependencies, `qristal v0.3.0` fuses **multi-scale topological perception, anisotropic differential geometry, and bit-level $\text{GF}(2) / \text{GF}(2^8)$ joint nullspace coding** across four orthogonal pillars.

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
  │  ImageView, SIMD, │         │  BCH/Golay, OSD-2 │  Encoder, GF(2^8) + GF(2) Coupled
  │  Pool, Clock/Budg │         │  & GF(2) Nullspace│  Nullspace RS, JIS/ECI, MDL Charset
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
│  @qristal/web   │  TypeScript/JS ESM (dist/) + Web Worker + Optional WebGPU
└─────────────────┘
```

### Key Systems Invariants
1. **Strict Acyclic Workspace (`0` Third-Party Crates)**: Both the core workspace (`Cargo.lock`) and the standalone benchmark workspace (`bench/Cargo.lock`) contain **zero external Rust crates**, enforced on every CI run.
2. **Bare-Metal `#![no_std]` Portability**: `qristal-trace`, `qristal-hal`, and `qristal-codec` compile with `--no-default-features` on both host and bare-metal `wasm32-unknown-unknown`.
3. **Zero-Cost Diagnostic Telemetry (`TraceSink`)**: `VisionEngine::decode_with_pool_trace_and_abort<P, T>` is monomorphized over `T: TraceSink`. `NullTraceSink` compiles every telemetry hook to **zero machine instructions**, while `RecordingTraceSink` captures pyramid planes, finder cliques, manifold meshes, and Reed-Solomon block syndromes.
4. **Zero-Copy Strided Host Views & Resident Arenas**: Host frames enter via `ImageView<'a>` (`Gray8`, `Rgba8`, `Bgra8`, `Nv12Y` up to `12.2 MP+`). Heavy buffers (`PyramidArena`, `PoseGraphState`, `Warp`, `NonRigidWarp`, `SurfaceFieldSolver`, `CepstrumArena`) live in reusable thread-local arenas keyed by monotonic `generation` IDs.

---

## 2. Pillar I: `SensorPyramid<'a>`, `L1/L2` Decoupling & Flash-Cubical Persistent Homology

### Bottom-Up Dyadic Scale Space (`L_sensor -> L0 -> L1 -> L2 -> L3`)
- High-resolution camera frames (`4032x3024` `12.2 MP`) suffer from macro finder hollowing at `1x` and far-field aliasing if globally downscaled.
- `SensorPyramid<'a>` (`crates/qristal-vision/src/arena_pyramid.rs`) streams row pairs through an `8 KB` L1-cached SIMD buffer (`aarch64-neon`, `wasm32-simd128`, `x86_64-avx2`) to materialize `L0 (<= 2048px)` plus `L1 (1/2x)`, `L2 (1/4x)`, and `L3 (1/8x)` in `< 1.8 ms`, while `extract_native_sensor_quad_roi` slices sub-Nyquist candidate boxes directly from `12.2 MP` `L_sensor`.
- **`L1/L2` Multi-Scale Auxiliary Channel Decoupling (`v0.3.0`)**: Under tight realtime budgets on `> 0.8 MP` frames, auxiliary radiometric/morphological channels (`InvertedFast`, `RetinexAndDualToneHdr`, `MorphDotMatrix`) propose finders on `L1` (`1/4` pixels) and refine subpixel 4-corner quads directly against `L0` grayscale edges via `refine_coarse_finder_on_l0` (`< 2 us/finder`).

### Non-Commutative `L2` Cepstral Blind Pre-Deblur + 256-Bucket Flash-Cubical Persistent Homology (`v0.3.0`)
- Under combined steep perspective foreshortening ($54^\circ..64^\circ$) and camera motion blur (`Axis 25`, `boofcv/blurred`, `bright_spots`), projective rectification and shift-invariant sensor PSF convolution do not commute: $I_{\text{obs}} = (I_{\text{ideal}} \circ H_{\text{proj}}^{-1}) * K_{\text{motion}}$, and local adaptive binarization merges blurred concentric `1:1:3:1:1` rings before any pose exists.
- `SensorChannel::CoarseL2BlindDeblurAndTopo` resolves both in `< 2.3 ms` on `L2` (`<= 512px`):
  1. **`ensure_deblurred_l2`**: Estimates motion/defocus OTF parameters in the `L2` cepstral domain and applies regularized Wiener pre-deconvolution prior to topology extraction.
  2. **`detect_flash_cubical_persistence_on` (`topo_finder.rs`)**: Sweeps all `256` grayscale sublevel sets $X_\tau = \{p : I(p) \le \tau\}$ in $O(N \alpha(N))$ time using a 256-bucket radix histogram and path-halving Union-Find—**zero thresholding parameter**. Two topological invariants prevent spotlight/shadow saddle flooding:
     - **Dark-Ink Moment Freeze**: Second-order moments $(\sum x, \sum y, \sum x^2, \sum y^2)$ accumulate strictly while $\tau \le b_{\text{birth}} + 14$, preventing bright separator/background pixels from bloating the $3 \times 3$ dark core bounding box.
     - **Local-Exposure Elder Rule**: When a deep shadow component ($b_{\text{shadow}} \approx 18$) meets an actively forming spotlight ring ($b_{\text{spot}} \approx 168$, $\tau - b_{\text{spot}} \le 80$) at high luminance $\tau \approx 242$, the locally active ring remains representative so dual-exposure finders are preserved (`7 / 7` on `Axis 25`).

---

## 3. Pillar II: `AnytimeScheduler`, Canonical Deadlines & Cooperative Preemption

`qristal` contains **zero `fast_mode` branches**. Candidate poses and lazy `SensorChannel` expansions share a single max-utility `BinaryHeap` (`scheduler.rs`):

$$\operatorname{Priority}(a) = \frac{\hat{P}_{\text{decode}}(a)}{\mathbb{E}[\operatorname{Cost}_{\mu s}(a)]}$$

- **Canonical Deadline Policy (`BudgetPolicy::from_deadline_ms` in `qristal-hal`)**: Shared across Native Rust, `@qristal/web` Wasm, C99 FFI, CLI, and `qristal-bench`. Passing `deadline_ms = 16` enforces an exact `16,000 us` (60 fps) monotonic ceiling; `42` enforces `42,000 us` (24 fps); `0` selects exhaustive offline recovery (fixing a `v0.2` host bug where `16 ms` was rounded up to `42 ms`).
- **Sub-Millisecond Cooperative Preemption (`AtomicBool`)**: `BudgetTracker::with_abort` checks an optional `&AtomicBool` (`Ordering::Relaxed`) at every scheduler pop and rung checkpoint (`qristal_request_abort`, `QristalWebEngine.requestAbort()`, `qristal_engine_request_abort`), enabling clean cross-thread/worker frame cancellation without `pthread_cancel` or Worker termination.

---

## 4. Pillar III & IV: Differential Surface PDE, Hodge/$H^1$ Holonomy & $C^0$ Hinge Homology

### Closed-Form $C^0$ Planar Hinge Homology (`landmark_mesh.rs`)
Across a sharp crease $\ell(u, v) = n_u u + n_v v - d = 0$, perspective projection of two half-planes is a Rank-1 Planar Perspective Homology solved in closed form (`< 0.05 ms`) from Viterbi timing-line slope kinks before residual surface relaxation.

### Discrete Hodge Curl ($d_1 \omega$) + Global $H^1(\Omega_{\text{act}}; \mathbb{Z})$ Cohomology Holonomy (`surface_field.rs`, `v0.3.0`)
On the $65 \times 65$ quadrature phase lattice, active vertices $V_{\text{act}} = \{v : w(v) \ge w_{\min}\}$ carry wrapped fractional phase measurements $\phi(v) \in [-0.5, 0.5)$ and antisymmetric wrapped 1-cochain differences $\omega(a \to b) = \operatorname{wrap}_{[-0.5, 0.5)}(\phi(b) - \phi(a))$:

1. **Local $2 \times 2$ Plaquette Curl**: $(d_1 \omega)_f = \omega_{00\to 10} + \omega_{10\to 11} - \omega_{01\to 11} - \omega_{00\to 01} \in \mathbb{Z}$ detects point phase vortices inside complete active $2 \times 2$ cells.
2. **Global $H^1(\Omega_{\text{act}}; \mathbb{Z})$ Cycle Holonomy & Disconnected Islands**: Local plaquette curl **cannot** detect a vortex centered inside an unmeasured specular-glare or occlusion hole $H \subset V \setminus V_{\text{act}}$, where $(d_1 \omega)_f = 0$ on every active $2 \times 2$ plaquette yet $\oint_{\partial H} \omega \in \mathbb{Z} \setminus \{0\}$. `compute_hodge_curl_and_holonomy` builds a BFS spanning forest $T \subset G_{\text{act}}$ in $O(|V| + |E|)$ linear time to:
   - Count $b_0(G_{\text{act}}) = \text{active\_island\_count}$ (disconnected phase islands),
   - Evaluate exact integer holonomy $h(C_e) = \operatorname{round}(\Phi_T(u) + \omega(u \to v) - \Phi_T(v)) \in \mathbb{Z}$ across every fundamental cycle $e \in E_{\text{act}} \setminus T$,
   - Count enclosed interior holes via discrete Jordan-dual 8-connected exterior flood-fill of inactive nodes (`interior_hole_count`), decoupling PDE smoothing strictly along curl-free $H^1$ holonomy branch cuts around genuine interior holes without severing hole-free $C^0$ origami creases.

### True Geman-McClure Edge-Stopping + Damped Lexicographic SOR (`surface_field.rs`, `v0.3.0`)
- Upgraded lagged-diffusivity weights from `v0.2` Cauchy $(1 + (g/0.32)^2)^{-1}$ (`O(g^-2)`) to **True Geman-McClure** $(1 + (g/0.46)^2)^{-2}$ (`O(g^-4)`, where $\sigma = 0.46 \approx \sqrt{2}\cdot 0.32$ matches Cauchy's 2nd-order Taylor curvature $1 - (2/\sigma^2)g^2$ on smooth crumple waves while decaying $4\times$ faster across sharp creases, with `min_edge_floor_ratio = 0.032`).
- **Why Damped Lexicographic SOR ($\omega = 1.28$) + 2 Gauss-Seidel Polish Sweeps Replaces Red-Black SOR ($\omega = 1.72$)**: Because `SurfaceFieldSolver` has zero diagonal data weight ($w_u = 0$) on ~60% of homogeneous interior nodes and subsamples the $65 \times 65$ grid onto $33 \times 33$ exclusively at **even coordinates `(2*gx, 2*gy)`** (`100%` Red nodes!), aggressive Red-Black SOR ($\omega = 1.72$) across high weight ratios excites a $(-1)^{x+y}$ checkerboard mode on the Red sub-lattice. Running `14` sweeps of $\omega = 1.28$ lexicographic SOR followed by `2` exact $\omega = 1.0$ Gauss-Seidel sweeps accelerates smooth convergence with zero checkerboard aliasing.

---

## 5. Pillar V: Tobit Glare LLRs & Unified Topological–Algebraic Nullspace Codec (`qristal-codec`)

### Conditional Right-Censored Tobit Log-Survival Glare LLR (`llr_sampler.rs`, `v0.3.0`)
Unconditionally mapping `255` pixels to `LLR = 0` would erase valid white modules on clean `0 / 255` digital bitmaps and bright Lambertian facets. `calibrate_raw_modules_to_llr` models sensor saturation $Y = \min(Y^*, C)$ conditionally using each $7 \times 7$ tile's **68th-percentile diffuse white order statistic** $m_w = \text{vals}[\lfloor 0.68 N \rfloor]$ (the median of the locally white modules in that facet, with a 15-glint breakdown point per $7 \times 7$ tile):
- **Clean Digital White & Lit 3D Facets ($m_w > 250.5$)**: $255$ is the normal white level of that facet ($P(Y^* \ge C \mid \text{white}) \gg P(Y^* \ge C \mid \text{dark})$), preserving `100%` of positive white LLR (`+6.0`).
- **Super-White Specular Glints ($m_w \le 250.5$ and $v > m_w + 2.2, v \ge 249.0$)**: Smoothly right-censors survival weight $w \to 0$ proportional to excess above local diffuse white (`7 / 7` on `Axis 23`).
- **Broad Veiling Glare ($l_{\text{dark}} \ge \max(l_{\min} + 55, 105)$ and $v \ge h_{\text{light}} - 6$)**: Continuously attenuates $w \to 0$ across contrast-washed patches.

### Bit-Level Binary-Image RS Nullspace (`try_rs_binary_nullspace_block`, `v0.3.0`)
Classical byte-level Reed-Solomon treats a byte with `1` glinted bit as `8` unknown bits (failing at $> t$ bytes, or $> 2t$ bytes even with perfect byte erasures). Expanding the $n_{\text{ec}}$ $\text{GF}(2^8)$ parity-check equations over $\text{GF}(2)$ yields $m = 8 n_{\text{ec}}$ binary equations. Partitioning bit indices into reliable bits $K$ and uncertain bits $U$ ($|U| \le \min(m - 32, 120)$, pre-gated in `< 0.2 us`):

$$H_U x_U = s \pmod 2, \quad s = H c_0$$

Packed 128-bit (`[u64; 2]`) Gauss-Jordan elimination solves $x_U$ in **`< 20 us`**, recovering `34` distinct glinted bytes on `V2-M` ($t = 8$, `16` EC bytes = `128` parity bits, leaving `94` bits of parity codimension).

### Coupled Multi-Block `BlockSchurQuotientSolver` & Geometry-Induced Coding Theory (`binary_nullspace.rs`)
Spatial shifts do not form a $\text{GF}(2)$ vector space when overlapping, because composing two $+1$ shifts yields $+2 \neq 0$. Partitioning the QR domain into $R \le 32$ **pairwise-disjoint spatial phase basins** $\{\Omega_r\}_{r=1}^R$ ($\Omega_r \cap \Omega_{r'} = \emptyset$) makes bit-difference indicators $D_r = c_{\text{shift}, r} \oplus c_0$ have disjoint supports, so $\text{GF}(2)$ superposition is **exact**:

$$\begin{bmatrix} E & G \end{bmatrix} \begin{bmatrix} x \\ z \end{bmatrix} = s \pmod 2, \quad E = \operatorname{diag}(E_1, \dots, E_B), \quad G_b = H_b D_b$$

where $z \in \text{GF}(2)^R$ switches slipped spatial basins and $x_b \in \text{GF}(2)^{|U_b|}$ absorbs local seam/glint bit erasures across **all $B \in [1, 81]$ interleaved RS blocks (`V1..V40`) simultaneously**:
- **Zero-Truncation Block-Diagonal Schur Quotient Projection**: Eliminating $E_b$ locally per RS block (`m_b <= 240` rows) in Quotient-First order projects each block onto $\pi_b([G_b \mid s_b]) \in \mathbb{F}_2^{(m_b - r_{e,b}) \times (R + 1)}$ and folds every quotient row into a stack-allocated `256`-byte `[u64; 32]` canonical RREF basis across all `1..=81` blocks (`0` row truncation), preserving the **Parity Information Conservation Identity** $m = r_e + r_g + r_v$ (`ParityBudgetDecomposition`).
- **General Codeword Quotient Identifiability (`k_alias = rank(F N_K)`, Lean 4 Theorems 1B & 7)**: Let $F(z, x) = D z \oplus E x$ map homogeneous kernel vectors $K = \ker([G \;\; E])$ into codeword differences. Even when **zero** RS blocks satisfy the MDS Spatial Witness footprint bound $|\sigma_b(S_b \cup U_b)| \le r_b$, the number of distinct valid RS codewords in the affine solution fiber is **identically** $N_{\text{codeword}} = |F(K)| = 2^{k_{\text{alias}}}$ where $k_{\text{alias}} = \operatorname{rank}(F N_K)$ and $K_{\text{gauge}} = K \cap \ker F$ leaves the output codeword $100\%$ invariant. `BlockSchurQuotientSolver` computes word-packed `rank(F N_K)` across all Type-I (local erasure) and Type-II (spatial quotient) generators, pins gauge columns directly to $0$, enumerates at most $2^{k_{\text{alias, spatial}}} \le 16$ distinct quotient classes, and rejects if $\ge 2$ distinct valid ISO/IEC 18004 payloads survive (`0` silent misdecodes).
- **0-Cochain Physical Topological Geometry Code (`C_T`) & End-to-End Unpinned Fallback (`surface_field.rs`)**: Because $z \in \mathbb{F}_2^R$ is a **0-cochain** (basin potential $\Delta p_j = z_j \delta$), smooth intra-facet continuity across high-weight Geman-McClure edges ($w_{ab} \ge 0.22$) is its 1-cochain coboundary $(d_0 z)(a, b) = z_a \oplus z_b = 0$ (`Rule T2`). Its triangle curl $d_1(d_0 z) = (z_a \oplus z_b) \oplus (z_b \oplus z_c) \oplus (z_c \oplus z_a) \equiv 0$ vanishes tautologically on all 0-cell potentials (`Lean 4 Theorem 8`), so 0-cell triple parity $z_a \oplus z_b \oplus z_c = 0$ is excluded. Heuristic Dirichlet anchor zero-pins (`Rule T1`) and `Rule T2` coboundaries are evaluated in **Tier 1 (`RS + C_T`)** with mandatory end-to-end **Tier-2 unpinned fallback (`RS`)** whenever Tier 1 fails at any stage (including algebraically consistent-but-wrong priors failing downstream anchor or ISO grammar checks).
- **Punctured Geometric Syndrome Distance Lower Bound ($d_G$, Lean 4 Theorem 5)**: Computes $d_{G,\text{lb}} = \sum_{b=1}^B \min(w_b, \max(0, r_b + 1 - u_b - w_b))$ in $O(B)$ `[u64; 4]` popcounts strictly as a **sufficient certification metric** in `RecoveryCertificate` (never as a necessary condition or pre-rejection filter).

### 4-Lane Sparse SIMD128 `Walsh–Quotient` 2D PSF Optical Solver (`try_rs_walsh_quotient_optical_block`)
On low-PPM / defocused symbols (`V1..V12`, `ec_count in 7..=30`), `estimate_module_psf_5x5_and_reflectance` fits an 8-kernel physical `5x5` PSF bank against the three `8x8` finder interior `4x4` cores (`48` modules whose full `5x5` support is $100\%$ known by ISO/IEC 18004). After a 16-step FISTA preconditioner ($\gamma = 1.65 < 2 / \|A^\top A\|_2$), `try_rs_walsh_quotient_optical_block` forms an exact $k = 8$ (`256`-codeword) reliability-ordered RS affine nullspace and evaluates all $2^8$ valid codewords simultaneously modulo the 3D affine illumination subspace $\mathcal{B} = \operatorname{span}\{1, u, v\}$ via one `f32x4` SIMD128 Fast Walsh–Hadamard Transform (`fwht_f32x4_inplace`, Lean 4 Theorem 5B `joint_dual_channel_separation`).

### `VerificationLedger` Scope Boundary & Empirical Clopper-Pearson Co-Certification (`qristal-hal`)
`VerificationLedger` (`Q48` lock-free atomic CAS ledger) enforces the **deterministic algebraic budget invariant** $\sum_{t \in \text{Admitted}} 2^{-r_{v,\text{eff}}(t)} \le \alpha_{\text{target}}$ across all concurrent worker threads, deducting `ADAPTIVE_SELECTION_PENALTY_BITS = 4` bits on adaptively `|LLR|`-sorted blocks while granting untouched holdout RS blocks (`0` selected columns) their full unpenalized parity codimension. Because interpreting $2^{-r_{v,\text{eff}}}$ as a camera-space false-positive probability relies on the uniform quotient-syndrome model over correlated natural images, end-to-end FPR guarantees are **always co-certified empirically** via exact one-sided 95% Clopper-Pearson confidence upper bounds: **`0 / 374` ($\le 0.798\%$)** on Core Arena negatives and **`0 / 10,000` ($\le 0.02995\%$)** on adversarial non-QR and 3-finder BCH(15,5)-valid impostors (`qristal-bench stress-fpr`).

---

## 6. Machine-Checked Formal Verification (`formal/`)

All GICT & GASI algebraic, cohomological, and concurrency invariants are verified on every CI push via `node formal/verify-formal.mjs` (`.github/workflows/ci.yml`):
1. **Lean 4 (`leanprover/lean4:v4.36.0`, [`formal/lean4/GictProofs.lean`](../formal/lean4/GictProofs.lean))**: **16 constructive theorems** (`0 sorryAx`, `0` custom axioms): `mds_spatial_witness_iff`, `codeword_gauge_invariance`, `partial_witness_pins_observable`, `full_witness_kernel_iff`, `topological_joint_kernel_iff`, `topological_erasure_uniqueness`, `affine_fiber_bijection_to_kernel`, `boole_finite_union_card_le`, `punctured_distance_lower_bound`, `punctured_distance_exact_local`, `multiblock_spatial_radius_unique`, `joint_dual_channel_separation`, `multiblock_trial_ledger_safety`, `codeword_quotient_identifiability`, `codeword_image_kernel_equiv`, and `zero_cochain_triangle_coboundary`.
2. **TLA+ (`TLC v1.7.4`, [`formal/tla/`](../formal/tla))**:
   - `GictBlockSchurEquivalence.tla`: Exhaustively checks (`1,024` fast CI / `262,144` full distinct states) that incremental per-block Quotient-First Schur elimination equals monolithic joint parity elimination (`TypeOK`, `ParityConservationLaw`, `SolvabilityEquivalence`, `SpatialFiberEquivalence`).
   - `GictUnifiedKernel.tla`: Model-checks (`309,136` distinct states / `478,496` transitions) concurrent multi-thread `VerificationLedger` safety, `rank(F N_K) == 0` codeword uniqueness under non-zero $K_{\text{gauge}}$, non-rejecting `d_G` certification, and end-to-end Tier-1 $\to$ Tier-2 unpinned recovery even under algebraically consistent-but-wrong topological priors.

---

## 7. Forward Roadmap (`v0.4`): Multi-Frame Super-Resolution & Multi-Hinge Origami Search

1. **Sub-`0.75 px/module` Multi-Frame Registration**: Single-frame sub-Nyquist recovery below `~0.75 px/module` collapses under `> 0.05 px` pose jitter due to $H_{\text{PSF}}$ high-frequency nulling; `v0.4` targets multi-frame temporal burst integration for `< 0.75 px/module` far-field streams.
2. **Optics-Aware QR Mask Selection vs. ISO/IEC 18004 §7.8**: Any of the 8 standard QR mask patterns (`0..7`) is **100% interoperable with every ISO-compliant decoder** (which reads the 3-bit mask index from Format Information). However, ISO/IEC 18004 §7.8 specifies normative encoder penalty rules (`N1..N4`), so `qristal-codec` will retain strict §7.8 (`MaskPolicy::IsoStandard`) as the default encoder policy and expose PSF/spectral-separation mask scoring strictly as an opt-in `MaskPolicy::OpticsAware` mode in `v0.4`.
