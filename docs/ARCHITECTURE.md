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

### Coupled Multi-Block Disjoint Phase-Basin Solver & `V40-H` Complexity Bound (`v0.3.0`)
Spatial shifts do not form a $\text{GF}(2)$ vector space when overlapping, because composing two $+1$ shifts yields $+2 \neq 0$. Partitioning the QR domain into $R$ **pairwise-disjoint spatial phase basins** $\{\Omega_r\}_{r=1}^R$ ($\Omega_r \cap \Omega_{r'} = \emptyset$) makes bit-difference indicators $d_r = c_{\text{shift}, r} \oplus c_0$ have disjoint supports, so $\text{GF}(2)$ superposition is **exact**:

$$\begin{bmatrix} H D & H E \end{bmatrix} \begin{bmatrix} z \\ x \end{bmatrix} = H c_0 \pmod 2$$

where $z \in \text{GF}(2)^R$ switches slipped spatial basins and $x \in \text{GF}(2)^E$ absorbs 1-module seam boundary erasures across **interleaved RS blocks simultaneously**.
- **Bounded Worst-Case Complexity Across `V1..V40` (`81` Blocks on `V40-H`)**: Coupling all `81` blocks of `V40-H` (`30` EC bytes/block) would build `19,440` rows. Because ISO/IEC 18004 §8.6 interleaves every RS block uniformly across the 2D matrix, `decode_coupled_disjoint_basins` caps coupled parity rows to **`MAX_COUPLED_PARITY_ROWS = 1,024`** ($B_{\text{active}} = \lfloor 1024 / (8 n_{\text{ec}}) \rfloor$ blocks, solving $z$ in **`< 0.18 ms`** with $> 900$ bits of codimension on `V40-H`), applies $z$ to all `81` blocks, and verifies every remaining block via Berlekamp-Massey + full ISO bitstream parsing.

### Adaptive Multi-Trial Boole Union-Bound FPR Accounting (`RecoveryCertificate`)
Codimension $\Delta = m - \operatorname{rank}(M)$ bounds the uniform random-syndrome pass probability of a **single fixed linear system** by $2^{-\Delta}$; it does **not** prove "0% FPR" under adaptive multi-hypothesis image search. `qristal v0.3.0` enforces explicit multi-trial Boole union-bound accounting:

$$P_{\text{FP, frame}} \le \sum_{i=1}^{N_{\text{trials}}} 2^{-\Delta_i} \le N_{\text{trials}} \cdot 2^{-\Delta_{\min}}$$

requiring $\Delta_{\text{block}} \ge 32$ (`MIN_BLOCK_CODIMENSION_BITS`), $\Delta_{\text{coupled}} \ge 40$ (`MIN_COUPLED_CODIMENSION_BITS`), $\log_2 P_{\text{FP, frame}} \le -24$ after union-bound trial budget, strict BCH(15,5) bounded-distance format uniqueness ($d_{\min} = 7$), valid ISO/IEC 18004 segment framing, **and** `RecoveryCertificate::optical_anchor_agreement >= 0.76` against confident ($|\text{LLR}| \ge 2.0$) unslipped optical modules. Empirically, all 4 `qristal v0.3.0` profiles record **`0 / 353` strict non-QR false positives** (exact 95% Clopper-Pearson upper bound $\le 0.845\%$) and **`0 / 374` all-negative false positives** ($\le 0.798\%$).

---

## 6. Forward Roadmap (`v0.4`): Multi-Frame Super-Resolution & Optics-Aware Masking

1. **Sub-`0.75 px/module` Multi-Frame Registration**: Single-frame sub-Nyquist recovery below `~0.75 px/module` collapses under `> 0.05 px` pose jitter due to $H_{\text{PSF}}$ high-frequency nulling; `v0.4` targets multi-frame temporal burst integration for `< 0.75 px/module` far-field streams.
2. **Optics-Aware QR Mask Selection vs. ISO/IEC 18004 §7.8**: Any of the 8 standard QR mask patterns (`0..7`) is **100% interoperable with every ISO-compliant decoder** (which reads the 3-bit mask index from Format Information). However, ISO/IEC 18004 §7.8 specifies normative encoder penalty rules (`N1..N4`), so `qristal-codec` will retain strict §7.8 (`MaskPolicy::IsoStandard`) as the default encoder policy and expose PSF/spectral-separation mask scoring strictly as an opt-in `MaskPolicy::OpticsAware` mode in `v0.4`.
