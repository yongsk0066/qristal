# `qristal` Benchmark Methodology, Objectivity Guarantees & Full Results (`v0.3.0`)

This document specifies the cryptographically pinned evaluation protocol and verified empirical results of **`qristal v0.3.0`** against classical and machine-learning QR engines across **1,374 images** (`1,746` ground-truth QR symbol instances + `374` negative images) and the **28-scene Theoretical Ablation Suite (`Axes 22..25`)**, reproducible via [`bench/run-arena.mjs`](../bench/run-arena.mjs) and committed in [`bench/baselines/v0.3.0-benchmark.json`](../bench/baselines/v0.3.0-benchmark.json).

---

## 1. Corpus Composition & Cryptographic Pinning (`1,374` Images)

All upstream dataset commits, metadata digests, and the 860-file external corpus SHA-256 merkle root (`7b845620cafd9a04f3fc879424a848217fece569e006fe7d95e563c52a2de8fd`) are locked in [`bench/datasets.lock.json`](../bench/datasets.lock.json) alongside [`bench/synthetic-514.lock.json`](../bench/synthetic-514.lock.json). Any file mutation or missing sample triggers an immediate `DATASET_DRIFT` or `UNREACHED` failure.

| Suite | Source Corpus (Pinned Commit / Digest) | Images | Ground-Truth Instances / Negatives & Grading Rule |
| :--- | :--- | :---: | :--- |
| **`external-labeled` (Suite A)** | `ZXing-C++` (`86c0670f`) + `OpenCV` (`96c6dd1a`) + `BoofCV decoding` + `rqrr` (`a62fda57`) | **`399`** | • **`242` positive images (`281` QR instances)**, graded by **exact normalized payload multiset match** (`0` misdecodes permitted)<br>• **`157` real-world negatives** (`136` strict non-QR / Aztec / DataMatrix / MaxiCode / PDF417 / corrupted-ECC + `21` MicroQR / rMQR / Model-1 QR-adjacent variants) |
| **`boofcv-camera` (Suite B)** | Peter Abeles `BoofCV V2` (`detection` subset, `metadata.jsonl` `557f1b4d...`, unresized camera JPEGs up to `4032x3024` `12.2 MP`) | **`461`** | • **`1,153` labeled 4-corner QR polygon instances** across 14 physical categories (`blurred`, `bright_spots`, `brightness`, `close`, `curved`, `damaged`, `glare`, `lots`, `monitor`, `nominal`, `noncompliant`, `pathological`, `rotations`, `shadows`)<br>• Graded via **maximum-weight bipartite 4-corner polygon matching** (`IoU >= 0.18` or centroid-in-quad) |
| **`synthetic-*` (Suite C)** | Deterministic 3D ray-traced optical camera simulator ([`bench/synthetic-514.lock.json`](../bench/synthetic-514.lock.json)) | **`514`** | • **`297` positive images (`312` QR instances**: `298` within theoretical capacity + `14` beyond hard capacity), graded by **exact payload match**<br>• **`217` strict adversarial negatives** (`80` beyond-RS corrupted QRs + `137` 3D-warped non-QR grids & finder decoys) |
| **Total** | **5 Pinned Sources** | **`1,374`** | **`1,000` positive images (`1,746` QR instances) + `374` negative images (`353` strict non-QR + `21` QR-adjacent)** |

---

## 2. Objective Architecture & Statistical Rigor (`bench/`)

1. **Bit-Identical Canonical `RGBA8` Input Parity**: Every image is decoded **once** with EXIF orientation applied (`sharp().rotate().ensureAlpha().raw()`) into a `SharedArrayBuffer` (`RGBA8`), and EXIF-rotated ground-truth polygons are transformed identically via `transformExifPolygons`. Both `@qristal/web` (`wasm32-simd128`) and `qristal` Native (`ImageView::rgba8` over `QRB2` binary pipes) evaluate the **exact same `RGBA8` bytes**, eliminating JPEG decoder drift between libjpeg-turbo and browser/Rust decoders.
2. **Scenario-Derived Observation Completeness (`UNREACHED` Invariant)**: Required observations are derived strictly from the `1,374`-item manifest (`qristal-bench/src/lib.rs`). Any missing output row is classified as `UNREACHED`, kept in all denominators, and fails `check_ratchet`—deleting or skipping hard frames can never improve a score.
3. **Bipartite 4-Corner Polygon Matching (`match_polygons_bipartite`)**: On multi-QR camera photos (`boofcv-camera`), duplicate overlapping emissions are collapsed first (`IoU >= 0.55`) and matched 1-to-1 against ground-truth 4-corner polygons by maximum-weight bipartite assignment (`duplicateOrExtraEmissions` tracked separately), preventing double-emission of an easy QR from masking a missed QR.
4. **Throughput vs. Isolated Single-Core Latency**: In addition to 8-worker batch throughput (`throughputP50Ms` / `P95Ms`), `qristal-bench stream-rgba` measures isolated single-core (`SequentialPool`) `N = 3` median latency (`isolatedMedianP50Ms` / `P95Ms`) on every 32nd stratified frame (`43` frames across all suites).
5. **Wall-Clock Execution Scope**: `bench/run-arena.mjs` completes in **`191.6 s`** (`~3.2 min`) on an 8-worker Apple Silicon host. This wall-clock duration covers **cryptographic SHA-256 merkle verification of 860 external files + EXIF `RGBA8` decoding of 1,374 images (including `461` unresized `12.2 MP` `48.8 MB/frame` photos) + full 4-profile `qristal` evaluation (`Native Offline`, `Native 42ms`, `Wasm Offline`, `Wasm 42ms`) + `N = 3` isolated single-core latency sampling + the 28-scene 4-way PDE ablation suite**. Third-party competitor rows (`ZXing-C++`, `Apple Vision`, `YOLOv8s-seg`, `WeChat`, `rqrr`, `OpenCV`, `jsQR`) are graded from pinned stage result caches rather than re-running PyTorch/CoreML inference on every commit.
6. **Empirical Clopper-Pearson 95% FPR Confidence Bounds**: Zero observed false positives on a finite corpus does not imply $p_{\text{FP}} = 0$. `qristal-bench` reports exact one-sided 95% Clopper-Pearson upper bounds ($1 - 0.05^{1/N}$): **`0 / 353` → $\le 0.845\%$** on strict non-QR negatives and **`0 / 374` → $\le 0.798\%$** across all negatives.

---

## 3. Master Instance-Level Leaderboard (`1,374` Images / `1,746` Positive Instances)

| Engine (Paradigm & Weights) | Total Matched (`1,746`) | Suite A Exact (`281`) | BoofCV V2 Instances (`1,153`) | Suite C Within-Theory (`298`) | Suite C Beyond-Theory (`14`) | Strict Non-QR FPR (`353`, 95% UB) | All-Neg FPR (`374`, 95% UB) | Dup / Misdecode | `P50` / `P95` (ms) [Iso `P50`] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qristal v0.3 Native` (Offline, `0 B`)** | **`1,439 (82.42%)`** | **`273 (97.15%)`** | **`906 (78.58%)`** *(poly)* | **`257 (86.24%)`** | **`3 (21.4%)`** | **`0` (`≤ 0.845%`)** | **`0` (`≤ 0.798%`)** | **`0` / `0`** | `36.3` / `793.3` [`35.2`] |
| **`qristal v0.3 Web` (Wasm SIMD128, `0 B`)** | **`1,430 (81.90%)`** | **`270 (96.09%)`** | **`902 (78.23%)`** *(poly)* | **`255 (85.57%)`** | **`3 (21.4%)`** | **`0` (`≤ 0.845%`)** | **`0` (`≤ 0.798%`)** | **`0` / `0`** | `48.5` / `1000.7` [—] |
| **ZXing-C++ v3.2.1 (`Full`)** *(C++20, `0 B`)* | `1,420 (81.33%)` | `263 (93.59%)` | `942 (81.70%)` *(text)* | `214 (71.81%)` | `1 (7.1%)` | `0` (`≤ 0.845%`) | `21` (`5.61%`) | `1` / `1` | `1.1` / `34.9` [—] |
| **YOLOv8s-seg + ZXing** *(`24.0 MB` ML)* | `1,246 (71.36%)` | `253 (90.04%)` | `770 (66.78%)` *(text)* | `222 (74.50%)` | `1 (7.1%)` | `0` (`≤ 0.845%`) | `18` (`4.81%`) | `1` / `1` | `88.0` / `130.1` [—] |
| **Apple Vision** *(CoreML / ANE ML)* | `1,104 (63.23%)` | `267 (95.02%)` | `642 (55.68%)` *(text)* | `193 (64.77%)` | `2 (14.3%)` | `0` (`≤ 0.845%`) | `0` (`≤ 0.798%`) | `2` / `2` | `18.5` / `52.9` [—] |
| **`qristal v0.3 Native` (`42ms` Realtime)** | **`884 (50.63%)`** | `244 (86.83%)` | `444 (38.51%)` *(poly)* | `194 (65.10%)` | `2 (14.3%)` | **`0` (`≤ 0.845%`)** | **`0` (`≤ 0.798%`)** | **`0` / `0`** | **`35.8` / `63.7` [`35.3`]** |
| **Tencent WeChat QRCode** *(`1.04 MB` CNN+SR)* | `862 (49.37%)` | `224 (79.72%)` | `482 (41.80%)` *(text)* | `155 (52.01%)` | `1 (7.1%)` | `0` (`≤ 0.845%`) | `0` (`≤ 0.798%`) | `7` / `0` | `17.1` / `172.9` [—] |
| **`qristal v0.3 Web` (`42ms` Realtime)** | `853 (48.85%)` | `239 (85.05%)` | `421 (36.51%)` *(poly)* | `191 (64.09%)` | `2 (14.3%)` | **`0` (`≤ 0.845%`)** | **`0` (`≤ 0.798%`)** | **`0` / `0`** | **`40.5` / `66.5` [—]** |

---

## 4. Per-Category Instance Breakdown (`qristal v0.3.0 Native`, Polygon-Matched)

### Suite A (`external-labeled`, `281` Exact-Payload Instances)

| Category | `qristal v0.3 Native (Offline)` | `qristal v0.3 Native (42ms)` |
| :--- | :---: | :---: |
| **`boofcv/decoding-vcards-urls`** | **`26 / 26 (100.0%)`** | **`26 / 26 (100.0%)`** |
| **`opencv/camera-pose-orientations`** | **`30 / 30 (100.0%)`** | **`30 / 30 (100.0%)`** |
| **`opencv/close-lens-perspective`** | **`5 / 5 (100.0%)`** | **`5 / 5 (100.0%)`** |
| **`opencv/curved-bottles-cylinders`** | **`8 / 8 (100.0%)`** | `2 / 8 (25.0%)` |
| **`opencv/encode-modes`** | **`14 / 14 (100.0%)`** | **`14 / 14 (100.0%)`** |
| **`opencv/monitor-real-moire`** | **`5 / 5 (100.0%)`** | **`5 / 5 (100.0%)`** |
| **`opencv/multiple-camera-qr`** | **`35 / 37 (94.6%)`** | `33 / 37 (89.2%)` |
| **`rqrr/camera-multi-and-mirrored`** | **`15 / 15 (100.0%)`** | `14 / 15 (93.3%)` |
| **`zxing/qrcode-1-conformance-v40`** | **`23 / 23 (100.0%)`** | `22 / 23 (95.7%)` |
| **`zxing/qrcode-2-field-issues`** | **`37 / 42 (88.1%)`** | `30 / 42 (71.4%)` |
| **`zxing/qrcode-3-camera-shadow-tilt`** | **`52 / 52 (100.0%)`** | `45 / 52 (86.5%)` |
| **`zxing/qrcode-4-camera-wrinkled`** | **`23 / 24 (95.8%)`** | `18 / 24 (75.0%)` |

### Suite B (`boofcv-camera`, `1,153` Bipartite Polygon-Matched Instances Across `461` Photos)

| BoofCV V2 Category | Ground-Truth Instances | `qristal v0.3 Native (Offline)` | `qristal v0.3 Native (42ms)` |
| :--- | :---: | :---: | :---: |
| **`close`** *(Macro lens distortion)* | `40` | **`40 / 40 (100.0%)`** | `38 / 40 (95.0%)` |
| **`monitor`** *(Screen Moiré)* | `17` | **`17 / 17 (100.0%)`** | **`17 / 17 (100.0%)`** |
| **`pathological`** *(Artistic / finder decoys)* | `23` | **`23 / 23 (100.0%)`** | `22 / 23 (95.7%)` |
| **`shadows`** *(Hard cast shadows)* | `20` | **`20 / 20 (100.0%)`** | `16 / 20 (80.0%)` |
| **`rotations`** *(3D orientations)* | `133` | **`131 / 133 (98.5%)`** | `128 / 133 (96.2%)` |
| **`nominal`** *(Standard handheld)* | `78` | **`72 / 78 (92.3%)`** | `63 / 78 (80.8%)` |
| **`noncompliant`** *(Off-spec quiet zone / ratio)* | `26` | **`23 / 26 (88.5%)`** | `11 / 26 (42.3%)` |
| **`curved`** *(Bottles & cans)* | `59` | **`52 / 59 (88.1%)`** | `29 / 59 (49.2%)` |
| **`brightness`** *(Extreme exposure)* | `85` | **`72 / 85 (84.7%)`** | `42 / 85 (49.4%)` |
| **`bright_spots`** *(Localized spotlights)* | `97` | **`75 / 97 (77.3%)`** | `5 / 97 (5.2%)` |
| **`glare`** *(Specular reflection)* | `53` | **`40 / 53 (75.5%)`** | `25 / 53 (47.2%)` |
| **`damaged`** *(Torn & occluded)* | `40` | **`29 / 40 (72.5%)`** | `21 / 40 (52.5%)` |
| **`lots`** *(12.2 MP 60-QR dense walls)* | `420` | **`276 / 420 (65.7%)`** | `0 / 420` *(offline batch wall)* |
| **`blurred`** *(Defocus & motion blur)* | `62` | **`36 / 62 (58.1%)`** | `27 / 62 (43.5%)` |

---

## 5. Theoretical Ablation Suite (`Axes 22..25`) & Factorized PDE Analysis

Reproduce directly via `./bench/target/release/qristal-bench ablation`:

| Profile | Total (`28` Scenes) | `Axis 22` Multi-Crease Origami | `Axis 23` Scattered Glints (`10..34` B) | `Axis 24` Disjoint Phase Slip | `Axis 25` Steep Tilt + Motion Blur | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qristal v0.2.0` Offline | `13 / 28 (46.4%)` | `2 / 7` | `1 / 7` | `5 / 7` | `5 / 7` | `432.92 ms` |
| **`qristal v0.3.0` Offline** | **`21 / 28 (75.0%)`** | `0 / 7`* | **`7 / 7 (100%)`** | **`7 / 7 (100%)`** | **`7 / 7 (100%)`** | **`247.82 ms`** |
| `qristal v0.2.0` `42ms` Realtime | `5 / 28 (17.9%)` | `0 / 7` | `0 / 7` | `0 / 7` | `5 / 7` | `37.14 ms` |
| **`qristal v0.3.0` `42ms` Realtime** | **`12 / 28 (42.9%)`** | `0 / 7` | **`5 / 7 (71.4%)`** | **`2 / 7 (28.6%)`** | **`5 / 7 (71.4%)`** | **`35.14 ms`** |
| **`qristal v0.3.0` `16ms` Realtime** | **`5 / 28 (17.9%)`** | `0 / 7` | `0 / 7` | `0 / 7` | **`5 / 7 (71.4%)`** | **`16.21 ms`** |

### Factorized 4-Way PDE Regularizer Ablation & Honest Upstream Capture-Basin Finding
`qristal-bench ablation` separately evaluates four `PdeRegularizerConfig` variants inside `SurfaceFieldSolver`:
- `(A)` `v0.2` Cauchy `(1 + (g/0.32)^2)^-1` + `floor = 0.08` + Gauss-Seidel (`omega = 1.0`)
- `(B)` True Geman-McClure `(1 + (g/0.46)^2)^-2` + `floor = 0.08` + Gauss-Seidel (`omega = 1.0`)
- `(C)` True Geman-McClure + `floor = 0.032` + Gauss-Seidel (`omega = 1.0`)
- `(D)` `v0.3` Unified True Geman-McClure + `floor = 0.032` + Damped Lexicographic SOR (`omega = 1.28` + `2` GS polish sweeps)

**Empirical Finding**:
1. When `SensorHighResAndSaliency` is prioritized ahead of `L1`-decoupled radiometric/topological rescue under the `650 ms` single-symbol ceiling, all four PDE variants `(A..D)` decode the same `2 / 7` mild two-crease scenes (`L1: 24°/18°`, `L2: 30°/22°`) while trading off `-2` scenes on `Axes 24..25`; prioritizing `L1/L2` radiometric & Flash-Cubical topological channels maximizes total recall (`21 / 28`, `1,439 / 1,746` on the full arena) at `185 ms` lower mean latency.
2. More importantly, factorizing `(A..D)` proves that `Axis 22 L3..L7` (`36°..52°` intersecting 2- and 3-crease 3D origami folds) is **not** bottlenecked by the inner `65x65` PDE penalty tail: across 3–4 non-coplanar facets, 3-finder homography shifts the unanchored `BR` corner by **`4..9` modules** in camera space—exceeding `SurfaceFieldSolver`'s `±3.85`-module local Itoh capture basin before PDE relaxation begins. Multi-hinge camera-space piecewise-homography tree search is therefore identified as the dedicated `v0.4` geometric frontier.
