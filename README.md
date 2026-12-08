# qristal

[![CI](https://github.com/yongsk0066/qristal/actions/workflows/ci.yml/badge.svg)](https://github.com/yongsk0066/qristal/actions/workflows/ci.yml)
[![Release](https://github.com/yongsk0066/qristal/actions/workflows/release.yml/badge.svg)](https://github.com/yongsk0066/qristal/actions/workflows/release.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust: 1.82+](https://img.shields.io/badge/rust-1.82%2B-orange.svg)](Cargo.toml)
[![Dependencies: 0](https://img.shields.io/badge/dependencies-0%20crates%20%7C%200%20ML%20weights-brightgreen.svg)](Cargo.toml)
[![Targets](https://img.shields.io/badge/targets-NEON%20%7C%20AVX2%20%7C%20Wasm%20SIMD128%20%7C%20C99%20FFI-6e5494.svg)](docs/INTEGRATION.md)

**Zero-dependency, zero-weight Pure-Rust Unified Optical–Topological–Algebraic ISO/IEC 18004 QR Vision & Soft-Decision Codec Engine (`v0.3.0`).**

[**Architecture**](docs/ARCHITECTURE.md) · [**Benchmarks (`1,374` Images + Ablation)**](docs/BENCHMARKS.md) · [**Integration Guide**](docs/INTEGRATION.md) · [**Web SDK (`@qristal/web`)**](packages/web/README.md) · [**Changelog**](CHANGELOG.md) · [**Contributing**](CONTRIBUTING.md)

---

`qristal` is a standalone computer-vision, discrete computational-topology, and algebraic error-correction workspace written in **100% pure Rust (`0` third-party crates, `0 B` neural-network weights)**. It executes the exact same Unified Anytime kernel across **Multi-Core Native (`aarch64-neon` / `x86_64-avx2`)**, **C99 FFI (`cdylib` / `staticlib` + CMake / `pkg-config`)**, **bare-metal `#![no_std] + alloc` codec/HAL cores**, and **WebAssembly (`wasm32-simd128` + `@qristal/web` npm/JSR ESM SDK)**.

## Why `qristal` (`v0.3.0`)?

Existing QR engines force a trade-off between **classical geometric speed** and **heavy neural-network robustness**:

- **Classical scanners** (`ZXing-C++`, `OpenCV`, `rqrr`, `jsQR`) decode clean planar codes in milliseconds, but break down when 1–3 finder patterns are destroyed by glare/tearing, when paper is creased or crumpled on curved bottles, or when scattered single-bit specular glints corrupt $> t$ distinct Reed-Solomon bytes.
- **Machine-learning scanners** (`Apple Vision CoreML/ANE`, `YOLOv8s-seg`, `WeChat CNN+SR`) ship `1–24 MB` of model weights (or lock into proprietary OS frameworks), incur high inference latency or raw detector false-positive boxes, and still delegate decoding to byte-level hard-decision planar samplers.

`qristal v0.3.0` fuses **multi-scale topological perception, anisotropic differential geometry, and bit-level $\text{GF}(2) / \text{GF}(2^8)$ joint nullspace coding** behind a single **4-Rung Anytime Marginal-Utility Scheduler**:

- **#1 Overall Instance Recall (`1,439 / 1,746 = 82.4%`) at `0 / 374 (0.0%)` Empirical FPR**: Evaluated over bit-identical canonical `RGBA8` `SharedArrayBuffer` pixels across `1,374` images (`860` public camera photos up to unresized `12.2 MP` `4032x3024` + `514` optical-limit & adversarial negative scenes) with strict **bipartite 4-corner polygon matching** (`0` duplicate inflation, `0` misdecodes). Surpasses **`ZXing-C++ Full` (`1,420 / 1,746 = 81.3%`, `21 / 374` near-QR FPs)**, **`YOLOv8s-seg + ZXing` (`1,246 / 1,746 = 71.4%`)**, **`Apple Vision CoreML/ANE` (`1,104 / 1,746 = 63.2%`)**, and **`WeChat CNN+SR` (`862 / 1,746 = 49.4%`)**—while `qristal Native 42ms` (`884 / 1,746 = 50.6%`) outperforms `WeChat CNN+SR` offline inside a strict `42 ms` realtime budget.
- **Bit-Level RS Nullspace & Coupled Disjoint Phase Basins (`v0.3.0`)**: Expands Reed-Solomon syndromes into packed 128-bit $\text{GF}(2)$ nullspace equations ($H_U x_U = s$, `< 20 us`) paired with conditional Right-Censored Tobit glare LLRs (`7 / 7` on scattered $> 2t$-byte glints vs. `1 / 7` in `v0.2`) and bounded (`<= 1,024` parity rows across `V1..V40`) coupled multi-block phase-basin switching ($[H D \;\; H E][z; x]^\top = H c_0$, `7 / 7` on `Axis 24`), governed by adaptive multi-trial Boole union-bound FPR certificates.
- **Exact Monotonic Budgets (`16 ms` · `42 ms` · Offline) & Cooperative Preemption**: Zero `fast_mode` branches. Canonical `BudgetPolicy::from_deadline_ms` enforces exact `16,000 us` (60 fps) and `42,000 us` (24 fps) ceilings across Rust, Wasm, C99 FFI, and CLI, with sub-millisecond `AtomicBool` cooperative cancellation (`requestAbort()` / `qristal_engine_request_abort`).

---

## Architecture at a Glance

```mermaid
flowchart TD
    IN["Host Frame: Zero-Copy Strided ImageView&lt;'a&gt; (Gray8 | Rgba8 | Bgra8 | Nv12Y, up to 12.2 MP)"]
    BUD["BudgetTracker + Atomic Abort (Exact Monotonic Gate: 16ms | 42ms | Exhaustive Offline)"]

    subgraph P1["Pillar I: SensorPyramid &amp; Topological Channel Bank (arena_pyramid.rs / topo_finder.rs)"]
        DYAD["Streaming SIMD 2x2 Dyadic Cascade: L_sensor (12.2MP) → L0 (≤2048px) → L1 → L2 → L3"]
        CHAN["Lazy L1/L2 Decoupled Channels: Inverted | GL(2) Tilt | Q8 Retinex HDR | L2 Blind Deblur + 256-Bucket Cubical PH"]
        OTF["Pose-Local ≤256x256 (Motion sinc × Defocus J1) OTF Wiener + Moiré Notch (&lt;0.9 ms)"]
        DYAD --> CHAN
        DYAD --> OTF
    end

    subgraph P2["Pillar II: AnytimeScheduler (scheduler.rs / engine.rs)"]
        PQ["Max-Utility Priority Queue: Utility = P_hit(posterior) / E[cost_us(next_rung)]"]
    end

    subgraph P34["Pillars III &amp; IV: 4-Rung Geometric–Topological–Algebraic Cascade"]
        R0["Rung 0 (~0.18 ms): Seed DLT + Local Golay(18,6) + Right-Censored Tobit LLR + BM/GMD/GF(2)-Nullspace RS"]
        R1["Rung 1 (~1.8 ms): Outer-Edge Projection + Disjoint Phase-Basin Coupled RS + Multi-Alignments + GrayChase-II"]
        R2["Rung 2 (~3.8 ms): V1..V40 Multigrid Mesh + C0 Planar Hinge Homology + Local OTF Deblur + OSD-2"]
        R3["Rung 3 (~7.5 ms): 65x65 Hodge/H1-Holonomy True Geman-McClure Damped-SOR Surface PDE + SO(2) Cylinder"]
        R0 --> R1 --> R2 --> R3
    end

    OUT["BCH(15,5) / Golay(18,6) + Union-Bound RecoveryCertificate + MDL Charset + Polygon-IoU Registry"]

    IN --> DYAD
    BUD --> PQ
    DYAD -->|"Coarse-First L3..L1 + L0 Pose Cliques (k ∈ 3..0)"| PQ
    CHAN --> PQ
    PQ <--> R0 & R1 & R2 & R3
    R2 <--> OTF
    R2 <-->|"Direct Strided Sub-Nyquist ROI"| IN
    R0 & R1 & R2 & R3 --> OUT
```

> Full mathematical derivations, complexity bounds (`V1..V40`), and Union-Bound FPR proofs are documented in [**`docs/ARCHITECTURE.md`**](docs/ARCHITECTURE.md).

---

## Workspace Crates, Packages & Standalone Benchmark Suite

| Crate / Package | Environment | Responsibility |
| :--- | :---: | :--- |
| [`crates/qristal-trace`](crates/qristal-trace) | `#![no_std]` | Zero-cost generic `TraceSink` (`NullTraceSink` compiles to `0` instructions; `RecordingTraceSink` captures full multi-stage telemetry). |
| [`crates/qristal-hal`](crates/qristal-hal) | `#![no_std]` + optional `std` | Zero-copy strided `ImageView`, multi-ISA SIMD kernels (`aarch64-neon`, `wasm32-simd128`, `x86_64-avx2`, scalar), `NativeWorkStealingPool`, canonical `BudgetPolicy::from_deadline_ms`, and `AtomicBool`-preemptable `BudgetTracker`. |
| [`crates/qristal-codec`](crates/qristal-codec) | `#![no_std]` | Full ISO/IEC 18004 Model 2 encoder (`V1..V40`, §7.8 8-mask optimizer), strict BCH/Golay decoders, `GF(2^8)` `BM/GMD/Chase-II/OSD-2` + packed-128 `GF(2)` Binary Nullspace & Coupled Disjoint-Basin solvers (`binary_nullspace.rs`), JIS X 0208 & ECI tables, and MDL charset automaton. |
| [`crates/qristal-vision`](crates/qristal-vision) | Pure-Rust `std` | `SensorPyramid`, `AnytimeScheduler`, `PoseGraphState`, 256-bucket Flash-Cubical Persistent Homology, Right-Censored Tobit LLR sampler, $C^0$ Hinge Homology, 257-phase Lanczos-3 warper, and Hodge/$H^1$-Holonomy True Geman-McClure `SurfaceFieldSolver`. |
| [`crates/qristal-wasm`](crates/qristal-wasm) | `wasm32-unknown-unknown` | Zero-dependency resident linear-memory arena, cooperative `qristal_request_abort`, and `QRS1` binary wire bridge. |
| [`crates/qristal-ffi`](crates/qristal-ffi) | C99 `cdylib` / `staticlib` | Stable C ABI ([`include/qristal.h`](crates/qristal-ffi/include/qristal.h)) + relocatable `qristal.pc.in` & `qristalConfig.cmake`. |
| [`crates/qristal-cli`](crates/qristal-cli) | Native `std` CLI | Multi-core scanner (`qristal scan`), QR generator (`qristal encode` to PGM/SVG/terminal), `QRB1` batch runner, and `cargo-binstall` support. |
| [`packages/web`](packages/web) (`@qristal/web`) | TypeScript / ESM (`dist/`) | Zero-dependency Web/Node.js SDK (npm & JSR) shipping prebuilt `dist/*.js` + `dist/*.d.ts`, `requestAbort()`, and optional WebGPU pre-pass. |
| [`bench/`](bench) (`qristal-sim`, `qristal-bench`) | Standalone (`0` external crates) | Cryptographically pinned `1,374`-image `SharedArrayBuffer` `RGBA8` arena (`run-arena.mjs`), `QRB2` streaming daemon, bipartite polygon-IoU & `UNREACHED` completeness grader, Clopper-Pearson bounds, and 28-scene 4-axis + factorized PDE ablation suite. |

---

## Verified Benchmark Summary (`v0.3.0`, `1,374` Images / `1,746` Positive Instances)

Evaluated over **bit-identical EXIF-normalized `RGBA8` `SharedArrayBuffer` pixels** pinned by [`bench/datasets.lock.json`](bench/datasets.lock.json) (`SHA-256: 7b845620...`) and [`bench/baselines/v0.3.0-benchmark.json`](bench/baselines/v0.3.0-benchmark.json), with **maximum-weight bipartite 4-corner polygon matching** on BoofCV V2 multi-QR scenes (`0` duplicate emission inflation) and `UNREACHED` completeness grading. See [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md) for the complete protocol, confidence intervals, and 4-axis ablation breakdown.

| Engine (Paradigm & Weights) | Total Instances (`1,746`) | Suite A Exact (`281`) | BoofCV V2 Polygon-Matched (`1,153`) | Suite C Within-Theory (`298`) | Strict Non-QR FPR (`353`, 95% UB) | All-Negative FPR (`374`, 95% UB) | `P50` / Isolated `P50` (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qristal v0.3 Native` (ARM64 NEON, `0 B`)** | **`1,439 / 1,746 (82.4%)`** | **`273 / 281 (97.2%)`** | **`906 / 1,153 (78.6%)`** | **`257 / 298 (86.2%)`** | **`0 / 353` (`≤ 0.845%`)** | **`0 / 374` (`≤ 0.798%`)** | `36.3` / `35.2` |
| **`qristal v0.3 Web` (`@qristal/web` Wasm SIMD128, `0 B`)** | **`1,430 / 1,746 (81.9%)`** | **`270 / 281 (96.1%)`** | **`902 / 1,153 (78.2%)`** | **`255 / 298 (85.6%)`** | **`0 / 353` (`≤ 0.845%`)** | **`0 / 374` (`≤ 0.798%`)** | `48.5` / — |
| **`ZXing-C++ v3.2.1 (`Full`)`** *(Native C++20, `0 B`)* | `1,420 / 1,746 (81.3%)` | `263 / 281 (93.6%)` | `942 / 1,153 (81.7%)`* | `214 / 298 (71.8%)` | `0 / 353` (`≤ 0.845%`) | `21 / 374` (`5.6%`) | `1.1` / — |
| **`YOLOv8s-seg + ZXing`** *(`24.0 MB` PyTorch ML)* | `1,246 / 1,746 (71.4%)` | `253 / 281 (90.0%)` | `770 / 1,153 (66.8%)`* | `222 / 298 (74.5%)` | `0 / 353` (`≤ 0.845%`) | `18 / 374` (`4.8%`) | `88.0` / — |
| **`Apple Vision`** *(macOS CoreML / ANE ML)* | `1,104 / 1,746 (63.2%)` | `267 / 281 (95.0%)` | `642 / 1,153 (55.7%)`* | `193 / 298 (64.8%)` | `0 / 353` (`≤ 0.845%`) | `0 / 374` (`≤ 0.798%`) | `18.5` / — |
| **`qristal v0.3 Native` (`42ms` Realtime on `12.2MP`)** | **`884 / 1,746 (50.6%)`** | `244 / 281 (86.8%)` | `444 / 1,153 (38.5%)` | `194 / 298 (65.1%)` | **`0 / 353` (`≤ 0.845%`)** | **`0 / 374` (`≤ 0.798%`)** | **`35.8` / `35.3`** |
| **`Tencent WeChat QRCode`** *(`1.04 MB` CNN+SR, Offline)* | `862 / 1,746 (49.4%)` | `224 / 281 (79.7%)` | `482 / 1,153 (41.8%)`* | `155 / 298 (52.0%)` | `0 / 353` (`≤ 0.845%`) | `0 / 374` (`≤ 0.798%`) | `17.1` / — |
| **`qristal v0.3 Web` (`42ms` Realtime on `12.2MP`)** | `853 / 1,746 (48.9%)` | `239 / 281 (85.1%)` | `421 / 1,153 (36.5%)` | `191 / 298 (64.1%)` | **`0 / 353` (`≤ 0.845%`)** | **`0 / 374` (`≤ 0.798%`)** | **`40.5` / —** |

*\*Note: All 4 `qristal v0.3.0` profiles emit 4-corner symbol polygons and are graded on BoofCV V2 by strict maximum-weight bipartite polygon IoU/centroid assignment (`0` duplicate/extra emissions, `0` misdecodes across all `1,374` images); cached third-party competitors without saved polygons are graded by deduplicated payload count. `ZXing-C++` and `YOLOv8+ZXing` emit `21` and `18` detections on the `21` MicroQR/rMQR/Model-1 QR-adjacent negatives (`allFPR`), whereas `qristal` strictly accepts ISO/IEC 18004 Model 2 (`0 / 374`).*

### `v0.2.0` → `v0.3.0` Theoretical Ablation Breakthrough (`Axes 22..25`, `28` Deterministic Scenes)

| Ablation Axis (`7` Levels Each) | `v0.2.0` Offline | **`v0.3.0` Offline** | `v0.2.0` `42ms` | **`v0.3.0` `42ms`** |
| :--- | :---: | :---: | :---: | :---: |
| **`Axis 22`: Multi-Crease 3D Origami + Lambertian** | `2 / 7` | `0..2 / 7` (see [PDE Ablation](docs/BENCHMARKS.md#5-theoretical-ablation-suite-axes-2225--factorized-pde-analysis)) | `0 / 7` | `0 / 7` |
| **`Axis 23`: Scattered `10..34`-Byte Specular Glints (`V2-M`, `t = 8`)** | `1 / 7` | **`7 / 7 (100%)`** | `0 / 7` | **`5 / 7 (71.4%)`** |
| **`Axis 24`: Disjoint Phase-Basin `±1`-Module Cycle Slip (`V5-M`)** | `5 / 7` | **`7 / 7 (100%)`** | `0 / 7` | **`2 / 7 (28.6%)`** |
| **`Axis 25`: Non-Commutative Steep Tilt (`54°..64°`) + Motion Blur** | `5 / 7` | **`7 / 7 (100%)`** | `5 / 7` | **`5 / 7 (71.4%)`** |
| **Total (`28` Scenes, `0` Misdecodes)** | `13 / 28 (46.4%)` | **`21 / 28 (75.0%)`** *(mean `247.8 ms` vs `432.9 ms`)* | `5 / 28 (17.9%)` | **`12 / 28 (42.9%)`** |

---

## Install, Build & Verify

Requires **Rust 1.82+** (zero external system libraries required).

```bash
# Install prebuilt CLI binary via cargo-binstall (or cargo install qristal-cli)
cargo binstall qristal-cli

# 1. Run all 52 unit & integration tests across core workspace and standalone benchmark grader
cargo test --release --workspace
cargo test --manifest-path bench/Cargo.toml --release

# 2. Verify host & bare-metal wasm32 #![no_std] core compilation
cargo check -p qristal-trace -p qristal-hal -p qristal-codec --no-default-features
cargo build --target wasm32-unknown-unknown -p qristal-trace -p qristal-hal -p qristal-codec --no-default-features

# 3. Build native CLI (`target/release/qristal`) and C99 FFI (`libqristal_ffi.{dylib,so,dll,a}`)
cargo build --release -p qristal-cli -p qristal-ffi

# 4. Build WebAssembly SIMD128 binary & @qristal/web dist/*.js + dist/*.d.ts
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --profile wasm-release --target wasm32-unknown-unknown -p qristal-wasm
cp target/wasm32-unknown-unknown/wasm-release/qristal_wasm.wasm packages/web/wasm/qristal_wasm.wasm
npm --prefix packages/web run build
npm --prefix packages/web test
```

---

## Quick Start

### 1. Rust (`qristal-vision` & `qristal-codec`)

```rust
use qristal_codec::{encode_str, EcLevel, EncodeOptions};
use qristal_hal::{BudgetPolicy, ImageView, PixelFormat, StdClock};
use qristal_vision::{DecodeConfig, VisionEngine};

let qr = encode_str("https://github.com/yongsk0066/qristal", EncodeOptions::new(EcLevel::M)).unwrap();

let mut engine = VisionEngine::new();
let view = ImageView::with_stride(&gray_pixels, width, height, width, PixelFormat::Gray8).unwrap();
let cfg = DecodeConfig {
    budget: BudgetPolicy::from_deadline_ms(16, 8), // 16ms (60fps), 42ms (24fps), or 0 (offline)
    max_symbols: 8,
    allow_landmark_fast_path: true,
};
let result = engine.decode(view, &cfg, &StdClock::new());
for sym in &result.symbols {
    println!("V{}-{:?}: {}", sym.payload.version.0, sym.payload.ec_level, sym.payload.text);
}
```

### 2. Web & Node.js (`@qristal/web`)

```ts
import { QristalWebEngine } from '@qristal/web';

const engine = await QristalWebEngine.create();

const out = engine.decodeRgba(imageData.data, imageData.width, imageData.height, {
  deadlineMs: 16,   // 16 = exact 60 fps, 42 = 24 fps, 0 = exhaustive offline
  maxSymbols: 1,
});

for (const sym of out.symbols) {
  console.log(sym.text, sym.corners);
}
```

### 3. Native CLI (`qristal`) & C99 FFI (`include/qristal.h`)

```bash
qristal encode "Hello, qristal v0.3!" --ec Q --out qr.svg
qristal scan frame.ppm --deadline-ms 16 --max-symbols 16 --json
```

```c
#include "qristal.h"

QristalEngine* eng = qristal_engine_create();
/* Optional cross-thread cancellation: qristal_engine_request_abort(eng); */
QristalDecodeResult* res = qristal_decode_image(
    eng, rgba_ptr, width, height, width * 4,
    QRISTAL_PIXEL_RGBA8, /*deadline_ms=*/16, /*max_symbols=*/4
);
qristal_decode_result_free(res);
qristal_engine_destroy(eng);
```

---

## License

Dual-licensed under either of:

- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.
