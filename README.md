# qristal

**Zero-weight, `#![no_std]` Pure-Rust ISO/IEC 18004 QR Vision & Soft-Decision Algebraic Codec Engine.**

`qristal` unifies geometric-variational computer vision (4-octave dyadic scale-space pyramid, Bragg spectral-cepstral PSF deconvolution, dynamic spatial-hash pose-clique packing, Wald SPRT structural gating, and $33\times 33$ anisotropic Geman-McClure phase-locked surface PDEs) with soft-decision $\text{GF}(2^8)$ Reed-Solomon decoding (`Chase-II` + Binary-Image `OSD-1/2`) and an MDL Bayesian character-set automaton in a single portable Rust workspace.

## Workspace Crates

- **`crates/qristal-trace`** (`#![no_std]`): Zero-cost generic `TraceSink` (`NullTraceSink` compiles away completely; `RecordingTraceSink` captures full decompile snapshots for visualizers).
- **`crates/qristal-hal`** (`#![no_std]` + optional `std`/`parallel`): Hardware Abstraction Layer (`ImageView` zero-copy `Gray8`/`Rgba8`/`Bgra8`/`Nv12Y`, multi-ISA `SimdOps` [`wasm32-simd128`, `aarch64-neon`, `x86_64-avx2`, `scalar`], optional GPU `ComputeBackend`, `ParallelPool`, and sub-millisecond `MonotonicClock` budgeter).
- **`crates/qristal-codec`** (`#![no_std]`): Complete ISO/IEC 18004 Model 2 forward encoder, Soft-ML BCH(15,5)/Golay(18,6) header recovery, soft OSD-2 Reed-Solomon decoder, lossless `raw_bytes` bitstream extractor, embedded JIS X 0208 Kanji/Shift_JIS table, and MDL charset automaton.
- **`crates/qristal-vision`** (`#![no_std]`): 100% pure-Rust Anytime 4-Tier QR detector, non-rigid manifold & surface solver, Analysis-by-Synthesis phase calibrator, and temporal tracker.
- **`crates/qristal-wasm`**: Zero-dependency `wasm32-unknown-unknown` resident arena & binary wire bridge.
- **`crates/qristal-ffi`**: Stable C99 ABI (`cdylib` / `staticlib` + `include/qristal.h`) for Linux, Windows, macOS, and FFI hosts.
- **`crates/qristal-cli`**: Multi-core native CLI scanner, encoder, and benchmark runner.
- **`packages/web`** (`@qristal/web`): Zero-dependency TypeScript ESM SDK with Web Worker pool, `VideoFrame`/`ImageBitmap` ingest, and optional WebGPU compute pre-pass.
