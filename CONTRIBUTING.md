# Contributing to `qristal`

Thank you for your interest in contributing to **`qristal`**! To keep the engine fast, mathematically rigorous, portable across bare-metal `#![no_std]` cores, Native SIMD, C99 FFI, and WebAssembly SIMD128, every change upholds four architectural invariants.

---

## Core Architectural Invariants

1. **Zero External Rust Crates (`0` Third-Party Dependencies)**
   - Do not add external crates to any `Cargo.toml`. All algorithms (SIMD luma/box kernels, FFT/cepstrum, linear algebra, $\text{GF}(2^8)$ Reed-Solomon, JIS/ECI character tables, binary wire serialization, and CLI Netpbm/SVG codecs) are self-contained inside this workspace and audited by CI.
2. **Zero Neural Weights & Zero Patchwork Mode Branches**
   - `qristal` achieves its accuracy through projective/differential geometry, spectral signal processing, and soft-decision algebraic coding (`0 B` external model files).
   - Never introduce `if !fast_mode` feature cutoffs. New recovery operators must integrate into the **4-Rung `AnytimeScheduler`** (`crates/qristal-vision/src/scheduler.rs`) with calibrated microsecond cost estimates (`BudgetTracker::can_afford_us`).
3. **Strict `#![no_std] + alloc` Foundation**
   - `qristal-trace`, `qristal-hal` (with `--no-default-features`), and `qristal-codec` must compile cleanly without `std`.
4. **Zero False-Positive Invariant (`0.0%` FPR)**
   - Algebraic verification (ISO/IEC 18004 §7.9.2 BCH(15,5) `d_min = 7`, Golay(18,6) `d_min = 8`, $\text{GF}(2^8)$ Reed-Solomon syndrome closure, and bitstream structural framing) must never be relaxed in ways that admit false decodes on non-QR or corrupted symbols.

---

## Development Workflow & Local Verification

Requires **Rust 1.82+** (and **Node.js 18+** if modifying `packages/web`).

### 1. Format & Static Analysis
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

### 2. `#![no_std]` Core Check
```bash
cargo check -p qristal-trace -p qristal-hal -p qristal-codec --no-default-features
```

### 3. Full Workspace Release Test Suite
```bash
cargo test --release --workspace
```

### 4. Build Native CLI, C99 FFI, and WebAssembly SIMD128
```bash
cargo build --release -p qristal-cli -p qristal-ffi

rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --profile wasm-release --target wasm32-unknown-unknown -p qristal-wasm
cp target/wasm32-unknown-unknown/wasm-release/qristal_wasm.wasm packages/web/wasm/qristal_wasm.wasm
```

---

## Pull Request Checklist

- [ ] `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings` pass with 0 warnings.
- [ ] `cargo check -p qristal-trace -p qristal-hal -p qristal-codec --no-default-features` succeeds.
- [ ] `cargo test --release --workspace` passes (including synthetic distortion & deadline regression tests).
- [ ] If `qristal-vision`, `qristal-codec`, `qristal-hal`, or `qristal-wasm` changed, `packages/web/wasm/qristal_wasm.wasm` has been rebuilt so `@qristal/web` stays in lockstep.
- [ ] Zero third-party dependencies were added to `Cargo.lock`.

---

## License

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in `qristal` shall be dual-licensed under **MIT OR Apache-2.0**, without any additional terms or conditions.
