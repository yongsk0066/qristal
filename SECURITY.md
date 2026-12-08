# Security Policy

## Security Model & Supply-Chain Posture

`qristal` processes untrusted camera frames and arbitrary QR byte payloads, so security and determinism are first-class design constraints:

- **Zero Supply-Chain Dependencies**: All 7 Rust crates and `@qristal/web` have **zero third-party runtime dependencies**, eliminating transitive supply-chain attack surface.
- **Bounded Memory & Monotonic Deadlines**:
  - `SensorPyramid` caps internal `L0` working buffers (`MAX_L0_DIMENSION = 2048`) while reading higher-resolution sensor ROIs (`12.2 MP+`) via bounds-checked strided `ImageView` slices.
  - `BudgetTracker::can_afford_us` enforces deterministic microsecond and evaluation caps against adversarial fractal/checkerboard inputs (preventing CPU denial-of-service in real-time camera or server pipelines).
- **Minimal, Audited `unsafe` Surface**:
  - `qristal-trace` and `qristal-codec` contain zero `unsafe` blocks.
  - `unsafe` is restricted to architecture-gated SIMD intrinsics (`aarch64-neon`, `wasm32-simd128`, `x86_64-avx2` in `qristal-hal`), resident arena slice views, and the C99 FFI boundary (`qristal-ffi`), where every pointer and buffer stride/length is validated prior to dereference.

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected memory-safety bugs, FFI boundary vulnerabilities, or denial-of-service vectors.

Instead, report vulnerabilities privately via **[GitHub Private Vulnerability Reporting](https://github.com/yongsk0066/qristal/security/advisories/new)**. Include:
1. Affected crate/target (`qristal-vision`, `qristal-codec`, `qristal-ffi`, `qristal-wasm`, or `@qristal/web`),
2. Target architecture & compiler version (`rustc --version`),
3. Minimal reproduction input (e.g., dimensions, `DecodeConfig`, or minimized input bytes).

We aim to acknowledge reports within **48 hours** and publish a fix and advisory promptly once verified.
