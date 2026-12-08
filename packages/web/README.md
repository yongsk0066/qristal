# `@qristal/web`

Zero-dependency TypeScript/JavaScript ESM & WebAssembly SIMD128 SDK for **[`qristal`](../../README.md)** (`v0.3.0`) — the pure-Rust Unified Optical–Topological–Algebraic ISO/IEC 18004 QR Vision & Codec Engine.

## Features

- **Zero Runtime Dependencies, Zero Neural Weights**: Self-contained WebAssembly SIMD128 module (`wasm/qristal_wasm.wasm`, `~417 KB` packed npm tarball including JS, `.d.ts` declarations, and Wasm) with resident linear-memory frame arenas.
- **Prebuilt ESM + TypeScript Declarations (`dist/`)**: Ships standard `dist/index.js` + `dist/index.d.ts` (`@qristal/web` and `@qristal/web/webgpu`) compatible out-of-the-box with Vite, Next.js, Webpack, Rollup, Node.js 18+, and JSR.
- **Single Wasm Boundary Call & Cooperative Abort**: `decodeRgba` and `decodeGray` execute the full 4-Rung Anytime vision + bit-level `GF(2)` / `GF(2^8)` Reed-Solomon nullspace pipeline inside one Wasm invocation (`QRS1` wire format), while `requestAbort()` cooperatively preempts in-flight frames at sub-millisecond rung boundaries.
- **Exact Monotonic Realtime & Offline Budgets**: Pass `deadlineMs: 16` (exact 60 fps ceiling), `deadlineMs: 42` (24 fps camera), or `deadlineMs: 0` (exhaustive offline recovery on unresized `12.2 MP` photos).
- **Optional WebGPU Compute Pre-Pass**: Exported via `@qristal/web/webgpu` (`QristalWebGpuPreprocessor`) for GPU-accelerated BT.709 Q16 luma extraction on 4K/12MP video streams.

---

## Usage

### Decode, Cooperative Preemption & Encode

```ts
import { QristalWebEngine } from '@qristal/web';

const engine = await QristalWebEngine.create();

// 1. Encode UTF-8 text or raw bytes into an ISO/IEC 18004 Model 2 matrix
const encoded = engine.encode('https://github.com/yongsk0066/qristal', {
  ecLevel: 'Q',     // 'L' | 'M' | 'Q' | 'H'
  version: 0,       // 0 = automatic minimal version (1..40)
  mask: -1,         // -1 = automatic 8-mask ISO §7.8 penalty optimizer (0..7)
  emitUtf8Eci: false,
});
console.log(`Encoded V${encoded.version} (${encoded.size}x${encoded.size})`);

// 2. Decode an RGBA8 buffer (e.g., Canvas ImageData or VideoFrame)
const result = engine.decodeRgba(imageData.data, imageData.width, imageData.height, {
  deadlineMs: 16,   // 16 = exact 60 fps, 42 = 24 fps, 0 = exhaustive offline
  maxSymbols: 4,    // 1 = primary fast-path, up to 128 for multi-QR scenes
  withTrace: false, // true = capture full stage diagnostic telemetry
});

for (const sym of result.symbols) {
  console.log({
    text: sym.text,
    rawBytes: sym.rawBytes,
    version: sym.version,
    ecLevel: sym.ecLevel,
    corners: sym.corners,
    channel: sym.channel,
  });
}
```

### Custom Wasm Asset URL (Vite / Next.js / CDN)

```ts
import { QristalWebEngine } from '@qristal/web';
import wasmUrl from '@qristal/web/wasm?url';

const engine = await QristalWebEngine.create(wasmUrl);
```

---

## API Summary

### `QristalWebEngine`
- `static create(wasmSource?: URL | string | BufferSource): Promise<QristalWebEngine>`
- `decodeRgba(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number, options?: QristalDecodeOptions): QristalDecodeWireOutput`
- `decodeGray(gray: Uint8Array, width: number, height: number, options?: QristalDecodeOptions): QristalDecodeWireOutput`
- `requestAbort(): void` — Cooperatively preempts an active decode at the next sub-millisecond rung checkpoint (resets automatically at the start of the next decode call).
- `encode(input: string | Uint8Array, options?: QristalEncodeOptions): QristalEncodeWireOutput`
- `getSharedQristalEngine(wasmSource?: URL | string | BufferSource): Promise<QristalWebEngine>`

## License

Dual-licensed under **MIT OR Apache-2.0**.
