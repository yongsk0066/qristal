# `@qristal/web`

Zero-dependency TypeScript ESM & WebAssembly SIMD128 SDK for **[`qristal`](../../README.md)** — the pure-Rust Unified Anytime ISO/IEC 18004 QR Vision & Soft-Decision Algebraic Codec Engine.

## Features

- **Zero Runtime Dependencies, Zero Neural Weights**: Self-contained WebAssembly SIMD128 module (`wasm/qristal_wasm.wasm`, `~348 KB` gzipped) with resident linear-memory frame arenas.
- **Single Wasm Boundary Call**: `decodeRgba` and `decodeGray` execute the full 4-Rung Anytime vision + soft-decision `GF(2^8)` Reed-Solomon pipeline inside one Wasm invocation and serialize results over a compact binary wire (`QRS1`).
- **Anytime Realtime & Offline Profiles**: Pass `deadlineMs: 16` (60 fps), `deadlineMs: 42` (24 fps camera), or `deadlineMs: 0` (exhaustive offline recovery on unresized `12.2 MP` photos).
- **Optional WebGPU Compute Pre-Pass**: Exported via `@qristal/web/webgpu` (`QristalWebGpuPreprocessor`) for GPU-accelerated BT.601 luma extraction on high-resolution video streams.
- **Universal ESM Loader**: Instantiates out-of-the-box in modern browsers (`fetch` + `import.meta.url`), Web Workers, and Node.js 18+ (`file:` fast-path), or from a custom `URL` / `ArrayBuffer`.

---

## Usage

### Decode & Encode

```ts
import { QristalWebEngine } from '@qristal/web';

const engine = await QristalWebEngine.create();

// 1. Encode UTF-8 text or raw bytes into an ISO/IEC 18004 Model 2 matrix
const encoded = engine.encode('https://github.com/yongsk0066/qristal', {
  ecLevel: 'Q',     // 'L' | 'M' | 'Q' | 'H'
  version: 0,       // 0 = automatic minimal version (1..40)
  mask: -1,         // -1 = automatic 8-mask penalty optimizer (0..7)
  emitUtf8Eci: false,
});
console.log(`Encoded V${encoded.version} (${encoded.size}x${encoded.size})`);

// 2. Decode an RGBA8 buffer (e.g., Canvas ImageData or VideoFrame)
const result = engine.decodeRgba(imageData.data, imageData.width, imageData.height, {
  deadlineMs: 42,   // 0 = exhaustive offline, 42 = 24 fps realtime budget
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
- `encode(input: string | Uint8Array, options?: QristalEncodeOptions): QristalEncodeWireOutput`
- `getSharedQristalEngine(wasmSource?: URL | string | BufferSource): Promise<QristalWebEngine>`

## License

Dual-licensed under **MIT OR Apache-2.0**.
