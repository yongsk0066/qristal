# @qristal/web

The 0.6.0 Web SDK runs the five-stage QR engine in a SIMD128 WebAssembly module. The ESM package includes TypeScript declarations and a default Analytic binary. No runtime npm dependencies are required. Use a SIMD-capable browser or Node.js 18 or later. The source tests use Node.js 24.

Download `qristal-v0.6.0-web.tgz` from the [GitHub release](https://github.com/yongsk0066/qristal/releases/tag/v0.6.0), check the corresponding entry in `SHA256SUMS.txt` and run `npm install ./qristal-v0.6.0-web.tgz`. Use the separate `qristal-v0.6.0-web-adaptive.wasm` asset with a custom loader to opt into the fitted policy.

## Round trip

This example generates a synthetic Gray8 frame with a four-module quiet zone. It works in an ESM consumer of the built package.

```js
import { QristalWebEngine } from '@qristal/web';

const engine = await QristalWebEngine.create();
const qr = engine.encode('qristal', { ecLevel: 'Q' });
const pitch = 8;
const side = (qr.size + 8) * pitch;
const frame = new Uint8Array(side * side).fill(255);
for (let y = 0; y < qr.size; ++y) {
  for (let x = 0; x < qr.size; ++x) {
    if (!qr.modules[y * qr.size + x]) continue;
    for (let j = 0; j < pitch; ++j) {
      const i = ((y + 4) * pitch + j) * side + (x + 4) * pitch;
      frame.fill(0, i, i + pitch);
    }
  }
}
const result = engine.decodeGray(frame, side, side, {
  deadlineMs: 0, maxSymbols: 1, withTrace: true
});
console.log(engine.observationPolicy, result.searchStatus, result.symbols[0]?.text);
```

`create` also accepts a URL, a string resolved relative to the SDK module or a `BufferSource`. With the npm package and a bundler supporting URL imports, pass the URL from `@qristal/web/wasm?url`. The JSR package exposes the main module and `./webgpu`. It loads the bundled Wasm by default. `getSharedQristalEngine()` reuses one instance. Create independent instances for unrelated streams.

## Reading a camera frame

Use `decodeRgba(imageData.data, imageData.width, imageData.height, options)` for packed RGBA8. `decodeGray` expects one byte per pixel with no row padding. `encode` accepts a string or `Uint8Array`. An optional `QristalWebGpuPreprocessor` is exported by `@qristal/web/webgpu` for luma conversion.

- `deadlineMs` defaults to 0, a bounded offline search. Use 16 or 42 to request a cooperative camera budget. The call is synchronous and may overrun. Run camera decoding in a worker to keep the UI responsive. `requestAbort()` sets a cooperative flag that the next decode clears. A callback on the same event loop cannot interrupt the active call.
- With the bundled module, a positive deadline charges input preparation and the pixel copy once. `result.timings.totalUs` covers the core only. Use `performance.now()` around the call to include the copy and parsing of results. The wrapper falls back to the original decode-only clock if a custom module lacks `qristal_decode_staged`. Applications calling `qristal_decode` directly retain that original behavior.
- `maxSymbols` defaults to 1. `result.searchStatus` is `complete`, `budgetLimited`, `deadlineReached` or `cancelled`. Check `symbols` independently. A normal return can include an early success.
- `withTrace` defaults to false. Inspect `result.trace?.sampling` and `transposed` for the winning sampler. The optional `moduleCenters` data pairs unrotated x/y pixels with `softLlr` in decoder order. A missing center array has length zero. Direct sampling can skip the rectified image. A non-null `chart` reports ranks, shifts and retained and verified join counts.
- The [Web reader](src/wire.ts) accepts QRS1 revisions 0 and 1. Native QRT2 recovery records require the Android or native API. Preserve raw bytes when text conversion might change payload semantics.

## Build from the repository

Use Node.js 24 and a Rust toolchain with the Wasm target. Run from the repository root. The TypeScript build uses `npx` with a pinned compiler.

```sh
rustup target add wasm32-unknown-unknown
npm --prefix packages/web run build:wasm
npm --prefix packages/web run build
node packages/web/test/policy.mjs analytic
npm --prefix packages/web test
```

`npm --prefix packages/web run build:wasm -- --adaptive` overwrites the same Wasm file with the Adaptive build. Verify it with `node packages/web/test/policy.mjs adaptive`. Rebuild without the flag before packaging the default module. `engine.observationPolicy` reports the actual module policy and is undefined for older modules without that export.

## License

MIT OR Apache-2.0
