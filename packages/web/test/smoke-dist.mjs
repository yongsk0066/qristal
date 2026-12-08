import { QristalWebEngine } from '../dist/index.js';

function assert(condition, message) {
  if (!condition) {
    throw new Error(`Dist smoke assertion failed: ${message}`);
  }
}

const engine = await QristalWebEngine.create();
const payload = 'https://github.com/yongsk0066/qristal — v0.3.0 dist ESM';

const enc = engine.encode(payload, { ecLevel: 'M' });
const pitch = 5;
const quiet = 4;
const side = (enc.size + quiet * 2) * pitch;
const rgba = new Uint8Array(side * side * 4);
rgba.fill(250);
for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255;

for (let r = 0; r < enc.size; r++) {
  for (let c = 0; c < enc.size; c++) {
    if (enc.modules[r * enc.size + c] !== 0) {
      const y0 = (r + quiet) * pitch;
      const x0 = (c + quiet) * pitch;
      for (let dy = 0; dy < pitch; dy++) {
        for (let dx = 0; dx < pitch; dx++) {
          const idx = ((y0 + dy) * side + (x0 + dx)) * 4;
          rgba[idx] = 16;
          rgba[idx + 1] = 16;
          rgba[idx + 2] = 16;
        }
      }
    }
  }
}

// Verify cooperative abort flag resets cleanly before the next frame decode
engine.requestAbort();
const rt16 = engine.decodeRgba(rgba, side, side, {
  deadlineMs: 16,
  maxSymbols: 1,
});
assert(rt16.symbols.length === 1, '16ms realtime dist decode should recover 1 symbol');
assert(rt16.symbols[0].text === payload, '16ms dist payload mismatch');
console.log(
  `@qristal/web dist/index.js smoke OK: V${rt16.symbols[0].version} decoded in ${(rt16.timings.totalUs / 1000).toFixed(2)} ms (16ms budget)`
);
