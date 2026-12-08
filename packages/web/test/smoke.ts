import { QristalWebEngine } from '../src/index.ts';

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) {
    throw new Error(`Assertion failed: ${message}`);
  }
}

async function main(): Promise<void> {
  const engine = await QristalWebEngine.create();
  const payload = 'https://github.com/yongsk0066/qristal — 結晶 QR v0.2.0';

  const enc = engine.encode(payload, { ecLevel: 'Q' });
  assert(enc.size >= 21, 'encoded QR matrix size must be >= 21');
  assert(enc.modules.length === enc.size * enc.size, 'module buffer length mismatch');

  const pitch = 6;
  const quiet = 4;
  const side = (enc.size + quiet * 2) * pitch;
  const rgba = new Uint8Array(side * side * 4);
  rgba.fill(248);
  for (let i = 3; i < rgba.length; i += 4) {
    rgba[i] = 255;
  }

  for (let r = 0; r < enc.size; r++) {
    for (let c = 0; c < enc.size; c++) {
      if (enc.modules[r * enc.size + c] !== 0) {
        const y0 = (r + quiet) * pitch;
        const x0 = (c + quiet) * pitch;
        for (let dy = 0; dy < pitch; dy++) {
          for (let dx = 0; dx < pitch; dx++) {
            const idx = ((y0 + dy) * side + (x0 + dx)) * 4;
            rgba[idx] = 18;
            rgba[idx + 1] = 18;
            rgba[idx + 2] = 18;
          }
        }
      }
    }
  }

  const realtime = engine.decodeRgba(rgba, side, side, {
    deadlineMs: 42,
    maxSymbols: 1,
    withTrace: false,
  });
  assert(realtime.symbols.length === 1, 'realtime decode should recover 1 symbol');
  assert(realtime.symbols[0].text === payload, 'realtime payload mismatch');
  assert(realtime.symbols[0].ecLevel === 'Q', 'realtime EC level mismatch');

  const traced = engine.decodeRgba(rgba, side, side, {
    deadlineMs: 0,
    maxSymbols: 1,
    withTrace: true,
  });
  assert(traced.symbols.length === 1, 'traced decode should recover 1 symbol');
  assert(traced.symbols[0].text === payload, 'traced payload mismatch');
  assert(traced.trace !== null, 'withTrace=true must populate trace snapshot');

  console.log(
    `@qristal/web Wasm SIMD128 smoke OK: V${realtime.symbols[0].version} decoded in ${(realtime.timings.totalUs / 1000).toFixed(2)} ms`
  );
}

await main();
