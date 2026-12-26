import { parentPort, workerData } from 'node:worker_threads';
import { pathToFileURL } from 'node:url';
import { QristalWebEngine } from '../../packages/web/src/index.ts';

if (!parentPort) {
  throw new Error('wasm-worker.mjs must be spawned via node:worker_threads');
}

const engine = await QristalWebEngine.create(workerData?.file ? pathToFileURL(workerData.file) : undefined);
const policy = engine.railObservation ? `${engine.observationPolicy}+rail` : engine.observationPolicy;
if ((policy && workerData?.expected && policy !== workerData.expected) || (!policy && workerData?.expected && workerData.expected !== 'analytic')) {
  throw new Error('Arena Wasm and native policies differ. Check --wasm-file, --adaptive-lattice and --rail-observation.');
}

// Warm up V8 + Wasm SIMD128 Liftoff/TurboFan tiers once per worker
{
  const warm = new Uint8Array(128 * 128 * 4);
  warm.fill(240);
  engine.decodeRgba(warm, 128, 128, { deadlineMs: 42, maxSymbols: 1 });
  engine.decodeRgba(warm, 128, 128, { deadlineMs: 0, maxSymbols: 1 });
}

parentPort.postMessage({ type: 'ready', policy });

parentPort.on('message', (msg) => {
  if (msg.type === 'shutdown') {
    process.exit(0);
  }
  if (msg.type === 'decode') {
    const { jobId, id, sab, width, height, maxSymbols } = msg;
    const rgba = new Uint8Array(sab);

    const off = engine.decodeRgba(rgba, width, height, {
      deadlineMs: 0,
      maxSymbols,
    });
    // Start immediately before staging. Keep the existing engine-only
    // measurement separate from copying input and parsing the wire.
    const start = performance.now();
    const rt42 = engine.decodeRgba(rgba, width, height, {
      deadlineMs: 42,
      maxSymbols,
    });

    const callMs = performance.now() - start;
    parentPort.postMessage({
      type: 'result',
      jobId,
      id,
      offline: {
        ms: Math.round((off.timings.totalUs / 1000) * 1000) / 1000,
        evaluations: off.hypothesisEvaluations,
        symbols: off.symbols.map((s) => ({
          text: s.text,
          channel: s.channel,
          corners: s.corners.map((p) => [p.x, p.y]),
        })),
      },
      rt42: {
        callMs,
        ms: Math.round((rt42.timings.totalUs / 1000) * 1000) / 1000,
        evaluations: rt42.hypothesisEvaluations,
        symbols: rt42.symbols.map((s) => ({
          text: s.text,
          channel: s.channel,
          corners: s.corners.map((p) => [p.x, p.y]),
        })),
      },
    });
  }
});
