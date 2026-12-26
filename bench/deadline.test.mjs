import assert from 'node:assert/strict';
import { test } from 'node:test';
import { deadlineReport } from './deadline.mjs';

function fixtures() {
  const multi = { id: 'multi', ms: 42, symbols: [{ text: 'x' }, { text: 'y' }] };
  const miss = { id: 'miss', ms: 42.001, symbols: [] };
  return {
    'qristal-native-42ms': [multi, miss],
    'qristal-wasm-42ms': [
      { ...multi, callMs: 42.001 },
      { ...miss, callMs: 44 },
    ],
  };
}

// The Rust grader decides matches. This stub checks the rows it receives.
function inspect(engines) {
  return {
    engines: Object.fromEntries(Object.entries(engines).map(([name, rows]) => [name, {
      totalItems: rows.length,
      unreachedItems: 0,
      totalPositiveInstances: 2,
      matchedPositiveInstances: rows[0].symbols.length,
      throughputMeanMs: (rows[0].ms + rows[1].ms) / 2,
      throughputP95Ms: Math.max(rows[0].ms, rows[1].ms),
    }])),
  };
}

test('charge one late call per image and suppress all its symbols only for the late clock', () => {
  const observations = fixtures();
  const raw = structuredClone(observations);
  const report = deadlineReport(observations, inspect);
  assert.deepEqual(observations, raw);
  assert.equal(report.limitMs, 42);
  assert.equal(report.nativeEngine.lateCalls, 1);
  assert.equal(report.nativeEngine.matchedOnTime, 2);
  assert.deepEqual(report.nativeEngine, report.wasmEngine);
  assert.equal(report.webCall.calls, 2);
  assert.equal(report.webCall.lateCalls, 2);
  assert.equal(report.webCall.matchedOnTime, 0);
  assert.equal(report.webCall.totalPositiveInstances, 2);
  assert.equal(report.webCall.maxMs, 44);
  assert.equal(report.webCall.meanMs, (42.001 + 44) / 2);
});

test('refuse invalid clock samples and incomplete coverage', () => {
  for (const invalid of [undefined, null, NaN, Infinity, -1]) {
    const rows = fixtures();
    rows['qristal-wasm-42ms'][1].callMs = invalid;
    assert.throws(() => deadlineReport(rows, inspect), /Missing webCall timing on miss/);
  }
  for (const counts of [{ unreachedItems: 1 }, { totalItems: 1 }]) {
    assert.throws(() => deadlineReport(fixtures(), (rows) => {
      const result = inspect(rows);
      Object.assign(result.engines.wasmEngine, counts);
      return result;
    }), /Incomplete deadline coverage for wasmEngine/);
  }
});
