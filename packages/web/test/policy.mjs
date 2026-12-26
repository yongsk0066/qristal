import assert from 'node:assert/strict';
import { QristalWebEngine } from '../src/index.ts';

const expected = process.argv[2];
assert.ok(['analytic', 'adaptive'].includes(expected));
const rail = process.argv[3] === '--rail-observation';
assert.ok(process.argv.length === (rail ? 4 : 3));
const engine = await QristalWebEngine.create(
  rail ? new URL('../../../bench/target/rail-observation.wasm', import.meta.url) : undefined,
);
assert.equal(engine.railObservation, rail);
assert.equal(engine.observationPolicy, expected);
