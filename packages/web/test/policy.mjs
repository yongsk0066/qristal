import assert from 'node:assert/strict';
import { QristalWebEngine } from '../src/index.ts';

const expected = process.argv[2];
assert.ok(['analytic', 'adaptive'].includes(expected));
const engine = await QristalWebEngine.create();
assert.equal(engine.observationPolicy, expected);
