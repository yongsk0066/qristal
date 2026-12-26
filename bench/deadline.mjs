// Score the original observations first, including late misdecodes and
// false positives. Use the same grader on a separate view for each clock.
// A single late image may contain several symbols or no symbol at all.
export function deadlineReport(observations, grade) {
  const limitMs = 42;
  const views = {
    nativeEngine: ['qristal-native-42ms', 'ms'],
    wasmEngine: ['qristal-wasm-42ms', 'ms'],
    webCall: ['qristal-wasm-42ms', 'callMs'],
  };
  const inputs = {};
  const summary = { limitMs };
  for (const [name, [source, field]] of Object.entries(views)) {
    const rows = observations[source];
    const times = { calls: rows.length, lateCalls: 0, maxMs: 0 };
    inputs[name] = rows.map((row) => {
      const ms = row[field];
      if (!Number.isFinite(ms) || ms < 0) throw new Error(`Missing ${name} timing on ${row.id}`);
      times.maxMs = Math.max(times.maxMs, ms);
      if (ms > limitMs) times.lateCalls++;
      return { id: row.id, ms, symbols: ms <= limitMs ? row.symbols : [] };
    });
    summary[name] = times;
  }
  const { engines } = grade(inputs);
  for (const name of Object.keys(views)) {
    const scores = engines[name];
    if (scores.unreachedItems !== 0 || scores.totalItems !== summary[name].calls) {
      throw new Error(`Incomplete deadline coverage for ${name}`);
    }
    Object.assign(summary[name], {
      matchedOnTime: scores.matchedPositiveInstances,
      totalPositiveInstances: scores.totalPositiveInstances,
      meanMs: scores.throughputMeanMs,
      p95Ms: scores.throughputP95Ms,
    });
  }
  return summary;
}
