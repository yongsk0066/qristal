#!/usr/bin/env node
/**
 * Qristal Formal Verification Runner (`formal/verify-formal.mjs`):
 *   1. Compiles the independent proof files with Lean 4 and asserts:
 *      - Exit code 0,
 *      - Zero `sorry` / `sorryAx` anywhere in source or `#print axioms` output,
 *      - Zero `Classical.choice` or custom user axioms (constructive `[propext, Quot.sound]` only).
 *   2. Fetches/caches SHA-256-pinned `tla2tools.jar` (v1.7.4) and runs exhaustive TLC model checking
 *      on the declared finite models. The unmutated models require zero invariant or
 *      temporal liveness violations.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const FORMAL_DIR = dirname(fileURLToPath(import.meta.url));
const TOOLCHAIN_FILE = join(FORMAL_DIR, 'lean4', 'lean-toolchain');
const TLA_DIR = join(FORMAL_DIR, 'tla');
const CACHE_DIR = join(FORMAL_DIR, '.cache');
const TLA_JAR = process.env.TLA2TOOLS_JAR
  ? resolve(process.env.TLA2TOOLS_JAR)
  : join(CACHE_DIR, 'tla2tools-v1.7.4.jar');
const TLA_SHA256 = '936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88';
const TLA_URL = 'https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar';

const fullMode = process.argv.includes('--full');
const skipLean = process.argv.includes('--skip-lean');
const skipTla = process.argv.includes('--skip-tla');

// Audit the actual declarations instead of accepting a line-count threshold.
// This project keeps a single public namespace in each standalone proof file.
// Any new declaration syntax has to be recognized before it can be audited.
function verifyLean4() {
  const toolchain = readFileSync(TOOLCHAIN_FILE, 'utf8').trim();
  for (const [filename, namespace, minimum] of [
    ['GictProofs.lean', 'Qristal.GICT', 51],
    ['Recovery.lean', 'Qristal.Recovery', 76],
    ['GraphFace.lean', 'Qristal.GraphFace', 21],
    ['ObservationOrder.lean', 'Qristal.ObservationOrder', 9],
    ['Spatial.lean', 'Qristal.Spatial', 7],
  ]) {
    const src = readFileSync(join(FORMAL_DIR, 'lean4', filename), 'utf8');
    const body = src.replace(/\/-[\s\S]*?-\//g, '').replace(/--.*$/gm, '');
    if (/\b(sorry|admit|sorryAx|axiom|native_decide|implemented_by)\b/.test(body)) {
      throw new Error('Unchecked declaration or proof in ' + filename);
    }
    const names = new Set();
    let theorems = 0;
    for (const line of body.split('\n')) {
      const m = line.match(/^(?:@\[[^\]]+\]\s*)?(theorem|lemma|def|abbrev|structure|inductive)\s+(\S+)/);
      if (!m) {
        if (/^\s*(?:.+\s)?(?:theorem|lemma)\s+/.test(line)) {
          throw new Error('Unsupported theorem declaration ' + line);
        }
        continue;
      }
      if (m[1] === 'theorem' || m[1] === 'lemma') theorems++;
      names.add(namespace + '.' + m[2]);
    }
    if (theorems < minimum) throw new Error('Missing proofs in ' + filename);
    // Feed the same printed word table as Rust to the kernel. Reject
    // all tokens other than decimal numerals before constructing terms.
    let replay = '';
    if (filename === 'Recovery.lean') {
      const entries = readFileSync(join(FORMAL_DIR, '..', 'crates', 'qristal-codec', 'tests',
        'format_words.txt'), 'utf8').trim().split(/\s+/);
      if (entries.length !== 32 || entries.some(x => !/^[0-9]{1,5}$/.test(x))) {
        throw new Error('Invalid BCH replay table');
      }
      replay = 'example : Qristal.Recovery.printedWords = [' + entries.join(',') +
        '] := by decide +kernel\n';
    }
    const input = src.replace(/^#print axioms .*$/gm, '') + '\n' +
      Array.from(names, name => '#print axioms ' + name).join('\n') + '\n' + replay;
    const options = { input, encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'] };
    let out;
    try {
      out = execFileSync('elan', ['run', toolchain, 'lean', '--stdin'], options);
    } catch (err) {
      if (err.code === 'ENOENT') {
        out = execFileSync('lean', ['--stdin'], options);
      } else {
        throw new Error('Lean 4 failed in ' + filename + '\n' + (err.stdout || '') + (err.stderr || ''));
      }
    }
    const checked = names.size;
    for (const line of out.split('\n').map(l => l.trim()).filter(Boolean)) {
      const m = line.match(/^'(.+)' (?:does not depend on any axioms|depends on axioms: \[(.*)\])$/);
      if (!m || !names.delete(m[1])) throw new Error('Unexpected or duplicate Lean result ' + line);
      for (const ax of (m[2] || '').split(',').map(s => s.trim()).filter(Boolean)) {
        if (ax !== 'propext' && ax !== 'Quot.sound') {
          throw new Error('Unexpected axiom ' + ax + ' in ' + line);
        }
      }
    }
    if (names.size) throw new Error('Missing Lean audit ' + [...names].join(', '));
    console.log('[formal/lean4] PASS ' + filename + ' (' + theorems + ' theorems, ' +
      checked + ' declarations, constructive axiom audit, ' + toolchain + ')');
  }
}

// Independent exhaustive reference. Cargo's finite_replay integration
// test consumes the checked artifact even on machines with no Lean.
function verifyReplay() {
  const toolchain = readFileSync(TOOLCHAIN_FILE, 'utf8').trim();
  const source = join(FORMAL_DIR, 'lean4', 'FiniteReplay.lean');
  const table = join(FORMAL_DIR, '..', 'crates', 'qristal-codec', 'tests', 'finite_replay.txt');
  const options = { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] };
  let output;
  try {
    output = execFileSync('elan', ['run', toolchain, 'lean', '--run', source], options);
  } catch (err) {
    if (err.code !== 'ENOENT') throw err;
    output = execFileSync('lean', ['--run', source], options);
  }
  if (output.replaceAll('\r\n', '\n') !== readFileSync(table, 'utf8').replaceAll('\r\n', '\n')) {
    throw new Error('Lean enumeration disagrees with the Rust test vectors');
  }
  console.log('[formal/reference] PASS 96 shortened RS cases and 96 affine two-frame cases');
}

async function ensureTlaJar() {
  mkdirSync(CACHE_DIR, { recursive: true });
  if (!existsSync(TLA_JAR)) {
    console.log(`[formal/tla] Downloading SHA-256-pinned tla2tools.jar v1.7.4...`);
    const res = await fetch(TLA_URL);
    if (!res.ok) {
      throw new Error(`Failed to download tla2tools.jar: HTTP ${res.status}`);
    }
    writeFileSync(TLA_JAR, Buffer.from(await res.arrayBuffer()));
  }
  const actualSha = createHash('sha256').update(readFileSync(TLA_JAR)).digest('hex');
  if (actualSha !== TLA_SHA256) {
    throw new Error(`tla2tools.jar SHA-256 mismatch: expected ${TLA_SHA256}, got ${actualSha}`);
  }
}

async function verifyTlaPlus() {
  await ensureTlaJar();
  const specs = [
    {tla: 'RecoveryProtocol.tla', cfg: 'RecoveryProtocol.cfg'},
    {tla: 'LatticeFrontier.tla', cfg: 'LatticeFrontier.cfg'},
    {
      tla: 'GictBlockSchurEquivalence.tla',
      cfg: fullMode ? 'GictBlockSchurEquivalenceFull.cfg' : 'GictBlockSchurEquivalence.cfg',
    },
    {
      tla: 'GictUnifiedKernel.tla',
      cfg: 'GictUnifiedKernel.cfg',
    },
    {
      tla: 'ChartAnytimeCertification.tla',
      cfg: 'ChartAnytimeCertification.cfg',
    },
  ];

  // Both monitors must find a real bad acceptance when verification is removed.
  for (const [model, invariant] of [['ChartAnytimeCertification', 'CertifiedOutputSound'],
                                    ['GictUnifiedKernel', 'NoSilentAliasMisdecode']]) {
    specs.unshift({tla: model + '.tla', cfg: model + 'Mutation.cfg', invariant});
  }
  // A distinct bad transition must trip each safety monitor. Negated
  // reachability checks also rule out vacuous passing on an inert model.
  const scenarios = [
    ['partial', 'NoPartialCommit'], ['rollback', 'RollbackClean'],
    ['cache', 'CacheCurrent'], ['track', 'IdentityCurrent'],
    ['track', 'PriorSound'], ['prune', 'PriorSound'],
    ['shortcut', 'CertificateSafe'], ['shortcut', 'AbsenceSafe'],
    ['quality', 'CertificateSafe'], ['overspend', 'BudgetSafe'],
    ...['Certified','Rollback','Resume','Temporal','Change','Negative','Inconclusive','Alias']
      .map(k => ['none', 'No' + k + 'Path']),
  ];
  for (const [variant, invariant] of scenarios) {
    specs.push({tla: 'RecoveryProtocol.tla', cfg: variant + '-' + invariant + '.cfg',
      variant, invariant});
  }
  const ownership = [
    ['generator', 'Generator'], ['lost', 'Ownership'], ['duplicate', 'Exclusive'],
    ['retry', 'ActualAttempts'], ['history', 'OnlyFinished'], ['overtake', 'ShortFirst'],
    ['refund', 'NoRefund'], ['repeat', 'NoRefund'],
    ...['NoTwoPaused', 'NoResume', 'NoHeld', 'NoIncomplete'].map(k => ['none', k]),
  ];
  for (const [variant, invariant] of ownership) {
    specs.push({tla: 'LatticeFrontier.tla', cfg: 'frontier-' + variant + '-' + invariant + '.cfg',
      variant, invariant});
  }
  for (const { tla, cfg, invariant, variant } of [...specs.filter(s => s.variant), ...specs.filter(s => !s.variant)]) {
    const workMeta = mkdtempSync(join(tmpdir(), 'qristal-tlc-'));
    try {
      let config = join(TLA_DIR, cfg);
      if (variant) {
        config = join(workMeta, cfg);
        writeFileSync(config, 'SPECIFICATION Spec\nCONSTANT Mutation = "' + variant +
          '"\nINVARIANT ' + invariant + '\n');
      }
      const out = execFileSync(
        'java',
        [
          '-XX:+UseParallelGC',
          '-cp',
          TLA_JAR,
          'tlc2.TLC',
          '-workers',
          variant ? '1' : 'auto',
          '-metadir',
          join(workMeta, 'states'),
          '-config',
          config,
          tla,
        ],
        {
          cwd: TLA_DIR,
          encoding: 'utf8',
          stdio: ['ignore', 'pipe', 'pipe'],
        },
      );
      if (!out.includes('Model checking completed. No error has been found.')) {
        throw new Error(`TLC did not report clean completion on ${tla}:\n${out}`);
      }
      const statsMatch = out.match(/(\d+) states generated, (\d+) distinct states found/);
      const stats = statsMatch ? `${statsMatch[2]} distinct states (${statsMatch[1]} generated)` : 'verified';
      console.log(`[formal/tla] PASS ${tla} (${cfg}): ${stats}`);
      if (invariant) throw new Error('Undetected verification bypass: ' + cfg);
    } catch (err) {
      const log = String(err.stdout || '');
      const trace = log.split(/(?:The )?behavior up to this point(?: is)?:/i)[1];
      if (!invariant || !log.includes('Invariant ' + invariant + ' is violated') ||
          !trace || !trace.includes('State 1:') ||
          (!variant && !trace.includes('Misdecoded'))) {
        throw new Error('TLC failed for ' + cfg + '\n' + log + (err.stderr || err.message));
      }
      console.log('[formal/tla] ' + (variant === 'none' ? 'REACHABLE ' : 'EXPECTED COUNTEREXAMPLE ') + cfg);
    } finally {
      rmSync(workMeta, { recursive: true, force: true });
    }
  }
}

if (!skipLean) {
  verifyLean4();
  verifyReplay();
}
if (!skipTla) {
  await verifyTlaPlus();
}
if (skipLean && skipTla) throw new Error('No formal checks selected');
console.log('[formal] Selected checks passed within their stated assumptions.');
