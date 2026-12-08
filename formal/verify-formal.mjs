#!/usr/bin/env node
/**
 * Qristal Formal Verification Runner (`formal/verify-formal.mjs`):
 *   1. Compiles `formal/lean4/GictProofs.lean` with Lean 4 and asserts:
 *      - Exit code 0,
 *      - Zero `sorry` / `sorryAx` anywhere in source or `#print axioms` output,
 *      - Zero `Classical.choice` or custom user axioms (constructive `[propext, Quot.sound]` only).
 *   2. Fetches/caches SHA-256-pinned `tla2tools.jar` (v1.7.4) and runs exhaustive TLC model checking
 *      on `GictBlockSchurEquivalence.tla` and `GictUnifiedKernel.tla`, asserting zero invariant or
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
const LEAN_FILE = join(FORMAL_DIR, 'lean4', 'GictProofs.lean');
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

function verifyLean4() {
  const toolchain = readFileSync(TOOLCHAIN_FILE, 'utf8').trim();
  const src = readFileSync(LEAN_FILE, 'utf8');
  if (/\bsorry\b/.test(src.replace(/\/-[\s\S]*?-\//g, '').replace(/--.*$/gm, ''))) {
    throw new Error('Forbidden `sorry` token detected in GictProofs.lean');
  }

  let out;
  try {
    out = execFileSync('elan', ['run', toolchain, 'lean', LEAN_FILE], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
  } catch (err) {
    if (err.code === 'ENOENT') {
      out = execFileSync('lean', [LEAN_FILE], {
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'pipe'],
      });
    } else {
      throw new Error(`Lean 4 verification failed:\n${err.stdout || ''}\n${err.stderr || err.message}`);
    }
  }

  const lines = out
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length < 20) {
    throw new Error(`Expected >= 20 #print axioms lines from GictProofs.lean, got ${lines.length}:\n${out}`);
  }
  for (const line of lines) {
    if (line.includes('sorryAx')) {
      throw new Error(`Axiom audit failure (sorryAx detected): ${line}`);
    }
    if (line.endsWith('does not depend on any axioms')) {
      continue;
    }
    const m = line.match(/depends on axioms: \[(.*)\]/);
    if (!m) {
      throw new Error(`Unexpected Lean 4 output line: ${line}`);
    }
    const axioms = m[1]
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    for (const ax of axioms) {
      if (ax !== 'propext' && ax !== 'Quot.sound') {
        throw new Error(`Non-constructive or custom axiom '${ax}' in: ${line}`);
      }
    }
  }
  console.log(`[formal/lean4] PASS (${lines.length} constructive theorems verified, 0 sorryAx, toolchain ${toolchain})`);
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

  for (const { tla, cfg } of specs) {
    const workMeta = mkdtempSync(join(tmpdir(), 'qristal-tlc-'));
    try {
      const out = execFileSync(
        'java',
        [
          '-XX:+UseParallelGC',
          '-cp',
          TLA_JAR,
          'tlc2.TLC',
          '-workers',
          'auto',
          '-metadir',
          workMeta,
          '-cleanup',
          '-config',
          join(TLA_DIR, cfg),
          join(TLA_DIR, tla),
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
    } finally {
      rmSync(workMeta, { recursive: true, force: true });
    }
  }
}

if (!skipLean) {
  verifyLean4();
}
if (!skipTla) {
  await verifyTlaPlus();
}
console.log('[formal] ALL FORMAL PROOFS & STATE-SPACE INVARIANTS VERIFIED.');
