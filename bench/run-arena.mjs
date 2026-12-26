#!/usr/bin/env node
/**
 * Standalone High-Speed & Objective Benchmark Arena for `qristal` (`bench/run-arena.mjs`).
 *
 * Architectural & Objectivity Guarantees:
 * 1. Cryptographic Dataset Pinning (`bench/datasets.lock.json`): verifies exact upstream git commits,
 *    BoofCV V2 `metadata.jsonl` SHA-256, and the 860-file external corpus SHA-256 merkle root.
 * 2. Bit-Identical Canonical `RGBA8` Input Parity: every image is decoded ONCE with EXIF orientation
 *    into a `SharedArrayBuffer` (`RGBA8`), then evaluated by BOTH `@qristal/web` Wasm SIMD128 and
 *    `qristal` Native (`ImageView::rgba8`) over the exact same pixels.
 * 3. Shared-Input Multi-Worker Wasm Pool + Zero-Temp-File In-Memory `QRB2` Native Pipe: eliminates
 *    single-threaded Node main-thread bottlenecks and temporary `.qrb` disk I/O.
 * 4. Scenario-Derived Observation Completeness & Bipartite 4-Corner Polygon Grading via `qristal-bench grade`.
 */

import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { cpus, tmpdir } from 'node:os';
import { basename, dirname, extname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';

import { deadlineReport } from './deadline.mjs';
import { observationPlan } from './observation-plan.mjs';

const BENCH_DIR = resolve(dirname(fileURLToPath(import.meta.url)));
const BENCH_VERSION = JSON.parse(readFileSync(join(BENCH_DIR, 'package.json'), 'utf8')).version;
const REPO_ROOT = resolve(BENCH_DIR, '..');
const IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp']);

function parseArgs(argv) {
  const tierIdx = argv.indexOf('--tier');
  if (tierIdx !== -1 && argv[tierIdx + 1] && argv[tierIdx + 1] !== 'regression') {
    execFileSync(process.execPath, [join(BENCH_DIR, 'run-grand.mjs'), ...argv], {
      stdio: 'inherit',
    });
    process.exit(0);
  }
  const opts = {
    adaptive: false,
    rail: false,
    wasmFile: null,
    cacheDir: process.env.QRISTAL_BENCH_CACHE || null,
    outPath: join(BENCH_DIR, '.cache', 'reports', `v${BENCH_VERSION}-benchmark.json`),
    workers: Math.max(2, Math.min(cpus().length, 8)),
    isolatedStride: 32,
    ratchetMinMatched: null,
    updateMerkleLock: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--tier') {
      i += 1; // handled above ('regression' continues here)
    } else if (a === '--cache-dir') opts.cacheDir = resolve(argv[++i]);
    else if (a === '--adaptive-lattice') opts.adaptive = true;
    else if (a === '--rail-observation') opts.rail = true;
    else if (a === '--wasm-file') opts.wasmFile = resolve(argv[++i]);
    else if (a === '--out') opts.outPath = resolve(argv[++i]);
    else if (a === '--workers') opts.workers = Math.max(1, Number(argv[++i]));
    else if (a === '--isolated-stride') opts.isolatedStride = Math.max(0, Number(argv[++i]));
    else if (a === '--ratchet-min') opts.ratchetMinMatched = Number(argv[++i]);
    else if (a === '--update-merkle-lock') opts.updateMerkleLock = true;
    else throw new Error(`Unknown flag: ${a}`);
  }
  if (!opts.cacheDir) {
    const localCache = join(BENCH_DIR, '.cache');
    const parentCache = resolve(REPO_ROOT, '..', '.cache');
    opts.cacheDir = existsSync(join(localCache, 'external-qr-datasets'))
      ? localCache
      : existsSync(join(parentCache, 'external-qr-datasets'))
        ? parentCache
        : localCache;
  }
  return opts;
}

function loadSharp() {
  const candidates = [
    join(BENCH_DIR, 'package.json'),
    resolve(REPO_ROOT, '..', 'scripts', 'package.json'),
    resolve(REPO_ROOT, '..', 'package.json'),
  ];
  for (const pkg of candidates) {
    if (!existsSync(pkg)) continue;
    try {
      const req = createRequire(pkg);
      return req('sharp');
    } catch {
      // try next candidate
    }
  }
  throw new Error(
    'Could not resolve `sharp` for image decoding. Run `npm install --no-save sharp` inside `bench/`.',
  );
}

function sha256Hex(buf) {
  return createHash('sha256').update(buf).digest('hex');
}

function unescapeZxingTomlString(raw, isEscapedTag) {
  let out = raw.replace(/\\(["\\])/g, '$1');
  if (isEscapedTag) {
    out = out
      .replaceAll('<CR>', '\r')
      .replaceAll('<LF>', '\n')
      .replaceAll('<GS>', '\x1d')
      .replaceAll('<RS>', '\x1e')
      .replaceAll('<EOT>', '\x04');
  }
  return out;
}

function parseZxingTomlPayloads(tomlPath) {
  const src = readFileSync(tomlPath, 'utf8');
  const isModel1 = /Identifier\s*=\s*"\]Q0"/.test(src);
  const payloads = [];
  let inMergedComment = false;
  for (const line of src.split(/\r?\n/)) {
    if (line.trim().startsWith('# merged')) {
      inMergedComment = true;
      continue;
    }
    const mPlain = line.match(/^\s*TextPlain\s*=\s*"((?:[^"\\]|\\.)*)"/);
    if (mPlain) {
      if (!inMergedComment) payloads.push(unescapeZxingTomlString(mPlain[1], false));
      inMergedComment = false;
      continue;
    }
    const mEsc = line.match(/^\s*TextEscaped\s*=\s*"((?:[^"\\]|\\.)*)"/);
    if (mEsc) {
      if (!inMergedComment) payloads.push(unescapeZxingTomlString(mEsc[1], true));
      inMergedComment = false;
    }
  }
  return { payloads, isModel1 };
}

function resolveZxingQrGroundTruth(dirPath, imgFile) {
  const ext = extname(imgFile);
  const rawStem = basename(imgFile, ext);
  const cleanStem = rawStem.replace(/![a-z]*$/i, '');
  for (const cand of [rawStem, cleanStem, cleanStem.replace(/-[0-9a-f]+$/i, '')]) {
    const tomlPath = join(dirPath, `${cand}.toml`);
    if (existsSync(tomlPath)) {
      const parsed = parseZxingTomlPayloads(tomlPath);
      if (parsed.payloads.length > 0 || parsed.isModel1) {
        return parsed;
      }
    }
    const txtPath = join(dirPath, `${cand}.txt`);
    if (existsSync(txtPath)) {
      return { payloads: [readFileSync(txtPath, 'utf8')], isModel1: false };
    }
  }
  return { payloads: null, isModel1: false };
}

function ensurePinnedRepoFetched(repoDir, spec) {
  if (!existsSync(join(repoDir, '.git'))) {
    mkdirSync(repoDir, { recursive: true });
    execFileSync('git', ['init', repoDir], { stdio: 'inherit' });
    execFileSync('git', ['-C', repoDir, 'remote', 'add', 'origin', spec.repository], {
      stdio: 'inherit',
    });
    if (spec.sparsePaths?.length) {
      execFileSync('git', ['-C', repoDir, 'sparse-checkout', 'set', ...spec.sparsePaths], {
        stdio: 'inherit',
      });
    }
    execFileSync(
      'git',
      ['-C', repoDir, 'fetch', '--depth', '1', '--filter=blob:none', 'origin', spec.commit],
      { stdio: 'inherit' },
    );
    execFileSync('git', ['-C', repoDir, 'checkout', 'FETCH_HEAD'], { stdio: 'inherit' });
  }
}

function discoverAndVerifyExternalCorpus(extCacheDir, lock, updateMerkleLock) {
  const zxingDir = join(extCacheDir, 'zxing-cpp');
  const ocvDir = join(extCacheDir, 'opencv_extra');
  const rqrrDir = join(extCacheDir, 'rqrr');
  const boofcvDir = join(extCacheDir, 'boofcv-v2');

  ensurePinnedRepoFetched(zxingDir, lock.sources['zxing-cpp']);
  ensurePinnedRepoFetched(ocvDir, lock.sources.opencv_extra);
  ensurePinnedRepoFetched(rqrrDir, lock.sources.rqrr);
  if (!existsSync(join(boofcvDir, 'data', 'metadata.jsonl'))) {
    execFileSync('git', ['clone', '--depth', '1', lock.sources['boofcv-v2'].repository, boofcvDir], {
      stdio: 'inherit',
    });
  }

  for (const [key, dir] of [
    ['zxing-cpp', zxingDir],
    ['opencv_extra', ocvDir],
    ['rqrr', rqrrDir],
  ]) {
    const head = execFileSync('git', ['-C', dir, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
    if (head !== lock.sources[key].commit) {
      throw new Error(
        `DATASET_DRIFT on ${key}: expected commit ${lock.sources[key].commit}, found ${head}`,
      );
    }
  }

  const boofMetaPath = join(boofcvDir, 'data', 'metadata.jsonl');
  const boofMetaHash = sha256Hex(readFileSync(boofMetaPath));
  if (boofMetaHash !== lock.sources['boofcv-v2'].metadataJsonlSha256) {
    throw new Error(
      `DATASET_DRIFT on boofcv-v2 metadata.jsonl: expected ${lock.sources['boofcv-v2'].metadataJsonlSha256}, found ${boofMetaHash}`,
    );
  }

  const cases = [];
  const zxingSamples = join(zxingDir, 'test', 'samples');
  for (const [folder, category] of [
    ['qrcode-1', 'zxing/qrcode-1-conformance-v40'],
    ['qrcode-2', 'zxing/qrcode-2-field-issues'],
    ['qrcode-3', 'zxing/qrcode-3-camera-shadow-tilt'],
    ['qrcode-4', 'zxing/qrcode-4-camera-wrinkled'],
  ]) {
    const dir = join(zxingSamples, folder);
    if (!existsSync(dir)) continue;
    for (const file of readdirSync(dir).sort()) {
      if (!IMAGE_EXTS.has(extname(file).toLowerCase())) continue;
      const gt = resolveZxingQrGroundTruth(dir, file);
      if (gt.isModel1) {
        cases.push({
          id: `zxing/${folder}/${file}`,
          corpusGroup: 'external-labeled',
          suite: 'external-labeled',
          category: 'neg/near-miss-micro-rmqr-model1',
          filePath: join(dir, file),
          kind: 'negative_qr_adjacent',
          expectedPayloads: null,
          expectedCount: 0,
          expectedPolygons: null,
          zxingHardFlag: false,
        });
        continue;
      }
      if (!gt.payloads || gt.payloads.length === 0) continue;
      cases.push({
        id: `zxing/${folder}/${file}`,
        corpusGroup: 'external-labeled',
        suite: 'external-labeled',
        category,
        filePath: join(dir, file),
        kind: 'exact_payloads',
        expectedPayloads: gt.payloads,
        expectedCount: gt.payloads.length,
        expectedPolygons: null,
        zxingHardFlag: file.includes('!'),
      });
    }
  }

  for (const [folder, category, kind] of [
    ['none-1', 'neg/natural-no-barcode', 'negative_strict'],
    ['none-2', 'neg/natural-no-barcode', 'negative_strict'],
    ['aztec-1', 'neg/near-miss-aztec-bullseye', 'negative_strict'],
    ['datamatrix-1', 'neg/near-miss-datamatrix', 'negative_strict'],
    ['maxicode-1', 'neg/near-miss-maxicode-bullseye', 'negative_strict'],
    ['microqrcode-1', 'neg/near-miss-micro-rmqr-model1', 'negative_qr_adjacent'],
    ['rmqrcode-1', 'neg/near-miss-micro-rmqr-model1', 'negative_qr_adjacent'],
    ['pdf417-1', 'neg/near-miss-pdf417', 'negative_strict'],
  ]) {
    const dir = join(zxingSamples, folder);
    if (!existsSync(dir)) continue;
    for (const file of readdirSync(dir).sort()) {
      if (!IMAGE_EXTS.has(extname(file).toLowerCase())) continue;
      cases.push({
        id: `zxing/${folder}/${file}`,
        corpusGroup: 'external-labeled',
        suite: 'external-labeled',
        category,
        filePath: join(dir, file),
        kind,
        expectedPayloads: null,
        expectedCount: 0,
        expectedPolygons: null,
        zxingHardFlag: false,
      });
    }
  }

  const ocvRoot = join(ocvDir, 'testdata', 'cv', 'qrcode');
  for (const s of [
    { relDir: '.', key: 'test_images', category: 'opencv/camera-pose-orientations' },
    { relDir: 'close', key: 'close_images', category: 'opencv/close-lens-perspective' },
    { relDir: 'curved', key: 'test_images', category: 'opencv/curved-bottles-cylinders' },
    { relDir: 'monitor', key: 'monitor_images', category: 'opencv/monitor-real-moire' },
    { relDir: 'multiple', key: 'multiple_images', category: 'opencv/multiple-camera-qr' },
    { relDir: 'encode', key: 'test_images', category: 'opencv/encode-modes' },
  ]) {
    const dir = join(ocvRoot, s.relDir);
    const cfgPath = join(dir, 'dataset_config.json');
    if (!existsSync(cfgPath)) continue;
    const parsed = JSON.parse(readFileSync(cfgPath, 'utf8'));
    for (const entry of parsed[s.key] ?? []) {
      const filePath = join(dir, entry.image_name);
      if (!existsSync(filePath)) continue;
      const payloads = Array.isArray(entry.info) ? [...entry.info] : [entry.info];
      cases.push({
        id: `opencv/${s.relDir === '.' ? '' : `${s.relDir}/`}${entry.image_name}`,
        corpusGroup: 'external-labeled',
        suite: 'external-labeled',
        category: s.category,
        filePath,
        kind: 'exact_payloads',
        expectedPayloads: payloads,
        expectedCount: payloads.length,
        expectedPolygons: null,
        zxingHardFlag: false,
      });
    }
  }

  const rqrrData = join(rqrrDir, 'tests', 'data');
  for (const item of [
    {
      rel: 'full/gogh.jpg',
      payloads: ['https://github.com/WanzenBug/rqrr', 'rqrr', '1234567891011121314151617181920'],
    },
    { rel: 'full/superlong.gif', payloads: ['superlongdata'.repeat(26)] },
    {
      rel: 'full/multiple.png',
      payloads: [
        'Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariat',
        'ur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea comm',
        'odo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.',
      ],
    },
    {
      rel: 'full/multiple_rotated.png',
      payloads: [
        'Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariat',
        'ur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea comm',
        'odo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.',
      ],
    },
    { rel: 'mirrored.gif', payloads: ['rqrr'] },
    { rel: 'rqrr.gif', payloads: ['rqrr'] },
    { rel: 'rqrr_incomplete.gif', payloads: ['rqrr'] },
    { rel: 'errors/should-not-panic-1.jpg', payloads: ['http://m.liantu.com/'] },
    { rel: 'errors/should-not-panic-2.jpg', payloads: ['欢迎访问太平洋IT百科栏目！'] },
  ]) {
    const filePath = join(rqrrData, item.rel);
    if (!existsSync(filePath)) continue;
    cases.push({
      id: `rqrr/${item.rel}`,
      corpusGroup: 'external-labeled',
      suite: 'external-labeled',
      category: 'rqrr/camera-multi-and-mirrored',
      filePath,
      kind: 'exact_payloads',
      expectedPayloads: item.payloads,
      expectedCount: item.payloads.length,
      expectedPolygons: null,
      zxingHardFlag: false,
    });
  }

  for (const rel of ['errors/data_ecc.png', 'errors/format_ecc.png', 'errors/invalid_version.gif']) {
    const filePath = join(rqrrData, rel);
    if (!existsSync(filePath)) continue;
    cases.push({
      id: `rqrr/${rel}`,
      corpusGroup: 'external-labeled',
      suite: 'external-labeled',
      category: 'neg/corrupted-qr-ecc-errors',
      filePath,
      kind: 'negative_strict',
      expectedPayloads: null,
      expectedCount: 0,
      expectedPolygons: null,
      zxingHardFlag: false,
    });
  }

  const boofcvData = join(boofcvDir, 'data');
  for (const line of readFileSync(boofMetaPath, 'utf8').split(/\r?\n/)) {
    if (!line.trim()) continue;
    const row = JSON.parse(line);
    const filePath = join(boofcvData, row.file_name);
    if (!existsSync(filePath)) continue;
    if (row.subset === 'decoding' && typeof row.expected_message === 'string') {
      cases.push({
        id: `boofcv/decoding/${row.file_name}`,
        corpusGroup: 'external-labeled',
        suite: 'external-labeled',
        category: 'boofcv/decoding-vcards-urls',
        filePath,
        kind: 'exact_payloads',
        expectedPayloads: [row.expected_message],
        expectedCount: Math.max(1, row.n_qr_codes),
        expectedPolygons: row.corners ?? null,
        zxingHardFlag: false,
      });
    } else if (row.subset === 'detection') {
      cases.push({
        id: `boofcv/${row.category}/${row.file_name}`,
        corpusGroup: 'external-boofcv-camera',
        suite: 'boofcv-camera',
        category: `boofcv-cam/${row.category}`,
        filePath,
        kind: 'polygon_detection',
        expectedPayloads: null,
        expectedCount: Math.max(1, row.n_qr_codes),
        expectedPolygons: row.corners ?? null,
        zxingHardFlag: false,
      });
    }
  }

  if (cases.length !== lock.externalImageCount) {
    throw new Error(
      `DATASET_DRIFT: expected ${lock.externalImageCount} external corpus images, discovered ${cases.length}`,
    );
  }

  // Compute canonical locale-independent SHA-256 merkle digest across all 860 external image files
  const sortedForHash = [...cases].sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const merkleHasher = createHash('sha256');
  for (const c of sortedForHash) {
    const fileSha = sha256Hex(readFileSync(c.filePath));
    merkleHasher.update(`${c.id}:${fileSha}\n`);
  }
  const merkleHex = merkleHasher.digest('hex');
  if (updateMerkleLock) {
    lock.externalMerkleSha256 = merkleHex;
    writeFileSync(join(BENCH_DIR, 'datasets.lock.json'), `${JSON.stringify(lock, null, 2)}\n`);
  } else if (merkleHex !== lock.externalMerkleSha256) {
    throw new Error(
      `DATASET_DRIFT: 860-file merkle SHA-256 mismatch (expected ${lock.externalMerkleSha256}, computed ${merkleHex})`,
    );
  }

  return cases;
}

/**
 * Transforms BoofCV raw sensor polygon coordinates into EXIF-rotated image coordinates
 * when EXIF Orientation (`1..8`) rotates or transposes the JPEG camera frame.
 */
function transformExifPolygons(polygons, exifOrientation, origW, origH) {
  if (!polygons || !exifOrientation || exifOrientation === 1) return polygons;
  return polygons.map((quad) =>
    quad.map(([x, y]) => {
      switch (exifOrientation) {
        case 2:
          return [origW - x, y];
        case 3:
          return [origW - x, origH - y];
        case 4:
          return [x, origH - y];
        case 5:
          return [y, x];
        case 6:
          return [origH - y, x];
        case 7:
          return [origH - y, origW - x];
        case 8:
          return [y, origW - x];
        default:
          return [x, y];
      }
    }),
  );
}

class WasmWorkerPool {
  constructor(workerCount, workerData) {
    this.workerData = workerData;
    this.workers = [];
    this.idle = [];
    this.queue = [];
    this.inflight = new Map();
    this.nextJobId = 1;
    this.readyPromise = this.#spawnAll(workerCount);
  }

  async #spawnAll(n) {
    const workerScript = new URL('./adapters/wasm-worker.mjs', import.meta.url);
    const readyWaiters = [];
    for (let i = 0; i < n; i++) {
      const w = new Worker(workerScript, { workerData: this.workerData });
      this.workers.push(w);
      readyWaiters.push(
        new Promise((res, rej) => {
          const onMsg = (msg) => {
            if (msg.type === 'ready') {
              this.policy = msg.policy ?? 'unreported';
              w.off('message', onMsg);
              this.idle.push(w);
              res();
            }
          };
          w.on('message', onMsg);
          w.once('error', rej);
        }),
      );
      w.on('message', (msg) => {
        if (msg.type !== 'result') return;
        const pending = this.inflight.get(msg.jobId);
        if (pending) {
          this.inflight.delete(msg.jobId);
          pending.resolve(msg);
        }
        if (this.queue.length > 0) {
          const next = this.queue.shift();
          this.#send(w, next);
        } else {
          this.idle.push(w);
        }
      });
    }
    await Promise.all(readyWaiters);
  }

  #send(worker, job) {
    this.inflight.set(job.jobId, job);
    worker.postMessage(job.payload);
  }

  decodeSharedFrame(frame) {
    const jobId = this.nextJobId++;
    const payload = {
      type: 'decode',
      jobId,
      id: frame.id,
      sab: frame.sab,
      width: frame.width,
      height: frame.height,
      maxSymbols: frame.maxSymbols,
    };
    return new Promise((resolve, reject) => {
      const job = { jobId, payload, resolve, reject };
      if (this.idle.length > 0) {
        const w = this.idle.pop();
        this.#send(w, job);
      } else {
        this.queue.push(job);
      }
    });
  }

  async shutdown() {
    for (const w of this.workers) {
      w.postMessage({ type: 'shutdown' });
    }
    await Promise.all(this.workers.map((w) => w.terminate()));
  }
}

class NativeStreamWorker {
  constructor(binPath, deadlineMs, threads) {
    this.child = spawn(
      binPath,
      ['stream-rgba', '--deadline-ms', String(deadlineMs), '--threads', String(threads)],
      { stdio: ['pipe', 'pipe', 'inherit'] },
    );
    this.rl = createInterface({ input: this.child.stdout });
    this.waiters = new Map();
    this.writeChain = Promise.resolve();
    this.child.stdin.write(Buffer.from('QRB2', 'ascii'));

    this.loopPromise = (async () => {
      for await (const line of this.rl) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        const row = JSON.parse(trimmed);
        const w = this.waiters.get(row.id);
        if (w) {
          this.waiters.delete(row.id);
          w(row);
        }
      }
    })();
  }

  evaluateFrame(f, measureIso) {
    const idBuf = Buffer.from(f.id, 'utf8');
    const header = Buffer.allocUnsafe(1 + 4 + idBuf.length + 4 + 4 + 4 + 1 + 4);
    let p = 0;
    header.writeUInt8(1, p);
    p += 1;
    header.writeUInt32LE(idBuf.length, p);
    p += 4;
    idBuf.copy(header, p);
    p += idBuf.length;
    header.writeUInt32LE(f.width, p);
    p += 4;
    header.writeUInt32LE(f.height, p);
    p += 4;
    header.writeUInt32LE(f.maxSymbols, p);
    p += 4;
    header.writeUInt8(measureIso ? 1 : 0, p);
    p += 1;
    header.writeUInt32LE(f.sab.byteLength, p);

    const resultPromise = new Promise((res) => {
      this.waiters.set(f.id, res);
    });

    this.writeChain = this.writeChain.then(async () => {
      if (!this.child.stdin.write(header)) {
        await new Promise((r) => this.child.stdin.once('drain', r));
      }
      const pixelView = Buffer.from(f.sab);
      if (!this.child.stdin.write(pixelView)) {
        await new Promise((r) => this.child.stdin.once('drain', r));
      }
    });

    return resultPromise;
  }

  async close() {
    await this.writeChain;
    this.child.stdin.write(Buffer.from([0]));
    this.child.stdin.end();
    await this.loopPromise;
  }
}

class NativeStreamDaemonPool {
  constructor(binPath, deadlineMs, workerCount) {
    const perWorkerThreads = Math.max(1, Math.min(2, Math.floor(cpus().length / workerCount)));
    this.daemons = Array.from(
      { length: workerCount },
      () => new NativeStreamWorker(binPath, deadlineMs, perWorkerThreads),
    );
  }

  async evaluateChunk(frames, isolatedStride, baseOffset) {
    const out = new Array(frames.length);
    let cursor = 0;
    const runners = this.daemons.map(async (daemon) => {
      while (cursor < frames.length) {
        const i = cursor++;
        const globalIdx = baseOffset + i;
        const measureIso = isolatedStride > 0 && globalIdx % isolatedStride === 0;
        out[i] = await daemon.evaluateFrame(frames[i], measureIso);
      }
    });
    await Promise.all(runners);
    return out;
  }

  async close() {
    await Promise.all(this.daemons.map((d) => d.close()));
  }
}

async function main() {
  const t0 = performance.now();
  const opts = parseArgs(process.argv.slice(2));
  const sharp = loadSharp();

  // Ensure `qristal-bench` release binary is up to date
  const benchBin = join(
    BENCH_DIR,
    'target',
    'release',
    process.platform === 'win32' ? 'qristal-bench.exe' : 'qristal-bench',
  );
  execFileSync('cargo', ['build', '--locked', '--manifest-path', join(BENCH_DIR, 'Cargo.toml'), '--release', ...observationPlan(opts).cargo], {
    stdio: 'inherit',
  });

  const observationPolicy = execFileSync(benchBin, ['observation-policy'], { encoding: 'utf8' }).trim().toLowerCase();
  if (observationPolicy !== observationPlan(opts).expected) {
    throw new Error('Requested policy differs from qristal-bench. Rebuild with matching features.');
  }
  const lock = JSON.parse(readFileSync(join(BENCH_DIR, 'datasets.lock.json'), 'utf8'));
  const extCacheDir = join(opts.cacheDir, 'external-qr-datasets');
  console.error(`[qristal/bench] Verifying cryptographic dataset pins in ${extCacheDir}...`);
  const extItems = discoverAndVerifyExternalCorpus(extCacheDir, lock, opts.updateMerkleLock);

  const synthLock = JSON.parse(readFileSync(join(BENCH_DIR, 'synthetic-514.lock.json'), 'utf8'));
  const synthDir = join(opts.cacheDir, 'competitor-arena', 'synthetic-514');
  const synthItems = [];
  if (existsSync(synthDir)) {
    for (const s of synthLock.items) {
      const filePath = join(synthDir, s.fileName);
      if (!existsSync(filePath)) {
        throw new Error(`Missing synthetic-514 image in cache: ${s.fileName}`);
      }
      synthItems.push({
        id: s.id,
        corpusGroup: 'synthetic-physical',
        suite: s.withinPhysicalTheory ? 'synthetic-within-theory' : s.expectedCount === 0 ? 'synthetic-negatives' : 'synthetic-beyond-theory',
        category: s.category,
        filePath,
        kind: s.expectedCount === 0 ? 'negative_strict' : 'exact_payloads',
        expectedPayloads: s.expectedPayloads,
        expectedCount: s.expectedCount,
        expectedPolygons: null,
        withinPhysicalTheory: s.withinPhysicalTheory,
      });
    }
  }

  const items = [...extItems, ...synthItems];
  console.error(
    `[qristal/bench] Verified ${extItems.length} external + ${synthItems.length} synthetic = ${items.length} benchmark images (${((performance.now() - t0) / 1000).toFixed(1)}s).`,
  );

  // Start `N`-worker `@qristal/web` Wasm SIMD128 pool & `N`-worker sharded `qristal-bench stream-rgba` daemon pools
  const file = opts.wasmFile ?? (opts.rail ? join(BENCH_DIR, 'target/rail-observation.wasm') : null);
  const wasmPool = new WasmWorkerPool(opts.workers, { file, expected: observationPolicy });
  await wasmPool.readyPromise;
  const nativeOff = new NativeStreamDaemonPool(benchBin, 0, opts.workers);
  const native42 = new NativeStreamDaemonPool(benchBin, 42, opts.workers);

  const engineObs = {
    'qristal-native-offline': [],
    'qristal-native-42ms': [],
    'qristal-wasm-offline': [],
    'qristal-wasm-42ms': [],
  };

  // Load cached external competitors if available
  const resultsCacheDir = join(opts.cacheDir, 'competitor-arena', 'results');
  for (const stageFile of [
    'stage-apple.json',
    'stage-rqrr.json',
    'stage-node.json',
    'stage-python.json',
  ]) {
    const p = join(resultsCacheDir, stageFile);
    if (!existsSync(p)) continue;
    const raw = JSON.parse(readFileSync(p, 'utf8'));
    for (const [engId, mapObj] of Object.entries(raw.engines ?? {})) {
      const rows = [];
      for (const item of items) {
        const rec = mapObj[item.id];
        if (rec) {
          rows.push({
            id: item.id,
            ms: rec.ms,
            texts: rec.payloads ?? [],
          });
        }
      }
      if (rows.length === items.length) {
        engineObs[engId] = rows;
      }
    }
  }

  const CHUNK_SIZE = 48;
  const DECODE_CONCURRENCY = 12;

  for (let base = 0; base < items.length; base += CHUNK_SIZE) {
    const slice = items.slice(base, base + CHUNK_SIZE);
    const frames = [];

    for (let sb = 0; sb < slice.length; sb += DECODE_CONCURRENCY) {
      const sub = slice.slice(sb, sb + DECODE_CONCURRENCY);
      const decoded = await Promise.all(
        sub.map(async (item) => {
          const img = sharp(item.filePath);
          const meta = item.expectedPolygons ? await img.metadata() : null;
          const { data, info } = await img
            .rotate()
            .ensureAlpha()
            .raw()
            .toBuffer({ resolveWithObject: true });
          if (item.expectedPolygons && meta?.orientation && meta.width && meta.height) {
            item.expectedPolygons = transformExifPolygons(
              item.expectedPolygons,
              meta.orientation,
              meta.width,
              meta.height,
            );
          }
          const sab = new SharedArrayBuffer(data.byteLength);
          new Uint8Array(sab).set(data);
          return {
            id: item.id,
            width: info.width,
            height: info.height,
            maxSymbols: Math.max(1, item.expectedCount),
            sab,
          };
        }),
      );
      frames.push(...decoded);
    }

    // Phase 1 uses the same shared RGBA pixels. Each worker stages a copy in Wasm.
    const wasmResults = await Promise.all(frames.map((f) => wasmPool.decodeSharedFrame(f)));
    for (const wr of wasmResults) {
      engineObs['qristal-wasm-offline'].push({
        id: wr.id,
        ms: wr.offline.ms,
        isolatedMs: null,
        symbols: wr.offline.symbols,
      });
      engineObs['qristal-wasm-42ms'].push({
        id: wr.id,
        ms: wr.rt42.ms,
        callMs: wr.rt42.callMs,
        isolatedMs: null,
        symbols: wr.rt42.symbols,
      });
    }

    // Phase 2 (Contention-Free): Native Multi-Core Offline + Isolated Single-Core Latency over identical RGBA8
    const natOffRows = await nativeOff.evaluateChunk(frames, opts.isolatedStride, base);
    for (const r of natOffRows) {
      engineObs['qristal-native-offline'].push(r);
    }

    // Phase 3 (Contention-Free): Native Multi-Core 42ms Realtime over identical RGBA8
    const nat42Rows = await native42.evaluateChunk(frames, opts.isolatedStride, base);
    for (const r of nat42Rows) {
      engineObs['qristal-native-42ms'].push(r);
    }

    if ((base + CHUNK_SIZE) % 192 === 0 || base + CHUNK_SIZE >= items.length) {
      console.error(
        `[qristal/bench] Evaluated ${Math.min(items.length, base + CHUNK_SIZE)}/${items.length} RGBA8 frames (${((performance.now() - t0) / 1000).toFixed(1)}s)`,
      );
    }
  }

  await Promise.all([wasmPool.shutdown(), nativeOff.close(), native42.close()]);

  // Grade via `qristal-bench grade` (enforces completeness, bipartite polygon matching, and 0.0% FPR ratchet)
  const tmpId = `${process.pid}-${Date.now()}`;
  const tmpManifestPath = join(tmpdir(), `qristal-manifest-${tmpId}.json`);
  const tmpInputsPath = join(tmpdir(), `qristal-inputs-${tmpId}.json`);
  const timePaths = { inputs: tmpInputsPath + '.timed', out: tmpInputsPath + '.timed-grade' };
  const tmpGradeOutPath = join(tmpdir(), `qristal-grade-${tmpId}.json`);
  const tmpAblationPath = join(tmpdir(), `qristal-ablation-${tmpId}.json`);

  const manifestForGrader = items.map((i) => ({
    id: i.id,
    suite: i.suite,
    category: i.category,
    kind: i.kind,
    expectedCount: i.expectedCount,
    expectedPayloads: i.expectedPayloads,
    expectedPolygons: i.expectedPolygons,
  }));

  writeFileSync(tmpManifestPath, JSON.stringify(manifestForGrader));
  writeFileSync(tmpInputsPath, JSON.stringify({ engines: engineObs }));

  try {
    const gradeArgs = [
      'grade',
      '--manifest',
      tmpManifestPath,
      '--inputs',
      tmpInputsPath,
      '--out',
      tmpGradeOutPath,
    ];
    if (opts.ratchetMinMatched !== null) {
      gradeArgs.push('--ratchet-qristal-min', String(opts.ratchetMinMatched));
    }
    execFileSync(benchBin, gradeArgs, { stdio: 'inherit' });
    execFileSync(benchBin, ['ablation', '--out', tmpAblationPath], { stdio: 'inherit' });

    const graded = JSON.parse(readFileSync(tmpGradeOutPath, 'utf8'));
    const ablation = JSON.parse(readFileSync(tmpAblationPath, 'utf8'));
    const deadline = deadlineReport(engineObs, (engines) => {
      writeFileSync(timePaths.inputs, JSON.stringify({ engines }));
      execFileSync(benchBin, [
        'grade', '--manifest', tmpManifestPath, '--inputs', timePaths.inputs, '--out', timePaths.out,
      ]);
      return JSON.parse(readFileSync(timePaths.out, 'utf8'));
    });
    const wallSeconds = Math.round(((performance.now() - t0) / 1000) * 100) / 100;

    const finalReport = {
      observationPolicy, wasmObservationPolicy: wasmPool.policy,
      schemaVersion: 1,
      benchmarkVersion: BENCH_VERSION,
      pixelContract: 'RGBA8-EXIF-Canonical-SharedArrayBuffer',
      datasetLockSha256: lock.externalMerkleSha256,
      totalCorpusImages: items.length,
      wallClockSeconds: wallSeconds,
      wallClockScope:
        'qristal-4-profiles-native-and-wasm-simd128-plus-isolated-single-core-n3-cached-third-party-competitors',
      ratchetPassed: graded.ratchetPassed,
      ablation: ablation.profiles,
      factorizedPdeAblation: ablation.factorizedPdeAblation,
      deadline,
      engines: graded.engines,
    };

    mkdirSync(dirname(opts.outPath), { recursive: true });
    writeFileSync(opts.outPath, `${JSON.stringify(finalReport, null, 2)}\n`);

    console.error(`\n[qristal/bench] Completed in ${wallSeconds}s -> ${basename(opts.outPath)}`);
    for (const id of [
      'qristal-native-offline',
      'qristal-wasm-offline',
      'qristal-native-42ms',
      'qristal-wasm-42ms',
      'zxing-cpp-full',
      'wechat-cnn-sr',
      'apple-vision-ane',
      'yolov8-seg-qreader',
    ]) {
      const e = graded.engines[id];
      if (!e) continue;
      console.error(
        `  - ${id.padEnd(24)}: matched ${String(e.matchedPositiveInstances).padStart(4)}/${e.totalPositiveInstances} (${e.positiveRecallPct.toFixed(1)}%) | strictFPR ${e.strictFalsePositives}/${e.strictNegatives} | allFPR ${e.allFalsePositives}/${e.allNegatives} | p50 ${e.throughputP50Ms.toFixed(2)}ms${e.isolatedMedianP50Ms != null ? ` (iso ${e.isolatedMedianP50Ms.toFixed(2)}ms)` : ''} | dup/extra ${e.duplicateOrExtraEmissions}`,
      );
    }
  } finally {
    for (const p of [tmpManifestPath, tmpInputsPath, tmpGradeOutPath, tmpAblationPath, timePaths.inputs, timePaths.out]) {
      if (existsSync(p)) unlinkSync(p);
    }
  }
}

await main();
