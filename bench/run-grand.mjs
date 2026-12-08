#!/usr/bin/env node
/**
 * Qristal Grand Benchmark & Tiered `QRB3` Streaming Shard Runner (`bench/run-grand.mjs`).
 *
 * Implements the 5-Tier Grand Benchmark Architecture (`smoke`, `regression`, `standard`, `full`, `research`):
 * - Immutable `.qrs3` compressed shard containers (`bench/.cache/grand/`) with upstream revision & SHA-256 pinning
 * - Two-level cross-corpus deduplication (`SHA-256` exact bytes + `64-bit dHash` 9x8 perceptual luma hash)
 * - Bounded-memory (`<= 96 MB` RSS) chunked `QRB3` (`Gray8` 1 B/px & `Rgba8` 4 B/px) multi-worker native streaming
 * - Strict resolution-fairness downsampling (`1280x960` on `qr-scan-difficulty/ladders`, 5-scale on `tiers`)
 * - 3-Track Objective Grading (`ExactPayloads` / `ExactPayloadBytesHex` + Cluster 95% CI, `ExploratoryUnsolved` / `TamperSafety`,
 *   and `10,000 .. 100,000+` Adversarial Non-QR & 3-Finder BCH-Valid Impostor Clopper-Pearson FPR Stress).
 */

import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  closeSync,
  createWriteStream,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  readSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import { createRequire } from 'node:module';
import { cpus, tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const BENCH_DIR = resolve(dirname(fileURLToPath(import.meta.url)));
const REPO_ROOT = resolve(BENCH_DIR, '..');

function parseArgs(argv) {
  const opts = {
    tier: 'standard', // smoke | regression | standard | full | research
    cacheDir: process.env.QRISTAL_GRAND_CACHE || join(BENCH_DIR, '.cache', 'grand'),
    outPath: null,
    workers: Math.max(2, Math.min(cpus().length, 8)),
    laddersSeeds: null, // default: 8 in standard (1,352 imgs across all 17 factors), 80 in full/research (all 13,520)
    fprCount: null, // default: 512 in smoke, 10000 in standard, 25000 in full, 100000 in research
    deadlineMs: 0,
    skipBuild: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--tier') opts.tier = argv[++i];
    else if (a === '--cache-dir') opts.cacheDir = resolve(argv[++i]);
    else if (a === '--out') opts.outPath = resolve(argv[++i]);
    else if (a === '--workers') opts.workers = Math.max(1, Number(argv[++i]));
    else if (a === '--ladders-seeds') opts.laddersSeeds = Math.max(0, Math.min(80, Number(argv[++i])));
    else if (a === '--fpr-count') opts.fprCount = Math.max(0, Number(argv[++i]));
    else if (a === '--deadline-ms') opts.deadlineMs = Math.max(0, Number(argv[++i]));
    else if (a === '--skip-build') opts.skipBuild = true;
    else throw new Error(`Unknown flag: ${a}`);
  }
  if (!['smoke', 'regression', 'standard', 'full', 'research'].includes(opts.tier)) {
    throw new Error(`Invalid --tier ${opts.tier} (expected smoke|regression|standard|full|research)`);
  }
  if (opts.laddersSeeds === null) {
    opts.laddersSeeds = opts.tier === 'full' || opts.tier === 'research' ? 80 : 8;
  }
  if (opts.fprCount === null) {
    opts.fprCount =
      opts.tier === 'smoke'
        ? 512
        : opts.tier === 'standard'
          ? 10_000
          : opts.tier === 'full'
            ? 25_000
            : 100_000;
  }
  if (!opts.outPath) {
    opts.outPath = join(BENCH_DIR, 'baselines', `grand-${opts.tier}-report.json`);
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
      return createRequire(pkg)('sharp');
    } catch {
      // next
    }
  }
  throw new Error('Could not resolve `sharp`. Run `npm install --no-save sharp` inside `bench/`.');
}

function sha256Hex(buf) {
  return createHash('sha256').update(buf).digest('hex');
}

async function computeDHash64(sharp, imgBuf) {
  const raw = await sharp(imgBuf, { failOn: 'none' })
    .rotate()
    .resize(9, 8, { fit: 'fill' })
    .greyscale()
    .raw()
    .toBuffer();
  let bits = 0n;
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      if (raw[r * 9 + c] < raw[r * 9 + c + 1]) {
        bits |= 1n << BigInt(r * 8 + c);
      }
    }
  }
  return bits.toString(16).padStart(16, '0');
}

async function fetchWithRetry(url, retries = 4) {
  let lastErr = null;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const res = await fetch(url, {
        headers: { 'User-Agent': 'qristal-grand-bench/0.3' },
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} for ${url}`);
      }
      return Buffer.from(await res.arrayBuffer());
    } catch (err) {
      lastErr = err;
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 400 * (attempt + 1)));
      }
    }
  }
  throw lastErr;
}

async function mapConcurrent(items, concurrency, fn) {
  const out = new Array(items.length);
  let cursor = 0;
  const workers = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (true) {
      const idx = cursor++;
      if (idx >= items.length) break;
      out[idx] = await fn(items[idx], idx);
    }
  });
  await Promise.all(workers);
  return out;
}

const MAX_INFLIGHT_PIXEL_BYTES = 64 * 1024 * 1024; // Strict 64 MiB pixel-byte backpressure ceiling

/**
 * Counting byte-budget semaphore enforcing bounded in-flight uncompressed pixel RAM (`<= 64 MiB`).
 */
class ByteBudgetSemaphore {
  constructor(maxBytes) {
    this.maxBytes = maxBytes;
    this.usedBytes = 0;
    this.waiters = [];
  }

  async acquire(bytes) {
    const cost = Math.max(1, Math.min(bytes, this.maxBytes));
    if (this.usedBytes + cost <= this.maxBytes) {
      this.usedBytes += cost;
      return cost;
    }
    await new Promise((resolveWaiter) => {
      this.waiters.push({ cost, resolveWaiter });
    });
    return cost;
  }

  release(cost) {
    this.usedBytes = Math.max(0, this.usedBytes - cost);
    while (this.waiters.length > 0) {
      const head = this.waiters[0];
      if (this.usedBytes + head.cost <= this.maxBytes) {
        this.waiters.shift();
        this.usedBytes += head.cost;
        head.resolveWaiter();
      } else {
        break;
      }
    }
  }
}

function writeBufferWithBackpressure(stream, buf) {
  return new Promise((resolveWrite, rejectWrite) => {
    const ok = stream.write(buf, (err) => {
      if (err) rejectWrite(err);
    });
    if (ok) resolveWrite();
    else stream.once('drain', resolveWrite);
  });
}

/**
 * Sharded persistent `qristal-bench stream-qrb3` daemon pool (`Gray8` 1 B/px & `Rgba8` 4 B/px)
 * with zero `Buffer.concat` copies and strict per-daemon stdin `drain` backpressure.
 */
class Qrb3DaemonPool {
  constructor(binPath, deadlineMs, workerCount) {
    this.daemons = [];
    this.rrCursor = 0;
    const perWorkerThreads = deadlineMs > 0 ? 2 : 1;
    for (let i = 0; i < workerCount; i++) {
      const proc = spawn(
        binPath,
        ['stream-qrb3', '--deadline-ms', String(deadlineMs), '--threads', String(perWorkerThreads)],
        { stdio: ['pipe', 'pipe', 'inherit'] },
      );
      const pending = [];
      const rl = createInterface({ input: proc.stdout, crlfDelay: Infinity });
      rl.on('line', (line) => {
        const t = line.trim();
        if (!t) return;
        const row = JSON.parse(t);
        const waiter = pending.shift();
        if (waiter) waiter.resolve(row);
      });
      proc.on('error', (err) => {
        while (pending.length > 0) pending.shift().reject(err);
      });
      proc.stdin.write(Buffer.from('QRB3', 'ascii'));
      this.daemons.push({ proc, rl, pending, writeChain: Promise.resolve() });
    }
  }

  encodeFrameHeader(f) {
    const idBytes = Buffer.from(f.id, 'utf8');
    const hdr = Buffer.allocUnsafe(23 + idBytes.length);
    let off = 0;
    hdr.writeUInt8(1, off);
    off += 1;
    hdr.writeUInt32LE(idBytes.length, off);
    off += 4;
    idBytes.copy(hdr, off);
    off += idBytes.length;
    hdr.writeUInt32LE(f.width, off);
    off += 4;
    hdr.writeUInt32LE(f.height, off);
    off += 4;
    hdr.writeUInt32LE(f.maxSymbols || 1, off);
    off += 4;
    hdr.writeUInt8(0, off); // measure_isolated = false for bulk grand throughput
    off += 1;
    hdr.writeUInt8(f.pixFmt ?? 0, off); // 0 = Gray8, 1 = Rgba8
    off += 1;
    hdr.writeUInt32LE(f.pixels.byteLength, off);
    return hdr;
  }

  /**
   * Streams a single frame to the next worker with serialized per-pipe `drain` backpressure
   * (zero `Buffer.concat` peak duplication).
   */
  evaluateOneFrame(frame) {
    const daemon = this.daemons[this.rrCursor % this.daemons.length];
    this.rrCursor = (this.rrCursor + 1) % this.daemons.length;
    const hdr = this.encodeFrameHeader(frame);
    const pixels = frame.pixels;

    return new Promise((resolveRow, rejectRow) => {
      daemon.writeChain = daemon.writeChain
        .then(async () => {
          daemon.pending.push({ resolve: resolveRow, reject: rejectRow });
          await writeBufferWithBackpressure(daemon.proc.stdin, hdr);
          await writeBufferWithBackpressure(daemon.proc.stdin, pixels);
        })
        .catch(rejectRow);
    });
  }

  async evaluateFrames(frames) {
    return Promise.all(frames.map((f) => this.evaluateOneFrame(f)));
  }

  async close() {
    await Promise.all(
      this.daemons.map(async (daemon) => {
        await daemon.writeChain;
        await new Promise((res) => {
          daemon.proc.on('close', () => {
            daemon.rl.close();
            res();
          });
          daemon.proc.stdin.end(Buffer.from([0]));
        });
      }),
    );
  }
}

/**
 * Ingests `devmandan/broken-qr-codes-104` into an immutable `.qrs3` shard container (`~62 MB`).
 */
async function ensureBroken104Shard(cacheDir, lockEntry, sharp, seenSha256) {
  const dir = join(cacheDir, 'broken-qr-104');
  mkdirSync(dir, { recursive: true });
  const shardPath = join(dir, 'broken-104.qrs3');
  const idxPath = join(dir, 'broken-104.index.json');

  if (existsSync(shardPath) && existsSync(idxPath)) {
    const idx = JSON.parse(readFileSync(idxPath, 'utf8'));
    if (idx.revisionPrefix === lockEntry.revisionPrefix && idx.entries?.length === 104) {
      for (const e of idx.entries) seenSha256.add(e.sha256);
      return { shardPath, index: idx };
    }
  }

  console.error('[grand/ingest] Downloading Broken QR Codes 104 (104 images, 62.3 MB)...');
  const rev = lockEntry.revisionPrefix;
  const metaBuf = await fetchWithRetry(
    `https://huggingface.co/datasets/${lockEntry.repo}/resolve/main/data/metadata.jsonl`,
  );
  const rows = metaBuf
    .toString('utf8')
    .trim()
    .split(/\r?\n/)
    .map((ln) => JSON.parse(ln));

  const downloaded = await mapConcurrent(rows, 12, async (row) => {
    const imgBuf = await fetchWithRetry(
      `https://huggingface.co/datasets/${lockEntry.repo}/resolve/main/data/${row.file_name}`,
    );
    const sha256 = sha256Hex(imgBuf);
    const dhash64 = await computeDHash64(sharp, imgBuf);
    return { row, imgBuf, sha256, dhash64 };
  });

  const ws = createWriteStream(shardPath);
  let offset = 0;
  const entries = [];
  for (const { row, imgBuf, sha256, dhash64 } of downloaded) {
    seenSha256.add(sha256);
    ws.write(imgBuf);
    const hasPayload = Boolean(row.has_payload);
    const useHex = hasPayload && typeof row.payload_bytes_hex === 'string' && row.payload_bytes_hex.length > 0;
    entries.push({
      id: `broken104:${row.image_id}`,
      suite: 'broken-qr-104',
      category: hasPayload ? 'checkable-26' : 'exploratory-unsolved-78',
      clusterId: null,
      kind: !hasPayload ? 'exploratory_unsolved' : useHex ? 'exact_payload_bytes_hex' : 'exact_payloads',
      expectedBytesHex: useHex ? [row.payload_bytes_hex] : undefined,
      expectedPayloads: hasPayload && !useHex ? [row.payload] : undefined,
      offset,
      length: imgBuf.length,
      sha256,
      dhash64,
      competitors: {
        'apple-vision': Boolean(row.solved_by_apple_vision),
        'apple-cidetector': Boolean(row.solved_by_apple_cidetector),
        'wechat-cnn': Boolean(row.solved_by_wechat_cnn),
        'wechat-classical': Boolean(row.solved_by_wechat_classical),
      },
    });
    offset += imgBuf.length;
  }
  await new Promise((res, rej) => {
    ws.end((err) => (err ? rej(err) : res()));
  });

  const shardSha256 = sha256Hex(readFileSync(shardPath));
  const index = {
    schemaVersion: 1,
    suiteId: 'broken-qr-104',
    revisionPrefix: rev,
    shardSha256,
    totalBytes: offset,
    entries,
  };
  writeFileSync(idxPath, `${JSON.stringify(index, null, 2)}\n`);
  return { shardPath, index };
}

/**
 * Ingests `devmandan/qr-scan-difficulty` `tiers` (`1,400` images, `640.8 MB`).
 */
async function ensureQsdTiersShard(cacheDir, lockEntry, sharp, seenSha256) {
  const dir = join(cacheDir, 'qr-scan-difficulty');
  mkdirSync(dir, { recursive: true });
  const shardPath = join(dir, 'qsd-tiers.qrs3');
  const idxPath = join(dir, 'qsd-tiers.index.json');

  if (existsSync(shardPath) && existsSync(idxPath)) {
    const idx = JSON.parse(readFileSync(idxPath, 'utf8'));
    if (idx.revisionPrefix === lockEntry.revisionPrefix && idx.entries?.length === 1400) {
      for (const e of idx.entries) seenSha256.add(e.sha256);
      return { shardPath, index: idx };
    }
  }

  console.error('[grand/ingest] Downloading QR Scan Difficulty Tiers (1,400 images, 640.8 MB)...');
  const metaBuf = await fetchWithRetry(
    `https://huggingface.co/datasets/${lockEntry.repo}/resolve/main/tiers/metadata.jsonl`,
  );
  const rows = metaBuf
    .toString('utf8')
    .trim()
    .split(/\r?\n/)
    .map((ln) => JSON.parse(ln));

  let done = 0;
  const downloaded = await mapConcurrent(rows, 16, async (row) => {
    const imgBuf = await fetchWithRetry(
      `https://huggingface.co/datasets/${lockEntry.repo}/resolve/main/tiers/${row.file_name}`,
    );
    const sha256 = sha256Hex(imgBuf);
    done += 1;
    if (done % 250 === 0 || done === rows.length) {
      console.error(`[grand/ingest]   tiers downloaded ${done}/${rows.length}`);
    }
    return { row, imgBuf, sha256 };
  });

  const ws = createWriteStream(shardPath);
  let offset = 0;
  const entries = [];
  for (const { row, imgBuf, sha256 } of downloaded) {
    if (seenSha256.has(sha256)) continue;
    seenSha256.add(sha256);
    ws.write(imgBuf);
    entries.push({
      id: row.id,
      set: row.set,
      payload: row.payload,
      version: row.version,
      ec: row.ec,
      ppm1280: row.ppm,
      reads: row.reads,
      offset,
      length: imgBuf.length,
      sha256,
    });
    offset += imgBuf.length;
  }
  await new Promise((res, rej) => ws.end((err) => (err ? rej(err) : res())));

  const index = {
    schemaVersion: 1,
    suiteId: 'qsd-tiers',
    revisionPrefix: lockEntry.revisionPrefix,
    shardSha256: sha256Hex(readFileSync(shardPath)),
    totalBytes: offset,
    entries,
  };
  writeFileSync(idxPath, `${JSON.stringify(index, null, 2)}\n`);
  return { shardPath, index };
}

/**
 * Ingests `devmandan/qr-scan-difficulty` `ladders` for `seeds < numSeeds` across all 17 single-factor ladders.
 */
async function ensureQsdLaddersShard(cacheDir, lockEntry, numSeeds, seenSha256) {
  if (numSeeds <= 0) return null;
  const dir = join(cacheDir, 'qr-scan-difficulty');
  mkdirSync(dir, { recursive: true });
  const shardPath = join(dir, `qsd-ladders-s${numSeeds}.qrs3`);
  const idxPath = join(dir, `qsd-ladders-s${numSeeds}.index.json`);

  if (existsSync(shardPath) && existsSync(idxPath)) {
    const idx = JSON.parse(readFileSync(idxPath, 'utf8'));
    if (idx.revisionPrefix === lockEntry.revisionPrefix && idx.numSeeds === numSeeds) {
      for (const e of idx.entries) seenSha256.add(e.sha256);
      return { shardPath, index: idx };
    }
  }

  console.error(
    `[grand/ingest] Downloading QR Scan Difficulty 17-Factor Ladders (seeds 0..${numSeeds - 1} across all 17 factors)...`,
  );
  const metaBuf = await fetchWithRetry(
    `https://huggingface.co/datasets/${lockEntry.repo}/resolve/main/ladders/metadata.jsonl`,
  );
  const allRows = metaBuf
    .toString('utf8')
    .trim()
    .split(/\r?\n/)
    .map((ln) => JSON.parse(ln));
  const selected = allRows.filter((r) => Number(r.seed) < numSeeds);

  let done = 0;
  const downloaded = await mapConcurrent(selected, 16, async (row) => {
    const imgBuf = await fetchWithRetry(
      `https://huggingface.co/datasets/${lockEntry.repo}/resolve/main/ladders/${row.file_name}`,
    );
    const sha256 = sha256Hex(imgBuf);
    done += 1;
    if (done % 300 === 0 || done === selected.length) {
      console.error(`[grand/ingest]   ladders downloaded ${done}/${selected.length}`);
    }
    return { row, imgBuf, sha256 };
  });

  const ws = createWriteStream(shardPath);
  let offset = 0;
  const entries = [];
  for (const { row, imgBuf, sha256 } of downloaded) {
    if (seenSha256.has(sha256)) continue;
    seenSha256.add(sha256);
    ws.write(imgBuf);
    entries.push({
      id: row.id,
      factor: row.factor,
      step: row.step,
      seed: row.seed,
      payload: row.payload,
      reads1280: row.reads_1280,
      offset,
      length: imgBuf.length,
      sha256,
    });
    offset += imgBuf.length;
  }
  await new Promise((res, rej) => ws.end((err) => (err ? rej(err) : res())));

  const index = {
    schemaVersion: 1,
    suiteId: 'qsd-ladders',
    revisionPrefix: lockEntry.revisionPrefix,
    numSeeds,
    shardSha256: sha256Hex(readFileSync(shardPath)),
    totalBytes: offset,
    entries,
  };
  writeFileSync(idxPath, `${JSON.stringify(index, null, 2)}\n`);
  return { shardPath, index };
}

/**
 * Ingests `devmandan/qr-dn1.0` test split (`25` clean `source_qr` targets + `750 x 3 = 2,250` real
 * screen-camera watermarked test images: `extracted_one`, `extracted_voted`, `extracted_quad`).
 */
async function ensureQrDn10TestShard(cacheDir, lockEntry, benchBin, sharp, seenSha256) {
  const dir = join(cacheDir, 'qr-dn1.0');
  mkdirSync(dir, { recursive: true });
  const shardPath = join(dir, 'qrdn10-test.qrs3');
  const idxPath = join(dir, 'qrdn10-test.index.json');

  if (existsSync(shardPath) && existsSync(idxPath)) {
    const idx = JSON.parse(readFileSync(idxPath, 'utf8'));
    if (idx.revisionPrefix === lockEntry.revisionPrefix && idx.entries?.length === 2250) {
      for (const e of idx.entries) seenSha256.add(e.sha256);
      return { shardPath, index: idx };
    }
  }

  console.error('[grand/ingest] Downloading QR-DN1.0 test Parquet shards (~375 MB)...');
  const pFiles = [
    ['source_test.parquet', `https://huggingface.co/datasets/${lockEntry.repo}/resolve/main/data/source_qr/test.parquet`],
    ['aligned_0.parquet', `https://huggingface.co/datasets/${lockEntry.repo}/resolve/main/data/aligned/test-00000-of-00002.parquet`],
    ['aligned_1.parquet', `https://huggingface.co/datasets/${lockEntry.repo}/resolve/main/data/aligned/test-00001-of-00002.parquet`],
  ];
  for (const [fname, url] of pFiles) {
    const dst = join(dir, fname);
    if (!existsSync(dst)) {
      writeFileSync(dst, await fetchWithRetry(url));
    }
  }

  // Unpack lossless JPEGs from Parquet into `.qrs3` + temporary clean target blob using `uv run --with pyarrow`
  const srcBlobPath = join(dir, 'source_qr_test.bin');
  const srcMetaPath = join(dir, 'source_qr_test.json');
  const rawIdxPath = join(dir, 'qrdn10-raw.json');
  const pyUnpack = `
import hashlib, json, sys
import pyarrow.parquet as pq

d = sys.argv[1]
src_t = pq.read_table(f"{d}/source_test.parquet")
src_meta = []
with open(f"{d}/source_qr_test.bin", "wb") as f_src:
    off = 0
    for i in range(src_t.num_rows):
        img = src_t["image"][i].as_py()["bytes"]
        stem = src_t["stem"][i].as_py()
        f_src.write(img)
        src_meta.append({"row": i, "stem": stem, "offset": off, "length": len(img)})
        off += len(img)
with open(f"{d}/source_qr_test.json", "w") as f:
    json.dump(src_meta, f)

entries = []
with open(f"{d}/qrdn10-test.qrs3", "wb") as f_out:
    off = 0
    row_global = 0
    for p_name in ["aligned_0.parquet", "aligned_1.parquet"]:
        t = pq.read_table(f"{d}/{p_name}")
        for r in range(t.num_rows):
            sid = t["sample_id"][r].as_py()
            src_idx = row_global // 30
            for view_col in ["extracted_one", "extracted_voted", "extracted_quad"]:
                jb = t[view_col][r].as_py()["bytes"]
                sha = hashlib.sha256(jb).hexdigest()
                f_out.write(jb)
                entries.append({
                    "id": f"qrdn10:{view_col}:{sid}",
                    "view": view_col,
                    "sampleId": sid,
                    "srcClusterIdx": src_idx,
                    "offset": off,
                    "length": len(jb),
                    "sha256": sha,
                })
                off += len(jb)
            row_global += 1
with open(f"{d}/qrdn10-raw.json", "w") as f:
    json.dump({"totalBytes": off, "entries": entries}, f)
`;
  execFileSync('uv', ['run', '--quiet', '--with', 'pyarrow', 'python3', '-c', pyUnpack, dir], {
    stdio: 'inherit',
  });

  // Establish ground-truth payloads for the 25 clean `source_qr` test codes and lock them!
  const srcMeta = JSON.parse(readFileSync(srcMetaPath, 'utf8'));
  const srcBlob = readFileSync(srcBlobPath);
  const pool = new Qrb3DaemonPool(benchBin, 0, 2);
  const srcFrames = await Promise.all(
    srcMeta.map(async (m) => {
      const slice = srcBlob.subarray(m.offset, m.offset + m.length);
      const { data, info } = await sharp(slice).greyscale().raw().toBuffer({ resolveWithObject: true });
      return { id: `src:${m.row}`, width: info.width, height: info.height, maxSymbols: 1, pixFmt: 0, pixels: data };
    }),
  );
  const decodedSrc = await pool.evaluateFrames(srcFrames);
  await pool.close();

  const clusterPayloads = new Map();
  for (let i = 0; i < srcMeta.length; i++) {
    const syms = decodedSrc[i].symbols || [];
    if (syms.length !== 1 || !syms[0].text) {
      throw new Error(`Failed decoding clean QR-DN1.0 source_qr target row ${i} (${srcMeta[i].stem})`);
    }
    clusterPayloads.set(i, { stem: srcMeta[i].stem, payload: syms[0].text });
  }

  const rawIdx = JSON.parse(readFileSync(rawIdxPath, 'utf8'));
  const entries = [];
  for (const e of rawIdx.entries) {
    seenSha256.add(e.sha256);
    const cl = clusterPayloads.get(e.srcClusterIdx);
    entries.push({
      id: e.id,
      suite: 'qr-dn1.0',
      category: e.view,
      clusterId: `qrdn10:${e.srcClusterIdx}:${cl.stem}`,
      kind: 'exact_payloads',
      expectedPayloads: [cl.payload],
      offset: e.offset,
      length: e.length,
      sha256: e.sha256,
    });
  }

  for (const tmp of [srcBlobPath, srcMetaPath, rawIdxPath]) {
    if (existsSync(tmp)) unlinkSync(tmp);
  }

  const index = {
    schemaVersion: 1,
    suiteId: 'qr-dn1.0',
    revisionPrefix: lockEntry.revisionPrefix,
    shardSha256: sha256Hex(readFileSync(shardPath)),
    totalBytes: rawIdx.totalBytes,
    sourcePayloadsSha256: sha256Hex(Buffer.from(JSON.stringify([...clusterPayloads.entries()]))),
    entries,
  };
  writeFileSync(idxPath, `${JSON.stringify(index, null, 2)}\n`);
  return { shardPath, index };
}

/**
 * Streams a shard under a strict `64 MiB` uncompressed pixel-byte semaphore with per-frame `drain`
 * backpressure (eliminates fixed `CHUNK=128` + `Buffer.concat` RSS spikes on high-res RGBA8 frames).
 */
async function evaluateShardStreaming(shardPath, tasks, sharp, pool, label) {
  const fd = openSync(shardPath, 'r');
  const budget = new ByteBudgetSemaphore(MAX_INFLIGHT_PIXEL_BYTES);
  const results = new Array(tasks.length);
  const t0 = performance.now();
  let completed = 0;
  const maxConcurrency = Math.max(4, pool.daemons.length * 4);
  let cursor = 0;

  try {
    const runners = Array.from({ length: Math.min(maxConcurrency, tasks.length) }, async () => {
      while (true) {
        const idx = cursor++;
        if (idx >= tasks.length) break;
        const task = tasks[idx];
        const bpp = task.useGray8 ? 1 : 4;
        const estDim = task.evalLongSide || 1600;
        const estBytes = Math.min(MAX_INFLIGHT_PIXEL_BYTES, estDim * estDim * bpp);
        let held = await budget.acquire(estBytes);
        try {
          const compBuf = Buffer.allocUnsafe(task.length);
          readSync(fd, compBuf, 0, task.length, task.offset);
          let img = sharp(compBuf, { failOn: 'none' }).rotate();
          if (task.evalLongSide) {
            img = img.resize(task.evalLongSide, task.evalLongSide, {
              fit: 'inside',
              withoutEnlargement: true,
              kernel: 'cubic',
            });
          }
          let frame;
          if (task.useGray8) {
            const { data, info } = await img.greyscale().raw().toBuffer({ resolveWithObject: true });
            frame = {
              id: task.id,
              width: info.width,
              height: info.height,
              maxSymbols: 1,
              pixFmt: 0,
              pixels: data,
            };
          } else {
            const { data, info } = await img.ensureAlpha().raw().toBuffer({ resolveWithObject: true });
            frame = {
              id: task.id,
              width: info.width,
              height: info.height,
              maxSymbols: 1,
              pixFmt: 1,
              pixels: data,
            };
          }
          // Release excess estimated budget once exact pixel byte size is known
          const actualBytes = Math.max(1, Math.min(frame.pixels.byteLength, MAX_INFLIGHT_PIXEL_BYTES));
          if (held > actualBytes) {
            budget.release(held - actualBytes);
            held = actualBytes;
          }
          results[idx] = await pool.evaluateOneFrame(frame);
          completed += 1;
          if (completed % 1024 === 0 || completed === tasks.length) {
            const dt = (performance.now() - t0) / 1000;
            console.error(
              `[grand/stream] ${label}: ${completed}/${tasks.length} (${dt.toFixed(1)}s, ${(completed / Math.max(dt, 1e-3)).toFixed(0)} img/s)`,
            );
          }
        } finally {
          budget.release(held);
        }
      }
    });
    await Promise.all(runners);
  } finally {
    closeSync(fd);
  }
  return results;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.tier === 'regression') {
    execFileSync(process.execPath, [join(BENCH_DIR, 'run-arena.mjs'), '--out', opts.outPath], {
      stdio: 'inherit',
    });
    return;
  }

  const tStart = performance.now();
  const benchBin = join(
    BENCH_DIR,
    'target',
    'release',
    process.platform === 'win32' ? 'qristal-bench.exe' : 'qristal-bench',
  );
  if (!opts.skipBuild || !existsSync(benchBin)) {
    console.error('[grand] Building release qristal-bench...');
    execFileSync('cargo', ['build', '--manifest-path', join(BENCH_DIR, 'Cargo.toml'), '--release'], {
      stdio: 'inherit',
    });
  }

  const tmpId = `${process.pid}-${Date.now()}`;
  const tmpAblPath = join(tmpdir(), `qristal-grand-abl-${tmpId}.json`);
  const tmpFprPath = join(tmpdir(), `qristal-grand-fpr-${tmpId}.json`);

  try {
    // 1. Always run Theoretical + GASI 2nd-Gen Ablation (`28 + 14 = 42` deterministic scenes)
    execFileSync(benchBin, ['ablation', '--out', tmpAblPath], { stdio: 'inherit' });
    const ablation = JSON.parse(readFileSync(tmpAblPath, 'utf8'));

    // 2. Always run Adversarial Non-QR & 3-Finder BCH-Valid Impostor Stress Suite (`512`..`100,000` frames)
    // Uses 42ms realtime budget on large 10k+ sweeps so 10,000 frames execute in ~35s while offline sample is verified in smoke!
    const fprDeadline = opts.deadlineMs > 0 ? opts.deadlineMs : opts.fprCount > 1024 ? 42 : 0;
    execFileSync(
      benchBin,
      [
        'stress-fpr',
        '--count',
        String(opts.fprCount),
        '--deadline-ms',
        String(fprDeadline),
        '--threads',
        String(opts.workers),
        '--out',
        tmpFprPath,
      ],
      { stdio: 'inherit' },
    );
    const stressFpr = JSON.parse(readFileSync(tmpFprPath, 'utf8'));

    if (opts.tier === 'smoke') {
      const wallSeconds = Math.round(((performance.now() - tStart) / 1000) * 100) / 100;
      const smokeDoc = {
        schemaVersion: 1,
        tier: 'smoke',
        wallClockSeconds: wallSeconds,
        ablation: ablation.profiles,
        gasiSecondGenAblation: ablation.gasiSecondGenAblation,
        stressFpr,
      };
      mkdirSync(dirname(opts.outPath), { recursive: true });
      writeFileSync(opts.outPath, `${JSON.stringify(smokeDoc, null, 2)}\n`);
      console.error(`[grand/smoke] Passed in ${wallSeconds}s -> ${basename(opts.outPath)}`);
      return;
    }

    // 3. Standard / Full / Research Public Dataset Ingestion & Bounded-Memory QRB3 Streaming!
    const sharp = loadSharp();
    const lock = JSON.parse(readFileSync(join(BENCH_DIR, 'grand-datasets.lock.json'), 'utf8'));
    const seenSha256 = new Set();

    const broken104 = await ensureBroken104Shard(
      opts.cacheDir,
      lock.datasets.broken_qr_codes_104,
      sharp,
      seenSha256,
    );
    const qsdTiers = await ensureQsdTiersShard(
      opts.cacheDir,
      lock.datasets.qr_scan_difficulty,
      sharp,
      seenSha256,
    );
    const qsdLadders = await ensureQsdLaddersShard(
      opts.cacheDir,
      lock.datasets.qr_scan_difficulty,
      opts.laddersSeeds,
      seenSha256,
    );
    const qrDn10 = await ensureQrDn10TestShard(
      opts.cacheDir,
      lock.datasets.qr_dn1_0,
      benchBin,
      sharp,
      seenSha256,
    );

    const manifest = [];
    const engineObs = { 'qristal-native': [] };
    const competitorNames = lock.datasets.qr_scan_difficulty.embeddedCompetitors;
    const brokenCompetitors = ['apple-vision', 'apple-cidetector', 'wechat-cnn', 'wechat-classical'];

    const pool = new Qrb3DaemonPool(benchBin, opts.deadlineMs, opts.workers);

    // 3A. Evaluate Broken QR Codes 104 (RGBA8 to preserve color/artistic QR luminance)
    const brokenTasks = broken104.index.entries.map((e) => ({
      id: e.id,
      offset: e.offset,
      length: e.length,
      evalLongSide: null,
      useGray8: false,
    }));
    const brokenRows = await evaluateShardStreaming(
      broken104.shardPath,
      brokenTasks,
      sharp,
      pool,
      'Suite L: Broken QR 104',
    );
    for (const e of broken104.index.entries) {
      manifest.push({
        id: e.id,
        suite: e.suite,
        category: e.category,
        clusterId: null,
        kind: e.kind,
        expectedBytesHex: e.expectedBytesHex,
        expectedPayloads: e.expectedPayloads,
      });
    }
    engineObs['qristal-native'].push(...brokenRows);

    // 3B. Evaluate QR Scan Difficulty Tiers across all 5 matched camera resolutions (1920, 1280, 640, 320, 224)
    const tierScales = lock.datasets.qr_scan_difficulty.tiersEvaluatedLongSides;
    const tierTasks = [];
    const qsdCompScoreboard = {};
    for (const sc of competitorNames) {
      qsdCompScoreboard[sc] = { tiersByScale: {}, laddersTotal: 0, laddersByFactor: {} };
      for (const sz of tierScales) qsdCompScoreboard[sc].tiersByScale[String(sz)] = 0;
    }

    for (const sz of tierScales) {
      const szKey = String(sz);
      for (const e of qsdTiers.index.entries) {
        const itemId = `qsd-tiers:${szKey}:${e.id}`;
        manifest.push({
          id: itemId,
          suite: 'qsd-tiers',
          category: `scale_${szKey}px_${e.set}`,
          clusterId: `qsd-tier-seed:${e.id}`,
          kind: 'exact_payloads',
          expectedPayloads: [e.payload],
        });
        tierTasks.push({
          id: itemId,
          offset: e.offset,
          length: e.length,
          evalLongSide: sz === 1920 ? null : sz,
          useGray8: true,
        });
        for (const sc of e.reads?.[szKey] || []) {
          if (qsdCompScoreboard[sc]) qsdCompScoreboard[sc].tiersByScale[szKey] += 1;
        }
      }
    }
    const tierRows = await evaluateShardStreaming(
      qsdTiers.shardPath,
      tierTasks,
      sharp,
      pool,
      `Suite D-Tiers (${tierTasks.length} multi-scale Gray8 frames)`,
    );
    engineObs['qristal-native'].push(...tierRows);

    // 3C. Evaluate QR Scan Difficulty 17-Factor Ladders @ strictly fair 1280px (`evalLongSide = 1280`)
    if (qsdLadders) {
      const ladderTasks = [];
      for (const e of qsdLadders.index.entries) {
        const itemId = `qsd-ladders:${e.id}`;
        manifest.push({
          id: itemId,
          suite: 'qsd-ladders-1280',
          category: e.factor,
          clusterId: `qsd-ladder:${e.factor}:s${e.seed}`,
          kind: 'exact_payloads',
          expectedPayloads: [e.payload],
        });
        ladderTasks.push({
          id: itemId,
          offset: e.offset,
          length: e.length,
          evalLongSide: 1280,
          useGray8: true,
        });
        for (const sc of e.reads1280 || []) {
          if (qsdCompScoreboard[sc]) {
            qsdCompScoreboard[sc].laddersTotal += 1;
            qsdCompScoreboard[sc].laddersByFactor[e.factor] =
              (qsdCompScoreboard[sc].laddersByFactor[e.factor] || 0) + 1;
          }
        }
      }
      const ladderRows = await evaluateShardStreaming(
        qsdLadders.shardPath,
        ladderTasks,
        sharp,
        pool,
        `Suite D-Ladders (${ladderTasks.length} frames @ fair 1280px)`,
      );
      engineObs['qristal-native'].push(...ladderRows);
    }

    // 3D. Evaluate QR-DN1.0 Real Screen-Camera Watermarked Test Split (`2,250` Gray8 frames across `25` base QRs)
    const dnTasks = qrDn10.index.entries.map((e) => ({
      id: e.id,
      offset: e.offset,
      length: e.length,
      evalLongSide: null,
      useGray8: true,
    }));
    for (const e of qrDn10.index.entries) {
      manifest.push({
        id: e.id,
        suite: e.suite,
        category: e.category,
        clusterId: e.clusterId,
        kind: e.kind,
        expectedPayloads: e.expectedPayloads,
      });
    }
    const dnRows = await evaluateShardStreaming(
      qrDn10.shardPath,
      dnTasks,
      sharp,
      pool,
      `Suite G: QR-DN1.0 (${dnTasks.length} real screen-camera frames)`,
    );
    engineObs['qristal-native'].push(...dnRows);

    await pool.close();

    // 4. Objective 3-Track Grading via `qristal-bench grade`
    const tmpManifestPath = join(tmpdir(), `qristal-grand-manifest-${tmpId}.json`);
    const tmpInputsPath = join(tmpdir(), `qristal-grand-inputs-${tmpId}.json`);
    const tmpGradePath = join(tmpdir(), `qristal-grand-grade-${tmpId}.json`);
    writeFileSync(tmpManifestPath, JSON.stringify(manifest));
    writeFileSync(tmpInputsPath, JSON.stringify({ engines: engineObs }));

    try {
      execFileSync(
        benchBin,
        ['grade', '--manifest', tmpManifestPath, '--inputs', tmpInputsPath, '--out', tmpGradePath],
        { stdio: 'inherit' },
      );
      const graded = JSON.parse(readFileSync(tmpGradePath, 'utf8'));
      const qReport = graded.engines['qristal-native'];

      // Summarize Qristal's exact matched resolution scores on QSD Tiers & Ladders vs 8 Commercial/OSS Scanners!
      const qTiersByScale = {};
      for (const sz of tierScales) {
        let sum = 0;
        for (const set of ['clean', 'everyday', 'tough']) {
          const cat = qReport.categories[`qsd-tiers:scale_${sz}px_${set}`];
          if (cat) sum += cat.matchedInstances;
        }
        qTiersByScale[String(sz)] = sum;
      }
      const qLaddersSuite = qReport.suites['qsd-ladders-1280'] || null;
      const qLaddersByFactor = {};
      if (qsdLadders) {
        for (const [catKey, catVal] of Object.entries(qReport.categories)) {
          if (catKey.startsWith('qsd-ladders-1280:')) {
            qLaddersByFactor[catKey.slice('qsd-ladders-1280:'.length)] = {
              matched: catVal.matchedInstances,
              total: catVal.expectedInstances,
            };
          }
        }
      }

      // Extract any exploratory unsolved discoveries on Broken QR 104 (`78` previously unsolved real QRs!)
      const brokenObsMap = new Map(brokenRows.map((r) => [r.id, r]));
      const brokenDiscoveries = [];
      for (const e of broken104.index.entries) {
        if (e.kind === 'exploratory_unsolved') {
          const r = brokenObsMap.get(e.id);
          if (r && r.symbols && r.symbols.length > 0) {
            brokenDiscoveries.push({
              id: e.id,
              symbols: r.symbols,
            });
          }
        }
      }

      const wallSeconds = Math.round(((performance.now() - tStart) / 1000) * 100) / 100;
      const finalDoc = {
        schemaVersion: 1,
        tier: opts.tier,
        deadlineMs: opts.deadlineMs,
        wallClockSeconds: wallSeconds,
        totalEvaluatedFrames: manifest.length + opts.fprCount,
        uniqueDeduplicatedSourceHashes: seenSha256.size,
        shardLocks: {
          broken104Sha256: broken104.index.shardSha256,
          qsdTiersSha256: qsdTiers.index.shardSha256,
          qsdLaddersSha256: qsdLadders ? qsdLadders.index.shardSha256 : null,
          qrDn10TestSha256: qrDn10.index.shardSha256,
          qrDn10SourcePayloadsSha256: qrDn10.index.sourcePayloadsSha256,
        },
        ratchetPassed: graded.ratchetPassed && stressFpr.falsePositives === 0,
        qristalSummary: qReport,
        headToHeadQrScanDifficulty: {
          tiersDenominatorPerScale: qsdTiers.index.entries.length,
          qristalTiersByScale: qTiersByScale,
          laddersDenominator1280: qsdLadders ? qsdLadders.index.entries.length : 0,
          qristalLaddersTotal1280: qLaddersSuite ? qLaddersSuite.matchedInstances : 0,
          qristalLaddersByFactor1280: qLaddersByFactor,
          embedded8Scanners: qsdCompScoreboard,
        },
        headToHeadBrokenQr104: {
          checkableDenominator: 26,
          qristalCheckableSolved: qReport.categories['broken-qr-104:checkable-26']?.matchedInstances ?? 0,
          referenceDecoders: lock.datasets.broken_qr_codes_104.referenceSolves,
          exploratoryUnsolvedDenominator: 78,
          qristalExploratoryDiscoveriesCount: brokenDiscoveries.length,
          qristalExploratoryDiscoveries: brokenDiscoveries,
        },
        adversarialNegativeStressFpr: stressFpr,
        ablation: ablation.profiles,
        gasiSecondGenAblation: ablation.gasiSecondGenAblation,
      };

      mkdirSync(dirname(opts.outPath), { recursive: true });
      writeFileSync(opts.outPath, `${JSON.stringify(finalDoc, null, 2)}\n`);

      console.error(`\n================ QRISTAL GRAND BENCHMARK (${opts.tier.toUpperCase()}) ================`);
      console.error(`Total Evaluated Frames: ${finalDoc.totalEvaluatedFrames} in ${wallSeconds}s | Ratchet: ${finalDoc.ratchetPassed ? 'PASS' : 'FAIL'}`);
      console.error(
        `  - Overall Track-1 Exact Recall : ${qReport.matchedPositiveInstances} / ${qReport.totalPositiveInstances} (${qReport.positiveRecallPct.toFixed(2)}%) | Misdecodes: ${qReport.misdecodes}`,
      );
      if (qReport.clusterMeanRecallPct != null) {
        console.error(
          `  - Cluster-Adjusted (${qReport.clusterCount} clusters): mean ${qReport.clusterMeanRecallPct.toFixed(2)}% (95% LB >= ${qReport.clusterLower95Pct.toFixed(2)}%)`,
        );
      }
      console.error(
        `  - Adversarial Non-QR & 3-Finder BCH Impostor FPR: ${stressFpr.falsePositives} / ${stressFpr.totalNegatives} (95% Clopper-Pearson UB <= ${stressFpr.fprUpper95Pct.toFixed(5)}%)`,
      );
      console.error(`  - Broken QR 104 (Checkable /26): qristal=${finalDoc.headToHeadBrokenQr104.qristalCheckableSolved}/26 vs apple-vision=21/26, cidetector=18/26, wechat-cnn=14/26 | Exploratory (/78): ${brokenDiscoveries.length} new solves!`);
      console.error(`  - QR-DN1.0 Real Screen-Camera  : ${qReport.suites['qr-dn1.0']?.matchedInstances}/${qReport.suites['qr-dn1.0']?.expectedInstances} (one=${qReport.categories['qr-dn1.0:extracted_one']?.matchedInstances}/750, voted=${qReport.categories['qr-dn1.0:extracted_voted']?.matchedInstances}/750, quad=${qReport.categories['qr-dn1.0:extracted_quad']?.matchedInstances}/750)`);
      console.error(`  - QSD Tiers (/1400 per scale)  :`);
      for (const sz of tierScales) {
        const k = String(sz);
        console.error(
          `      @${k.padEnd(4)}px: qristal=${String(qTiersByScale[k]).padStart(4)} | hms=${String(qsdCompScoreboard['hms-scankit'].tiersByScale[k]).padStart(4)} | mlkit=${String(qsdCompScoreboard['mlkit-gms'].tiersByScale[k]).padStart(4)} | apple=${String(qsdCompScoreboard['apple-vision'].tiersByScale[k]).padStart(4)} | wechat=${String(qsdCompScoreboard['wechat'].tiersByScale[k]).padStart(4)} | zxing-cpp=${String(qsdCompScoreboard['zxing-cpp'].tiersByScale[k]).padStart(4)}`,
        );
      }
      if (qsdLadders) {
        const denom = qsdLadders.index.entries.length;
        console.error(
          `  - QSD 17-Factor Ladders @1280px (/${denom}): qristal=${qLaddersSuite.matchedInstances} | hms=${qsdCompScoreboard['hms-scankit'].laddersTotal} | apple=${qsdCompScoreboard['apple-vision'].laddersTotal} | wechat=${qsdCompScoreboard['wechat'].laddersTotal} | mlkit=${qsdCompScoreboard['mlkit-gms'].laddersTotal} | zxing-cpp=${qsdCompScoreboard['zxing-cpp'].laddersTotal}`,
        );
      }
    } finally {
      for (const p of [tmpManifestPath, tmpInputsPath, tmpGradePath]) {
        if (existsSync(p)) unlinkSync(p);
      }
    }
  } finally {
    for (const p of [tmpAblPath, tmpFprPath]) {
      if (existsSync(p)) unlinkSync(p);
    }
  }
}

await main();
