import { parseDecodeWire, parseEncodeWire } from './wire.ts';
import type {
  QristalDecodeWireOutput,
  QristalEcLevel,
  QristalEncodeWireOutput,
} from './wire.ts';

export * from './wire.ts';
export { QristalWebGpuPreprocessor } from './webgpu.ts';

export interface QristalDecodeOptions {
  /**
   * Cooperative deadline in milliseconds. The call can run past this target.
   * With the bundled module this includes staging and copying the input.
   * Engine timings exclude the host transfer. A missing or zero value
   * selects bounded offline search.
   */
  deadlineMs?: number;
  /**
   * Maximum distinct QR symbols to decode (`1` = primary fast-path, `64..128` = dense multi-QR).
   * Default: `1`.
   */
  maxSymbols?: number;
  /**
   * Capture diagnostic samples and available stages for inspection.
   * Defaults to `false`.
   */
  withTrace?: boolean;
}

export interface QristalEncodeOptions {
  ecLevel?: QristalEcLevel;
  /** `0` or omitted = automatic minimal ISO version (`1..40`). */
  version?: number;
  /** `-1` or omitted = automatic 8-mask ISO penalty minimization (`0..7`). */
  mask?: number;
  emitUtf8Eci?: boolean;
}

interface QristalWasmExports {
  memory: WebAssembly.Memory;
  qristal_observation_policy?: () => number;
  qristal_rail_observation?: () => number;
  qristal_prepare_rgba(width: number, height: number): number;
  qristal_prepare_gray(width: number, height: number): number;
  qristal_decode(deadlineMs: number, maxSymbols: number, withTrace: number): number;
  qristal_decode_staged?: (deadlineMs: number, maxSymbols: number, withTrace: number) => number;
  qristal_request_abort?: () => void;
  qristal_prepare_input(len: number): number;
  qristal_encode(
    len: number,
    isRawBytes: number,
    ecLevel: number,
    version: number,
    mask: number,
    emitUtf8Eci: number
  ): number;
  qristal_result_ptr(): number;
  qristal_result_len(): number;
}

const EC_TO_CODE: Record<QristalEcLevel, number> = {
  L: 0,
  M: 1,
  Q: 2,
  H: 3,
};

const UTF8_ENCODER = new TextEncoder();

async function loadDefaultWasmBytes(customUrlOrBytes?: URL | string | BufferSource): Promise<BufferSource> {
  if (customUrlOrBytes && typeof customUrlOrBytes !== 'string' && !(customUrlOrBytes instanceof URL)) {
    return customUrlOrBytes;
  }
  const wasmUrl =
    customUrlOrBytes instanceof URL
      ? customUrlOrBytes
      : typeof customUrlOrBytes === 'string'
        ? new URL(customUrlOrBytes, import.meta.url)
        : new URL('../wasm/qristal_wasm.wasm', import.meta.url);

  // Node.js / Vitest `file:` fast-path without `fetch` file-scheme or browser bundler issues
  if (wasmUrl.protocol === 'file:') {
    const fsSpec = 'node:' + 'fs/promises';
    const urlSpec = 'node:' + 'url';
    const { readFile } = (await import(/* @vite-ignore */ fsSpec)) as {
      readFile(path: string): Promise<Uint8Array>;
    };
    const { fileURLToPath } = (await import(/* @vite-ignore */ urlSpec)) as {
      fileURLToPath(u: URL): string;
    };
    const buf = await readFile(fileURLToPath(wasmUrl));
    const copy = new Uint8Array(buf.byteLength);
    copy.set(buf);
    return copy;
  }

  const resp = await fetch(wasmUrl);
  if (!resp.ok) {
    throw new Error(`Failed to fetch qristal_wasm.wasm (${resp.status})`);
  }
  return resp.arrayBuffer();
}

export class QristalWebEngine {
  private readonly exports: QristalWasmExports;

  private constructor(exports: QristalWasmExports) {
    this.exports = exports;
  }

  /** The policy of the loaded module. Earlier binaries do not report this. */
  get observationPolicy(): 'analytic' | 'adaptive' | undefined {
    const id = this.exports.qristal_observation_policy?.();
    if (id === undefined) return undefined;
    if (id === 0) return 'analytic';
    if (id === 1) return 'adaptive';
    throw new Error('Unrecognized qristal observation policy');
  }

  /** Identifies the optional clipped-exposure trial independently of lattice weights. */
  get railObservation(): boolean {
    return this.exports.qristal_rail_observation?.() === 1;
  }

  static async create(wasmSource?: URL | string | BufferSource): Promise<QristalWebEngine> {
    const bytes = await loadDefaultWasmBytes(wasmSource);
    const imports = {
      qristal_env: {
        qristal_host_now_us: () =>
          (typeof performance !== 'undefined' ? performance.now() : Date.now()) * 1000.0,
      },
    };
    const { instance } = await WebAssembly.instantiate(bytes, imports);
    return new QristalWebEngine(instance.exports as unknown as QristalWasmExports);
  }

  /**
   * Decodes an `RGBA8` frame (`width * height * 4` bytes) through the resident Wasm reader.
   */
  decodeRgba(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number,
    options: QristalDecodeOptions = {}
  ): QristalDecodeWireOutput {
    const expected = width * height * 4;
    if (width <= 0 || height <= 0 || rgba.length < expected) {
      throw new Error(`Invalid RGBA8 buffer length (${rgba.length} < ${expected})`);
    }
    const ptr = this.exports.qristal_prepare_rgba(width, height);
    if (!ptr) {
      throw new Error(`qristal_prepare_rgba(${width}, ${height}) failed`);
    }
    new Uint8Array(this.exports.memory.buffer, ptr, expected).set(
      rgba.length === expected ? rgba : rgba.subarray(0, expected)
    );
    return this.runDecode(options);
  }

  /**
   * Decodes a `Gray8` luma frame (`width * height` bytes) through the resident Wasm reader.
   */
  decodeGray(
    gray: Uint8Array,
    width: number,
    height: number,
    options: QristalDecodeOptions = {}
  ): QristalDecodeWireOutput {
    const expected = width * height;
    if (width <= 0 || height <= 0 || gray.length < expected) {
      throw new Error(`Invalid Gray8 buffer length (${gray.length} < ${expected})`);
    }
    const ptr = this.exports.qristal_prepare_gray(width, height);
    if (!ptr) {
      throw new Error(`qristal_prepare_gray(${width}, ${height}) failed`);
    }
    new Uint8Array(this.exports.memory.buffer, ptr, expected).set(
      gray.length === expected ? gray : gray.subarray(0, expected)
    );
    return this.runDecode(options);
  }

  private runDecode(options: QristalDecodeOptions): QristalDecodeWireOutput {
    const deadlineMs = Math.max(0, Math.round(options.deadlineMs ?? 0));
    const maxSymbols = Math.max(1, Math.round(options.maxSymbols ?? 1));
    const withTrace = options.withTrace ? 1 : 0;

    // The raw ABI permits arbitrarily delayed reuse after prepare. Only
    // synchronous staging is charged, and older modules retain their ABI.
    const decode = this.exports.qristal_decode_staged ?? this.exports.qristal_decode;
    const len = decode(deadlineMs, maxSymbols, withTrace);
    const ptr = this.exports.qristal_result_ptr();
    return parseDecodeWire(this.exports.memory.buffer, ptr, len);
  }

  /**
   * Signals cooperative cancellation. Each new synchronous decode resets the flag.
   * A callback queued on the same JS thread cannot preempt a running decode.
   */
  requestAbort(): void {
    this.exports.qristal_request_abort?.();
  }

  /**
   * Encodes a UTF-8 string or raw `Uint8Array` into an ISO/IEC 18004 QR matrix (`V1..V40`).
   */
  encode(input: string | Uint8Array, options: QristalEncodeOptions = {}): QristalEncodeWireOutput {
    const isRaw = input instanceof Uint8Array;
    const payload = isRaw ? input : UTF8_ENCODER.encode(input);
    const inPtr = this.exports.qristal_prepare_input(payload.length);
    if (!inPtr && payload.length > 0) {
      throw new Error(`Payload length ${payload.length} exceeds QR capacity`);
    }
    if (payload.length > 0) {
      new Uint8Array(this.exports.memory.buffer, inPtr, payload.length).set(payload);
    }
    const ecCode = EC_TO_CODE[options.ecLevel ?? 'M'] ?? 1;
    const ver = options.version && options.version >= 1 && options.version <= 40 ? options.version : 0;
    const mask =
      options.mask !== undefined && options.mask >= 0 && options.mask <= 7 ? options.mask : -1;
    const emitEci = options.emitUtf8Eci ? 1 : 0;

    const outLen = this.exports.qristal_encode(
      payload.length,
      isRaw ? 1 : 0,
      ecCode,
      ver,
      mask,
      emitEci
    );
    const outPtr = this.exports.qristal_result_ptr();
    return parseEncodeWire(this.exports.memory.buffer, outPtr, outLen);
  }
}

let sharedEnginePromise: Promise<QristalWebEngine> | null = null;

export function getSharedQristalEngine(
  wasmSource?: URL | string | BufferSource
): Promise<QristalWebEngine> {
  if (!sharedEnginePromise) {
    sharedEnginePromise = QristalWebEngine.create(wasmSource);
  }
  return sharedEnginePromise;
}
