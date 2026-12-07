export type QristalEcLevel = 'L' | 'M' | 'Q' | 'H';

export interface QristalPoint {
  x: number;
  y: number;
}

export interface QristalRsBlockTrace {
  blockIndex: number;
  totalCodewords: number;
  dataCodewords: number;
  ecCodewords: number;
  correctedErrors: number;
  success: boolean;
  method: string;
}

export interface QristalSegmentTrace {
  mode: string;
  characterCount: number;
  bitOffset: number;
  bitLength: number;
  eciDesignator: number | null;
  resolvedCharset: string | null;
  rawBytes: Uint8Array;
  text: string;
}

export interface QristalDecodedSymbol {
  text: string;
  rawBytes: Uint8Array;
  dataCodewords: Uint8Array;
  version: number;
  ecLevel: QristalEcLevel;
  mask: number;
  formatErrors: number;
  rsErrorsCorrected: number;
  fnc1FirstPosition: boolean;
  fnc1SecondIndicator: string | null;
  structuredAppend: {
    symbolIndex: number;
    totalSymbols: number;
    parity: number;
  } | null;
  corners: [QristalPoint, QristalPoint, QristalPoint, QristalPoint];
  channel: string;
  rsBlocks: QristalRsBlockTrace[];
  segments: QristalSegmentTrace[];
}

export interface QristalFrameConditionTrace {
  width: number;
  height: number;
  minLuma: number;
  maxLuma: number;
  meanLuma: number;
  shadowGradient: number;
  anisotropy: number;
  isStructuredCandidate: boolean;
  histogram: Uint32Array;
  grayscale: Uint8Array;
  binary: Uint8Array;
  threshold: Float32Array;
}

export interface QristalFinderTrace {
  center: QristalPoint;
  size: number;
  score: number;
  polarity: number;
  corners: QristalPoint[];
}

export interface QristalManifoldTrace {
  version: number;
  qrSize: number;
  outputSize: number;
  contentOffset: number;
  modulePitch: number;
  homography: Float64Array;
  k1: number;
  cylKappa: number;
  gridN: number;
  controlCoords: Float32Array;
  corners: [QristalPoint, QristalPoint, QristalPoint, QristalPoint];
  alignmentSource: QristalPoint | null;
  alignmentRectified: QristalPoint | null;
}

export interface QristalTimingsUs {
  conditionUs: number;
  finderUs: number;
  manifoldUs: number;
  warpUs: number;
  sampleUs: number;
  decodeUs: number;
  totalUs: number;
}

export interface QristalTraceSnapshot {
  conditioned: QristalFrameConditionTrace | null;
  winningChannel: string;
  finders: QristalFinderTrace[];
  manifold: QristalManifoldTrace | null;
  rectifiedSize: number;
  rectifiedGray: Uint8Array;
  qrSize: number;
  softLlr: Float32Array;
  triState: Int8Array;
  unmaskedBits: Uint8Array;
  formatEcLevel: number | null;
  formatMask: number | null;
  formatErrors: number | null;
  versionDecoded: number | null;
  rsBlocks: QristalRsBlockTrace[];
  segments: QristalSegmentTrace[];
}

export interface QristalDecodeWireOutput {
  symbols: QristalDecodedSymbol[];
  hypothesisEvaluations: number;
  timings: QristalTimingsUs;
  trace: QristalTraceSnapshot | null;
}

export interface QristalEncodeWireOutput {
  version: number;
  ecLevel: QristalEcLevel;
  mask: number;
  size: number;
  modules: Uint8Array;
  penaltyScore: number;
}

const EC_NAMES: readonly QristalEcLevel[] = ['L', 'M', 'Q', 'H'];
const UTF8_DECODER = new TextDecoder();

class WireReader {
  private readonly view: DataView;
  private readonly u8buf: Uint8Array;
  private pos = 0;

  constructor(buffer: ArrayBufferLike, byteOffset: number, byteLength: number) {
    this.view = new DataView(buffer, byteOffset, byteLength);
    this.u8buf = new Uint8Array(buffer, byteOffset, byteLength);
  }

  u8(): number {
    const v = this.view.getUint8(this.pos);
    this.pos += 1;
    return v;
  }

  u32(): number {
    const v = this.view.getUint32(this.pos, true);
    this.pos += 4;
    return v;
  }

  f32(): number {
    const v = this.view.getFloat32(this.pos, true);
    this.pos += 4;
    return v;
  }

  f64(): number {
    const v = this.view.getFloat64(this.pos, true);
    this.pos += 8;
    return v;
  }

  bytesCopy(): Uint8Array {
    const len = this.u32();
    const out = this.u8buf.slice(this.pos, this.pos + len);
    this.pos += len;
    return out;
  }

  str(): string {
    const len = this.u32();
    const s = UTF8_DECODER.decode(this.u8buf.subarray(this.pos, this.pos + len));
    this.pos += len;
    return s;
  }

  f32Array(): Float32Array {
    const count = this.u32();
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = this.f32();
    }
    return out;
  }

  corners4(): [QristalPoint, QristalPoint, QristalPoint, QristalPoint] {
    return [
      { x: this.f64(), y: this.f64() },
      { x: this.f64(), y: this.f64() },
      { x: this.f64(), y: this.f64() },
      { x: this.f64(), y: this.f64() },
    ];
  }

  rsBlocks(): QristalRsBlockTrace[] {
    const count = this.u32();
    const list: QristalRsBlockTrace[] = [];
    for (let i = 0; i < count; i++) {
      list.push({
        blockIndex: this.u32(),
        totalCodewords: this.u32(),
        dataCodewords: this.u32(),
        ecCodewords: this.u32(),
        correctedErrors: this.u32(),
        success: this.u8() !== 0,
        method: this.str(),
      });
    }
    return list;
  }

  segments(): QristalSegmentTrace[] {
    const count = this.u32();
    const list: QristalSegmentTrace[] = [];
    for (let i = 0; i < count; i++) {
      const mode = this.str();
      const characterCount = this.u32();
      const bitOffset = this.u32();
      const bitLength = this.u32();
      const hasEci = this.u8() !== 0;
      const eciVal = this.u32();
      const cs = this.str();
      const rawBytes = this.bytesCopy();
      const text = this.str();
      list.push({
        mode,
        characterCount,
        bitOffset,
        bitLength,
        eciDesignator: hasEci ? eciVal : null,
        resolvedCharset: cs.length > 0 ? cs : null,
        rawBytes,
        text,
      });
    }
    return list;
  }
}

export function parseDecodeWire(
  buffer: ArrayBufferLike,
  byteOffset: number,
  byteLength: number
): QristalDecodeWireOutput {
  if (byteLength < 64) {
    return {
      symbols: [],
      hypothesisEvaluations: 0,
      timings: {
        conditionUs: 0,
        finderUs: 0,
        manifoldUs: 0,
        warpUs: 0,
        sampleUs: 0,
        decodeUs: 0,
        totalUs: 0,
      },
      trace: null,
    };
  }

  const r = new WireReader(buffer, byteOffset, byteLength);
  const m0 = r.u8();
  const m1 = r.u8();
  const m2 = r.u8();
  const m3 = r.u8();
  if (m0 !== 0x51 || m1 !== 0x52 || m2 !== 0x53 || m3 !== 0x31) {
    throw new Error('Invalid QRS1 binary wire header');
  }

  const symbolCount = r.u32();
  const hypothesisEvaluations = r.u32();
  const timings: QristalTimingsUs = {
    conditionUs: r.f64(),
    finderUs: r.f64(),
    manifoldUs: r.f64(),
    warpUs: r.f64(),
    sampleUs: r.f64(),
    decodeUs: r.f64(),
    totalUs: r.f64(),
  };
  const hasTrace = r.u8() !== 0;
  r.u8();
  r.u8();
  r.u8();

  const symbols: QristalDecodedSymbol[] = [];
  for (let i = 0; i < symbolCount; i++) {
    const version = r.u8();
    const ecLevel = EC_NAMES[r.u8() & 3] ?? 'M';
    const mask = r.u8();
    const formatErrors = r.u8();
    const rsErrorsCorrected = r.u32();
    const fnc1FirstPosition = r.u8() !== 0;
    const hasSa = r.u8() !== 0;
    const saIndex = r.u8();
    const saTotal = r.u8();
    const saParity = r.u8();
    const corners = r.corners4();
    const channel = r.str();
    const text = r.str();
    const rawBytes = r.bytesCopy();
    const dataCodewords = r.bytesCopy();
    const fnc1Sec = r.str();
    const rsBlocks = r.rsBlocks();
    const segments = r.segments();
    symbols.push({
      text,
      rawBytes,
      dataCodewords,
      version,
      ecLevel,
      mask,
      formatErrors,
      rsErrorsCorrected,
      fnc1FirstPosition,
      fnc1SecondIndicator: fnc1Sec.length > 0 ? fnc1Sec : null,
      structuredAppend: hasSa
        ? { symbolIndex: saIndex, totalSymbols: saTotal, parity: saParity }
        : null,
      corners,
      channel,
      rsBlocks,
      segments,
    });
  }

  let trace: QristalTraceSnapshot | null = null;
  if (hasTrace) {
    let conditioned: QristalFrameConditionTrace | null = null;
    if (r.u8() !== 0) {
      const width = r.u32();
      const height = r.u32();
      const minLuma = r.u8();
      const maxLuma = r.u8();
      const isStructuredCandidate = r.u8() !== 0;
      const meanLuma = r.f64();
      const shadowGradient = r.f64();
      const anisotropy = r.f64();
      const histogram = new Uint32Array(256);
      for (let b = 0; b < 256; b++) {
        histogram[b] = r.u32();
      }
      const grayscale = r.bytesCopy();
      const binary = r.bytesCopy();
      const threshold = r.f32Array();
      conditioned = {
        width,
        height,
        minLuma,
        maxLuma,
        meanLuma,
        shadowGradient,
        anisotropy,
        isStructuredCandidate,
        histogram,
        grayscale,
        binary,
        threshold,
      };
    }

    const winningChannel = r.str();
    const finderCount = r.u32();
    const finders: QristalFinderTrace[] = [];
    for (let i = 0; i < finderCount; i++) {
      const cx = r.f64();
      const cy = r.f64();
      const size = r.f64();
      const score = r.f64();
      const polarity = r.u8();
      const cc = r.u32();
      const corners: QristalPoint[] = [];
      for (let k = 0; k < cc; k++) {
        corners.push({ x: r.f64(), y: r.f64() });
      }
      finders.push({ center: { x: cx, y: cy }, size, score, polarity, corners });
    }

    let manifold: QristalManifoldTrace | null = null;
    if (r.u8() !== 0) {
      const version = r.u8();
      const qrSize = r.u32();
      const outputSize = r.u32();
      const contentOffset = r.f64();
      const modulePitch = r.f64();
      const homography = new Float64Array(9);
      for (let k = 0; k < 9; k++) {
        homography[k] = r.f64();
      }
      const k1 = r.f64();
      const cylKappa = r.f64();
      const gridN = r.u32();
      const controlCoords = r.f32Array();
      const corners = r.corners4();
      const hasAlign = r.u8() !== 0;
      const alignmentSource = hasAlign ? { x: r.f64(), y: r.f64() } : null;
      const alignmentRectified = hasAlign ? { x: r.f64(), y: r.f64() } : null;
      manifold = {
        version,
        qrSize,
        outputSize,
        contentOffset,
        modulePitch,
        homography,
        k1,
        cylKappa,
        gridN,
        controlCoords,
        corners,
        alignmentSource,
        alignmentRectified,
      };
    }

    const rectifiedSize = r.u32();
    const rectifiedGray = r.bytesCopy();
    const qrSize = r.u32();
    const softLlr = r.f32Array();
    const triBytes = r.bytesCopy();
    const triState = new Int8Array(triBytes.buffer, triBytes.byteOffset, triBytes.byteLength);
    const unmaskedBits = r.bytesCopy();
    const hasFmt = r.u8() !== 0;
    const fmtEc = r.u8();
    const fmtMask = r.u8();
    const fmtErrs = r.u8();
    const hasVer = r.u8() !== 0;
    const verDec = r.u8();
    const rsBlocks = r.rsBlocks();
    const segments = r.segments();

    trace = {
      conditioned,
      winningChannel,
      finders,
      manifold,
      rectifiedSize,
      rectifiedGray,
      qrSize,
      softLlr,
      triState,
      unmaskedBits,
      formatEcLevel: hasFmt ? fmtEc : null,
      formatMask: hasFmt ? fmtMask : null,
      formatErrors: hasFmt ? fmtErrs : null,
      versionDecoded: hasVer ? verDec : null,
      rsBlocks,
      segments,
    };
  }

  return {
    symbols,
    hypothesisEvaluations,
    timings,
    trace,
  };
}

export function parseEncodeWire(
  buffer: ArrayBufferLike,
  byteOffset: number,
  byteLength: number
): QristalEncodeWireOutput {
  if (byteLength < 16) {
    throw new Error('Encode failed or buffer too short');
  }
  const r = new WireReader(buffer, byteOffset, byteLength);
  if (r.u8() !== 0x51 || r.u8() !== 0x52 || r.u8() !== 0x45 || r.u8() !== 0x31) {
    throw new Error('Invalid QRE1 binary wire header');
  }
  const version = r.u8();
  const ecLevel = EC_NAMES[r.u8() & 3] ?? 'M';
  const mask = r.u8();
  r.u8();
  const size = r.u32();
  const modules = r.bytesCopy();
  const penaltyScore = r.u32();
  return { version, ecLevel, mask, size, modules, penaltyScore };
}
