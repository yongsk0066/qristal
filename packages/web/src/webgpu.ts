/**
 * Optional WebGPU WGSL Compute Preprocessor (`RGBA8 -> BT.709 Gray8` packing 4 luma pixels per `u32`).
 *
 * Accelerates 4K / 12MP camera buffers (`>= 1920x1080`) on WebGPU-capable browsers before handing
 * the compact 1-byte/pixel `Gray8` buffer into `qristal_prepare_gray` (cutting JS->Wasm memory
 * bandwidth by 4x!). Automatically falls back to Wasm SIMD128 when WebGPU is unavailable.
 */

const WGSL_RGBA_TO_GRAY4 = /* wgsl */ `
@group(0) @binding(0) var<storage, read> src_rgba: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst_gray4: array<u32>;
@group(0) @binding(2) var<uniform> quad_count: u32;

fn luma_q16(px: u32) -> u32 {
  let r = px & 0xffu;
  let g = (px >> 8u) & 0xffu;
  let b = (px >> 16u) & 0xffu;
  return (13933u * r + 46871u * g + 4732u * b + 32768u) >> 16u;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let q = gid.x;
  if (q >= quad_count) {
    return;
  }
  let base = q * 4u;
  let y0 = luma_q16(src_rgba[base]);
  let y1 = luma_q16(src_rgba[base + 1u]);
  let y2 = luma_q16(src_rgba[base + 2u]);
  let y3 = luma_q16(src_rgba[base + 3u]);
  dst_gray4[q] = y0 | (y1 << 8u) | (y2 << 16u) | (y3 << 24u);
}
`;

// Minimal structural WebGPU interfaces so `@qristal/web` compiles cleanly without `@webgpu/types`.
interface MinimalGpu {
  requestAdapter(): Promise<{ requestDevice(): Promise<unknown> } | null>;
}

export class QristalWebGpuPreprocessor {
  private device: any = null;
  private pipeline: any = null;

  static async tryCreate(): Promise<QristalWebGpuPreprocessor | null> {
    const nav = globalThis.navigator as unknown as { gpu?: MinimalGpu } | undefined;
    if (!nav?.gpu) return null;
    try {
      const adapter = await nav.gpu.requestAdapter();
      if (!adapter) return null;
      const device: any = await adapter.requestDevice();
      const module = device.createShaderModule({ code: WGSL_RGBA_TO_GRAY4 });
      const pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      const inst = new QristalWebGpuPreprocessor();
      inst.device = device;
      inst.pipeline = pipeline;
      return inst;
    } catch {
      return null;
    }
  }

  /**
   * Converts `rgba` (`width * height * 4` bytes, multiple of 4 pixels) into bit-identical Q16 BT.709 `Gray8`.
   */
  async convertRgbaToGray8(
    rgba: Uint8Array | Uint8ClampedArray,
    width: number,
    height: number
  ): Promise<Uint8Array | null> {
    const pixels = width * height;
    if (!this.device || !this.pipeline || pixels < 512 * 512 || (pixels & 3) !== 0) {
      return null;
    }
    const dev = this.device;
    const GPUBufferUsage = (globalThis as any).GPUBufferUsage;
    const GPUMapMode = (globalThis as any).GPUMapMode;
    if (!GPUBufferUsage || !GPUMapMode) return null;

    const quadCount = pixels >>> 2;
    const srcBuf = dev.createBuffer({
      size: pixels * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const dstBuf = dev.createBuffer({
      size: pixels,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readBuf = dev.createBuffer({
      size: pixels,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const uniBuf = dev.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    try {
      dev.queue.writeBuffer(srcBuf, 0, rgba.buffer, rgba.byteOffset, pixels * 4);
      dev.queue.writeBuffer(uniBuf, 0, new Uint32Array([quadCount, 0, 0, 0]));

      const bindGroup = dev.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: srcBuf } },
          { binding: 1, resource: { buffer: dstBuf } },
          { binding: 2, resource: { buffer: uniBuf } },
        ],
      });

      const encoder = dev.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(quadCount / 64));
      pass.end();
      encoder.copyBufferToBuffer(dstBuf, 0, readBuf, 0, pixels);
      dev.queue.submit([encoder.finish()]);

      await readBuf.mapAsync(GPUMapMode.READ);
      const out = new Uint8Array(readBuf.getMappedRange()).slice();
      readBuf.unmap();
      return out;
    } finally {
      srcBuf.destroy();
      dstBuf.destroy();
      readBuf.destroy();
      uniBuf.destroy();
    }
  }
}
