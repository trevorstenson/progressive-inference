/** Workgroup size for RoPE kernel (one workgroup per seq position × head) */
export const ROPE_WORKGROUP_SIZE = 256;

export interface RopePipelineOptions {
  useF16: boolean;
}

export interface RopeDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  data: GPUBuffer; // [seqLen, numHeads, headDim] read_write — modified in place
  positions: GPUBuffer; // [seqLen] u32 — position index per sequence element
  seqLen: number;
  numHeads: number;
  headDim: number;
  baseFreq?: number; // default 10000
}

/**
 * Generates WGSL shader code for Rotary Position Embeddings (RoPE).
 *
 * Rotates pairs of dimensions by position-dependent angles:
 *   For pair i (dims 2i, 2i+1) at position pos:
 *     theta_i = pos / base^(2i / headDim)
 *     new[2i]   = x[2i] * cos(theta) - x[2i+1] * sin(theta)
 *     new[2i+1] = x[2i] * sin(theta) + x[2i+1] * cos(theta)
 *
 * One workgroup per (seqIdx, headIdx). Threads stride over dimension pairs.
 */
export function generateRopeShader(options: RopePipelineOptions): string {
  const { useF16 } = options;
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';

  return `${enableLine}struct Params {
  seqLen: u32,
  numHeads: u32,
  headDim: u32,
  baseFreq: ${ftype},
}

@group(0) @binding(0) var<storage, read_write> data: array<${ftype}>;
@group(0) @binding(1) var<storage, read> positions: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

const WORKGROUP_SIZE: u32 = ${ROPE_WORKGROUP_SIZE}u;

@compute @workgroup_size(${ROPE_WORKGROUP_SIZE}, 1, 1)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let seqIdx = wid.x;
  let headIdx = wid.y;
  let tid = lid.x;

  if (seqIdx >= params.seqLen || headIdx >= params.numHeads) {
    return;
  }

  let halfDim = params.headDim / 2u;
  let pos = ${ftype}(positions[seqIdx]);
  let offset = (seqIdx * params.numHeads + headIdx) * params.headDim;

  for (var i = tid; i < halfDim; i = i + WORKGROUP_SIZE) {
    let dimF = ${ftype}(i);
    let headDimF = ${ftype}(params.headDim);
    let theta = pos / pow(params.baseFreq, ${ftype}(2.0) * dimF / headDimF);
    let cosTheta = cos(theta);
    let sinTheta = sin(theta);

    let idx0 = offset + i * 2u;
    let idx1 = offset + i * 2u + 1u;
    let x0 = data[idx0];
    let x1 = data[idx1];

    data[idx0] = x0 * cosTheta - x1 * sinTheta;
    data[idx1] = x0 * sinTheta + x1 * cosTheta;
  }
}`;
}

/**
 * Creates a WebGPU compute pipeline for RoPE.
 */
export function createRopePipeline(
  device: GPUDevice,
  options: RopePipelineOptions,
): GPUComputePipeline {
  const code = generateRopeShader(options);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: shaderModule,
      entryPoint: 'main',
    },
  });
}

/**
 * Computes the number of workgroups to dispatch for RoPE.
 * x = seqLen (one per sequence position), y = numHeads (one per head).
 */
export function computeRopeWorkgroups(
  seqLen: number,
  numHeads: number,
): { x: number; y: number; z: number } {
  return { x: seqLen, y: numHeads, z: 1 };
}

/**
 * Dispatches RoPE on the GPU.
 * Modifies the data buffer in-place.
 */
export function dispatchRope(params: RopeDispatchParams): void {
  const { device, pipeline, data, positions, seqLen, numHeads, headDim, baseFreq = 10000 } =
    params;

  // Params buffer: 3 × u32 + 1 × f32 = 16 bytes, already 4-byte aligned
  const paramsBuffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'rope_params',
  });

  const paramsData = new ArrayBuffer(16);
  const u32View = new Uint32Array(paramsData, 0, 3);
  const f32View = new Float32Array(paramsData, 12, 1);
  u32View[0] = seqLen;
  u32View[1] = numHeads;
  u32View[2] = headDim;
  f32View[0] = baseFreq;
  device.queue.writeBuffer(paramsBuffer, 0, paramsData);

  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: data } },
    { binding: 1, resource: { buffer: positions } },
    { binding: 2, resource: { buffer: paramsBuffer } },
  ];

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });

  const workgroups = computeRopeWorkgroups(seqLen, numHeads);

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups.x, workgroups.y, workgroups.z);
  pass.end();

  device.queue.submit([encoder.finish()]);

  // Clean up the temporary params buffer
  paramsBuffer.destroy();
}

/**
 * CPU reference implementation of RoPE.
 *
 * Applies rotary position embeddings to pairs of dimensions:
 *   theta_i = pos / base^(2i / headDim)
 *   [x[2i], x[2i+1]] rotated by theta_i
 *
 * Input: [seqLen * numHeads * headDim] flattened row-major.
 * Returns a new array with rotary embeddings applied.
 */
export function cpuRope(
  data: Float32Array,
  positions: Uint32Array,
  seqLen: number,
  numHeads: number,
  headDim: number,
  baseFreq: number = 10000,
): Float32Array {
  const output = new Float32Array(data);
  const halfDim = headDim / 2;

  for (let s = 0; s < seqLen; s++) {
    const pos = positions[s];
    for (let h = 0; h < numHeads; h++) {
      const offset = (s * numHeads + h) * headDim;
      for (let i = 0; i < halfDim; i++) {
        const theta = pos / Math.pow(baseFreq, (2 * i) / headDim);
        const cosTheta = Math.cos(theta);
        const sinTheta = Math.sin(theta);

        const idx0 = offset + 2 * i;
        const idx1 = offset + 2 * i + 1;
        const x0 = data[idx0];
        const x1 = data[idx1];

        output[idx0] = x0 * cosTheta - x1 * sinTheta;
        output[idx1] = x0 * sinTheta + x1 * cosTheta;
      }
    }
  }

  return output;
}
