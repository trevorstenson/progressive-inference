import { dispatchSoftmax, cpuSoftmax } from './softmax.js';

/** Tile size for attention score and output kernels (16×16 threads per workgroup) */
export const ATTENTION_TILE_SIZE = 16;

export interface AttentionPipelineOptions {
  useF16: boolean;
  causal: boolean;
}

export interface AttentionScoreDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  Q: GPUBuffer; // [seqLen, numHeads, headDim] row-major
  K: GPUBuffer; // [seqLen, numKVHeads, headDim] row-major
  scores: GPUBuffer; // [numHeads, seqLen, seqLen] output
  seqLen: number;
  numHeads: number;
  numKVHeads: number;
  headDim: number;
}

export interface AttentionOutputDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  attnWeights: GPUBuffer; // [numHeads, seqLen, seqLen] row-major
  V: GPUBuffer; // [seqLen, numKVHeads, headDim] row-major
  output: GPUBuffer; // [seqLen, numHeads, headDim] row-major
  seqLen: number;
  numHeads: number;
  numKVHeads: number;
  headDim: number;
}

export interface AttentionDispatchParams {
  device: GPUDevice;
  scorePipeline: GPUComputePipeline;
  softmaxPipeline: GPUComputePipeline;
  outputPipeline: GPUComputePipeline;
  Q: GPUBuffer; // [seqLen, numHeads, headDim]
  K: GPUBuffer; // [seqLen, numKVHeads, headDim]
  V: GPUBuffer; // [seqLen, numKVHeads, headDim]
  output: GPUBuffer; // [seqLen, numHeads, headDim]
  seqLen: number;
  numHeads: number;
  numKVHeads: number;
  headDim: number;
}

/**
 * Generates WGSL shader for computing attention scores.
 * scores[h, q, k] = Q[q, h, :] · K[k, kvH, :] / sqrt(headDim) [+ causal mask]
 *
 * Q layout: [seqLen, numHeads, headDim]
 * K layout: [seqLen, numKVHeads, headDim]
 * Output: [numHeads, seqLen, seqLen]
 *
 * Dispatch: (ceil(seqLen/16), ceil(seqLen/16), numHeads)
 * Each thread computes one score element via a dot product over headDim.
 */
export function generateAttentionScoreShader(options: AttentionPipelineOptions): string {
  const { useF16, causal } = options;
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';
  const minVal = useF16 ? `${ftype}(-65504.0)` : `${ftype}(-3.402823e+38)`;
  const causalMask = causal
    ? `\n\n  if (keyPos > queryPos) {\n    score = ${minVal};\n  }`
    : '';

  return `${enableLine}struct Params {
  seqLen: u32,
  numHeads: u32,
  numKVHeads: u32,
  headDim: u32,
  scale: ${ftype},
}

@group(0) @binding(0) var<storage, read> Q: array<${ftype}>;
@group(0) @binding(1) var<storage, read> K: array<${ftype}>;
@group(0) @binding(2) var<storage, read_write> scores: array<${ftype}>;
@group(0) @binding(3) var<uniform> params: Params;

const TILE_SIZE: u32 = ${ATTENTION_TILE_SIZE}u;

@compute @workgroup_size(${ATTENTION_TILE_SIZE}, ${ATTENTION_TILE_SIZE}, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
) {
  let keyPos = gid.x;
  let queryPos = gid.y;
  let headIdx = gid.z;

  if (queryPos >= params.seqLen || keyPos >= params.seqLen || headIdx >= params.numHeads) {
    return;
  }

  let headsPerKVHead = params.numHeads / params.numKVHeads;
  let kvHeadIdx = headIdx / headsPerKVHead;

  let qBase = queryPos * params.numHeads * params.headDim + headIdx * params.headDim;
  let kBase = keyPos * params.numKVHeads * params.headDim + kvHeadIdx * params.headDim;

  var dot: ${ftype} = ${ftype}(0.0);
  for (var d: u32 = 0u; d < params.headDim; d = d + 1u) {
    dot = dot + Q[qBase + d] * K[kBase + d];
  }

  var score = dot * params.scale;${causalMask}

  let scoreIdx = headIdx * params.seqLen * params.seqLen + queryPos * params.seqLen + keyPos;
  scores[scoreIdx] = score;
}`;
}

/**
 * Generates WGSL shader for computing attention output.
 * output[q, h, d] = sum_j(attnWeights[h, q, j] * V[j, kvH, d])
 *
 * attnWeights layout: [numHeads, seqLen, seqLen]
 * V layout: [seqLen, numKVHeads, headDim]
 * Output: [seqLen, numHeads, headDim]
 *
 * Dispatch: (ceil(headDim/16), ceil(seqLen/16), numHeads)
 */
export function generateAttentionOutputShader(options: AttentionPipelineOptions): string {
  const { useF16 } = options;
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';

  return `${enableLine}struct Params {
  seqLen: u32,
  numHeads: u32,
  numKVHeads: u32,
  headDim: u32,
}

@group(0) @binding(0) var<storage, read> attnWeights: array<${ftype}>;
@group(0) @binding(1) var<storage, read> V: array<${ftype}>;
@group(0) @binding(2) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(3) var<uniform> params: Params;

const TILE_SIZE: u32 = ${ATTENTION_TILE_SIZE}u;

@compute @workgroup_size(${ATTENTION_TILE_SIZE}, ${ATTENTION_TILE_SIZE}, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
) {
  let dimIdx = gid.x;
  let queryPos = gid.y;
  let headIdx = gid.z;

  if (queryPos >= params.seqLen || dimIdx >= params.headDim || headIdx >= params.numHeads) {
    return;
  }

  let headsPerKVHead = params.numHeads / params.numKVHeads;
  let kvHeadIdx = headIdx / headsPerKVHead;

  var sum: ${ftype} = ${ftype}(0.0);
  for (var j: u32 = 0u; j < params.seqLen; j = j + 1u) {
    let weightIdx = headIdx * params.seqLen * params.seqLen + queryPos * params.seqLen + j;
    let vIdx = j * params.numKVHeads * params.headDim + kvHeadIdx * params.headDim + dimIdx;
    sum = sum + attnWeights[weightIdx] * V[vIdx];
  }

  let outIdx = queryPos * params.numHeads * params.headDim + headIdx * params.headDim + dimIdx;
  output[outIdx] = sum;
}`;
}

/**
 * Creates a WebGPU compute pipeline for attention score computation.
 */
export function createAttentionScorePipeline(
  device: GPUDevice,
  options: AttentionPipelineOptions,
): GPUComputePipeline {
  const code = generateAttentionScoreShader(options);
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
 * Creates a WebGPU compute pipeline for attention output computation.
 */
export function createAttentionOutputPipeline(
  device: GPUDevice,
  options: AttentionPipelineOptions,
): GPUComputePipeline {
  const code = generateAttentionOutputShader(options);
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
 * Computes the number of workgroups for attention score dispatch.
 * x = ceil(seqLen/16) for key positions, y = ceil(seqLen/16) for query positions, z = numHeads.
 */
export function computeAttentionScoreWorkgroups(
  seqLen: number,
  numHeads: number,
): { x: number; y: number; z: number } {
  return {
    x: Math.ceil(seqLen / ATTENTION_TILE_SIZE),
    y: Math.ceil(seqLen / ATTENTION_TILE_SIZE),
    z: numHeads,
  };
}

/**
 * Computes the number of workgroups for attention output dispatch.
 * x = ceil(headDim/16) for dimensions, y = ceil(seqLen/16) for query positions, z = numHeads.
 */
export function computeAttentionOutputWorkgroups(
  seqLen: number,
  numHeads: number,
  headDim: number,
): { x: number; y: number; z: number } {
  return {
    x: Math.ceil(headDim / ATTENTION_TILE_SIZE),
    y: Math.ceil(seqLen / ATTENTION_TILE_SIZE),
    z: numHeads,
  };
}

/**
 * Dispatches attention score computation on the GPU.
 * scores[h, q, k] = Q[q, h, :] · K[k, kvH, :] / sqrt(headDim) [+ causal mask]
 */
export function dispatchAttentionScore(params: AttentionScoreDispatchParams): void {
  const { device, pipeline, Q, K, scores, seqLen, numHeads, numKVHeads, headDim } = params;
  const scale = 1.0 / Math.sqrt(headDim);

  // Params: 4 × u32 + 1 × f32 = 20 bytes, 4-byte aligned
  const paramsBuffer = device.createBuffer({
    size: 20,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'attention_score_params',
  });

  const paramsData = new ArrayBuffer(20);
  new Uint32Array(paramsData, 0, 4).set([seqLen, numHeads, numKVHeads, headDim]);
  new Float32Array(paramsData, 16, 1).set([scale]);
  device.queue.writeBuffer(paramsBuffer, 0, paramsData);

  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: Q } },
    { binding: 1, resource: { buffer: K } },
    { binding: 2, resource: { buffer: scores } },
    { binding: 3, resource: { buffer: paramsBuffer } },
  ];

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });

  const workgroups = computeAttentionScoreWorkgroups(seqLen, numHeads);

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups.x, workgroups.y, workgroups.z);
  pass.end();

  device.queue.submit([encoder.finish()]);
  paramsBuffer.destroy();
}

/**
 * Dispatches attention output computation on the GPU.
 * output[q, h, d] = sum_j(attnWeights[h, q, j] * V[j, kvH, d])
 */
export function dispatchAttentionOutput(params: AttentionOutputDispatchParams): void {
  const { device, pipeline, attnWeights, V, output, seqLen, numHeads, numKVHeads, headDim } =
    params;

  // Params: 4 × u32 = 16 bytes, 4-byte aligned
  const paramsBuffer = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'attention_output_params',
  });

  const paramsData = new Uint32Array([seqLen, numHeads, numKVHeads, headDim]);
  device.queue.writeBuffer(paramsBuffer, 0, paramsData);

  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: attnWeights } },
    { binding: 1, resource: { buffer: V } },
    { binding: 2, resource: { buffer: output } },
    { binding: 3, resource: { buffer: paramsBuffer } },
  ];

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });

  const workgroups = computeAttentionOutputWorkgroups(seqLen, numHeads, headDim);

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups.x, workgroups.y, workgroups.z);
  pass.end();

  device.queue.submit([encoder.finish()]);
  paramsBuffer.destroy();
}

/**
 * Dispatches full multi-head attention on the GPU.
 * Orchestrates: score computation → softmax (reuses US-104) → output computation.
 *
 * Allocates temporary buffers for intermediate scores and attention weights.
 * Supports grouped-query attention (GQA) when numKVHeads < numHeads.
 */
export function dispatchAttention(params: AttentionDispatchParams): void {
  const {
    device,
    scorePipeline,
    softmaxPipeline,
    outputPipeline,
    Q,
    K,
    V,
    output,
    seqLen,
    numHeads,
    numKVHeads,
    headDim,
  } = params;

  // Allocate temporary buffers for scores and attention weights
  // Shape: [numHeads, seqLen, seqLen], fp32
  const scoresSize = numHeads * seqLen * seqLen * 4;
  const scoresBuffer = device.createBuffer({
    size: scoresSize,
    usage: GPUBufferUsage.STORAGE,
    label: 'attention_scores_temp',
  });
  const attnWeightsBuffer = device.createBuffer({
    size: scoresSize,
    usage: GPUBufferUsage.STORAGE,
    label: 'attention_weights_temp',
  });

  // Step 1: Compute attention scores (QK^T / sqrt(d_k) + optional causal mask)
  dispatchAttentionScore({
    device,
    pipeline: scorePipeline,
    Q,
    K,
    scores: scoresBuffer,
    seqLen,
    numHeads,
    numKVHeads,
    headDim,
  });

  // Step 2: Apply softmax (reuses US-104 softmax kernel)
  // Treat scores as [numHeads * seqLen, seqLen] for row-wise softmax
  dispatchSoftmax({
    device,
    pipeline: softmaxPipeline,
    input: scoresBuffer,
    output: attnWeightsBuffer,
    rows: numHeads * seqLen,
    cols: seqLen,
  });

  // Step 3: Compute attention output (attnWeights × V)
  dispatchAttentionOutput({
    device,
    pipeline: outputPipeline,
    attnWeights: attnWeightsBuffer,
    V,
    output,
    seqLen,
    numHeads,
    numKVHeads,
    headDim,
  });

  // Clean up temporary buffers
  scoresBuffer.destroy();
  attnWeightsBuffer.destroy();
}

/**
 * CPU reference implementation of multi-head attention.
 * Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V
 *
 * Supports causal masking and grouped-query attention (GQA).
 * Reuses cpuSoftmax from US-104 for the softmax step.
 *
 * Q: [seqLen, numHeads, headDim] flattened row-major
 * K: [seqLen, numKVHeads, headDim] flattened row-major
 * V: [seqLen, numKVHeads, headDim] flattened row-major
 * Returns: [seqLen, numHeads, headDim] flattened row-major
 */
export function cpuAttention(
  Q: Float32Array,
  K: Float32Array,
  V: Float32Array,
  seqLen: number,
  numHeads: number,
  numKVHeads: number,
  headDim: number,
  causal: boolean,
): Float32Array {
  const output = new Float32Array(seqLen * numHeads * headDim);
  const headsPerKVHead = numHeads / numKVHeads;
  const scale = 1.0 / Math.sqrt(headDim);

  for (let h = 0; h < numHeads; h++) {
    const kvH = Math.floor(h / headsPerKVHead);

    // Compute scores [seqLen, seqLen]
    const scores = new Float32Array(seqLen * seqLen);
    for (let q = 0; q < seqLen; q++) {
      for (let k = 0; k < seqLen; k++) {
        let dot = 0;
        for (let d = 0; d < headDim; d++) {
          dot +=
            Q[q * numHeads * headDim + h * headDim + d] *
            K[k * numKVHeads * headDim + kvH * headDim + d];
        }
        scores[q * seqLen + k] = causal && k > q ? -Infinity : dot * scale;
      }
    }

    // Softmax (reuses CPU reference from US-104)
    const attnWeights = cpuSoftmax(scores, seqLen, seqLen);

    // Compute output
    for (let q = 0; q < seqLen; q++) {
      for (let d = 0; d < headDim; d++) {
        let sum = 0;
        for (let j = 0; j < seqLen; j++) {
          sum +=
            attnWeights[q * seqLen + j] * V[j * numKVHeads * headDim + kvH * headDim + d];
        }
        output[q * numHeads * headDim + h * headDim + d] = sum;
      }
    }
  }

  return output;
}

// ─── Cached attention variants (KV-cache support) ───────────────────

export interface CachedAttentionScoreDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  Q: GPUBuffer; // [queryLen, numHeads, headDim]
  K: GPUBuffer; // [kvLen, numKVHeads, headDim]
  scores: GPUBuffer; // [numHeads, queryLen, kvLen] output
  queryLen: number;
  kvLen: number;
  numHeads: number;
  numKVHeads: number;
  headDim: number;
}

export interface CachedAttentionOutputDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  attnWeights: GPUBuffer; // [numHeads, queryLen, kvLen]
  V: GPUBuffer; // [kvLen, numKVHeads, headDim]
  output: GPUBuffer; // [queryLen, numHeads, headDim]
  queryLen: number;
  kvLen: number;
  numHeads: number;
  numKVHeads: number;
  headDim: number;
}

export interface CachedAttentionDispatchParams {
  device: GPUDevice;
  scorePipeline: GPUComputePipeline;
  softmaxPipeline: GPUComputePipeline;
  outputPipeline: GPUComputePipeline;
  Q: GPUBuffer; // [queryLen, numHeads, headDim]
  K: GPUBuffer; // [kvLen, numKVHeads, headDim]
  V: GPUBuffer; // [kvLen, numKVHeads, headDim]
  output: GPUBuffer; // [queryLen, numHeads, headDim]
  queryLen: number;
  kvLen: number;
  numHeads: number;
  numKVHeads: number;
  headDim: number;
}

/**
 * Generates WGSL shader for cached attention scores.
 * Like generateAttentionScoreShader but supports queryLen != kvLen.
 *
 * Q layout: [queryLen, numHeads, headDim]
 * K layout: [kvLen, numKVHeads, headDim]
 * Output: [numHeads, queryLen, kvLen]
 *
 * Causal mask uses queryOffset = kvLen - queryLen so that
 * query position i maps to absolute position (queryOffset + i).
 */
export function generateCachedAttentionScoreShader(options: AttentionPipelineOptions): string {
  const { useF16, causal } = options;
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';
  const minVal = useF16 ? `${ftype}(-65504.0)` : `${ftype}(-3.402823e+38)`;
  const causalMask = causal
    ? `\n\n  let queryOffset = params.kvLen - params.queryLen;\n  if (kvPos > queryOffset + queryPos) {\n    score = ${minVal};\n  }`
    : '';

  return `${enableLine}struct Params {
  queryLen: u32,
  kvLen: u32,
  numHeads: u32,
  numKVHeads: u32,
  headDim: u32,
  scale: ${ftype},
}

@group(0) @binding(0) var<storage, read> Q: array<${ftype}>;
@group(0) @binding(1) var<storage, read> K: array<${ftype}>;
@group(0) @binding(2) var<storage, read_write> scores: array<${ftype}>;
@group(0) @binding(3) var<uniform> params: Params;

const TILE_SIZE: u32 = ${ATTENTION_TILE_SIZE}u;

@compute @workgroup_size(${ATTENTION_TILE_SIZE}, ${ATTENTION_TILE_SIZE}, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
) {
  let kvPos = gid.x;
  let queryPos = gid.y;
  let headIdx = gid.z;

  if (queryPos >= params.queryLen || kvPos >= params.kvLen || headIdx >= params.numHeads) {
    return;
  }

  let headsPerKVHead = params.numHeads / params.numKVHeads;
  let kvHeadIdx = headIdx / headsPerKVHead;

  let qBase = queryPos * params.numHeads * params.headDim + headIdx * params.headDim;
  let kBase = kvPos * params.numKVHeads * params.headDim + kvHeadIdx * params.headDim;

  var dot: ${ftype} = ${ftype}(0.0);
  for (var d: u32 = 0u; d < params.headDim; d = d + 1u) {
    dot = dot + Q[qBase + d] * K[kBase + d];
  }

  var score = dot * params.scale;${causalMask}

  let scoreIdx = headIdx * params.queryLen * params.kvLen + queryPos * params.kvLen + kvPos;
  scores[scoreIdx] = score;
}`;
}

/**
 * Generates WGSL shader for cached attention output.
 * Like generateAttentionOutputShader but supports queryLen != kvLen.
 *
 * attnWeights: [numHeads, queryLen, kvLen]
 * V: [kvLen, numKVHeads, headDim]
 * Output: [queryLen, numHeads, headDim]
 */
export function generateCachedAttentionOutputShader(options: AttentionPipelineOptions): string {
  const { useF16 } = options;
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';

  return `${enableLine}struct Params {
  queryLen: u32,
  kvLen: u32,
  numHeads: u32,
  numKVHeads: u32,
  headDim: u32,
}

@group(0) @binding(0) var<storage, read> attnWeights: array<${ftype}>;
@group(0) @binding(1) var<storage, read> V: array<${ftype}>;
@group(0) @binding(2) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(3) var<uniform> params: Params;

const TILE_SIZE: u32 = ${ATTENTION_TILE_SIZE}u;

@compute @workgroup_size(${ATTENTION_TILE_SIZE}, ${ATTENTION_TILE_SIZE}, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
) {
  let dimIdx = gid.x;
  let queryPos = gid.y;
  let headIdx = gid.z;

  if (queryPos >= params.queryLen || dimIdx >= params.headDim || headIdx >= params.numHeads) {
    return;
  }

  let headsPerKVHead = params.numHeads / params.numKVHeads;
  let kvHeadIdx = headIdx / headsPerKVHead;

  var sum: ${ftype} = ${ftype}(0.0);
  for (var j: u32 = 0u; j < params.kvLen; j = j + 1u) {
    let weightIdx = headIdx * params.queryLen * params.kvLen + queryPos * params.kvLen + j;
    let vIdx = j * params.numKVHeads * params.headDim + kvHeadIdx * params.headDim + dimIdx;
    sum = sum + attnWeights[weightIdx] * V[vIdx];
  }

  let outIdx = queryPos * params.numHeads * params.headDim + headIdx * params.headDim + dimIdx;
  output[outIdx] = sum;
}`;
}

/** Creates a pipeline for cached attention score computation */
export function createCachedAttentionScorePipeline(
  device: GPUDevice,
  options: AttentionPipelineOptions,
): GPUComputePipeline {
  const code = generateCachedAttentionScoreShader(options);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' },
  });
}

/** Creates a pipeline for cached attention output computation */
export function createCachedAttentionOutputPipeline(
  device: GPUDevice,
  options: AttentionPipelineOptions,
): GPUComputePipeline {
  const code = generateCachedAttentionOutputShader(options);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' },
  });
}

/** Workgroups for cached attention score: (ceil(kvLen/16), ceil(queryLen/16), numHeads) */
export function computeCachedAttentionScoreWorkgroups(
  queryLen: number,
  kvLen: number,
  numHeads: number,
): { x: number; y: number; z: number } {
  return {
    x: Math.ceil(kvLen / ATTENTION_TILE_SIZE),
    y: Math.ceil(queryLen / ATTENTION_TILE_SIZE),
    z: numHeads,
  };
}

/** Workgroups for cached attention output: (ceil(headDim/16), ceil(queryLen/16), numHeads) */
export function computeCachedAttentionOutputWorkgroups(
  queryLen: number,
  numHeads: number,
  headDim: number,
): { x: number; y: number; z: number } {
  return {
    x: Math.ceil(headDim / ATTENTION_TILE_SIZE),
    y: Math.ceil(queryLen / ATTENTION_TILE_SIZE),
    z: numHeads,
  };
}

/** Dispatches cached attention score computation (queryLen != kvLen) */
export function dispatchCachedAttentionScore(params: CachedAttentionScoreDispatchParams): void {
  const { device, pipeline, Q, K, scores, queryLen, kvLen, numHeads, numKVHeads, headDim } = params;
  const scale = 1.0 / Math.sqrt(headDim);

  // Params: 5 × u32 + 1 × f32 = 24 bytes, 4-byte aligned
  const paramsBuffer = device.createBuffer({
    size: 24,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'cached_attention_score_params',
  });

  const paramsData = new ArrayBuffer(24);
  new Uint32Array(paramsData, 0, 5).set([queryLen, kvLen, numHeads, numKVHeads, headDim]);
  new Float32Array(paramsData, 20, 1).set([scale]);
  device.queue.writeBuffer(paramsBuffer, 0, paramsData);

  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: Q } },
    { binding: 1, resource: { buffer: K } },
    { binding: 2, resource: { buffer: scores } },
    { binding: 3, resource: { buffer: paramsBuffer } },
  ];

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });

  const workgroups = computeCachedAttentionScoreWorkgroups(queryLen, kvLen, numHeads);

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups.x, workgroups.y, workgroups.z);
  pass.end();

  device.queue.submit([encoder.finish()]);
  paramsBuffer.destroy();
}

/** Dispatches cached attention output computation (queryLen != kvLen) */
export function dispatchCachedAttentionOutput(params: CachedAttentionOutputDispatchParams): void {
  const { device, pipeline, attnWeights, V, output, queryLen, kvLen, numHeads, numKVHeads, headDim } = params;

  // Params: 5 × u32 = 20 bytes, 4-byte aligned
  const paramsBuffer = device.createBuffer({
    size: 20,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'cached_attention_output_params',
  });

  const paramsData = new Uint32Array([queryLen, kvLen, numHeads, numKVHeads, headDim]);
  device.queue.writeBuffer(paramsBuffer, 0, paramsData);

  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: attnWeights } },
    { binding: 1, resource: { buffer: V } },
    { binding: 2, resource: { buffer: output } },
    { binding: 3, resource: { buffer: paramsBuffer } },
  ];

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });

  const workgroups = computeCachedAttentionOutputWorkgroups(queryLen, numHeads, headDim);

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups.x, workgroups.y, workgroups.z);
  pass.end();

  device.queue.submit([encoder.finish()]);
  paramsBuffer.destroy();
}

/**
 * Dispatches full cached multi-head attention (queryLen != kvLen).
 * Orchestrates: cached score → softmax → cached output.
 */
export function dispatchCachedAttention(params: CachedAttentionDispatchParams): void {
  const {
    device,
    scorePipeline,
    softmaxPipeline,
    outputPipeline,
    Q, K, V, output,
    queryLen, kvLen,
    numHeads, numKVHeads, headDim,
  } = params;

  // Scores shape: [numHeads, queryLen, kvLen]
  const scoresSize = numHeads * queryLen * kvLen * 4;
  const scoresBuffer = device.createBuffer({
    size: scoresSize,
    usage: GPUBufferUsage.STORAGE,
    label: 'cached_attention_scores_temp',
  });
  const attnWeightsBuffer = device.createBuffer({
    size: scoresSize,
    usage: GPUBufferUsage.STORAGE,
    label: 'cached_attention_weights_temp',
  });

  // Step 1: Cached score computation
  dispatchCachedAttentionScore({
    device, pipeline: scorePipeline,
    Q, K, scores: scoresBuffer,
    queryLen, kvLen, numHeads, numKVHeads, headDim,
  });

  // Step 2: Softmax (row-wise over kvLen dimension)
  dispatchSoftmax({
    device, pipeline: softmaxPipeline,
    input: scoresBuffer,
    output: attnWeightsBuffer,
    rows: numHeads * queryLen,
    cols: kvLen,
  });

  // Step 3: Cached output computation
  dispatchCachedAttentionOutput({
    device, pipeline: outputPipeline,
    attnWeights: attnWeightsBuffer,
    V, output,
    queryLen, kvLen, numHeads, numKVHeads, headDim,
  });

  scoresBuffer.destroy();
  attnWeightsBuffer.destroy();
}

/**
 * CPU reference for cached attention (queryLen != kvLen).
 *
 * Q: [queryLen, numHeads, headDim]
 * K: [kvLen, numKVHeads, headDim]
 * V: [kvLen, numKVHeads, headDim]
 * Returns: [queryLen, numHeads, headDim]
 */
export function cpuCachedAttention(
  Q: Float32Array,
  K: Float32Array,
  V: Float32Array,
  queryLen: number,
  kvLen: number,
  numHeads: number,
  numKVHeads: number,
  headDim: number,
  causal: boolean,
): Float32Array {
  const output = new Float32Array(queryLen * numHeads * headDim);
  const headsPerKVHead = numHeads / numKVHeads;
  const scale = 1.0 / Math.sqrt(headDim);
  const queryOffset = kvLen - queryLen;

  for (let h = 0; h < numHeads; h++) {
    const kvH = Math.floor(h / headsPerKVHead);

    // Compute scores [queryLen, kvLen]
    const scores = new Float32Array(queryLen * kvLen);
    for (let q = 0; q < queryLen; q++) {
      for (let k = 0; k < kvLen; k++) {
        let dot = 0;
        for (let d = 0; d < headDim; d++) {
          dot +=
            Q[q * numHeads * headDim + h * headDim + d] *
            K[k * numKVHeads * headDim + kvH * headDim + d];
        }
        scores[q * kvLen + k] = causal && k > queryOffset + q ? -Infinity : dot * scale;
      }
    }

    // Softmax
    const attnWeights = cpuSoftmax(scores, queryLen, kvLen);

    // Compute output
    for (let q = 0; q < queryLen; q++) {
      for (let d = 0; d < headDim; d++) {
        let sum = 0;
        for (let j = 0; j < kvLen; j++) {
          sum +=
            attnWeights[q * kvLen + j] * V[j * numKVHeads * headDim + kvH * headDim + d];
        }
        output[q * numHeads * headDim + h * headDim + d] = sum;
      }
    }
  }

  return output;
}
