import type { NormType } from './kernels/layernorm.js';
import {
  createLayerNormPipeline,
  dispatchLayerNorm,
  cpuLayerNorm,
  cpuRmsNorm,
} from './kernels/layernorm.js';
import { createMatmulPipeline, dispatchMatmul, cpuMatmul } from './kernels/matmul.js';
import {
  createSoftmaxPipeline,
  dispatchSoftmax,
  cpuSoftmax,
} from './kernels/softmax.js';

// ─── Types ──────────────────────────────────────────────────────────

export type EarlyExitTask = 'generation' | 'classification' | 'embedding';
export type PoolingStrategy = 'mean' | 'cls';

export interface EarlyExitHeadConfig {
  hiddenSize: number;
  task: EarlyExitTask;
  normType: NormType;
  normEpsilon: number;
  useF16: boolean;
  /** Vocabulary size (required for generation) */
  vocabSize?: number;
  /** Number of classification labels (required for classification) */
  numLabels?: number;
  /** Pooling strategy for classification/embedding (default: 'mean') */
  pooling?: PoolingStrategy;
  /** Whether to L2-normalize embedding output (default: false) */
  normalize?: boolean;
  /** Temperature for generation logits (default: 1.0) */
  temperature?: number;
}

export interface EarlyExitHeadWeights {
  normWeight: GPUBuffer;
  normBias?: GPUBuffer;
  /** Required for generation/classification tasks; [outputSize, hiddenSize] layout */
  projectionWeight?: GPUBuffer;
  projectionBias?: GPUBuffer;
}

// ─── WGSL Kernels ───────────────────────────────────────────────────

export const POOL_WORKGROUP_SIZE = 256;

/**
 * WGSL shader for mean pooling across the sequence dimension.
 * Input: [seqLen, hiddenSize], Output: [hiddenSize]
 * Each thread handles one hidden dimension, loops over sequence positions.
 */
export function generateMeanPoolShader(useF16: boolean): string {
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';

  return `${enableLine}struct Dims {
  seqLen: u32,
  hiddenSize: u32,
}

@group(0) @binding(0) var<storage, read> input: array<${ftype}>;
@group(0) @binding(1) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(2) var<uniform> dims: Dims;

@compute @workgroup_size(${POOL_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dim = gid.x;
  if (dim >= dims.hiddenSize) { return; }

  var sum: ${ftype} = ${ftype}(0.0);
  for (var i: u32 = 0u; i < dims.seqLen; i = i + 1u) {
    sum = sum + input[i * dims.hiddenSize + dim];
  }
  output[dim] = sum / ${ftype}(dims.seqLen);
}`;
}

/**
 * WGSL shader for CLS pooling (extract first token).
 * Input: [seqLen, hiddenSize], Output: [hiddenSize]
 */
export function generateClsPoolShader(useF16: boolean): string {
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';

  return `${enableLine}@group(0) @binding(0) var<storage, read> input: array<${ftype}>;
@group(0) @binding(1) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(2) var<uniform> hiddenSize: u32;

@compute @workgroup_size(${POOL_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dim = gid.x;
  if (dim >= hiddenSize) { return; }
  output[dim] = input[dim];
}`;
}

/**
 * WGSL shader for L2 normalization.
 * One workgroup processes the entire vector using parallel reduction.
 * Input: [size], Output: [size]
 */
export function generateL2NormalizeShader(useF16: boolean): string {
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';

  return `${enableLine}@group(0) @binding(0) var<storage, read> input: array<${ftype}>;
@group(0) @binding(1) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(2) var<uniform> size: u32;

const WORKGROUP_SIZE: u32 = ${POOL_WORKGROUP_SIZE}u;

var<workgroup> wg_scratch: array<${ftype}, ${POOL_WORKGROUP_SIZE}>;

@compute @workgroup_size(${POOL_WORKGROUP_SIZE}, 1, 1)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;

  // Compute sum of squares via parallel reduction
  var localSumSq: ${ftype} = ${ftype}(0.0);
  for (var i = tid; i < size; i = i + WORKGROUP_SIZE) {
    let val = input[i];
    localSumSq = localSumSq + val * val;
  }
  wg_scratch[tid] = localSumSq;
  workgroupBarrier();

  for (var s: u32 = WORKGROUP_SIZE / 2u; s > 0u; s = s / 2u) {
    if (tid < s) {
      wg_scratch[tid] = wg_scratch[tid] + wg_scratch[tid + s];
    }
    workgroupBarrier();
  }
  let invNorm = ${ftype}(1.0) / sqrt(wg_scratch[0] + ${ftype}(1e-12));
  workgroupBarrier();

  // Normalize
  for (var i = tid; i < size; i = i + WORKGROUP_SIZE) {
    output[i] = input[i] * invNorm;
  }
}`;
}

/**
 * WGSL shader for element-wise temperature scaling.
 * output[i] = input[i] * invTemperature
 */
export function generateScaleShader(useF16: boolean): string {
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';

  return `${enableLine}struct Params {
  size: u32,
  invTemperature: ${ftype},
}

@group(0) @binding(0) var<storage, read> input: array<${ftype}>;
@group(0) @binding(1) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(${POOL_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= params.size) { return; }
  output[idx] = input[idx] * params.invTemperature;
}`;
}

// ─── Pipeline creation ──────────────────────────────────────────────

export function createMeanPoolPipeline(device: GPUDevice, useF16: boolean): GPUComputePipeline {
  const code = generateMeanPoolShader(useF16);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' },
  });
}

export function createClsPoolPipeline(device: GPUDevice, useF16: boolean): GPUComputePipeline {
  const code = generateClsPoolShader(useF16);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' },
  });
}

export function createL2NormalizePipeline(device: GPUDevice, useF16: boolean): GPUComputePipeline {
  const code = generateL2NormalizeShader(useF16);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' },
  });
}

export function createScalePipeline(device: GPUDevice, useF16: boolean): GPUComputePipeline {
  const code = generateScaleShader(useF16);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' },
  });
}

// ─── Dispatch helpers ───────────────────────────────────────────────

export interface MeanPoolDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  input: GPUBuffer;
  output: GPUBuffer;
  seqLen: number;
  hiddenSize: number;
}

export interface ClsPoolDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  input: GPUBuffer;
  output: GPUBuffer;
  hiddenSize: number;
}

export interface L2NormalizeDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  input: GPUBuffer;
  output: GPUBuffer;
  size: number;
}

export interface ScaleDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  input: GPUBuffer;
  output: GPUBuffer;
  size: number;
  invTemperature: number;
}

export function dispatchMeanPool(params: MeanPoolDispatchParams): void {
  const { device, pipeline, input, output, seqLen, hiddenSize } = params;

  const dimsBuffer = device.createBuffer({
    size: 8,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'mean_pool_dims',
  });
  device.queue.writeBuffer(dimsBuffer, 0, new Uint32Array([seqLen, hiddenSize]));

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: output } },
      { binding: 2, resource: { buffer: dimsBuffer } },
    ],
  });

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(hiddenSize / POOL_WORKGROUP_SIZE), 1, 1);
  pass.end();

  device.queue.submit([encoder.finish()]);
  dimsBuffer.destroy();
}

export function dispatchClsPool(params: ClsPoolDispatchParams): void {
  const { device, pipeline, input, output, hiddenSize } = params;

  const sizeBuffer = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'cls_pool_size',
  });
  device.queue.writeBuffer(sizeBuffer, 0, new Uint32Array([hiddenSize]));

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: output } },
      { binding: 2, resource: { buffer: sizeBuffer } },
    ],
  });

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(hiddenSize / POOL_WORKGROUP_SIZE), 1, 1);
  pass.end();

  device.queue.submit([encoder.finish()]);
  sizeBuffer.destroy();
}

export function dispatchL2Normalize(params: L2NormalizeDispatchParams): void {
  const { device, pipeline, input, output, size } = params;

  const sizeBuffer = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'l2_norm_size',
  });
  device.queue.writeBuffer(sizeBuffer, 0, new Uint32Array([size]));

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: output } },
      { binding: 2, resource: { buffer: sizeBuffer } },
    ],
  });

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(1, 1, 1); // Single workgroup for L2 normalize
  pass.end();

  device.queue.submit([encoder.finish()]);
  sizeBuffer.destroy();
}

export function dispatchScale(params: ScaleDispatchParams): void {
  const { device, pipeline, input, output, size, invTemperature } = params;

  // Params buffer: u32 size + f32 invTemperature = 8 bytes
  const paramsBuffer = device.createBuffer({
    size: 8,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'scale_params',
  });
  const paramsData = new ArrayBuffer(8);
  new Uint32Array(paramsData, 0, 1)[0] = size;
  new Float32Array(paramsData, 4, 1)[0] = invTemperature;
  device.queue.writeBuffer(paramsBuffer, 0, paramsData);

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: output } },
      { binding: 2, resource: { buffer: paramsBuffer } },
    ],
  });

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(size / POOL_WORKGROUP_SIZE), 1, 1);
  pass.end();

  device.queue.submit([encoder.finish()]);
  paramsBuffer.destroy();
}

// ─── EarlyExitHead class ────────────────────────────────────────────

/**
 * Lightweight prediction head that can be attached after any transformer block
 * to produce output from partial layers.
 *
 * Flow by task:
 *   generation:     LayerNorm → Linear(H→V) → temperature scale → logits
 *   classification: LayerNorm → pool → Linear(H→numLabels) → softmax → probs
 *   embedding:      LayerNorm → pool → optional L2 normalize → vector
 */
export class EarlyExitHead {
  private device: GPUDevice;
  private config: EarlyExitHeadConfig;
  private bpe: number;

  // Pipelines
  private normPipeline: GPUComputePipeline;
  private linearPipeline: GPUComputePipeline;
  private linearBiasPipeline: GPUComputePipeline;
  private softmaxPipeline: GPUComputePipeline | null = null;
  private poolPipeline: GPUComputePipeline | null = null;
  private l2NormPipeline: GPUComputePipeline | null = null;
  private scalePipeline: GPUComputePipeline | null = null;

  // Dummy buffer for RMSNorm beta parameter
  private dummyBuffer: GPUBuffer;

  /** The transformer block index this head is attached after */
  readonly attachedAfterBlock: number;

  constructor(device: GPUDevice, config: EarlyExitHeadConfig, attachedAfterBlock: number = 0) {
    this.device = device;
    this.config = config;
    this.bpe = config.useF16 ? 2 : 4;
    this.attachedAfterBlock = attachedAfterBlock;

    const { useF16, normType, normEpsilon } = config;

    // LayerNorm pipeline
    this.normPipeline = createLayerNormPipeline(device, { useF16, normType, epsilon: normEpsilon });

    // Linear projection pipelines (transposeB for HuggingFace weight layout)
    this.linearPipeline = createMatmulPipeline(device, {
      withBias: false,
      useF16,
      transposeB: true,
    });
    this.linearBiasPipeline = createMatmulPipeline(device, {
      withBias: true,
      useF16,
      transposeB: true,
    });

    // Task-specific pipelines
    const pooling = config.pooling ?? 'mean';

    if (config.task === 'generation') {
      const temperature = config.temperature ?? 1.0;
      if (temperature !== 1.0) {
        this.scalePipeline = createScalePipeline(device, useF16);
      }
    } else if (config.task === 'classification') {
      this.poolPipeline = pooling === 'cls'
        ? createClsPoolPipeline(device, useF16)
        : createMeanPoolPipeline(device, useF16);
      this.softmaxPipeline = createSoftmaxPipeline(device, { useF16 });
    } else if (config.task === 'embedding') {
      this.poolPipeline = pooling === 'cls'
        ? createClsPoolPipeline(device, useF16)
        : createMeanPoolPipeline(device, useF16);
      if (config.normalize) {
        this.l2NormPipeline = createL2NormalizePipeline(device, useF16);
      }
    }

    // Dummy buffer for RMSNorm (needs a beta buffer binding even though it's not read)
    const dummySize = Math.ceil((config.hiddenSize * this.bpe) / 4) * 4;
    this.dummyBuffer = device.createBuffer({
      size: dummySize,
      usage: GPUBufferUsage.STORAGE,
      label: 'early_exit_dummy_beta',
    });
  }

  /** Output dimensionality based on task type */
  get outputSize(): number {
    switch (this.config.task) {
      case 'generation':
        return this.config.vocabSize!;
      case 'classification':
        return this.config.numLabels!;
      case 'embedding':
        return this.config.hiddenSize;
    }
  }

  /**
   * Runs the early-exit head forward pass.
   * Input: [seqLen, hiddenSize] from a transformer block output.
   * Returns a new GPUBuffer (caller owns and must destroy).
   */
  forward(input: GPUBuffer, seqLen: number, weights: EarlyExitHeadWeights): GPUBuffer {
    const { hiddenSize, normEpsilon } = this.config;
    const temps: GPUBuffer[] = [];

    // 1. LayerNorm
    const normed = this.createTemp(seqLen * hiddenSize, 'exit_normed', temps);
    dispatchLayerNorm({
      device: this.device,
      pipeline: this.normPipeline,
      input,
      output: normed,
      gamma: weights.normWeight,
      beta: weights.normBias ?? this.dummyBuffer,
      rows: seqLen,
      cols: hiddenSize,
      epsilon: normEpsilon,
    });

    let result: GPUBuffer;

    switch (this.config.task) {
      case 'generation':
        result = this.forwardGeneration(normed, seqLen, weights, temps);
        break;
      case 'classification':
        result = this.forwardClassification(normed, seqLen, weights, temps);
        break;
      case 'embedding':
        result = this.forwardEmbedding(normed, seqLen, temps);
        break;
    }

    // Cleanup temps
    for (const buf of temps) {
      buf.destroy();
    }

    return result;
  }

  dispose(): void {
    this.dummyBuffer.destroy();
  }

  // ─── Task-specific forward paths ─────────────────────────────────

  private forwardGeneration(
    normed: GPUBuffer,
    seqLen: number,
    weights: EarlyExitHeadWeights,
    temps: GPUBuffer[],
  ): GPUBuffer {
    const { hiddenSize, vocabSize = 0 } = this.config;
    const temperature = this.config.temperature ?? 1.0;
    const totalOutput = seqLen * vocabSize;

    // Linear projection: [seqLen, hiddenSize] → [seqLen, vocabSize]
    const logits = this.createTemp(totalOutput, 'exit_logits', temps);
    this.dispatchLinear(normed, weights.projectionWeight!, logits, seqLen, hiddenSize, vocabSize, weights.projectionBias);

    // Temperature scaling (if temperature != 1.0)
    if (temperature !== 1.0 && this.scalePipeline) {
      const outputSize = Math.ceil((totalOutput * this.bpe) / 4) * 4;
      const scaled = this.device.createBuffer({
        size: outputSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        label: 'exit_scaled_logits',
      });
      dispatchScale({
        device: this.device,
        pipeline: this.scalePipeline,
        input: logits,
        output: scaled,
        size: totalOutput,
        invTemperature: 1.0 / temperature,
      });
      return scaled;
    }

    // No temperature scaling; promote logits out of temps
    const idx = temps.indexOf(logits);
    if (idx >= 0) temps.splice(idx, 1);
    return logits;
  }

  private forwardClassification(
    normed: GPUBuffer,
    seqLen: number,
    weights: EarlyExitHeadWeights,
    temps: GPUBuffer[],
  ): GPUBuffer {
    const { hiddenSize, numLabels = 0, pooling = 'mean' } = this.config;

    // Pool: [seqLen, hiddenSize] → [hiddenSize]
    const pooled = this.createTemp(hiddenSize, 'exit_pooled', temps);
    this.dispatchPooling(normed, pooled, seqLen, hiddenSize, pooling);

    // Linear projection: [1, hiddenSize] → [1, numLabels]
    const logits = this.createTemp(numLabels, 'exit_cls_logits', temps);
    this.dispatchLinear(pooled, weights.projectionWeight!, logits, 1, hiddenSize, numLabels, weights.projectionBias);

    // Softmax → class probabilities
    const outputSize = Math.ceil((numLabels * this.bpe) / 4) * 4;
    const probs = this.device.createBuffer({
      size: outputSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      label: 'exit_probs',
    });
    dispatchSoftmax({
      device: this.device,
      pipeline: this.softmaxPipeline!,
      input: logits,
      output: probs,
      rows: 1,
      cols: numLabels,
    });

    return probs;
  }

  private forwardEmbedding(
    normed: GPUBuffer,
    seqLen: number,
    temps: GPUBuffer[],
  ): GPUBuffer {
    const { hiddenSize, pooling = 'mean', normalize = false } = this.config;

    // Pool: [seqLen, hiddenSize] → [hiddenSize]
    const pooled = this.createTemp(hiddenSize, 'exit_pooled', temps);
    this.dispatchPooling(normed, pooled, seqLen, hiddenSize, pooling);

    if (!normalize) {
      // Promote pooled out of temps and return
      const idx = temps.indexOf(pooled);
      if (idx >= 0) temps.splice(idx, 1);
      return pooled;
    }

    // L2 normalize
    const outputSize = Math.ceil((hiddenSize * this.bpe) / 4) * 4;
    const normalized = this.device.createBuffer({
      size: outputSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      label: 'exit_normalized',
    });
    dispatchL2Normalize({
      device: this.device,
      pipeline: this.l2NormPipeline!,
      input: pooled,
      output: normalized,
      size: hiddenSize,
    });

    return normalized;
  }

  // ─── Private helpers ──────────────────────────────────────────────

  private createTemp(elements: number, label: string, temps: GPUBuffer[]): GPUBuffer {
    const buf = this.device.createBuffer({
      size: Math.ceil((elements * this.bpe) / 4) * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      label,
    });
    temps.push(buf);
    return buf;
  }

  private dispatchLinear(
    input: GPUBuffer,
    weight: GPUBuffer,
    output: GPUBuffer,
    M: number,
    K: number,
    N: number,
    bias?: GPUBuffer,
  ): void {
    const pipeline = bias ? this.linearBiasPipeline : this.linearPipeline;
    dispatchMatmul({
      device: this.device,
      pipeline,
      A: input,
      B: weight,
      C: output,
      M,
      K,
      N,
      bias,
    });
  }

  private dispatchPooling(
    input: GPUBuffer,
    output: GPUBuffer,
    seqLen: number,
    hiddenSize: number,
    pooling: PoolingStrategy,
  ): void {
    if (pooling === 'cls') {
      dispatchClsPool({
        device: this.device,
        pipeline: this.poolPipeline!,
        input,
        output,
        hiddenSize,
      });
    } else {
      dispatchMeanPool({
        device: this.device,
        pipeline: this.poolPipeline!,
        input,
        output,
        seqLen,
        hiddenSize,
      });
    }
  }
}

// ─── CPU reference functions ────────────────────────────────────────

export function cpuMeanPool(
  input: Float32Array,
  seqLen: number,
  hiddenSize: number,
): Float32Array {
  const output = new Float32Array(hiddenSize);
  for (let d = 0; d < hiddenSize; d++) {
    let sum = 0;
    for (let s = 0; s < seqLen; s++) {
      sum += input[s * hiddenSize + d];
    }
    output[d] = sum / seqLen;
  }
  return output;
}

export function cpuClsPool(
  input: Float32Array,
  hiddenSize: number,
): Float32Array {
  return input.slice(0, hiddenSize);
}

export function cpuL2Normalize(input: Float32Array): Float32Array {
  const output = new Float32Array(input.length);
  let sumSq = 0;
  for (let i = 0; i < input.length; i++) {
    sumSq += input[i] * input[i];
  }
  const invNorm = 1 / Math.sqrt(sumSq + 1e-12);
  for (let i = 0; i < input.length; i++) {
    output[i] = input[i] * invNorm;
  }
  return output;
}

export function cpuScale(input: Float32Array, invTemperature: number): Float32Array {
  const output = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) {
    output[i] = input[i] * invTemperature;
  }
  return output;
}

/**
 * CPU reference for the full early-exit head forward pass.
 */
export function cpuEarlyExitForward(
  input: Float32Array,
  seqLen: number,
  config: EarlyExitHeadConfig,
  weights: {
    normWeight: Float32Array;
    normBias?: Float32Array;
    projectionWeight?: Float32Array;
    projectionBias?: Float32Array;
  },
): Float32Array {
  const { hiddenSize, normType, normEpsilon, task, pooling = 'mean' } = config;

  // 1. LayerNorm
  let normed: Float32Array;
  if (normType === 'rmsnorm') {
    normed = cpuRmsNorm(input, weights.normWeight, seqLen, hiddenSize, normEpsilon);
  } else {
    normed = cpuLayerNorm(
      input,
      weights.normWeight,
      weights.normBias ?? new Float32Array(hiddenSize),
      seqLen,
      hiddenSize,
      normEpsilon,
    );
  }

  // 2. Task-specific forward
  switch (task) {
    case 'generation': {
      const vocabSize = config.vocabSize!;
      let logits = cpuMatmul(
        normed,
        weights.projectionWeight!,
        seqLen,
        hiddenSize,
        vocabSize,
        weights.projectionBias,
        true,
      );
      const temperature = config.temperature ?? 1.0;
      if (temperature !== 1.0) {
        logits = cpuScale(logits, 1.0 / temperature);
      }
      return logits;
    }
    case 'classification': {
      const pooled = pooling === 'cls'
        ? cpuClsPool(normed, hiddenSize)
        : cpuMeanPool(normed, seqLen, hiddenSize);
      const numLabels = config.numLabels!;
      const logits = cpuMatmul(
        pooled,
        weights.projectionWeight!,
        1,
        hiddenSize,
        numLabels,
        weights.projectionBias,
        true,
      );
      return cpuSoftmax(logits, 1, numLabels);
    }
    case 'embedding': {
      const pooled = pooling === 'cls'
        ? cpuClsPool(normed, hiddenSize)
        : cpuMeanPool(normed, seqLen, hiddenSize);
      if (config.normalize) {
        return cpuL2Normalize(pooled);
      }
      return pooled;
    }
  }
}
