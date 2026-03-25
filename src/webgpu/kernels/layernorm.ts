/** Workgroup size for layernorm kernel (one workgroup per row) */
export const LAYERNORM_WORKGROUP_SIZE = 256;

export type NormType = 'layernorm' | 'rmsnorm';

export interface LayerNormPipelineOptions {
  useF16: boolean;
  normType: NormType;
  epsilon?: number;
}

export interface LayerNormDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  input: GPUBuffer; // [rows, cols] row-major
  output: GPUBuffer; // [rows, cols] result
  gamma: GPUBuffer; // [cols] scale weights
  beta: GPUBuffer; // [cols] bias weights (ignored for rmsnorm but must be provided)
  rows: number;
  cols: number;
  epsilon: number;
}

/**
 * Generates WGSL shader code for layer normalization.
 *
 * LayerNorm: output = gamma * (x - mean) / sqrt(variance + epsilon) + beta
 * RMSNorm:   output = x * gamma / sqrt(mean(x^2) + epsilon)
 *
 * One workgroup processes one row. Threads stride over columns so
 * rows wider than WORKGROUP_SIZE are handled correctly.
 *
 * Pass 1: parallel reduction to compute mean (LayerNorm) or mean(x^2) (RMSNorm)
 * Pass 2 (LayerNorm only): parallel reduction to compute variance
 * Final: normalize and apply scale/bias
 */
export function generateLayerNormShader(options: LayerNormPipelineOptions): string {
  const { useF16, normType } = options;
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';
  const isRmsNorm = normType === 'rmsnorm';

  return `${enableLine}struct Params {
  rows: u32,
  cols: u32,
  epsilon: ${ftype},
}

@group(0) @binding(0) var<storage, read> input: array<${ftype}>;
@group(0) @binding(1) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(2) var<storage, read> gamma: array<${ftype}>;
@group(0) @binding(3) var<storage, read> beta: array<${ftype}>;
@group(0) @binding(4) var<uniform> params: Params;

const WORKGROUP_SIZE: u32 = ${LAYERNORM_WORKGROUP_SIZE}u;

var<workgroup> wg_scratch: array<${ftype}, ${LAYERNORM_WORKGROUP_SIZE}>;

@compute @workgroup_size(${LAYERNORM_WORKGROUP_SIZE}, 1, 1)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let row = wid.x;
  let tid = lid.x;

  if (row >= params.rows) {
    return;
  }

  let rowOffset = row * params.cols;
  let colsF = ${ftype}(params.cols);
${isRmsNorm ? generateRmsNormBody(ftype) : generateLayerNormBody(ftype)}
}`;
}

function generateLayerNormBody(ftype: string): string {
  return `
  // ---- Pass 1: compute mean via parallel reduction ----
  var localSum: ${ftype} = ${ftype}(0.0);
  for (var i = tid; i < params.cols; i = i + WORKGROUP_SIZE) {
    localSum = localSum + input[rowOffset + i];
  }
  wg_scratch[tid] = localSum;
  workgroupBarrier();

  for (var s: u32 = WORKGROUP_SIZE / 2u; s > 0u; s = s / 2u) {
    if (tid < s) {
      wg_scratch[tid] = wg_scratch[tid] + wg_scratch[tid + s];
    }
    workgroupBarrier();
  }
  let mean = wg_scratch[0] / colsF;
  workgroupBarrier();

  // ---- Pass 2: compute variance via parallel reduction ----
  var localVar: ${ftype} = ${ftype}(0.0);
  for (var i = tid; i < params.cols; i = i + WORKGROUP_SIZE) {
    let diff = input[rowOffset + i] - mean;
    localVar = localVar + diff * diff;
  }
  wg_scratch[tid] = localVar;
  workgroupBarrier();

  for (var s: u32 = WORKGROUP_SIZE / 2u; s > 0u; s = s / 2u) {
    if (tid < s) {
      wg_scratch[tid] = wg_scratch[tid] + wg_scratch[tid + s];
    }
    workgroupBarrier();
  }
  let variance = wg_scratch[0] / colsF;
  let invStd = ${ftype}(1.0) / sqrt(variance + params.epsilon);
  workgroupBarrier();

  // ---- Normalize and apply scale + bias ----
  for (var i = tid; i < params.cols; i = i + WORKGROUP_SIZE) {
    let normalized = (input[rowOffset + i] - mean) * invStd;
    output[rowOffset + i] = gamma[i] * normalized + beta[i];
  }`;
}

function generateRmsNormBody(ftype: string): string {
  return `
  // ---- Pass 1: compute mean(x^2) via parallel reduction ----
  var localSumSq: ${ftype} = ${ftype}(0.0);
  for (var i = tid; i < params.cols; i = i + WORKGROUP_SIZE) {
    let val = input[rowOffset + i];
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
  let meanSq = wg_scratch[0] / colsF;
  let invRms = ${ftype}(1.0) / sqrt(meanSq + params.epsilon);
  workgroupBarrier();

  // ---- Normalize and apply scale ----
  for (var i = tid; i < params.cols; i = i + WORKGROUP_SIZE) {
    output[rowOffset + i] = input[rowOffset + i] * invRms * gamma[i];
  }`;
}

/**
 * Creates a WebGPU compute pipeline for layer normalization.
 */
export function createLayerNormPipeline(
  device: GPUDevice,
  options: LayerNormPipelineOptions,
): GPUComputePipeline {
  const code = generateLayerNormShader(options);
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
 * Computes the number of workgroups to dispatch for layernorm.
 * One workgroup per row.
 */
export function computeLayerNormWorkgroups(rows: number): {
  x: number;
  y: number;
  z: number;
} {
  return { x: rows, y: 1, z: 1 };
}

/**
 * Dispatches a layer normalization on the GPU.
 * Creates a command buffer, encodes the compute pass, and submits it.
 */
export function dispatchLayerNorm(params: LayerNormDispatchParams): void {
  const { device, pipeline, input, output, gamma, beta, rows, cols, epsilon } = params;

  // Params buffer: 2 × u32 (rows, cols) + 1 × f32 (epsilon) = 12 bytes, 4-byte aligned
  const paramsBuffer = device.createBuffer({
    size: 12,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'layernorm_params',
  });

  // Write u32 rows, u32 cols, then f32 epsilon
  const paramsData = new ArrayBuffer(12);
  const u32View = new Uint32Array(paramsData, 0, 2);
  const f32View = new Float32Array(paramsData, 8, 1);
  u32View[0] = rows;
  u32View[1] = cols;
  f32View[0] = epsilon;
  device.queue.writeBuffer(paramsBuffer, 0, paramsData);

  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: input } },
    { binding: 1, resource: { buffer: output } },
    { binding: 2, resource: { buffer: gamma } },
    { binding: 3, resource: { buffer: beta } },
    { binding: 4, resource: { buffer: paramsBuffer } },
  ];

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });

  const workgroups = computeLayerNormWorkgroups(rows);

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
 * CPU reference implementation of LayerNorm.
 * LayerNorm(x) = gamma * (x - mean) / sqrt(variance + epsilon) + beta
 *
 * Input: [rows, cols] row-major, each row is independently normalized.
 */
export function cpuLayerNorm(
  input: Float32Array,
  gamma: Float32Array,
  beta: Float32Array,
  rows: number,
  cols: number,
  epsilon: number = 1e-5,
): Float32Array {
  const output = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const rowOffset = r * cols;

    // Compute mean
    let sum = 0;
    for (let c = 0; c < cols; c++) {
      sum += input[rowOffset + c];
    }
    const mean = sum / cols;

    // Compute variance
    let varSum = 0;
    for (let c = 0; c < cols; c++) {
      const diff = input[rowOffset + c] - mean;
      varSum += diff * diff;
    }
    const variance = varSum / cols;
    const invStd = 1 / Math.sqrt(variance + epsilon);

    // Normalize and apply scale + bias
    for (let c = 0; c < cols; c++) {
      const normalized = (input[rowOffset + c] - mean) * invStd;
      output[rowOffset + c] = gamma[c] * normalized + beta[c];
    }
  }
  return output;
}

/**
 * CPU reference implementation of RMSNorm.
 * RMSNorm(x) = x * gamma / sqrt(mean(x^2) + epsilon)
 *
 * Input: [rows, cols] row-major, each row is independently normalized.
 */
export function cpuRmsNorm(
  input: Float32Array,
  gamma: Float32Array,
  rows: number,
  cols: number,
  epsilon: number = 1e-5,
): Float32Array {
  const output = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const rowOffset = r * cols;

    // Compute mean(x^2)
    let sumSq = 0;
    for (let c = 0; c < cols; c++) {
      const val = input[rowOffset + c];
      sumSq += val * val;
    }
    const meanSq = sumSq / cols;
    const invRms = 1 / Math.sqrt(meanSq + epsilon);

    // Normalize and apply scale
    for (let c = 0; c < cols; c++) {
      output[rowOffset + c] = input[rowOffset + c] * invRms * gamma[c];
    }
  }
  return output;
}
