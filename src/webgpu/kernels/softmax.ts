/** Workgroup size for softmax kernel (one workgroup per row) */
export const SOFTMAX_WORKGROUP_SIZE = 256;

export interface SoftmaxPipelineOptions {
  useF16: boolean;
}

export interface SoftmaxDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  input: GPUBuffer; // [rows, cols] row-major
  output: GPUBuffer; // [rows, cols] result
  rows: number;
  cols: number;
}

/**
 * Generates WGSL shader code for numerically stable row-wise softmax.
 * softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
 *
 * Two-pass implementation within a single dispatch:
 *   Pass 1: parallel reduction to find row maximum
 *   Pass 2: compute exp(x - max), reduce to find sum, normalize
 *
 * One workgroup processes one row. Threads stride over columns so
 * rows wider than WORKGROUP_SIZE are handled correctly.
 */
export function generateSoftmaxShader(options: SoftmaxPipelineOptions): string {
  const { useF16 } = options;
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';
  const minVal = useF16 ? `${ftype}(-65504.0)` : `${ftype}(-3.402823e+38)`;

  return `${enableLine}struct Dimensions {
  rows: u32,
  cols: u32,
}

@group(0) @binding(0) var<storage, read> input: array<${ftype}>;
@group(0) @binding(1) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(2) var<uniform> dims: Dimensions;

const WORKGROUP_SIZE: u32 = ${SOFTMAX_WORKGROUP_SIZE}u;

var<workgroup> wg_scratch: array<${ftype}, ${SOFTMAX_WORKGROUP_SIZE}>;

@compute @workgroup_size(${SOFTMAX_WORKGROUP_SIZE}, 1, 1)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let row = wid.x;
  let tid = lid.x;

  if (row >= dims.rows) {
    return;
  }

  let rowOffset = row * dims.cols;

  // ---- Pass 1: find row maximum via parallel reduction ----
  var localMax: ${ftype} = ${minVal};
  for (var i = tid; i < dims.cols; i = i + WORKGROUP_SIZE) {
    localMax = max(localMax, input[rowOffset + i]);
  }
  wg_scratch[tid] = localMax;
  workgroupBarrier();

  for (var s: u32 = WORKGROUP_SIZE / 2u; s > 0u; s = s / 2u) {
    if (tid < s) {
      wg_scratch[tid] = max(wg_scratch[tid], wg_scratch[tid + s]);
    }
    workgroupBarrier();
  }
  let rowMax = wg_scratch[0];
  workgroupBarrier();

  // ---- Pass 2: compute exp(x - max), sum, and normalize ----
  var localSum: ${ftype} = ${ftype}(0.0);
  for (var i = tid; i < dims.cols; i = i + WORKGROUP_SIZE) {
    let val = exp(input[rowOffset + i] - rowMax);
    output[rowOffset + i] = val;
    localSum = localSum + val;
  }
  wg_scratch[tid] = localSum;
  workgroupBarrier();

  for (var s: u32 = WORKGROUP_SIZE / 2u; s > 0u; s = s / 2u) {
    if (tid < s) {
      wg_scratch[tid] = wg_scratch[tid] + wg_scratch[tid + s];
    }
    workgroupBarrier();
  }
  let rowSum = wg_scratch[0];
  workgroupBarrier();

  for (var i = tid; i < dims.cols; i = i + WORKGROUP_SIZE) {
    output[rowOffset + i] = output[rowOffset + i] / rowSum;
  }
}`;
}

/**
 * Creates a WebGPU compute pipeline for softmax.
 */
export function createSoftmaxPipeline(
  device: GPUDevice,
  options: SoftmaxPipelineOptions,
): GPUComputePipeline {
  const code = generateSoftmaxShader(options);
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
 * Computes the number of workgroups to dispatch for softmax.
 * One workgroup per row.
 */
export function computeSoftmaxWorkgroups(rows: number): {
  x: number;
  y: number;
  z: number;
} {
  return { x: rows, y: 1, z: 1 };
}

/**
 * Dispatches a row-wise softmax on the GPU.
 * Creates a command buffer, encodes the compute pass, and submits it.
 */
export function dispatchSoftmax(params: SoftmaxDispatchParams): void {
  const { device, pipeline, input, output, rows, cols } = params;

  // Create uniform buffer for dimensions (2 × u32 = 8 bytes, already 4-byte aligned)
  const dimsData = new Uint32Array([rows, cols]);
  const dimsBuffer = device.createBuffer({
    size: 8,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'softmax_dims',
  });
  device.queue.writeBuffer(dimsBuffer, 0, dimsData);

  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: input } },
    { binding: 1, resource: { buffer: output } },
    { binding: 2, resource: { buffer: dimsBuffer } },
  ];

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });

  const workgroups = computeSoftmaxWorkgroups(rows);

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups.x, workgroups.y, workgroups.z);
  pass.end();

  device.queue.submit([encoder.finish()]);

  // Clean up the temporary dims buffer
  dimsBuffer.destroy();
}

/**
 * CPU reference implementation of numerically stable row-wise softmax.
 * softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
 *
 * Input: [rows, cols] row-major, each row is independently softmaxed.
 */
export function cpuSoftmax(
  input: Float32Array,
  rows: number,
  cols: number,
): Float32Array {
  const output = new Float32Array(rows * cols);
  for (let i = 0; i < rows; i++) {
    const rowOffset = i * cols;

    // Find row max
    let rowMax = -Infinity;
    for (let j = 0; j < cols; j++) {
      rowMax = Math.max(rowMax, input[rowOffset + j]);
    }

    // Compute exp(x - max) and sum
    let rowSum = 0;
    for (let j = 0; j < cols; j++) {
      const val = Math.exp(input[rowOffset + j] - rowMax);
      output[rowOffset + j] = val;
      rowSum += val;
    }

    // Normalize
    for (let j = 0; j < cols; j++) {
      output[rowOffset + j] /= rowSum;
    }
  }
  return output;
}
