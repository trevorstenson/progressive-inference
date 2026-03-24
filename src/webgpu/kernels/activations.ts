/** Workgroup size for element-wise compute kernels */
export const ELEMENTWISE_WORKGROUP_SIZE = 256;

export interface ElementWisePipelineOptions {
  useF16: boolean;
}

export interface UnaryDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  input: GPUBuffer;
  output: GPUBuffer;
  size: number;
}

export interface BinaryDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  a: GPUBuffer;
  b: GPUBuffer;
  output: GPUBuffer;
  size: number;
}

// ─── Workgroup helper ───────────────────────────────────────────────

export function computeElementWiseWorkgroups(size: number): { x: number; y: number; z: number } {
  return { x: Math.ceil(size / ELEMENTWISE_WORKGROUP_SIZE), y: 1, z: 1 };
}

// ─── GELU ───────────────────────────────────────────────────────────

/**
 * Generates WGSL shader for GELU activation.
 * GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
 */
export function generateGeluShader(options: ElementWisePipelineOptions): string {
  const ftype = options.useF16 ? 'f16' : 'f32';
  const enableLine = options.useF16 ? 'enable f16;\n\n' : '';

  return `${enableLine}@group(0) @binding(0) var<storage, read> input: array<${ftype}>;
@group(0) @binding(1) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(2) var<uniform> size: u32;

const SQRT_2_OVER_PI: ${ftype} = ${ftype}(0.7978845608);
const GELU_COEFF: ${ftype} = ${ftype}(0.044715);

@compute @workgroup_size(${ELEMENTWISE_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= size) { return; }
  let x = input[idx];
  let inner = SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x);
  output[idx] = ${ftype}(0.5) * x * (${ftype}(1.0) + tanh(inner));
}`;
}

export function createGeluPipeline(
  device: GPUDevice,
  options: ElementWisePipelineOptions,
): GPUComputePipeline {
  const code = generateGeluShader(options);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' },
  });
}

export function dispatchGelu(params: UnaryDispatchParams): void {
  dispatchUnary(params);
}

export function cpuGelu(input: Float32Array): Float32Array {
  const output = new Float32Array(input.length);
  const SQRT_2_OVER_PI = 0.7978845608;
  const COEFF = 0.044715;
  for (let i = 0; i < input.length; i++) {
    const x = input[i];
    const inner = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
    output[i] = 0.5 * x * (1.0 + Math.tanh(inner));
  }
  return output;
}

// ─── SiLU (Swish) ──────────────────────────────────────────────────

/**
 * Generates WGSL shader for SiLU activation.
 * SiLU(x) = x / (1 + exp(-x))
 */
export function generateSiluShader(options: ElementWisePipelineOptions): string {
  const ftype = options.useF16 ? 'f16' : 'f32';
  const enableLine = options.useF16 ? 'enable f16;\n\n' : '';

  return `${enableLine}@group(0) @binding(0) var<storage, read> input: array<${ftype}>;
@group(0) @binding(1) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(2) var<uniform> size: u32;

@compute @workgroup_size(${ELEMENTWISE_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= size) { return; }
  let x = input[idx];
  output[idx] = x / (${ftype}(1.0) + exp(-x));
}`;
}

export function createSiluPipeline(
  device: GPUDevice,
  options: ElementWisePipelineOptions,
): GPUComputePipeline {
  const code = generateSiluShader(options);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' },
  });
}

export function dispatchSilu(params: UnaryDispatchParams): void {
  dispatchUnary(params);
}

export function cpuSilu(input: Float32Array): Float32Array {
  const output = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) {
    const x = input[i];
    output[i] = x / (1.0 + Math.exp(-x));
  }
  return output;
}

// ─── Element-wise Add ───────────────────────────────────────────────

/**
 * Generates WGSL shader for element-wise addition.
 * output[i] = a[i] + b[i]
 */
export function generateAddShader(options: ElementWisePipelineOptions): string {
  const ftype = options.useF16 ? 'f16' : 'f32';
  const enableLine = options.useF16 ? 'enable f16;\n\n' : '';

  return `${enableLine}@group(0) @binding(0) var<storage, read> a: array<${ftype}>;
@group(0) @binding(1) var<storage, read> b: array<${ftype}>;
@group(0) @binding(2) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(3) var<uniform> size: u32;

@compute @workgroup_size(${ELEMENTWISE_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= size) { return; }
  output[idx] = a[idx] + b[idx];
}`;
}

export function createAddPipeline(
  device: GPUDevice,
  options: ElementWisePipelineOptions,
): GPUComputePipeline {
  const code = generateAddShader(options);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' },
  });
}

export function dispatchAdd(params: BinaryDispatchParams): void {
  dispatchBinary(params);
}

export function cpuAdd(a: Float32Array, b: Float32Array): Float32Array {
  const output = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) {
    output[i] = a[i] + b[i];
  }
  return output;
}

// ─── Element-wise Multiply ──────────────────────────────────────────

/**
 * Generates WGSL shader for element-wise multiplication.
 * output[i] = a[i] * b[i]
 */
export function generateMulShader(options: ElementWisePipelineOptions): string {
  const ftype = options.useF16 ? 'f16' : 'f32';
  const enableLine = options.useF16 ? 'enable f16;\n\n' : '';

  return `${enableLine}@group(0) @binding(0) var<storage, read> a: array<${ftype}>;
@group(0) @binding(1) var<storage, read> b: array<${ftype}>;
@group(0) @binding(2) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(3) var<uniform> size: u32;

@compute @workgroup_size(${ELEMENTWISE_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= size) { return; }
  output[idx] = a[idx] * b[idx];
}`;
}

export function createMulPipeline(
  device: GPUDevice,
  options: ElementWisePipelineOptions,
): GPUComputePipeline {
  const code = generateMulShader(options);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' },
  });
}

export function dispatchMul(params: BinaryDispatchParams): void {
  dispatchBinary(params);
}

export function cpuMul(a: Float32Array, b: Float32Array): Float32Array {
  const output = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) {
    output[i] = a[i] * b[i];
  }
  return output;
}

// ─── Shared dispatch helpers ────────────────────────────────────────

function dispatchUnary(params: UnaryDispatchParams): void {
  const { device, pipeline, input, output, size } = params;

  const sizeData = new Uint32Array([size]);
  const sizeBuffer = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'elementwise_size',
  });
  device.queue.writeBuffer(sizeBuffer, 0, sizeData);

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: input } },
      { binding: 1, resource: { buffer: output } },
      { binding: 2, resource: { buffer: sizeBuffer } },
    ],
  });

  const workgroups = computeElementWiseWorkgroups(size);
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups.x, workgroups.y, workgroups.z);
  pass.end();

  device.queue.submit([encoder.finish()]);
  sizeBuffer.destroy();
}

function dispatchBinary(params: BinaryDispatchParams): void {
  const { device, pipeline, a, b, output, size } = params;

  const sizeData = new Uint32Array([size]);
  const sizeBuffer = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'elementwise_size',
  });
  device.queue.writeBuffer(sizeBuffer, 0, sizeData);

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: a } },
      { binding: 1, resource: { buffer: b } },
      { binding: 2, resource: { buffer: output } },
      { binding: 3, resource: { buffer: sizeBuffer } },
    ],
  });

  const workgroups = computeElementWiseWorkgroups(size);
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups.x, workgroups.y, workgroups.z);
  pass.end();

  device.queue.submit([encoder.finish()]);
  sizeBuffer.destroy();
}
