/** Tile size for the tiled matmul workgroup (16x16 threads) */
export const MATMUL_TILE_SIZE = 16;

export interface MatmulPipelineOptions {
  withBias: boolean;
  useF16: boolean;
  /** If true, B is stored as [N, K] and the kernel computes A @ B^T (for nn.Linear weight layout) */
  transposeB?: boolean;
}

export interface MatmulDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  A: GPUBuffer; // [M, K] row-major
  B: GPUBuffer; // [K, N] row-major
  C: GPUBuffer; // [M, N] output
  M: number;
  K: number;
  N: number;
  bias?: GPUBuffer; // [N] optional
}

/**
 * Generates WGSL shader code for tiled matrix multiplication.
 * C = A × B [+ bias]
 * A: [M, K], B: [K, N], C: [M, N], bias: [N] (optional)
 *
 * Uses 16×16 tiled workgroups with shared memory for reasonable throughput.
 */
export function generateMatmulShader(options: MatmulPipelineOptions): string {
  const { withBias, useF16, transposeB } = options;
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';
  const biasBinding = withBias
    ? `\n@group(0) @binding(4) var<storage, read> bias: array<${ftype}>;`
    : '';
  const biasAdd = withBias ? ` + bias[col]` : '';
  // When transposeB is true, B is stored as [N, K] and we read B^T[bRow, col] = B[col * K + bRow]
  const bIndex = transposeB ? 'col * dims.K + bRow' : 'bRow * dims.N + col';

  return `${enableLine}struct Dimensions {
  M: u32,
  K: u32,
  N: u32,
}

@group(0) @binding(0) var<storage, read> A: array<${ftype}>;
@group(0) @binding(1) var<storage, read> B: array<${ftype}>;
@group(0) @binding(2) var<storage, read_write> C: array<${ftype}>;
@group(0) @binding(3) var<uniform> dims: Dimensions;${biasBinding}

const TILE_SIZE: u32 = ${MATMUL_TILE_SIZE}u;

var<workgroup> tileA: array<${ftype}, ${MATMUL_TILE_SIZE * MATMUL_TILE_SIZE}>;
var<workgroup> tileB: array<${ftype}, ${MATMUL_TILE_SIZE * MATMUL_TILE_SIZE}>;

@compute @workgroup_size(${MATMUL_TILE_SIZE}, ${MATMUL_TILE_SIZE}, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = gid.y;
  let col = gid.x;
  let localRow = lid.y;
  let localCol = lid.x;

  var sum: ${ftype} = ${ftype}(0.0);

  let numTiles = (dims.K + TILE_SIZE - 1u) / TILE_SIZE;

  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let aCol = t * TILE_SIZE + localCol;
    if (row < dims.M && aCol < dims.K) {
      tileA[localRow * TILE_SIZE + localCol] = A[row * dims.K + aCol];
    } else {
      tileA[localRow * TILE_SIZE + localCol] = ${ftype}(0.0);
    }

    let bRow = t * TILE_SIZE + localRow;
    if (bRow < dims.K && col < dims.N) {
      tileB[localRow * TILE_SIZE + localCol] = B[${bIndex}];
    } else {
      tileB[localRow * TILE_SIZE + localCol] = ${ftype}(0.0);
    }

    workgroupBarrier();

    for (var k: u32 = 0u; k < TILE_SIZE; k = k + 1u) {
      sum = sum + tileA[localRow * TILE_SIZE + k] * tileB[k * TILE_SIZE + localCol];
    }

    workgroupBarrier();
  }

  if (row < dims.M && col < dims.N) {
    C[row * dims.N + col] = sum${biasAdd};
  }
}`;
}

/**
 * Creates a WebGPU compute pipeline for matrix multiplication.
 */
export function createMatmulPipeline(
  device: GPUDevice,
  options: MatmulPipelineOptions,
): GPUComputePipeline {
  const code = generateMatmulShader(options);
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
 * Computes the number of workgroups to dispatch for a matmul of output size [M, N].
 * x covers columns (N), y covers rows (M).
 */
export function computeMatmulWorkgroups(
  M: number,
  N: number,
  tileSize: number = MATMUL_TILE_SIZE,
): { x: number; y: number; z: number } {
  return {
    x: Math.ceil(N / tileSize),
    y: Math.ceil(M / tileSize),
    z: 1,
  };
}

/**
 * Dispatches a matrix multiplication on the GPU.
 * Creates a command buffer, encodes the compute pass, and submits it.
 */
export function dispatchMatmul(params: MatmulDispatchParams): void {
  const { device, pipeline, A, B, C, M, K, N, bias } = params;

  // Create uniform buffer for dimensions (3 × u32 = 12 bytes, already 4-byte aligned)
  const dimsData = new Uint32Array([M, K, N]);
  const dimsBuffer = device.createBuffer({
    size: 12,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'matmul_dims',
  });
  device.queue.writeBuffer(dimsBuffer, 0, dimsData);

  // Build bind group entries
  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: A } },
    { binding: 1, resource: { buffer: B } },
    { binding: 2, resource: { buffer: C } },
    { binding: 3, resource: { buffer: dimsBuffer } },
  ];
  if (bias) {
    entries.push({ binding: 4, resource: { buffer: bias } });
  }

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });

  const workgroups = computeMatmulWorkgroups(M, N);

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
 * CPU reference implementation of matrix multiplication for testing.
 * C = A × B [+ bias]
 * A: [M, K], B: [K, N], C: [M, N], bias: [N] (optional)
 */
export function cpuMatmul(
  A: Float32Array,
  B: Float32Array,
  M: number,
  K: number,
  N: number,
  bias?: Float32Array,
  transposeB?: boolean,
): Float32Array {
  const C = new Float32Array(M * N);
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < N; j++) {
      let sum = 0;
      for (let k = 0; k < K; k++) {
        const bVal = transposeB ? B[j * K + k] : B[k * N + j];
        sum += A[i * K + k] * bVal;
      }
      if (bias) {
        sum += bias[j];
      }
      C[i * N + j] = sum;
    }
  }
  return C;
}
