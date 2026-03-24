/** Workgroup size for embedding lookup kernel */
export const EMBEDDING_WORKGROUP_SIZE = 256;

export interface EmbeddingPipelineOptions {
  useF16: boolean;
  withPositionalEmbedding: boolean;
}

export interface EmbeddingDispatchParams {
  device: GPUDevice;
  pipeline: GPUComputePipeline;
  tokenIds: GPUBuffer; // [seqLen] u32
  tokenEmbedding: GPUBuffer; // [vocabSize, hiddenSize] f32/f16
  output: GPUBuffer; // [seqLen, hiddenSize] f32/f16
  seqLen: number;
  hiddenSize: number;
  positionEmbedding?: GPUBuffer; // [maxPositions, hiddenSize] f32/f16
  positions?: GPUBuffer; // [seqLen] u32 — explicit position indices
}

/**
 * Generates WGSL shader code for token embedding lookup.
 * For each token at position i, copies row tokenIds[i] from the embedding matrix.
 * Optionally adds learned positional embeddings (BERT-style).
 * RoPE models skip positional embedding (applied later in attention).
 */
export function generateEmbeddingShader(options: EmbeddingPipelineOptions): string {
  const { useF16, withPositionalEmbedding } = options;
  const ftype = useF16 ? 'f16' : 'f32';
  const enableLine = useF16 ? 'enable f16;\n\n' : '';

  const posBindings = withPositionalEmbedding
    ? `
@group(0) @binding(4) var<storage, read> pos_embed: array<${ftype}>;
@group(0) @binding(5) var<storage, read> positions: array<u32>;`
    : '';

  const posAdd = withPositionalEmbedding
    ? `
  let positionId = positions[pos];
  value = value + pos_embed[positionId * dims.hiddenSize + dim];`
    : '';

  return `${enableLine}struct Dims {
  seqLen: u32,
  hiddenSize: u32,
}

@group(0) @binding(0) var<storage, read> token_ids: array<u32>;
@group(0) @binding(1) var<storage, read> token_embed: array<${ftype}>;
@group(0) @binding(2) var<storage, read_write> output: array<${ftype}>;
@group(0) @binding(3) var<uniform> dims: Dims;${posBindings}

@compute @workgroup_size(${EMBEDDING_WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let total = dims.seqLen * dims.hiddenSize;
  if (idx >= total) { return; }

  let pos = idx / dims.hiddenSize;
  let dim = idx % dims.hiddenSize;

  let tokenId = token_ids[pos];
  var value = token_embed[tokenId * dims.hiddenSize + dim];${posAdd}

  output[idx] = value;
}`;
}

/**
 * Creates a WebGPU compute pipeline for embedding lookup.
 */
export function createEmbeddingPipeline(
  device: GPUDevice,
  options: EmbeddingPipelineOptions,
): GPUComputePipeline {
  const code = generateEmbeddingShader(options);
  const shaderModule = device.createShaderModule({ code });
  return device.createComputePipeline({
    layout: 'auto',
    compute: { module: shaderModule, entryPoint: 'main' },
  });
}

/**
 * Computes the number of workgroups for embedding dispatch.
 */
export function computeEmbeddingWorkgroups(
  totalElements: number,
): { x: number; y: number; z: number } {
  return {
    x: Math.ceil(totalElements / EMBEDDING_WORKGROUP_SIZE),
    y: 1,
    z: 1,
  };
}

/**
 * Dispatches the embedding lookup kernel on the GPU.
 * If withPositionalEmbedding pipeline is used but no positions buffer is provided,
 * creates a sequential positions buffer (0, 1, 2, ...).
 */
export function dispatchEmbedding(params: EmbeddingDispatchParams): void {
  const {
    device,
    pipeline,
    tokenIds,
    tokenEmbedding,
    output,
    seqLen,
    hiddenSize,
    positionEmbedding,
    positions,
  } = params;

  // Create uniform buffer for dimensions (2 × u32 = 8 bytes)
  const dimsData = new Uint32Array([seqLen, hiddenSize]);
  const dimsBuffer = device.createBuffer({
    size: 8,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    label: 'embedding_dims',
  });
  device.queue.writeBuffer(dimsBuffer, 0, dimsData);

  // Build bind group entries
  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: tokenIds } },
    { binding: 1, resource: { buffer: tokenEmbedding } },
    { binding: 2, resource: { buffer: output } },
    { binding: 3, resource: { buffer: dimsBuffer } },
  ];

  // Handle positional embedding bindings
  let tempPositionsBuffer: GPUBuffer | null = null;
  if (positionEmbedding) {
    entries.push({ binding: 4, resource: { buffer: positionEmbedding } });

    if (positions) {
      entries.push({ binding: 5, resource: { buffer: positions } });
    } else {
      // Create sequential positions: [0, 1, 2, ..., seqLen-1]
      const seqPositions = new Uint32Array(seqLen);
      for (let i = 0; i < seqLen; i++) {
        seqPositions[i] = i;
      }
      const posSize = Math.ceil((seqLen * 4) / 4) * 4; // already 4-byte aligned
      tempPositionsBuffer = device.createBuffer({
        size: posSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        label: 'embedding_seq_positions',
      });
      device.queue.writeBuffer(tempPositionsBuffer, 0, seqPositions);
      entries.push({ binding: 5, resource: { buffer: tempPositionsBuffer } });
    }
  }

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });

  const totalElements = seqLen * hiddenSize;
  const workgroups = computeEmbeddingWorkgroups(totalElements);

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(workgroups.x, workgroups.y, workgroups.z);
  pass.end();

  device.queue.submit([encoder.finish()]);

  // Cleanup temporary buffers
  dimsBuffer.destroy();
  if (tempPositionsBuffer) {
    tempPositionsBuffer.destroy();
  }
}

/**
 * CPU reference implementation of embedding lookup for testing.
 */
export function cpuEmbedding(
  tokenIds: Uint32Array,
  tokenEmbedding: Float32Array,
  seqLen: number,
  hiddenSize: number,
  positionEmbedding?: Float32Array,
  positions?: Uint32Array,
): Float32Array {
  const output = new Float32Array(seqLen * hiddenSize);

  for (let pos = 0; pos < seqLen; pos++) {
    const tokenId = tokenIds[pos];
    for (let dim = 0; dim < hiddenSize; dim++) {
      let value = tokenEmbedding[tokenId * hiddenSize + dim];

      if (positionEmbedding) {
        const positionId = positions ? positions[pos] : pos;
        value += positionEmbedding[positionId * hiddenSize + dim];
      }

      output[pos * hiddenSize + dim] = value;
    }
  }

  return output;
}
