import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  generateEmbeddingShader,
  createEmbeddingPipeline,
  computeEmbeddingWorkgroups,
  dispatchEmbedding,
  cpuEmbedding,
  EMBEDDING_WORKGROUP_SIZE,
} from '../kernels/embedding.js';

// Mock GPUBufferUsage constants (not available in Node.js test env)
function setupGPUBufferUsage() {
  (globalThis as Record<string, unknown>).GPUBufferUsage = {
    STORAGE: 0x0080,
    COPY_DST: 0x0008,
    COPY_SRC: 0x0004,
    UNIFORM: 0x0040,
  };
}

function createMockDevice() {
  const mockShaderModule = {};
  const mockBindGroupLayout = {};
  const mockPipeline = {
    getBindGroupLayout: vi.fn().mockReturnValue(mockBindGroupLayout),
  };
  const mockBindGroup = {};
  const mockComputePass = {
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
    dispatchWorkgroups: vi.fn(),
    end: vi.fn(),
  };
  const mockCommandBuffer = {};
  const mockEncoder = {
    beginComputePass: vi.fn().mockReturnValue(mockComputePass),
    finish: vi.fn().mockReturnValue(mockCommandBuffer),
  };

  const mockDevice = {
    createShaderModule: vi.fn().mockReturnValue(mockShaderModule),
    createComputePipeline: vi.fn().mockReturnValue(mockPipeline),
    createBindGroup: vi.fn().mockReturnValue(mockBindGroup),
    createCommandEncoder: vi.fn().mockReturnValue(mockEncoder),
    createBuffer: vi.fn((descriptor: { label?: string; size: number; usage: number }) => ({
      label: descriptor.label ?? '',
      size: descriptor.size,
      usage: descriptor.usage,
      destroy: vi.fn(),
    })),
    queue: {
      writeBuffer: vi.fn(),
      submit: vi.fn(),
    },
  };

  return {
    device: mockDevice as unknown as GPUDevice,
    mocks: {
      shaderModule: mockShaderModule,
      pipeline: mockPipeline as unknown as GPUComputePipeline,
      bindGroupLayout: mockBindGroupLayout,
      bindGroup: mockBindGroup,
      computePass: mockComputePass,
      commandBuffer: mockCommandBuffer,
      encoder: mockEncoder,
    },
  };
}

describe('embedding kernel', () => {
  beforeEach(() => {
    setupGPUBufferUsage();
  });

  // ─── Shader generation ─────────────────────────────────────────

  describe('generateEmbeddingShader', () => {
    it('generates fp32 shader without positional embedding', () => {
      const code = generateEmbeddingShader({ useF16: false, withPositionalEmbedding: false });

      expect(code).toContain('array<f32>');
      expect(code).toContain('token_ids: array<u32>');
      expect(code).toContain('token_embed: array<f32>');
      expect(code).toContain('output: array<f32>');
      expect(code).toContain(`@workgroup_size(${EMBEDDING_WORKGROUP_SIZE})`);
      expect(code).toContain('token_embed[tokenId * dims.hiddenSize + dim]');
      expect(code).not.toContain('pos_embed');
      expect(code).not.toContain('positions');
      expect(code).not.toContain('enable f16');
    });

    it('generates fp32 shader with positional embedding', () => {
      const code = generateEmbeddingShader({ useF16: false, withPositionalEmbedding: true });

      expect(code).toContain('array<f32>');
      expect(code).toContain('token_embed: array<f32>');
      expect(code).toContain('pos_embed: array<f32>');
      expect(code).toContain('positions: array<u32>');
      expect(code).toContain('positionId * dims.hiddenSize + dim');
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 shader without positional embedding', () => {
      const code = generateEmbeddingShader({ useF16: true, withPositionalEmbedding: false });

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
      expect(code).toContain('token_ids: array<u32>');
      expect(code).not.toContain('pos_embed');
    });

    it('generates fp16 shader with positional embedding', () => {
      const code = generateEmbeddingShader({ useF16: true, withPositionalEmbedding: true });

      expect(code).toContain('enable f16;');
      expect(code).toContain('token_embed: array<f16>');
      expect(code).toContain('pos_embed: array<f16>');
      expect(code).toContain('positions: array<u32>');
    });

    it('includes dims uniform struct with seqLen and hiddenSize', () => {
      const code = generateEmbeddingShader({ useF16: false, withPositionalEmbedding: false });

      expect(code).toContain('struct Dims');
      expect(code).toContain('seqLen: u32');
      expect(code).toContain('hiddenSize: u32');
      expect(code).toContain('var<uniform> dims: Dims');
    });

    it('uses correct bindings for token-only variant', () => {
      const code = generateEmbeddingShader({ useF16: false, withPositionalEmbedding: false });

      expect(code).toContain('@group(0) @binding(0) var<storage, read> token_ids');
      expect(code).toContain('@group(0) @binding(1) var<storage, read> token_embed');
      expect(code).toContain('@group(0) @binding(2) var<storage, read_write> output');
      expect(code).toContain('@group(0) @binding(3) var<uniform> dims');
      expect(code).not.toContain('@binding(4)');
      expect(code).not.toContain('@binding(5)');
    });

    it('uses correct bindings for positional variant', () => {
      const code = generateEmbeddingShader({ useF16: false, withPositionalEmbedding: true });

      expect(code).toContain('@group(0) @binding(4) var<storage, read> pos_embed');
      expect(code).toContain('@group(0) @binding(5) var<storage, read> positions');
    });

    it('includes bounds check for total elements', () => {
      const code = generateEmbeddingShader({ useF16: false, withPositionalEmbedding: false });

      expect(code).toContain('let total = dims.seqLen * dims.hiddenSize');
      expect(code).toContain('if (idx >= total) { return; }');
    });

    it('computes position and dimension from flat index', () => {
      const code = generateEmbeddingShader({ useF16: false, withPositionalEmbedding: false });

      expect(code).toContain('let pos = idx / dims.hiddenSize');
      expect(code).toContain('let dim = idx % dims.hiddenSize');
    });
  });

  // ─── Workgroup computation ─────────────────────────────────────

  describe('computeEmbeddingWorkgroups', () => {
    it('computes correct workgroups for exact multiples', () => {
      const result = computeEmbeddingWorkgroups(EMBEDDING_WORKGROUP_SIZE);
      expect(result).toEqual({ x: 1, y: 1, z: 1 });
    });

    it('computes correct workgroups for non-multiples', () => {
      const result = computeEmbeddingWorkgroups(EMBEDDING_WORKGROUP_SIZE + 1);
      expect(result).toEqual({ x: 2, y: 1, z: 1 });
    });

    it('handles large embedding sizes', () => {
      // 128k vocab × 768 hidden = ~100M elements
      const totalElements = 512 * 768; // seqLen=512, hiddenSize=768
      const result = computeEmbeddingWorkgroups(totalElements);
      expect(result.x).toBe(Math.ceil(totalElements / EMBEDDING_WORKGROUP_SIZE));
      expect(result.y).toBe(1);
      expect(result.z).toBe(1);
    });

    it('handles single element', () => {
      const result = computeEmbeddingWorkgroups(1);
      expect(result).toEqual({ x: 1, y: 1, z: 1 });
    });
  });

  // ─── Pipeline creation ─────────────────────────────────────────

  describe('createEmbeddingPipeline', () => {
    it('creates pipeline with correct shader module', () => {
      const { device } = createMockDevice();
      const pipeline = createEmbeddingPipeline(device, {
        useF16: false,
        withPositionalEmbedding: false,
      });

      expect(device.createShaderModule).toHaveBeenCalledTimes(1);
      expect(device.createComputePipeline).toHaveBeenCalledWith({
        layout: 'auto',
        compute: {
          module: expect.anything(),
          entryPoint: 'main',
        },
      });
      expect(pipeline).toBeDefined();
    });

    it('creates pipeline for positional embedding variant', () => {
      const { device } = createMockDevice();
      createEmbeddingPipeline(device, {
        useF16: false,
        withPositionalEmbedding: true,
      });

      const shaderCode = (device.createShaderModule as ReturnType<typeof vi.fn>).mock.calls[0][0].code;
      expect(shaderCode).toContain('pos_embed');
      expect(shaderCode).toContain('positions');
    });

    it('creates pipeline for fp16 variant', () => {
      const { device } = createMockDevice();
      createEmbeddingPipeline(device, {
        useF16: true,
        withPositionalEmbedding: false,
      });

      const shaderCode = (device.createShaderModule as ReturnType<typeof vi.fn>).mock.calls[0][0].code;
      expect(shaderCode).toContain('enable f16;');
      expect(shaderCode).toContain('array<f16>');
    });
  });

  // ─── Dispatch mechanics ────────────────────────────────────────

  describe('dispatchEmbedding', () => {
    it('dispatches token-only embedding correctly', () => {
      const { device, mocks } = createMockDevice();
      const tokenIds = { label: 'tokenIds' } as unknown as GPUBuffer;
      const tokenEmbed = { label: 'tokenEmbed' } as unknown as GPUBuffer;
      const output = { label: 'output' } as unknown as GPUBuffer;

      dispatchEmbedding({
        device,
        pipeline: mocks.pipeline,
        tokenIds,
        tokenEmbedding: tokenEmbed,
        output,
        seqLen: 8,
        hiddenSize: 64,
      });

      // Should create dims buffer (8 bytes: 2 × u32)
      expect(device.createBuffer).toHaveBeenCalledWith(
        expect.objectContaining({
          size: 8,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          label: 'embedding_dims',
        }),
      );

      // Should write dims data
      expect(device.queue.writeBuffer).toHaveBeenCalledWith(
        expect.anything(),
        0,
        new Uint32Array([8, 64]),
      );

      // Should create bind group with 4 entries (no positional)
      expect(device.createBindGroup).toHaveBeenCalledWith(
        expect.objectContaining({
          entries: expect.arrayContaining([
            { binding: 0, resource: { buffer: tokenIds } },
            { binding: 1, resource: { buffer: tokenEmbed } },
            { binding: 2, resource: { buffer: output } },
          ]),
        }),
      );
      const bindGroupCall = (device.createBindGroup as ReturnType<typeof vi.fn>).mock.calls[0][0];
      expect(bindGroupCall.entries).toHaveLength(4); // tokenIds, tokenEmbed, output, dims

      // Should dispatch correct workgroups
      const totalElements = 8 * 64;
      const expectedX = Math.ceil(totalElements / EMBEDDING_WORKGROUP_SIZE);
      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(expectedX, 1, 1);

      // Should submit
      expect(device.queue.submit).toHaveBeenCalledWith([mocks.commandBuffer]);
    });

    it('dispatches with positional embedding and explicit positions', () => {
      const { device, mocks } = createMockDevice();
      const tokenIds = { label: 'tokenIds' } as unknown as GPUBuffer;
      const tokenEmbed = { label: 'tokenEmbed' } as unknown as GPUBuffer;
      const output = { label: 'output' } as unknown as GPUBuffer;
      const posEmbed = { label: 'posEmbed' } as unknown as GPUBuffer;
      const positions = { label: 'positions' } as unknown as GPUBuffer;

      dispatchEmbedding({
        device,
        pipeline: mocks.pipeline,
        tokenIds,
        tokenEmbedding: tokenEmbed,
        output,
        seqLen: 4,
        hiddenSize: 32,
        positionEmbedding: posEmbed,
        positions,
      });

      // Should create bind group with 6 entries
      const bindGroupCall = (device.createBindGroup as ReturnType<typeof vi.fn>).mock.calls[0][0];
      expect(bindGroupCall.entries).toHaveLength(6);
      expect(bindGroupCall.entries[4]).toEqual({ binding: 4, resource: { buffer: posEmbed } });
      expect(bindGroupCall.entries[5]).toEqual({ binding: 5, resource: { buffer: positions } });
    });

    it('creates sequential positions buffer when positionEmbedding given but no positions', () => {
      const { device, mocks } = createMockDevice();
      const tokenIds = { label: 'tokenIds' } as unknown as GPUBuffer;
      const tokenEmbed = { label: 'tokenEmbed' } as unknown as GPUBuffer;
      const output = { label: 'output' } as unknown as GPUBuffer;
      const posEmbed = { label: 'posEmbed' } as unknown as GPUBuffer;

      dispatchEmbedding({
        device,
        pipeline: mocks.pipeline,
        tokenIds,
        tokenEmbedding: tokenEmbed,
        output,
        seqLen: 4,
        hiddenSize: 16,
        positionEmbedding: posEmbed,
      });

      // Should create a temporary positions buffer
      expect(device.createBuffer).toHaveBeenCalledWith(
        expect.objectContaining({
          label: 'embedding_seq_positions',
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        }),
      );

      // Should write sequential positions [0, 1, 2, 3]
      const writeBufferCalls = (device.queue.writeBuffer as ReturnType<typeof vi.fn>).mock.calls;
      const positionsWriteCall = writeBufferCalls.find(
        (call: unknown[]) => {
          const data = call[2];
          return data instanceof Uint32Array && data.length === 4 && data[0] === 0 && data[3] === 3;
        },
      );
      expect(positionsWriteCall).toBeDefined();

      // Should have 6 bind group entries
      const bindGroupCall = (device.createBindGroup as ReturnType<typeof vi.fn>).mock.calls[0][0];
      expect(bindGroupCall.entries).toHaveLength(6);
    });

    it('destroys temporary dims buffer after dispatch', () => {
      const { device, mocks } = createMockDevice();
      const tokenIds = {} as unknown as GPUBuffer;
      const tokenEmbed = {} as unknown as GPUBuffer;
      const output = {} as unknown as GPUBuffer;

      dispatchEmbedding({
        device,
        pipeline: mocks.pipeline,
        tokenIds,
        tokenEmbedding: tokenEmbed,
        output,
        seqLen: 2,
        hiddenSize: 8,
      });

      // The dims buffer should be destroyed
      const createdBuffers = (device.createBuffer as ReturnType<typeof vi.fn>).mock.results;
      const dimsBuffer = createdBuffers.find(
        (r: { value: { label: string } }) => r.value.label === 'embedding_dims',
      );
      expect(dimsBuffer).toBeDefined();
      expect(dimsBuffer!.value.destroy).toHaveBeenCalled();
    });

    it('destroys temporary positions buffer when auto-created', () => {
      const { device, mocks } = createMockDevice();
      const posEmbed = { label: 'posEmbed' } as unknown as GPUBuffer;

      dispatchEmbedding({
        device,
        pipeline: mocks.pipeline,
        tokenIds: {} as unknown as GPUBuffer,
        tokenEmbedding: {} as unknown as GPUBuffer,
        output: {} as unknown as GPUBuffer,
        seqLen: 3,
        hiddenSize: 4,
        positionEmbedding: posEmbed,
      });

      const createdBuffers = (device.createBuffer as ReturnType<typeof vi.fn>).mock.results;
      const posBuffer = createdBuffers.find(
        (r: { value: { label: string } }) => r.value.label === 'embedding_seq_positions',
      );
      expect(posBuffer).toBeDefined();
      expect(posBuffer!.value.destroy).toHaveBeenCalled();
    });
  });

  // ─── CPU reference correctness ─────────────────────────────────

  describe('cpuEmbedding', () => {
    it('looks up single token embedding', () => {
      // Vocab size 3, hidden size 2
      const tokenIds = new Uint32Array([1]);
      const tokenEmbed = new Float32Array([
        1.0, 2.0, // token 0
        3.0, 4.0, // token 1
        5.0, 6.0, // token 2
      ]);

      const result = cpuEmbedding(tokenIds, tokenEmbed, 1, 2);
      expect(Array.from(result)).toEqual([3.0, 4.0]);
    });

    it('looks up multiple tokens', () => {
      const tokenIds = new Uint32Array([2, 0, 1]);
      const tokenEmbed = new Float32Array([
        1.0, 2.0, // token 0
        3.0, 4.0, // token 1
        5.0, 6.0, // token 2
      ]);

      const result = cpuEmbedding(tokenIds, tokenEmbed, 3, 2);
      expect(Array.from(result)).toEqual([
        5.0, 6.0, // token 2
        1.0, 2.0, // token 0
        3.0, 4.0, // token 1
      ]);
    });

    it('handles duplicate tokens', () => {
      const tokenIds = new Uint32Array([0, 0, 0]);
      const tokenEmbed = new Float32Array([
        1.5, 2.5, // token 0
        3.5, 4.5, // token 1
      ]);

      const result = cpuEmbedding(tokenIds, tokenEmbed, 3, 2);
      expect(Array.from(result)).toEqual([
        1.5, 2.5,
        1.5, 2.5,
        1.5, 2.5,
      ]);
    });

    it('adds positional embeddings with sequential positions', () => {
      const tokenIds = new Uint32Array([0, 1]);
      const tokenEmbed = new Float32Array([
        1.0, 2.0, // token 0
        3.0, 4.0, // token 1
      ]);
      const posEmbed = new Float32Array([
        0.1, 0.2, // position 0
        0.3, 0.4, // position 1
      ]);
      const positions = new Uint32Array([0, 1]);

      const result = cpuEmbedding(tokenIds, tokenEmbed, 2, 2, posEmbed, positions);
      expect(result[0]).toBeCloseTo(1.1); // token 0 dim 0 + pos 0 dim 0
      expect(result[1]).toBeCloseTo(2.2); // token 0 dim 1 + pos 0 dim 1
      expect(result[2]).toBeCloseTo(3.3); // token 1 dim 0 + pos 1 dim 0
      expect(result[3]).toBeCloseTo(4.4); // token 1 dim 1 + pos 1 dim 1
    });

    it('adds positional embeddings with explicit non-sequential positions', () => {
      const tokenIds = new Uint32Array([0, 0]);
      const tokenEmbed = new Float32Array([
        1.0, 2.0, // token 0
      ]);
      const posEmbed = new Float32Array([
        0.1, 0.2, // position 0
        0.3, 0.4, // position 1
        0.5, 0.6, // position 2
        0.7, 0.8, // position 3
      ]);
      // Skip position 0 and 1, use positions 2 and 3
      const positions = new Uint32Array([2, 3]);

      const result = cpuEmbedding(tokenIds, tokenEmbed, 2, 2, posEmbed, positions);
      expect(result[0]).toBeCloseTo(1.5); // 1.0 + 0.5
      expect(result[1]).toBeCloseTo(2.6); // 2.0 + 0.6
      expect(result[2]).toBeCloseTo(1.7); // 1.0 + 0.7
      expect(result[3]).toBeCloseTo(2.8); // 2.0 + 0.8
    });

    it('uses sequential positions when positions not provided but posEmbed is', () => {
      const tokenIds = new Uint32Array([0, 1]);
      const tokenEmbed = new Float32Array([
        1.0, 2.0, // token 0
        3.0, 4.0, // token 1
      ]);
      const posEmbed = new Float32Array([
        0.1, 0.2, // position 0
        0.3, 0.4, // position 1
      ]);

      const result = cpuEmbedding(tokenIds, tokenEmbed, 2, 2, posEmbed);
      expect(result[0]).toBeCloseTo(1.1); // token0 + pos0
      expect(result[1]).toBeCloseTo(2.2);
      expect(result[2]).toBeCloseTo(3.3); // token1 + pos1
      expect(result[3]).toBeCloseTo(4.4);
    });

    it('handles token embedding only (no positional, Llama/RoPE-style)', () => {
      const tokenIds = new Uint32Array([1, 0]);
      const tokenEmbed = new Float32Array([
        10.0, 20.0, 30.0, // token 0
        40.0, 50.0, 60.0, // token 1
      ]);

      const result = cpuEmbedding(tokenIds, tokenEmbed, 2, 3);
      expect(Array.from(result)).toEqual([
        40.0, 50.0, 60.0, // token 1
        10.0, 20.0, 30.0, // token 0
      ]);
    });

    it('handles large vocabulary lookup', () => {
      // Simulating a large vocab (128k tokens, hidden 4)
      const vocabSize = 128000;
      const hiddenSize = 4;
      const tokenEmbed = new Float32Array(vocabSize * hiddenSize);
      // Set known values for specific tokens
      const targetToken = 127999;
      for (let d = 0; d < hiddenSize; d++) {
        tokenEmbed[targetToken * hiddenSize + d] = (d + 1) * 0.1;
      }

      const tokenIds = new Uint32Array([targetToken]);
      const result = cpuEmbedding(tokenIds, tokenEmbed, 1, hiddenSize);

      expect(result[0]).toBeCloseTo(0.1);
      expect(result[1]).toBeCloseTo(0.2);
      expect(result[2]).toBeCloseTo(0.3);
      expect(result[3]).toBeCloseTo(0.4);
    });

    it('handles larger hidden dimensions', () => {
      const hiddenSize = 768;
      const vocabSize = 10;
      const tokenEmbed = new Float32Array(vocabSize * hiddenSize);
      // Fill token 5 with increasing values
      for (let d = 0; d < hiddenSize; d++) {
        tokenEmbed[5 * hiddenSize + d] = d * 0.001;
      }

      const tokenIds = new Uint32Array([5]);
      const result = cpuEmbedding(tokenIds, tokenEmbed, 1, hiddenSize);

      expect(result.length).toBe(hiddenSize);
      for (let d = 0; d < hiddenSize; d++) {
        expect(result[d]).toBeCloseTo(d * 0.001, 4);
      }
    });

    it('produces correct output shape for multi-token sequence', () => {
      const seqLen = 32;
      const hiddenSize = 128;
      const vocabSize = 1000;
      const tokenEmbed = new Float32Array(vocabSize * hiddenSize);
      const tokenIds = new Uint32Array(seqLen);
      for (let i = 0; i < seqLen; i++) {
        tokenIds[i] = i % vocabSize;
      }

      const result = cpuEmbedding(tokenIds, tokenEmbed, seqLen, hiddenSize);
      expect(result.length).toBe(seqLen * hiddenSize);
    });

    it('positional embedding does not modify token embedding when posEmbed is all zeros', () => {
      const tokenIds = new Uint32Array([1, 0]);
      const tokenEmbed = new Float32Array([
        1.0, 2.0, // token 0
        3.0, 4.0, // token 1
      ]);
      const posEmbed = new Float32Array([
        0.0, 0.0, // position 0
        0.0, 0.0, // position 1
      ]);
      const positions = new Uint32Array([0, 1]);

      const withPos = cpuEmbedding(tokenIds, tokenEmbed, 2, 2, posEmbed, positions);
      const withoutPos = cpuEmbedding(tokenIds, tokenEmbed, 2, 2);

      for (let i = 0; i < withPos.length; i++) {
        expect(withPos[i]).toBeCloseTo(withoutPos[i]);
      }
    });

    it('handles single-dimensional hidden size', () => {
      const tokenIds = new Uint32Array([2, 0]);
      const tokenEmbed = new Float32Array([10.0, 20.0, 30.0]); // 3 tokens, hiddenSize=1

      const result = cpuEmbedding(tokenIds, tokenEmbed, 2, 1);
      expect(Array.from(result)).toEqual([30.0, 10.0]);
    });

    it('combined token + position embedding matches manual calculation', () => {
      // BERT-style: token embedding + position embedding
      const tokenIds = new Uint32Array([3, 1, 4]); // seq of 3 tokens
      const hiddenSize = 2;
      const tokenEmbed = new Float32Array([
        0.0, 0.0, // token 0
        1.0, 1.0, // token 1
        2.0, 2.0, // token 2
        3.0, 3.0, // token 3
        4.0, 4.0, // token 4
      ]);
      const posEmbed = new Float32Array([
        0.01, 0.02, // position 0
        0.03, 0.04, // position 1
        0.05, 0.06, // position 2
      ]);
      const positions = new Uint32Array([0, 1, 2]);

      const result = cpuEmbedding(tokenIds, tokenEmbed, 3, hiddenSize, posEmbed, positions);

      // token 3 at pos 0: [3.0+0.01, 3.0+0.02]
      expect(result[0]).toBeCloseTo(3.01);
      expect(result[1]).toBeCloseTo(3.02);
      // token 1 at pos 1: [1.0+0.03, 1.0+0.04]
      expect(result[2]).toBeCloseTo(1.03);
      expect(result[3]).toBeCloseTo(1.04);
      // token 4 at pos 2: [4.0+0.05, 4.0+0.06]
      expect(result[4]).toBeCloseTo(4.05);
      expect(result[5]).toBeCloseTo(4.06);
    });
  });
});
