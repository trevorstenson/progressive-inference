import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  generateAttentionScoreShader,
  generateAttentionOutputShader,
  createAttentionScorePipeline,
  createAttentionOutputPipeline,
  computeAttentionScoreWorkgroups,
  computeAttentionOutputWorkgroups,
  dispatchAttentionScore,
  dispatchAttentionOutput,
  dispatchAttention,
  cpuAttention,
  ATTENTION_TILE_SIZE,
} from '../kernels/attention.js';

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

describe('attention kernel', () => {
  beforeEach(() => {
    setupGPUBufferUsage();
  });

  describe('generateAttentionScoreShader', () => {
    it('generates fp32 shader without causal mask', () => {
      const code = generateAttentionScoreShader({ useF16: false, causal: false });

      expect(code).toContain('array<f32>');
      expect(code).toContain('var dot: f32 = f32(0.0)');
      expect(code).toContain('var score = dot * params.scale');
      expect(code).not.toContain('enable f16');
      expect(code).not.toContain('if (keyPos > queryPos)');
    });

    it('generates fp32 shader with causal mask', () => {
      const code = generateAttentionScoreShader({ useF16: false, causal: true });

      expect(code).toContain('if (keyPos > queryPos)');
      expect(code).toContain('f32(-3.402823e+38)');
    });

    it('generates fp16 shader', () => {
      const code = generateAttentionScoreShader({ useF16: true, causal: false });

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
      expect(code).toContain('var dot: f16 = f16(0.0)');
      expect(code).not.toContain('array<f32>');
    });

    it('generates fp16 shader with causal mask using f16 min value', () => {
      const code = generateAttentionScoreShader({ useF16: true, causal: true });

      expect(code).toContain('if (keyPos > queryPos)');
      expect(code).toContain('f16(-65504.0)');
    });

    it('has correct bind group layout with 4 bindings', () => {
      const code = generateAttentionScoreShader({ useF16: false, causal: false });

      expect(code).toContain('@group(0) @binding(0) var<storage, read> Q');
      expect(code).toContain('@group(0) @binding(1) var<storage, read> K');
      expect(code).toContain('@group(0) @binding(2) var<storage, read_write> scores');
      expect(code).toContain('@group(0) @binding(3) var<uniform> params');
      expect(code).not.toContain('@binding(4)');
    });

    it('uses Params struct with all required fields', () => {
      const code = generateAttentionScoreShader({ useF16: false, causal: false });

      expect(code).toContain('struct Params');
      expect(code).toContain('seqLen: u32');
      expect(code).toContain('numHeads: u32');
      expect(code).toContain('numKVHeads: u32');
      expect(code).toContain('headDim: u32');
      expect(code).toContain('scale: f32');
    });

    it('computes GQA head mapping via integer division', () => {
      const code = generateAttentionScoreShader({ useF16: false, causal: false });

      expect(code).toContain('let headsPerKVHead = params.numHeads / params.numKVHeads');
      expect(code).toContain('let kvHeadIdx = headIdx / headsPerKVHead');
    });

    it('computes dot product over headDim', () => {
      const code = generateAttentionScoreShader({ useF16: false, causal: false });

      expect(code).toContain('for (var d: u32 = 0u; d < params.headDim; d = d + 1u)');
      expect(code).toContain('dot = dot + Q[qBase + d] * K[kBase + d]');
    });

    it('uses correct Q layout indexing [seqLen, numHeads, headDim]', () => {
      const code = generateAttentionScoreShader({ useF16: false, causal: false });

      expect(code).toContain(
        'let qBase = queryPos * params.numHeads * params.headDim + headIdx * params.headDim',
      );
    });

    it('uses correct K layout indexing [seqLen, numKVHeads, headDim]', () => {
      const code = generateAttentionScoreShader({ useF16: false, causal: false });

      expect(code).toContain(
        'let kBase = keyPos * params.numKVHeads * params.headDim + kvHeadIdx * params.headDim',
      );
    });

    it('uses correct score output indexing [numHeads, seqLen, seqLen]', () => {
      const code = generateAttentionScoreShader({ useF16: false, causal: false });

      expect(code).toContain(
        'let scoreIdx = headIdx * params.seqLen * params.seqLen + queryPos * params.seqLen + keyPos',
      );
    });

    it('guards against out-of-range threads', () => {
      const code = generateAttentionScoreShader({ useF16: false, causal: false });

      expect(code).toContain(
        'if (queryPos >= params.seqLen || keyPos >= params.seqLen || headIdx >= params.numHeads)',
      );
    });

    it('uses 16x16 workgroup size', () => {
      const code = generateAttentionScoreShader({ useF16: false, causal: false });

      expect(code).toContain(
        `@compute @workgroup_size(${ATTENTION_TILE_SIZE}, ${ATTENTION_TILE_SIZE}, 1)`,
      );
    });
  });

  describe('generateAttentionOutputShader', () => {
    it('generates fp32 shader', () => {
      const code = generateAttentionOutputShader({ useF16: false, causal: false });

      expect(code).toContain('array<f32>');
      expect(code).toContain('var sum: f32 = f32(0.0)');
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 shader', () => {
      const code = generateAttentionOutputShader({ useF16: true, causal: false });

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
      expect(code).toContain('var sum: f16 = f16(0.0)');
    });

    it('has correct bind group layout with 4 bindings', () => {
      const code = generateAttentionOutputShader({ useF16: false, causal: false });

      expect(code).toContain('@group(0) @binding(0) var<storage, read> attnWeights');
      expect(code).toContain('@group(0) @binding(1) var<storage, read> V');
      expect(code).toContain('@group(0) @binding(2) var<storage, read_write> output');
      expect(code).toContain('@group(0) @binding(3) var<uniform> params');
      expect(code).not.toContain('@binding(4)');
    });

    it('uses Params struct without scale field', () => {
      const code = generateAttentionOutputShader({ useF16: false, causal: false });

      expect(code).toContain('seqLen: u32');
      expect(code).toContain('numHeads: u32');
      expect(code).toContain('numKVHeads: u32');
      expect(code).toContain('headDim: u32');
      expect(code).not.toContain('scale:');
    });

    it('computes GQA head mapping', () => {
      const code = generateAttentionOutputShader({ useF16: false, causal: false });

      expect(code).toContain('let headsPerKVHead = params.numHeads / params.numKVHeads');
      expect(code).toContain('let kvHeadIdx = headIdx / headsPerKVHead');
    });

    it('sums attention weights times V over key positions', () => {
      const code = generateAttentionOutputShader({ useF16: false, causal: false });

      expect(code).toContain('for (var j: u32 = 0u; j < params.seqLen; j = j + 1u)');
      expect(code).toContain('sum = sum + attnWeights[weightIdx] * V[vIdx]');
    });

    it('uses correct output indexing [seqLen, numHeads, headDim]', () => {
      const code = generateAttentionOutputShader({ useF16: false, causal: false });

      expect(code).toContain(
        'let outIdx = queryPos * params.numHeads * params.headDim + headIdx * params.headDim + dimIdx',
      );
    });

    it('guards against out-of-range threads', () => {
      const code = generateAttentionOutputShader({ useF16: false, causal: false });

      expect(code).toContain(
        'if (queryPos >= params.seqLen || dimIdx >= params.headDim || headIdx >= params.numHeads)',
      );
    });
  });

  describe('computeAttentionScoreWorkgroups', () => {
    it('returns correct workgroups for tile-aligned seqLen', () => {
      expect(computeAttentionScoreWorkgroups(16, 4)).toEqual({ x: 1, y: 1, z: 4 });
    });

    it('rounds up for non-tile-aligned seqLen', () => {
      expect(computeAttentionScoreWorkgroups(17, 2)).toEqual({ x: 2, y: 2, z: 2 });
    });

    it('uses z dimension for heads', () => {
      const wg = computeAttentionScoreWorkgroups(32, 8);
      expect(wg.z).toBe(8);
    });

    it('handles seqLen=1', () => {
      expect(computeAttentionScoreWorkgroups(1, 1)).toEqual({ x: 1, y: 1, z: 1 });
    });

    it('handles large seqLen', () => {
      const wg = computeAttentionScoreWorkgroups(128, 12);
      expect(wg.x).toBe(8);
      expect(wg.y).toBe(8);
      expect(wg.z).toBe(12);
    });
  });

  describe('computeAttentionOutputWorkgroups', () => {
    it('returns correct workgroups for tile-aligned dimensions', () => {
      expect(computeAttentionOutputWorkgroups(16, 4, 64)).toEqual({ x: 4, y: 1, z: 4 });
    });

    it('rounds up for non-tile-aligned dimensions', () => {
      expect(computeAttentionOutputWorkgroups(17, 2, 65)).toEqual({ x: 5, y: 2, z: 2 });
    });

    it('uses x for headDim, y for seqLen, z for heads', () => {
      const wg = computeAttentionOutputWorkgroups(32, 8, 64);
      expect(wg.x).toBe(4); // ceil(64/16)
      expect(wg.y).toBe(2); // ceil(32/16)
      expect(wg.z).toBe(8); // numHeads
    });
  });

  describe('createAttentionScorePipeline', () => {
    it('creates shader module and compute pipeline', () => {
      const { device, mocks } = createMockDevice();
      const pipeline = createAttentionScorePipeline(device, { useF16: false, causal: false });

      expect(device.createShaderModule).toHaveBeenCalledTimes(1);
      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('fn main');
      expect(shaderCall.code).toContain('array<f32>');
      expect(shaderCall.code).toContain('scores');

      expect(device.createComputePipeline).toHaveBeenCalledWith({
        layout: 'auto',
        compute: {
          module: mocks.shaderModule,
          entryPoint: 'main',
        },
      });

      expect(pipeline).toBe(mocks.pipeline);
    });

    it('includes causal mask when requested', () => {
      const { device } = createMockDevice();
      createAttentionScorePipeline(device, { useF16: false, causal: true });

      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('if (keyPos > queryPos)');
    });

    it('uses f16 shader when requested', () => {
      const { device } = createMockDevice();
      createAttentionScorePipeline(device, { useF16: true, causal: false });

      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('enable f16');
      expect(shaderCall.code).toContain('array<f16>');
    });
  });

  describe('createAttentionOutputPipeline', () => {
    it('creates shader module and compute pipeline', () => {
      const { device, mocks } = createMockDevice();
      const pipeline = createAttentionOutputPipeline(device, { useF16: false, causal: false });

      expect(device.createShaderModule).toHaveBeenCalledTimes(1);
      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('fn main');
      expect(shaderCall.code).toContain('attnWeights');

      expect(pipeline).toBe(mocks.pipeline);
    });

    it('uses f16 shader when requested', () => {
      const { device } = createMockDevice();
      createAttentionOutputPipeline(device, { useF16: true, causal: false });

      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('enable f16');
    });
  });

  describe('dispatchAttentionScore', () => {
    it('creates params buffer with correct size and usage', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttentionScore({
        device,
        pipeline: mocks.pipeline,
        Q: {} as GPUBuffer,
        K: {} as GPUBuffer,
        scores: {} as GPUBuffer,
        seqLen: 4,
        numHeads: 2,
        numKVHeads: 2,
        headDim: 8,
      });

      expect(device.createBuffer).toHaveBeenCalledWith({
        size: 20,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        label: 'attention_score_params',
      });
    });

    it('writes correct params values including scale', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttentionScore({
        device,
        pipeline: mocks.pipeline,
        Q: {} as GPUBuffer,
        K: {} as GPUBuffer,
        scores: {} as GPUBuffer,
        seqLen: 4,
        numHeads: 8,
        numKVHeads: 2,
        headDim: 64,
      });

      const writeCall = vi.mocked(device.queue.writeBuffer).mock.calls[0];
      const paramsData = writeCall[2] as ArrayBuffer;
      const u32View = new Uint32Array(paramsData, 0, 4);
      const f32View = new Float32Array(paramsData, 16, 1);
      expect(u32View[0]).toBe(4); // seqLen
      expect(u32View[1]).toBe(8); // numHeads
      expect(u32View[2]).toBe(2); // numKVHeads
      expect(u32View[3]).toBe(64); // headDim
      expect(f32View[0]).toBeCloseTo(1.0 / Math.sqrt(64), 6); // scale
    });

    it('creates bind group with 4 entries', () => {
      const { device, mocks } = createMockDevice();
      const mockQ = { label: 'Q' } as unknown as GPUBuffer;
      const mockK = { label: 'K' } as unknown as GPUBuffer;
      const mockScores = { label: 'scores' } as unknown as GPUBuffer;

      dispatchAttentionScore({
        device,
        pipeline: mocks.pipeline,
        Q: mockQ,
        K: mockK,
        scores: mockScores,
        seqLen: 4,
        numHeads: 2,
        numKVHeads: 2,
        headDim: 8,
      });

      expect(device.createBindGroup).toHaveBeenCalledTimes(1);
      const bgCall = vi.mocked(device.createBindGroup).mock.calls[0][0];
      expect(bgCall.entries).toHaveLength(4);
      expect(bgCall.entries[0]).toEqual({ binding: 0, resource: { buffer: mockQ } });
      expect(bgCall.entries[1]).toEqual({ binding: 1, resource: { buffer: mockK } });
      expect(bgCall.entries[2]).toEqual({ binding: 2, resource: { buffer: mockScores } });
      expect(bgCall.entries[3].binding).toBe(3); // params buffer
    });

    it('dispatches correct workgroup counts', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttentionScore({
        device,
        pipeline: mocks.pipeline,
        Q: {} as GPUBuffer,
        K: {} as GPUBuffer,
        scores: {} as GPUBuffer,
        seqLen: 32,
        numHeads: 4,
        numKVHeads: 2,
        headDim: 64,
      });

      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(2, 2, 4);
    });

    it('destroys params buffer after dispatch', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttentionScore({
        device,
        pipeline: mocks.pipeline,
        Q: {} as GPUBuffer,
        K: {} as GPUBuffer,
        scores: {} as GPUBuffer,
        seqLen: 4,
        numHeads: 2,
        numKVHeads: 2,
        headDim: 8,
      });

      const paramsBuffer = vi.mocked(device.createBuffer).mock.results[0].value;
      expect(paramsBuffer.destroy).toHaveBeenCalled();
    });

    it('submits the command buffer', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttentionScore({
        device,
        pipeline: mocks.pipeline,
        Q: {} as GPUBuffer,
        K: {} as GPUBuffer,
        scores: {} as GPUBuffer,
        seqLen: 4,
        numHeads: 2,
        numKVHeads: 2,
        headDim: 8,
      });

      expect(device.queue.submit).toHaveBeenCalledWith([mocks.commandBuffer]);
    });
  });

  describe('dispatchAttentionOutput', () => {
    it('creates params buffer with correct size and usage', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttentionOutput({
        device,
        pipeline: mocks.pipeline,
        attnWeights: {} as GPUBuffer,
        V: {} as GPUBuffer,
        output: {} as GPUBuffer,
        seqLen: 4,
        numHeads: 2,
        numKVHeads: 2,
        headDim: 8,
      });

      expect(device.createBuffer).toHaveBeenCalledWith({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        label: 'attention_output_params',
      });
    });

    it('writes correct params values', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttentionOutput({
        device,
        pipeline: mocks.pipeline,
        attnWeights: {} as GPUBuffer,
        V: {} as GPUBuffer,
        output: {} as GPUBuffer,
        seqLen: 8,
        numHeads: 4,
        numKVHeads: 2,
        headDim: 32,
      });

      const writeCall = vi.mocked(device.queue.writeBuffer).mock.calls[0];
      const paramsData = writeCall[2] as Uint32Array;
      expect(paramsData[0]).toBe(8); // seqLen
      expect(paramsData[1]).toBe(4); // numHeads
      expect(paramsData[2]).toBe(2); // numKVHeads
      expect(paramsData[3]).toBe(32); // headDim
    });

    it('creates bind group with 4 entries', () => {
      const { device, mocks } = createMockDevice();
      const mockWeights = { label: 'attnWeights' } as unknown as GPUBuffer;
      const mockV = { label: 'V' } as unknown as GPUBuffer;
      const mockOutput = { label: 'output' } as unknown as GPUBuffer;

      dispatchAttentionOutput({
        device,
        pipeline: mocks.pipeline,
        attnWeights: mockWeights,
        V: mockV,
        output: mockOutput,
        seqLen: 4,
        numHeads: 2,
        numKVHeads: 2,
        headDim: 8,
      });

      const bgCall = vi.mocked(device.createBindGroup).mock.calls[0][0];
      expect(bgCall.entries).toHaveLength(4);
      expect(bgCall.entries[0]).toEqual({ binding: 0, resource: { buffer: mockWeights } });
      expect(bgCall.entries[1]).toEqual({ binding: 1, resource: { buffer: mockV } });
      expect(bgCall.entries[2]).toEqual({ binding: 2, resource: { buffer: mockOutput } });
      expect(bgCall.entries[3].binding).toBe(3);
    });

    it('dispatches correct workgroup counts', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttentionOutput({
        device,
        pipeline: mocks.pipeline,
        attnWeights: {} as GPUBuffer,
        V: {} as GPUBuffer,
        output: {} as GPUBuffer,
        seqLen: 32,
        numHeads: 4,
        numKVHeads: 2,
        headDim: 64,
      });

      // x = ceil(64/16)=4, y = ceil(32/16)=2, z = 4
      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(4, 2, 4);
    });

    it('destroys params buffer after dispatch', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttentionOutput({
        device,
        pipeline: mocks.pipeline,
        attnWeights: {} as GPUBuffer,
        V: {} as GPUBuffer,
        output: {} as GPUBuffer,
        seqLen: 4,
        numHeads: 2,
        numKVHeads: 2,
        headDim: 8,
      });

      const paramsBuffer = vi.mocked(device.createBuffer).mock.results[0].value;
      expect(paramsBuffer.destroy).toHaveBeenCalled();
    });
  });

  describe('dispatchAttention', () => {
    it('allocates temporary buffers with correct size and STORAGE usage', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttention({
        device,
        scorePipeline: mocks.pipeline,
        softmaxPipeline: mocks.pipeline,
        outputPipeline: mocks.pipeline,
        Q: {} as GPUBuffer,
        K: {} as GPUBuffer,
        V: {} as GPUBuffer,
        output: {} as GPUBuffer,
        seqLen: 4,
        numHeads: 2,
        numKVHeads: 2,
        headDim: 8,
      });

      // First two createBuffer calls are temp buffers (scores and attnWeights)
      const createCalls = vi.mocked(device.createBuffer).mock.calls;
      // Temp scores buffer
      expect(createCalls[0][0]).toEqual({
        size: 2 * 4 * 4 * 4, // numHeads * seqLen * seqLen * 4 = 128
        usage: GPUBufferUsage.STORAGE,
        label: 'attention_scores_temp',
      });
      // Temp attnWeights buffer
      expect(createCalls[1][0]).toEqual({
        size: 128,
        usage: GPUBufferUsage.STORAGE,
        label: 'attention_weights_temp',
      });
    });

    it('submits 3 command buffers (score, softmax, output)', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttention({
        device,
        scorePipeline: mocks.pipeline,
        softmaxPipeline: mocks.pipeline,
        outputPipeline: mocks.pipeline,
        Q: {} as GPUBuffer,
        K: {} as GPUBuffer,
        V: {} as GPUBuffer,
        output: {} as GPUBuffer,
        seqLen: 4,
        numHeads: 2,
        numKVHeads: 2,
        headDim: 8,
      });

      expect(device.queue.submit).toHaveBeenCalledTimes(3);
    });

    it('destroys temporary buffers after dispatch', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttention({
        device,
        scorePipeline: mocks.pipeline,
        softmaxPipeline: mocks.pipeline,
        outputPipeline: mocks.pipeline,
        Q: {} as GPUBuffer,
        K: {} as GPUBuffer,
        V: {} as GPUBuffer,
        output: {} as GPUBuffer,
        seqLen: 4,
        numHeads: 2,
        numKVHeads: 2,
        headDim: 8,
      });

      // First two created buffers are the temps
      const tempScores = vi.mocked(device.createBuffer).mock.results[0].value;
      const tempWeights = vi.mocked(device.createBuffer).mock.results[1].value;
      expect(tempScores.destroy).toHaveBeenCalled();
      expect(tempWeights.destroy).toHaveBeenCalled();
    });

    it('creates 5 total buffers (2 temp + 3 params)', () => {
      const { device, mocks } = createMockDevice();

      dispatchAttention({
        device,
        scorePipeline: mocks.pipeline,
        softmaxPipeline: mocks.pipeline,
        outputPipeline: mocks.pipeline,
        Q: {} as GPUBuffer,
        K: {} as GPUBuffer,
        V: {} as GPUBuffer,
        output: {} as GPUBuffer,
        seqLen: 4,
        numHeads: 2,
        numKVHeads: 2,
        headDim: 8,
      });

      // 2 temp buffers + score params + softmax dims + output params = 5
      expect(device.createBuffer).toHaveBeenCalledTimes(5);
    });
  });

  describe('cpuAttention', () => {
    it('single token single head returns V (softmax of single element is 1.0)', () => {
      // seqLen=1, numHeads=1, numKVHeads=1, headDim=4
      const Q = new Float32Array([1, 0, 0, 0]);
      const K = new Float32Array([1, 0, 0, 0]);
      const V = new Float32Array([0.5, 0.3, 0.1, 0.8]);

      const output = cpuAttention(Q, K, V, 1, 1, 1, 4, false);

      expect(output[0]).toBeCloseTo(0.5, 5);
      expect(output[1]).toBeCloseTo(0.3, 5);
      expect(output[2]).toBeCloseTo(0.1, 5);
      expect(output[3]).toBeCloseTo(0.8, 5);
    });

    it('equal Q and K without causal mask gives uniform attention', () => {
      // seqLen=2, numHeads=1, numKVHeads=1, headDim=4
      // Q and K are the same for both positions → equal scores → uniform attention
      const Q = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]);
      const K = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]);
      const V = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0]);

      const output = cpuAttention(Q, K, V, 2, 1, 1, 4, false);

      // Both positions should get average of V vectors: [0.5, 0.5, 0, 0]
      expect(output[0]).toBeCloseTo(0.5, 5);
      expect(output[1]).toBeCloseTo(0.5, 5);
      expect(output[2]).toBeCloseTo(0, 5);
      expect(output[3]).toBeCloseTo(0, 5);

      expect(output[4]).toBeCloseTo(0.5, 5);
      expect(output[5]).toBeCloseTo(0.5, 5);
    });

    it('causal masking prevents attending to future positions', () => {
      // seqLen=2, numHeads=1, numKVHeads=1, headDim=4
      const Q = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]);
      const K = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0]);
      const V = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0]);

      const output = cpuAttention(Q, K, V, 2, 1, 1, 4, true);

      // Position 0 can only attend to position 0 → output = V[0] = [1, 0, 0, 0]
      expect(output[0]).toBeCloseTo(1.0, 5);
      expect(output[1]).toBeCloseTo(0.0, 5);

      // Position 1 attends to both 0 and 1 with equal scores → average
      expect(output[4]).toBeCloseTo(0.5, 5);
      expect(output[5]).toBeCloseTo(0.5, 5);
    });

    it('causal masking with seqLen=3 gives correct attention scope', () => {
      // seqLen=3, numHeads=1, numKVHeads=1, headDim=2
      // Use zero Q and K so all scores are 0 → uniform over unmasked positions
      const Q = new Float32Array([0, 0, 0, 0, 0, 0]);
      const K = new Float32Array([0, 0, 0, 0, 0, 0]);
      const V = new Float32Array([1, 0, 0, 1, 0, 0]);

      const output = cpuAttention(Q, K, V, 3, 1, 1, 2, true);

      // Pos 0: attends to [0] → V[0] = [1, 0]
      expect(output[0]).toBeCloseTo(1.0, 5);
      expect(output[1]).toBeCloseTo(0.0, 5);

      // Pos 1: attends to [0, 1] uniformly → avg(V[0], V[1]) = [0.5, 0.5]
      expect(output[2]).toBeCloseTo(0.5, 5);
      expect(output[3]).toBeCloseTo(0.5, 5);

      // Pos 2: attends to [0, 1, 2] uniformly → avg(V[0], V[1], V[2]) = [1/3, 1/3]
      expect(output[4]).toBeCloseTo(1 / 3, 5);
      expect(output[5]).toBeCloseTo(1 / 3, 5);
    });

    it('GQA shares KV heads across query heads', () => {
      // seqLen=1, numHeads=4, numKVHeads=2, headDim=2
      // Heads 0,1 → KV head 0; Heads 2,3 → KV head 1
      const Q = new Float32Array([1, 0, 0, 1, 1, 0, 0, 1]); // [seq=1, heads=4, dim=2]
      const K = new Float32Array([1, 0, 0, 1]); // [seq=1, kvHeads=2, dim=2]
      const V = new Float32Array([3, 4, 5, 6]); // [seq=1, kvHeads=2, dim=2]

      const output = cpuAttention(Q, K, V, 1, 4, 2, 2, false);

      // All heads use single token → softmax([x]) = [1.0] → output = V[kvHead]
      // Head 0 → KV head 0 → V = [3, 4]
      expect(output[0]).toBeCloseTo(3, 5);
      expect(output[1]).toBeCloseTo(4, 5);
      // Head 1 → KV head 0 → V = [3, 4]
      expect(output[2]).toBeCloseTo(3, 5);
      expect(output[3]).toBeCloseTo(4, 5);
      // Head 2 → KV head 1 → V = [5, 6]
      expect(output[4]).toBeCloseTo(5, 5);
      expect(output[5]).toBeCloseTo(6, 5);
      // Head 3 → KV head 1 → V = [5, 6]
      expect(output[6]).toBeCloseTo(5, 5);
      expect(output[7]).toBeCloseTo(6, 5);
    });

    it('MQA (single KV head) shares across all query heads', () => {
      // seqLen=1, numHeads=4, numKVHeads=1, headDim=2
      const Q = new Float32Array([1, 0, 0, 1, 1, 1, 0, 0]); // various Q per head
      const K = new Float32Array([1, 0]); // single KV head
      const V = new Float32Array([7, 8]); // single KV head

      const output = cpuAttention(Q, K, V, 1, 4, 1, 2, false);

      // All heads use the same single V (softmax of single element = 1.0)
      for (let h = 0; h < 4; h++) {
        expect(output[h * 2]).toBeCloseTo(7, 5);
        expect(output[h * 2 + 1]).toBeCloseTo(8, 5);
      }
    });

    it('scaling by 1/sqrt(headDim) is applied correctly', () => {
      // seqLen=2, numHeads=1, numKVHeads=1, headDim=4
      // Q=[1,1,1,1] for pos 0, K=[1,1,1,1] for pos 0, K=[0,0,0,0] for pos 1
      // dot(Q,K0) = 4, dot(Q,K1) = 0
      // Scaled scores: [4/sqrt(4), 0/sqrt(4)] = [2, 0]
      // softmax([2, 0]) = [exp(2)/(exp(2)+1), 1/(exp(2)+1)]
      const Q = new Float32Array([1, 1, 1, 1, 0, 0, 0, 0]);
      const K = new Float32Array([1, 1, 1, 1, 0, 0, 0, 0]);
      const V = new Float32Array([1, 0, 0, 0, 0, 0, 0, 1]);

      const output = cpuAttention(Q, K, V, 2, 1, 1, 4, false);

      const e2 = Math.exp(2);
      const weight0 = e2 / (e2 + 1); // ~0.8808
      const weight1 = 1 / (e2 + 1); // ~0.1192

      // Pos 0 output = weight0 * V[0] + weight1 * V[1]
      expect(output[0]).toBeCloseTo(weight0 * 1 + weight1 * 0, 4);
      expect(output[3]).toBeCloseTo(weight0 * 0 + weight1 * 1, 4);
    });

    it('multiple heads produce independent outputs', () => {
      // seqLen=1, numHeads=2, numKVHeads=2, headDim=2
      // Each head has different Q, K, V
      const Q = new Float32Array([1, 0, 0, 1]); // head 0: [1,0], head 1: [0,1]
      const K = new Float32Array([1, 0, 0, 1]); // kv0: [1,0], kv1: [0,1]
      const V = new Float32Array([10, 20, 30, 40]); // kv0: [10,20], kv1: [30,40]

      const output = cpuAttention(Q, K, V, 1, 2, 2, 2, false);

      // Head 0 uses V from KV head 0: [10, 20]
      expect(output[0]).toBeCloseTo(10, 5);
      expect(output[1]).toBeCloseTo(20, 5);
      // Head 1 uses V from KV head 1: [30, 40]
      expect(output[2]).toBeCloseTo(30, 5);
      expect(output[3]).toBeCloseTo(40, 5);
    });

    it('dominant score causes output close to one V vector', () => {
      // seqLen=2, numHeads=1, numKVHeads=1, headDim=2
      // Q·K for pos 0 >> Q·K for pos 1 → almost all attention on pos 0
      const Q = new Float32Array([10, 0, 0, 0]);
      const K = new Float32Array([10, 0, 0, 0]);
      const V = new Float32Array([1, 0, 0, 1]);

      const output = cpuAttention(Q, K, V, 2, 1, 1, 2, false);

      // Pos 0: score for key 0 = 100/sqrt(2) ≈ 70.7, for key 1 = 0
      // softmax heavily favors key 0 → output ≈ V[0] = [1, 0]
      expect(output[0]).toBeCloseTo(1.0, 4);
      expect(output[1]).toBeCloseTo(0.0, 4);
    });

    it('output has correct shape [seqLen, numHeads, headDim]', () => {
      const seqLen = 3;
      const numHeads = 4;
      const headDim = 8;
      const Q = new Float32Array(seqLen * numHeads * headDim).fill(0);
      const K = new Float32Array(seqLen * numHeads * headDim).fill(0);
      const V = new Float32Array(seqLen * numHeads * headDim);
      for (let i = 0; i < V.length; i++) V[i] = Math.sin(i);

      const output = cpuAttention(Q, K, V, seqLen, numHeads, numHeads, headDim, false);

      expect(output.length).toBe(seqLen * numHeads * headDim);
    });

    it('all-zero Q gives uniform attention (mean of V)', () => {
      // seqLen=3, numHeads=1, numKVHeads=1, headDim=2
      const Q = new Float32Array(6).fill(0);
      const K = new Float32Array([1, 0, 0, 1, 1, 1]); // different K values don't matter
      const V = new Float32Array([3, 0, 0, 6, 0, 3]);

      const output = cpuAttention(Q, K, V, 3, 1, 1, 2, false);

      // Q·K = 0 for all keys → softmax([0,0,0]) = [1/3, 1/3, 1/3]
      // output = (V[0] + V[1] + V[2]) / 3 = [1, 3]
      for (let q = 0; q < 3; q++) {
        expect(output[q * 2]).toBeCloseTo(1, 5);
        expect(output[q * 2 + 1]).toBeCloseTo(3, 5);
      }
    });

    it('handles standard multi-head attention (numKVHeads == numHeads)', () => {
      // seqLen=2, numHeads=2, numKVHeads=2, headDim=2
      // This is standard MHA, each head has its own KV
      const Q = new Float32Array([0, 0, 0, 0, 0, 0, 0, 0]); // all zeros
      const K = new Float32Array([0, 0, 0, 0, 0, 0, 0, 0]);
      const V = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]);
      // V layout [seqLen=2, numKVHeads=2, headDim=2]:
      // pos0: kv0=[1,2], kv1=[3,4]
      // pos1: kv0=[5,6], kv1=[7,8]

      const output = cpuAttention(Q, K, V, 2, 2, 2, 2, false);

      // All zeros → uniform attention → average of V per head
      // Head 0 (kv0): avg of [1,2] and [5,6] = [3, 4]
      // Head 1 (kv1): avg of [3,4] and [7,8] = [5, 6]
      // Output [seqLen=2, numHeads=2, headDim=2]:
      // pos0: head0=[3,4], head1=[5,6]
      expect(output[0]).toBeCloseTo(3, 5);
      expect(output[1]).toBeCloseTo(4, 5);
      expect(output[2]).toBeCloseTo(5, 5);
      expect(output[3]).toBeCloseTo(6, 5);
      // pos1: same as pos0 (uniform attention with zero Q/K)
      expect(output[4]).toBeCloseTo(3, 5);
      expect(output[5]).toBeCloseTo(4, 5);
      expect(output[6]).toBeCloseTo(5, 5);
      expect(output[7]).toBeCloseTo(6, 5);
    });
  });
});
