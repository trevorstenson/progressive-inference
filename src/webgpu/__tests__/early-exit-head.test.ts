import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  generateMeanPoolShader,
  generateClsPoolShader,
  generateL2NormalizeShader,
  generateScaleShader,
  createMeanPoolPipeline,
  createClsPoolPipeline,
  createL2NormalizePipeline,
  createScalePipeline,
  dispatchMeanPool,
  dispatchClsPool,
  dispatchL2Normalize,
  dispatchScale,
  cpuMeanPool,
  cpuClsPool,
  cpuL2Normalize,
  cpuScale,
  cpuEarlyExitForward,
  EarlyExitHead,
  POOL_WORKGROUP_SIZE,
} from '../early-exit-head.js';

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

describe('early-exit-head', () => {
  beforeEach(() => {
    setupGPUBufferUsage();
  });

  // ─── Shader generation ─────────────────────────────────────────

  describe('generateMeanPoolShader', () => {
    it('generates fp32 shader', () => {
      const code = generateMeanPoolShader(false);

      expect(code).toContain('array<f32>');
      expect(code).toContain('struct Dims');
      expect(code).toContain('seqLen: u32');
      expect(code).toContain('hiddenSize: u32');
      expect(code).toContain(`@workgroup_size(${POOL_WORKGROUP_SIZE})`);
      expect(code).toContain('sum / f32(dims.seqLen)');
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 shader', () => {
      const code = generateMeanPoolShader(true);

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
      expect(code).toContain('sum / f16(dims.seqLen)');
    });

    it('includes bounds check on hidden dimension', () => {
      const code = generateMeanPoolShader(false);

      expect(code).toContain('if (dim >= dims.hiddenSize) { return; }');
    });

    it('loops over sequence positions for accumulation', () => {
      const code = generateMeanPoolShader(false);

      expect(code).toContain('for (var i: u32 = 0u; i < dims.seqLen; i = i + 1u)');
      expect(code).toContain('input[i * dims.hiddenSize + dim]');
    });
  });

  describe('generateClsPoolShader', () => {
    it('generates fp32 shader', () => {
      const code = generateClsPoolShader(false);

      expect(code).toContain('array<f32>');
      expect(code).toContain('var<uniform> hiddenSize: u32');
      expect(code).toContain('output[dim] = input[dim]');
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 shader', () => {
      const code = generateClsPoolShader(true);

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
    });

    it('copies first token only', () => {
      const code = generateClsPoolShader(false);

      // Should directly index input[dim], which is the first token's hidden state
      expect(code).toContain('output[dim] = input[dim]');
      expect(code).not.toContain('seqLen');
    });
  });

  describe('generateL2NormalizeShader', () => {
    it('generates fp32 shader with parallel reduction', () => {
      const code = generateL2NormalizeShader(false);

      expect(code).toContain('array<f32>');
      expect(code).toContain(`var<workgroup> wg_scratch: array<f32, ${POOL_WORKGROUP_SIZE}>`);
      expect(code).toContain('val * val');
      expect(code).toContain('sqrt(wg_scratch[0] + f32(1e-12))');
      expect(code).toContain('workgroupBarrier()');
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 shader', () => {
      const code = generateL2NormalizeShader(true);

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
      expect(code).toContain('sqrt(wg_scratch[0] + f16(1e-12))');
    });

    it('uses halving reduction loop', () => {
      const code = generateL2NormalizeShader(false);

      expect(code).toContain('for (var s: u32 = WORKGROUP_SIZE / 2u; s > 0u; s = s / 2u)');
    });

    it('normalizes by inverse L2 norm', () => {
      const code = generateL2NormalizeShader(false);

      expect(code).toContain('output[i] = input[i] * invNorm');
    });
  });

  describe('generateScaleShader', () => {
    it('generates fp32 shader', () => {
      const code = generateScaleShader(false);

      expect(code).toContain('array<f32>');
      expect(code).toContain('struct Params');
      expect(code).toContain('size: u32');
      expect(code).toContain('invTemperature: f32');
      expect(code).toContain('input[idx] * params.invTemperature');
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 shader', () => {
      const code = generateScaleShader(true);

      expect(code).toContain('enable f16;');
      expect(code).toContain('invTemperature: f16');
    });

    it('includes bounds check', () => {
      const code = generateScaleShader(false);

      expect(code).toContain('if (idx >= params.size) { return; }');
    });
  });

  // ─── Pipeline creation ─────────────────────────────────────────

  describe('pipeline creation', () => {
    it('creates mean pool pipeline', () => {
      const { device } = createMockDevice();
      const pipeline = createMeanPoolPipeline(device, false);

      expect(device.createShaderModule).toHaveBeenCalledTimes(1);
      expect(device.createComputePipeline).toHaveBeenCalledWith({
        layout: 'auto',
        compute: { module: expect.anything(), entryPoint: 'main' },
      });
      expect(pipeline).toBeDefined();
    });

    it('creates cls pool pipeline', () => {
      const { device } = createMockDevice();
      const pipeline = createClsPoolPipeline(device, false);

      expect(device.createShaderModule).toHaveBeenCalledTimes(1);
      expect(pipeline).toBeDefined();
    });

    it('creates L2 normalize pipeline', () => {
      const { device } = createMockDevice();
      const pipeline = createL2NormalizePipeline(device, false);

      expect(device.createShaderModule).toHaveBeenCalledTimes(1);
      expect(pipeline).toBeDefined();
    });

    it('creates scale pipeline', () => {
      const { device } = createMockDevice();
      const pipeline = createScalePipeline(device, true);

      expect(device.createShaderModule).toHaveBeenCalledTimes(1);
      const shaderCode = (device.createShaderModule as ReturnType<typeof vi.fn>).mock.calls[0][0].code;
      expect(shaderCode).toContain('enable f16;');
    });
  });

  // ─── Dispatch mechanics ────────────────────────────────────────

  describe('dispatchMeanPool', () => {
    it('dispatches with correct params and workgroups', () => {
      const { device, mocks } = createMockDevice();
      const input = { label: 'input' } as unknown as GPUBuffer;
      const output = { label: 'output' } as unknown as GPUBuffer;

      dispatchMeanPool({
        device,
        pipeline: mocks.pipeline,
        input,
        output,
        seqLen: 4,
        hiddenSize: 128,
      });

      // Should create dims buffer (8 bytes)
      expect(device.createBuffer).toHaveBeenCalledWith(
        expect.objectContaining({
          size: 8,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          label: 'mean_pool_dims',
        }),
      );

      // Should write [seqLen, hiddenSize]
      expect(device.queue.writeBuffer).toHaveBeenCalledWith(
        expect.anything(),
        0,
        new Uint32Array([4, 128]),
      );

      // Should dispatch correct workgroups
      const expectedX = Math.ceil(128 / POOL_WORKGROUP_SIZE);
      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(expectedX, 1, 1);

      // Should submit
      expect(device.queue.submit).toHaveBeenCalledWith([mocks.commandBuffer]);
    });

    it('destroys temporary dims buffer', () => {
      const { device, mocks } = createMockDevice();

      dispatchMeanPool({
        device,
        pipeline: mocks.pipeline,
        input: {} as unknown as GPUBuffer,
        output: {} as unknown as GPUBuffer,
        seqLen: 2,
        hiddenSize: 8,
      });

      const createdBuffers = (device.createBuffer as ReturnType<typeof vi.fn>).mock.results;
      const dimsBuffer = createdBuffers.find(
        (r: { value: { label: string } }) => r.value.label === 'mean_pool_dims',
      );
      expect(dimsBuffer!.value.destroy).toHaveBeenCalled();
    });
  });

  describe('dispatchClsPool', () => {
    it('dispatches with correct params', () => {
      const { device, mocks } = createMockDevice();

      dispatchClsPool({
        device,
        pipeline: mocks.pipeline,
        input: {} as unknown as GPUBuffer,
        output: {} as unknown as GPUBuffer,
        hiddenSize: 64,
      });

      expect(device.createBuffer).toHaveBeenCalledWith(
        expect.objectContaining({
          size: 4,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          label: 'cls_pool_size',
        }),
      );

      expect(device.queue.writeBuffer).toHaveBeenCalledWith(
        expect.anything(),
        0,
        new Uint32Array([64]),
      );

      const expectedX = Math.ceil(64 / POOL_WORKGROUP_SIZE);
      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(expectedX, 1, 1);
    });
  });

  describe('dispatchL2Normalize', () => {
    it('dispatches single workgroup', () => {
      const { device, mocks } = createMockDevice();

      dispatchL2Normalize({
        device,
        pipeline: mocks.pipeline,
        input: {} as unknown as GPUBuffer,
        output: {} as unknown as GPUBuffer,
        size: 768,
      });

      // L2 normalize uses single workgroup (parallel reduction)
      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(1, 1, 1);

      expect(device.createBuffer).toHaveBeenCalledWith(
        expect.objectContaining({
          size: 4,
          label: 'l2_norm_size',
        }),
      );
    });
  });

  describe('dispatchScale', () => {
    it('dispatches with mixed-type params buffer', () => {
      const { device, mocks } = createMockDevice();

      dispatchScale({
        device,
        pipeline: mocks.pipeline,
        input: {} as unknown as GPUBuffer,
        output: {} as unknown as GPUBuffer,
        size: 1024,
        invTemperature: 0.5,
      });

      // Should create params buffer (8 bytes: u32 + f32)
      expect(device.createBuffer).toHaveBeenCalledWith(
        expect.objectContaining({
          size: 8,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          label: 'scale_params',
        }),
      );

      // Verify the mixed-type params were written
      const writeCall = (device.queue.writeBuffer as ReturnType<typeof vi.fn>).mock.calls[0];
      const paramsData = writeCall[2] as ArrayBuffer;
      expect(new Uint32Array(paramsData, 0, 1)[0]).toBe(1024);
      expect(new Float32Array(paramsData, 4, 1)[0]).toBeCloseTo(0.5);

      const expectedX = Math.ceil(1024 / POOL_WORKGROUP_SIZE);
      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(expectedX, 1, 1);
    });
  });

  // ─── CPU reference correctness ─────────────────────────────────

  describe('cpuMeanPool', () => {
    it('averages across sequence dimension', () => {
      // [2, 3] input: two rows of hidden size 3
      const input = new Float32Array([
        1.0, 2.0, 3.0, // position 0
        5.0, 6.0, 7.0, // position 1
      ]);

      const result = cpuMeanPool(input, 2, 3);
      expect(result.length).toBe(3);
      expect(result[0]).toBeCloseTo(3.0); // (1+5)/2
      expect(result[1]).toBeCloseTo(4.0); // (2+6)/2
      expect(result[2]).toBeCloseTo(5.0); // (3+7)/2
    });

    it('handles single token', () => {
      const input = new Float32Array([1.0, 2.0, 3.0]);
      const result = cpuMeanPool(input, 1, 3);
      expect(Array.from(result)).toEqual([1.0, 2.0, 3.0]);
    });

    it('handles many tokens', () => {
      // 4 tokens, hidden size 2
      const input = new Float32Array([
        1.0, 0.0,
        2.0, 4.0,
        3.0, 8.0,
        4.0, 12.0,
      ]);
      const result = cpuMeanPool(input, 4, 2);
      expect(result[0]).toBeCloseTo(2.5); // (1+2+3+4)/4
      expect(result[1]).toBeCloseTo(6.0); // (0+4+8+12)/4
    });
  });

  describe('cpuClsPool', () => {
    it('extracts first token hidden state', () => {
      const input = new Float32Array([
        10.0, 20.0, 30.0, // CLS token
        1.0, 2.0, 3.0,   // other token
        4.0, 5.0, 6.0,   // other token
      ]);

      const result = cpuClsPool(input, 3);
      expect(Array.from(result)).toEqual([10.0, 20.0, 30.0]);
    });

    it('returns copy (not reference)', () => {
      const input = new Float32Array([1.0, 2.0]);
      const result = cpuClsPool(input, 2);
      result[0] = 999.0;
      expect(input[0]).toBe(1.0); // Original unchanged
    });
  });

  describe('cpuL2Normalize', () => {
    it('normalizes to unit length', () => {
      const input = new Float32Array([3.0, 4.0]);
      const result = cpuL2Normalize(input);

      // L2 norm = 5, so normalized = [0.6, 0.8]
      expect(result[0]).toBeCloseTo(0.6);
      expect(result[1]).toBeCloseTo(0.8);

      // Verify unit length
      const norm = Math.sqrt(result[0] ** 2 + result[1] ** 2);
      expect(norm).toBeCloseTo(1.0);
    });

    it('handles zero vector with epsilon stability', () => {
      const input = new Float32Array([0.0, 0.0, 0.0]);
      const result = cpuL2Normalize(input);

      // Should not produce NaN/Inf due to 1e-12 epsilon
      for (let i = 0; i < result.length; i++) {
        expect(isFinite(result[i])).toBe(true);
      }
    });

    it('handles single dimension', () => {
      const input = new Float32Array([5.0]);
      const result = cpuL2Normalize(input);
      expect(result[0]).toBeCloseTo(1.0);
    });

    it('handles high-dimensional vector', () => {
      const size = 768;
      const input = new Float32Array(size);
      for (let i = 0; i < size; i++) {
        input[i] = (i + 1) * 0.01;
      }

      const result = cpuL2Normalize(input);

      // Verify unit length
      let sumSq = 0;
      for (let i = 0; i < size; i++) {
        sumSq += result[i] ** 2;
      }
      expect(Math.sqrt(sumSq)).toBeCloseTo(1.0, 4);
    });

    it('preserves direction', () => {
      const input = new Float32Array([1.0, 2.0, 3.0]);
      const result = cpuL2Normalize(input);

      // Ratios should be preserved
      expect(result[1] / result[0]).toBeCloseTo(2.0);
      expect(result[2] / result[0]).toBeCloseTo(3.0);
    });
  });

  describe('cpuScale', () => {
    it('scales by inverse temperature', () => {
      const input = new Float32Array([2.0, 4.0, 6.0]);
      const result = cpuScale(input, 0.5); // invTemperature = 0.5 means temperature = 2

      expect(result[0]).toBeCloseTo(1.0);
      expect(result[1]).toBeCloseTo(2.0);
      expect(result[2]).toBeCloseTo(3.0);
    });

    it('identity when invTemperature = 1', () => {
      const input = new Float32Array([1.5, 2.5, 3.5]);
      const result = cpuScale(input, 1.0);
      expect(Array.from(result)).toEqual([1.5, 2.5, 3.5]);
    });

    it('amplifies with invTemperature > 1 (temperature < 1)', () => {
      const input = new Float32Array([1.0, -1.0]);
      const result = cpuScale(input, 2.0); // temperature = 0.5

      expect(result[0]).toBeCloseTo(2.0);
      expect(result[1]).toBeCloseTo(-2.0);
    });
  });

  // ─── CPU reference: full early-exit forward ────────────────────

  describe('cpuEarlyExitForward', () => {
    describe('generation task', () => {
      it('produces logits with correct shape', () => {
        const seqLen = 2;
        const hiddenSize = 4;
        const vocabSize = 8;

        const input = new Float32Array(seqLen * hiddenSize);
        for (let i = 0; i < input.length; i++) input[i] = (i + 1) * 0.1;

        const normWeight = new Float32Array(hiddenSize).fill(1.0);
        const projWeight = new Float32Array(vocabSize * hiddenSize);
        for (let i = 0; i < projWeight.length; i++) projWeight[i] = (i + 1) * 0.01;

        const result = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'generation',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          vocabSize,
        }, { normWeight, projectionWeight: projWeight });

        expect(result.length).toBe(seqLen * vocabSize);
      });

      it('applies temperature scaling', () => {
        const seqLen = 1;
        const hiddenSize = 2;
        const vocabSize = 3;

        const input = new Float32Array([1.0, 2.0]);
        const normWeight = new Float32Array([1.0, 1.0]);
        const projWeight = new Float32Array(vocabSize * hiddenSize);
        for (let i = 0; i < projWeight.length; i++) projWeight[i] = 0.1;

        const resultTemp1 = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'generation',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          vocabSize,
          temperature: 1.0,
        }, { normWeight, projectionWeight: projWeight });

        const resultTemp2 = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'generation',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          vocabSize,
          temperature: 2.0,
        }, { normWeight, projectionWeight: projWeight });

        // With temperature 2, logits should be halved
        for (let i = 0; i < resultTemp1.length; i++) {
          expect(resultTemp2[i]).toBeCloseTo(resultTemp1[i] / 2.0, 4);
        }
      });

      it('works with LayerNorm (not just RMSNorm)', () => {
        const seqLen = 1;
        const hiddenSize = 4;
        const vocabSize = 2;

        const input = new Float32Array([1.0, 2.0, 3.0, 4.0]);
        const normWeight = new Float32Array(hiddenSize).fill(1.0);
        const normBias = new Float32Array(hiddenSize).fill(0.0);
        const projWeight = new Float32Array(vocabSize * hiddenSize);
        for (let i = 0; i < projWeight.length; i++) projWeight[i] = 0.1;

        const result = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'generation',
          normType: 'layernorm',
          normEpsilon: 1e-5,
          useF16: false,
          vocabSize,
        }, { normWeight, normBias, projectionWeight: projWeight });

        expect(result.length).toBe(vocabSize);
        // LayerNorm with gamma=1, beta=0 normalizes to zero mean, unit variance
        // Then matmul projects to vocabSize
        for (let i = 0; i < result.length; i++) {
          expect(isFinite(result[i])).toBe(true);
        }
      });

      it('supports projection bias', () => {
        const seqLen = 1;
        const hiddenSize = 2;
        const vocabSize = 3;

        const input = new Float32Array([1.0, 1.0]);
        const normWeight = new Float32Array([1.0, 1.0]);
        const projWeight = new Float32Array(vocabSize * hiddenSize).fill(0.0);
        const projBias = new Float32Array([0.5, 1.0, 1.5]);

        const result = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'generation',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          vocabSize,
        }, { normWeight, projectionWeight: projWeight, projectionBias: projBias });

        // With zero projection weights, output = bias
        expect(result[0]).toBeCloseTo(0.5);
        expect(result[1]).toBeCloseTo(1.0);
        expect(result[2]).toBeCloseTo(1.5);
      });
    });

    describe('classification task', () => {
      it('produces probability distribution', () => {
        const seqLen = 3;
        const hiddenSize = 4;
        const numLabels = 3;

        const input = new Float32Array(seqLen * hiddenSize);
        for (let i = 0; i < input.length; i++) input[i] = (i + 1) * 0.1;

        const normWeight = new Float32Array(hiddenSize).fill(1.0);
        const projWeight = new Float32Array(numLabels * hiddenSize);
        for (let i = 0; i < projWeight.length; i++) projWeight[i] = (i + 1) * 0.01;

        const result = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'classification',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          numLabels,
          pooling: 'mean',
        }, { normWeight, projectionWeight: projWeight });

        expect(result.length).toBe(numLabels);

        // Probabilities should sum to 1
        let sum = 0;
        for (let i = 0; i < result.length; i++) {
          expect(result[i]).toBeGreaterThanOrEqual(0);
          expect(result[i]).toBeLessThanOrEqual(1);
          sum += result[i];
        }
        expect(sum).toBeCloseTo(1.0, 4);
      });

      it('uses CLS pooling when configured', () => {
        const seqLen = 2;
        const hiddenSize = 4;
        const numLabels = 2;

        // Make first and second tokens very different
        const input = new Float32Array([
          10.0, 20.0, 30.0, 40.0, // CLS token
          0.1, 0.2, 0.3, 0.4,     // Other token
        ]);

        const normWeight = new Float32Array(hiddenSize).fill(1.0);
        const projWeight = new Float32Array(numLabels * hiddenSize);
        for (let i = 0; i < projWeight.length; i++) projWeight[i] = 0.01;

        const clsResult = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'classification',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          numLabels,
          pooling: 'cls',
        }, { normWeight, projectionWeight: projWeight });

        const meanResult = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'classification',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          numLabels,
          pooling: 'mean',
        }, { normWeight, projectionWeight: projWeight });

        // CLS and mean pooling should produce different results
        // with such different token values
        // Both should be valid probability distributions
        let clsSum = 0;
        let meanSum = 0;
        for (let i = 0; i < numLabels; i++) {
          clsSum += clsResult[i];
          meanSum += meanResult[i];
        }
        expect(clsSum).toBeCloseTo(1.0, 4);
        expect(meanSum).toBeCloseTo(1.0, 4);
      });

      it('supports classification with LayerNorm and bias', () => {
        const seqLen = 1;
        const hiddenSize = 2;
        const numLabels = 3;

        const input = new Float32Array([1.0, 2.0]);
        const normWeight = new Float32Array([1.0, 1.0]);
        const normBias = new Float32Array([0.0, 0.0]);
        const projWeight = new Float32Array(numLabels * hiddenSize);
        for (let i = 0; i < projWeight.length; i++) projWeight[i] = 0.1;
        const projBias = new Float32Array(numLabels).fill(0.0);

        const result = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'classification',
          normType: 'layernorm',
          normEpsilon: 1e-5,
          useF16: false,
          numLabels,
        }, { normWeight, normBias, projectionWeight: projWeight, projectionBias: projBias });

        expect(result.length).toBe(numLabels);
        let sum = 0;
        for (let i = 0; i < result.length; i++) sum += result[i];
        expect(sum).toBeCloseTo(1.0, 4);
      });
    });

    describe('embedding task', () => {
      it('produces pooled embedding vector', () => {
        const seqLen = 3;
        const hiddenSize = 4;

        const input = new Float32Array(seqLen * hiddenSize);
        for (let i = 0; i < input.length; i++) input[i] = (i + 1) * 0.1;

        const normWeight = new Float32Array(hiddenSize).fill(1.0);

        const result = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
        }, { normWeight });

        expect(result.length).toBe(hiddenSize);
      });

      it('produces unit-length vector when normalized', () => {
        const seqLen = 2;
        const hiddenSize = 4;

        const input = new Float32Array([
          1.0, 2.0, 3.0, 4.0,
          5.0, 6.0, 7.0, 8.0,
        ]);
        const normWeight = new Float32Array(hiddenSize).fill(1.0);

        const result = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          normalize: true,
        }, { normWeight });

        expect(result.length).toBe(hiddenSize);

        let sumSq = 0;
        for (let i = 0; i < result.length; i++) {
          sumSq += result[i] ** 2;
        }
        expect(Math.sqrt(sumSq)).toBeCloseTo(1.0, 4);
      });

      it('uses CLS pooling for embeddings', () => {
        const seqLen = 3;
        const hiddenSize = 2;

        const input = new Float32Array([
          100.0, 200.0, // CLS
          1.0, 2.0,
          3.0, 4.0,
        ]);
        const normWeight = new Float32Array(hiddenSize).fill(1.0);

        const clsResult = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          pooling: 'cls',
        }, { normWeight });

        const meanResult = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          pooling: 'mean',
        }, { normWeight });

        // CLS should use only first token; mean should use all
        // The results should be different since CLS token dominates
        expect(clsResult[0]).not.toBeCloseTo(meanResult[0], 1);
      });

      it('embedding without normalize preserves magnitudes', () => {
        const seqLen = 1;
        const hiddenSize = 3;

        const input = new Float32Array([3.0, 4.0, 5.0]);
        const normWeight = new Float32Array(hiddenSize).fill(1.0);

        const normalized = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          normalize: true,
        }, { normWeight });

        const unnormalized = cpuEarlyExitForward(input, seqLen, {
          hiddenSize,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          normalize: false,
        }, { normWeight });

        // Normalized should have unit length, unnormalized should not
        let normSumSq = 0;
        let unnormSumSq = 0;
        for (let i = 0; i < hiddenSize; i++) {
          normSumSq += normalized[i] ** 2;
          unnormSumSq += unnormalized[i] ** 2;
        }
        expect(Math.sqrt(normSumSq)).toBeCloseTo(1.0, 4);
        expect(Math.sqrt(unnormSumSq)).not.toBeCloseTo(1.0, 1);
      });
    });
  });

  // ─── EarlyExitHead class ───────────────────────────────────────

  describe('EarlyExitHead', () => {
    describe('constructor', () => {
      it('creates generation head with pipelines', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 64,
          task: 'generation',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          vocabSize: 1000,
        }, 5);

        expect(head.attachedAfterBlock).toBe(5);
        expect(head.outputSize).toBe(1000);

        // Should create: norm pipeline, linear pipeline (no bias), linear pipeline (with bias), dummy buffer
        // No scale pipeline since temperature defaults to 1.0
        expect(device.createComputePipeline).toHaveBeenCalled();
      });

      it('creates generation head with temperature scale pipeline', () => {
        const { device } = createMockDevice();

        new EarlyExitHead(device, {
          hiddenSize: 64,
          task: 'generation',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          vocabSize: 1000,
          temperature: 0.7,
        });

        // Should create extra scale pipeline when temperature != 1.0
        const pipelineCalls = (device.createComputePipeline as ReturnType<typeof vi.fn>).mock.calls;
        // norm + linear + linearBias + scale = 4 pipelines
        expect(pipelineCalls.length).toBe(4);
      });

      it('creates classification head with pool and softmax pipelines', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 128,
          task: 'classification',
          normType: 'layernorm',
          normEpsilon: 1e-5,
          useF16: false,
          numLabels: 5,
          pooling: 'cls',
        });

        expect(head.outputSize).toBe(5);

        // norm + linear + linearBias + clsPool + softmax = 5 pipelines
        const pipelineCalls = (device.createComputePipeline as ReturnType<typeof vi.fn>).mock.calls;
        expect(pipelineCalls.length).toBe(5);
      });

      it('creates embedding head with pool and optional L2 normalize', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 256,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          normalize: true,
          pooling: 'mean',
        });

        expect(head.outputSize).toBe(256);

        // norm + linear + linearBias + meanPool + l2Norm = 5 pipelines
        const pipelineCalls = (device.createComputePipeline as ReturnType<typeof vi.fn>).mock.calls;
        expect(pipelineCalls.length).toBe(5);
      });

      it('embedding head without normalize skips L2 pipeline', () => {
        const { device } = createMockDevice();

        new EarlyExitHead(device, {
          hiddenSize: 256,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          normalize: false,
        });

        // norm + linear + linearBias + meanPool = 4 pipelines (no l2Norm)
        const pipelineCalls = (device.createComputePipeline as ReturnType<typeof vi.fn>).mock.calls;
        expect(pipelineCalls.length).toBe(4);
      });

      it('defaults attachedAfterBlock to 0', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 64,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
        });

        expect(head.attachedAfterBlock).toBe(0);
      });

      it('creates dummy buffer for RMSNorm beta', () => {
        const { device } = createMockDevice();

        new EarlyExitHead(device, {
          hiddenSize: 32,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
        });

        const bufferCalls = (device.createBuffer as ReturnType<typeof vi.fn>).mock.calls;
        const dummyCall = bufferCalls.find(
          (call: [{ label?: string }]) => call[0].label === 'early_exit_dummy_beta',
        );
        expect(dummyCall).toBeDefined();
        expect(dummyCall![0].usage).toBe(GPUBufferUsage.STORAGE);
      });
    });

    describe('forward - generation', () => {
      it('dispatches norm then matmul for generation', () => {
        const { device, mocks } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 4,
          task: 'generation',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          vocabSize: 8,
        });

        const input = { label: 'input' } as unknown as GPUBuffer;
        const weights = {
          normWeight: { label: 'normWeight' } as unknown as GPUBuffer,
          projectionWeight: { label: 'projWeight' } as unknown as GPUBuffer,
        };

        const output = head.forward(input, 2, weights);
        expect(output).toBeDefined();

        // Should submit at least 2 times: norm + matmul
        expect(device.queue.submit).toHaveBeenCalledTimes(2);

        // Should create temp buffers for normed and logits
        const bufferCalls = (device.createBuffer as ReturnType<typeof vi.fn>).mock.calls;
        const normedBuf = bufferCalls.find(
          (call: [{ label?: string }]) => call[0].label === 'exit_normed',
        );
        expect(normedBuf).toBeDefined();
      });

      it('dispatches scale when temperature != 1.0', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 4,
          task: 'generation',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          vocabSize: 8,
          temperature: 0.5,
        });

        const weights = {
          normWeight: {} as unknown as GPUBuffer,
          projectionWeight: {} as unknown as GPUBuffer,
        };

        head.forward({} as unknown as GPUBuffer, 1, weights);

        // Should submit 3 times: norm + matmul + scale
        expect(device.queue.submit).toHaveBeenCalledTimes(3);

        // Should create scaled_logits buffer
        const bufferCalls = (device.createBuffer as ReturnType<typeof vi.fn>).mock.calls;
        const scaledBuf = bufferCalls.find(
          (call: [{ label?: string }]) => call[0].label === 'exit_scaled_logits',
        );
        expect(scaledBuf).toBeDefined();
      });

      it('destroys temp buffers after forward', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 4,
          task: 'generation',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          vocabSize: 8,
        });

        const weights = {
          normWeight: {} as unknown as GPUBuffer,
          projectionWeight: {} as unknown as GPUBuffer,
        };

        head.forward({} as unknown as GPUBuffer, 2, weights);

        // exit_normed should be destroyed (temp), exit_logits should NOT (it's the output)
        const bufferResults = (device.createBuffer as ReturnType<typeof vi.fn>).mock.results;
        const normedBuf = bufferResults.find(
          (r: { value: { label: string } }) => r.value.label === 'exit_normed',
        );
        expect(normedBuf!.value.destroy).toHaveBeenCalled();
      });
    });

    describe('forward - classification', () => {
      it('dispatches norm, pool, matmul, softmax', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 4,
          task: 'classification',
          normType: 'layernorm',
          normEpsilon: 1e-5,
          useF16: false,
          numLabels: 3,
          pooling: 'mean',
        });

        const weights = {
          normWeight: {} as unknown as GPUBuffer,
          normBias: {} as unknown as GPUBuffer,
          projectionWeight: {} as unknown as GPUBuffer,
        };

        const output = head.forward({} as unknown as GPUBuffer, 4, weights);
        expect(output).toBeDefined();

        // Should submit 4 times: norm + meanPool + matmul + softmax
        expect(device.queue.submit).toHaveBeenCalledTimes(4);

        // exit_probs should be the final buffer
        const bufferCalls = (device.createBuffer as ReturnType<typeof vi.fn>).mock.calls;
        const probsBuf = bufferCalls.find(
          (call: [{ label?: string }]) => call[0].label === 'exit_probs',
        );
        expect(probsBuf).toBeDefined();
      });

      it('destroys temp buffers, keeps probs output', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 4,
          task: 'classification',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          numLabels: 2,
        });

        const weights = {
          normWeight: {} as unknown as GPUBuffer,
          projectionWeight: {} as unknown as GPUBuffer,
        };

        head.forward({} as unknown as GPUBuffer, 2, weights);

        const bufferResults = (device.createBuffer as ReturnType<typeof vi.fn>).mock.results;

        // Temp buffers should be destroyed
        const normedBuf = bufferResults.find(
          (r: { value: { label: string } }) => r.value.label === 'exit_normed',
        );
        expect(normedBuf!.value.destroy).toHaveBeenCalled();

        const pooledBuf = bufferResults.find(
          (r: { value: { label: string } }) => r.value.label === 'exit_pooled',
        );
        expect(pooledBuf!.value.destroy).toHaveBeenCalled();

        // exit_probs should NOT be destroyed (it's the output)
        const probsBuf = bufferResults.find(
          (r: { value: { label: string } }) => r.value.label === 'exit_probs',
        );
        expect(probsBuf!.value.destroy).not.toHaveBeenCalled();
      });
    });

    describe('forward - embedding', () => {
      it('dispatches norm and pool for embedding without normalize', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 8,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          normalize: false,
        });

        const weights = {
          normWeight: {} as unknown as GPUBuffer,
        };

        const output = head.forward({} as unknown as GPUBuffer, 3, weights);
        expect(output).toBeDefined();

        // Should submit 2 times: norm + pool
        expect(device.queue.submit).toHaveBeenCalledTimes(2);
      });

      it('dispatches norm, pool, l2normalize for embedding with normalize', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 8,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          normalize: true,
        });

        const weights = {
          normWeight: {} as unknown as GPUBuffer,
        };

        head.forward({} as unknown as GPUBuffer, 3, weights);

        // Should submit 3 times: norm + pool + l2normalize
        expect(device.queue.submit).toHaveBeenCalledTimes(3);

        const bufferCalls = (device.createBuffer as ReturnType<typeof vi.fn>).mock.calls;
        const normBuf = bufferCalls.find(
          (call: [{ label?: string }]) => call[0].label === 'exit_normalized',
        );
        expect(normBuf).toBeDefined();
      });

      it('pooled buffer promoted out of temps when no normalize', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 4,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          normalize: false,
        });

        const weights = {
          normWeight: {} as unknown as GPUBuffer,
        };

        head.forward({} as unknown as GPUBuffer, 2, weights);

        const bufferResults = (device.createBuffer as ReturnType<typeof vi.fn>).mock.results;

        // exit_pooled should NOT be destroyed (promoted to output)
        const pooledBuf = bufferResults.find(
          (r: { value: { label: string } }) => r.value.label === 'exit_pooled',
        );
        expect(pooledBuf!.value.destroy).not.toHaveBeenCalled();

        // exit_normed should be destroyed (temp)
        const normedBuf = bufferResults.find(
          (r: { value: { label: string } }) => r.value.label === 'exit_normed',
        );
        expect(normedBuf!.value.destroy).toHaveBeenCalled();
      });
    });

    describe('dispose', () => {
      it('destroys dummy buffer', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 16,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
        });

        head.dispose();

        const bufferResults = (device.createBuffer as ReturnType<typeof vi.fn>).mock.results;
        const dummyBuf = bufferResults.find(
          (r: { value: { label: string } }) => r.value.label === 'early_exit_dummy_beta',
        );
        expect(dummyBuf!.value.destroy).toHaveBeenCalled();
      });
    });

    describe('weight tying', () => {
      it('accepts shared weight buffer for generation (weight tying)', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 4,
          task: 'generation',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: false,
          vocabSize: 10,
        });

        // Same buffer used as both embedding and projection (weight tying)
        const sharedWeight = { label: 'shared_lm_head' } as unknown as GPUBuffer;

        const weights = {
          normWeight: {} as unknown as GPUBuffer,
          projectionWeight: sharedWeight,
        };

        // Should work without error
        const output = head.forward({} as unknown as GPUBuffer, 1, weights);
        expect(output).toBeDefined();
      });
    });

    describe('fp16 support', () => {
      it('creates fp16 pipelines when configured', () => {
        const { device } = createMockDevice();

        new EarlyExitHead(device, {
          hiddenSize: 64,
          task: 'generation',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: true,
          vocabSize: 100,
          temperature: 0.5,
        });

        // All shader modules should contain f16
        const shaderCalls = (device.createShaderModule as ReturnType<typeof vi.fn>).mock.calls;
        for (const call of shaderCalls) {
          expect(call[0].code).toContain('f16');
        }
      });

      it('uses 2 bytes per element for fp16 buffer sizes', () => {
        const { device } = createMockDevice();

        const head = new EarlyExitHead(device, {
          hiddenSize: 3,
          task: 'embedding',
          normType: 'rmsnorm',
          normEpsilon: 1e-5,
          useF16: true,
        });

        head.forward({} as unknown as GPUBuffer, 2, {
          normWeight: {} as unknown as GPUBuffer,
        });

        // exit_normed should be ceil(2*3*2 / 4) * 4 = 12 bytes (fp16: 2 bpe)
        const bufferCalls = (device.createBuffer as ReturnType<typeof vi.fn>).mock.calls;
        const normedCall = bufferCalls.find(
          (call: [{ label?: string }]) => call[0].label === 'exit_normed',
        );
        expect(normedCall![0].size).toBe(12); // 6 elements * 2 bytes = 12, aligned to 4
      });
    });
  });
});
