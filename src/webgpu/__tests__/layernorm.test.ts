import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  generateLayerNormShader,
  createLayerNormPipeline,
  computeLayerNormWorkgroups,
  dispatchLayerNorm,
  cpuLayerNorm,
  cpuRmsNorm,
  LAYERNORM_WORKGROUP_SIZE,
} from '../kernels/layernorm.js';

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

describe('layernorm kernel', () => {
  beforeEach(() => {
    setupGPUBufferUsage();
  });

  describe('generateLayerNormShader - LayerNorm variant', () => {
    it('generates fp32 LayerNorm shader', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'layernorm' });

      expect(code).toContain('array<f32>');
      expect(code).toContain(`@workgroup_size(${LAYERNORM_WORKGROUP_SIZE}, 1, 1)`);
      expect(code).toContain('workgroupBarrier()');
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 LayerNorm shader', () => {
      const code = generateLayerNormShader({ useF16: true, normType: 'layernorm' });

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
      expect(code).not.toContain('array<f32>');
    });

    it('has correct bind group layout with 5 bindings', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'layernorm' });

      expect(code).toContain('@group(0) @binding(0) var<storage, read> input');
      expect(code).toContain('@group(0) @binding(1) var<storage, read_write> output');
      expect(code).toContain('@group(0) @binding(2) var<storage, read> gamma');
      expect(code).toContain('@group(0) @binding(3) var<storage, read> beta');
      expect(code).toContain('@group(0) @binding(4) var<uniform> params');
      expect(code).not.toContain('@binding(5)');
    });

    it('uses Params struct with rows, cols, and epsilon', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'layernorm' });

      expect(code).toContain('struct Params');
      expect(code).toContain('rows: u32');
      expect(code).toContain('cols: u32');
      expect(code).toContain('epsilon: f32');
    });

    it('uses f16 epsilon type for fp16 variant', () => {
      const code = generateLayerNormShader({ useF16: true, normType: 'layernorm' });

      expect(code).toContain('epsilon: f16');
    });

    it('uses shared memory for parallel reduction', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'layernorm' });

      expect(code).toContain(`var<workgroup> wg_scratch: array<f32, ${LAYERNORM_WORKGROUP_SIZE}>`);
    });

    it('computes mean in first pass', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'layernorm' });

      expect(code).toContain('localSum = localSum + input[rowOffset + i]');
      expect(code).toContain('let mean = wg_scratch[0] / colsF');
    });

    it('computes variance in second pass', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'layernorm' });

      expect(code).toContain('let diff = input[rowOffset + i] - mean');
      expect(code).toContain('localVar = localVar + diff * diff');
      expect(code).toContain('let variance = wg_scratch[0] / colsF');
    });

    it('applies scale (gamma) and bias (beta)', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'layernorm' });

      expect(code).toContain('gamma[i] * normalized + beta[i]');
    });

    it('handles rows wider than workgroup size via strided loops', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'layernorm' });

      expect(code).toContain('for (var i = tid; i < params.cols; i = i + WORKGROUP_SIZE)');
    });

    it('guards against out-of-range rows', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'layernorm' });

      expect(code).toContain('if (row >= params.rows)');
    });
  });

  describe('generateLayerNormShader - RMSNorm variant', () => {
    it('generates fp32 RMSNorm shader', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'rmsnorm' });

      expect(code).toContain('array<f32>');
      expect(code).toContain(`@workgroup_size(${LAYERNORM_WORKGROUP_SIZE}, 1, 1)`);
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 RMSNorm shader', () => {
      const code = generateLayerNormShader({ useF16: true, normType: 'rmsnorm' });

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
    });

    it('computes mean(x^2) instead of mean', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'rmsnorm' });

      expect(code).toContain('localSumSq = localSumSq + val * val');
      expect(code).toContain('let meanSq = wg_scratch[0] / colsF');
    });

    it('does not compute variance or mean subtraction', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'rmsnorm' });

      expect(code).not.toContain('variance');
      expect(code).not.toContain('let mean =');
      expect(code).not.toContain('localVar');
    });

    it('applies only gamma (no beta addition)', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'rmsnorm' });

      expect(code).toContain('input[rowOffset + i] * invRms * gamma[i]');
      // Should not have beta[i] in the normalization output
      expect(code).not.toContain('+ beta[i]');
    });

    it('uses invRms for normalization', () => {
      const code = generateLayerNormShader({ useF16: false, normType: 'rmsnorm' });

      expect(code).toContain('let invRms');
      expect(code).toContain('sqrt(meanSq + params.epsilon)');
    });
  });

  describe('computeLayerNormWorkgroups', () => {
    it('returns one workgroup per row', () => {
      expect(computeLayerNormWorkgroups(4)).toEqual({ x: 4, y: 1, z: 1 });
    });

    it('handles single row', () => {
      expect(computeLayerNormWorkgroups(1)).toEqual({ x: 1, y: 1, z: 1 });
    });

    it('handles many rows', () => {
      expect(computeLayerNormWorkgroups(1024)).toEqual({ x: 1024, y: 1, z: 1 });
    });
  });

  describe('createLayerNormPipeline', () => {
    it('creates shader module and compute pipeline for LayerNorm', () => {
      const { device, mocks } = createMockDevice();
      const pipeline = createLayerNormPipeline(device, { useF16: false, normType: 'layernorm' });

      expect(device.createShaderModule).toHaveBeenCalledTimes(1);
      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('fn main');
      expect(shaderCall.code).toContain('array<f32>');
      expect(shaderCall.code).toContain('let mean =');

      expect(device.createComputePipeline).toHaveBeenCalledWith({
        layout: 'auto',
        compute: {
          module: mocks.shaderModule,
          entryPoint: 'main',
        },
      });

      expect(pipeline).toBe(mocks.pipeline);
    });

    it('creates pipeline for RMSNorm variant', () => {
      const { device } = createMockDevice();
      createLayerNormPipeline(device, { useF16: false, normType: 'rmsnorm' });

      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('meanSq');
      expect(shaderCall.code).not.toContain('let mean =');
    });

    it('uses f16 shader when requested', () => {
      const { device } = createMockDevice();
      createLayerNormPipeline(device, { useF16: true, normType: 'layernorm' });

      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('enable f16');
      expect(shaderCall.code).toContain('array<f16>');
    });
  });

  describe('dispatchLayerNorm', () => {
    it('creates params uniform buffer with correct size and usage', () => {
      const { device, mocks } = createMockDevice();

      dispatchLayerNorm({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        gamma: {} as GPUBuffer,
        beta: {} as GPUBuffer,
        rows: 4,
        cols: 128,
        epsilon: 1e-5,
      });

      expect(device.createBuffer).toHaveBeenCalledWith({
        size: 12,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        label: 'layernorm_params',
      });
    });

    it('writes correct rows, cols, and epsilon to uniform buffer', () => {
      const { device, mocks } = createMockDevice();

      dispatchLayerNorm({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        gamma: {} as GPUBuffer,
        beta: {} as GPUBuffer,
        rows: 8,
        cols: 512,
        epsilon: 1e-5,
      });

      const writeCall = vi.mocked(device.queue.writeBuffer).mock.calls[0];
      const data = writeCall[2] as ArrayBuffer;
      const u32 = new Uint32Array(data, 0, 2);
      const f32 = new Float32Array(data, 8, 1);
      expect(u32[0]).toBe(8); // rows
      expect(u32[1]).toBe(512); // cols
      expect(f32[0]).toBeCloseTo(1e-5, 10); // epsilon
    });

    it('creates bind group with 5 entries', () => {
      const { device, mocks } = createMockDevice();
      const mockInput = { label: 'input' } as unknown as GPUBuffer;
      const mockOutput = { label: 'output' } as unknown as GPUBuffer;
      const mockGamma = { label: 'gamma' } as unknown as GPUBuffer;
      const mockBeta = { label: 'beta' } as unknown as GPUBuffer;

      dispatchLayerNorm({
        device,
        pipeline: mocks.pipeline,
        input: mockInput,
        output: mockOutput,
        gamma: mockGamma,
        beta: mockBeta,
        rows: 4,
        cols: 64,
        epsilon: 1e-5,
      });

      expect(device.createBindGroup).toHaveBeenCalledTimes(1);
      const bgCall = vi.mocked(device.createBindGroup).mock.calls[0][0];
      expect(bgCall.entries).toHaveLength(5);
      expect(bgCall.entries[0]).toEqual({ binding: 0, resource: { buffer: mockInput } });
      expect(bgCall.entries[1]).toEqual({ binding: 1, resource: { buffer: mockOutput } });
      expect(bgCall.entries[2]).toEqual({ binding: 2, resource: { buffer: mockGamma } });
      expect(bgCall.entries[3]).toEqual({ binding: 3, resource: { buffer: mockBeta } });
      expect(bgCall.entries[4].binding).toBe(4); // params buffer
    });

    it('dispatches one workgroup per row', () => {
      const { device, mocks } = createMockDevice();

      dispatchLayerNorm({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        gamma: {} as GPUBuffer,
        beta: {} as GPUBuffer,
        rows: 6,
        cols: 128,
        epsilon: 1e-5,
      });

      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(6, 1, 1);
    });

    it('sets pipeline and bind group on compute pass', () => {
      const { device, mocks } = createMockDevice();

      dispatchLayerNorm({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        gamma: {} as GPUBuffer,
        beta: {} as GPUBuffer,
        rows: 2,
        cols: 32,
        epsilon: 1e-5,
      });

      expect(mocks.computePass.setPipeline).toHaveBeenCalledWith(mocks.pipeline);
      expect(mocks.computePass.setBindGroup).toHaveBeenCalledWith(0, mocks.bindGroup);
      expect(mocks.computePass.end).toHaveBeenCalled();
    });

    it('submits the command buffer', () => {
      const { device, mocks } = createMockDevice();

      dispatchLayerNorm({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        gamma: {} as GPUBuffer,
        beta: {} as GPUBuffer,
        rows: 2,
        cols: 32,
        epsilon: 1e-5,
      });

      expect(device.queue.submit).toHaveBeenCalledWith([mocks.commandBuffer]);
    });

    it('destroys the temporary params buffer after dispatch', () => {
      const { device, mocks } = createMockDevice();

      dispatchLayerNorm({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        gamma: {} as GPUBuffer,
        beta: {} as GPUBuffer,
        rows: 2,
        cols: 32,
        epsilon: 1e-5,
      });

      const createdBuffer = vi.mocked(device.createBuffer).mock.results[0].value;
      expect(createdBuffer.destroy).toHaveBeenCalled();
    });
  });

  describe('cpuLayerNorm', () => {
    it('normalizes a single element to 0 (zero variance edge case)', () => {
      // With a single element, mean = x, variance = 0, so normalized = 0
      // output = gamma * 0 + beta = beta
      const input = new Float32Array([5.0]);
      const gamma = new Float32Array([2.0]);
      const beta = new Float32Array([1.0]);
      const result = cpuLayerNorm(input, gamma, beta, 1, 1);
      expect(result[0]).toBeCloseTo(1.0, 5); // beta
    });

    it('normalizes constant input to beta', () => {
      // All same values: mean = 3, variance = 0, normalized = 0
      // output = gamma * 0 + beta = beta for all elements
      const input = new Float32Array([3, 3, 3, 3]);
      const gamma = new Float32Array([1, 1, 1, 1]);
      const beta = new Float32Array([0.5, 0.5, 0.5, 0.5]);
      const result = cpuLayerNorm(input, gamma, beta, 1, 4);
      for (let i = 0; i < 4; i++) {
        expect(result[i]).toBeCloseTo(0.5, 5);
      }
    });

    it('output has zero mean (with gamma=1, beta=0)', () => {
      const input = new Float32Array([1, 2, 3, 4, 5]);
      const gamma = new Float32Array([1, 1, 1, 1, 1]);
      const beta = new Float32Array([0, 0, 0, 0, 0]);
      const result = cpuLayerNorm(input, gamma, beta, 1, 5);

      let sum = 0;
      for (let i = 0; i < 5; i++) {
        sum += result[i];
      }
      expect(sum / 5).toBeCloseTo(0, 5);
    });

    it('output has unit variance (with gamma=1, beta=0)', () => {
      const input = new Float32Array([1, 2, 3, 4, 5]);
      const gamma = new Float32Array([1, 1, 1, 1, 1]);
      const beta = new Float32Array([0, 0, 0, 0, 0]);
      const result = cpuLayerNorm(input, gamma, beta, 1, 5);

      let sum = 0;
      let sumSq = 0;
      for (let i = 0; i < 5; i++) {
        sum += result[i];
        sumSq += result[i] * result[i];
      }
      const mean = sum / 5;
      const variance = sumSq / 5 - mean * mean;
      expect(variance).toBeCloseTo(1.0, 4);
    });

    it('applies gamma scaling', () => {
      const input = new Float32Array([1, 3]); // mean=2, std=1
      const gamma = new Float32Array([2, 2]);
      const beta = new Float32Array([0, 0]);
      const result = cpuLayerNorm(input, gamma, beta, 1, 2);

      // normalized: [-1, 1], scaled: [-2, 2] (epsilon causes tiny drift)
      expect(result[0]).toBeCloseTo(-2.0, 4);
      expect(result[1]).toBeCloseTo(2.0, 4);
    });

    it('applies beta offset', () => {
      const input = new Float32Array([1, 3]); // mean=2, std=1
      const gamma = new Float32Array([1, 1]);
      const beta = new Float32Array([5, 5]);
      const result = cpuLayerNorm(input, gamma, beta, 1, 2);

      // normalized: [-1, 1], with beta: [4, 6]
      expect(result[0]).toBeCloseTo(4.0, 5);
      expect(result[1]).toBeCloseTo(6.0, 5);
    });

    it('handles multiple rows independently', () => {
      // Row 0: [1, 3], Row 1: [10, 20]
      const input = new Float32Array([1, 3, 10, 20]);
      const gamma = new Float32Array([1, 1]);
      const beta = new Float32Array([0, 0]);
      const result = cpuLayerNorm(input, gamma, beta, 2, 2);

      // Each row normalized to zero mean, unit variance (epsilon causes tiny drift)
      // Row 0: mean=2, std=1, normalized=[-1, 1]
      expect(result[0]).toBeCloseTo(-1.0, 4);
      expect(result[1]).toBeCloseTo(1.0, 4);

      // Row 1: mean=15, std=5, normalized=[-1, 1]
      expect(result[2]).toBeCloseTo(-1.0, 4);
      expect(result[3]).toBeCloseTo(1.0, 4);
    });

    it('respects configurable epsilon', () => {
      const input = new Float32Array([0, 0]); // zero variance
      const gamma = new Float32Array([1, 1]);
      const beta = new Float32Array([0, 0]);

      // With large epsilon, the invStd will be smaller
      const result = cpuLayerNorm(input, gamma, beta, 1, 2, 1.0);
      // variance = 0, invStd = 1/sqrt(0 + 1.0) = 1.0
      // normalized = (0 - 0) * 1.0 = 0
      expect(result[0]).toBeCloseTo(0, 5);
      expect(result[1]).toBeCloseTo(0, 5);
    });

    it('handles wide rows', () => {
      const cols = 512;
      const input = new Float32Array(cols);
      for (let i = 0; i < cols; i++) {
        input[i] = Math.sin(i);
      }
      const gamma = new Float32Array(cols).fill(1);
      const beta = new Float32Array(cols).fill(0);

      const result = cpuLayerNorm(input, gamma, beta, 1, cols);

      // Verify zero mean
      let sum = 0;
      for (let i = 0; i < cols; i++) {
        sum += result[i];
      }
      expect(sum / cols).toBeCloseTo(0, 4);
    });

    it('handles many rows', () => {
      const rows = 16;
      const cols = 8;
      const input = new Float32Array(rows * cols);
      for (let i = 0; i < input.length; i++) {
        input[i] = Math.sin(i) * 10;
      }
      const gamma = new Float32Array(cols).fill(1);
      const beta = new Float32Array(cols).fill(0);

      const result = cpuLayerNorm(input, gamma, beta, rows, cols);

      for (let r = 0; r < rows; r++) {
        let rowSum = 0;
        for (let c = 0; c < cols; c++) {
          rowSum += result[r * cols + c];
        }
        expect(rowSum / cols).toBeCloseTo(0, 4);
      }
    });

    it('per-element gamma and beta', () => {
      const input = new Float32Array([1, 3]); // mean=2, std=1, normalized=[-1, 1]
      const gamma = new Float32Array([0.5, 2.0]);
      const beta = new Float32Array([1.0, -1.0]);
      const result = cpuLayerNorm(input, gamma, beta, 1, 2);

      // elem 0: 0.5 * (-1) + 1.0 = 0.5 (epsilon causes tiny drift)
      expect(result[0]).toBeCloseTo(0.5, 4);
      // elem 1: 2.0 * (1) + (-1.0) = 1.0
      expect(result[1]).toBeCloseTo(1.0, 4);
    });
  });

  describe('cpuRmsNorm', () => {
    it('normalizes a single element', () => {
      // x=5, mean(x^2)=25, rms=5, invRms=0.2
      // output = 5 * 0.2 * gamma = 1 * gamma
      const input = new Float32Array([5.0]);
      const gamma = new Float32Array([2.0]);
      const result = cpuRmsNorm(input, gamma, 1, 1);
      expect(result[0]).toBeCloseTo(2.0, 4);
    });

    it('does not subtract mean (unlike LayerNorm)', () => {
      const input = new Float32Array([3, 3, 3, 3]);
      const gamma = new Float32Array([1, 1, 1, 1]);
      const result = cpuRmsNorm(input, gamma, 1, 4);

      // mean(x^2)=9, rms=3, invRms=1/3
      // output = 3 * (1/3) * 1 = 1
      for (let i = 0; i < 4; i++) {
        expect(result[i]).toBeCloseTo(1.0, 5);
      }
    });

    it('scales by gamma', () => {
      const input = new Float32Array([3, 3]);
      const gamma = new Float32Array([2.0, 0.5]);
      const result = cpuRmsNorm(input, gamma, 1, 2);

      // mean(x^2)=9, rms=3, invRms=1/3
      // output[0] = 3 * (1/3) * 2.0 = 2.0
      // output[1] = 3 * (1/3) * 0.5 = 0.5
      expect(result[0]).toBeCloseTo(2.0, 5);
      expect(result[1]).toBeCloseTo(0.5, 5);
    });

    it('handles multiple rows independently', () => {
      const input = new Float32Array([3, 3, 6, 6]);
      const gamma = new Float32Array([1, 1]);
      const result = cpuRmsNorm(input, gamma, 2, 2);

      // Row 0: mean(x^2)=9, rms=3, output=1
      expect(result[0]).toBeCloseTo(1.0, 5);
      expect(result[1]).toBeCloseTo(1.0, 5);

      // Row 1: mean(x^2)=36, rms=6, output=1
      expect(result[2]).toBeCloseTo(1.0, 5);
      expect(result[3]).toBeCloseTo(1.0, 5);
    });

    it('respects configurable epsilon', () => {
      const input = new Float32Array([0, 0]);
      const gamma = new Float32Array([1, 1]);

      // With large epsilon: mean(x^2)=0, invRms = 1/sqrt(0+1) = 1
      // output = 0 * 1 * 1 = 0
      const result = cpuRmsNorm(input, gamma, 1, 2, 1.0);
      expect(result[0]).toBeCloseTo(0, 5);
      expect(result[1]).toBeCloseTo(0, 5);
    });

    it('preserves sign of input', () => {
      const input = new Float32Array([-2, 2]);
      const gamma = new Float32Array([1, 1]);
      const result = cpuRmsNorm(input, gamma, 1, 2);

      // mean(x^2) = 4, rms = 2, invRms = 0.5
      expect(result[0]).toBeCloseTo(-1.0, 5);
      expect(result[1]).toBeCloseTo(1.0, 5);
    });

    it('handles wide rows', () => {
      const cols = 512;
      const input = new Float32Array(cols).fill(2.0);
      const gamma = new Float32Array(cols).fill(1.0);

      const result = cpuRmsNorm(input, gamma, 1, cols);

      // All same value: mean(x^2) = 4, rms = 2, invRms = 0.5
      // output = 2 * 0.5 * 1 = 1
      for (let i = 0; i < cols; i++) {
        expect(result[i]).toBeCloseTo(1.0, 5);
      }
    });

    it('handles many rows', () => {
      const rows = 16;
      const cols = 8;
      const input = new Float32Array(rows * cols);
      for (let i = 0; i < input.length; i++) {
        input[i] = (i % 5) + 1; // values 1-5
      }
      const gamma = new Float32Array(cols).fill(1);

      const result = cpuRmsNorm(input, gamma, rows, cols);

      // All values should be finite and non-NaN
      for (let i = 0; i < result.length; i++) {
        expect(Number.isFinite(result[i])).toBe(true);
      }
    });

    it('known values: [1, 2, 3] with gamma=[1,1,1]', () => {
      const input = new Float32Array([1, 2, 3]);
      const gamma = new Float32Array([1, 1, 1]);
      const result = cpuRmsNorm(input, gamma, 1, 3);

      // mean(x^2) = (1+4+9)/3 = 14/3
      // rms = sqrt(14/3) ≈ 2.16025
      // invRms ≈ 0.46291
      const meanSq = 14 / 3;
      const invRms = 1 / Math.sqrt(meanSq + 1e-5);
      expect(result[0]).toBeCloseTo(1 * invRms, 5);
      expect(result[1]).toBeCloseTo(2 * invRms, 5);
      expect(result[2]).toBeCloseTo(3 * invRms, 5);
    });
  });
});
