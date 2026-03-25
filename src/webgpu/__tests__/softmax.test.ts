import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  generateSoftmaxShader,
  createSoftmaxPipeline,
  computeSoftmaxWorkgroups,
  dispatchSoftmax,
  cpuSoftmax,
  SOFTMAX_WORKGROUP_SIZE,
} from '../kernels/softmax.js';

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

describe('softmax kernel', () => {
  beforeEach(() => {
    setupGPUBufferUsage();
  });

  describe('generateSoftmaxShader', () => {
    it('generates fp32 shader', () => {
      const code = generateSoftmaxShader({ useF16: false });

      expect(code).toContain('array<f32>');
      expect(code).toContain('var localMax: f32');
      expect(code).toContain('var localSum: f32 = f32(0.0)');
      expect(code).toContain(`@workgroup_size(${SOFTMAX_WORKGROUP_SIZE}, 1, 1)`);
      expect(code).toContain('workgroupBarrier()');
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 shader', () => {
      const code = generateSoftmaxShader({ useF16: true });

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
      expect(code).toContain('var localMax: f16');
      expect(code).toContain('var localSum: f16 = f16(0.0)');
      expect(code).not.toContain('array<f32>');
    });

    it('has correct bind group layout with 3 bindings', () => {
      const code = generateSoftmaxShader({ useF16: false });

      expect(code).toContain('@group(0) @binding(0) var<storage, read> input');
      expect(code).toContain('@group(0) @binding(1) var<storage, read_write> output');
      expect(code).toContain('@group(0) @binding(2) var<uniform> dims');
      expect(code).not.toContain('@binding(3)');
    });

    it('uses Dimensions struct with rows and cols', () => {
      const code = generateSoftmaxShader({ useF16: false });

      expect(code).toContain('struct Dimensions');
      expect(code).toContain('rows: u32');
      expect(code).toContain('cols: u32');
    });

    it('uses shared memory for parallel reduction', () => {
      const code = generateSoftmaxShader({ useF16: false });

      expect(code).toContain(`var<workgroup> wg_scratch: array<f32, ${SOFTMAX_WORKGROUP_SIZE}>`);
    });

    it('uses shared memory with f16 type for fp16 variant', () => {
      const code = generateSoftmaxShader({ useF16: true });

      expect(code).toContain(`var<workgroup> wg_scratch: array<f16, ${SOFTMAX_WORKGROUP_SIZE}>`);
    });

    it('implements two-pass algorithm (max then exp/normalize)', () => {
      const code = generateSoftmaxShader({ useF16: false });

      // Pass 1: find max
      expect(code).toContain('localMax = max(localMax, input[rowOffset + i])');
      // Pass 2: exp and normalize
      expect(code).toContain('exp(input[rowOffset + i] - rowMax)');
      expect(code).toContain('output[rowOffset + i] / rowSum');
    });

    it('uses correct minimum value for f32 initialization', () => {
      const code = generateSoftmaxShader({ useF16: false });
      expect(code).toContain('f32(-3.402823e+38)');
    });

    it('uses correct minimum value for f16 initialization', () => {
      const code = generateSoftmaxShader({ useF16: true });
      expect(code).toContain('f16(-65504.0)');
    });

    it('handles rows wider than workgroup size via strided loops', () => {
      const code = generateSoftmaxShader({ useF16: false });

      // Strided loop pattern: i starts at tid, increments by WORKGROUP_SIZE
      expect(code).toContain('for (var i = tid; i < dims.cols; i = i + WORKGROUP_SIZE)');
    });

    it('guards against out-of-range rows', () => {
      const code = generateSoftmaxShader({ useF16: false });

      expect(code).toContain('if (row >= dims.rows)');
    });
  });

  describe('computeSoftmaxWorkgroups', () => {
    it('returns one workgroup per row', () => {
      expect(computeSoftmaxWorkgroups(4)).toEqual({ x: 4, y: 1, z: 1 });
    });

    it('handles single row', () => {
      expect(computeSoftmaxWorkgroups(1)).toEqual({ x: 1, y: 1, z: 1 });
    });

    it('handles many rows', () => {
      expect(computeSoftmaxWorkgroups(1024)).toEqual({ x: 1024, y: 1, z: 1 });
    });
  });

  describe('createSoftmaxPipeline', () => {
    it('creates shader module and compute pipeline', () => {
      const { device, mocks } = createMockDevice();
      const pipeline = createSoftmaxPipeline(device, { useF16: false });

      expect(device.createShaderModule).toHaveBeenCalledTimes(1);
      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('fn main');
      expect(shaderCall.code).toContain('array<f32>');

      expect(device.createComputePipeline).toHaveBeenCalledWith({
        layout: 'auto',
        compute: {
          module: mocks.shaderModule,
          entryPoint: 'main',
        },
      });

      expect(pipeline).toBe(mocks.pipeline);
    });

    it('uses f16 shader when requested', () => {
      const { device } = createMockDevice();
      createSoftmaxPipeline(device, { useF16: true });

      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('enable f16');
      expect(shaderCall.code).toContain('array<f16>');
    });
  });

  describe('dispatchSoftmax', () => {
    it('creates dims uniform buffer with correct size and usage', () => {
      const { device, mocks } = createMockDevice();

      dispatchSoftmax({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        rows: 4,
        cols: 128,
      });

      expect(device.createBuffer).toHaveBeenCalledWith({
        size: 8,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        label: 'softmax_dims',
      });
    });

    it('writes correct dimension values to uniform buffer', () => {
      const { device, mocks } = createMockDevice();

      dispatchSoftmax({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        rows: 8,
        cols: 512,
      });

      const writeCall = vi.mocked(device.queue.writeBuffer).mock.calls[0];
      const dimsData = writeCall[2] as Uint32Array;
      expect(dimsData[0]).toBe(8); // rows
      expect(dimsData[1]).toBe(512); // cols
    });

    it('creates bind group with 3 entries', () => {
      const { device, mocks } = createMockDevice();
      const mockInput = { label: 'input' } as unknown as GPUBuffer;
      const mockOutput = { label: 'output' } as unknown as GPUBuffer;

      dispatchSoftmax({
        device,
        pipeline: mocks.pipeline,
        input: mockInput,
        output: mockOutput,
        rows: 4,
        cols: 64,
      });

      expect(device.createBindGroup).toHaveBeenCalledTimes(1);
      const bgCall = vi.mocked(device.createBindGroup).mock.calls[0][0];
      expect(bgCall.entries).toHaveLength(3);
      expect(bgCall.entries[0]).toEqual({ binding: 0, resource: { buffer: mockInput } });
      expect(bgCall.entries[1]).toEqual({ binding: 1, resource: { buffer: mockOutput } });
      expect(bgCall.entries[2].binding).toBe(2); // dims buffer
    });

    it('dispatches one workgroup per row', () => {
      const { device, mocks } = createMockDevice();

      dispatchSoftmax({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        rows: 6,
        cols: 128,
      });

      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(6, 1, 1);
    });

    it('sets pipeline and bind group on compute pass', () => {
      const { device, mocks } = createMockDevice();

      dispatchSoftmax({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        rows: 2,
        cols: 32,
      });

      expect(mocks.computePass.setPipeline).toHaveBeenCalledWith(mocks.pipeline);
      expect(mocks.computePass.setBindGroup).toHaveBeenCalledWith(0, mocks.bindGroup);
      expect(mocks.computePass.end).toHaveBeenCalled();
    });

    it('submits the command buffer', () => {
      const { device, mocks } = createMockDevice();

      dispatchSoftmax({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        rows: 2,
        cols: 32,
      });

      expect(device.queue.submit).toHaveBeenCalledWith([mocks.commandBuffer]);
    });

    it('destroys the temporary dims buffer after dispatch', () => {
      const { device, mocks } = createMockDevice();

      dispatchSoftmax({
        device,
        pipeline: mocks.pipeline,
        input: {} as GPUBuffer,
        output: {} as GPUBuffer,
        rows: 2,
        cols: 32,
      });

      const createdBuffer = vi.mocked(device.createBuffer).mock.results[0].value;
      expect(createdBuffer.destroy).toHaveBeenCalled();
    });
  });

  describe('cpuSoftmax', () => {
    it('softmax of single element is 1.0', () => {
      const input = new Float32Array([5.0]);
      const result = cpuSoftmax(input, 1, 1);
      expect(result[0]).toBeCloseTo(1.0, 6);
    });

    it('softmax of equal values gives uniform distribution', () => {
      const input = new Float32Array([1, 1, 1, 1]);
      const result = cpuSoftmax(input, 1, 4);

      for (let i = 0; i < 4; i++) {
        expect(result[i]).toBeCloseTo(0.25, 6);
      }
    });

    it('softmax of [0, 0] gives [0.5, 0.5]', () => {
      const input = new Float32Array([0, 0]);
      const result = cpuSoftmax(input, 1, 2);

      expect(result[0]).toBeCloseTo(0.5, 6);
      expect(result[1]).toBeCloseTo(0.5, 6);
    });

    it('softmax row sums to 1.0', () => {
      const input = new Float32Array([1.0, 2.0, 3.0, 4.0]);
      const result = cpuSoftmax(input, 1, 4);

      const sum = result.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 6);
    });

    it('softmax of [1, 2, 3] matches known values', () => {
      // Known softmax values for [1, 2, 3]:
      // exp(1-3)=exp(-2), exp(2-3)=exp(-1), exp(3-3)=exp(0)=1
      // sum = exp(-2) + exp(-1) + 1
      const input = new Float32Array([1, 2, 3]);
      const result = cpuSoftmax(input, 1, 3);

      const e0 = Math.exp(-2);
      const e1 = Math.exp(-1);
      const e2 = 1;
      const total = e0 + e1 + e2;

      expect(result[0]).toBeCloseTo(e0 / total, 6);
      expect(result[1]).toBeCloseTo(e1 / total, 6);
      expect(result[2]).toBeCloseTo(e2 / total, 6);
    });

    it('largest input gets highest probability', () => {
      const input = new Float32Array([1, 5, 2]);
      const result = cpuSoftmax(input, 1, 3);

      expect(result[1]).toBeGreaterThan(result[0]);
      expect(result[1]).toBeGreaterThan(result[2]);
    });

    it('is numerically stable with large values', () => {
      const input = new Float32Array([1000, 1001, 1002]);
      const result = cpuSoftmax(input, 1, 3);

      const sum = result.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 6);
      // Should be same as softmax([0, 1, 2]) due to max subtraction
      expect(result[2]).toBeGreaterThan(result[1]);
      expect(result[1]).toBeGreaterThan(result[0]);
    });

    it('is numerically stable with very negative values', () => {
      const input = new Float32Array([-1000, -999, -998]);
      const result = cpuSoftmax(input, 1, 3);

      const sum = result.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 6);
    });

    it('handles multiple rows independently', () => {
      // Row 0: [1, 2], Row 1: [3, 1]
      const input = new Float32Array([1, 2, 3, 1]);
      const result = cpuSoftmax(input, 2, 2);

      // Row 0 sums to 1
      const row0Sum = result[0] + result[1];
      expect(row0Sum).toBeCloseTo(1.0, 6);

      // Row 1 sums to 1
      const row1Sum = result[2] + result[3];
      expect(row1Sum).toBeCloseTo(1.0, 6);

      // Row 0: second element larger
      expect(result[1]).toBeGreaterThan(result[0]);
      // Row 1: first element larger
      expect(result[2]).toBeGreaterThan(result[3]);
    });

    it('handles many rows', () => {
      const rows = 10;
      const cols = 5;
      const input = new Float32Array(rows * cols);
      for (let i = 0; i < input.length; i++) {
        input[i] = Math.sin(i); // deterministic test values
      }

      const result = cpuSoftmax(input, rows, cols);

      for (let r = 0; r < rows; r++) {
        let rowSum = 0;
        for (let c = 0; c < cols; c++) {
          const val = result[r * cols + c];
          expect(val).toBeGreaterThanOrEqual(0);
          expect(val).toBeLessThanOrEqual(1);
          rowSum += val;
        }
        expect(rowSum).toBeCloseTo(1.0, 6);
      }
    });

    it('handles wide rows (cols > 256)', () => {
      const cols = 512;
      const input = new Float32Array(cols);
      for (let i = 0; i < cols; i++) {
        input[i] = i * 0.01;
      }

      const result = cpuSoftmax(input, 1, cols);

      const sum = result.reduce((a, b) => a + b, 0);
      expect(sum).toBeCloseTo(1.0, 5);
      // Last element should have highest probability
      expect(result[cols - 1]).toBeGreaterThan(result[0]);
    });

    it('output probabilities are all non-negative', () => {
      const input = new Float32Array([-5, -3, -1, 0, 2]);
      const result = cpuSoftmax(input, 1, 5);

      for (let i = 0; i < result.length; i++) {
        expect(result[i]).toBeGreaterThanOrEqual(0);
      }
    });

    it('one dominant value gets probability close to 1', () => {
      const input = new Float32Array([0, 0, 100, 0]);
      const result = cpuSoftmax(input, 1, 4);

      expect(result[2]).toBeCloseTo(1.0, 6);
      expect(result[0]).toBeCloseTo(0.0, 6);
    });
  });
});
