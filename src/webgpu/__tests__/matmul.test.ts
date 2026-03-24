import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  generateMatmulShader,
  createMatmulPipeline,
  computeMatmulWorkgroups,
  dispatchMatmul,
  cpuMatmul,
  MATMUL_TILE_SIZE,
} from '../kernels/matmul.js';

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

describe('matmul kernel', () => {
  beforeEach(() => {
    setupGPUBufferUsage();
  });

  describe('generateMatmulShader', () => {
    it('generates fp32 shader without bias', () => {
      const code = generateMatmulShader({ withBias: false, useF16: false });

      expect(code).toContain('array<f32>');
      expect(code).toContain('var sum: f32 = f32(0.0)');
      expect(code).toContain(`@workgroup_size(${MATMUL_TILE_SIZE}, ${MATMUL_TILE_SIZE}, 1)`);
      expect(code).toContain('workgroupBarrier()');
      expect(code).toContain('var<workgroup> tileA');
      expect(code).toContain('var<workgroup> tileB');
      expect(code).not.toContain('enable f16');
      expect(code).not.toContain('bias');
    });

    it('generates fp32 shader with bias', () => {
      const code = generateMatmulShader({ withBias: true, useF16: false });

      expect(code).toContain('array<f32>');
      expect(code).toContain('@group(0) @binding(4) var<storage, read> bias: array<f32>');
      expect(code).toContain('sum + bias[col]');
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 shader without bias', () => {
      const code = generateMatmulShader({ withBias: false, useF16: true });

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
      expect(code).toContain('var sum: f16 = f16(0.0)');
      expect(code).not.toContain('array<f32>');
      expect(code).not.toContain('bias');
    });

    it('generates fp16 shader with bias', () => {
      const code = generateMatmulShader({ withBias: true, useF16: true });

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
      expect(code).toContain('@group(0) @binding(4) var<storage, read> bias: array<f16>');
      expect(code).toContain('sum + bias[col]');
    });

    it('has correct bind group layout with 4 bindings (no bias)', () => {
      const code = generateMatmulShader({ withBias: false, useF16: false });

      expect(code).toContain('@group(0) @binding(0) var<storage, read> A');
      expect(code).toContain('@group(0) @binding(1) var<storage, read> B');
      expect(code).toContain('@group(0) @binding(2) var<storage, read_write> C');
      expect(code).toContain('@group(0) @binding(3) var<uniform> dims');
      expect(code).not.toContain('@binding(4)');
    });

    it('has 5 bindings when bias is included', () => {
      const code = generateMatmulShader({ withBias: true, useF16: false });

      expect(code).toContain('@group(0) @binding(4) var<storage, read> bias');
    });

    it('uses tiled shared memory of correct size', () => {
      const code = generateMatmulShader({ withBias: false, useF16: false });
      const tileElements = MATMUL_TILE_SIZE * MATMUL_TILE_SIZE;

      expect(code).toContain(`array<f32, ${tileElements}>`);
      expect(code).toContain(`const TILE_SIZE: u32 = ${MATMUL_TILE_SIZE}u`);
    });

    it('handles boundary conditions with dimension checks', () => {
      const code = generateMatmulShader({ withBias: false, useF16: false });

      // Bounds checks for tile loading
      expect(code).toContain('if (row < dims.M && aCol < dims.K)');
      expect(code).toContain('if (bRow < dims.K && col < dims.N)');
      // Bounds check for output write
      expect(code).toContain('if (row < dims.M && col < dims.N)');
    });
  });

  describe('computeMatmulWorkgroups', () => {
    it('computes exact tile-aligned workgroups', () => {
      const wg = computeMatmulWorkgroups(16, 16);
      expect(wg).toEqual({ x: 1, y: 1, z: 1 });
    });

    it('rounds up for non-aligned dimensions', () => {
      const wg = computeMatmulWorkgroups(17, 33);
      expect(wg).toEqual({ x: 3, y: 2, z: 1 }); // ceil(33/16)=3, ceil(17/16)=2
    });

    it('handles single row', () => {
      const wg = computeMatmulWorkgroups(1, 64);
      expect(wg).toEqual({ x: 4, y: 1, z: 1 });
    });

    it('handles single column', () => {
      const wg = computeMatmulWorkgroups(64, 1);
      expect(wg).toEqual({ x: 1, y: 4, z: 1 });
    });

    it('handles large matrices', () => {
      const wg = computeMatmulWorkgroups(1024, 2048);
      expect(wg).toEqual({ x: 128, y: 64, z: 1 });
    });

    it('accepts custom tile size', () => {
      const wg = computeMatmulWorkgroups(10, 10, 8);
      expect(wg).toEqual({ x: 2, y: 2, z: 1 }); // ceil(10/8)=2
    });
  });

  describe('createMatmulPipeline', () => {
    it('creates shader module and compute pipeline', () => {
      const { device, mocks } = createMockDevice();
      const pipeline = createMatmulPipeline(device, { withBias: false, useF16: false });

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
      createMatmulPipeline(device, { withBias: false, useF16: true });

      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('enable f16');
      expect(shaderCall.code).toContain('array<f16>');
    });
  });

  describe('dispatchMatmul', () => {
    it('creates dims uniform buffer with correct size and usage', () => {
      const { device, mocks } = createMockDevice();
      const mockBufferA = { label: 'A' } as unknown as GPUBuffer;
      const mockBufferB = { label: 'B' } as unknown as GPUBuffer;
      const mockBufferC = { label: 'C' } as unknown as GPUBuffer;

      dispatchMatmul({
        device,
        pipeline: mocks.pipeline,
        A: mockBufferA,
        B: mockBufferB,
        C: mockBufferC,
        M: 32,
        K: 64,
        N: 48,
      });

      expect(device.createBuffer).toHaveBeenCalledWith({
        size: 12,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        label: 'matmul_dims',
      });
    });

    it('writes correct dimension values to uniform buffer', () => {
      const { device, mocks } = createMockDevice();
      const mockBufferA = {} as GPUBuffer;
      const mockBufferB = {} as GPUBuffer;
      const mockBufferC = {} as GPUBuffer;

      dispatchMatmul({
        device,
        pipeline: mocks.pipeline,
        A: mockBufferA,
        B: mockBufferB,
        C: mockBufferC,
        M: 32,
        K: 64,
        N: 48,
      });

      const writeCall = vi.mocked(device.queue.writeBuffer).mock.calls[0];
      const dimsData = writeCall[2] as Uint32Array;
      expect(dimsData[0]).toBe(32); // M
      expect(dimsData[1]).toBe(64); // K
      expect(dimsData[2]).toBe(48); // N
    });

    it('creates bind group with 4 entries (no bias)', () => {
      const { device, mocks } = createMockDevice();
      const mockBufferA = { label: 'A' } as unknown as GPUBuffer;
      const mockBufferB = { label: 'B' } as unknown as GPUBuffer;
      const mockBufferC = { label: 'C' } as unknown as GPUBuffer;

      dispatchMatmul({
        device,
        pipeline: mocks.pipeline,
        A: mockBufferA,
        B: mockBufferB,
        C: mockBufferC,
        M: 16,
        K: 16,
        N: 16,
      });

      expect(device.createBindGroup).toHaveBeenCalledTimes(1);
      const bgCall = vi.mocked(device.createBindGroup).mock.calls[0][0];
      expect(bgCall.entries).toHaveLength(4);
      expect(bgCall.entries[0]).toEqual({ binding: 0, resource: { buffer: mockBufferA } });
      expect(bgCall.entries[1]).toEqual({ binding: 1, resource: { buffer: mockBufferB } });
      expect(bgCall.entries[2]).toEqual({ binding: 2, resource: { buffer: mockBufferC } });
      expect(bgCall.entries[3].binding).toBe(3); // dims buffer
    });

    it('creates bind group with 5 entries when bias is provided', () => {
      const { device, mocks } = createMockDevice();
      const mockBufferA = {} as GPUBuffer;
      const mockBufferB = {} as GPUBuffer;
      const mockBufferC = {} as GPUBuffer;
      const mockBias = { label: 'bias' } as unknown as GPUBuffer;

      dispatchMatmul({
        device,
        pipeline: mocks.pipeline,
        A: mockBufferA,
        B: mockBufferB,
        C: mockBufferC,
        M: 16,
        K: 16,
        N: 16,
        bias: mockBias,
      });

      const bgCall = vi.mocked(device.createBindGroup).mock.calls[0][0];
      expect(bgCall.entries).toHaveLength(5);
      expect(bgCall.entries[4]).toEqual({ binding: 4, resource: { buffer: mockBias } });
    });

    it('dispatches correct workgroup counts', () => {
      const { device, mocks } = createMockDevice();

      dispatchMatmul({
        device,
        pipeline: mocks.pipeline,
        A: {} as GPUBuffer,
        B: {} as GPUBuffer,
        C: {} as GPUBuffer,
        M: 32,
        K: 64,
        N: 48,
      });

      // ceil(48/16)=3 for x (columns), ceil(32/16)=2 for y (rows)
      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(3, 2, 1);
    });

    it('dispatches correct workgroup counts for non-aligned dimensions', () => {
      const { device, mocks } = createMockDevice();

      dispatchMatmul({
        device,
        pipeline: mocks.pipeline,
        A: {} as GPUBuffer,
        B: {} as GPUBuffer,
        C: {} as GPUBuffer,
        M: 17,
        K: 33,
        N: 5,
      });

      // ceil(5/16)=1 for x, ceil(17/16)=2 for y
      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(1, 2, 1);
    });

    it('sets pipeline and bind group on compute pass', () => {
      const { device, mocks } = createMockDevice();

      dispatchMatmul({
        device,
        pipeline: mocks.pipeline,
        A: {} as GPUBuffer,
        B: {} as GPUBuffer,
        C: {} as GPUBuffer,
        M: 16,
        K: 16,
        N: 16,
      });

      expect(mocks.computePass.setPipeline).toHaveBeenCalledWith(mocks.pipeline);
      expect(mocks.computePass.setBindGroup).toHaveBeenCalledWith(0, mocks.bindGroup);
      expect(mocks.computePass.end).toHaveBeenCalled();
    });

    it('submits the command buffer', () => {
      const { device, mocks } = createMockDevice();

      dispatchMatmul({
        device,
        pipeline: mocks.pipeline,
        A: {} as GPUBuffer,
        B: {} as GPUBuffer,
        C: {} as GPUBuffer,
        M: 16,
        K: 16,
        N: 16,
      });

      expect(device.queue.submit).toHaveBeenCalledWith([mocks.commandBuffer]);
    });

    it('destroys the temporary dims buffer after dispatch', () => {
      const { device, mocks } = createMockDevice();

      dispatchMatmul({
        device,
        pipeline: mocks.pipeline,
        A: {} as GPUBuffer,
        B: {} as GPUBuffer,
        C: {} as GPUBuffer,
        M: 16,
        K: 16,
        N: 16,
      });

      // The dims buffer is created by createBuffer and should be destroyed
      const createdBuffer = vi.mocked(device.createBuffer).mock.results[0].value;
      expect(createdBuffer.destroy).toHaveBeenCalled();
    });
  });

  describe('cpuMatmul', () => {
    it('multiplies 2x2 identity matrix', () => {
      const A = new Float32Array([1, 0, 0, 1]);
      const B = new Float32Array([5, 6, 7, 8]);
      const C = cpuMatmul(A, B, 2, 2, 2);

      expect(Array.from(C)).toEqual([5, 6, 7, 8]);
    });

    it('multiplies 2x2 matrices correctly', () => {
      // [[1,2],[3,4]] x [[5,6],[7,8]] = [[19,22],[43,50]]
      const A = new Float32Array([1, 2, 3, 4]);
      const B = new Float32Array([5, 6, 7, 8]);
      const C = cpuMatmul(A, B, 2, 2, 2);

      expect(Array.from(C)).toEqual([19, 22, 43, 50]);
    });

    it('handles non-square matrices (2x3 × 3x4)', () => {
      // A = [[1,2,3],[4,5,6]]
      // B = [[7,8,9,10],[11,12,13,14],[15,16,17,18]]
      // C = [[74,80,86,92],[173,188,203,218]]
      const A = new Float32Array([1, 2, 3, 4, 5, 6]);
      const B = new Float32Array([7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]);
      const C = cpuMatmul(A, B, 2, 3, 4);

      expect(Array.from(C)).toEqual([74, 80, 86, 92, 173, 188, 203, 218]);
    });

    it('handles single element (1x1 × 1x1)', () => {
      const A = new Float32Array([3]);
      const B = new Float32Array([7]);
      const C = cpuMatmul(A, B, 1, 1, 1);

      expect(Array.from(C)).toEqual([21]);
    });

    it('handles row vector × column vector (1xK × Kx1)', () => {
      // [1,2,3] × [[4],[5],[6]] = [32]
      const A = new Float32Array([1, 2, 3]);
      const B = new Float32Array([4, 5, 6]);
      const C = cpuMatmul(A, B, 1, 3, 1);

      expect(Array.from(C)).toEqual([32]);
    });

    it('handles column vector × row vector (Mx1 × 1xN) — outer product', () => {
      // [[2],[3]] × [[4,5]] = [[8,10],[12,15]]
      const A = new Float32Array([2, 3]);
      const B = new Float32Array([4, 5]);
      const C = cpuMatmul(A, B, 2, 1, 2);

      expect(Array.from(C)).toEqual([8, 10, 12, 15]);
    });

    it('adds bias correctly', () => {
      // [[1,2],[3,4]] x [[1,0],[0,1]] + [10,20] = [[11,22],[13,24]]
      const A = new Float32Array([1, 2, 3, 4]);
      const B = new Float32Array([1, 0, 0, 1]);
      const bias = new Float32Array([10, 20]);
      const C = cpuMatmul(A, B, 2, 2, 2, bias);

      expect(Array.from(C)).toEqual([11, 22, 13, 24]);
    });

    it('adds bias to non-square result', () => {
      // [[1,0,0],[0,1,0]] x [[1],[2],[3]] + [100] = [[101],[102]]
      const A = new Float32Array([1, 0, 0, 0, 1, 0]);
      const B = new Float32Array([1, 2, 3]);
      const bias = new Float32Array([100]);
      const C = cpuMatmul(A, B, 2, 3, 1, bias);

      expect(Array.from(C)).toEqual([101, 102]);
    });

    it('handles larger matrix (4x8 × 8x3)', () => {
      const M = 4, K = 8, N = 3;
      const A = new Float32Array(M * K);
      const B = new Float32Array(K * N);

      // Fill with known values
      for (let i = 0; i < M * K; i++) A[i] = i + 1;
      for (let i = 0; i < K * N; i++) B[i] = (i + 1) * 0.1;

      const C = cpuMatmul(A, B, M, K, N);

      // Verify manually computed first element: sum(A[0,k]*B[k,0], k=0..7)
      // = 1*0.1 + 2*0.4 + 3*0.7 + 4*1.0 + 5*1.3 + 6*1.6 + 7*1.9 + 8*2.2
      // = 0.1 + 0.8 + 2.1 + 4.0 + 6.5 + 9.6 + 13.3 + 17.6 = 54.0
      expect(C[0]).toBeCloseTo(54.0, 4);
      expect(C.length).toBe(M * N);
    });

    it('produces zero matrix when multiplying by zeros', () => {
      const A = new Float32Array([1, 2, 3, 4]);
      const B = new Float32Array([0, 0, 0, 0]);
      const C = cpuMatmul(A, B, 2, 2, 2);

      expect(Array.from(C)).toEqual([0, 0, 0, 0]);
    });
  });
});
