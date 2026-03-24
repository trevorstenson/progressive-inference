import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  generateRopeShader,
  createRopePipeline,
  computeRopeWorkgroups,
  dispatchRope,
  cpuRope,
  ROPE_WORKGROUP_SIZE,
} from '../kernels/rope.js';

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

describe('rope kernel', () => {
  beforeEach(() => {
    setupGPUBufferUsage();
  });

  describe('generateRopeShader', () => {
    it('generates fp32 shader', () => {
      const code = generateRopeShader({ useF16: false });

      expect(code).toContain('array<f32>');
      expect(code).toContain(`@workgroup_size(${ROPE_WORKGROUP_SIZE}, 1, 1)`);
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 shader', () => {
      const code = generateRopeShader({ useF16: true });

      expect(code).toContain('enable f16;');
      expect(code).toContain('array<f16>');
      expect(code).not.toContain('array<f32>');
    });

    it('has correct bind group layout with 3 bindings', () => {
      const code = generateRopeShader({ useF16: false });

      expect(code).toContain('@group(0) @binding(0) var<storage, read_write> data');
      expect(code).toContain('@group(0) @binding(1) var<storage, read> positions');
      expect(code).toContain('@group(0) @binding(2) var<uniform> params');
      expect(code).not.toContain('@binding(3)');
    });

    it('uses read_write storage for in-place operation', () => {
      const code = generateRopeShader({ useF16: false });

      expect(code).toContain('var<storage, read_write> data');
    });

    it('uses Params struct with seqLen, numHeads, headDim, baseFreq', () => {
      const code = generateRopeShader({ useF16: false });

      expect(code).toContain('struct Params');
      expect(code).toContain('seqLen: u32');
      expect(code).toContain('numHeads: u32');
      expect(code).toContain('headDim: u32');
      expect(code).toContain('baseFreq: f32');
    });

    it('uses f16 baseFreq for fp16 variant', () => {
      const code = generateRopeShader({ useF16: true });

      expect(code).toContain('baseFreq: f16');
    });

    it('reads positions as u32 array', () => {
      const code = generateRopeShader({ useF16: false });

      expect(code).toContain('var<storage, read> positions: array<u32>');
    });

    it('computes rotation using cos and sin', () => {
      const code = generateRopeShader({ useF16: false });

      expect(code).toContain('cos(theta)');
      expect(code).toContain('sin(theta)');
    });

    it('computes theta using pow with baseFreq', () => {
      const code = generateRopeShader({ useF16: false });

      expect(code).toContain('pow(params.baseFreq');
    });

    it('applies rotation to dimension pairs', () => {
      const code = generateRopeShader({ useF16: false });

      expect(code).toContain('x0 * cosTheta - x1 * sinTheta');
      expect(code).toContain('x0 * sinTheta + x1 * cosTheta');
    });

    it('uses 2D workgroup dispatch (seqIdx, headIdx)', () => {
      const code = generateRopeShader({ useF16: false });

      expect(code).toContain('let seqIdx = wid.x');
      expect(code).toContain('let headIdx = wid.y');
    });

    it('handles dimension pairs wider than workgroup size via strided loops', () => {
      const code = generateRopeShader({ useF16: false });

      expect(code).toContain('for (var i = tid; i < halfDim; i = i + WORKGROUP_SIZE)');
    });

    it('guards against out-of-range seqIdx and headIdx', () => {
      const code = generateRopeShader({ useF16: false });

      expect(code).toContain('if (seqIdx >= params.seqLen || headIdx >= params.numHeads)');
    });
  });

  describe('computeRopeWorkgroups', () => {
    it('returns seqLen x numHeads workgroups', () => {
      expect(computeRopeWorkgroups(8, 12)).toEqual({ x: 8, y: 12, z: 1 });
    });

    it('handles single position single head', () => {
      expect(computeRopeWorkgroups(1, 1)).toEqual({ x: 1, y: 1, z: 1 });
    });

    it('handles many positions and heads', () => {
      expect(computeRopeWorkgroups(512, 32)).toEqual({ x: 512, y: 32, z: 1 });
    });
  });

  describe('createRopePipeline', () => {
    it('creates shader module and compute pipeline', () => {
      const { device, mocks } = createMockDevice();
      const pipeline = createRopePipeline(device, { useF16: false });

      expect(device.createShaderModule).toHaveBeenCalledTimes(1);
      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('fn main');
      expect(shaderCall.code).toContain('array<f32>');
      expect(shaderCall.code).toContain('cosTheta');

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
      createRopePipeline(device, { useF16: true });

      const shaderCall = vi.mocked(device.createShaderModule).mock.calls[0][0];
      expect(shaderCall.code).toContain('enable f16');
      expect(shaderCall.code).toContain('array<f16>');
    });
  });

  describe('dispatchRope', () => {
    it('creates params uniform buffer with correct size and usage', () => {
      const { device, mocks } = createMockDevice();

      dispatchRope({
        device,
        pipeline: mocks.pipeline,
        data: {} as GPUBuffer,
        positions: {} as GPUBuffer,
        seqLen: 8,
        numHeads: 12,
        headDim: 64,
      });

      expect(device.createBuffer).toHaveBeenCalledWith({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        label: 'rope_params',
      });
    });

    it('writes correct params to uniform buffer', () => {
      const { device, mocks } = createMockDevice();

      dispatchRope({
        device,
        pipeline: mocks.pipeline,
        data: {} as GPUBuffer,
        positions: {} as GPUBuffer,
        seqLen: 4,
        numHeads: 8,
        headDim: 64,
        baseFreq: 10000,
      });

      const writeCall = vi.mocked(device.queue.writeBuffer).mock.calls[0];
      const data = writeCall[2] as ArrayBuffer;
      const u32 = new Uint32Array(data, 0, 3);
      const f32 = new Float32Array(data, 12, 1);
      expect(u32[0]).toBe(4); // seqLen
      expect(u32[1]).toBe(8); // numHeads
      expect(u32[2]).toBe(64); // headDim
      expect(f32[0]).toBeCloseTo(10000, 1); // baseFreq
    });

    it('uses default baseFreq of 10000', () => {
      const { device, mocks } = createMockDevice();

      dispatchRope({
        device,
        pipeline: mocks.pipeline,
        data: {} as GPUBuffer,
        positions: {} as GPUBuffer,
        seqLen: 1,
        numHeads: 1,
        headDim: 4,
      });

      const writeCall = vi.mocked(device.queue.writeBuffer).mock.calls[0];
      const data = writeCall[2] as ArrayBuffer;
      const f32 = new Float32Array(data, 12, 1);
      expect(f32[0]).toBeCloseTo(10000, 1);
    });

    it('creates bind group with 3 entries', () => {
      const { device, mocks } = createMockDevice();
      const mockData = { label: 'data' } as unknown as GPUBuffer;
      const mockPositions = { label: 'positions' } as unknown as GPUBuffer;

      dispatchRope({
        device,
        pipeline: mocks.pipeline,
        data: mockData,
        positions: mockPositions,
        seqLen: 4,
        numHeads: 8,
        headDim: 64,
      });

      expect(device.createBindGroup).toHaveBeenCalledTimes(1);
      const bgCall = vi.mocked(device.createBindGroup).mock.calls[0][0];
      expect(bgCall.entries).toHaveLength(3);
      expect(bgCall.entries[0]).toEqual({ binding: 0, resource: { buffer: mockData } });
      expect(bgCall.entries[1]).toEqual({ binding: 1, resource: { buffer: mockPositions } });
      expect(bgCall.entries[2].binding).toBe(2); // params buffer
    });

    it('dispatches seqLen x numHeads workgroups', () => {
      const { device, mocks } = createMockDevice();

      dispatchRope({
        device,
        pipeline: mocks.pipeline,
        data: {} as GPUBuffer,
        positions: {} as GPUBuffer,
        seqLen: 8,
        numHeads: 12,
        headDim: 64,
      });

      expect(mocks.computePass.dispatchWorkgroups).toHaveBeenCalledWith(8, 12, 1);
    });

    it('sets pipeline and bind group on compute pass', () => {
      const { device, mocks } = createMockDevice();

      dispatchRope({
        device,
        pipeline: mocks.pipeline,
        data: {} as GPUBuffer,
        positions: {} as GPUBuffer,
        seqLen: 1,
        numHeads: 1,
        headDim: 4,
      });

      expect(mocks.computePass.setPipeline).toHaveBeenCalledWith(mocks.pipeline);
      expect(mocks.computePass.setBindGroup).toHaveBeenCalledWith(0, mocks.bindGroup);
      expect(mocks.computePass.end).toHaveBeenCalled();
    });

    it('submits the command buffer', () => {
      const { device, mocks } = createMockDevice();

      dispatchRope({
        device,
        pipeline: mocks.pipeline,
        data: {} as GPUBuffer,
        positions: {} as GPUBuffer,
        seqLen: 1,
        numHeads: 1,
        headDim: 4,
      });

      expect(device.queue.submit).toHaveBeenCalledWith([mocks.commandBuffer]);
    });

    it('destroys the temporary params buffer after dispatch', () => {
      const { device, mocks } = createMockDevice();

      dispatchRope({
        device,
        pipeline: mocks.pipeline,
        data: {} as GPUBuffer,
        positions: {} as GPUBuffer,
        seqLen: 1,
        numHeads: 1,
        headDim: 4,
      });

      const createdBuffer = vi.mocked(device.createBuffer).mock.results[0].value;
      expect(createdBuffer.destroy).toHaveBeenCalled();
    });
  });

  describe('cpuRope', () => {
    it('position 0 leaves data unchanged', () => {
      const data = new Float32Array([1, 2, 3, 4]);
      const positions = new Uint32Array([0]);
      const result = cpuRope(data, positions, 1, 1, 4);

      for (let i = 0; i < data.length; i++) {
        expect(result[i]).toBeCloseTo(data[i], 5);
      }
    });

    it('preserves magnitude of each pair (rotation is orthogonal)', () => {
      const data = new Float32Array([3, 4, 1, 0]); // headDim=4, 2 pairs
      const positions = new Uint32Array([7]);
      const result = cpuRope(data, positions, 1, 1, 4);

      // Pair 0: magnitude should still be sqrt(9+16) = 5
      const mag0 = Math.sqrt(result[0] * result[0] + result[1] * result[1]);
      expect(mag0).toBeCloseTo(5.0, 5);

      // Pair 1: magnitude should still be sqrt(1+0) = 1
      const mag1 = Math.sqrt(result[2] * result[2] + result[3] * result[3]);
      expect(mag1).toBeCloseTo(1.0, 5);
    });

    it('rotates by correct angle for simple case (headDim=2, pos=1)', () => {
      // headDim=2, 1 pair, position=1, base=10000
      // theta = 1 / 10000^(0/2) = 1
      const data = new Float32Array([1, 0]);
      const positions = new Uint32Array([1]);
      const result = cpuRope(data, positions, 1, 1, 2);

      expect(result[0]).toBeCloseTo(Math.cos(1), 5);
      expect(result[1]).toBeCloseTo(Math.sin(1), 5);
    });

    it('different pairs rotate at different speeds', () => {
      // headDim=4, 2 pairs, position=1, base=10000
      // Pair 0: theta = 1 / 10000^(0/4) = 1
      // Pair 1: theta = 1 / 10000^(2/4) = 1 / 100 = 0.01
      const data = new Float32Array([1, 0, 1, 0]);
      const positions = new Uint32Array([1]);
      const result = cpuRope(data, positions, 1, 1, 4);

      // Pair 0: rotated by 1 radian
      expect(result[0]).toBeCloseTo(Math.cos(1), 5);
      expect(result[1]).toBeCloseTo(Math.sin(1), 5);

      // Pair 1: rotated by 0.01 radians (much less)
      expect(result[2]).toBeCloseTo(Math.cos(0.01), 5);
      expect(result[3]).toBeCloseTo(Math.sin(0.01), 5);
    });

    it('handles multiple sequence positions', () => {
      const data = new Float32Array([1, 0, 1, 0]);
      const positions = new Uint32Array([0, 1]);
      const result = cpuRope(data, positions, 2, 1, 2);

      // Position 0: no rotation
      expect(result[0]).toBeCloseTo(1, 5);
      expect(result[1]).toBeCloseTo(0, 5);

      // Position 1: rotated by theta=1
      expect(result[2]).toBeCloseTo(Math.cos(1), 5);
      expect(result[3]).toBeCloseTo(Math.sin(1), 5);
    });

    it('handles multiple heads independently', () => {
      // 1 position, 2 heads, headDim=2
      const data = new Float32Array([1, 0, 0, 1]);
      const positions = new Uint32Array([1]);
      const result = cpuRope(data, positions, 1, 2, 2);

      const cosT = Math.cos(1);
      const sinT = Math.sin(1);

      // Head 0: [1, 0] -> [cos(1), sin(1)]
      expect(result[0]).toBeCloseTo(cosT, 5);
      expect(result[1]).toBeCloseTo(sinT, 5);

      // Head 1: [0, 1] -> [-sin(1), cos(1)]
      expect(result[2]).toBeCloseTo(-sinT, 5);
      expect(result[3]).toBeCloseTo(cosT, 5);
    });

    it('supports variable positions for KV-cache compatibility', () => {
      // Positions [5, 10, 15] — non-sequential
      const data = new Float32Array([1, 0, 1, 0, 1, 0]);
      const positions = new Uint32Array([5, 10, 15]);
      const result = cpuRope(data, positions, 3, 1, 2);

      expect(result[0]).toBeCloseTo(Math.cos(5), 5);
      expect(result[1]).toBeCloseTo(Math.sin(5), 5);

      expect(result[2]).toBeCloseTo(Math.cos(10), 5);
      expect(result[3]).toBeCloseTo(Math.sin(10), 5);

      expect(result[4]).toBeCloseTo(Math.cos(15), 5);
      expect(result[5]).toBeCloseTo(Math.sin(15), 5);
    });

    it('supports configurable base frequency', () => {
      // headDim=4, position=1
      const data = new Float32Array([1, 0, 1, 0]);
      const positions = new Uint32Array([1]);

      // base=10000: pair 1 theta = 1/100 = 0.01
      const result10000 = cpuRope(data, positions, 1, 1, 4, 10000);

      // base=100: pair 1 theta = 1/10 = 0.1
      const result100 = cpuRope(data, positions, 1, 1, 4, 100);

      // Pair 0 should be the same (theta = 1 regardless of base)
      expect(result10000[0]).toBeCloseTo(result100[0], 5);
      expect(result10000[1]).toBeCloseTo(result100[1], 5);

      // Pair 1 should differ
      expect(result10000[2]).not.toBeCloseTo(result100[2], 3);
    });

    it('applying rotation twice equals rotation at double position', () => {
      const data = new Float32Array([3, 4, 1, 2]);
      const positions1 = new Uint32Array([1]);
      const positions2 = new Uint32Array([2]);

      // Apply at position 1, then again at position 1
      const once = cpuRope(data, positions1, 1, 1, 4);
      const twice = cpuRope(once, positions1, 1, 1, 4);

      // Should equal single application at position 2
      const atTwo = cpuRope(data, positions2, 1, 1, 4);

      for (let i = 0; i < data.length; i++) {
        expect(twice[i]).toBeCloseTo(atTwo[i], 4);
      }
    });

    it('does not modify the input array', () => {
      const data = new Float32Array([1, 2, 3, 4]);
      const original = new Float32Array(data);
      const positions = new Uint32Array([5]);

      cpuRope(data, positions, 1, 1, 4);

      for (let i = 0; i < data.length; i++) {
        expect(data[i]).toBe(original[i]);
      }
    });

    it('handles typical transformer dimensions', () => {
      const seqLen = 8;
      const numHeads = 4;
      const headDim = 64;
      const totalSize = seqLen * numHeads * headDim;

      const data = new Float32Array(totalSize);
      for (let i = 0; i < totalSize; i++) {
        data[i] = Math.sin(i * 0.1);
      }
      const positions = new Uint32Array(seqLen);
      for (let i = 0; i < seqLen; i++) {
        positions[i] = i;
      }

      const result = cpuRope(data, positions, seqLen, numHeads, headDim);

      // All values should be finite
      for (let i = 0; i < result.length; i++) {
        expect(Number.isFinite(result[i])).toBe(true);
      }

      // Position 0 should be unchanged
      for (let h = 0; h < numHeads; h++) {
        const offset = h * headDim;
        for (let d = 0; d < headDim; d++) {
          expect(result[offset + d]).toBeCloseTo(data[offset + d], 5);
        }
      }
    });

    it('known values: headDim=4, position=2, base=10000', () => {
      // Pair 0: theta = 2 / 10000^(0/4) = 2
      // Pair 1: theta = 2 / 10000^(2/4) = 2 / 100 = 0.02
      const data = new Float32Array([1, 1, 1, 1]);
      const positions = new Uint32Array([2]);
      const result = cpuRope(data, positions, 1, 1, 4);

      const theta0 = 2;
      const theta1 = 2 / 100;

      expect(result[0]).toBeCloseTo(Math.cos(theta0) - Math.sin(theta0), 5);
      expect(result[1]).toBeCloseTo(Math.sin(theta0) + Math.cos(theta0), 5);
      expect(result[2]).toBeCloseTo(Math.cos(theta1) - Math.sin(theta1), 5);
      expect(result[3]).toBeCloseTo(Math.sin(theta1) + Math.cos(theta1), 5);
    });

    it('handles headDim=2 (single pair) across multiple positions', () => {
      const seqLen = 5;
      const data = new Float32Array(seqLen * 2);
      for (let i = 0; i < seqLen; i++) {
        data[2 * i] = 1;
        data[2 * i + 1] = 0;
      }
      const positions = new Uint32Array([0, 1, 2, 3, 4]);
      const result = cpuRope(data, positions, seqLen, 1, 2);

      for (let i = 0; i < seqLen; i++) {
        const theta = i; // pos / base^0 = pos
        expect(result[2 * i]).toBeCloseTo(Math.cos(theta), 5);
        expect(result[2 * i + 1]).toBeCloseTo(Math.sin(theta), 5);
      }
    });

    it('rotation of orthogonal vectors produces orthogonal vectors', () => {
      // Two orthogonal vectors as separate heads
      // [1, 0] and [0, 1] remain orthogonal after same rotation
      const data = new Float32Array([1, 0, 0, 1]);
      const positions = new Uint32Array([3]);
      const result = cpuRope(data, positions, 1, 2, 2);

      // Dot product should be 0
      const dot = result[0] * result[2] + result[1] * result[3];
      expect(dot).toBeCloseTo(0, 5);
    });
  });
});
