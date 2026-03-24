import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GPUBufferManager } from '../buffer-manager.js';
import type { LayerPlan } from '../../types.js';

// Mock GPUBufferUsage constants (not available in Node.js test env)
function setupGPUBufferUsage() {
  (globalThis as Record<string, unknown>).GPUBufferUsage = {
    STORAGE: 0x0080,
    COPY_DST: 0x0008,
  };
}

function createMockBuffer(descriptor: { label?: string; size: number; usage: number }) {
  return {
    label: descriptor.label ?? '',
    size: descriptor.size,
    usage: descriptor.usage,
    destroy: vi.fn(),
    mapState: 'unmapped' as const,
    getMappedRange: vi.fn(),
    mapAsync: vi.fn(),
    unmap: vi.fn(),
  };
}

function createMockDevice() {
  const mockDevice = {
    createBuffer: vi.fn((descriptor: { label?: string; size: number; usage: number }) => {
      return createMockBuffer(descriptor);
    }),
    queue: {
      writeBuffer: vi.fn(),
      submit: vi.fn(),
      onSubmittedWorkDone: vi.fn(),
    },
    limits: {},
    features: new Set(),
  };
  return mockDevice as unknown as GPUDevice;
}

describe('GPUBufferManager', () => {
  let device: GPUDevice;
  let manager: GPUBufferManager;

  beforeEach(() => {
    setupGPUBufferUsage();
    device = createMockDevice();
    manager = new GPUBufferManager(device);
  });

  describe('uploadTensor', () => {
    it('creates a GPU buffer with STORAGE | COPY_DST usage', () => {
      const data = new Float32Array([1, 2, 3, 4]);
      manager.uploadTensor('weight', data, 'F32', [2, 2]);

      expect(device.createBuffer).toHaveBeenCalledWith({
        size: 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        label: 'weight',
      });
    });

    it('writes data to the buffer via device.queue', () => {
      const data = new Float32Array([1, 2, 3, 4]);
      manager.uploadTensor('weight', data, 'F32', [2, 2]);

      expect(device.queue.writeBuffer).toHaveBeenCalledWith(
        expect.anything(),
        0,
        data.buffer,
        data.byteOffset,
        data.byteLength,
      );
    });

    it('accepts ArrayBuffer input', () => {
      const data = new ArrayBuffer(16);
      manager.uploadTensor('weight', data, 'F32', [2, 2]);

      expect(device.createBuffer).toHaveBeenCalledTimes(1);
    });

    it('aligns buffer size to 4 bytes', () => {
      const data = new Uint8Array([1, 2, 3]);
      manager.uploadTensor('small', data, 'U8', [3]);

      expect(device.createBuffer).toHaveBeenCalledWith(
        expect.objectContaining({ size: 4 }),
      );
    });

    it('returns the created GPUBuffer', () => {
      const data = new Float32Array([1, 2, 3, 4]);
      const buffer = manager.uploadTensor('weight', data, 'F32', [2, 2]);

      expect(buffer).toBeDefined();
      expect(buffer.size).toBe(16);
    });

    it('replaces existing buffer if tensor re-uploaded', () => {
      const data1 = new Float32Array([1, 2, 3, 4]);
      const buffer1 = manager.uploadTensor('weight', data1, 'F32', [2, 2]);

      const data2 = new Float32Array([5, 6, 7, 8, 9, 10]);
      manager.uploadTensor('weight', data2, 'F32', [3, 2]);

      expect(buffer1.destroy).toHaveBeenCalled();
      expect(device.createBuffer).toHaveBeenCalledTimes(2);
    });
  });

  describe('getBuffer', () => {
    it('returns the uploaded buffer', () => {
      const data = new Float32Array([1, 2, 3, 4]);
      const uploaded = manager.uploadTensor('weight', data, 'F32', [2, 2]);

      expect(manager.getBuffer('weight')).toBe(uploaded);
    });

    it('throws for unknown tensor name', () => {
      expect(() => manager.getBuffer('nonexistent')).toThrow(
        'Tensor buffer not found: nonexistent',
      );
    });
  });

  describe('isLayerReady', () => {
    const layerPlan: LayerPlan = {
      'model.layers.0': [
        'model.layers.0.self_attn.q_proj.weight',
        'model.layers.0.self_attn.k_proj.weight',
        'model.layers.0.self_attn.v_proj.weight',
      ],
      'model.layers.1': ['model.layers.1.self_attn.q_proj.weight'],
    };

    it('returns false when no tensors uploaded for the layer', () => {
      manager.setLayerPlan(layerPlan);
      expect(manager.isLayerReady('model.layers.0')).toBe(false);
    });

    it('returns false when only some tensors uploaded', () => {
      manager.setLayerPlan(layerPlan);
      manager.uploadTensor(
        'model.layers.0.self_attn.q_proj.weight',
        new Float32Array([1]),
        'F32',
        [1],
      );
      manager.uploadTensor(
        'model.layers.0.self_attn.k_proj.weight',
        new Float32Array([1]),
        'F32',
        [1],
      );

      expect(manager.isLayerReady('model.layers.0')).toBe(false);
    });

    it('returns true when all tensors for a layer are uploaded', () => {
      manager.setLayerPlan(layerPlan);
      manager.uploadTensor(
        'model.layers.0.self_attn.q_proj.weight',
        new Float32Array([1]),
        'F32',
        [1],
      );
      manager.uploadTensor(
        'model.layers.0.self_attn.k_proj.weight',
        new Float32Array([1]),
        'F32',
        [1],
      );
      manager.uploadTensor(
        'model.layers.0.self_attn.v_proj.weight',
        new Float32Array([1]),
        'F32',
        [1],
      );

      expect(manager.isLayerReady('model.layers.0')).toBe(true);
    });

    it('returns false for unknown layer name', () => {
      manager.setLayerPlan(layerPlan);
      expect(manager.isLayerReady('nonexistent')).toBe(false);
    });

    it('throws when no layer plan is set', () => {
      expect(() => manager.isLayerReady('model.layers.0')).toThrow(
        'No layer plan set',
      );
    });

    it('accepts layer plan via constructor', () => {
      const mgr = new GPUBufferManager(device, layerPlan);
      mgr.uploadTensor(
        'model.layers.1.self_attn.q_proj.weight',
        new Float32Array([1]),
        'F32',
        [1],
      );

      expect(mgr.isLayerReady('model.layers.1')).toBe(true);
    });
  });

  describe('memory tracking', () => {
    it('starts at zero', () => {
      expect(manager.totalBytesAllocated).toBe(0);
    });

    it('tracks bytes for uploaded tensors', () => {
      manager.uploadTensor('a', new Float32Array([1, 2, 3, 4]), 'F32', [4]);
      expect(manager.totalBytesAllocated).toBe(16);

      manager.uploadTensor('b', new Float32Array([1, 2]), 'F32', [2]);
      expect(manager.totalBytesAllocated).toBe(24);
    });

    it('accounts for alignment padding', () => {
      manager.uploadTensor('small', new Uint8Array([1, 2, 3]), 'U8', [3]);
      expect(manager.totalBytesAllocated).toBe(4);
    });

    it('adjusts when tensor is re-uploaded', () => {
      manager.uploadTensor('w', new Float32Array([1, 2, 3, 4]), 'F32', [4]);
      expect(manager.totalBytesAllocated).toBe(16);

      manager.uploadTensor('w', new Float32Array([1, 2]), 'F32', [2]);
      expect(manager.totalBytesAllocated).toBe(8);
    });
  });

  describe('dispose', () => {
    it('destroys all GPU buffers', () => {
      const buf1 = manager.uploadTensor('a', new Float32Array([1]), 'F32', [1]);
      const buf2 = manager.uploadTensor('b', new Float32Array([2]), 'F32', [1]);

      manager.dispose();

      expect(buf1.destroy).toHaveBeenCalled();
      expect(buf2.destroy).toHaveBeenCalled();
    });

    it('resets total bytes allocated to zero', () => {
      manager.uploadTensor('a', new Float32Array([1, 2, 3, 4]), 'F32', [4]);
      expect(manager.totalBytesAllocated).toBe(16);

      manager.dispose();
      expect(manager.totalBytesAllocated).toBe(0);
    });

    it('clears all tracked buffers', () => {
      manager.uploadTensor('a', new Float32Array([1]), 'F32', [1]);
      manager.dispose();

      expect(() => manager.getBuffer('a')).toThrow('Tensor buffer not found');
      expect(manager.hasTensor('a')).toBe(false);
    });
  });

  describe('hasTensor', () => {
    it('returns false for unknown tensor', () => {
      expect(manager.hasTensor('unknown')).toBe(false);
    });

    it('returns true for uploaded tensor', () => {
      manager.uploadTensor('w', new Float32Array([1]), 'F32', [1]);
      expect(manager.hasTensor('w')).toBe(true);
    });
  });

  describe('getTensorInfo', () => {
    it('returns buffer info with dtype and shape', () => {
      manager.uploadTensor('weight', new Float32Array([1, 2, 3, 4]), 'F32', [2, 2]);

      const info = manager.getTensorInfo('weight');
      expect(info.dtype).toBe('F32');
      expect(info.shape).toEqual([2, 2]);
      expect(info.byteLength).toBe(16);
      expect(info.buffer).toBeDefined();
    });

    it('throws for unknown tensor', () => {
      expect(() => manager.getTensorInfo('nope')).toThrow(
        'Tensor buffer not found: nope',
      );
    });
  });
});
