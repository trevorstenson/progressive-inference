import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  isWebGPUAvailable,
  initWebGPUDevice,
  WebGPUNotAvailableError,
} from '../device.js';

// Helper to create a mock GPUAdapter
function createMockAdapter(overrides?: {
  features?: Set<string>;
  limits?: Partial<GPUSupportedLimits>;
  info?: Partial<GPUAdapterInfo>;
}) {
  const defaultLimits = {
    maxBufferSize: 268435456, // 256 MB
    maxStorageBufferBindingSize: 134217728, // 128 MB
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupSizeY: 256,
    maxComputeWorkgroupSizeZ: 64,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupsPerDimension: 65535,
  };

  const limits = { ...defaultLimits, ...overrides?.limits };
  const features = overrides?.features ?? new Set<string>();
  const info = {
    vendor: 'test-vendor',
    architecture: 'test-arch',
    description: 'Test GPU',
    device: '',
    ...overrides?.info,
  };

  return {
    limits,
    features: {
      has: (f: string) => features.has(f),
    },
    info,
    requestDevice: vi.fn().mockResolvedValue({
      limits,
      features,
    }),
  };
}

// Helper to set up navigator.gpu mock
function setupNavigatorGpu(adapter: ReturnType<typeof createMockAdapter> | null) {
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue(adapter),
      },
    },
    writable: true,
    configurable: true,
  });
}

function removeNavigatorGpu() {
  Object.defineProperty(globalThis, 'navigator', {
    value: {},
    writable: true,
    configurable: true,
  });
}

describe('WebGPU Device', () => {
  const originalNavigator = globalThis.navigator;

  afterEach(() => {
    // Restore original navigator
    Object.defineProperty(globalThis, 'navigator', {
      value: originalNavigator,
      writable: true,
      configurable: true,
    });
  });

  describe('isWebGPUAvailable', () => {
    it('returns true when navigator.gpu exists', () => {
      setupNavigatorGpu(createMockAdapter());
      expect(isWebGPUAvailable()).toBe(true);
    });

    it('returns false when navigator.gpu is undefined', () => {
      removeNavigatorGpu();
      expect(isWebGPUAvailable()).toBe(false);
    });

    it('returns false when navigator is undefined', () => {
      Object.defineProperty(globalThis, 'navigator', {
        value: undefined,
        writable: true,
        configurable: true,
      });
      expect(isWebGPUAvailable()).toBe(false);
    });
  });

  describe('initWebGPUDevice', () => {
    it('throws WebGPUNotAvailableError when navigator.gpu is absent', async () => {
      removeNavigatorGpu();

      await expect(initWebGPUDevice()).rejects.toThrow(WebGPUNotAvailableError);
      await expect(initWebGPUDevice()).rejects.toThrow('navigator.gpu is not present');
      await expect(initWebGPUDevice()).rejects.toThrow('Transformers.js adapter');
    });

    it('throws WebGPUNotAvailableError when no adapter is found', async () => {
      setupNavigatorGpu(null);

      await expect(initWebGPUDevice()).rejects.toThrow(WebGPUNotAvailableError);
      await expect(initWebGPUDevice()).rejects.toThrow('no suitable GPU adapter');
    });

    it('requests adapter with high-performance power preference', async () => {
      const adapter = createMockAdapter();
      setupNavigatorGpu(adapter);

      await initWebGPUDevice();

      expect(navigator.gpu.requestAdapter).toHaveBeenCalledWith({
        powerPreference: 'high-performance',
      });
    });

    it('requests device with adapter maximum limits', async () => {
      const adapter = createMockAdapter({
        limits: {
          maxBufferSize: 536870912,
          maxStorageBufferBindingSize: 268435456,
        },
      });
      setupNavigatorGpu(adapter);

      await initWebGPUDevice();

      expect(adapter.requestDevice).toHaveBeenCalledWith(
        expect.objectContaining({
          requiredLimits: expect.objectContaining({
            maxBufferSize: 536870912,
            maxStorageBufferBindingSize: 268435456,
          }),
        }),
      );
    });

    it('reports device capabilities correctly', async () => {
      const adapter = createMockAdapter({
        limits: {
          maxBufferSize: 268435456,
          maxStorageBufferBindingSize: 134217728,
          maxComputeWorkgroupSizeX: 256,
          maxComputeWorkgroupSizeY: 256,
          maxComputeWorkgroupSizeZ: 64,
          maxComputeInvocationsPerWorkgroup: 256,
          maxComputeWorkgroupsPerDimension: 65535,
        },
        info: {
          vendor: 'nvidia',
          architecture: 'ampere',
          description: 'NVIDIA RTX 3090',
        },
      });
      setupNavigatorGpu(adapter);

      const { capabilities } = await initWebGPUDevice();

      expect(capabilities).toEqual({
        maxBufferSize: 268435456,
        maxStorageBufferBindingSize: 134217728,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupSizeY: 256,
        maxComputeWorkgroupSizeZ: 64,
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupsPerDimension: 65535,
        supportsF16: false,
        adapterInfo: {
          vendor: 'nvidia',
          architecture: 'ampere',
          description: 'NVIDIA RTX 3090',
        },
      });
    });

    it('detects f16 support and requests shader-f16 feature', async () => {
      const adapter = createMockAdapter({
        features: new Set(['shader-f16']),
      });
      setupNavigatorGpu(adapter);

      const { capabilities } = await initWebGPUDevice();

      expect(capabilities.supportsF16).toBe(true);
      expect(adapter.requestDevice).toHaveBeenCalledWith(
        expect.objectContaining({
          requiredFeatures: ['shader-f16'],
        }),
      );
    });

    it('reports supportsF16 as false when shader-f16 not available', async () => {
      const adapter = createMockAdapter({
        features: new Set(),
      });
      setupNavigatorGpu(adapter);

      const { capabilities } = await initWebGPUDevice();

      expect(capabilities.supportsF16).toBe(false);
      expect(adapter.requestDevice).toHaveBeenCalledWith(
        expect.objectContaining({
          requiredFeatures: [],
        }),
      );
    });

    it('returns the GPUDevice from adapter.requestDevice', async () => {
      const mockDevice = {
        limits: {
          maxBufferSize: 268435456,
          maxStorageBufferBindingSize: 134217728,
          maxComputeWorkgroupSizeX: 256,
          maxComputeWorkgroupSizeY: 256,
          maxComputeWorkgroupSizeZ: 64,
          maxComputeInvocationsPerWorkgroup: 256,
          maxComputeWorkgroupsPerDimension: 65535,
        },
        features: new Set(),
      };

      const adapter = createMockAdapter();
      adapter.requestDevice.mockResolvedValue(mockDevice);
      setupNavigatorGpu(adapter);

      const { device } = await initWebGPUDevice();

      expect(device).toBe(mockDevice);
    });

    it('includes fallback message in error when WebGPU unavailable', async () => {
      removeNavigatorGpu();

      try {
        await initWebGPUDevice();
        expect.fail('Should have thrown');
      } catch (e) {
        expect(e).toBeInstanceOf(WebGPUNotAvailableError);
        expect((e as Error).message).toContain("backend: 'transformers'");
      }
    });
  });
});
