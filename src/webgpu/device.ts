/** WebGPU device capabilities reported after initialization */
export interface WebGPUCapabilities {
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  maxComputeWorkgroupSizeX: number;
  maxComputeWorkgroupSizeY: number;
  maxComputeWorkgroupSizeZ: number;
  maxComputeInvocationsPerWorkgroup: number;
  maxComputeWorkgroupsPerDimension: number;
  supportsF16: boolean;
  adapterInfo: {
    vendor: string;
    architecture: string;
    description: string;
  };
}

/** Result of WebGPU device initialization */
export interface WebGPUDeviceResult {
  device: GPUDevice;
  capabilities: WebGPUCapabilities;
}

/** Error thrown when WebGPU is not available */
export class WebGPUNotAvailableError extends Error {
  constructor(reason: string) {
    super(
      `WebGPU is not available: ${reason}. ` +
        `You can fall back to the Transformers.js adapter by using { backend: 'transformers' } in your model config.`,
    );
    this.name = 'WebGPUNotAvailableError';
  }
}

/**
 * Checks whether WebGPU is available in the current environment.
 */
export function isWebGPUAvailable(): boolean {
  return typeof navigator !== 'undefined' && navigator.gpu !== undefined;
}

/**
 * Initializes a WebGPU device with high-performance preference and
 * reports its capabilities.
 *
 * Throws WebGPUNotAvailableError with a fallback message if WebGPU
 * is not supported or no suitable adapter is found.
 */
export async function initWebGPUDevice(): Promise<WebGPUDeviceResult> {
  if (!isWebGPUAvailable()) {
    throw new WebGPUNotAvailableError('navigator.gpu is not present');
  }

  const adapter = await navigator.gpu.requestAdapter({
    powerPreference: 'high-performance',
  });

  if (!adapter) {
    throw new WebGPUNotAvailableError('no suitable GPU adapter found');
  }

  const adapterInfo = adapter.info;

  // Request device with the adapter's maximum limits for the keys we care about
  const requiredLimits: Record<string, number> = {
    maxBufferSize: adapter.limits.maxBufferSize,
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX,
    maxComputeWorkgroupSizeY: adapter.limits.maxComputeWorkgroupSizeY,
    maxComputeWorkgroupSizeZ: adapter.limits.maxComputeWorkgroupSizeZ,
    maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupsPerDimension: adapter.limits.maxComputeWorkgroupsPerDimension,
  };

  const requiredFeatures: GPUFeatureName[] = [];
  const supportsF16 = adapter.features.has('shader-f16');
  if (supportsF16) {
    requiredFeatures.push('shader-f16');
  }

  const device = await adapter.requestDevice({
    requiredLimits,
    requiredFeatures,
  });

  const capabilities: WebGPUCapabilities = {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupSizeX: device.limits.maxComputeWorkgroupSizeX,
    maxComputeWorkgroupSizeY: device.limits.maxComputeWorkgroupSizeY,
    maxComputeWorkgroupSizeZ: device.limits.maxComputeWorkgroupSizeZ,
    maxComputeInvocationsPerWorkgroup: device.limits.maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    supportsF16,
    adapterInfo: {
      vendor: adapterInfo.vendor,
      architecture: adapterInfo.architecture,
      description: adapterInfo.description,
    },
  };

  return { device, capabilities };
}
