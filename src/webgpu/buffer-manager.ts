import type { LayerPlan } from '../types.js';

/** Metadata stored alongside each GPU buffer */
export interface TensorBufferInfo {
  buffer: GPUBuffer;
  dtype: string;
  shape: number[];
  byteLength: number;
}

/**
 * Manages GPU storage buffers for incrementally loaded weight tensors.
 * Tracks which tensors are uploaded and reports readiness per logical layer.
 */
export class GPUBufferManager {
  private device: GPUDevice;
  private buffers: Map<string, TensorBufferInfo> = new Map();
  private layerPlan: LayerPlan | null = null;
  private _totalBytesAllocated = 0;

  constructor(device: GPUDevice, layerPlan?: LayerPlan) {
    this.device = device;
    if (layerPlan) {
      this.layerPlan = layerPlan;
    }
  }

  /** Set or update the layer plan used for readiness checks */
  setLayerPlan(plan: LayerPlan): void {
    this.layerPlan = plan;
  }

  /** Total GPU memory allocated by this manager in bytes */
  get totalBytesAllocated(): number {
    return this._totalBytesAllocated;
  }

  /**
   * Creates a GPU storage buffer from tensor data and tracks it.
   * Buffer is created with STORAGE | COPY_DST usage.
   */
  uploadTensor(
    name: string,
    data: ArrayBuffer | ArrayBufferView,
    dtype: string,
    shape: number[],
  ): GPUBuffer {
    // Dispose existing buffer if re-uploading
    if (this.buffers.has(name)) {
      const existing = this.buffers.get(name)!;
      existing.buffer.destroy();
      this._totalBytesAllocated -= existing.byteLength;
    }

    const rawByteLength =
      data instanceof ArrayBuffer ? data.byteLength : data.byteLength;

    // WebGPU requires buffer sizes to be a multiple of 4
    const alignedSize = Math.ceil(rawByteLength / 4) * 4;

    const buffer = this.device.createBuffer({
      size: alignedSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      label: name,
    });

    if (data instanceof ArrayBuffer) {
      this.device.queue.writeBuffer(buffer, 0, data);
    } else {
      this.device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
    }

    this.buffers.set(name, { buffer, dtype, shape, byteLength: alignedSize });
    this._totalBytesAllocated += alignedSize;

    return buffer;
  }

  /**
   * Checks if all tensors for a given layer are uploaded.
   * Requires a layer plan to be set via constructor or setLayerPlan().
   */
  isLayerReady(layerName: string): boolean {
    if (!this.layerPlan) {
      throw new Error('No layer plan set. Call setLayerPlan() first.');
    }

    const tensorNames = this.layerPlan[layerName];
    if (!tensorNames) {
      return false;
    }

    return tensorNames.every((name) => this.buffers.has(name));
  }

  /** Retrieves a previously uploaded GPU buffer by tensor name */
  getBuffer(tensorName: string): GPUBuffer {
    const info = this.buffers.get(tensorName);
    if (!info) {
      throw new Error(`Tensor buffer not found: ${tensorName}`);
    }
    return info.buffer;
  }

  /** Retrieves the full buffer info (buffer, dtype, shape) by tensor name */
  getTensorInfo(tensorName: string): TensorBufferInfo {
    const info = this.buffers.get(tensorName);
    if (!info) {
      throw new Error(`Tensor buffer not found: ${tensorName}`);
    }
    return info;
  }

  /** Returns true if a tensor has been uploaded */
  hasTensor(tensorName: string): boolean {
    return this.buffers.has(tensorName);
  }

  /** Destroys all GPU buffers and frees VRAM */
  dispose(): void {
    for (const [, info] of this.buffers) {
      info.buffer.destroy();
    }
    this.buffers.clear();
    this._totalBytesAllocated = 0;
  }
}
