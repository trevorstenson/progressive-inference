/**
 * KV-cache for autoregressive generation.
 *
 * Pre-allocates per-layer key and value GPU buffers up to a configurable
 * max sequence length. New K/V entries are appended via GPU-side copy as
 * tokens are generated, so attention doesn't recompute past positions.
 */

// ─── Configuration ──────────────────────────────────────────────────

export interface KVCacheConfig {
  numLayers: number;
  numKVHeads: number;
  headDim: number;
  maxSeqLen: number;
  useF16?: boolean;
}

// ─── KVCache class ──────────────────────────────────────────────────

export class KVCache {
  private device: GPUDevice;
  private config: KVCacheConfig;
  private keyBuffers: GPUBuffer[];
  private valueBuffers: GPUBuffer[];
  private _currentLength: number = 0;
  private bpe: number;
  /** Byte size of a single token's KV entry: numKVHeads * headDim * bpe */
  private tokenKVBytes: number;

  constructor(device: GPUDevice, config: KVCacheConfig) {
    this.device = device;
    this.config = config;
    this.bpe = config.useF16 ? 2 : 4;
    this.tokenKVBytes = config.numKVHeads * config.headDim * this.bpe;

    const bufferSize = this.computeBufferSize();

    this.keyBuffers = [];
    this.valueBuffers = [];

    for (let i = 0; i < config.numLayers; i++) {
      this.keyBuffers.push(
        device.createBuffer({
          size: bufferSize,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          label: `kv_cache_key_layer_${i}`,
        }),
      );
      this.valueBuffers.push(
        device.createBuffer({
          size: bufferSize,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          label: `kv_cache_value_layer_${i}`,
        }),
      );
    }
  }

  /** Number of tokens currently stored in the cache */
  get currentLength(): number {
    return this._currentLength;
  }

  /** Maximum sequence length the cache can hold */
  get maxSeqLen(): number {
    return this.config.maxSeqLen;
  }

  /** Total bytes allocated on GPU for KV-cache (all layers, K + V) */
  get totalBytes(): number {
    const perBuffer = this.computeBufferSize();
    return perBuffer * 2 * this.config.numLayers;
  }

  /**
   * Appends new K/V tensors for a layer into the cache.
   *
   * Uses GPU-side copyBufferToBuffer to write the new tokens' K/V data
   * at the current position offset. Call `advance(numNewTokens)` after
   * appending all layers to update the position counter.
   *
   * @param layerIndex - Layer index (0-based)
   * @param newK - Buffer containing new key data [numNewTokens, numKVHeads, headDim]
   * @param newV - Buffer containing new value data [numNewTokens, numKVHeads, headDim]
   * @param numNewTokens - Number of new tokens being appended
   */
  append(
    layerIndex: number,
    newK: GPUBuffer,
    newV: GPUBuffer,
    numNewTokens: number,
  ): void {
    if (layerIndex < 0 || layerIndex >= this.config.numLayers) {
      throw new Error(
        `Layer index ${layerIndex} out of range [0, ${this.config.numLayers})`,
      );
    }
    if (this._currentLength + numNewTokens > this.config.maxSeqLen) {
      throw new Error(
        `KV-cache overflow: ${this._currentLength} + ${numNewTokens} > maxSeqLen ${this.config.maxSeqLen}`,
      );
    }

    const dstOffset = this._currentLength * this.tokenKVBytes;
    const copySize = numNewTokens * this.tokenKVBytes;

    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(newK, 0, this.keyBuffers[layerIndex], dstOffset, copySize);
    encoder.copyBufferToBuffer(newV, 0, this.valueBuffers[layerIndex], dstOffset, copySize);
    this.device.queue.submit([encoder.finish()]);
  }

  /**
   * Advances the current position after all layers have been appended.
   * Call this once per generation step after appending K/V for all layers.
   */
  advance(numNewTokens: number): void {
    if (this._currentLength + numNewTokens > this.config.maxSeqLen) {
      throw new Error(
        `KV-cache overflow: ${this._currentLength} + ${numNewTokens} > maxSeqLen ${this.config.maxSeqLen}`,
      );
    }
    this._currentLength += numNewTokens;
  }

  /** Get the cached key buffer for a layer */
  getK(layerIndex: number): GPUBuffer {
    if (layerIndex < 0 || layerIndex >= this.config.numLayers) {
      throw new Error(
        `Layer index ${layerIndex} out of range [0, ${this.config.numLayers})`,
      );
    }
    return this.keyBuffers[layerIndex];
  }

  /** Get the cached value buffer for a layer */
  getV(layerIndex: number): GPUBuffer {
    if (layerIndex < 0 || layerIndex >= this.config.numLayers) {
      throw new Error(
        `Layer index ${layerIndex} out of range [0, ${this.config.numLayers})`,
      );
    }
    return this.valueBuffers[layerIndex];
  }

  /** Reset the cache for a new generation (reuses allocated buffers) */
  clear(): void {
    this._currentLength = 0;
  }

  /** Destroy all GPU buffers and free VRAM */
  dispose(): void {
    for (const buf of this.keyBuffers) {
      buf.destroy();
    }
    for (const buf of this.valueBuffers) {
      buf.destroy();
    }
    this.keyBuffers = [];
    this.valueBuffers = [];
    this._currentLength = 0;
  }

  /** Compute the 4-byte-aligned buffer size for one K or V buffer per layer */
  private computeBufferSize(): number {
    const raw = this.config.maxSeqLen * this.tokenKVBytes;
    return Math.ceil(raw / 4) * 4;
  }
}

// ─── CPU reference ──────────────────────────────────────────────────

/**
 * CPU reference KV-cache for correctness testing.
 * Stores K/V as flat Float32Arrays per layer.
 */
export class CPUKVCache {
  private numLayers: number;
  private numKVHeads: number;
  private headDim: number;
  private maxSeqLen: number;
  private keys: Float32Array[];
  private values: Float32Array[];
  private _currentLength: number = 0;

  constructor(numLayers: number, numKVHeads: number, headDim: number, maxSeqLen: number) {
    this.numLayers = numLayers;
    this.numKVHeads = numKVHeads;
    this.headDim = headDim;
    this.maxSeqLen = maxSeqLen;

    const layerSize = maxSeqLen * numKVHeads * headDim;
    this.keys = Array.from({ length: numLayers }, () => new Float32Array(layerSize));
    this.values = Array.from({ length: numLayers }, () => new Float32Array(layerSize));
  }

  get currentLength(): number {
    return this._currentLength;
  }

  append(layerIndex: number, newK: Float32Array, newV: Float32Array, numNewTokens: number): void {
    const stride = this.numKVHeads * this.headDim;
    const offset = this._currentLength * stride;
    this.keys[layerIndex].set(newK.subarray(0, numNewTokens * stride), offset);
    this.values[layerIndex].set(newV.subarray(0, numNewTokens * stride), offset);
  }

  advance(numNewTokens: number): void {
    this._currentLength += numNewTokens;
  }

  /**
   * Get cached keys for a layer.
   * @param layerIndex - Layer index
   * @param length - Override number of tokens to return (default: currentLength).
   *   Use `currentLength + queryLen` to include recently appended but not-yet-advanced data.
   */
  getK(layerIndex: number, length?: number): Float32Array {
    const stride = this.numKVHeads * this.headDim;
    const len = length ?? this._currentLength;
    return this.keys[layerIndex].subarray(0, len * stride);
  }

  /**
   * Get cached values for a layer.
   * @param layerIndex - Layer index
   * @param length - Override number of tokens to return (default: currentLength).
   */
  getV(layerIndex: number, length?: number): Float32Array {
    const stride = this.numKVHeads * this.headDim;
    const len = length ?? this._currentLength;
    return this.values[layerIndex].subarray(0, len * stride);
  }

  clear(): void {
    this._currentLength = 0;
  }
}
