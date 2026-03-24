import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { KVCache, CPUKVCache } from '../kv-cache.js';
import type { KVCacheConfig } from '../kv-cache.js';
import {
  cpuAttention,
  cpuCachedAttention,
  generateCachedAttentionScoreShader,
  generateCachedAttentionOutputShader,
  createCachedAttentionScorePipeline,
  createCachedAttentionOutputPipeline,
  computeCachedAttentionScoreWorkgroups,
  computeCachedAttentionOutputWorkgroups,
  dispatchCachedAttentionScore,
  dispatchCachedAttentionOutput,
  dispatchCachedAttention,
} from '../kernels/attention.js';

// ─── GPU mocks ───────────────────────────────────────────────────

function setupGPUBufferUsage() {
  (globalThis as Record<string, unknown>).GPUBufferUsage = {
    STORAGE: 0x0080,
    COPY_DST: 0x0008,
    COPY_SRC: 0x0004,
    UNIFORM: 0x0040,
    MAP_READ: 0x0001,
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
    copyBufferToBuffer: vi.fn(),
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
      pipeline: mockPipeline as unknown as GPUComputePipeline,
      encoder: mockEncoder,
      computePass: mockComputePass,
    },
  };
}

// ─── KVCache GPU tests ──────────────────────────────────────────

describe('KVCache', () => {
  beforeEach(() => {
    setupGPUBufferUsage();
  });

  const defaultConfig: KVCacheConfig = {
    numLayers: 4,
    numKVHeads: 2,
    headDim: 8,
    maxSeqLen: 32,
  };

  it('creates per-layer K and V buffers on construction', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, defaultConfig);

    // 4 layers × 2 buffers (K + V) = 8 buffer creations
    expect(device.createBuffer).toHaveBeenCalledTimes(8);

    // Each buffer: maxSeqLen * numKVHeads * headDim * bpe (fp32=4)
    const expectedSize = 32 * 2 * 8 * 4; // 2048
    for (const call of (device.createBuffer as ReturnType<typeof vi.fn>).mock.calls) {
      expect(call[0].size).toBe(expectedSize);
      expect(call[0].usage).toBe(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    }

    cache.dispose();
  });

  it('creates fp16 buffers when useF16 is set', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, { ...defaultConfig, useF16: true });

    const expectedSize = 32 * 2 * 8 * 2; // 1024
    for (const call of (device.createBuffer as ReturnType<typeof vi.fn>).mock.calls) {
      expect(call[0].size).toBe(expectedSize);
    }

    cache.dispose();
  });

  it('starts with currentLength 0', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, defaultConfig);
    expect(cache.currentLength).toBe(0);
    cache.dispose();
  });

  it('reports maxSeqLen', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, defaultConfig);
    expect(cache.maxSeqLen).toBe(32);
    cache.dispose();
  });

  it('reports total bytes on GPU', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, defaultConfig);
    // 4 layers × 2 (K+V) × 32 * 2 * 8 * 4 = 4 * 2 * 2048 = 16384
    expect(cache.totalBytes).toBe(16384);
    cache.dispose();
  });

  it('append issues GPU copy commands', () => {
    const { device, mocks } = createMockDevice();
    const cache = new KVCache(device, defaultConfig);

    const mockK = { label: 'newK' } as unknown as GPUBuffer;
    const mockV = { label: 'newV' } as unknown as GPUBuffer;

    cache.append(0, mockK, mockV, 3);

    // Should create a command encoder, do 2 copies, and submit
    expect(device.createCommandEncoder).toHaveBeenCalled();
    expect(mocks.encoder.copyBufferToBuffer).toHaveBeenCalledTimes(2);

    // First copy: K buffer
    const kCall = mocks.encoder.copyBufferToBuffer.mock.calls[0];
    expect(kCall[0]).toBe(mockK); // source
    expect(kCall[1]).toBe(0); // source offset
    expect(kCall[3]).toBe(0); // dest offset (currentLength=0)
    expect(kCall[4]).toBe(3 * 2 * 8 * 4); // copy size: 3 tokens * numKVHeads * headDim * bpe

    cache.dispose();
  });

  it('append at offset when cache has existing data', () => {
    const { device, mocks } = createMockDevice();
    const cache = new KVCache(device, defaultConfig);

    const mockBuf = { label: 'buf' } as unknown as GPUBuffer;

    // First append + advance
    cache.append(0, mockBuf, mockBuf, 5);
    cache.advance(5);
    expect(cache.currentLength).toBe(5);

    // Reset mock tracking
    mocks.encoder.copyBufferToBuffer.mockClear();

    // Second append at offset 5
    cache.append(0, mockBuf, mockBuf, 2);

    const kCall = mocks.encoder.copyBufferToBuffer.mock.calls[0];
    expect(kCall[3]).toBe(5 * 2 * 8 * 4); // dest offset at position 5

    cache.dispose();
  });

  it('advance increments currentLength', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, defaultConfig);

    const mockBuf = { label: 'buf' } as unknown as GPUBuffer;
    cache.append(0, mockBuf, mockBuf, 5);
    cache.advance(5);
    expect(cache.currentLength).toBe(5);

    cache.append(0, mockBuf, mockBuf, 3);
    cache.advance(3);
    expect(cache.currentLength).toBe(8);

    cache.dispose();
  });

  it('throws on append overflow', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, { ...defaultConfig, maxSeqLen: 4 });

    const mockBuf = { label: 'buf' } as unknown as GPUBuffer;
    cache.append(0, mockBuf, mockBuf, 3);
    cache.advance(3);

    expect(() => cache.append(0, mockBuf, mockBuf, 2)).toThrow('KV-cache overflow');
    cache.dispose();
  });

  it('throws on advance overflow', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, { ...defaultConfig, maxSeqLen: 4 });

    expect(() => cache.advance(5)).toThrow('KV-cache overflow');
    cache.dispose();
  });

  it('throws on invalid layer index', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, defaultConfig);
    const mockBuf = { label: 'buf' } as unknown as GPUBuffer;

    expect(() => cache.append(-1, mockBuf, mockBuf, 1)).toThrow('out of range');
    expect(() => cache.append(4, mockBuf, mockBuf, 1)).toThrow('out of range');
    expect(() => cache.getK(-1)).toThrow('out of range');
    expect(() => cache.getK(4)).toThrow('out of range');
    expect(() => cache.getV(-1)).toThrow('out of range');
    expect(() => cache.getV(4)).toThrow('out of range');

    cache.dispose();
  });

  it('getK and getV return per-layer buffers', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, defaultConfig);

    const k0 = cache.getK(0);
    const v0 = cache.getV(0);
    const k1 = cache.getK(1);

    expect(k0).not.toBe(v0);
    expect(k0).not.toBe(k1);

    cache.dispose();
  });

  it('clear resets currentLength but keeps buffers', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, defaultConfig);

    const mockBuf = { label: 'buf' } as unknown as GPUBuffer;
    cache.append(0, mockBuf, mockBuf, 5);
    cache.advance(5);
    expect(cache.currentLength).toBe(5);

    cache.clear();
    expect(cache.currentLength).toBe(0);
    // Buffers still accessible
    expect(cache.getK(0)).toBeDefined();

    cache.dispose();
  });

  it('dispose destroys all buffers', () => {
    const { device } = createMockDevice();
    const cache = new KVCache(device, defaultConfig);

    // Collect all created buffers
    const buffers = (device.createBuffer as ReturnType<typeof vi.fn>).mock.results.map(
      (r: { value: { destroy: ReturnType<typeof vi.fn> } }) => r.value,
    );

    cache.dispose();

    for (const buf of buffers) {
      expect(buf.destroy).toHaveBeenCalled();
    }
    expect(cache.currentLength).toBe(0);
  });
});

// ─── CPUKVCache tests ───────────────────────────────────────────

describe('CPUKVCache', () => {
  it('stores and retrieves K/V data', () => {
    const cache = new CPUKVCache(2, 1, 4, 8);

    const k = new Float32Array([1, 2, 3, 4]);
    const v = new Float32Array([5, 6, 7, 8]);

    cache.append(0, k, v, 1);
    cache.advance(1);

    expect(cache.currentLength).toBe(1);
    expect(Array.from(cache.getK(0))).toEqual([1, 2, 3, 4]);
    expect(Array.from(cache.getV(0))).toEqual([5, 6, 7, 8]);
  });

  it('appends incrementally', () => {
    const cache = new CPUKVCache(1, 1, 2, 8);

    cache.append(0, new Float32Array([1, 2]), new Float32Array([3, 4]), 1);
    cache.advance(1);

    cache.append(0, new Float32Array([5, 6]), new Float32Array([7, 8]), 1);
    cache.advance(1);

    expect(cache.currentLength).toBe(2);
    expect(Array.from(cache.getK(0))).toEqual([1, 2, 5, 6]);
    expect(Array.from(cache.getV(0))).toEqual([3, 4, 7, 8]);
  });

  it('getK/getV with length override includes pending data', () => {
    const cache = new CPUKVCache(1, 1, 2, 8);

    cache.append(0, new Float32Array([1, 2]), new Float32Array([3, 4]), 1);
    cache.advance(1);

    // Append but don't advance yet
    cache.append(0, new Float32Array([5, 6]), new Float32Array([7, 8]), 1);

    // Without override: only the advanced data
    expect(Array.from(cache.getK(0))).toEqual([1, 2]);

    // With override: includes pending data
    expect(Array.from(cache.getK(0, 2))).toEqual([1, 2, 5, 6]);
    expect(Array.from(cache.getV(0, 2))).toEqual([3, 4, 7, 8]);
  });

  it('clear resets length', () => {
    const cache = new CPUKVCache(1, 1, 2, 8);

    cache.append(0, new Float32Array([1, 2]), new Float32Array([3, 4]), 1);
    cache.advance(1);

    cache.clear();
    expect(cache.currentLength).toBe(0);
    expect(Array.from(cache.getK(0))).toEqual([]);
  });

  it('handles multiple layers independently', () => {
    const cache = new CPUKVCache(2, 1, 2, 8);

    cache.append(0, new Float32Array([1, 2]), new Float32Array([3, 4]), 1);
    cache.append(1, new Float32Array([10, 20]), new Float32Array([30, 40]), 1);
    cache.advance(1);

    expect(Array.from(cache.getK(0))).toEqual([1, 2]);
    expect(Array.from(cache.getK(1))).toEqual([10, 20]);
  });
});

// ─── Cached attention CPU reference tests ───────────────────────

describe('cpuCachedAttention', () => {
  it('matches cpuAttention when queryLen == kvLen', () => {
    const seqLen = 3;
    const numHeads = 2;
    const numKVHeads = 2;
    const headDim = 4;

    const Q = new Float32Array(seqLen * numHeads * headDim);
    const K = new Float32Array(seqLen * numKVHeads * headDim);
    const V = new Float32Array(seqLen * numKVHeads * headDim);

    // Fill with deterministic values
    for (let i = 0; i < Q.length; i++) Q[i] = Math.sin(i * 0.1);
    for (let i = 0; i < K.length; i++) K[i] = Math.cos(i * 0.1);
    for (let i = 0; i < V.length; i++) V[i] = Math.sin(i * 0.2 + 1);

    const refOutput = cpuAttention(Q, K, V, seqLen, numHeads, numKVHeads, headDim, false);
    const cachedOutput = cpuCachedAttention(Q, K, V, seqLen, seqLen, numHeads, numKVHeads, headDim, false);

    for (let i = 0; i < refOutput.length; i++) {
      expect(cachedOutput[i]).toBeCloseTo(refOutput[i], 5);
    }
  });

  it('matches cpuAttention when queryLen == kvLen (causal)', () => {
    const seqLen = 4;
    const numHeads = 1;
    const numKVHeads = 1;
    const headDim = 4;

    const Q = new Float32Array(seqLen * numHeads * headDim);
    const K = new Float32Array(seqLen * numKVHeads * headDim);
    const V = new Float32Array(seqLen * numKVHeads * headDim);

    for (let i = 0; i < Q.length; i++) Q[i] = Math.sin(i * 0.3);
    for (let i = 0; i < K.length; i++) K[i] = Math.cos(i * 0.3);
    for (let i = 0; i < V.length; i++) V[i] = Math.sin(i * 0.5 + 0.5);

    const refOutput = cpuAttention(Q, K, V, seqLen, numHeads, numKVHeads, headDim, true);
    const cachedOutput = cpuCachedAttention(Q, K, V, seqLen, seqLen, numHeads, numKVHeads, headDim, true);

    for (let i = 0; i < refOutput.length; i++) {
      expect(cachedOutput[i]).toBeCloseTo(refOutput[i], 5);
    }
  });

  it('single query attending to full KV produces correct output', () => {
    // Simulate decode step: queryLen=1, kvLen=4
    const queryLen = 1;
    const kvLen = 4;
    const numHeads = 1;
    const numKVHeads = 1;
    const headDim = 2;

    // Q for just the new token
    const Q = new Float32Array([1, 0]);
    // K for all past + current tokens
    const K = new Float32Array([1, 0, 0, 1, 1, 1, 0.5, 0.5]);
    // V for all past + current tokens
    const V = new Float32Array([1, 0, 0, 1, 1, 1, 0, 0]);

    const output = cpuCachedAttention(Q, K, V, queryLen, kvLen, numHeads, numKVHeads, headDim, false);

    // Q·K^T / sqrt(2): [1,0]·[1,0]=1, [1,0]·[0,1]=0, [1,0]·[1,1]=1, [1,0]·[.5,.5]=.5
    // Scaled: [1/sqrt(2), 0, 1/sqrt(2), 0.5/sqrt(2)]
    // Softmax applied → weighted sum of V
    expect(output.length).toBe(queryLen * numHeads * headDim);
    // Output should be a valid weighted combination of V rows
    expect(output[0]).toBeGreaterThan(0);
  });

  it('causal mask works correctly for cached decode step', () => {
    // queryLen=1 at position 2 (kvLen=3), all past positions are <= current
    const queryLen = 1;
    const kvLen = 3;
    const numHeads = 1;
    const numKVHeads = 1;
    const headDim = 2;

    const Q = new Float32Array([1, 0]);
    const K = new Float32Array([1, 0, 0, 1, 0.5, 0.5]);
    const V = new Float32Array([1, 0, 0, 1, 1, 1]);

    // queryOffset = kvLen - queryLen = 2
    // For query at position 0 (absolute position 2), mask if kvPos > 2
    // No position is > 2, so no masking occurs
    const causalOutput = cpuCachedAttention(Q, K, V, queryLen, kvLen, numHeads, numKVHeads, headDim, true);
    const noCausalOutput = cpuCachedAttention(Q, K, V, queryLen, kvLen, numHeads, numKVHeads, headDim, false);

    // Both should be identical since no future positions exist
    for (let i = 0; i < causalOutput.length; i++) {
      expect(causalOutput[i]).toBeCloseTo(noCausalOutput[i], 5);
    }
  });

  it('GQA works with cached attention', () => {
    const queryLen = 1;
    const kvLen = 3;
    const numHeads = 4;
    const numKVHeads = 2;
    const headDim = 2;

    // Use identical Q for heads that share a KV group to verify they produce same output
    const Q = new Float32Array(queryLen * numHeads * headDim);
    const K = new Float32Array(kvLen * numKVHeads * headDim);
    const V = new Float32Array(kvLen * numKVHeads * headDim);

    // Set Q so heads 0,1 are identical and heads 2,3 are identical
    // Head layout: [head0_d0, head0_d1, head1_d0, head1_d1, head2_d0, head2_d1, head3_d0, head3_d1]
    Q[0] = 1; Q[1] = 0; // head 0
    Q[2] = 1; Q[3] = 0; // head 1 (same Q as head 0)
    Q[4] = 0; Q[5] = 1; // head 2
    Q[6] = 0; Q[7] = 1; // head 3 (same Q as head 2)

    for (let i = 0; i < K.length; i++) K[i] = Math.cos(i);
    for (let i = 0; i < V.length; i++) V[i] = Math.sin(i + 1);

    const output = cpuCachedAttention(Q, K, V, queryLen, kvLen, numHeads, numKVHeads, headDim, false);
    expect(output.length).toBe(queryLen * numHeads * headDim);

    // Heads 0,1 share KV head 0 AND have same Q → same output
    expect(output[0]).toBeCloseTo(output[2], 5);
    expect(output[1]).toBeCloseTo(output[3], 5);

    // Heads 2,3 share KV head 1 AND have same Q → same output
    expect(output[4]).toBeCloseTo(output[6], 5);
    expect(output[5]).toBeCloseTo(output[7], 5);
  });
});

// ─── Autoregressive correctness test ────────────────────────────

describe('autoregressive generation: cached vs non-cached', () => {
  it('produces same output with and without KV-cache (causal)', () => {
    const numHeads = 2;
    const numKVHeads = 2;
    const headDim = 4;
    const totalSeqLen = 4;

    // Generate full Q, K, V for the entire sequence
    const fullQ = new Float32Array(totalSeqLen * numHeads * headDim);
    const fullK = new Float32Array(totalSeqLen * numKVHeads * headDim);
    const fullV = new Float32Array(totalSeqLen * numKVHeads * headDim);

    for (let i = 0; i < fullQ.length; i++) fullQ[i] = Math.sin(i * 0.17);
    for (let i = 0; i < fullK.length; i++) fullK[i] = Math.cos(i * 0.13);
    for (let i = 0; i < fullV.length; i++) fullV[i] = Math.sin(i * 0.23 + 0.7);

    // Non-cached: run full sequence attention
    const fullOutput = cpuAttention(fullQ, fullK, fullV, totalSeqLen, numHeads, numKVHeads, headDim, true);

    // Cached: process token-by-token
    const kvStride = numKVHeads * headDim;
    const qStride = numHeads * headDim;
    const cache = new CPUKVCache(1, numKVHeads, headDim, totalSeqLen);

    for (let pos = 0; pos < totalSeqLen; pos++) {
      const queryQ = fullQ.subarray(pos * qStride, (pos + 1) * qStride);
      const queryK = fullK.subarray(pos * kvStride, (pos + 1) * kvStride);
      const queryV = fullV.subarray(pos * kvStride, (pos + 1) * kvStride);

      // Append K, V to cache
      cache.append(0, queryK, queryV, 1);
      const kvLen = cache.currentLength + 1;

      // Read full K, V from cache
      const cachedK = cache.getK(0, kvLen);
      const cachedV = cache.getV(0, kvLen);

      // Run cached attention for single query
      const cachedOutput = cpuCachedAttention(
        queryQ, cachedK, cachedV,
        1, kvLen,
        numHeads, numKVHeads, headDim,
        true,
      );

      // Advance the cache
      cache.advance(1);

      // Compare with the corresponding row of the full output
      for (let d = 0; d < qStride; d++) {
        expect(cachedOutput[d]).toBeCloseTo(fullOutput[pos * qStride + d], 5);
      }
    }
  });

  it('produces same output with and without KV-cache (GQA, causal)', () => {
    const numHeads = 4;
    const numKVHeads = 2; // GQA: 2 heads per KV group
    const headDim = 4;
    const totalSeqLen = 3;

    const fullQ = new Float32Array(totalSeqLen * numHeads * headDim);
    const fullK = new Float32Array(totalSeqLen * numKVHeads * headDim);
    const fullV = new Float32Array(totalSeqLen * numKVHeads * headDim);

    for (let i = 0; i < fullQ.length; i++) fullQ[i] = Math.sin(i * 0.31);
    for (let i = 0; i < fullK.length; i++) fullK[i] = Math.cos(i * 0.29);
    for (let i = 0; i < fullV.length; i++) fullV[i] = Math.sin(i * 0.37 + 1);

    const fullOutput = cpuAttention(fullQ, fullK, fullV, totalSeqLen, numHeads, numKVHeads, headDim, true);

    const kvStride = numKVHeads * headDim;
    const qStride = numHeads * headDim;
    const cache = new CPUKVCache(1, numKVHeads, headDim, totalSeqLen);

    for (let pos = 0; pos < totalSeqLen; pos++) {
      const queryQ = fullQ.subarray(pos * qStride, (pos + 1) * qStride);
      const queryK = fullK.subarray(pos * kvStride, (pos + 1) * kvStride);
      const queryV = fullV.subarray(pos * kvStride, (pos + 1) * kvStride);

      cache.append(0, queryK, queryV, 1);
      const kvLen = cache.currentLength + 1;
      const cachedK = cache.getK(0, kvLen);
      const cachedV = cache.getV(0, kvLen);

      const cachedOutput = cpuCachedAttention(
        queryQ, cachedK, cachedV,
        1, kvLen,
        numHeads, numKVHeads, headDim,
        true,
      );

      cache.advance(1);

      for (let d = 0; d < qStride; d++) {
        expect(cachedOutput[d]).toBeCloseTo(fullOutput[pos * qStride + d], 5);
      }
    }
  });

  it('prefill + decode produces same as full sequence', () => {
    // First process a prompt (prefill), then decode one token
    const numHeads = 2;
    const numKVHeads = 2;
    const headDim = 4;
    const promptLen = 3;
    const totalSeqLen = 4; // prompt + 1 decoded token

    const fullQ = new Float32Array(totalSeqLen * numHeads * headDim);
    const fullK = new Float32Array(totalSeqLen * numKVHeads * headDim);
    const fullV = new Float32Array(totalSeqLen * numKVHeads * headDim);

    for (let i = 0; i < fullQ.length; i++) fullQ[i] = Math.sin(i * 0.11);
    for (let i = 0; i < fullK.length; i++) fullK[i] = Math.cos(i * 0.13);
    for (let i = 0; i < fullV.length; i++) fullV[i] = Math.sin(i * 0.17 + 0.5);

    // Full reference
    const fullOutput = cpuAttention(fullQ, fullK, fullV, totalSeqLen, numHeads, numKVHeads, headDim, true);

    const kvStride = numKVHeads * headDim;
    const qStride = numHeads * headDim;
    const cache = new CPUKVCache(1, numKVHeads, headDim, totalSeqLen);

    // Step 1: Prefill (process all prompt tokens at once)
    const promptQ = fullQ.subarray(0, promptLen * qStride);
    const promptK = fullK.subarray(0, promptLen * kvStride);
    const promptV = fullV.subarray(0, promptLen * kvStride);

    cache.append(0, promptK, promptV, promptLen);
    const prefillKvLen = cache.currentLength + promptLen;
    const prefillOutput = cpuCachedAttention(
      promptQ, cache.getK(0, prefillKvLen), cache.getV(0, prefillKvLen),
      promptLen, prefillKvLen,
      numHeads, numKVHeads, headDim, true,
    );
    cache.advance(promptLen);

    // Verify prefill output matches first promptLen rows of full output
    for (let i = 0; i < promptLen * qStride; i++) {
      expect(prefillOutput[i]).toBeCloseTo(fullOutput[i], 5);
    }

    // Step 2: Decode one token
    const decodeQ = fullQ.subarray(promptLen * qStride, (promptLen + 1) * qStride);
    const decodeK = fullK.subarray(promptLen * kvStride, (promptLen + 1) * kvStride);
    const decodeV = fullV.subarray(promptLen * kvStride, (promptLen + 1) * kvStride);

    cache.append(0, decodeK, decodeV, 1);
    const decodeKvLen = cache.currentLength + 1;
    const decodeOutput = cpuCachedAttention(
      decodeQ, cache.getK(0, decodeKvLen), cache.getV(0, decodeKvLen),
      1, decodeKvLen,
      numHeads, numKVHeads, headDim, true,
    );
    cache.advance(1);

    // Verify decode output matches last row of full output
    const lastRowStart = promptLen * qStride;
    for (let d = 0; d < qStride; d++) {
      expect(decodeOutput[d]).toBeCloseTo(fullOutput[lastRowStart + d], 5);
    }
  });
});

// ─── Cached attention GPU dispatch tests ────────────────────────

describe('cached attention GPU dispatch', () => {
  beforeEach(() => {
    setupGPUBufferUsage();
  });

  it('generateCachedAttentionScoreShader produces valid WGSL', () => {
    const shader = generateCachedAttentionScoreShader({ useF16: false, causal: false });
    expect(shader).toContain('queryLen');
    expect(shader).toContain('kvLen');
    expect(shader).toContain('var<storage, read> Q');
    expect(shader).toContain('var<storage, read> K');
    expect(shader).toContain('var<storage, read_write> scores');
  });

  it('generateCachedAttentionScoreShader includes causal mask with queryOffset', () => {
    const shader = generateCachedAttentionScoreShader({ useF16: false, causal: true });
    expect(shader).toContain('queryOffset');
    expect(shader).toContain('kvPos > queryOffset + queryPos');
  });

  it('generateCachedAttentionOutputShader produces valid WGSL', () => {
    const shader = generateCachedAttentionOutputShader({ useF16: false, causal: false });
    expect(shader).toContain('queryLen');
    expect(shader).toContain('kvLen');
    expect(shader).toContain('var<storage, read> attnWeights');
    expect(shader).toContain('var<storage, read> V');
  });

  it('f16 variants include enable f16 directive', () => {
    const scoreShader = generateCachedAttentionScoreShader({ useF16: true, causal: false });
    expect(scoreShader).toContain('enable f16;');
    expect(scoreShader).toContain('f16');

    const outputShader = generateCachedAttentionOutputShader({ useF16: true, causal: false });
    expect(outputShader).toContain('enable f16;');
  });

  it('computeCachedAttentionScoreWorkgroups is correct', () => {
    const wg = computeCachedAttentionScoreWorkgroups(1, 10, 4);
    expect(wg.x).toBe(1); // ceil(10/16) = 1
    expect(wg.y).toBe(1); // ceil(1/16) = 1
    expect(wg.z).toBe(4);
  });

  it('computeCachedAttentionOutputWorkgroups is correct', () => {
    const wg = computeCachedAttentionOutputWorkgroups(1, 4, 64);
    expect(wg.x).toBe(4); // ceil(64/16)
    expect(wg.y).toBe(1); // ceil(1/16)
    expect(wg.z).toBe(4);
  });

  it('createCachedAttentionScorePipeline calls device.createComputePipeline', () => {
    const { device } = createMockDevice();
    const pipeline = createCachedAttentionScorePipeline(device, { useF16: false, causal: true });
    expect(device.createShaderModule).toHaveBeenCalled();
    expect(device.createComputePipeline).toHaveBeenCalled();
    expect(pipeline).toBeDefined();
  });

  it('createCachedAttentionOutputPipeline calls device.createComputePipeline', () => {
    const { device } = createMockDevice();
    const pipeline = createCachedAttentionOutputPipeline(device, { useF16: false, causal: false });
    expect(device.createShaderModule).toHaveBeenCalled();
    expect(device.createComputePipeline).toHaveBeenCalled();
    expect(pipeline).toBeDefined();
  });

  it('dispatchCachedAttentionScore dispatches with correct params', () => {
    const { device, mocks } = createMockDevice();
    const mockBuffer = (label: string) => ({ label, destroy: vi.fn() }) as unknown as GPUBuffer;

    dispatchCachedAttentionScore({
      device,
      pipeline: mocks.pipeline,
      Q: mockBuffer('Q'),
      K: mockBuffer('K'),
      scores: mockBuffer('scores'),
      queryLen: 1,
      kvLen: 5,
      numHeads: 4,
      numKVHeads: 2,
      headDim: 8,
    });

    expect(device.queue.submit).toHaveBeenCalled();
    // Params buffer: 24 bytes (5 u32 + 1 f32)
    const createCalls = (device.createBuffer as ReturnType<typeof vi.fn>).mock.calls;
    const paramsBuf = createCalls.find((c: [{ label: string }]) => c[0].label === 'cached_attention_score_params');
    expect(paramsBuf).toBeDefined();
    expect(paramsBuf![0].size).toBe(24);
  });

  it('dispatchCachedAttentionOutput dispatches with correct params', () => {
    const { device, mocks } = createMockDevice();
    const mockBuffer = (label: string) => ({ label, destroy: vi.fn() }) as unknown as GPUBuffer;

    dispatchCachedAttentionOutput({
      device,
      pipeline: mocks.pipeline,
      attnWeights: mockBuffer('attnWeights'),
      V: mockBuffer('V'),
      output: mockBuffer('output'),
      queryLen: 1,
      kvLen: 5,
      numHeads: 4,
      numKVHeads: 2,
      headDim: 8,
    });

    expect(device.queue.submit).toHaveBeenCalled();
    const createCalls = (device.createBuffer as ReturnType<typeof vi.fn>).mock.calls;
    const paramsBuf = createCalls.find((c: [{ label: string }]) => c[0].label === 'cached_attention_output_params');
    expect(paramsBuf).toBeDefined();
    expect(paramsBuf![0].size).toBe(20);
  });

  it('dispatchCachedAttention orchestrates score, softmax, and output', () => {
    const { device, mocks } = createMockDevice();
    const mockBuffer = (label: string) => ({ label, destroy: vi.fn() }) as unknown as GPUBuffer;

    dispatchCachedAttention({
      device,
      scorePipeline: mocks.pipeline,
      softmaxPipeline: mocks.pipeline,
      outputPipeline: mocks.pipeline,
      Q: mockBuffer('Q'),
      K: mockBuffer('K'),
      V: mockBuffer('V'),
      output: mockBuffer('output'),
      queryLen: 1,
      kvLen: 8,
      numHeads: 2,
      numKVHeads: 2,
      headDim: 4,
    });

    // Should submit 3 times: score, softmax, output
    expect(device.queue.submit).toHaveBeenCalledTimes(3);

    // Should create 2 temp score buffers + params buffers
    const createCalls = (device.createBuffer as ReturnType<typeof vi.fn>).mock.calls;
    const scoresBuf = createCalls.find((c: [{ label: string }]) => c[0].label === 'cached_attention_scores_temp');
    expect(scoresBuf).toBeDefined();
    // Score buffer size: numHeads * queryLen * kvLen * 4 = 2 * 1 * 8 * 4 = 64
    expect(scoresBuf![0].size).toBe(64);
  });
});
