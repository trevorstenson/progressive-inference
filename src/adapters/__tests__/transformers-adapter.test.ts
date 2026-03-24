import { describe, it, expect, vi, beforeEach } from 'vitest';

// Mock @huggingface/transformers
const mockPipelineFn = vi.fn();
const mockDispose = vi.fn();

vi.mock('@huggingface/transformers', () => ({
  pipeline: vi.fn(async () => {
    const fn = Object.assign(mockPipelineFn, { dispose: mockDispose });
    return fn;
  }),
}));

import { TransformersAdapter } from '../transformers-adapter.js';

describe('TransformersAdapter', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockPipelineFn.mockReset();
    mockDispose.mockReset();
  });

  describe('constructor', () => {
    it('stores model and task', () => {
      const adapter = new TransformersAdapter('my-model', 'text-classification');
      expect(adapter.model).toBe('my-model');
      expect(adapter.task).toBe('text-classification');
    });

    it('defaults task to feature-extraction', () => {
      const adapter = new TransformersAdapter('my-model');
      expect(adapter.task).toBe('feature-extraction');
    });

    it('is not ready before load', () => {
      const adapter = new TransformersAdapter('my-model');
      expect(adapter.ready).toBe(false);
    });
  });

  describe('load', () => {
    it('creates pipeline with correct task and model', async () => {
      const { pipeline } = await import('@huggingface/transformers');
      const adapter = new TransformersAdapter('my-model', 'text-classification');
      await adapter.load();

      expect(pipeline).toHaveBeenCalledWith('text-classification', 'my-model', {});
      expect(adapter.ready).toBe(true);
    });

    it('creates pipeline with default feature-extraction task', async () => {
      const { pipeline } = await import('@huggingface/transformers');
      const adapter = new TransformersAdapter('embed-model');
      await adapter.load();

      expect(pipeline).toHaveBeenCalledWith('feature-extraction', 'embed-model', {});
    });

    it('passes progress_callback when onProgress is provided', async () => {
      const { pipeline } = await import('@huggingface/transformers');
      const onProgress = vi.fn();
      const adapter = new TransformersAdapter('model', 'feature-extraction', { onProgress });
      await adapter.load();

      expect(pipeline).toHaveBeenCalledWith('feature-extraction', 'model', {
        progress_callback: onProgress,
      });
    });
  });

  describe('embed', () => {
    it('returns Float32Array from feature-extraction pipeline', async () => {
      const embeddingData = new Float32Array([0.1, 0.2, 0.3, 0.4]);
      mockPipelineFn.mockResolvedValue({ data: embeddingData });

      const adapter = new TransformersAdapter('embed-model', 'feature-extraction');
      await adapter.load();
      const result = await adapter.embed('hello world');

      expect(mockPipelineFn).toHaveBeenCalledWith('hello world', { pooling: 'mean', normalize: true });
      expect(result).toBeInstanceOf(Float32Array);
      expect(result.length).toBe(4);
      expect(result[0]).toBeCloseTo(0.1, 5);
      expect(result[1]).toBeCloseTo(0.2, 5);
      expect(result[2]).toBeCloseTo(0.3, 5);
      expect(result[3]).toBeCloseTo(0.4, 5);
    });

    it('throws if not loaded', async () => {
      const adapter = new TransformersAdapter('embed-model');
      await expect(adapter.embed('test')).rejects.toThrow('not loaded');
    });

    it('throws if task is not feature-extraction', async () => {
      const adapter = new TransformersAdapter('model', 'text-classification');
      await adapter.load();
      await expect(adapter.embed('test')).rejects.toThrow('not supported');
    });
  });

  describe('classify', () => {
    it('returns label/score pairs from text-classification pipeline', async () => {
      const classificationResult = [
        { label: 'POSITIVE', score: 0.95 },
        { label: 'NEGATIVE', score: 0.05 },
      ];
      mockPipelineFn.mockResolvedValue(classificationResult);

      const adapter = new TransformersAdapter('cls-model', 'text-classification');
      await adapter.load();
      const result = await adapter.classify('great movie');

      expect(mockPipelineFn).toHaveBeenCalledWith('great movie');
      expect(result).toEqual([
        { label: 'POSITIVE', score: 0.95 },
        { label: 'NEGATIVE', score: 0.05 },
      ]);
    });

    it('works with zero-shot-classification task', async () => {
      const results = [{ label: 'sports', score: 0.8 }];
      mockPipelineFn.mockResolvedValue(results);

      const adapter = new TransformersAdapter('zsc-model', 'zero-shot-classification');
      await adapter.load();
      const result = await adapter.classify('The team won the game');

      expect(result).toEqual([{ label: 'sports', score: 0.8 }]);
    });

    it('throws if not loaded', async () => {
      const adapter = new TransformersAdapter('model', 'text-classification');
      await expect(adapter.classify('test')).rejects.toThrow('not loaded');
    });

    it('throws if task is feature-extraction', async () => {
      const adapter = new TransformersAdapter('model', 'feature-extraction');
      await adapter.load();
      await expect(adapter.classify('test')).rejects.toThrow('not supported');
    });
  });

  describe('dispose', () => {
    it('calls pipeline dispose and resets ready state', async () => {
      const adapter = new TransformersAdapter('model');
      await adapter.load();
      expect(adapter.ready).toBe(true);

      await adapter.dispose();
      expect(mockDispose).toHaveBeenCalled();
      expect(adapter.ready).toBe(false);
    });

    it('is safe to call when not loaded', async () => {
      const adapter = new TransformersAdapter('model');
      await expect(adapter.dispose()).resolves.not.toThrow();
    });
  });

  describe('generate', () => {
    it('throws not supported (inherited from BackendAdapter)', async () => {
      const adapter = new TransformersAdapter('model');
      await adapter.load();
      await expect(adapter.generate('hello')).rejects.toThrow('not supported');
    });
  });
});
