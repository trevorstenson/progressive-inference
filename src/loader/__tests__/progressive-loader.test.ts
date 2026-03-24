import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { ProgressiveLoader } from '../progressive-loader.js';
import type { TensorManifest, DownloadProgress, LayerPlan } from '../../types.js';

// Mock all sub-components
vi.mock('../safetensors-parser.js', () => ({
  fetchSafetensorsHeader: vi.fn(),
}));

vi.mock('../tensor-fetcher.js', () => ({
  TensorFetcher: vi.fn(),
}));

vi.mock('../cache-manager.js', () => ({
  TensorCacheManager: vi.fn(),
}));

vi.mock('../layer-scheduler.js', () => ({
  LayerScheduler: vi.fn(),
  createLayerPlan: vi.fn(),
}));

import { fetchSafetensorsHeader } from '../safetensors-parser.js';
import { TensorFetcher } from '../tensor-fetcher.js';
import { TensorCacheManager } from '../cache-manager.js';
import { LayerScheduler, createLayerPlan } from '../layer-scheduler.js';

const mockFetchHeader = vi.mocked(fetchSafetensorsHeader);
const mockTensorFetcherClass = vi.mocked(TensorFetcher);
const mockCacheManagerClass = vi.mocked(TensorCacheManager);
const mockLayerSchedulerClass = vi.mocked(LayerScheduler);
const mockCreateLayerPlan = vi.mocked(createLayerPlan);

/** Build a simple manifest for testing */
function buildManifest(tensors: Record<string, { start: number; end: number }>): TensorManifest {
  const tensorMap = new Map<string, { name: string; dtype: string; shape: number[]; offsets: { start: number; end: number } }>();
  for (const [name, offsets] of Object.entries(tensors)) {
    tensorMap.set(name, {
      name,
      dtype: 'F32',
      shape: [2, 3],
      offsets,
    });
  }
  return { tensors: tensorMap, shardFiles: new Map() };
}

/** Helper to create a mock async generator from an array of tensor results */
function createMockFetchTensors(results: { name: string; data: ArrayBuffer }[]) {
  return async function* () {
    for (const result of results) {
      yield result;
    }
  };
}

describe('ProgressiveLoader', () => {
  const MODEL_URL = 'https://example.com/model.safetensors';

  let mockManifest: TensorManifest;
  let mockPlan: LayerPlan;
  let mockCacheInstance: {
    get: ReturnType<typeof vi.fn>;
    put: ReturnType<typeof vi.fn>;
    has: ReturnType<typeof vi.fn>;
    getCachedTensorNames: ReturnType<typeof vi.fn>;
    clear: ReturnType<typeof vi.fn>;
  };

  beforeEach(() => {
    vi.clearAllMocks();

    // Default manifest: two layers, two tensors each
    mockManifest = buildManifest({
      'embeddings.weight': { start: 100, end: 200 },
      'encoder.layer.0.weight': { start: 200, end: 400 },
      'encoder.layer.1.weight': { start: 400, end: 600 },
      'classifier.weight': { start: 600, end: 700 },
    });

    mockPlan = {
      embeddings: ['embeddings.weight'],
      'encoder.layer.0': ['encoder.layer.0.weight'],
      'encoder.layer.1': ['encoder.layer.1.weight'],
      classifier: ['classifier.weight'],
    };

    // Setup fetchSafetensorsHeader mock
    mockFetchHeader.mockResolvedValue(mockManifest);

    // Setup createLayerPlan mock
    mockCreateLayerPlan.mockReturnValue(mockPlan);

    // Setup LayerScheduler mock
    mockLayerSchedulerClass.mockImplementation(() => ({
      getDownloadOrder: () => [
        ['embeddings.weight'],
        ['encoder.layer.0.weight'],
        ['classifier.weight'],
        ['encoder.layer.1.weight'],
      ],
      reprioritize: vi.fn(),
    }) as unknown as LayerScheduler);

    // Setup cache mock - default: nothing cached
    mockCacheInstance = {
      get: vi.fn().mockResolvedValue(null),
      put: vi.fn().mockResolvedValue(undefined),
      has: vi.fn().mockResolvedValue(false),
      getCachedTensorNames: vi.fn().mockResolvedValue([]),
      clear: vi.fn().mockResolvedValue(undefined),
    };
    mockCacheManagerClass.mockImplementation(() => mockCacheInstance as unknown as TensorCacheManager);

    // Setup TensorFetcher mock - default: returns all requested tensors
    mockTensorFetcherClass.mockImplementation((_url, _manifest, _options) => {
      const instance = {
        fetchTensors: vi.fn().mockImplementation(createMockFetchTensors(
          [
            { name: 'embeddings.weight', data: new ArrayBuffer(100) },
            { name: 'encoder.layer.0.weight', data: new ArrayBuffer(200) },
            { name: 'classifier.weight', data: new ArrayBuffer(100) },
            { name: 'encoder.layer.1.weight', data: new ArrayBuffer(200) },
          ],
        )),
      };
      return instance as unknown as TensorFetcher;
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('fetches header, creates plan, and downloads tensors', async () => {
    const loader = new ProgressiveLoader(MODEL_URL);
    await loader.load();

    expect(mockFetchHeader).toHaveBeenCalledWith(MODEL_URL, { signal: expect.any(AbortSignal) });
    expect(mockCreateLayerPlan).toHaveBeenCalledWith(mockManifest, 'auto');
    expect(mockTensorFetcherClass).toHaveBeenCalledOnce();

    // All tensors should be loaded
    const loaded = loader.getLoadedTensors();
    expect(loaded.size).toBe(4);
    expect(loaded.has('embeddings.weight')).toBe(true);
    expect(loaded.has('encoder.layer.0.weight')).toBe(true);
    expect(loaded.has('encoder.layer.1.weight')).toBe(true);
    expect(loaded.has('classifier.weight')).toBe(true);
  });

  it('respects architecture option', async () => {
    const loader = new ProgressiveLoader(MODEL_URL, { architecture: 'bert' });
    await loader.load();

    expect(mockCreateLayerPlan).toHaveBeenCalledWith(mockManifest, 'bert');
  });

  it('respects concurrency option', async () => {
    const loader = new ProgressiveLoader(MODEL_URL, { concurrency: 2 });
    await loader.load();

    expect(mockTensorFetcherClass).toHaveBeenCalledWith(
      MODEL_URL,
      mockManifest,
      expect.objectContaining({ concurrency: 2 }),
    );
  });

  it('emits progress events during download', async () => {
    const progressEvents: DownloadProgress[] = [];
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: false });
    loader.on('progress', (p) => progressEvents.push({ ...p }));

    await loader.load();

    // Should have received progress events
    expect(progressEvents.length).toBeGreaterThan(0);

    // Last progress event should be 100%
    const last = progressEvents[progressEvents.length - 1];
    expect(last.percent).toBe(100);
    expect(last.layersReady).toBe(4);
    expect(last.layersTotal).toBe(4);
  });

  it('emits layer:ready events as layers complete', async () => {
    const layerEvents: { layer: string; tensors: Map<string, ArrayBuffer> }[] = [];
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: false });
    loader.on('layer:ready', (e) => layerEvents.push(e));

    await loader.load();

    // All 4 layers should have emitted ready events
    expect(layerEvents.length).toBe(4);
    const layerNames = layerEvents.map((e) => e.layer);
    expect(layerNames).toContain('embeddings');
    expect(layerNames).toContain('encoder.layer.0');
    expect(layerNames).toContain('encoder.layer.1');
    expect(layerNames).toContain('classifier');
  });

  it('emits complete event when all tensors are downloaded', async () => {
    const completeFn = vi.fn();
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: false });
    loader.on('complete', completeFn);

    await loader.load();

    expect(completeFn).toHaveBeenCalledOnce();
  });

  it('emits error event and throws on failure', async () => {
    const error = new Error('Network failure');
    mockFetchHeader.mockRejectedValue(error);

    const errorFn = vi.fn();
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: false });
    loader.on('error', errorFn);

    await expect(loader.load()).rejects.toThrow('Network failure');
    expect(errorFn).toHaveBeenCalledWith(error);
  });

  it('isLayerReady returns correct status', async () => {
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: false });

    // Before load, nothing is ready
    expect(loader.isLayerReady('embeddings')).toBe(false);

    await loader.load();

    // After load, all layers should be ready
    expect(loader.isLayerReady('embeddings')).toBe(true);
    expect(loader.isLayerReady('encoder.layer.0')).toBe(true);
    expect(loader.isLayerReady('encoder.layer.1')).toBe(true);
    expect(loader.isLayerReady('classifier')).toBe(true);
    expect(loader.isLayerReady('nonexistent')).toBe(false);
  });

  it('getLoadedTensors returns a copy of loaded tensors', async () => {
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: false });
    await loader.load();

    const loaded = loader.getLoadedTensors();
    expect(loaded.size).toBe(4);

    // Should be a copy — modifying it shouldn't affect loader state
    loaded.delete('embeddings.weight');
    expect(loader.getLoadedTensors().size).toBe(4);
  });

  it('skips cached tensors and emits layer:ready for fully cached layers', async () => {
    // All tensors already cached
    mockCacheInstance.get.mockImplementation(async (_url: string, name: string) => {
      return new ArrayBuffer(100); // Return cached data for all tensors
    });

    const layerEvents: { layer: string }[] = [];
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: true });
    loader.on('layer:ready', (e) => layerEvents.push({ layer: e.layer }));

    await loader.load();

    // All layers should have been emitted as ready from cache
    expect(layerEvents.length).toBe(4);

    // TensorFetcher should NOT have been used (no tensors to fetch)
    // Since all tensors are cached, orderedFetchNames will be empty
    // and the fetcher block is skipped
    const fetcherInstance = mockTensorFetcherClass.mock.results[0];
    expect(fetcherInstance).toBeUndefined();
  });

  it('fetches only uncached tensors when some are cached', async () => {
    // Only embeddings.weight is cached
    mockCacheInstance.get.mockImplementation(async (_url: string, name: string) => {
      if (name === 'embeddings.weight') return new ArrayBuffer(100);
      return null;
    });

    // TensorFetcher should only get the uncached tensors
    const fetchedNames: string[] = [];
    mockTensorFetcherClass.mockImplementation((_url, _manifest, _options) => ({
      fetchTensors: vi.fn().mockImplementation((names: string[]) => {
        fetchedNames.push(...names);
        return createMockFetchTensors(
          names.map((n) => ({ name: n, data: new ArrayBuffer(100) })),
        )();
      }),
    }) as unknown as TensorFetcher);

    const loader = new ProgressiveLoader(MODEL_URL, { useCache: true });
    await loader.load();

    // Should not include the cached tensor
    expect(fetchedNames).not.toContain('embeddings.weight');
    expect(fetchedNames).toContain('encoder.layer.0.weight');
    expect(fetchedNames).toContain('encoder.layer.1.weight');
    expect(fetchedNames).toContain('classifier.weight');
  });

  it('caches newly downloaded tensors', async () => {
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: true });
    await loader.load();

    // Each downloaded tensor should have been cached
    expect(mockCacheInstance.put).toHaveBeenCalledTimes(4);
    expect(mockCacheInstance.put).toHaveBeenCalledWith(
      MODEL_URL,
      'embeddings.weight',
      expect.any(ArrayBuffer),
    );
  });

  it('does not use cache when useCache is false', async () => {
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: false });
    await loader.load();

    expect(mockCacheManagerClass).not.toHaveBeenCalled();
  });

  it('abort() cancels in-flight downloads', async () => {
    // Make the fetcher hang forever
    mockTensorFetcherClass.mockImplementation((_url, _manifest, options) => ({
      fetchTensors: vi.fn().mockImplementation(async function* () {
        // Check if already aborted
        options?.signal?.throwIfAborted();
        // Wait forever (will be aborted)
        await new Promise((_resolve, reject) => {
          options?.signal?.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'));
          });
        });
      }),
    }) as unknown as TensorFetcher);

    const loader = new ProgressiveLoader(MODEL_URL, { useCache: false });
    const errorFn = vi.fn();
    loader.on('error', errorFn);

    // Start loading and abort immediately
    const loadPromise = loader.load();
    loader.abort();

    await expect(loadPromise).rejects.toThrow();
    expect(errorFn).toHaveBeenCalledOnce();
  });

  it('respects external AbortSignal', async () => {
    const externalController = new AbortController();

    // Make fetcher check abort signal
    mockTensorFetcherClass.mockImplementation((_url, _manifest, options) => ({
      fetchTensors: vi.fn().mockImplementation(async function* () {
        options?.signal?.throwIfAborted();
        await new Promise((_resolve, reject) => {
          options?.signal?.addEventListener('abort', () => {
            reject(new DOMException('Aborted', 'AbortError'));
          });
        });
      }),
    }) as unknown as TensorFetcher);

    const loader = new ProgressiveLoader(MODEL_URL, {
      useCache: false,
      signal: externalController.signal,
    });

    const loadPromise = loader.load();
    externalController.abort();

    await expect(loadPromise).rejects.toThrow();
  });

  it('supports on/off for event listeners', async () => {
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: false });
    const handler = vi.fn();

    loader.on('complete', handler);
    await loader.load();
    expect(handler).toHaveBeenCalledOnce();

    // Reset and unsubscribe
    handler.mockClear();
    loader.off('complete', handler);

    // Re-create a fresh loader to test off works
    const loader2 = new ProgressiveLoader(MODEL_URL, { useCache: false });
    const handler2 = vi.fn();
    loader2.on('complete', handler2);
    loader2.off('complete', handler2);
    await loader2.load();
    expect(handler2).not.toHaveBeenCalled();
  });

  it('layer:ready events include tensor data', async () => {
    const layerEvents: { layer: string; tensors: Map<string, ArrayBuffer> }[] = [];
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: false });
    loader.on('layer:ready', (e) => layerEvents.push(e));

    await loader.load();

    const embeddingsEvent = layerEvents.find((e) => e.layer === 'embeddings');
    expect(embeddingsEvent).toBeDefined();
    expect(embeddingsEvent!.tensors.has('embeddings.weight')).toBe(true);
    expect(embeddingsEvent!.tensors.get('embeddings.weight')).toBeInstanceOf(ArrayBuffer);
  });

  it('progress events include correct bytesTotal', async () => {
    const progressEvents: DownloadProgress[] = [];
    const loader = new ProgressiveLoader(MODEL_URL, { useCache: false });
    loader.on('progress', (p) => progressEvents.push({ ...p }));

    await loader.load();

    // Total bytes: (200-100) + (400-200) + (600-400) + (700-600) = 100 + 200 + 200 + 100 = 600
    const last = progressEvents[progressEvents.length - 1];
    expect(last.bytesTotal).toBe(600);
  });
});
