import { describe, it, expect, vi, beforeEach } from 'vitest';
import type { BackendAdapter, DownloadProgress } from '../types.js';

// ---------- mock adapters ----------

const mockPreviewAdapter: BackendAdapter = {
  ready: false,
  load: vi.fn(async () => {}),
  embed: vi.fn(async () => new Float32Array([0.1, 0.2])),
  classify: vi.fn(async () => [{ label: 'pos', score: 0.9 }]),
  generate: vi.fn(async () => 'preview text'),
  dispose: vi.fn(async () => {}),
};

const mockFullAdapter: BackendAdapter = {
  ready: false,
  load: vi.fn(async () => {}),
  embed: vi.fn(async () => new Float32Array([0.3, 0.4])),
  classify: vi.fn(async () => [{ label: 'neg', score: 0.8 }]),
  generate: vi.fn(async () => 'full text'),
  dispose: vi.fn(async () => {}),
};

const mockWebGPUAdapter: BackendAdapter & { layersReady: number; layersTotal: number; lastTokenProbability: number } = {
  ready: false,
  load: vi.fn(async () => {}),
  embed: vi.fn(async () => new Float32Array([0.5, 0.6])),
  classify: vi.fn(async () => [{ label: 'webgpu', score: 0.95 }]),
  generate: vi.fn(async () => 'webgpu text'),
  dispose: vi.fn(async () => {}),
  layersReady: 3,
  layersTotal: 12,
  lastTokenProbability: 0.75,
};

vi.mock('../adapters/transformers-adapter.js', () => ({
  TransformersAdapter: vi.fn(() => mockPreviewAdapter),
}));

vi.mock('../adapters/webllm-adapter.js', () => ({
  WebLLMAdapter: vi.fn(() => mockFullAdapter),
}));

vi.mock('../adapters/webgpu-adapter.js', () => ({
  WebGPUAdapter: vi.fn(() => mockWebGPUAdapter),
}));

let mockWebGPUAvailable = true;
vi.mock('../webgpu/device.js', () => ({
  isWebGPUAvailable: vi.fn(() => mockWebGPUAvailable),
}));

// ---------- mock loader ----------

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const loaderListeners = new Map<string, Set<(data: any) => void>>();
const mockLoaderAbort = vi.fn();
const mockLoaderLoad = vi.fn(async () => {});

vi.mock('../loader/progressive-loader.js', () => ({
  ProgressiveLoader: vi.fn(() => ({
    on: vi.fn((event: string, handler: (data: unknown) => void) => {
      if (!loaderListeners.has(event)) loaderListeners.set(event, new Set());
      loaderListeners.get(event)!.add(handler);
    }),
    off: vi.fn(),
    load: mockLoaderLoad,
    abort: mockLoaderAbort,
    getLoadedTensors: vi.fn(() => new Map()),
    isLayerReady: vi.fn(() => false),
  })),
}));

/** Test helper: fire an event on the mock loader */
function emitLoaderEvent(event: string, data?: unknown) {
  for (const handler of loaderListeners.get(event) ?? []) {
    handler(data);
  }
}

// ---------- mock orchestrator ----------

let orchestratorState = 'idle';
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const orchListeners = new Map<string, Set<(data: any) => void>>();
const mockOrchStart = vi.fn(async () => {
  orchestratorState = 'loading-full';
  // Simulate preview-ready event
  emitOrchEvent('cascade:preview-ready');
});
const mockOrchRoute = vi.fn(async (_task: string, _input: string) => {
  return new Float32Array([0.1, 0.2]);
});

function emitOrchEvent(event: string, data?: unknown) {
  for (const handler of orchListeners.get(event) ?? []) {
    handler(data);
  }
}

vi.mock('../cascade/orchestrator.js', () => ({
  CascadeOrchestrator: vi.fn(() => ({
    get state() {
      return orchestratorState;
    },
    events: {
      on: vi.fn((event: string, handler: (data: unknown) => void) => {
        if (!orchListeners.has(event)) orchListeners.set(event, new Set());
        orchListeners.get(event)!.add(handler);
      }),
      off: vi.fn(),
    },
    start: mockOrchStart,
    route: mockOrchRoute,
  })),
}));

// ---------- imports after mocks ----------

import { ProgressiveModel } from '../progressive-model.js';
import { TransformersAdapter } from '../adapters/transformers-adapter.js';
import { WebLLMAdapter } from '../adapters/webllm-adapter.js';
import { WebGPUAdapter } from '../adapters/webgpu-adapter.js';
import { ProgressiveLoader } from '../loader/progressive-loader.js';
import { CascadeOrchestrator } from '../cascade/orchestrator.js';

// ---------- helpers ----------

function createConfig(overrides = {}) {
  return {
    task: 'feature-extraction' as const,
    preview: {
      backend: 'transformers' as const,
      model: 'preview-model',
      task: 'feature-extraction',
    },
    full: {
      backend: 'webllm' as const,
      model: 'full-model',
    },
    cascade: {
      strategy: 'immediate' as const,
    },
    ...overrides,
  };
}

// ---------- tests ----------

describe('ProgressiveModel', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    loaderListeners.clear();
    orchListeners.clear();
    orchestratorState = 'idle';
    mockWebGPUAvailable = true;
    mockWebGPUAdapter.layersReady = 3;
    mockWebGPUAdapter.layersTotal = 12;
    mockWebGPUAdapter.lastTokenProbability = 0.75;
    mockOrchStart.mockImplementation(async () => {
      orchestratorState = 'loading-full';
    });
    mockOrchRoute.mockImplementation(async () => new Float32Array([0.1, 0.2]));
  });

  // ---- construction ----

  describe('constructor', () => {
    it('starts in idle state before load()', () => {
      const model = new ProgressiveModel(createConfig());
      expect(model.state).toBe('idle');
    });

    it('returns zero-progress before load()', () => {
      const model = new ProgressiveModel(createConfig());
      expect(model.downloadProgress).toEqual({
        percent: 0,
        bytesLoaded: 0,
        bytesTotal: 0,
        layersReady: 0,
        layersTotal: 0,
      });
    });
  });

  // ---- load() ----

  describe('load', () => {
    it('creates adapters from config', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();

      expect(TransformersAdapter).toHaveBeenCalledWith('preview-model', 'feature-extraction');
      expect(WebLLMAdapter).toHaveBeenCalledWith('full-model');
    });

    it('creates ProgressiveLoader with full model URL and options', async () => {
      const model = new ProgressiveModel(
        createConfig({
          cascade: { strategy: 'immediate', architecture: 'bert', concurrency: 8 },
        }),
      );
      await model.load();

      expect(ProgressiveLoader).toHaveBeenCalledWith('full-model', {
        architecture: 'bert',
        concurrency: 8,
      });
    });

    it('creates CascadeOrchestrator with adapters, strategy, and loader', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();

      expect(CascadeOrchestrator).toHaveBeenCalledWith(
        mockPreviewAdapter,
        mockFullAdapter,
        'immediate',
        expect.anything(), // the loader instance
      );
    });

    it('defaults strategy to immediate', async () => {
      const config = createConfig();
      delete (config as Record<string, unknown>).cascade;
      const model = new ProgressiveModel(config);
      await model.load();

      expect(CascadeOrchestrator).toHaveBeenCalledWith(
        expect.anything(),
        expect.anything(),
        'immediate',
        expect.anything(),
      );
    });

    it('calls orchestrator.start()', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();

      expect(mockOrchStart).toHaveBeenCalledTimes(1);
    });

    it('reflects orchestrator state after load()', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();

      expect(model.state).toBe('loading-full');
    });

    it('uses graceful strategy when configured', async () => {
      const model = new ProgressiveModel(
        createConfig({ cascade: { strategy: 'graceful' } }),
      );
      await model.load();

      expect(CascadeOrchestrator).toHaveBeenCalledWith(
        expect.anything(),
        expect.anything(),
        'graceful',
        expect.anything(),
      );
    });
  });

  // ---- inference delegation ----

  describe('embed', () => {
    it('delegates to orchestrator.route with embed task', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();

      const result = await model.embed('hello');

      expect(mockOrchRoute).toHaveBeenCalledWith('embed', 'hello');
      expect(result.result).toEqual(new Float32Array([0.1, 0.2]));
    });

    it('returns InferenceResult with modelSource preview when in loading-full state', async () => {
      orchestratorState = 'loading-full';
      const model = new ProgressiveModel(createConfig());
      await model.load();

      const result = await model.embed('test');
      expect(result.modelSource).toBe('preview');
    });

    it('returns InferenceResult with modelSource full when in full-ready state', async () => {
      mockOrchStart.mockImplementation(async () => {
        orchestratorState = 'full-ready';
      });
      const model = new ProgressiveModel(createConfig());
      await model.load();

      const result = await model.embed('test');
      expect(result.modelSource).toBe('full');
    });

    it('returns InferenceResult with modelSource full when in transitioned state', async () => {
      mockOrchStart.mockImplementation(async () => {
        orchestratorState = 'transitioned';
      });
      const model = new ProgressiveModel(createConfig());
      await model.load();

      const result = await model.embed('test');
      expect(result.modelSource).toBe('full');
    });

    it('includes downloadProgress in result', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();

      const result = await model.embed('test');
      expect(result.downloadProgress).toEqual({
        percent: 0,
        bytesLoaded: 0,
        bytesTotal: 0,
        layersReady: 0,
        layersTotal: 0,
      });
    });

    it('throws if not loaded', async () => {
      const model = new ProgressiveModel(createConfig());
      await expect(model.embed('test')).rejects.toThrow('not loaded');
    });
  });

  describe('classify', () => {
    it('delegates to orchestrator.route with classify task', async () => {
      mockOrchRoute.mockResolvedValue([{ label: 'pos', score: 0.9 }]);
      const model = new ProgressiveModel(createConfig());
      await model.load();

      const result = await model.classify('great');

      expect(mockOrchRoute).toHaveBeenCalledWith('classify', 'great');
      expect(result.result).toEqual([{ label: 'pos', score: 0.9 }]);
    });

    it('throws if not loaded', async () => {
      const model = new ProgressiveModel(createConfig());
      await expect(model.classify('test')).rejects.toThrow('not loaded');
    });
  });

  describe('generate', () => {
    it('delegates to orchestrator.route with generate task and options', async () => {
      mockOrchRoute.mockResolvedValue('generated text');
      const onToken = vi.fn();
      const model = new ProgressiveModel(createConfig());
      await model.load();

      const result = await model.generate('prompt', { maxTokens: 50, onToken });

      expect(mockOrchRoute).toHaveBeenCalledWith('generate', 'prompt', {
        maxTokens: 50,
        onToken,
      });
      expect(result.result).toBe('generated text');
    });

    it('works without options', async () => {
      mockOrchRoute.mockResolvedValue('text');
      const model = new ProgressiveModel(createConfig());
      await model.load();

      const result = await model.generate('prompt');
      expect(mockOrchRoute).toHaveBeenCalledWith('generate', 'prompt', undefined);
      expect(result.result).toBe('text');
    });

    it('throws if not loaded', async () => {
      const model = new ProgressiveModel(createConfig());
      await expect(model.generate('test')).rejects.toThrow('not loaded');
    });
  });

  // ---- event proxying ----

  describe('events', () => {
    it('forwards cascade:preview-ready from orchestrator', async () => {
      const model = new ProgressiveModel(createConfig());
      const handler = vi.fn();
      model.on('cascade:preview-ready', handler);

      await model.load();
      emitOrchEvent('cascade:preview-ready');

      expect(handler).toHaveBeenCalledTimes(1);
    });

    it('forwards cascade:full-ready from orchestrator', async () => {
      const model = new ProgressiveModel(createConfig());
      const handler = vi.fn();
      model.on('cascade:full-ready', handler);

      await model.load();
      emitOrchEvent('cascade:full-ready');

      expect(handler).toHaveBeenCalledTimes(1);
    });

    it('forwards cascade:transition from orchestrator with payload', async () => {
      const model = new ProgressiveModel(createConfig());
      const handler = vi.fn();
      model.on('cascade:transition', handler);

      await model.load();
      emitOrchEvent('cascade:transition', { from: 'preview', to: 'full' });

      expect(handler).toHaveBeenCalledWith({ from: 'preview', to: 'full' });
    });

    it('forwards download:progress from orchestrator and updates downloadProgress', async () => {
      const model = new ProgressiveModel(createConfig());
      const handler = vi.fn();
      model.on('download:progress', handler);

      await model.load();

      const progress: DownloadProgress = {
        percent: 42,
        bytesLoaded: 420,
        bytesTotal: 1000,
        layersReady: 2,
        layersTotal: 5,
      };
      emitOrchEvent('download:progress', progress);

      expect(handler).toHaveBeenCalledWith(progress);
      expect(model.downloadProgress).toEqual(progress);
    });

    it('forwards layer:ready from loader', async () => {
      const model = new ProgressiveModel(createConfig());
      const handler = vi.fn();
      model.on('layer:ready', handler);

      await model.load();

      const layerData = { layer: 'encoder.layer.0', tensors: new Map() };
      emitLoaderEvent('layer:ready', layerData);

      expect(handler).toHaveBeenCalledWith(layerData);
    });

    it('off() unsubscribes handler from events', async () => {
      const model = new ProgressiveModel(createConfig());
      const handler = vi.fn();
      model.on('cascade:preview-ready', handler);
      model.off('cascade:preview-ready', handler);

      await model.load();
      emitOrchEvent('cascade:preview-ready');

      // Handler was removed from the ProgressiveModel's emitter, so it should not fire
      expect(handler).not.toHaveBeenCalled();
    });

    it('downloadProgress returns a copy (not a reference)', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();

      const progress1 = model.downloadProgress;
      const progress2 = model.downloadProgress;

      expect(progress1).toEqual(progress2);
      expect(progress1).not.toBe(progress2);
    });
  });

  // ---- dispose ----

  describe('dispose', () => {
    it('aborts loader', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();
      await model.dispose();

      expect(mockLoaderAbort).toHaveBeenCalledTimes(1);
    });

    it('disposes both adapters', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();
      await model.dispose();

      expect(mockPreviewAdapter.dispose).toHaveBeenCalledTimes(1);
      expect(mockFullAdapter.dispose).toHaveBeenCalledTimes(1);
    });

    it('resets state to idle after dispose', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();
      expect(model.state).not.toBe('idle');

      await model.dispose();
      // After dispose, orchestrator is null, state getter returns 'idle'
      expect(model.state).toBe('idle');
    });

    it('throws on embed/classify/generate after dispose', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();
      await model.dispose();

      await expect(model.embed('test')).rejects.toThrow('not loaded');
      await expect(model.classify('test')).rejects.toThrow('not loaded');
      await expect(model.generate('test')).rejects.toThrow('not loaded');
    });

    it('is safe to call before load()', async () => {
      const model = new ProgressiveModel(createConfig());
      await expect(model.dispose()).resolves.not.toThrow();
    });
  });

  // ---- adapter creation ----

  describe('adapter creation', () => {
    it('creates TransformersAdapter for transformers backend', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();

      expect(TransformersAdapter).toHaveBeenCalledWith('preview-model', 'feature-extraction');
    });

    it('creates WebLLMAdapter for webllm backend', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();

      expect(WebLLMAdapter).toHaveBeenCalledWith('full-model');
    });

    it('throws for unknown backend', async () => {
      const config = createConfig({
        preview: { backend: 'unknown', model: 'model' },
      });
      const model = new ProgressiveModel(config);
      await expect(model.load()).rejects.toThrow('Unknown backend');
    });

    it('creates WebGPUAdapter for webgpu backend when WebGPU is available', async () => {
      mockWebGPUAvailable = true;
      const model = new ProgressiveModel(
        createConfig({
          full: { backend: 'webgpu' as const, model: 'webgpu-model', task: 'feature-extraction' },
        }),
      );
      await model.load();

      expect(WebGPUAdapter).toHaveBeenCalledWith({
        model: 'webgpu-model',
        task: 'feature-extraction',
        loader: expect.anything(),
      });
    });

    it('falls back to TransformersAdapter for webgpu backend when WebGPU is unavailable', async () => {
      mockWebGPUAvailable = false;
      const model = new ProgressiveModel(
        createConfig({
          full: { backend: 'webgpu' as const, model: 'webgpu-model', task: 'feature-extraction' },
        }),
      );
      await model.load();

      expect(WebGPUAdapter).not.toHaveBeenCalled();
      // TransformersAdapter called for preview (no options) and fallback full (with onProgress)
      expect(TransformersAdapter).toHaveBeenCalledTimes(2);
      expect(TransformersAdapter).toHaveBeenCalledWith('preview-model', 'feature-extraction');
      expect(TransformersAdapter).toHaveBeenCalledWith(
        'webgpu-model',
        'feature-extraction',
        expect.objectContaining({ onProgress: expect.any(Function) }),
      );
    });
  });

  // ---- webgpu backend integration ----

  describe('webgpu backend', () => {
    function createWebGPUConfig(overrides = {}) {
      return createConfig({
        full: { backend: 'webgpu' as const, model: 'webgpu-model', task: 'feature-extraction' },
        ...overrides,
      });
    }

    it('embed() works with webgpu backend', async () => {
      const model = new ProgressiveModel(createWebGPUConfig());
      await model.load();

      const result = await model.embed('test');

      expect(mockOrchRoute).toHaveBeenCalledWith('embed', 'test');
      expect(result.result).toEqual(new Float32Array([0.1, 0.2]));
    });

    it('classify() works with webgpu backend', async () => {
      mockOrchRoute.mockResolvedValue([{ label: 'pos', score: 0.9 }]);
      const model = new ProgressiveModel(
        createWebGPUConfig({
          task: 'text-classification' as const,
          full: { backend: 'webgpu' as const, model: 'webgpu-model', task: 'text-classification' },
        }),
      );
      await model.load();

      const result = await model.classify('great');

      expect(mockOrchRoute).toHaveBeenCalledWith('classify', 'great');
      expect(result.result).toEqual([{ label: 'pos', score: 0.9 }]);
    });

    it('generate() works with webgpu backend', async () => {
      mockOrchRoute.mockResolvedValue('generated text');
      const model = new ProgressiveModel(
        createWebGPUConfig({
          task: 'text-generation' as const,
          full: { backend: 'webgpu' as const, model: 'webgpu-model', task: 'text-generation' },
        }),
      );
      await model.load();

      const result = await model.generate('prompt');

      expect(mockOrchRoute).toHaveBeenCalledWith('generate', 'prompt', undefined);
      expect(result.result).toBe('generated text');
    });

    it('emits progressive:quality event after embed()', async () => {
      const model = new ProgressiveModel(createWebGPUConfig());
      const handler = vi.fn();
      model.on('progressive:quality', handler);

      await model.load();
      await model.embed('test');

      expect(handler).toHaveBeenCalledTimes(1);
      // Embedding task: first call has confidence 0 (no previous embedding to compare)
      expect(handler).toHaveBeenCalledWith({
        layersUsed: 3,
        layersTotal: 12,
        confidence: 0,
        output: new Float32Array([0.1, 0.2]),
      });
    });

    it('emits progressive:quality event after classify()', async () => {
      mockOrchRoute.mockResolvedValue([{ label: 'pos', score: 0.9 }]);
      const model = new ProgressiveModel(createWebGPUConfig({
        task: 'text-classification' as const,
        full: { backend: 'webgpu' as const, model: 'webgpu-model', task: 'text-classification' },
      }));
      const handler = vi.fn();
      model.on('progressive:quality', handler);

      await model.load();
      await model.classify('test');

      expect(handler).toHaveBeenCalledTimes(1);
      // Classification task: confidence = top class probability
      expect(handler).toHaveBeenCalledWith({
        layersUsed: 3,
        layersTotal: 12,
        confidence: 0.9,
        output: [{ label: 'pos', score: 0.9 }],
      });
    });

    it('emits progressive:quality event after generate()', async () => {
      mockOrchRoute.mockResolvedValue('gen text');
      const model = new ProgressiveModel(createWebGPUConfig({
        task: 'text-generation' as const,
        full: { backend: 'webgpu' as const, model: 'webgpu-model', task: 'text-generation' },
      }));
      const handler = vi.fn();
      model.on('progressive:quality', handler);

      await model.load();
      await model.generate('prompt');

      expect(handler).toHaveBeenCalledTimes(1);
      // Generation task: confidence = lastTokenProbability from adapter (0.75)
      expect(handler).toHaveBeenCalledWith({
        layersUsed: 3,
        layersTotal: 12,
        confidence: 0.75,
        output: 'gen text',
      });
    });

    it('does NOT emit progressive:quality for non-webgpu backends', async () => {
      const model = new ProgressiveModel(createConfig()); // webllm full backend
      const handler = vi.fn();
      model.on('progressive:quality', handler);

      await model.load();
      await model.embed('test');

      expect(handler).not.toHaveBeenCalled();
    });

    it('progressive:quality confidence reflects updated layer counts', async () => {
      const model = new ProgressiveModel(createWebGPUConfig());
      const handler = vi.fn();
      model.on('progressive:quality', handler);

      await model.load();

      // First call — embedding task, no previous → confidence 0
      await model.embed('test1');
      expect(handler).toHaveBeenNthCalledWith(1,
        expect.objectContaining({ layersUsed: 3, layersTotal: 12, confidence: 0 }),
      );

      // Second call — same output → cosine similarity ≈ 1.0 (identical embeddings)
      mockWebGPUAdapter.layersReady = 8;
      await model.embed('test2');
      const secondCall = handler.mock.calls[1][0];
      expect(secondCall.layersUsed).toBe(8);
      expect(secondCall.layersTotal).toBe(12);
      expect(secondCall.confidence).toBeCloseTo(1.0, 5);
    });

    it('forwards all existing events with webgpu backend', async () => {
      const model = new ProgressiveModel(createWebGPUConfig());
      const previewHandler = vi.fn();
      const fullHandler = vi.fn();
      const transitionHandler = vi.fn();
      const progressHandler = vi.fn();
      const layerHandler = vi.fn();

      model.on('cascade:preview-ready', previewHandler);
      model.on('cascade:full-ready', fullHandler);
      model.on('cascade:transition', transitionHandler);
      model.on('download:progress', progressHandler);
      model.on('layer:ready', layerHandler);

      await model.load();

      emitOrchEvent('cascade:preview-ready');
      emitOrchEvent('cascade:full-ready');
      emitOrchEvent('cascade:transition', { from: 'preview', to: 'full' });
      emitOrchEvent('download:progress', { percent: 50, bytesLoaded: 500, bytesTotal: 1000, layersReady: 6, layersTotal: 12 });
      emitLoaderEvent('layer:ready', { layer: 'block.0', tensors: new Map() });

      expect(previewHandler).toHaveBeenCalledTimes(1);
      expect(fullHandler).toHaveBeenCalledTimes(1);
      expect(transitionHandler).toHaveBeenCalledWith({ from: 'preview', to: 'full' });
      expect(progressHandler).toHaveBeenCalledTimes(1);
      expect(layerHandler).toHaveBeenCalledTimes(1);
    });

    it('handles zero layersTotal gracefully (confidence = 0)', async () => {
      mockWebGPUAdapter.layersReady = 0;
      mockWebGPUAdapter.layersTotal = 0;
      const model = new ProgressiveModel(createWebGPUConfig());
      const handler = vi.fn();
      model.on('progressive:quality', handler);

      await model.load();
      await model.embed('test');

      expect(handler).toHaveBeenCalledWith(
        expect.objectContaining({ layersUsed: 0, layersTotal: 0, confidence: 0 }),
      );
    });

    it('getQualityHistory() returns accumulated snapshots', async () => {
      const model = new ProgressiveModel(createWebGPUConfig());

      await model.load();

      expect(model.getQualityHistory()).toEqual([]);

      await model.embed('test1');
      await model.embed('test2');

      const history = model.getQualityHistory();
      expect(history).toHaveLength(2);
      expect(history[0].layersUsed).toBe(3);
      expect(history[1].layersUsed).toBe(3);
    });

    it('getQualityHistory() returns empty for non-webgpu backend', async () => {
      const model = new ProgressiveModel(createConfig());
      await model.load();
      await model.embed('test');

      expect(model.getQualityHistory()).toEqual([]);
    });

    it('dispose clears quality history', async () => {
      const model = new ProgressiveModel(createWebGPUConfig());
      await model.load();
      await model.embed('test');
      expect(model.getQualityHistory()).toHaveLength(1);

      await model.dispose();
      expect(model.getQualityHistory()).toEqual([]);
    });

    it('dispose cleans up webgpu state', async () => {
      const model = new ProgressiveModel(createWebGPUConfig());
      await model.load();

      await model.dispose();

      expect(mockWebGPUAdapter.dispose).toHaveBeenCalled();
      expect(model.state).toBe('idle');
    });
  });
});
