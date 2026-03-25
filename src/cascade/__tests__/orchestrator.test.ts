import { describe, it, expect, vi, beforeEach } from 'vitest';
import { CascadeOrchestrator } from '../orchestrator.js';
import type { CascadeState } from '../orchestrator.js';
import type { BackendAdapter } from '../../types.js';

// ---------- helpers ----------

/** Creates a mock backend adapter with controllable behaviour */
function createMockAdapter(overrides: Partial<BackendAdapter> = {}): BackendAdapter {
  const adapter: BackendAdapter = {
    ready: false,
    load: vi.fn(async () => { adapter.ready = true; }),
    embed: vi.fn(async (_input: string) => new Float32Array([0.1, 0.2])),
    classify: vi.fn(async (_input: string) => [{ label: 'pos', score: 0.9 }]),
    generate: vi.fn(async (_input: string) => 'generated text'),
    dispose: vi.fn(async () => {}),
    ...overrides,
  };
  return adapter;
}

/** Creates a mock ProgressiveLoader with controllable events */
function createMockLoader() {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const listeners = new Map<string, Set<(data: any) => void>>();

  return {
    on: vi.fn((event: string, handler: (data: unknown) => void) => {
      if (!listeners.has(event)) listeners.set(event, new Set());
      listeners.get(event)!.add(handler);
    }),
    off: vi.fn(),
    load: vi.fn(async () => {}),
    abort: vi.fn(),
    getLoadedTensors: vi.fn(() => new Map()),
    isLayerReady: vi.fn(() => false),
    /** Test helper: fire an event on the mock loader */
    _emit(event: string, data?: unknown) {
      for (const handler of listeners.get(event) ?? []) {
        handler(data);
      }
    },
  };
}

// ---------- tests ----------

describe('CascadeOrchestrator', () => {
  let preview: BackendAdapter;
  let full: BackendAdapter;
  let loader: ReturnType<typeof createMockLoader>;

  // By default, the full adapter's load() never resolves — simulating a long
  // download. Tests that need it to complete call resolveFullLoad().
  let resolveFullLoad!: () => void;

  beforeEach(() => {
    preview = createMockAdapter();
    full = createMockAdapter({
      load: vi.fn(() => new Promise<void>((r) => { resolveFullLoad = () => { full.ready = true; r(); }; })),
    });
    loader = createMockLoader();
  });

  // ---- state transitions ----

  it('starts in idle state', () => {
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    expect(orch.state).toBe('idle');
  });

  it('transitions idle → loading-preview → preview-ready → loading-full on start()', async () => {
    const states: CascadeState[] = [];

    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);

    // Capture state after preview loads
    (preview.load as ReturnType<typeof vi.fn>).mockImplementation(async () => {
      states.push(orch.state); // should be 'loading-preview'
    });

    await orch.start();

    states.push(orch.state); // after start, should be 'loading-full'

    expect(states).toEqual(['loading-preview', 'loading-full']);
  });

  it('transitions to full-ready when loader completes', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'graceful', loader as never);

    // Make loader.load resolve but not fire complete until we tell it to
    loader.load.mockImplementation(async () => {
      // don't auto-complete — test will fire _emit manually
    });

    await orch.start();
    expect(orch.state).toBe('loading-full');

    // Both adapter load and loader complete are needed for transition
    resolveFullLoad();
    await Promise.resolve();
    loader._emit('complete');

    expect(orch.state).toBe('full-ready');
  });

  it('transitions to transitioned with immediate strategy when full model ready', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    await orch.start();

    resolveFullLoad();
    await Promise.resolve();
    loader._emit('complete');

    expect(orch.state).toBe('transitioned');
  });

  // ---- routing ----

  it('throws when routing in idle state', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    await expect(orch.route('embed', 'test')).rejects.toThrow(/no model is ready/);
  });

  it('throws when routing in loading-preview state', async () => {
    // Make preview load hang
    let resolvePreview!: () => void;
    (preview.load as ReturnType<typeof vi.fn>).mockImplementation(
      () => new Promise<void>((r) => { resolvePreview = r; }),
    );

    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    const startPromise = orch.start();

    expect(orch.state).toBe('loading-preview');
    await expect(orch.route('embed', 'test')).rejects.toThrow(/no model is ready/);

    resolvePreview();
    await startPromise;
  });

  it('routes to preview adapter in preview-ready / loading-full state', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    await orch.start();
    expect(orch.state).toBe('loading-full');

    const result = await orch.route('embed', 'hello');
    expect(preview.embed).toHaveBeenCalledWith('hello');
    expect(result).toEqual(new Float32Array([0.1, 0.2]));
    expect(full.embed).not.toHaveBeenCalled();
  });

  it('routes classify to preview adapter', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    await orch.start();

    const result = await orch.route('classify', 'text');
    expect(preview.classify).toHaveBeenCalledWith('text');
    expect(result).toEqual([{ label: 'pos', score: 0.9 }]);
  });

  it('routes generate to preview adapter with options', async () => {
    const onToken = vi.fn();
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    await orch.start();

    await orch.route('generate', 'prompt', { maxTokens: 10, onToken });
    expect(preview.generate).toHaveBeenCalledWith('prompt', { maxTokens: 10, onToken });
  });

  it('routes to full adapter after transition (immediate)', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    await orch.start();

    // Transition to full (both conditions needed)
    resolveFullLoad();
    await Promise.resolve();
    loader._emit('complete');
    expect(orch.state).toBe('transitioned');

    await orch.route('embed', 'query');
    expect(full.embed).toHaveBeenCalledWith('query');
    expect(preview.embed).not.toHaveBeenCalled();
  });

  it('routes to full adapter in full-ready state', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'graceful', loader as never);
    await orch.start();

    // Graceful: full-ready doesn't immediately transition, but routing still uses full
    resolveFullLoad();
    await Promise.resolve();
    loader._emit('complete');
    expect(orch.state).toBe('full-ready');

    await orch.route('embed', 'query');
    expect(full.embed).toHaveBeenCalledWith('query');
  });

  // ---- graceful drain ----

  it('graceful strategy waits for in-flight requests before transitioning', async () => {
    let resolvePreviewEmbed!: (v: Float32Array) => void;
    (preview.embed as ReturnType<typeof vi.fn>).mockImplementation(
      () => new Promise<Float32Array>((r) => { resolvePreviewEmbed = r; }),
    );

    const orch = new CascadeOrchestrator(preview, full, 'graceful', loader as never);
    await orch.start();

    // Start an in-flight request on the preview adapter
    const inflightPromise = orch.route('embed', 'in-flight');

    // Full model becomes ready while request is in-flight
    resolveFullLoad();
    await Promise.resolve();
    loader._emit('complete');
    expect(orch.state).toBe('full-ready'); // should NOT be transitioned yet

    // Resolve the in-flight request
    resolvePreviewEmbed(new Float32Array([0.5]));
    await inflightPromise;

    // After drain, should transition
    // Allow microtask queue to flush
    await new Promise((r) => setTimeout(r, 0));
    expect(orch.state).toBe('transitioned');
  });

  it('graceful strategy transitions immediately if no in-flight requests', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'graceful', loader as never);
    await orch.start();

    resolveFullLoad();
    await Promise.resolve();
    loader._emit('complete');

    // Allow microtask queue to flush
    await new Promise((r) => setTimeout(r, 0));
    expect(orch.state).toBe('transitioned');
  });

  // ---- events ----

  it('emits cascade:preview-ready event when preview model loads', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    const handler = vi.fn();
    orch.events.on('cascade:preview-ready', handler);

    await orch.start();

    expect(handler).toHaveBeenCalledTimes(1);
  });

  it('emits cascade:full-ready when full model download completes', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    const handler = vi.fn();
    orch.events.on('cascade:full-ready', handler);

    await orch.start();
    resolveFullLoad();
    await Promise.resolve();
    loader._emit('complete');

    expect(handler).toHaveBeenCalledTimes(1);
  });

  it('emits cascade:transition with correct payload', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    const handler = vi.fn();
    orch.events.on('cascade:transition', handler);

    await orch.start();
    resolveFullLoad();
    await Promise.resolve();
    loader._emit('complete');

    expect(handler).toHaveBeenCalledWith({ from: 'preview', to: 'full' });
  });

  it('forwards download:progress events from loader', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    const handler = vi.fn();
    orch.events.on('download:progress', handler);

    await orch.start();

    const progress = { percent: 50, bytesLoaded: 500, bytesTotal: 1000, layersReady: 2, layersTotal: 4 };
    loader._emit('progress', progress);

    expect(handler).toHaveBeenCalledWith(progress);
  });

  it('emits events in correct order during full lifecycle', async () => {
    const orch = new CascadeOrchestrator(preview, full, 'immediate', loader as never);
    const events: string[] = [];

    orch.events.on('cascade:preview-ready', () => events.push('preview-ready'));
    orch.events.on('cascade:full-ready', () => events.push('full-ready'));
    orch.events.on('cascade:transition', () => events.push('transition'));

    await orch.start();
    resolveFullLoad();
    await Promise.resolve();
    loader._emit('complete');

    expect(events).toEqual(['preview-ready', 'full-ready', 'transition']);
  });
});
