import type { BackendAdapter as IBackendAdapter, DownloadProgress } from '../types.js';
import { TypedEventEmitter } from '../events.js';
import type { ProgressiveLoader } from '../loader/progressive-loader.js';

/** Possible states of the cascade lifecycle */
export type CascadeState =
  | 'idle'
  | 'loading-preview'
  | 'preview-ready'
  | 'loading-full'
  | 'full-ready'
  | 'transitioned';

/** Events emitted by the CascadeOrchestrator */
export type CascadeOrchestratorEvents = {
  'cascade:preview-ready': void;
  'cascade:full-ready': void;
  'cascade:transition': { from: 'preview'; to: 'full' };
  'download:progress': DownloadProgress;
};

/** Strategy for transitioning from preview to full model */
export type CascadeStrategy = 'immediate' | 'graceful';

/**
 * Manages the preview model → full model lifecycle.
 *
 * State machine:
 *   idle → loading-preview → preview-ready → loading-full → full-ready → transitioned
 *
 * The orchestrator does NOT do inference — it delegates to the
 * appropriate adapter based on current state.
 */
export class CascadeOrchestrator {
  private _state: CascadeState = 'idle';
  private previewAdapter: IBackendAdapter;
  private fullAdapter: IBackendAdapter;
  private strategy: CascadeStrategy;
  private loader: ProgressiveLoader;
  private inFlightCount = 0;
  private drainResolve: (() => void) | null = null;
  private loaderComplete = false;
  private fullAdapterLoaded = false;

  readonly events = new TypedEventEmitter<CascadeOrchestratorEvents>();

  constructor(
    previewAdapter: IBackendAdapter,
    fullAdapter: IBackendAdapter,
    strategy: CascadeStrategy,
    loader: ProgressiveLoader,
  ) {
    this.previewAdapter = previewAdapter;
    this.fullAdapter = fullAdapter;
    this.strategy = strategy;
    this.loader = loader;
  }

  /** Current cascade state */
  get state(): CascadeState {
    return this._state;
  }

  /**
   * Begin loading the preview model and start the progressive
   * full-model download concurrently.
   */
  async start(): Promise<void> {
    this._state = 'loading-preview';

    // Wire up loader events
    this.loader.on('progress', (progress) => {
      this.events.emit('download:progress', progress);
    });

    this.loader.on('complete', () => {
      this.loaderComplete = true;
      this.tryTransitionToFull();
    });

    // Start preview model load and progressive download concurrently
    const previewPromise = this.previewAdapter.load().then(() => {
      // Only transition to preview-ready if we haven't jumped ahead
      if (this._state === 'loading-preview') {
        this._state = 'preview-ready';
        this.events.emit('cascade:preview-ready');
        // Now that preview is ready, start tracking full model loading
        this._state = 'loading-full';
      }
    });

    // Start progressive loader (fire and forget — errors handled via loader events)
    this.loader.load().catch(() => {
      // Errors are emitted via loader's error event; don't crash start()
    });

    // Also load the full adapter directly (standard Transformers.js / WebLLM path).
    this.fullAdapter.load().then(() => {
      this.fullAdapterLoaded = true;
      this.tryTransitionToFull();
    }).catch(() => {
      // Full adapter load failed; rely on progressive loader path
    });

    await previewPromise;
    // Loader and full adapter continue in the background
  }

  /**
   * Route an inference request to the appropriate adapter.
   * Throws if no adapter is ready yet.
   */
  async route(
    task: 'embed' | 'classify' | 'generate',
    input: string,
    options?: { maxTokens?: number; onToken?: (token: string) => void },
  ): Promise<unknown> {
    if (this._state === 'idle' || this._state === 'loading-preview') {
      throw new Error(`Cannot route inference in state '${this._state}': no model is ready`);
    }

    const useFullModel =
      this._state === 'full-ready' || this._state === 'transitioned';
    const adapter = useFullModel ? this.fullAdapter : this.previewAdapter;

    this.inFlightCount++;
    try {
      switch (task) {
        case 'embed':
          return await adapter.embed(input);
        case 'classify':
          return await adapter.classify(input);
        case 'generate':
          return await adapter.generate(input, options);
        default:
          throw new Error(`Unknown task: ${task}`);
      }
    } finally {
      this.inFlightCount--;
      // If we're draining and this was the last in-flight request, resolve
      if (this.inFlightCount === 0 && this.drainResolve) {
        this.drainResolve();
        this.drainResolve = null;
      }
    }
  }

  /**
   * Check if both conditions for full model readiness are met:
   * the loader has completed AND the full adapter has loaded.
   */
  private tryTransitionToFull(): void {
    if (this.loaderComplete && this.fullAdapterLoaded) {
      this.onFullModelReady();
    }
  }

  /**
   * Called when the full model download completes and the adapter is ready.
   */
  private onFullModelReady(): void {
    if (this._state === 'transitioned' || this._state === 'full-ready') {
      return; // Already transitioned
    }

    this._state = 'full-ready';
    this.events.emit('cascade:full-ready');

    if (this.strategy === 'immediate') {
      this.transition();
    } else {
      // Graceful: wait for in-flight requests to drain, then transition
      this.drainThenTransition();
    }
  }

  /**
   * Immediately transition to the full model.
   */
  private transition(): void {
    this._state = 'transitioned';
    this.events.emit('cascade:transition', { from: 'preview', to: 'full' });
  }

  /**
   * Wait for all in-flight preview requests to complete, then transition.
   * Always yields at least one microtask so `full-ready` is observable.
   */
  private async drainThenTransition(): Promise<void> {
    if (this.inFlightCount > 0) {
      // Wait for in-flight requests to drain
      await new Promise<void>((resolve) => {
        this.drainResolve = resolve;
      });
    }

    // Yield a microtask so full-ready state is observable before transition
    await Promise.resolve();
    this.transition();
  }
}
