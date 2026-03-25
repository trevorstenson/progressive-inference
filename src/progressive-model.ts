import type {
  ProgressiveModelConfig,
  ModelConfig,
  InferenceResult,
  DownloadProgress,
  ProgressiveModelEvents,
  QualitySnapshot,
  BackendAdapter as IBackendAdapter,
} from './types.js';
import { TypedEventEmitter, type EventHandler } from './events.js';
import { ProgressiveLoader } from './loader/progressive-loader.js';
import {
  CascadeOrchestrator,
  type CascadeState,
  type CascadeStrategy,
} from './cascade/orchestrator.js';
import { TransformersAdapter, type TransformersAdapterOptions } from './adapters/transformers-adapter.js';
import { WebLLMAdapter } from './adapters/webllm-adapter.js';
import { WebGPUAdapter, type WebGPUAdapterOptions } from './adapters/webgpu-adapter.js';
import { isWebGPUAvailable } from './webgpu/device.js';
import { QualityTracker, type QualityTask } from './webgpu/quality-tracker.js';

/**
 * Main public API for progressive-inference.js.
 *
 * Wraps cascade orchestration, progressive loading, and backend adapters
 * behind a simple embed / classify / generate interface.
 */
export class ProgressiveModel {
  private config: ProgressiveModelConfig;
  private orchestrator: CascadeOrchestrator | null = null;
  private loader: ProgressiveLoader | null = null;
  private previewAdapter: IBackendAdapter | null = null;
  private fullAdapter: IBackendAdapter | null = null;
  private _isWebGPUBackend = false;
  private qualityTracker: QualityTracker | null = null;
  private _downloadProgress: DownloadProgress = {
    percent: 0,
    bytesLoaded: 0,
    bytesTotal: 0,
    layersReady: 0,
    layersTotal: 0,
  };
  private readonly emitter = new TypedEventEmitter<ProgressiveModelEvents>();

  constructor(config: ProgressiveModelConfig) {
    this.config = config;
  }

  /** Current cascade state */
  get state(): CascadeState {
    return this.orchestrator?.state ?? 'idle';
  }

  /** Current full-model download progress */
  get downloadProgress(): DownloadProgress {
    return { ...this._downloadProgress };
  }

  /**
   * Initialize the cascade orchestrator, start preview + progressive
   * full model loading.
   */
  async load(): Promise<void> {
    // Create loader first — WebGPU adapter needs it during construction
    this.loader = new ProgressiveLoader(this.config.full.model, {
      architecture: this.config.cascade?.architecture ?? 'auto',
      concurrency: this.config.cascade?.concurrency,
    });

    this.previewAdapter = this.createAdapter(this.config.preview);
    // Track per-file progress from Transformers.js to compute aggregate %
    const fileProgress = new Map<string, number>();
    this.fullAdapter = this.createAdapter(this.config.full, {
      onProgress: (info) => {
        const file = info.file ?? '_default';
        if (info.status === 'initiate') {
          fileProgress.set(file, 0);
        } else if (info.status === 'progress' && typeof info.progress === 'number') {
          fileProgress.set(file, info.progress); // 0-100 per file
        } else if (info.status === 'done') {
          fileProgress.set(file, 100);
        }
        if (fileProgress.size > 0) {
          let sum = 0;
          for (const v of fileProgress.values()) sum += v;
          const aggregate = sum / (fileProgress.size * 100); // 0-1
          const dp: DownloadProgress = {
            percent: aggregate,
            bytesLoaded: 0,
            bytesTotal: 0,
            layersReady: 0,
            layersTotal: 0,
          };
          this._downloadProgress = dp;
          this.emitter.emit('download:progress', dp);
        }
      },
    });

    const strategy: CascadeStrategy =
      this.config.cascade?.strategy ?? 'immediate';

    this.orchestrator = new CascadeOrchestrator(
      this.previewAdapter,
      this.fullAdapter,
      strategy,
      this.loader,
    );

    // Forward orchestrator events
    this.orchestrator.events.on('cascade:preview-ready', () => {
      this.emitter.emit('cascade:preview-ready');
    });
    this.orchestrator.events.on('cascade:full-ready', () => {
      this.emitter.emit('cascade:full-ready');
    });
    this.orchestrator.events.on('cascade:transition', (data) => {
      this.emitter.emit('cascade:transition', data);
    });
    this.orchestrator.events.on('download:progress', (progress) => {
      this._downloadProgress = progress;
      this.emitter.emit('download:progress', progress);
    });

    // Forward loader layer:ready events
    this.loader.on('layer:ready', (data) => {
      this.emitter.emit('layer:ready', data);
    });

    await this.orchestrator.start();
  }

  /** Embed text — routed through the cascade orchestrator */
  async embed(text: string): Promise<InferenceResult> {
    this.ensureLoaded();
    const modelSource = this.currentModelSource();
    const result = await this.orchestrator!.route('embed', text);
    this.emitQualityIfWebGPU(result, 'embed');
    return { result, modelSource, downloadProgress: this.downloadProgress };
  }

  /** Classify text — routed through the cascade orchestrator */
  async classify(text: string): Promise<InferenceResult> {
    this.ensureLoaded();
    const modelSource = this.currentModelSource();
    const result = await this.orchestrator!.route('classify', text);
    this.emitQualityIfWebGPU(result, 'classify');
    return { result, modelSource, downloadProgress: this.downloadProgress };
  }

  /** Generate text — routed through the cascade orchestrator */
  async generate(
    prompt: string,
    options?: { maxTokens?: number; onToken?: (token: string) => void },
  ): Promise<InferenceResult> {
    this.ensureLoaded();
    const modelSource = this.currentModelSource();
    const result = await this.orchestrator!.route('generate', prompt, options);
    this.emitQualityIfWebGPU(result, 'generate');
    return { result, modelSource, downloadProgress: this.downloadProgress };
  }

  /** Subscribe to a ProgressiveModel event */
  on<K extends keyof ProgressiveModelEvents>(
    event: K,
    handler: EventHandler<ProgressiveModelEvents[K]>,
  ): void {
    this.emitter.on(event, handler);
  }

  /** Unsubscribe from a ProgressiveModel event */
  off<K extends keyof ProgressiveModelEvents>(
    event: K,
    handler: EventHandler<ProgressiveModelEvents[K]>,
  ): void {
    this.emitter.off(event, handler);
  }

  /** Abort downloads and dispose both adapters */
  async dispose(): Promise<void> {
    this.loader?.abort();
    await this.previewAdapter?.dispose();
    await this.fullAdapter?.dispose();
    this.orchestrator = null;
    this.loader = null;
    this.previewAdapter = null;
    this.fullAdapter = null;
    this._isWebGPUBackend = false;
    this.qualityTracker?.clear();
    this.qualityTracker = null;
  }

  /** Return the full quality snapshot history from this session */
  getQualityHistory(): QualitySnapshot[] {
    return this.qualityTracker?.getHistory() ?? [];
  }

  /** Emit progressive:quality event when the full adapter is a WebGPUAdapter */
  private emitQualityIfWebGPU(output: unknown, task?: 'embed' | 'classify' | 'generate'): void {
    if (this._isWebGPUBackend && this.fullAdapter && this.qualityTracker) {
      const adapter = this.fullAdapter as WebGPUAdapter;
      const layersUsed = adapter.layersReady;
      const layersTotal = adapter.layersTotal;
      const tokenProbability = task === 'generate' ? adapter.lastTokenProbability : undefined;
      const snapshot = this.qualityTracker.record({
        layersUsed,
        layersTotal,
        output,
        tokenProbability,
      });
      this.emitter.emit('progressive:quality', snapshot);
    }
  }

  private taskToQualityTask(): QualityTask {
    switch (this.config.task) {
      case 'text-generation':
        return 'generation';
      case 'text-classification':
      case 'zero-shot-classification':
        return 'classification';
      default:
        return 'embedding';
    }
  }

  private ensureLoaded(): void {
    if (!this.orchestrator) {
      throw new Error('Model not loaded. Call load() first.');
    }
  }

  private currentModelSource(): 'preview' | 'full' {
    const s = this.state;
    return s === 'full-ready' || s === 'transitioned' ? 'full' : 'preview';
  }

  private createAdapter(
    config: ModelConfig,
    transformersOptions?: TransformersAdapterOptions,
  ): IBackendAdapter {
    switch (config.backend) {
      case 'transformers':
        return transformersOptions
          ? new TransformersAdapter(config.model, config.task, transformersOptions)
          : new TransformersAdapter(config.model, config.task);
      case 'webllm':
        return new WebLLMAdapter(config.model);
      case 'webgpu':
        if (!isWebGPUAvailable()) {
          // Fallback to Transformers.js when WebGPU is not available
          return transformersOptions
            ? new TransformersAdapter(config.model, config.task, transformersOptions)
            : new TransformersAdapter(config.model, config.task);
        }
        this._isWebGPUBackend = true;
        this.qualityTracker = new QualityTracker(this.taskToQualityTask());
        return new WebGPUAdapter({
          model: config.model,
          task: (config.task ?? this.config.task) as WebGPUAdapterOptions['task'],
          loader: this.loader ?? undefined,
        });
      default:
        throw new Error(`Unknown backend: ${String((config as ModelConfig).backend)}`);
    }
  }
}
