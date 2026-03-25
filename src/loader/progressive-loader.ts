import type { TensorManifest, DownloadProgress, LayerPlan } from '../types.js';
import { fetchSafetensorsHeader } from './safetensors-parser.js';
import { TensorFetcher } from './tensor-fetcher.js';
import { TensorCacheManager } from './cache-manager.js';
import { LayerScheduler, createLayerPlan } from './layer-scheduler.js';

/**
 * Resolves a model identifier to a safetensors file URL.
 * Accepts model IDs ("Xenova/model-name") or full URLs.
 */
export function resolveSafetensorsUrl(modelUrl: string): string {
  if (modelUrl.includes('://')) {
    // Already a URL — replace filename with model.safetensors if it points to a specific file
    if (modelUrl.endsWith('.safetensors')) return modelUrl;
    const url = new URL(modelUrl);
    const pathParts = url.pathname.split('/');
    if (pathParts[pathParts.length - 1].includes('.')) {
      pathParts[pathParts.length - 1] = 'model.safetensors';
      url.pathname = pathParts.join('/');
      return url.toString();
    }
    return modelUrl;
  }
  return `https://huggingface.co/${modelUrl}/resolve/main/model.safetensors`;
}

/** Event map for ProgressiveLoader */
export interface ProgressiveLoaderEvents {
  progress: DownloadProgress;
  'layer:ready': { layer: string; tensors: Map<string, ArrayBuffer> };
  complete: void;
  error: Error;
}

/** Options for ProgressiveLoader */
export interface ProgressiveLoaderOptions {
  architecture?: 'bert' | 'llama' | 'vit' | 'auto';
  concurrency?: number;
  signal?: AbortSignal;
  useCache?: boolean;
}

type EventHandler<T> = (data: T) => void;

/**
 * Orchestrates the full progressive download pipeline:
 * header parsing → layer scheduling → tensor fetching → caching.
 */
export class ProgressiveLoader {
  private modelUrl: string;
  private architecture: 'bert' | 'llama' | 'vit' | 'auto';
  private concurrency: number;
  private useCache: boolean;
  private abortController: AbortController;
  private externalSignal?: AbortSignal;

  private loadedTensors = new Map<string, ArrayBuffer>();
  private readyLayers = new Set<string>();
  private plan: LayerPlan | null = null;
  private manifest: TensorManifest | null = null;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private listeners = new Map<string, Set<EventHandler<any>>>();

  constructor(modelUrl: string, options: ProgressiveLoaderOptions = {}) {
    this.modelUrl = modelUrl;
    this.architecture = options.architecture ?? 'auto';
    this.concurrency = options.concurrency ?? 4;
    this.useCache = options.useCache ?? true;
    this.abortController = new AbortController();
    this.externalSignal = options.signal;

    // Forward external abort to our controller
    if (this.externalSignal) {
      if (this.externalSignal.aborted) {
        this.abortController.abort();
      } else {
        this.externalSignal.addEventListener('abort', () => {
          this.abortController.abort();
        });
      }
    }
  }

  /** Subscribe to an event */
  on<K extends keyof ProgressiveLoaderEvents>(
    event: K,
    handler: EventHandler<ProgressiveLoaderEvents[K]>,
  ): void {
    if (!this.listeners.has(event)) {
      this.listeners.set(event, new Set());
    }
    this.listeners.get(event)!.add(handler);
  }

  /** Unsubscribe from an event */
  off<K extends keyof ProgressiveLoaderEvents>(
    event: K,
    handler: EventHandler<ProgressiveLoaderEvents[K]>,
  ): void {
    this.listeners.get(event)?.delete(handler);
  }

  /** Emit an event to all listeners */
  private emit<K extends keyof ProgressiveLoaderEvents>(
    event: K,
    data: ProgressiveLoaderEvents[K],
  ): void {
    const handlers = this.listeners.get(event);
    if (handlers) {
      for (const handler of handlers) {
        handler(data);
      }
    }
  }

  /**
   * Start the full progressive loading pipeline:
   * 1. Fetch safetensors header
   * 2. Create layer plan and scheduler
   * 3. Check cache for already-downloaded tensors
   * 4. Download remaining tensors in priority order
   * 5. Cache completed tensors
   */
  async load(): Promise<void> {
    try {
      const signal = this.abortController.signal;

      // Step 1: Fetch and parse the safetensors header
      const safetensorsUrl = resolveSafetensorsUrl(this.modelUrl);
      this.manifest = await fetchSafetensorsHeader(safetensorsUrl, { signal });

      // Step 2: Create layer plan and download schedule
      this.plan = createLayerPlan(this.manifest, this.architecture);
      const scheduler = new LayerScheduler(this.manifest, this.plan);
      const downloadOrder = scheduler.getDownloadOrder();

      // Flatten to get total tensor count for progress
      const allTensorNames = downloadOrder.flat();
      const totalTensors = allTensorNames.length;
      let totalBytes = 0;
      for (const name of allTensorNames) {
        const meta = this.manifest.tensors.get(name);
        if (meta) {
          totalBytes += meta.offsets.end - meta.offsets.start;
        }
      }

      const totalLayers = Object.keys(this.plan).length;
      let bytesLoaded = 0;

      // Step 3: Check cache and skip already-cached tensors
      const cache = this.useCache ? new TensorCacheManager() : null;
      const tensorsToFetch: string[] = [];

      if (cache) {
        for (const name of allTensorNames) {
          signal.throwIfAborted();
          const cached = await cache.get(this.modelUrl, name);
          if (cached) {
            this.loadedTensors.set(name, cached);
            const meta = this.manifest.tensors.get(name);
            if (meta) {
              bytesLoaded += meta.offsets.end - meta.offsets.start;
            }
          } else {
            tensorsToFetch.push(name);
          }
        }

        // Emit layer:ready immediately for fully cached layers
        for (const [layerName, layerTensors] of Object.entries(this.plan)) {
          if (this.isLayerReady(layerName)) {
            this.readyLayers.add(layerName);
            const tensorMap = new Map<string, ArrayBuffer>();
            for (const t of layerTensors) {
              const data = this.loadedTensors.get(t);
              if (data) tensorMap.set(t, data);
            }
            this.emit('layer:ready', { layer: layerName, tensors: tensorMap });
          }
        }

        // Emit initial progress if some tensors were cached
        if (bytesLoaded > 0) {
          this.emit('progress', {
            percent: totalBytes > 0 ? (bytesLoaded / totalBytes) * 100 : 100,
            bytesLoaded,
            bytesTotal: totalBytes,
            layersReady: this.readyLayers.size,
            layersTotal: totalLayers,
          });
        }
      } else {
        tensorsToFetch.push(...allTensorNames);
      }

      // Step 4: Download remaining tensors in priority order
      if (tensorsToFetch.length > 0) {
        // Build ordered fetch list respecting the tier ordering
        const orderedFetchNames: string[] = [];
        for (const tierGroup of downloadOrder) {
          for (const name of tierGroup) {
            if (tensorsToFetch.includes(name)) {
              orderedFetchNames.push(name);
            }
          }
        }

        const fetcher = new TensorFetcher(safetensorsUrl, this.manifest, {
          concurrency: this.concurrency,
          signal,
          onProgress: (progress) => {
            bytesLoaded += progress.bytesLoaded;
            this.emit('progress', {
              percent: totalBytes > 0 ? (bytesLoaded / totalBytes) * 100 : 100,
              bytesLoaded,
              bytesTotal: totalBytes,
              layersReady: this.readyLayers.size,
              layersTotal: totalLayers,
            });
          },
        });

        // Use the generator but track progress per-tensor to detect layer completion
        // We need to be careful: onProgress fires per-group, but we need per-tensor tracking.
        // The generator yields individual tensors, so we track layer readiness as tensors arrive.
        // Reset bytesLoaded tracking since onProgress will be cumulative from the fetcher
        const cachedBytes = bytesLoaded;
        bytesLoaded = 0;

        for await (const { name, data } of fetcher.fetchTensors(orderedFetchNames)) {
          this.loadedTensors.set(name, data);

          // Cache the tensor
          if (cache) {
            // Fire and forget — don't block the pipeline on cache writes
            cache.put(this.modelUrl, name, data).catch(() => {});
          }

          // Recalculate bytesLoaded from the fetcher's progress
          const meta = this.manifest.tensors.get(name);
          if (meta) {
            bytesLoaded += meta.offsets.end - meta.offsets.start;
          }

          // Check if any new layers are now complete
          for (const [layerName, layerTensors] of Object.entries(this.plan!)) {
            if (!this.readyLayers.has(layerName) && this.isLayerReady(layerName)) {
              this.readyLayers.add(layerName);
              const tensorMap = new Map<string, ArrayBuffer>();
              for (const t of layerTensors) {
                const d = this.loadedTensors.get(t);
                if (d) tensorMap.set(t, d);
              }
              this.emit('layer:ready', { layer: layerName, tensors: tensorMap });

              // Update progress with new layer count
              this.emit('progress', {
                percent: totalBytes > 0 ? ((cachedBytes + bytesLoaded) / totalBytes) * 100 : 100,
                bytesLoaded: cachedBytes + bytesLoaded,
                bytesTotal: totalBytes,
                layersReady: this.readyLayers.size,
                layersTotal: totalLayers,
              });
            }
          }
        }
      }

      // All done
      this.emit('progress', {
        percent: 100,
        bytesLoaded: totalBytes,
        bytesTotal: totalBytes,
        layersReady: totalLayers,
        layersTotal: totalLayers,
      });
      this.emit('complete', undefined as unknown as void);
    } catch (error) {
      this.emit('error', error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  /** Returns all tensors downloaded so far */
  getLoadedTensors(): Map<string, ArrayBuffer> {
    return new Map(this.loadedTensors);
  }

  /** Checks if all tensors for a layer have been downloaded */
  isLayerReady(layerName: string): boolean {
    if (!this.plan) return false;
    const layerTensors = this.plan[layerName];
    if (!layerTensors) return false;
    return layerTensors.every((t) => this.loadedTensors.has(t));
  }

  /** Cancel all in-flight downloads */
  abort(): void {
    this.abortController.abort();
  }
}
