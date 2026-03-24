/** Metadata for a single tensor in a safetensors file */
export interface TensorMetadata {
  name: string;
  dtype: string;
  shape: number[];
  offsets: { start: number; end: number };
}

/** A manifest describing all tensors across one or more shard files */
export interface TensorManifest {
  tensors: Map<string, TensorMetadata>;
  shardFiles: Map<string, string>;
}

/** Maps layer names to their constituent tensor names */
export interface LayerPlan {
  [layerName: string]: string[];
}

/** Configuration for the preview or full model */
export interface ModelConfig {
  backend: 'transformers' | 'webllm' | 'webgpu';
  model: string;
  task?: string;
}

/** Top-level configuration for ProgressiveModel */
export interface ProgressiveModelConfig {
  task: 'feature-extraction' | 'text-classification' | 'zero-shot-classification' | 'text-generation';
  preview: ModelConfig;
  full: ModelConfig;
  cascade?: {
    strategy?: 'immediate' | 'graceful';
    architecture?: 'bert' | 'llama' | 'vit' | 'auto';
    concurrency?: number;
  };
}

/** Result returned from an inference call */
export interface InferenceResult {
  result: unknown;
  modelSource: 'preview' | 'full';
  downloadProgress: DownloadProgress;
}

/** Progress information for the full model download */
export interface DownloadProgress {
  percent: number;
  bytesLoaded: number;
  bytesTotal: number;
  layersReady: number;
  layersTotal: number;
}

/** Quality snapshot emitted after each progressive inference */
export interface QualitySnapshot {
  layersUsed: number;
  layersTotal: number;
  confidence: number;
  output: unknown;
}

/** Event map for ProgressiveModel (type alias needed for TypedEventEmitter constraint) */
export type ProgressiveModelEvents = {
  'download:progress': DownloadProgress;
  'layer:ready': { layer: string; tensors: Map<string, ArrayBuffer> };
  'cascade:preview-ready': void;
  'cascade:full-ready': void;
  'cascade:transition': { from: 'preview'; to: 'full' };
  'progressive:quality': QualitySnapshot;
};

/** Interface that all backend adapters must implement */
export interface BackendAdapter {
  readonly ready: boolean;
  load(config?: unknown): Promise<void>;
  embed(input: string): Promise<Float32Array>;
  classify(input: string): Promise<{ label: string; score: number }[]>;
  generate(
    input: string,
    options?: { maxTokens?: number; onToken?: (token: string) => void },
  ): Promise<string>;
  dispose(): Promise<void>;
}
