export type {
  TensorMetadata,
  TensorManifest,
  LayerPlan,
  ModelConfig,
  ProgressiveModelConfig,
  InferenceResult,
  DownloadProgress,
  QualitySnapshot,
  ProgressiveModelEvents,
  BackendAdapter as BackendAdapterInterface,
} from './types.js';

export { TypedEventEmitter } from './events.js';
export { BackendAdapter } from './adapters/base.js';

export {
  parseSafetensorsHeader,
  fetchSafetensorsHeader,
  parseShardedIndex,
} from './loader/safetensors-parser.js';

export { TensorFetcher } from './loader/tensor-fetcher.js';
export type { TensorFetchProgress, TensorFetcherOptions } from './loader/tensor-fetcher.js';

export { TensorCacheManager } from './loader/cache-manager.js';

export { LayerScheduler, createLayerPlan } from './loader/layer-scheduler.js';

export {
  resolveConfigUrl,
  normalizeConfig,
  fetchModelConfig,
  parseModelConfig,
  detectArchitectureInfo,
  detectFamily,
  detectNormType,
  detectActivation,
  detectAttentionType,
} from './loader/model-config.js';
export type {
  HuggingFaceConfig,
  ModelArchitectureInfo,
  ParsedModelConfig,
} from './loader/model-config.js';

export {
  Tokenizer,
  resolveTokenizerUrl,
  resolveTokenizerConfigUrl,
  bytesToUnicode,
  unicodeToBytes,
  applyBpeMerges,
  wordPieceTokenize,
  bertPreTokenize,
  TOKENIZER_DOWNLOAD_TIER,
} from './loader/tokenizer.js';
export type { TokenizerJSON, TokenizerConfigJSON } from './loader/tokenizer.js';

export { ProgressiveLoader } from './loader/progressive-loader.js';
export type { ProgressiveLoaderEvents, ProgressiveLoaderOptions } from './loader/progressive-loader.js';

export { CascadeOrchestrator } from './cascade/orchestrator.js';
export type { CascadeState, CascadeOrchestratorEvents, CascadeStrategy } from './cascade/orchestrator.js';

export { TransformersAdapter } from './adapters/transformers-adapter.js';
export { WebLLMAdapter } from './adapters/webllm-adapter.js';
export { WebGPUAdapter } from './adapters/webgpu-adapter.js';
export type { WebGPUAdapterOptions } from './adapters/webgpu-adapter.js';

export { ProgressiveModel } from './progressive-model.js';

export { type EventHandler } from './events.js';

export { isWebGPUAvailable, initWebGPUDevice, WebGPUNotAvailableError } from './webgpu/device.js';
export type { WebGPUCapabilities, WebGPUDeviceResult } from './webgpu/device.js';

export { GPUBufferManager } from './webgpu/buffer-manager.js';
export type { TensorBufferInfo } from './webgpu/buffer-manager.js';

export {
  generateMatmulShader,
  createMatmulPipeline,
  computeMatmulWorkgroups,
  dispatchMatmul,
  cpuMatmul,
  MATMUL_TILE_SIZE,
} from './webgpu/kernels/matmul.js';
export type { MatmulPipelineOptions, MatmulDispatchParams } from './webgpu/kernels/matmul.js';

export {
  generateSoftmaxShader,
  createSoftmaxPipeline,
  computeSoftmaxWorkgroups,
  dispatchSoftmax,
  cpuSoftmax,
  SOFTMAX_WORKGROUP_SIZE,
} from './webgpu/kernels/softmax.js';
export type { SoftmaxPipelineOptions, SoftmaxDispatchParams } from './webgpu/kernels/softmax.js';

export {
  generateLayerNormShader,
  createLayerNormPipeline,
  computeLayerNormWorkgroups,
  dispatchLayerNorm,
  cpuLayerNorm,
  cpuRmsNorm,
  LAYERNORM_WORKGROUP_SIZE,
} from './webgpu/kernels/layernorm.js';
export type { NormType, LayerNormPipelineOptions, LayerNormDispatchParams } from './webgpu/kernels/layernorm.js';

export {
  generateRopeShader,
  createRopePipeline,
  computeRopeWorkgroups,
  dispatchRope,
  cpuRope,
  ROPE_WORKGROUP_SIZE,
} from './webgpu/kernels/rope.js';
export type { RopePipelineOptions, RopeDispatchParams } from './webgpu/kernels/rope.js';

export {
  generateAttentionScoreShader,
  generateAttentionOutputShader,
  createAttentionScorePipeline,
  createAttentionOutputPipeline,
  computeAttentionScoreWorkgroups,
  computeAttentionOutputWorkgroups,
  dispatchAttentionScore,
  dispatchAttentionOutput,
  dispatchAttention,
  cpuAttention,
  ATTENTION_TILE_SIZE,
  generateCachedAttentionScoreShader,
  generateCachedAttentionOutputShader,
  createCachedAttentionScorePipeline,
  createCachedAttentionOutputPipeline,
  computeCachedAttentionScoreWorkgroups,
  computeCachedAttentionOutputWorkgroups,
  dispatchCachedAttentionScore,
  dispatchCachedAttentionOutput,
  dispatchCachedAttention,
  cpuCachedAttention,
} from './webgpu/kernels/attention.js';
export type {
  AttentionPipelineOptions,
  AttentionScoreDispatchParams,
  AttentionOutputDispatchParams,
  AttentionDispatchParams,
  CachedAttentionScoreDispatchParams,
  CachedAttentionOutputDispatchParams,
  CachedAttentionDispatchParams,
} from './webgpu/kernels/attention.js';

export {
  generateGeluShader,
  createGeluPipeline,
  dispatchGelu,
  cpuGelu,
  generateSiluShader,
  createSiluPipeline,
  dispatchSilu,
  cpuSilu,
  generateAddShader,
  createAddPipeline,
  dispatchAdd,
  cpuAdd,
  generateMulShader,
  createMulPipeline,
  dispatchMul,
  cpuMul,
  computeElementWiseWorkgroups,
  ELEMENTWISE_WORKGROUP_SIZE,
} from './webgpu/kernels/activations.js';
export type {
  ElementWisePipelineOptions,
  UnaryDispatchParams,
  BinaryDispatchParams,
} from './webgpu/kernels/activations.js';

export {
  TransformerBlock,
  getBlockWeightMapping,
  resolveBlockWeights,
  cpuTransformerBlockForward,
  cpuTransformerBlockForwardWithCache,
} from './webgpu/transformer-block.js';
export type {
  TransformerBlockConfig,
  TransformerBlockWeights,
  WeightMappingKey,
} from './webgpu/transformer-block.js';

export {
  generateEmbeddingShader,
  createEmbeddingPipeline,
  computeEmbeddingWorkgroups,
  dispatchEmbedding,
  cpuEmbedding,
  EMBEDDING_WORKGROUP_SIZE,
} from './webgpu/kernels/embedding.js';
export type { EmbeddingPipelineOptions, EmbeddingDispatchParams } from './webgpu/kernels/embedding.js';

export {
  EarlyExitHead,
  generateMeanPoolShader,
  generateClsPoolShader,
  generateL2NormalizeShader,
  generateScaleShader,
  createMeanPoolPipeline,
  createClsPoolPipeline,
  createL2NormalizePipeline,
  createScalePipeline,
  dispatchMeanPool,
  dispatchClsPool,
  dispatchL2Normalize,
  dispatchScale,
  cpuMeanPool,
  cpuClsPool,
  cpuL2Normalize,
  cpuScale,
  cpuEarlyExitForward,
  POOL_WORKGROUP_SIZE,
} from './webgpu/early-exit-head.js';
export type {
  EarlyExitTask,
  PoolingStrategy,
  EarlyExitHeadConfig,
  EarlyExitHeadWeights,
  MeanPoolDispatchParams,
  ClsPoolDispatchParams,
  L2NormalizeDispatchParams,
  ScaleDispatchParams,
} from './webgpu/early-exit-head.js';

export {
  ProgressivePipeline,
  cpuProgressivePipelineForward,
} from './webgpu/progressive-pipeline.js';
export type { ProgressivePipelineResult } from './webgpu/progressive-pipeline.js';

export { KVCache, CPUKVCache } from './webgpu/kv-cache.js';
export type { KVCacheConfig } from './webgpu/kv-cache.js';

export { QualityTracker, cosineSimilarity } from './webgpu/quality-tracker.js';
export type { QualityTask, QualityRecordOptions } from './webgpu/quality-tracker.js';

export {
  applyTemperature,
  applyRepetitionPenalty,
  softmax as cpuSoftmaxSampling,
  greedyDecode,
  applyTopK,
  applyTopP,
  multinomialSample,
  sampleToken,
} from './webgpu/sampling.js';
export type { SamplingConfig, SamplingResult } from './webgpu/sampling.js';

export {
  parseSafetensorsWithData,
  buildSafetensors,
  float32ToFloat16Buffer,
  float16BitsToFloat32,
  dtypeByteSize,
} from './tools/safetensors-writer.js';
export type { WritableTensor } from './tools/safetensors-writer.js';

export {
  detectLayerSkipCheckpoint,
  detectArchitectureFamily,
  getEarlyExitSourceTensors,
  convertToEarlyExit,
  formatConvertStats,
} from './tools/early-exit-converter.js';
export type {
  ConvertOptions,
  ConvertResult,
  ConvertStats,
  EarlyExitSourceTensors,
} from './tools/early-exit-converter.js';
