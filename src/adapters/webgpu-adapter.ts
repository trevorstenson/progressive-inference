/**
 * WebGPU backend adapter that implements BackendAdapter for the progressive
 * WebGPU inference engine. Integrates with ProgressiveLoader to upload
 * weights to GPU as they arrive, and runs inference through the progressive
 * pipeline with whatever layers are available.
 */

import { BackendAdapter } from './base.js';
import { initWebGPUDevice, type WebGPUCapabilities } from '../webgpu/device.js';
import { GPUBufferManager } from '../webgpu/buffer-manager.js';
import {
  TransformerBlock,
  getBlockWeightMapping,
  resolveBlockWeights,
  type TransformerBlockConfig,
} from '../webgpu/transformer-block.js';
import {
  EarlyExitHead,
  type EarlyExitHeadConfig,
  type EarlyExitHeadWeights,
  type EarlyExitTask,
} from '../webgpu/early-exit-head.js';
import { ProgressivePipeline } from '../webgpu/progressive-pipeline.js';
import { createEmbeddingPipeline, dispatchEmbedding } from '../webgpu/kernels/embedding.js';
import { fetchModelConfig, type ParsedModelConfig } from '../loader/model-config.js';
import { Tokenizer } from '../loader/tokenizer.js';
import type { ProgressiveLoader } from '../loader/progressive-loader.js';
import { sampleToken, type SamplingConfig } from '../webgpu/sampling.js';

// ─── Options ─────────────────────────────────────────────────────────

export interface WebGPUAdapterOptions {
  /** Model identifier (HuggingFace model ID or URL) */
  model: string;
  /** Task type determines inference behavior */
  task?: 'feature-extraction' | 'text-classification' | 'text-generation';
  /** ProgressiveLoader to subscribe to layer:ready events */
  loader?: ProgressiveLoader;
  /** Number of classification labels (default: 2) */
  numLabels?: number;
  /** Classification label names */
  labels?: string[];
}

// ─── Tensor name prefix stripping ─────────────────────────────────────

/** Known model-specific prefixes that should be stripped from tensor names */
const MODEL_PREFIXES = ['distilbert.', 'bert.', 'roberta.'];

function stripModelPrefix(name: string): string {
  for (const prefix of MODEL_PREFIXES) {
    if (name.startsWith(prefix)) {
      return name.slice(prefix.length);
    }
  }
  return name;
}

// ─── Embedding tensor name mapping ────────────────────────────────────

type ArchFamily = 'llama' | 'bert' | 'distilbert';

function getEmbeddingTensorName(arch: ArchFamily): string {
  return arch === 'llama' ? 'model.embed_tokens.weight' : 'embeddings.word_embeddings.weight';
}

function getPositionEmbeddingTensorName(arch: ArchFamily): string | undefined {
  return arch !== 'llama' ? 'embeddings.position_embeddings.weight' : undefined;
}

function getFinalNormTensorNames(arch: ArchFamily): { weight: string; bias?: string } {
  if (arch === 'llama') {
    return { weight: 'model.norm.weight' };
  }
  return { weight: 'embeddings.LayerNorm.weight', bias: 'embeddings.LayerNorm.bias' };
}

function getLMHeadTensorName(): string {
  return 'lm_head.weight';
}

function getClassifierTensorNames(): { weight: string; bias: string } {
  return { weight: 'classifier.weight', bias: 'classifier.bias' };
}

// ─── WebGPUAdapter class ─────────────────────────────────────────────

export class WebGPUAdapter extends BackendAdapter {
  readonly model: string;

  private task: 'feature-extraction' | 'text-classification' | 'text-generation';
  private loader?: ProgressiveLoader;
  private numLabels: number;
  private labels?: string[];

  private device: GPUDevice | null = null;
  private capabilities: WebGPUCapabilities | null = null;
  private bufferManager: GPUBufferManager | null = null;
  private modelConfig: ParsedModelConfig | null = null;
  private tokenizer: Tokenizer | null = null;
  private pipeline: ProgressivePipeline | null = null;
  private earlyExitHead: EarlyExitHead | null = null;
  private blocks: (TransformerBlock | null)[] = [];
  private blockConfig: TransformerBlockConfig | null = null;

  private embeddingPipeline: GPUComputePipeline | null = null;

  private _layersReady = 0;
  private _layersTotal = 0;
  private _lastTokenProbability = 0;

  /** Number of contiguous transformer blocks ready for inference */
  get layersReady(): number {
    return this._layersReady;
  }

  /** Total number of transformer layers in the model */
  get layersTotal(): number {
    return this._layersTotal;
  }

  /** Probability of the last sampled token (text generation only) */
  get lastTokenProbability(): number {
    return this._lastTokenProbability;
  }

  constructor(options: WebGPUAdapterOptions) {
    super();
    this.model = options.model;
    this.task = options.task ?? 'feature-extraction';
    this.loader = options.loader;
    this.numLabels = options.numLabels ?? 2;
    this.labels = options.labels;
  }

  /**
   * Initialize the WebGPU device, fetch model config + tokenizer,
   * set up the progressive pipeline, and subscribe to loader events.
   */
  async load(): Promise<void> {
    // Subscribe to loader events IMMEDIATELY before any async work, to avoid
    // missing events that fire while we set up the GPU device / fetch config.
    // Buffer received layer data until the buffer manager is ready.
    const pendingLayers: { layer: string; tensors: Map<string, ArrayBuffer> }[] = [];
    let loaderError: Error | null = null;
    let loaderComplete = false;

    if (this.loader) {
      this.loader.on('layer:ready', (data) => {
        if (this.bufferManager) {
          this.onLayerReady(data);
        } else {
          pendingLayers.push(data);
        }
      });
      this.loader.on('error', (err) => { loaderError = err; });
      this.loader.on('complete', () => { loaderComplete = true; });
    }

    // 1. Initialize WebGPU device
    const { device, capabilities } = await initWebGPUDevice();
    this.device = device;
    this.capabilities = capabilities;

    // 2. Fetch model config and tokenizer in parallel
    const [modelConfig, tokenizer] = await Promise.all([
      fetchModelConfig(this.model),
      Tokenizer.fromPretrained(this.model),
    ]);
    this.modelConfig = modelConfig;
    this.tokenizer = tokenizer;

    // 3. Create buffer manager
    this.bufferManager = new GPUBufferManager(device);

    // 4. Derive architecture settings
    const arch = this.archFamily();
    const numLayers = modelConfig.numHiddenLayers;
    this._layersTotal = numLayers;
    // F16 requires converting F32 safetensors weights to F16 on upload.
    // Disable for now since standard HuggingFace models store F32 weights
    // and we don't have F32→F16 conversion implemented yet.
    const useF16 = false;

    // 5. Create shared TransformerBlock config
    this.blockConfig = {
      hiddenSize: modelConfig.hiddenSize,
      intermediateSize: modelConfig.intermediateSize,
      numAttentionHeads: modelConfig.numAttentionHeads,
      numKVHeads: modelConfig.numKeyValueHeads,
      headDim: Math.floor(modelConfig.hiddenSize / modelConfig.numAttentionHeads),
      normType: modelConfig.architecture.normType,
      normEpsilon: modelConfig.normEpsilon,
      activation: modelConfig.architecture.activation === 'swiglu' ? 'swiglu' : 'gelu',
      archStyle: arch === 'llama' ? 'pre-norm' : 'post-norm',
      causal: arch === 'llama' || this.task === 'text-generation',
      useF16,
    };

    // 6. Initialize blocks array (null until weights arrive)
    this.blocks = new Array(numLayers).fill(null);

    // 7. Auto-detect labels from model config if available
    const exitTask = this.earlyExitTask();
    if (modelConfig.id2label && exitTask === 'classification') {
      const entries = Object.entries(modelConfig.id2label).sort(
        ([a], [b]) => Number(a) - Number(b),
      );
      this.numLabels = entries.length;
      if (!this.labels) {
        this.labels = entries.map(([, label]) => label);
      }
    }

    // 8. Create early-exit head
    const earlyExitConfig: EarlyExitHeadConfig = {
      hiddenSize: modelConfig.hiddenSize,
      task: exitTask,
      normType: modelConfig.architecture.normType,
      normEpsilon: modelConfig.normEpsilon,
      useF16,
      vocabSize: exitTask === 'generation' ? modelConfig.vocabSize : undefined,
      numLabels: exitTask === 'classification' ? this.numLabels : undefined,
      pooling: (arch === 'bert' || arch === 'distilbert') ? 'cls' : 'mean',
      normalize: exitTask === 'embedding',
    };
    this.earlyExitHead = new EarlyExitHead(device, earlyExitConfig);

    // 9. Create progressive pipeline
    this.pipeline = new ProgressivePipeline(numLayers, this.earlyExitHead);

    // 10. Create embedding pipeline
    this.embeddingPipeline = createEmbeddingPipeline(device, {
      useF16,
      withPositionalEmbedding: arch === 'bert' || arch === 'distilbert',
    });

    // 11. Process any layer events that arrived during async setup
    for (const data of pendingLayers) {
      this.onLayerReady(data);
    }

    // 12. Wait for minimum required weights before reporting ready (if using a loader).
    // Need: embeddings, final norm, and task head (classifier/lm_head) weights.
    if (this.loader) {
      const requiredTensors: string[] = [getEmbeddingTensorName(arch)];
      const normNames = getFinalNormTensorNames(arch);
      requiredTensors.push(normNames.weight);
      if (exitTask === 'classification') {
        const cls = getClassifierTensorNames();
        requiredTensors.push(cls.weight);
      } else if (exitTask === 'generation') {
        requiredTensors.push(getLMHeadTensorName());
      }

      const allRequiredReady = () =>
        requiredTensors.every((t) => this.bufferManager!.hasTensor(t));

      if (!allRequiredReady()) {
        if (loaderError) {
          throw new Error(`Progressive loader failed before required weights were available: ${(loaderError as Error).message}`);
        }
        if (loaderComplete) {
          throw new Error('Progressive loader completed but required weights were not provided');
        }
        await new Promise<void>((resolve, reject) => {
          const check = () => {
            if (allRequiredReady()) resolve();
          };
          this.loader!.on('layer:ready', () => check());
          this.loader!.on('error', (err) => reject(new Error(`Progressive loader failed: ${err.message}`)));
          this.loader!.on('complete', () => {
            if (!allRequiredReady()) {
              reject(new Error('Progressive loader completed but required weights were not provided'));
            } else {
              resolve();
            }
          });
        });
      }
    }

    this.ready = true;
  }

  /** Embed text — tokenizes, runs progressive pipeline, returns embedding vector */
  async embed(input: string): Promise<Float32Array> {
    this.ensureLoaded();
    if (this.task !== 'feature-extraction') {
      throw new Error('embed is not supported for this backend');
    }
    return this.runPipeline(input);
  }

  /** Classify text — tokenizes, runs progressive pipeline, returns label/score pairs */
  async classify(input: string): Promise<{ label: string; score: number }[]> {
    this.ensureLoaded();
    if (this.task !== 'text-classification') {
      throw new Error('classify is not supported for this backend');
    }

    const probs = await this.runPipeline(input);
    const results: { label: string; score: number }[] = [];
    for (let i = 0; i < probs.length; i++) {
      const label = this.labels?.[i] ?? `LABEL_${i}`;
      results.push({ label, score: probs[i] });
    }
    results.sort((a, b) => b.score - a.score);
    return results;
  }

  /** Generate text — tokenizes, runs progressive pipeline with autoregressive decoding */
  async generate(
    input: string,
    options?: {
      maxTokens?: number;
      onToken?: (token: string) => void;
      sampling?: SamplingConfig;
    },
  ): Promise<string> {
    this.ensureLoaded();
    if (this.task !== 'text-generation') {
      throw new Error('generate is not supported for this backend');
    }

    const maxTokens = options?.maxTokens ?? 50;
    let tokenIds = this.tokenizer!.encode(input);

    // Determine EOS token ID
    const eosToken = this.tokenizer!.eosToken;
    let eosId: number | undefined;
    if (eosToken) {
      const encoded = this.tokenizer!.encode(eosToken);
      if (encoded.length > 0) {
        eosId = encoded[encoded.length - 1];
      }
    }

    const generated: number[] = [];

    for (let step = 0; step < maxTokens; step++) {
      const logits = await this.runPipelineFromIds(tokenIds);

      // Get logits for the last position
      const vocabSize = this.modelConfig!.vocabSize;
      const lastStart = (tokenIds.length - 1) * vocabSize;
      const lastLogits = logits.slice(lastStart, lastStart + vocabSize);

      // Sample using configured strategy (defaults to greedy when no sampling config)
      const samplingConfig = options?.sampling ?? { temperature: 0 };
      const { tokenId, probability } = sampleToken(lastLogits, samplingConfig, tokenIds);
      this._lastTokenProbability = probability;

      if (tokenId === eosId) break;

      generated.push(tokenId);
      tokenIds = [...tokenIds, tokenId];

      const tokenText = this.tokenizer!.decode([tokenId]);
      options?.onToken?.(tokenText);
    }

    return this.tokenizer!.decode(generated);
  }

  /**
   * Handle a layer:ready event from the ProgressiveLoader.
   * Uploads tensor data to the GPU and checks if any new blocks are complete.
   */
  onLayerReady(data: { layer: string; tensors: Map<string, ArrayBuffer> }): void {
    if (!this.bufferManager || !this.device) return;

    for (const [name, arrayBuffer] of data.tensors) {
      const normalizedName = stripModelPrefix(name);
      this.bufferManager.uploadTensor(normalizedName, arrayBuffer, 'float32', [arrayBuffer.byteLength / 4]);
    }

    this.updateBlocks();
  }

  /** Clean up all GPU resources */
  async dispose(): Promise<void> {
    this.pipeline?.dispose();
    this.pipeline = null;

    this.earlyExitHead?.dispose();
    this.earlyExitHead = null;

    for (const block of this.blocks) {
      block?.dispose();
    }
    this.blocks = [];

    this.bufferManager?.dispose();
    this.bufferManager = null;

    this.device = null;
    this.capabilities = null;
    this.modelConfig = null;
    this.tokenizer = null;
    this.embeddingPipeline = null;
    this.blockConfig = null;

    this._layersReady = 0;
    this._layersTotal = 0;

    await super.dispose();
  }

  // ─── Private helpers ────────────────────────────────────────────────

  private ensureLoaded(): void {
    if (!this.device || !this.tokenizer || !this.pipeline) {
      throw new Error('WebGPUAdapter: not loaded — call load() first');
    }
  }

  private archFamily(): ArchFamily {
    const family = this.modelConfig!.architecture.family;
    if (family === 'llama') return 'llama';
    if (family === 'distilbert') return 'distilbert';
    return 'bert';
  }

  private earlyExitTask(): EarlyExitTask {
    switch (this.task) {
      case 'text-generation':
        return 'generation';
      case 'text-classification':
        return 'classification';
      default:
        return 'embedding';
    }
  }

  /**
   * Check if any new transformer blocks have all weights uploaded
   * and create TransformerBlock instances for them.
   */
  private updateBlocks(): void {
    const arch = this.archFamily();
    let changed = false;

    for (let i = 0; i < this._layersTotal; i++) {
      if (this.blocks[i]) continue;

      const mapping = getBlockWeightMapping(arch, i);
      const allReady = Object.entries(mapping).every(([, tensorName]) =>
        tensorName ? this.bufferManager!.hasTensor(tensorName) : true,
      );

      if (allReady) {
        const block = new TransformerBlock(this.device!, this.blockConfig!);
        this.blocks[i] = block;
        this.pipeline!.setBlock(i, block);
        changed = true;
      }
    }

    if (changed) {
      this._layersReady = this.pipeline!.layersReady;
    }
  }

  /** Run the pipeline with text input */
  private async runPipeline(input: string): Promise<Float32Array> {
    const tokenIds = this.tokenizer!.encode(input);
    return this.runPipelineFromIds(tokenIds);
  }

  /**
   * Core pipeline execution: embeds tokens, runs progressive pipeline,
   * reads back GPU output to CPU.
   */
  private async runPipelineFromIds(tokenIds: number[]): Promise<Float32Array> {
    const device = this.device!;
    const modelConfig = this.modelConfig!;
    const arch = this.archFamily();
    const useF16 = false; // Must match load()-time setting
    const bpe = useF16 ? 2 : 4;
    const seqLen = tokenIds.length;

    // 1. Create token ID buffer on GPU
    const tokenIdBuffer = device.createBuffer({
      size: Math.ceil((seqLen * 4) / 4) * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      label: 'input_token_ids',
    });
    device.queue.writeBuffer(tokenIdBuffer, 0, new Uint32Array(tokenIds));

    // 2. Get embedding weight buffer
    const embTensorName = getEmbeddingTensorName(arch);
    if (!this.bufferManager!.hasTensor(embTensorName)) {
      tokenIdBuffer.destroy();
      throw new Error('Embedding weights not loaded yet');
    }
    const tokenEmbeddingBuffer = this.bufferManager!.getBuffer(embTensorName);

    // 3. Create embedding output buffer
    const totalElements = seqLen * modelConfig.hiddenSize;
    const embeddingOutputSize = Math.ceil((totalElements * bpe) / 4) * 4;
    const embeddingOutput = device.createBuffer({
      size: embeddingOutputSize,
      usage: GPUBufferUsage.STORAGE,
      label: 'embedding_output',
    });

    // 4. Dispatch embedding kernel
    const embParams: Parameters<typeof dispatchEmbedding>[0] = {
      device,
      pipeline: this.embeddingPipeline!,
      tokenIds: tokenIdBuffer,
      tokenEmbedding: tokenEmbeddingBuffer,
      output: embeddingOutput,
      seqLen,
      hiddenSize: modelConfig.hiddenSize,
    };

    // Add positional embedding for BERT / DistilBERT
    if (arch === 'bert' || arch === 'distilbert') {
      const posEmbName = getPositionEmbeddingTensorName(arch);
      if (posEmbName && this.bufferManager!.hasTensor(posEmbName)) {
        embParams.positionEmbedding = this.bufferManager!.getBuffer(posEmbName);
      }
    }

    dispatchEmbedding(embParams);

    // 5. Create positions buffer for RoPE (Llama)
    let positionsBuffer: GPUBuffer | undefined;
    if (arch === 'llama') {
      positionsBuffer = device.createBuffer({
        size: Math.ceil((seqLen * 4) / 4) * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        label: 'positions',
      });
      const positions = new Uint32Array(seqLen);
      for (let i = 0; i < seqLen; i++) positions[i] = i;
      device.queue.writeBuffer(positionsBuffer, 0, positions);
    }

    // 6. Resolve block weights
    const blockWeights = [];
    for (let i = 0; i < this._layersTotal; i++) {
      if (this.blocks[i]) {
        blockWeights.push(resolveBlockWeights(this.bufferManager!, arch, i));
      } else {
        blockWeights.push(null);
      }
    }

    // 7. Resolve early-exit head weights
    const earlyExitWeights = this.resolveEarlyExitWeights();

    // 8. Run progressive pipeline
    const result = this.pipeline!.forward(
      embeddingOutput,
      seqLen,
      blockWeights,
      earlyExitWeights,
      positionsBuffer,
    );

    // 9. Read output back to CPU
    const outputData = await this.readGPUBuffer(result.output);

    // 10. Cleanup temp buffers
    tokenIdBuffer.destroy();
    embeddingOutput.destroy();
    positionsBuffer?.destroy();
    result.output.destroy();

    return outputData;
  }

  /** Read a GPU buffer back to CPU as Float32Array */
  private async readGPUBuffer(buffer: GPUBuffer): Promise<Float32Array> {
    const device = this.device!;
    const byteSize = buffer.size;

    const readBuffer = device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      label: 'readback',
    });

    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, readBuffer, 0, byteSize);
    device.queue.submit([encoder.finish()]);

    await readBuffer.mapAsync(GPUMapMode.READ);
    const mapped = readBuffer.getMappedRange();
    const data = new Float32Array(mapped.slice(0));
    readBuffer.unmap();
    readBuffer.destroy();

    return data;
  }

  /** Resolve early-exit head weights from the buffer manager */
  private resolveEarlyExitWeights(): EarlyExitHeadWeights {
    const arch = this.archFamily();
    const weights: Partial<EarlyExitHeadWeights> = {};

    // Final norm weight
    const normNames = getFinalNormTensorNames(arch);
    if (this.bufferManager!.hasTensor(normNames.weight)) {
      weights.normWeight = this.bufferManager!.getBuffer(normNames.weight);
    }
    if (normNames.bias && this.bufferManager!.hasTensor(normNames.bias)) {
      weights.normBias = this.bufferManager!.getBuffer(normNames.bias);
    }

    // Projection weights based on task
    const exitTask = this.earlyExitTask();
    if (exitTask === 'generation') {
      const lmHeadName = getLMHeadTensorName();
      if (this.bufferManager!.hasTensor(lmHeadName)) {
        weights.projectionWeight = this.bufferManager!.getBuffer(lmHeadName);
      } else {
        // Weight tying: use embedding weight as LM head
        const embName = getEmbeddingTensorName(arch);
        if (this.bufferManager!.hasTensor(embName)) {
          weights.projectionWeight = this.bufferManager!.getBuffer(embName);
        }
      }
    } else if (exitTask === 'classification') {
      const cls = getClassifierTensorNames();
      if (this.bufferManager!.hasTensor(cls.weight)) {
        weights.projectionWeight = this.bufferManager!.getBuffer(cls.weight);
      }
      if (this.bufferManager!.hasTensor(cls.bias)) {
        weights.projectionBias = this.bufferManager!.getBuffer(cls.bias);
      }
    }

    return weights as EarlyExitHeadWeights;
  }
}
