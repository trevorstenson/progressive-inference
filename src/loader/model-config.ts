/**
 * Model config parser — fetches and parses config.json from HuggingFace
 * model repositories to determine architecture parameters for the WebGPU engine.
 */

import type { TensorCacheManager } from './cache-manager.js';

/** Raw config.json fields from a HuggingFace model repository */
export interface HuggingFaceConfig {
  architectures?: string[];
  model_type?: string;
  hidden_size: number;
  num_hidden_layers: number;
  num_attention_heads: number;
  num_key_value_heads?: number;
  intermediate_size: number;
  vocab_size: number;
  max_position_embeddings?: number;
  rms_norm_eps?: number;
  layer_norm_eps?: number;
  hidden_act?: string;
  [key: string]: unknown;
}

/** Detected model architecture characteristics */
export interface ModelArchitectureInfo {
  family: 'llama' | 'bert' | 'distilbert' | 'vit' | 'gpt' | 'unknown';
  normType: 'rmsnorm' | 'layernorm';
  activation: 'swiglu' | 'gelu' | 'relu' | 'silu' | 'unknown';
  attentionType: 'mha' | 'gqa' | 'mqa';
}

/** Fully parsed and validated model configuration */
export interface ParsedModelConfig {
  raw: HuggingFaceConfig;
  architecture: ModelArchitectureInfo;
  hiddenSize: number;
  numHiddenLayers: number;
  numAttentionHeads: number;
  numKeyValueHeads: number;
  intermediateSize: number;
  vocabSize: number;
  maxPositionEmbeddings: number;
  normEpsilon: number;
  /** Label mapping from the model config (e.g., {0: "POSITIVE", 1: "NEGATIVE"}) */
  id2label?: Record<string, string>;
}

const CONFIG_CACHE_KEY = '__config__';

/**
 * Resolves the config.json URL from a model identifier or file URL.
 *
 * Accepts:
 * - Model ID: "meta-llama/Llama-2-7b-hf" → HuggingFace Hub URL
 * - Full URL: "https://example.com/.../model.safetensors" → replaces filename with config.json
 */
export function resolveConfigUrl(modelUrl: string): string {
  if (!modelUrl.includes('://')) {
    return `https://huggingface.co/${modelUrl}/resolve/main/config.json`;
  }
  const url = new URL(modelUrl);
  const pathParts = url.pathname.split('/');
  pathParts[pathParts.length - 1] = 'config.json';
  url.pathname = pathParts.join('/');
  return url.toString();
}

/**
 * Normalizes non-standard config field names (e.g., GPT-2 uses n_layer
 * instead of num_hidden_layers) into the standard HuggingFace format.
 */
export function normalizeConfig(raw: Record<string, unknown>): HuggingFaceConfig {
  // Resolve hidden_size: standard → GPT-2 (n_embd) → DistilBERT (dim)
  const hiddenSize = (raw.hidden_size ?? raw.n_embd ?? raw.dim) as number;

  return {
    ...raw,
    hidden_size: hiddenSize,
    num_hidden_layers: (raw.num_hidden_layers ?? raw.n_layer ?? raw.n_layers) as number,
    num_attention_heads: (raw.num_attention_heads ?? raw.n_head ?? raw.n_heads) as number,
    num_key_value_heads: raw.num_key_value_heads as number | undefined,
    intermediate_size: (raw.intermediate_size ?? raw.hidden_dim ??
      (hiddenSize ? hiddenSize * 4 : undefined)) as number,
    vocab_size: raw.vocab_size as number,
    max_position_embeddings: (raw.max_position_embeddings ?? raw.n_positions) as
      | number
      | undefined,
    hidden_act: (raw.hidden_act ?? raw.activation_function ?? raw.activation) as string | undefined,
    layer_norm_eps: (raw.layer_norm_eps ?? raw.layer_norm_epsilon) as number | undefined,
  } as HuggingFaceConfig;
}

/**
 * Fetches and parses config.json from a HuggingFace model repository.
 * Uses the cache manager when provided for repeat visits.
 * Should be called at tier 0 (before weight downloads).
 */
export async function fetchModelConfig(
  modelUrl: string,
  cache?: TensorCacheManager,
): Promise<ParsedModelConfig> {
  const configUrl = resolveConfigUrl(modelUrl);

  // Try cache first
  if (cache) {
    const cached = await cache.get(modelUrl, CONFIG_CACHE_KEY);
    if (cached) {
      const decoder = new TextDecoder();
      const raw = JSON.parse(decoder.decode(cached)) as Record<string, unknown>;
      return parseModelConfig(raw);
    }
  }

  // Fetch from network
  const response = await fetch(configUrl);
  if (!response.ok) {
    throw new Error(
      `Failed to fetch model config from ${configUrl}: ${response.status} ${response.statusText}`,
    );
  }

  const raw = (await response.json()) as Record<string, unknown>;

  // Cache for future use
  if (cache) {
    const encoder = new TextEncoder();
    const encoded = encoder.encode(JSON.stringify(raw));
    await cache.put(modelUrl, CONFIG_CACHE_KEY, encoded.buffer as ArrayBuffer);
  }

  return parseModelConfig(raw);
}

/**
 * Parses raw config.json into a structured, validated configuration.
 * Handles non-standard field names (e.g., GPT-2's n_layer, n_head).
 */
export function parseModelConfig(raw: Record<string, unknown>): ParsedModelConfig {
  const config = normalizeConfig(raw);
  const numAttentionHeads = config.num_attention_heads;
  const numKeyValueHeads = config.num_key_value_heads ?? numAttentionHeads;

  return {
    raw: config,
    architecture: detectArchitectureInfo(config),
    hiddenSize: config.hidden_size,
    numHiddenLayers: config.num_hidden_layers,
    numAttentionHeads,
    numKeyValueHeads,
    intermediateSize: config.intermediate_size,
    vocabSize: config.vocab_size,
    maxPositionEmbeddings: config.max_position_embeddings ?? 0,
    normEpsilon: config.rms_norm_eps ?? config.layer_norm_eps ?? 1e-5,
    id2label: raw.id2label as Record<string, string> | undefined,
  };
}

/**
 * Detects full architecture characteristics from config fields.
 */
export function detectArchitectureInfo(config: HuggingFaceConfig): ModelArchitectureInfo {
  return {
    family: detectFamily(config),
    normType: detectNormType(config),
    activation: detectActivation(config),
    attentionType: detectAttentionType(config),
  };
}

/**
 * Detects architecture family from the architectures or model_type field.
 */
export function detectFamily(config: HuggingFaceConfig): ModelArchitectureInfo['family'] {
  const architectures = config.architectures ?? [];
  const modelType = (config.model_type ?? '').toLowerCase();

  // Check architectures field first (more specific)
  for (const arch of architectures) {
    const lower = arch.toLowerCase();
    if (lower.includes('llama')) return 'llama';
    if (lower.includes('mistral')) return 'llama';
    if (lower.includes('qwen')) return 'llama';
    if (lower.includes('gemma')) return 'llama';
    if (lower.includes('phi')) return 'llama';
    if (lower.includes('distilbert')) return 'distilbert';
    if (lower.includes('bert') && !lower.includes('roberta')) return 'bert';
    if (lower.includes('roberta')) return 'bert';
    if (lower.includes('vit')) return 'vit';
    if (lower.includes('gpt')) return 'gpt';
  }

  // Fall back to model_type
  if (['llama', 'mistral', 'qwen2', 'gemma', 'gemma2', 'phi', 'phi3'].includes(modelType))
    return 'llama';
  if (modelType === 'distilbert') return 'distilbert';
  if (['bert', 'roberta', 'camembert', 'xlm-roberta'].includes(modelType))
    return 'bert';
  if (modelType === 'vit') return 'vit';
  if (['gpt2', 'gpt_neo', 'gpt_neox', 'gptj'].includes(modelType)) return 'gpt';

  return 'unknown';
}

/**
 * Detects normalization type from config fields.
 * RMSNorm is indicated by the presence of rms_norm_eps.
 */
export function detectNormType(config: HuggingFaceConfig): ModelArchitectureInfo['normType'] {
  if (config.rms_norm_eps !== undefined) return 'rmsnorm';
  return 'layernorm';
}

/**
 * Detects activation function from the hidden_act field.
 * SwiGLU is inferred when silu is used with a Llama-family architecture.
 */
export function detectActivation(config: HuggingFaceConfig): ModelArchitectureInfo['activation'] {
  const act = (config.hidden_act ?? '').toLowerCase();

  if (act === 'silu') {
    // Llama-family uses SiLU as part of SwiGLU (gate * silu(x))
    const family = detectFamily(config);
    if (family === 'llama') return 'swiglu';
    return 'silu';
  }
  if (act === 'gelu' || act === 'gelu_new' || act === 'gelu_fast') return 'gelu';
  if (act === 'relu') return 'relu';
  if (act === 'swiglu') return 'swiglu';

  // Default based on family when hidden_act is missing
  const family = detectFamily(config);
  if (family === 'llama') return 'swiglu';
  if (family === 'bert' || family === 'distilbert' || family === 'vit' || family === 'gpt') return 'gelu';

  return 'unknown';
}

/**
 * Detects attention type (MHA, GQA, MQA) from head counts.
 * MHA: num_key_value_heads == num_attention_heads (or absent)
 * GQA: 1 < num_key_value_heads < num_attention_heads
 * MQA: num_key_value_heads == 1
 */
export function detectAttentionType(
  config: HuggingFaceConfig,
): ModelArchitectureInfo['attentionType'] {
  const numHeads = config.num_attention_heads;
  const numKVHeads = config.num_key_value_heads;

  if (numKVHeads === undefined || numKVHeads === numHeads) return 'mha';
  if (numKVHeads === 1) return 'mqa';
  return 'gqa';
}
