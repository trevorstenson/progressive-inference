/**
 * Early-exit model weight conversion.
 * Converts standard transformer checkpoints to include early-exit head weights
 * so they can be used with the progressive inference engine.
 *
 * Two modes:
 * - Standard checkpoints: copies final norm + LM head as shared early-exit head (weight tying)
 * - LayerSkip checkpoints: extracts existing early-exit heads and repackages them
 */

import type { WritableTensor } from './safetensors-writer.js';
import { float32ToFloat16Buffer } from './safetensors-writer.js';

/** Options for the conversion */
export interface ConvertOptions {
  /** Quantize F32 tensors to F16 during conversion */
  quantize?: boolean;
}

/** Result of a conversion */
export interface ConvertResult {
  tensors: Map<string, WritableTensor>;
  metadata: Record<string, string>;
  config: Record<string, unknown>;
  stats: ConvertStats;
}

/** Statistics about the conversion */
export interface ConvertStats {
  totalBytes: number;
  originalBytes: number;
  earlyExitBytes: number;
  layerSizes: Map<string, number>;
  tensorCount: number;
  earlyExitTensorCount: number;
}

/**
 * Detect if a checkpoint has LayerSkip-style early-exit heads.
 * LayerSkip models have tensors named `early_exit.{N}.{...}`.
 */
export function detectLayerSkipCheckpoint(
  tensorNames: Iterable<string>,
): boolean {
  for (const name of tensorNames) {
    if (name.startsWith('early_exit.') || name.includes('.early_exit.')) {
      return true;
    }
  }
  return false;
}

/**
 * Detect the architecture family from config fields and tensor name patterns.
 */
export function detectArchitectureFamily(
  config: Record<string, unknown>,
  tensorNames: Iterable<string>,
): 'llama' | 'bert' | 'gpt' | 'unknown' {
  const architectures = (config.architectures ?? []) as string[];
  const modelType = ((config.model_type ?? '') as string).toLowerCase();

  for (const arch of architectures) {
    const lower = arch.toLowerCase();
    if (
      lower.includes('llama') ||
      lower.includes('mistral') ||
      lower.includes('qwen') ||
      lower.includes('gemma') ||
      lower.includes('phi')
    )
      return 'llama';
    if (lower.includes('bert') || lower.includes('roberta')) return 'bert';
    if (lower.includes('gpt')) return 'gpt';
  }

  if (
    ['llama', 'mistral', 'qwen2', 'gemma', 'gemma2', 'phi', 'phi3'].includes(
      modelType,
    )
  )
    return 'llama';
  if (['bert', 'roberta', 'distilbert'].includes(modelType)) return 'bert';
  if (['gpt2', 'gpt_neo', 'gpt_neox', 'gptj'].includes(modelType))
    return 'gpt';

  // Fall back to tensor name detection
  for (const name of tensorNames) {
    if (name.startsWith('model.layers.')) return 'llama';
    if (name.startsWith('encoder.layer.') || name.startsWith('bert.'))
      return 'bert';
    if (name.startsWith('transformer.h.') || name.startsWith('h.'))
      return 'gpt';
  }

  return 'unknown';
}

/** Source tensor names for early-exit head by architecture family */
export interface EarlyExitSourceTensors {
  normWeight: string;
  normBias: string | null;
  lmHeadWeight: string;
  embeddingWeight: string;
}

/**
 * Get tensor names for the final norm and LM head based on architecture family.
 * These are the source tensors that get duplicated as early-exit head weights.
 */
export function getEarlyExitSourceTensors(
  family: string,
): EarlyExitSourceTensors {
  switch (family) {
    case 'llama':
      return {
        normWeight: 'model.norm.weight',
        normBias: null, // RMSNorm has no bias
        lmHeadWeight: 'lm_head.weight',
        embeddingWeight: 'model.embed_tokens.weight',
      };
    case 'bert':
      return {
        normWeight: 'cls.predictions.transform.LayerNorm.weight',
        normBias: 'cls.predictions.transform.LayerNorm.bias',
        lmHeadWeight: 'cls.predictions.decoder.weight',
        embeddingWeight: 'bert.embeddings.word_embeddings.weight',
      };
    case 'gpt':
      return {
        normWeight: 'transformer.ln_f.weight',
        normBias: 'transformer.ln_f.bias',
        lmHeadWeight: 'lm_head.weight',
        embeddingWeight: 'transformer.wte.weight',
      };
    default:
      return {
        normWeight: 'model.norm.weight',
        normBias: null,
        lmHeadWeight: 'lm_head.weight',
        embeddingWeight: 'model.embed_tokens.weight',
      };
  }
}

/**
 * Optionally quantize a tensor's data from F32 to F16.
 * Returns a new { dtype, data } pair; other fields unchanged.
 */
function maybeQuantize(
  tensor: WritableTensor,
  quantize: boolean,
): { dtype: string; data: ArrayBuffer } {
  if (quantize && tensor.dtype === 'F32') {
    return { dtype: 'F16', data: float32ToFloat16Buffer(tensor.data) };
  }
  return { dtype: tensor.dtype, data: tensor.data.slice(0) };
}

/**
 * Convert a standard transformer checkpoint to include early-exit head weights.
 *
 * For standard models, uses weight tying: copies the final norm + LM head
 * as `early_exit.norm.weight`, `early_exit.norm.bias`, `early_exit.lm_head.weight`.
 *
 * For LayerSkip models, the early-exit head tensors are already present;
 * they are simply preserved (and optionally quantized).
 */
export function convertToEarlyExit(
  tensors: Map<string, WritableTensor>,
  config: Record<string, unknown>,
  options: ConvertOptions = {},
): ConvertResult {
  const isLayerSkip = detectLayerSkipCheckpoint(tensors.keys());
  const family = detectArchitectureFamily(config, tensors.keys());

  const result = new Map<string, WritableTensor>();
  let earlyExitBytes = 0;
  let earlyExitTensorCount = 0;

  // Copy all original tensors (optionally quantize)
  for (const [name, tensor] of tensors) {
    const { dtype, data } = maybeQuantize(tensor, options.quantize ?? false);
    result.set(name, { dtype, shape: [...tensor.shape], data });
  }

  if (isLayerSkip) {
    // LayerSkip: early-exit heads already present — just count them
    for (const [name, tensor] of result) {
      if (name.startsWith('early_exit.') || name.includes('.early_exit.')) {
        earlyExitBytes += tensor.data.byteLength;
        earlyExitTensorCount++;
      }
    }
  } else {
    // Standard checkpoint: create shared early-exit head via weight tying
    const sources = getEarlyExitSourceTensors(family);

    // Find the LM head weight (or fall back to embedding weight for weight tying)
    let lmHeadTensor = tensors.get(sources.lmHeadWeight);
    if (!lmHeadTensor) {
      lmHeadTensor = tensors.get(sources.embeddingWeight);
    }

    const normWeightTensor = tensors.get(sources.normWeight);
    const normBiasTensor = sources.normBias
      ? tensors.get(sources.normBias)
      : null;

    if (normWeightTensor) {
      const { dtype, data } = maybeQuantize(
        normWeightTensor,
        options.quantize ?? false,
      );
      result.set('early_exit.norm.weight', {
        dtype,
        shape: [...normWeightTensor.shape],
        data,
      });
      earlyExitBytes += data.byteLength;
      earlyExitTensorCount++;
    }

    if (normBiasTensor) {
      const { dtype, data } = maybeQuantize(
        normBiasTensor,
        options.quantize ?? false,
      );
      result.set('early_exit.norm.bias', {
        dtype,
        shape: [...normBiasTensor.shape],
        data,
      });
      earlyExitBytes += data.byteLength;
      earlyExitTensorCount++;
    }

    if (lmHeadTensor) {
      const { dtype, data } = maybeQuantize(
        lmHeadTensor,
        options.quantize ?? false,
      );
      result.set('early_exit.lm_head.weight', {
        dtype,
        shape: [...lmHeadTensor.shape],
        data,
      });
      earlyExitBytes += data.byteLength;
      earlyExitTensorCount++;
    }
  }

  // Build updated config
  const updatedConfig: Record<string, unknown> = {
    ...config,
    early_exit: true,
    early_exit_mode: isLayerSkip ? 'layer_skip' : 'weight_tied',
  };

  // Build safetensors metadata
  const metadata: Record<string, string> = {
    format: 'pt',
    early_exit: 'true',
    early_exit_mode: isLayerSkip ? 'layer_skip' : 'weight_tied',
    converter: 'progressive-inference',
  };

  // Compute statistics
  let totalBytes = 0;
  let originalBytes = 0;
  const layerSizes = new Map<string, number>();

  for (const [name, tensor] of result) {
    const size = tensor.data.byteLength;
    totalBytes += size;

    if (!name.startsWith('early_exit.')) {
      originalBytes += size;
    }

    // Group by top-level layer prefix (e.g., "model.layers.0", "early_exit")
    const parts = name.split('.');
    let layerKey: string;
    if (parts[0] === 'model' && parts[1] === 'layers') {
      layerKey = parts.slice(0, 3).join('.');
    } else if (parts[0] === 'early_exit') {
      layerKey = 'early_exit';
    } else {
      layerKey = parts.slice(0, 2).join('.');
    }
    layerSizes.set(layerKey, (layerSizes.get(layerKey) ?? 0) + size);
  }

  return {
    tensors: result,
    metadata,
    config: updatedConfig,
    stats: {
      totalBytes,
      originalBytes,
      earlyExitBytes,
      layerSizes,
      tensorCount: result.size,
      earlyExitTensorCount,
    },
  };
}

/**
 * Format conversion statistics for human-readable output.
 */
export function formatConvertStats(stats: ConvertStats): string {
  const lines: string[] = [];
  lines.push(`Total tensors: ${stats.tensorCount}`);
  lines.push(
    `  Original: ${stats.tensorCount - stats.earlyExitTensorCount} tensors (${formatBytes(stats.originalBytes)})`,
  );
  lines.push(
    `  Early-exit: ${stats.earlyExitTensorCount} tensors (${formatBytes(stats.earlyExitBytes)})`,
  );
  lines.push(`Total size: ${formatBytes(stats.totalBytes)}`);
  lines.push('');
  lines.push('Per-layer breakdown:');

  const sortedLayers = [...stats.layerSizes.entries()].sort((a, b) =>
    a[0].localeCompare(b[0], undefined, { numeric: true }),
  );
  for (const [layer, size] of sortedLayers) {
    lines.push(`  ${layer}: ${formatBytes(size)}`);
  }

  return lines.join('\n');
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024)
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GB`;
}
