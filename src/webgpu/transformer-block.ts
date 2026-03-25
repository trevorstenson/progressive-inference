import type { NormType } from './kernels/layernorm.js';
import type { GPUBufferManager } from './buffer-manager.js';
import { createMatmulPipeline, dispatchMatmul, cpuMatmul } from './kernels/matmul.js';
import {
  createLayerNormPipeline,
  dispatchLayerNorm,
  cpuLayerNorm,
  cpuRmsNorm,
} from './kernels/layernorm.js';
import { createSoftmaxPipeline } from './kernels/softmax.js';
import {
  createAttentionScorePipeline,
  createAttentionOutputPipeline,
  dispatchAttention,
  cpuAttention,
  createCachedAttentionScorePipeline,
  createCachedAttentionOutputPipeline,
  dispatchCachedAttention,
  cpuCachedAttention,
} from './kernels/attention.js';
import type { KVCache, CPUKVCache } from './kv-cache.js';
import { createRopePipeline, dispatchRope, cpuRope } from './kernels/rope.js';
import {
  createGeluPipeline,
  createSiluPipeline,
  createAddPipeline,
  createMulPipeline,
  dispatchGelu,
  dispatchSilu,
  dispatchAdd,
  dispatchMul,
  cpuGelu,
  cpuSilu,
  cpuAdd,
  cpuMul,
} from './kernels/activations.js';

// ─── Configuration ──────────────────────────────────────────────────

export interface TransformerBlockConfig {
  hiddenSize: number;
  intermediateSize: number;
  numAttentionHeads: number;
  numKVHeads: number;
  headDim: number;
  normType: NormType;
  normEpsilon: number;
  activation: 'swiglu' | 'gelu';
  /** pre-norm: Llama-style (norm before sublayer); post-norm: BERT-style (norm after sublayer) */
  archStyle: 'pre-norm' | 'post-norm';
  causal: boolean;
  useF16: boolean;
}

// ─── Weight interface ───────────────────────────────────────────────

export interface TransformerBlockWeights {
  attnNormWeight: GPUBuffer;
  attnNormBias?: GPUBuffer;
  attnQWeight: GPUBuffer;
  attnQBias?: GPUBuffer;
  attnKWeight: GPUBuffer;
  attnKBias?: GPUBuffer;
  attnVWeight: GPUBuffer;
  attnVBias?: GPUBuffer;
  attnOutWeight: GPUBuffer;
  attnOutBias?: GPUBuffer;
  ffnNormWeight: GPUBuffer;
  ffnNormBias?: GPUBuffer;
  ffnGateWeight?: GPUBuffer;
  ffnUpWeight: GPUBuffer;
  ffnUpBias?: GPUBuffer;
  ffnDownWeight: GPUBuffer;
  ffnDownBias?: GPUBuffer;
}

// ─── Weight name mapping ────────────────────────────────────────────

export type WeightMappingKey = keyof TransformerBlockWeights;

/**
 * Maps logical weight names to architecture-specific tensor names for a given layer.
 */
export function getBlockWeightMapping(
  architecture: 'bert' | 'llama' | 'distilbert',
  layerIndex: number,
): Partial<Record<WeightMappingKey, string>> {
  if (architecture === 'llama') {
    const p = `model.layers.${layerIndex}`;
    return {
      attnNormWeight: `${p}.input_layernorm.weight`,
      attnQWeight: `${p}.self_attn.q_proj.weight`,
      attnKWeight: `${p}.self_attn.k_proj.weight`,
      attnVWeight: `${p}.self_attn.v_proj.weight`,
      attnOutWeight: `${p}.self_attn.o_proj.weight`,
      ffnNormWeight: `${p}.post_attention_layernorm.weight`,
      ffnGateWeight: `${p}.mlp.gate_proj.weight`,
      ffnUpWeight: `${p}.mlp.up_proj.weight`,
      ffnDownWeight: `${p}.mlp.down_proj.weight`,
    };
  }

  if (architecture === 'distilbert') {
    // DistilBERT uses transformer.layer.N with different submodule names
    // (tensor names are expected to have the distilbert. prefix already stripped)
    const p = `transformer.layer.${layerIndex}`;
    return {
      attnNormWeight: `${p}.sa_layer_norm.weight`,
      attnNormBias: `${p}.sa_layer_norm.bias`,
      attnQWeight: `${p}.attention.q_lin.weight`,
      attnQBias: `${p}.attention.q_lin.bias`,
      attnKWeight: `${p}.attention.k_lin.weight`,
      attnKBias: `${p}.attention.k_lin.bias`,
      attnVWeight: `${p}.attention.v_lin.weight`,
      attnVBias: `${p}.attention.v_lin.bias`,
      attnOutWeight: `${p}.attention.out_lin.weight`,
      attnOutBias: `${p}.attention.out_lin.bias`,
      ffnNormWeight: `${p}.output_layer_norm.weight`,
      ffnNormBias: `${p}.output_layer_norm.bias`,
      ffnUpWeight: `${p}.ffn.lin1.weight`,
      ffnUpBias: `${p}.ffn.lin1.bias`,
      ffnDownWeight: `${p}.ffn.lin2.weight`,
      ffnDownBias: `${p}.ffn.lin2.bias`,
    };
  }

  // BERT
  const p = `encoder.layer.${layerIndex}`;
  return {
    attnNormWeight: `${p}.attention.output.LayerNorm.weight`,
    attnNormBias: `${p}.attention.output.LayerNorm.bias`,
    attnQWeight: `${p}.attention.self.query.weight`,
    attnQBias: `${p}.attention.self.query.bias`,
    attnKWeight: `${p}.attention.self.key.weight`,
    attnKBias: `${p}.attention.self.key.bias`,
    attnVWeight: `${p}.attention.self.value.weight`,
    attnVBias: `${p}.attention.self.value.bias`,
    attnOutWeight: `${p}.attention.output.dense.weight`,
    attnOutBias: `${p}.attention.output.dense.bias`,
    ffnNormWeight: `${p}.output.LayerNorm.weight`,
    ffnNormBias: `${p}.output.LayerNorm.bias`,
    ffnUpWeight: `${p}.intermediate.dense.weight`,
    ffnUpBias: `${p}.intermediate.dense.bias`,
    ffnDownWeight: `${p}.output.dense.weight`,
    ffnDownBias: `${p}.output.dense.bias`,
  };
}

/**
 * Resolves weight buffers from a GPUBufferManager for a specific transformer block.
 */
export function resolveBlockWeights(
  bufferManager: GPUBufferManager,
  architecture: 'bert' | 'llama' | 'distilbert',
  layerIndex: number,
): TransformerBlockWeights {
  const mapping = getBlockWeightMapping(architecture, layerIndex);
  const weights: Record<string, GPUBuffer | undefined> = {};

  for (const [key, tensorName] of Object.entries(mapping)) {
    if (tensorName && bufferManager.hasTensor(tensorName)) {
      weights[key] = bufferManager.getBuffer(tensorName);
    }
  }

  return weights as unknown as TransformerBlockWeights;
}

// ─── TransformerBlock class ─────────────────────────────────────────

/**
 * Assembles individual WebGPU kernels into a complete transformer block.
 *
 * Pre-norm (Llama): RMSNorm → Attention(Q/K/V + RoPE + O) → Residual → RMSNorm → FFN(SwiGLU) → Residual
 * Post-norm (BERT): Attention(Q/K/V + O) → Residual → LayerNorm → FFN(GELU) → Residual → LayerNorm
 */
export class TransformerBlock {
  private device: GPUDevice;
  private config: TransformerBlockConfig;
  private bpe: number;

  // Pipelines
  private normPipeline: GPUComputePipeline;
  private linearPipeline: GPUComputePipeline;
  private linearBiasPipeline: GPUComputePipeline | null;
  private attnScorePipeline: GPUComputePipeline;
  private softmaxPipeline: GPUComputePipeline;
  private attnOutputPipeline: GPUComputePipeline;
  private cachedAttnScorePipeline: GPUComputePipeline | null = null;
  private cachedAttnOutputPipeline: GPUComputePipeline | null = null;
  private ropePipeline: GPUComputePipeline | null;
  private activationPipeline: GPUComputePipeline;
  private addPipeline: GPUComputePipeline;
  private mulPipeline: GPUComputePipeline | null;

  // Dummy buffer for RMSNorm beta parameter (not read by shader but required by bind group)
  private dummyBuffer: GPUBuffer;

  constructor(device: GPUDevice, config: TransformerBlockConfig) {
    this.device = device;
    this.config = config;
    this.bpe = config.useF16 ? 2 : 4;
    const { useF16, causal, normType, normEpsilon } = config;

    // Normalization pipeline (shared for both norm positions in the block)
    this.normPipeline = createLayerNormPipeline(device, { useF16, normType, epsilon: normEpsilon });

    // Linear projection pipelines (transposeB since weights are stored as [outFeatures, inFeatures])
    this.linearPipeline = createMatmulPipeline(device, {
      withBias: false,
      useF16,
      transposeB: true,
    });
    this.linearBiasPipeline =
      config.archStyle === 'post-norm'
        ? createMatmulPipeline(device, { withBias: true, useF16, transposeB: true })
        : null;

    // Attention pipelines
    this.attnScorePipeline = createAttentionScorePipeline(device, { useF16, causal });
    this.softmaxPipeline = createSoftmaxPipeline(device, { useF16 });
    this.attnOutputPipeline = createAttentionOutputPipeline(device, { useF16, causal });

    // RoPE pipeline (pre-norm / Llama models only)
    this.ropePipeline =
      config.archStyle === 'pre-norm' ? createRopePipeline(device, { useF16 }) : null;

    // Activation pipeline
    this.activationPipeline =
      config.activation === 'gelu'
        ? createGeluPipeline(device, { useF16 })
        : createSiluPipeline(device, { useF16 });

    // Element-wise pipelines
    this.addPipeline = createAddPipeline(device, { useF16 });
    this.mulPipeline = config.activation === 'swiglu' ? createMulPipeline(device, { useF16 }) : null;

    // Dummy buffer for RMSNorm (needs a beta buffer at binding 3 even though it's not read)
    const dummySize = Math.ceil((config.hiddenSize * this.bpe) / 4) * 4;
    this.dummyBuffer = device.createBuffer({
      size: dummySize,
      usage: GPUBufferUsage.STORAGE,
      label: 'dummy_beta',
    });
  }

  /**
   * Executes the full transformer block forward pass.
   * Returns a new GPU buffer containing the output (caller is responsible for destroying it).
   */
  forward(
    input: GPUBuffer,
    seqLen: number,
    weights: TransformerBlockWeights,
    positions?: GPUBuffer,
  ): GPUBuffer {
    if (this.config.archStyle === 'pre-norm') {
      return this.forwardPreNorm(input, seqLen, weights, positions);
    }
    return this.forwardPostNorm(input, seqLen, weights);
  }

  /**
   * Executes a forward pass with KV-cache support.
   *
   * Projects Q/K/V from the new input tokens, applies RoPE, appends K/V to the cache,
   * then runs attention over the full cached K/V. Only the new query tokens attend
   * to the full sequence, avoiding recomputation of past tokens.
   *
   * @param input - New token embeddings [queryLen, hiddenSize]
   * @param queryLen - Number of new tokens
   * @param weights - Block weights
   * @param cache - KV-cache to read from and write to
   * @param layerIndex - Layer index for the cache
   * @param positions - Optional RoPE positions for the new tokens
   */
  forwardWithCache(
    input: GPUBuffer,
    queryLen: number,
    weights: TransformerBlockWeights,
    cache: KVCache,
    layerIndex: number,
    positions?: GPUBuffer,
  ): GPUBuffer {
    this.ensureCachedPipelines();

    if (this.config.archStyle === 'pre-norm') {
      return this.forwardPreNormCached(input, queryLen, weights, cache, layerIndex, positions);
    }
    return this.forwardPostNormCached(input, queryLen, weights, cache, layerIndex);
  }

  dispose(): void {
    this.dummyBuffer.destroy();
  }

  // ─── Pre-norm forward (Llama-style) ─────────────────────────────

  private forwardPreNorm(
    input: GPUBuffer,
    seqLen: number,
    weights: TransformerBlockWeights,
    positions?: GPUBuffer,
  ): GPUBuffer {
    const {
      hiddenSize,
      intermediateSize,
      numAttentionHeads,
      numKVHeads,
      headDim,
      normEpsilon,
    } = this.config;
    const totalHidden = seqLen * hiddenSize;
    const totalQ = seqLen * numAttentionHeads * headDim;
    const totalKV = seqLen * numKVHeads * headDim;
    const totalIntermediate = seqLen * intermediateSize;
    const temps: GPUBuffer[] = [];

    // 1. RMSNorm on input
    const normed1 = this.createTemp(totalHidden, 'normed1', temps);
    this.dispatchNorm(input, normed1, weights.attnNormWeight, weights.attnNormBias, seqLen, hiddenSize, normEpsilon);

    // 2. Q/K/V projections (linear without bias)
    const Q = this.createTemp(totalQ, 'Q', temps);
    this.dispatchLinear(normed1, weights.attnQWeight, Q, seqLen, hiddenSize, numAttentionHeads * headDim);

    const K = this.createTemp(totalKV, 'K', temps);
    this.dispatchLinear(normed1, weights.attnKWeight, K, seqLen, hiddenSize, numKVHeads * headDim);

    const V = this.createTemp(totalKV, 'V', temps);
    this.dispatchLinear(normed1, weights.attnVWeight, V, seqLen, hiddenSize, numKVHeads * headDim);

    // 3. RoPE on Q and K
    if (positions && this.ropePipeline) {
      dispatchRope({
        device: this.device,
        pipeline: this.ropePipeline,
        data: Q,
        positions,
        seqLen,
        numHeads: numAttentionHeads,
        headDim,
      });
      dispatchRope({
        device: this.device,
        pipeline: this.ropePipeline,
        data: K,
        positions,
        seqLen,
        numHeads: numKVHeads,
        headDim,
      });
    }

    // 4. Multi-head attention
    const attnOut = this.createTemp(totalQ, 'attnOut', temps);
    dispatchAttention({
      device: this.device,
      scorePipeline: this.attnScorePipeline,
      softmaxPipeline: this.softmaxPipeline,
      outputPipeline: this.attnOutputPipeline,
      Q,
      K,
      V,
      output: attnOut,
      seqLen,
      numHeads: numAttentionHeads,
      numKVHeads,
      headDim,
    });

    // 5. Output projection
    const projected = this.createTemp(totalHidden, 'projected', temps);
    this.dispatchLinear(attnOut, weights.attnOutWeight, projected, seqLen, numAttentionHeads * headDim, hiddenSize);

    // 6. Residual add
    const residual1 = this.createTemp(totalHidden, 'residual1', temps);
    dispatchAdd({
      device: this.device,
      pipeline: this.addPipeline,
      a: input,
      b: projected,
      output: residual1,
      size: totalHidden,
    });

    // 7. Second RMSNorm
    const normed2 = this.createTemp(totalHidden, 'normed2', temps);
    this.dispatchNorm(residual1, normed2, weights.ffnNormWeight, weights.ffnNormBias, seqLen, hiddenSize, normEpsilon);

    // 8. FFN — SwiGLU: SiLU(gate) * up
    const gate = this.createTemp(totalIntermediate, 'gate', temps);
    this.dispatchLinear(normed2, weights.ffnGateWeight!, gate, seqLen, hiddenSize, intermediateSize);

    const up = this.createTemp(totalIntermediate, 'up', temps);
    this.dispatchLinear(normed2, weights.ffnUpWeight, up, seqLen, hiddenSize, intermediateSize);

    const gateActivated = this.createTemp(totalIntermediate, 'gateActivated', temps);
    dispatchSilu({
      device: this.device,
      pipeline: this.activationPipeline,
      input: gate,
      output: gateActivated,
      size: totalIntermediate,
    });

    const gated = this.createTemp(totalIntermediate, 'gated', temps);
    dispatchMul({
      device: this.device,
      pipeline: this.mulPipeline!,
      a: gateActivated,
      b: up,
      output: gated,
      size: totalIntermediate,
    });

    // 9. Down projection
    const down = this.createTemp(totalHidden, 'down', temps);
    this.dispatchLinear(gated, weights.ffnDownWeight, down, seqLen, intermediateSize, hiddenSize);

    // 10. Final residual — this is the output (NOT a temp)
    const outputSize = Math.ceil((totalHidden * this.bpe) / 4) * 4;
    const output = this.device.createBuffer({
      size: outputSize,
      usage: GPUBufferUsage.STORAGE,
      label: 'block_output',
    });
    dispatchAdd({
      device: this.device,
      pipeline: this.addPipeline,
      a: residual1,
      b: down,
      output,
      size: totalHidden,
    });

    // Cleanup all temp buffers
    for (const buf of temps) {
      buf.destroy();
    }

    return output;
  }

  // ─── Post-norm forward (BERT-style) ─────────────────────────────

  private forwardPostNorm(
    input: GPUBuffer,
    seqLen: number,
    weights: TransformerBlockWeights,
  ): GPUBuffer {
    const {
      hiddenSize,
      intermediateSize,
      numAttentionHeads,
      numKVHeads,
      headDim,
      normEpsilon,
    } = this.config;
    const totalHidden = seqLen * hiddenSize;
    const totalQ = seqLen * numAttentionHeads * headDim;
    const totalKV = seqLen * numKVHeads * headDim;
    const totalIntermediate = seqLen * intermediateSize;
    const temps: GPUBuffer[] = [];

    // 1. Q/K/V projections (linear with bias)
    const Q = this.createTemp(totalQ, 'Q', temps);
    this.dispatchLinearBias(input, weights.attnQWeight, Q, seqLen, hiddenSize, numAttentionHeads * headDim, weights.attnQBias!);

    const K = this.createTemp(totalKV, 'K', temps);
    this.dispatchLinearBias(input, weights.attnKWeight, K, seqLen, hiddenSize, numKVHeads * headDim, weights.attnKBias!);

    const V = this.createTemp(totalKV, 'V', temps);
    this.dispatchLinearBias(input, weights.attnVWeight, V, seqLen, hiddenSize, numKVHeads * headDim, weights.attnVBias!);

    // 2. Multi-head attention
    const attnOut = this.createTemp(totalQ, 'attnOut', temps);
    dispatchAttention({
      device: this.device,
      scorePipeline: this.attnScorePipeline,
      softmaxPipeline: this.softmaxPipeline,
      outputPipeline: this.attnOutputPipeline,
      Q,
      K,
      V,
      output: attnOut,
      seqLen,
      numHeads: numAttentionHeads,
      numKVHeads,
      headDim,
    });

    // 3. Output projection (with bias)
    const projected = this.createTemp(totalHidden, 'projected', temps);
    this.dispatchLinearBias(attnOut, weights.attnOutWeight, projected, seqLen, numAttentionHeads * headDim, hiddenSize, weights.attnOutBias!);

    // 4. Residual add
    const residual1 = this.createTemp(totalHidden, 'residual1', temps);
    dispatchAdd({
      device: this.device,
      pipeline: this.addPipeline,
      a: input,
      b: projected,
      output: residual1,
      size: totalHidden,
    });

    // 5. LayerNorm (attention)
    const normed1 = this.createTemp(totalHidden, 'normed1', temps);
    this.dispatchNorm(residual1, normed1, weights.attnNormWeight, weights.attnNormBias, seqLen, hiddenSize, normEpsilon);

    // 6. FFN — intermediate projection + GELU
    const intermediate = this.createTemp(totalIntermediate, 'intermediate', temps);
    this.dispatchLinearBias(normed1, weights.ffnUpWeight, intermediate, seqLen, hiddenSize, intermediateSize, weights.ffnUpBias!);

    const activated = this.createTemp(totalIntermediate, 'activated', temps);
    dispatchGelu({
      device: this.device,
      pipeline: this.activationPipeline,
      input: intermediate,
      output: activated,
      size: totalIntermediate,
    });

    // 7. Down projection (with bias)
    const down = this.createTemp(totalHidden, 'down', temps);
    this.dispatchLinearBias(activated, weights.ffnDownWeight, down, seqLen, intermediateSize, hiddenSize, weights.ffnDownBias!);

    // 8. Residual add
    const residual2 = this.createTemp(totalHidden, 'residual2', temps);
    dispatchAdd({
      device: this.device,
      pipeline: this.addPipeline,
      a: normed1,
      b: down,
      output: residual2,
      size: totalHidden,
    });

    // 9. Final LayerNorm — output (NOT a temp)
    const outputSize = Math.ceil((totalHidden * this.bpe) / 4) * 4;
    const output = this.device.createBuffer({
      size: outputSize,
      usage: GPUBufferUsage.STORAGE,
      label: 'block_output',
    });
    this.dispatchNorm(residual2, output, weights.ffnNormWeight, weights.ffnNormBias, seqLen, hiddenSize, normEpsilon);

    // Cleanup all temp buffers
    for (const buf of temps) {
      buf.destroy();
    }

    return output;
  }

  // ─── Cached forward passes ─────────────────────────────────────

  private ensureCachedPipelines(): void {
    if (!this.cachedAttnScorePipeline) {
      const { useF16, causal } = this.config;
      this.cachedAttnScorePipeline = createCachedAttentionScorePipeline(this.device, { useF16, causal });
      this.cachedAttnOutputPipeline = createCachedAttentionOutputPipeline(this.device, { useF16, causal });
    }
  }

  private forwardPreNormCached(
    input: GPUBuffer,
    queryLen: number,
    weights: TransformerBlockWeights,
    cache: KVCache,
    layerIndex: number,
    positions?: GPUBuffer,
  ): GPUBuffer {
    const {
      hiddenSize,
      intermediateSize,
      numAttentionHeads,
      numKVHeads,
      headDim,
      normEpsilon,
    } = this.config;
    const totalHidden = queryLen * hiddenSize;
    const totalQ = queryLen * numAttentionHeads * headDim;
    const totalKV = queryLen * numKVHeads * headDim;
    const totalIntermediate = queryLen * intermediateSize;
    const temps: GPUBuffer[] = [];

    // 1. RMSNorm on input
    const normed1 = this.createTemp(totalHidden, 'normed1', temps);
    this.dispatchNorm(input, normed1, weights.attnNormWeight, weights.attnNormBias, queryLen, hiddenSize, normEpsilon);

    // 2. Q/K/V projections
    const Q = this.createTemp(totalQ, 'Q', temps);
    this.dispatchLinear(normed1, weights.attnQWeight, Q, queryLen, hiddenSize, numAttentionHeads * headDim);

    const newK = this.createTemp(totalKV, 'newK', temps);
    this.dispatchLinear(normed1, weights.attnKWeight, newK, queryLen, hiddenSize, numKVHeads * headDim);

    const newV = this.createTemp(totalKV, 'newV', temps);
    this.dispatchLinear(normed1, weights.attnVWeight, newV, queryLen, hiddenSize, numKVHeads * headDim);

    // 3. RoPE on Q and new K
    if (positions && this.ropePipeline) {
      dispatchRope({
        device: this.device,
        pipeline: this.ropePipeline,
        data: Q,
        positions,
        seqLen: queryLen,
        numHeads: numAttentionHeads,
        headDim,
      });
      dispatchRope({
        device: this.device,
        pipeline: this.ropePipeline,
        data: newK,
        positions,
        seqLen: queryLen,
        numHeads: numKVHeads,
        headDim,
      });
    }

    // 4. Append new K/V to cache
    cache.append(layerIndex, newK, newV, queryLen);
    const kvLen = cache.currentLength + queryLen; // length after advance (caller calls advance)

    // 5. Cached multi-head attention (Q attends to full cache)
    const attnOut = this.createTemp(totalQ, 'attnOut', temps);
    dispatchCachedAttention({
      device: this.device,
      scorePipeline: this.cachedAttnScorePipeline!,
      softmaxPipeline: this.softmaxPipeline,
      outputPipeline: this.cachedAttnOutputPipeline!,
      Q,
      K: cache.getK(layerIndex),
      V: cache.getV(layerIndex),
      output: attnOut,
      queryLen,
      kvLen,
      numHeads: numAttentionHeads,
      numKVHeads,
      headDim,
    });

    // 6. Output projection
    const projected = this.createTemp(totalHidden, 'projected', temps);
    this.dispatchLinear(attnOut, weights.attnOutWeight, projected, queryLen, numAttentionHeads * headDim, hiddenSize);

    // 7. Residual add
    const residual1 = this.createTemp(totalHidden, 'residual1', temps);
    dispatchAdd({
      device: this.device,
      pipeline: this.addPipeline,
      a: input,
      b: projected,
      output: residual1,
      size: totalHidden,
    });

    // 8. Second RMSNorm
    const normed2 = this.createTemp(totalHidden, 'normed2', temps);
    this.dispatchNorm(residual1, normed2, weights.ffnNormWeight, weights.ffnNormBias, queryLen, hiddenSize, normEpsilon);

    // 9. FFN — SwiGLU
    const gate = this.createTemp(totalIntermediate, 'gate', temps);
    this.dispatchLinear(normed2, weights.ffnGateWeight!, gate, queryLen, hiddenSize, intermediateSize);

    const up = this.createTemp(totalIntermediate, 'up', temps);
    this.dispatchLinear(normed2, weights.ffnUpWeight, up, queryLen, hiddenSize, intermediateSize);

    const gateActivated = this.createTemp(totalIntermediate, 'gateActivated', temps);
    dispatchSilu({
      device: this.device,
      pipeline: this.activationPipeline,
      input: gate,
      output: gateActivated,
      size: totalIntermediate,
    });

    const gated = this.createTemp(totalIntermediate, 'gated', temps);
    dispatchMul({
      device: this.device,
      pipeline: this.mulPipeline!,
      a: gateActivated,
      b: up,
      output: gated,
      size: totalIntermediate,
    });

    // 10. Down projection
    const down = this.createTemp(totalHidden, 'down', temps);
    this.dispatchLinear(gated, weights.ffnDownWeight, down, queryLen, intermediateSize, hiddenSize);

    // 11. Final residual — output (NOT a temp)
    const outputSize = Math.ceil((totalHidden * this.bpe) / 4) * 4;
    const output = this.device.createBuffer({
      size: outputSize,
      usage: GPUBufferUsage.STORAGE,
      label: 'block_output',
    });
    dispatchAdd({
      device: this.device,
      pipeline: this.addPipeline,
      a: residual1,
      b: down,
      output,
      size: totalHidden,
    });

    // Cleanup
    for (const buf of temps) {
      buf.destroy();
    }

    return output;
  }

  private forwardPostNormCached(
    input: GPUBuffer,
    queryLen: number,
    weights: TransformerBlockWeights,
    cache: KVCache,
    layerIndex: number,
  ): GPUBuffer {
    const {
      hiddenSize,
      intermediateSize,
      numAttentionHeads,
      numKVHeads,
      headDim,
      normEpsilon,
    } = this.config;
    const totalHidden = queryLen * hiddenSize;
    const totalQ = queryLen * numAttentionHeads * headDim;
    const totalKV = queryLen * numKVHeads * headDim;
    const totalIntermediate = queryLen * intermediateSize;
    const temps: GPUBuffer[] = [];

    // 1. Q/K/V projections (with bias)
    const Q = this.createTemp(totalQ, 'Q', temps);
    this.dispatchLinearBias(input, weights.attnQWeight, Q, queryLen, hiddenSize, numAttentionHeads * headDim, weights.attnQBias!);

    const newK = this.createTemp(totalKV, 'newK', temps);
    this.dispatchLinearBias(input, weights.attnKWeight, newK, queryLen, hiddenSize, numKVHeads * headDim, weights.attnKBias!);

    const newV = this.createTemp(totalKV, 'newV', temps);
    this.dispatchLinearBias(input, weights.attnVWeight, newV, queryLen, hiddenSize, numKVHeads * headDim, weights.attnVBias!);

    // 2. Append new K/V to cache
    cache.append(layerIndex, newK, newV, queryLen);
    const kvLen = cache.currentLength + queryLen;

    // 3. Cached multi-head attention
    const attnOut = this.createTemp(totalQ, 'attnOut', temps);
    dispatchCachedAttention({
      device: this.device,
      scorePipeline: this.cachedAttnScorePipeline!,
      softmaxPipeline: this.softmaxPipeline,
      outputPipeline: this.cachedAttnOutputPipeline!,
      Q,
      K: cache.getK(layerIndex),
      V: cache.getV(layerIndex),
      output: attnOut,
      queryLen,
      kvLen,
      numHeads: numAttentionHeads,
      numKVHeads,
      headDim,
    });

    // 4. Output projection
    const projected = this.createTemp(totalHidden, 'projected', temps);
    this.dispatchLinearBias(attnOut, weights.attnOutWeight, projected, queryLen, numAttentionHeads * headDim, hiddenSize, weights.attnOutBias!);

    // 5. Residual add
    const residual1 = this.createTemp(totalHidden, 'residual1', temps);
    dispatchAdd({
      device: this.device,
      pipeline: this.addPipeline,
      a: input,
      b: projected,
      output: residual1,
      size: totalHidden,
    });

    // 6. LayerNorm
    const normed1 = this.createTemp(totalHidden, 'normed1', temps);
    this.dispatchNorm(residual1, normed1, weights.attnNormWeight, weights.attnNormBias, queryLen, hiddenSize, normEpsilon);

    // 7. FFN intermediate + GELU
    const intermediate = this.createTemp(totalIntermediate, 'intermediate', temps);
    this.dispatchLinearBias(normed1, weights.ffnUpWeight, intermediate, queryLen, hiddenSize, intermediateSize, weights.ffnUpBias!);

    const activated = this.createTemp(totalIntermediate, 'activated', temps);
    dispatchGelu({
      device: this.device,
      pipeline: this.activationPipeline,
      input: intermediate,
      output: activated,
      size: totalIntermediate,
    });

    // 8. Down projection
    const down = this.createTemp(totalHidden, 'down', temps);
    this.dispatchLinearBias(activated, weights.ffnDownWeight, down, queryLen, intermediateSize, hiddenSize, weights.ffnDownBias!);

    // 9. Residual add
    const residual2 = this.createTemp(totalHidden, 'residual2', temps);
    dispatchAdd({
      device: this.device,
      pipeline: this.addPipeline,
      a: normed1,
      b: down,
      output: residual2,
      size: totalHidden,
    });

    // 10. Final LayerNorm — output (NOT a temp)
    const outputSize = Math.ceil((totalHidden * this.bpe) / 4) * 4;
    const output = this.device.createBuffer({
      size: outputSize,
      usage: GPUBufferUsage.STORAGE,
      label: 'block_output',
    });
    this.dispatchNorm(residual2, output, weights.ffnNormWeight, weights.ffnNormBias, queryLen, hiddenSize, normEpsilon);

    // Cleanup
    for (const buf of temps) {
      buf.destroy();
    }

    return output;
  }

  // ─── Private helpers ────────────────────────────────────────────

  private createTemp(elements: number, label: string, temps: GPUBuffer[]): GPUBuffer {
    const buf = this.device.createBuffer({
      size: Math.ceil((elements * this.bpe) / 4) * 4,
      usage: GPUBufferUsage.STORAGE,
      label,
    });
    temps.push(buf);
    return buf;
  }

  private dispatchNorm(
    input: GPUBuffer,
    output: GPUBuffer,
    gamma: GPUBuffer,
    beta: GPUBuffer | undefined,
    rows: number,
    cols: number,
    epsilon: number,
  ): void {
    dispatchLayerNorm({
      device: this.device,
      pipeline: this.normPipeline,
      input,
      output,
      gamma,
      beta: beta ?? this.dummyBuffer,
      rows,
      cols,
      epsilon,
    });
  }

  private dispatchLinear(
    input: GPUBuffer,
    weight: GPUBuffer,
    output: GPUBuffer,
    M: number,
    K: number,
    N: number,
  ): void {
    dispatchMatmul({
      device: this.device,
      pipeline: this.linearPipeline,
      A: input,
      B: weight, // [N, K] stored; transposeB pipeline reads as [K, N]
      C: output,
      M,
      K,
      N,
    });
  }

  private dispatchLinearBias(
    input: GPUBuffer,
    weight: GPUBuffer,
    output: GPUBuffer,
    M: number,
    K: number,
    N: number,
    bias: GPUBuffer,
  ): void {
    dispatchMatmul({
      device: this.device,
      pipeline: this.linearBiasPipeline!,
      A: input,
      B: weight, // [N, K] stored; transposeB pipeline reads as [K, N]
      C: output,
      M,
      K,
      N,
      bias,
    });
  }
}

// ─── CPU reference ──────────────────────────────────────────────────

/** CPU-side linear: output = input @ weight^T [+ bias] */
function cpuLinear(
  input: Float32Array,
  weight: Float32Array,
  M: number,
  K: number,
  N: number,
  bias?: Float32Array,
): Float32Array {
  return cpuMatmul(input, weight, M, K, N, bias, true);
}

/**
 * CPU reference implementation of a full transformer block forward pass.
 * Matches the GPU TransformerBlock behavior for correctness testing.
 */
export function cpuTransformerBlockForward(
  input: Float32Array,
  seqLen: number,
  config: TransformerBlockConfig,
  weights: {
    attnNormWeight: Float32Array;
    attnNormBias?: Float32Array;
    attnQWeight: Float32Array;
    attnQBias?: Float32Array;
    attnKWeight: Float32Array;
    attnKBias?: Float32Array;
    attnVWeight: Float32Array;
    attnVBias?: Float32Array;
    attnOutWeight: Float32Array;
    attnOutBias?: Float32Array;
    ffnNormWeight: Float32Array;
    ffnNormBias?: Float32Array;
    ffnGateWeight?: Float32Array;
    ffnUpWeight: Float32Array;
    ffnUpBias?: Float32Array;
    ffnDownWeight: Float32Array;
    ffnDownBias?: Float32Array;
  },
  positions?: Uint32Array,
): Float32Array {
  const {
    hiddenSize,
    intermediateSize,
    numAttentionHeads,
    numKVHeads,
    headDim,
    normEpsilon,
    archStyle,
    activation,
    causal,
  } = config;

  if (archStyle === 'pre-norm') {
    return cpuPreNormForward(
      input, seqLen, hiddenSize, intermediateSize,
      numAttentionHeads, numKVHeads, headDim, normEpsilon,
      causal, activation, weights, positions,
    );
  }
  return cpuPostNormForward(
    input, seqLen, hiddenSize, intermediateSize,
    numAttentionHeads, numKVHeads, headDim, normEpsilon,
    causal, weights,
  );
}

/**
 * CPU reference for a single transformer block forward pass with KV-cache.
 * Projects Q/K/V from input, appends K/V to cache, runs cached attention.
 */
export function cpuTransformerBlockForwardWithCache(
  input: Float32Array,
  queryLen: number,
  config: TransformerBlockConfig,
  weights: {
    attnNormWeight: Float32Array;
    attnNormBias?: Float32Array;
    attnQWeight: Float32Array;
    attnQBias?: Float32Array;
    attnKWeight: Float32Array;
    attnKBias?: Float32Array;
    attnVWeight: Float32Array;
    attnVBias?: Float32Array;
    attnOutWeight: Float32Array;
    attnOutBias?: Float32Array;
    ffnNormWeight: Float32Array;
    ffnNormBias?: Float32Array;
    ffnGateWeight?: Float32Array;
    ffnUpWeight: Float32Array;
    ffnUpBias?: Float32Array;
    ffnDownWeight: Float32Array;
    ffnDownBias?: Float32Array;
  },
  cache: CPUKVCache,
  layerIndex: number,
  positions?: Uint32Array,
): Float32Array {
  const {
    hiddenSize,
    intermediateSize,
    numAttentionHeads,
    numKVHeads,
    headDim,
    normEpsilon,
    archStyle,
    activation,
    causal,
  } = config;

  if (archStyle === 'pre-norm') {
    return cpuPreNormCachedForward(
      input, queryLen, hiddenSize, intermediateSize,
      numAttentionHeads, numKVHeads, headDim, normEpsilon,
      causal, activation, weights, cache, layerIndex, positions,
    );
  }
  return cpuPostNormCachedForward(
    input, queryLen, hiddenSize, intermediateSize,
    numAttentionHeads, numKVHeads, headDim, normEpsilon,
    causal, weights, cache, layerIndex,
  );
}

function cpuPreNormCachedForward(
  input: Float32Array,
  queryLen: number,
  hiddenSize: number,
  intermediateSize: number,
  numHeads: number,
  numKVHeads: number,
  headDim: number,
  epsilon: number,
  causal: boolean,
  activation: 'swiglu' | 'gelu',
  w: {
    attnNormWeight: Float32Array;
    attnQWeight: Float32Array;
    attnKWeight: Float32Array;
    attnVWeight: Float32Array;
    attnOutWeight: Float32Array;
    ffnNormWeight: Float32Array;
    ffnGateWeight?: Float32Array;
    ffnUpWeight: Float32Array;
    ffnDownWeight: Float32Array;
  },
  cache: CPUKVCache,
  layerIndex: number,
  positions?: Uint32Array,
): Float32Array {
  // 1. RMSNorm
  const normed1 = cpuRmsNorm(input, w.attnNormWeight, queryLen, hiddenSize, epsilon);

  // 2. Q/K/V projections
  const Q = cpuLinear(normed1, w.attnQWeight, queryLen, hiddenSize, numHeads * headDim);
  const newK = cpuLinear(normed1, w.attnKWeight, queryLen, hiddenSize, numKVHeads * headDim);
  const newV = cpuLinear(normed1, w.attnVWeight, queryLen, hiddenSize, numKVHeads * headDim);

  // 3. RoPE
  let Qr = Q;
  let Kr = newK;
  if (positions) {
    Qr = cpuRope(Q, positions, queryLen, numHeads, headDim);
    Kr = cpuRope(newK, positions, queryLen, numKVHeads, headDim);
  }

  // 4. Append RoPE'd K and V to cache, then read full K/V including new data
  cache.append(layerIndex, Kr, newV, queryLen);
  const kvLen = cache.currentLength + queryLen;
  const fullK = cache.getK(layerIndex, kvLen);
  const fullV = cache.getV(layerIndex, kvLen);

  // 5. Cached attention
  const attnOut = cpuCachedAttention(Qr, fullK, fullV, queryLen, kvLen, numHeads, numKVHeads, headDim, causal);

  // 6. Output projection
  const projected = cpuLinear(attnOut, w.attnOutWeight, queryLen, numHeads * headDim, hiddenSize);

  // 7. Residual
  const residual1 = cpuAdd(input, projected);

  // 8. Second RMSNorm
  const normed2 = cpuRmsNorm(residual1, w.ffnNormWeight, queryLen, hiddenSize, epsilon);

  // 9. FFN
  let ffnOut: Float32Array;
  if (activation === 'swiglu' && w.ffnGateWeight) {
    const gate = cpuLinear(normed2, w.ffnGateWeight, queryLen, hiddenSize, intermediateSize);
    const up = cpuLinear(normed2, w.ffnUpWeight, queryLen, hiddenSize, intermediateSize);
    const gateActivated = cpuSilu(gate);
    const gated = cpuMul(gateActivated, up);
    ffnOut = cpuLinear(gated, w.ffnDownWeight, queryLen, intermediateSize, hiddenSize);
  } else {
    const up = cpuLinear(normed2, w.ffnUpWeight, queryLen, hiddenSize, intermediateSize);
    const activated = cpuGelu(up);
    ffnOut = cpuLinear(activated, w.ffnDownWeight, queryLen, intermediateSize, hiddenSize);
  }

  return cpuAdd(residual1, ffnOut);
}

function cpuPostNormCachedForward(
  input: Float32Array,
  queryLen: number,
  hiddenSize: number,
  intermediateSize: number,
  numHeads: number,
  numKVHeads: number,
  headDim: number,
  epsilon: number,
  causal: boolean,
  w: {
    attnNormWeight: Float32Array;
    attnNormBias?: Float32Array;
    attnQWeight: Float32Array;
    attnQBias?: Float32Array;
    attnKWeight: Float32Array;
    attnKBias?: Float32Array;
    attnVWeight: Float32Array;
    attnVBias?: Float32Array;
    attnOutWeight: Float32Array;
    attnOutBias?: Float32Array;
    ffnNormWeight: Float32Array;
    ffnNormBias?: Float32Array;
    ffnUpWeight: Float32Array;
    ffnUpBias?: Float32Array;
    ffnDownWeight: Float32Array;
    ffnDownBias?: Float32Array;
  },
  cache: CPUKVCache,
  layerIndex: number,
): Float32Array {
  // 1. Q/K/V projections (with bias)
  const Q = cpuLinear(input, w.attnQWeight, queryLen, hiddenSize, numHeads * headDim, w.attnQBias);
  const newK = cpuLinear(input, w.attnKWeight, queryLen, hiddenSize, numKVHeads * headDim, w.attnKBias);
  const newV = cpuLinear(input, w.attnVWeight, queryLen, hiddenSize, numKVHeads * headDim, w.attnVBias);

  // 2. Append to cache, then read full K/V including new data
  cache.append(layerIndex, newK, newV, queryLen);
  const kvLen = cache.currentLength + queryLen;
  const fullK = cache.getK(layerIndex, kvLen);
  const fullV = cache.getV(layerIndex, kvLen);

  // 3. Cached attention
  const attnOut = cpuCachedAttention(Q, fullK, fullV, queryLen, kvLen, numHeads, numKVHeads, headDim, causal);

  // 5. Output projection
  const projected = cpuLinear(attnOut, w.attnOutWeight, queryLen, numHeads * headDim, hiddenSize, w.attnOutBias);

  // 6. Residual + LayerNorm
  const residual1 = cpuAdd(input, projected);
  const normed1 = cpuLayerNorm(
    residual1, w.attnNormWeight, w.attnNormBias ?? new Float32Array(hiddenSize),
    queryLen, hiddenSize, epsilon,
  );

  // 7. FFN
  const intermediate = cpuLinear(normed1, w.ffnUpWeight, queryLen, hiddenSize, intermediateSize, w.ffnUpBias);
  const activated = cpuGelu(intermediate);
  const down = cpuLinear(activated, w.ffnDownWeight, queryLen, intermediateSize, hiddenSize, w.ffnDownBias);

  // 8. Residual + LayerNorm
  const residual2 = cpuAdd(normed1, down);
  return cpuLayerNorm(
    residual2, w.ffnNormWeight, w.ffnNormBias ?? new Float32Array(hiddenSize),
    queryLen, hiddenSize, epsilon,
  );
}

function cpuPreNormForward(
  input: Float32Array,
  seqLen: number,
  hiddenSize: number,
  intermediateSize: number,
  numHeads: number,
  numKVHeads: number,
  headDim: number,
  epsilon: number,
  causal: boolean,
  activation: 'swiglu' | 'gelu',
  w: {
    attnNormWeight: Float32Array;
    attnQWeight: Float32Array;
    attnKWeight: Float32Array;
    attnVWeight: Float32Array;
    attnOutWeight: Float32Array;
    ffnNormWeight: Float32Array;
    ffnGateWeight?: Float32Array;
    ffnUpWeight: Float32Array;
    ffnDownWeight: Float32Array;
  },
  positions?: Uint32Array,
): Float32Array {
  // 1. RMSNorm
  const normed1 = cpuRmsNorm(input, w.attnNormWeight, seqLen, hiddenSize, epsilon);

  // 2. Q/K/V projections
  const Q = cpuLinear(normed1, w.attnQWeight, seqLen, hiddenSize, numHeads * headDim);
  const K = cpuLinear(normed1, w.attnKWeight, seqLen, hiddenSize, numKVHeads * headDim);
  const V = cpuLinear(normed1, w.attnVWeight, seqLen, hiddenSize, numKVHeads * headDim);

  // 3. RoPE
  let Qr = Q;
  let Kr = K;
  if (positions) {
    Qr = cpuRope(Q, positions, seqLen, numHeads, headDim);
    Kr = cpuRope(K, positions, seqLen, numKVHeads, headDim);
  }

  // 4. Attention
  const attnOut = cpuAttention(Qr, Kr, V, seqLen, numHeads, numKVHeads, headDim, causal);

  // 5. Output projection
  const projected = cpuLinear(attnOut, w.attnOutWeight, seqLen, numHeads * headDim, hiddenSize);

  // 6. Residual
  const residual1 = cpuAdd(input, projected);

  // 7. Second RMSNorm
  const normed2 = cpuRmsNorm(residual1, w.ffnNormWeight, seqLen, hiddenSize, epsilon);

  // 8. FFN (SwiGLU)
  let ffnOut: Float32Array;
  if (activation === 'swiglu' && w.ffnGateWeight) {
    const gate = cpuLinear(normed2, w.ffnGateWeight, seqLen, hiddenSize, intermediateSize);
    const up = cpuLinear(normed2, w.ffnUpWeight, seqLen, hiddenSize, intermediateSize);
    const gateActivated = cpuSilu(gate);
    const gated = cpuMul(gateActivated, up);
    ffnOut = cpuLinear(gated, w.ffnDownWeight, seqLen, intermediateSize, hiddenSize);
  } else {
    const up = cpuLinear(normed2, w.ffnUpWeight, seqLen, hiddenSize, intermediateSize);
    const activated = cpuGelu(up);
    ffnOut = cpuLinear(activated, w.ffnDownWeight, seqLen, intermediateSize, hiddenSize);
  }

  // 9. Final residual
  return cpuAdd(residual1, ffnOut);
}

function cpuPostNormForward(
  input: Float32Array,
  seqLen: number,
  hiddenSize: number,
  intermediateSize: number,
  numHeads: number,
  numKVHeads: number,
  headDim: number,
  epsilon: number,
  causal: boolean,
  w: {
    attnNormWeight: Float32Array;
    attnNormBias?: Float32Array;
    attnQWeight: Float32Array;
    attnQBias?: Float32Array;
    attnKWeight: Float32Array;
    attnKBias?: Float32Array;
    attnVWeight: Float32Array;
    attnVBias?: Float32Array;
    attnOutWeight: Float32Array;
    attnOutBias?: Float32Array;
    ffnNormWeight: Float32Array;
    ffnNormBias?: Float32Array;
    ffnUpWeight: Float32Array;
    ffnUpBias?: Float32Array;
    ffnDownWeight: Float32Array;
    ffnDownBias?: Float32Array;
  },
): Float32Array {
  // 1. Q/K/V projections (with bias)
  const Q = cpuLinear(input, w.attnQWeight, seqLen, hiddenSize, numHeads * headDim, w.attnQBias);
  const K = cpuLinear(input, w.attnKWeight, seqLen, hiddenSize, numKVHeads * headDim, w.attnKBias);
  const V = cpuLinear(input, w.attnVWeight, seqLen, hiddenSize, numKVHeads * headDim, w.attnVBias);

  // 2. Attention
  const attnOut = cpuAttention(Q, K, V, seqLen, numHeads, numKVHeads, headDim, causal);

  // 3. Output projection
  const projected = cpuLinear(attnOut, w.attnOutWeight, seqLen, numHeads * headDim, hiddenSize, w.attnOutBias);

  // 4. Residual + LayerNorm
  const residual1 = cpuAdd(input, projected);
  const normed1 = cpuLayerNorm(
    residual1, w.attnNormWeight, w.attnNormBias ?? new Float32Array(hiddenSize),
    seqLen, hiddenSize, epsilon,
  );

  // 5. FFN intermediate + GELU
  const intermediate = cpuLinear(normed1, w.ffnUpWeight, seqLen, hiddenSize, intermediateSize, w.ffnUpBias);
  const activated = cpuGelu(intermediate);

  // 6. FFN down + residual + LayerNorm
  const down = cpuLinear(activated, w.ffnDownWeight, seqLen, intermediateSize, hiddenSize, w.ffnDownBias);
  const residual2 = cpuAdd(normed1, down);
  return cpuLayerNorm(
    residual2, w.ffnNormWeight, w.ffnNormBias ?? new Float32Array(hiddenSize),
    seqLen, hiddenSize, epsilon,
  );
}
