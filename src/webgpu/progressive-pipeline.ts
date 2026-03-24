import { TransformerBlock, type TransformerBlockWeights, type TransformerBlockConfig, cpuTransformerBlockForward } from './transformer-block.js';
import { EarlyExitHead, type EarlyExitHeadWeights, type EarlyExitHeadConfig, cpuEarlyExitForward } from './early-exit-head.js';

// ─── Types ──────────────────────────────────────────────────────────

export interface ProgressivePipelineResult {
  /** Output GPU buffer from the early-exit head (caller owns, must destroy) */
  output: GPUBuffer;
  /** Number of contiguous transformer blocks actually executed */
  layersUsed: number;
  /** Total number of layers in the model */
  layersTotal: number;
  /** Confidence proxy: layersUsed / layersTotal (0 when no blocks ready) */
  confidence: number;
}

// ─── ProgressivePipeline class ──────────────────────────────────────

/**
 * Executes available transformer blocks in sequence and produces output
 * via an early-exit head. Inference runs with whatever layers have
 * downloaded so far — quality improves as more blocks become available.
 *
 * Blocks are executed in contiguous order starting from index 0.
 * If block N is missing, only blocks 0..(N-1) run even if later blocks
 * are available.
 */
export class ProgressivePipeline {
  private blocks: (TransformerBlock | null)[];
  private earlyExitHead: EarlyExitHead;
  private _layersTotal: number;

  constructor(layersTotal: number, earlyExitHead: EarlyExitHead) {
    if (layersTotal < 0) {
      throw new Error('layersTotal must be non-negative');
    }
    this._layersTotal = layersTotal;
    this.blocks = new Array(layersTotal).fill(null);
    this.earlyExitHead = earlyExitHead;
  }

  /** Total number of layers in the model */
  get layersTotal(): number {
    return this._layersTotal;
  }

  /** Number of contiguous blocks available from index 0 */
  get layersReady(): number {
    let count = 0;
    for (let i = 0; i < this.blocks.length; i++) {
      if (this.blocks[i] !== null) count++;
      else break;
    }
    return count;
  }

  /** Register a transformer block at a specific layer index */
  setBlock(index: number, block: TransformerBlock): void {
    if (index < 0 || index >= this._layersTotal) {
      throw new Error(`Block index ${index} out of range [0, ${this._layersTotal})`);
    }
    this.blocks[index] = block;
  }

  /** Remove a block at a specific layer index */
  removeBlock(index: number): void {
    if (index >= 0 && index < this._layersTotal) {
      this.blocks[index] = null;
    }
  }

  /** Check if a specific block is available */
  hasBlock(index: number): boolean {
    return index >= 0 && index < this._layersTotal && this.blocks[index] !== null;
  }

  /**
   * Execute the progressive pipeline.
   *
   * Runs contiguous transformer blocks starting from index 0, then applies
   * the early-exit head to produce output. If no blocks are ready, the
   * early-exit head runs directly on the embeddings input.
   *
   * Intermediate buffers between blocks are destroyed after use. The caller
   * owns and must destroy both the input embeddings and the returned output buffer.
   *
   * @param embeddings - Token embedding buffer [seqLen, hiddenSize]
   * @param seqLen - Sequence length
   * @param blockWeights - Weights per block (indexed by layer); null entries skipped
   * @param earlyExitWeights - Weights for the early-exit head
   * @param positions - Optional position indices buffer for RoPE
   */
  forward(
    embeddings: GPUBuffer,
    seqLen: number,
    blockWeights: (TransformerBlockWeights | null)[],
    earlyExitWeights: EarlyExitHeadWeights,
    positions?: GPUBuffer,
  ): ProgressivePipelineResult {
    let current = embeddings;
    let layersUsed = 0;
    const intermediateBuffers: GPUBuffer[] = [];

    // Execute contiguous blocks from index 0
    for (let i = 0; i < this.blocks.length; i++) {
      const block = this.blocks[i];
      const weights = blockWeights[i];
      if (!block || !weights) break;

      const output = block.forward(current, seqLen, weights, positions);

      // Track intermediate buffers (not the original embeddings input)
      if (current !== embeddings) {
        intermediateBuffers.push(current);
      }
      current = output;
      layersUsed++;
    }

    // Apply early-exit head to the output of the last available block
    // (or directly to embeddings if no blocks are ready)
    const output = this.earlyExitHead.forward(current, seqLen, earlyExitWeights);

    // Destroy intermediate block outputs
    for (const buf of intermediateBuffers) {
      buf.destroy();
    }
    // Destroy the last block's output buffer (early-exit head creates its own)
    if (current !== embeddings) {
      current.destroy();
    }

    const confidence = this._layersTotal > 0 ? layersUsed / this._layersTotal : 0;

    return {
      output,
      layersUsed,
      layersTotal: this._layersTotal,
      confidence,
    };
  }

  /**
   * Release references to blocks and early-exit head.
   * Does NOT dispose the blocks or head — the caller owns those.
   */
  dispose(): void {
    this.blocks.fill(null);
  }
}

// ─── CPU reference ──────────────────────────────────────────────────

/**
 * CPU reference implementation of the progressive pipeline forward pass.
 * Chains transformer block forwards and applies the early-exit head.
 */
export function cpuProgressivePipelineForward(
  embeddings: Float32Array,
  seqLen: number,
  blockConfigs: TransformerBlockConfig[],
  blockWeights: {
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
  }[],
  earlyExitConfig: EarlyExitHeadConfig,
  earlyExitWeights: {
    normWeight: Float32Array;
    normBias?: Float32Array;
    projectionWeight?: Float32Array;
    projectionBias?: Float32Array;
  },
  positions?: Uint32Array,
): { output: Float32Array; layersUsed: number } {
  let current = embeddings;

  // Run contiguous transformer blocks
  const layersUsed = blockConfigs.length;
  for (let i = 0; i < layersUsed; i++) {
    current = cpuTransformerBlockForward(current, seqLen, blockConfigs[i], blockWeights[i], positions);
  }

  // Apply early-exit head
  const output = cpuEarlyExitForward(current, seqLen, earlyExitConfig, earlyExitWeights);

  return { output, layersUsed };
}
