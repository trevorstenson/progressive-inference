/**
 * Tracks progressive inference quality over time.
 *
 * Computes task-specific confidence scores:
 * - Generation: probability of the selected token (from sampling)
 * - Classification: top class probability
 * - Embedding: cosine similarity between current and previous output (stability)
 *
 * Maintains a history of QualitySnapshot records within a session.
 */

import type { QualitySnapshot } from '../types.js';

export type QualityTask = 'generation' | 'classification' | 'embedding';

/** Options passed when recording a quality snapshot */
export interface QualityRecordOptions {
  layersUsed: number;
  layersTotal: number;
  output: unknown;
  /** Token probability from sampling (generation task only) */
  tokenProbability?: number;
}

/**
 * Compute cosine similarity between two Float32Arrays.
 * Returns 0 if inputs are empty or have different lengths.
 */
export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

export class QualityTracker {
  private task: QualityTask;
  private history: QualitySnapshot[] = [];
  private previousEmbedding: Float32Array | null = null;

  constructor(task: QualityTask) {
    this.task = task;
  }

  /**
   * Record a quality snapshot after an inference call.
   * Computes task-specific confidence and appends to history.
   */
  record(options: QualityRecordOptions): QualitySnapshot {
    const { layersUsed, layersTotal, output } = options;

    let confidence: number;
    switch (this.task) {
      case 'generation':
        confidence = this.computeGenerationConfidence(options);
        break;
      case 'classification':
        confidence = this.computeClassificationConfidence(output);
        break;
      case 'embedding':
        confidence = this.computeEmbeddingConfidence(output);
        break;
    }

    const snapshot: QualitySnapshot = { layersUsed, layersTotal, confidence, output };
    this.history.push(snapshot);
    return snapshot;
  }

  /** Return a copy of the full quality history */
  getHistory(): QualitySnapshot[] {
    return [...this.history];
  }

  /** Reset history and internal state */
  clear(): void {
    this.history = [];
    this.previousEmbedding = null;
  }

  // ─── Private confidence computations ─────────────────────────────

  private computeGenerationConfidence(options: QualityRecordOptions): number {
    // Use token probability from sampling when available
    if (options.tokenProbability !== undefined && options.tokenProbability >= 0) {
      return options.tokenProbability;
    }
    // Fallback: layer ratio
    return options.layersTotal > 0 ? options.layersUsed / options.layersTotal : 0;
  }

  private computeClassificationConfidence(output: unknown): number {
    if (Array.isArray(output) && output.length > 0) {
      // Output is { label: string, score: number }[]
      let maxScore = 0;
      for (const item of output) {
        if (typeof item === 'object' && item !== null && 'score' in item) {
          const score = (item as { score: number }).score;
          if (score > maxScore) maxScore = score;
        }
      }
      return maxScore;
    }
    return 0;
  }

  private computeEmbeddingConfidence(output: unknown): number {
    if (output instanceof Float32Array) {
      if (this.previousEmbedding) {
        const similarity = cosineSimilarity(this.previousEmbedding, output);
        this.previousEmbedding = new Float32Array(output);
        return similarity;
      }
      // First inference — store embedding, return 0 (no reference to compare)
      this.previousEmbedding = new Float32Array(output);
      return 0;
    }
    return 0;
  }
}
