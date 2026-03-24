/**
 * CPU-side sampling and token decoding strategies for autoregressive text generation.
 * All operations run on CPU after logits have been copied back from the GPU.
 */

/** Configuration for token sampling */
export interface SamplingConfig {
  /** Temperature for scaling logits. 0 = greedy, >0 = sampling. Default: 1.0 */
  temperature?: number;
  /** Top-k: only consider the k highest logits. 0 = disabled. Default: 0 */
  topK?: number;
  /** Top-p (nucleus): keep smallest set of tokens with cumulative prob >= p. 1.0 = disabled. Default: 1.0 */
  topP?: number;
  /** Repetition penalty: scale down logits for tokens already in the sequence. 1.0 = disabled. Default: 1.0 */
  repetitionPenalty?: number;
}

/** Result of sampling a single token */
export interface SamplingResult {
  /** Selected token ID */
  tokenId: number;
  /** Probability of the selected token (after softmax) */
  probability: number;
}

/**
 * Apply temperature scaling to logits.
 * Divides logits by temperature, making the distribution sharper (temp < 1) or flatter (temp > 1).
 */
export function applyTemperature(logits: Float32Array, temperature: number): Float32Array {
  if (temperature <= 0) {
    throw new Error('Temperature must be > 0. Use greedy decoding for deterministic output.');
  }
  const scaled = new Float32Array(logits.length);
  const invTemp = 1.0 / temperature;
  for (let i = 0; i < logits.length; i++) {
    scaled[i] = logits[i] * invTemp;
  }
  return scaled;
}

/**
 * Apply repetition penalty to logits for tokens that appear in the existing sequence.
 * Tokens already generated have their logits divided (if positive) or multiplied (if negative) by the penalty.
 */
export function applyRepetitionPenalty(
  logits: Float32Array,
  existingTokenIds: number[],
  penalty: number,
): Float32Array {
  if (penalty === 1.0) return logits;
  const result = new Float32Array(logits);
  const seen = new Set(existingTokenIds);
  for (const id of seen) {
    if (id >= 0 && id < result.length) {
      if (result[id] > 0) {
        result[id] /= penalty;
      } else {
        result[id] *= penalty;
      }
    }
  }
  return result;
}

/**
 * Compute softmax probabilities from logits (numerically stable).
 */
export function softmax(logits: Float32Array): Float32Array {
  const probs = new Float32Array(logits.length);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i];
  }
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    probs[i] = Math.exp(logits[i] - max);
    sum += probs[i];
  }
  for (let i = 0; i < logits.length; i++) {
    probs[i] /= sum;
  }
  return probs;
}

/**
 * Greedy decoding: return the token with the highest logit value (argmax).
 */
export function greedyDecode(logits: Float32Array): SamplingResult {
  let maxVal = -Infinity;
  let maxIdx = 0;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) {
      maxVal = logits[i];
      maxIdx = i;
    }
  }
  const probs = softmax(logits);
  return { tokenId: maxIdx, probability: probs[maxIdx] };
}

/**
 * Apply top-k filtering: zero out all logits except the k highest.
 * Returns a new logits array with non-top-k values set to -Infinity.
 */
export function applyTopK(logits: Float32Array, k: number): Float32Array {
  if (k <= 0 || k >= logits.length) return logits;

  // Find the k-th largest value using a partial sort
  const indices = Array.from({ length: logits.length }, (_, i) => i);
  indices.sort((a, b) => logits[b] - logits[a]);

  const threshold = logits[indices[k - 1]];
  const result = new Float32Array(logits.length);

  // Keep values >= threshold, but limit to exactly k tokens
  let kept = 0;
  for (let i = 0; i < indices.length && kept < k; i++) {
    const idx = indices[i];
    result[idx] = logits[idx];
    kept++;
  }

  // Set all others to -Infinity
  for (let i = 0; i < result.length; i++) {
    if (result[i] === 0 && logits[i] !== 0) {
      result[i] = -Infinity;
    } else if (result[i] === 0 && logits[i] === 0) {
      // Check if this index was in the top-k
      let inTopK = false;
      for (let j = 0; j < k; j++) {
        if (indices[j] === i) { inTopK = true; break; }
      }
      if (!inTopK) result[i] = -Infinity;
    }
  }

  return result;
}

/**
 * Apply top-p (nucleus) filtering: keep the smallest set of tokens whose
 * cumulative probability is >= p.
 * Returns a new logits array with filtered-out values set to -Infinity.
 */
export function applyTopP(logits: Float32Array, p: number): Float32Array {
  if (p >= 1.0) return logits;
  if (p <= 0.0) {
    throw new Error('Top-p must be > 0');
  }

  const probs = softmax(logits);

  // Sort by probability descending
  const indices = Array.from({ length: probs.length }, (_, i) => i);
  indices.sort((a, b) => probs[b] - probs[a]);

  // Find the cutoff: smallest set with cumulative prob >= p
  let cumulative = 0;
  let cutoffIdx = 0;
  for (let i = 0; i < indices.length; i++) {
    cumulative += probs[indices[i]];
    cutoffIdx = i;
    if (cumulative >= p) break;
  }

  // Build kept set
  const kept = new Set<number>();
  for (let i = 0; i <= cutoffIdx; i++) {
    kept.add(indices[i]);
  }

  const result = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    result[i] = kept.has(i) ? logits[i] : -Infinity;
  }
  return result;
}

/**
 * Sample a token from a probability distribution using multinomial sampling.
 * Uses a uniform random number to select from the cumulative distribution.
 */
export function multinomialSample(probs: Float32Array, random?: number): SamplingResult {
  const r = random ?? Math.random();
  let cumulative = 0;
  for (let i = 0; i < probs.length; i++) {
    cumulative += probs[i];
    if (r < cumulative) {
      return { tokenId: i, probability: probs[i] };
    }
  }
  // Fallback to last token (handles floating-point rounding)
  return { tokenId: probs.length - 1, probability: probs[probs.length - 1] };
}

/**
 * Full sampling pipeline: applies all configured strategies and returns the selected token.
 *
 * Pipeline order:
 * 1. Repetition penalty (if penalty > 1.0)
 * 2. Temperature scaling (if temperature > 0, else greedy)
 * 3. Top-k filtering (if topK > 0)
 * 4. Top-p filtering (if topP < 1.0)
 * 5. Softmax → multinomial sampling (or greedy if temperature === 0)
 */
export function sampleToken(
  logits: Float32Array,
  config?: SamplingConfig,
  existingTokenIds?: number[],
  random?: number,
): SamplingResult {
  const temperature = config?.temperature ?? 1.0;
  const topK = config?.topK ?? 0;
  const topP = config?.topP ?? 1.0;
  const repetitionPenalty = config?.repetitionPenalty ?? 1.0;

  let processed = logits;

  // 1. Apply repetition penalty
  if (repetitionPenalty !== 1.0 && existingTokenIds && existingTokenIds.length > 0) {
    processed = applyRepetitionPenalty(processed, existingTokenIds, repetitionPenalty);
  }

  // 2. Greedy decoding shortcut (temperature === 0)
  if (temperature === 0) {
    return greedyDecode(processed);
  }

  // 3. Temperature scaling
  if (temperature !== 1.0) {
    processed = applyTemperature(processed, temperature);
  }

  // 4. Top-k filtering
  if (topK > 0) {
    processed = applyTopK(processed, topK);
  }

  // 5. Top-p filtering
  if (topP < 1.0) {
    processed = applyTopP(processed, topP);
  }

  // 6. Sample from the distribution
  const probs = softmax(processed);
  return multinomialSample(probs, random);
}
