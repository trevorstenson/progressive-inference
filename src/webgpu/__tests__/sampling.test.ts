import { describe, it, expect } from 'vitest';
import {
  applyTemperature,
  applyRepetitionPenalty,
  softmax,
  greedyDecode,
  applyTopK,
  applyTopP,
  multinomialSample,
  sampleToken,
} from '../sampling.js';

describe('softmax', () => {
  it('produces valid probability distribution', () => {
    const logits = new Float32Array([1.0, 2.0, 3.0]);
    const probs = softmax(logits);

    // Sum to 1
    const sum = probs.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1.0, 5);

    // All non-negative
    for (const p of probs) {
      expect(p).toBeGreaterThanOrEqual(0);
    }

    // Higher logit → higher probability
    expect(probs[2]).toBeGreaterThan(probs[1]);
    expect(probs[1]).toBeGreaterThan(probs[0]);
  });

  it('is numerically stable with large values', () => {
    const logits = new Float32Array([1000, 1001, 1002]);
    const probs = softmax(logits);
    const sum = probs.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1.0, 5);
    expect(probs[2]).toBeGreaterThan(probs[1]);
  });

  it('produces uniform distribution for equal logits', () => {
    const logits = new Float32Array([5.0, 5.0, 5.0]);
    const probs = softmax(logits);
    for (const p of probs) {
      expect(p).toBeCloseTo(1 / 3, 5);
    }
  });
});

describe('applyTemperature', () => {
  it('divides logits by temperature', () => {
    const logits = new Float32Array([2.0, 4.0, 6.0]);
    const scaled = applyTemperature(logits, 2.0);
    expect(scaled[0]).toBeCloseTo(1.0, 5);
    expect(scaled[1]).toBeCloseTo(2.0, 5);
    expect(scaled[2]).toBeCloseTo(3.0, 5);
  });

  it('low temperature sharpens distribution', () => {
    const logits = new Float32Array([1.0, 2.0, 3.0]);
    const highTemp = softmax(applyTemperature(logits, 10.0));
    const lowTemp = softmax(applyTemperature(logits, 0.1));

    // Low temperature: top token gets much higher probability
    expect(lowTemp[2]).toBeGreaterThan(highTemp[2]);
    // High temperature: more uniform
    expect(highTemp[0]).toBeGreaterThan(lowTemp[0]);
  });

  it('throws for non-positive temperature', () => {
    const logits = new Float32Array([1.0, 2.0]);
    expect(() => applyTemperature(logits, 0)).toThrow('Temperature must be > 0');
    expect(() => applyTemperature(logits, -1)).toThrow('Temperature must be > 0');
  });

  it('temperature 1.0 preserves logits', () => {
    const logits = new Float32Array([1.0, 2.0, 3.0]);
    const scaled = applyTemperature(logits, 1.0);
    for (let i = 0; i < logits.length; i++) {
      expect(scaled[i]).toBeCloseTo(logits[i], 5);
    }
  });
});

describe('greedyDecode', () => {
  it('selects token with highest logit', () => {
    const logits = new Float32Array([0.1, 0.5, 0.9, 0.3]);
    const result = greedyDecode(logits);
    expect(result.tokenId).toBe(2);
    expect(result.probability).toBeGreaterThan(0);
  });

  it('returns correct probability for selected token', () => {
    const logits = new Float32Array([0.0, 10.0, 0.0]);
    const result = greedyDecode(logits);
    expect(result.tokenId).toBe(1);
    // exp(10) >> exp(0), so probability should be close to 1
    expect(result.probability).toBeGreaterThan(0.99);
  });

  it('handles negative logits', () => {
    const logits = new Float32Array([-3.0, -2.0, -1.0]);
    const result = greedyDecode(logits);
    expect(result.tokenId).toBe(2);
  });

  it('picks first occurrence on tie', () => {
    const logits = new Float32Array([5.0, 5.0, 3.0]);
    const result = greedyDecode(logits);
    expect(result.tokenId).toBe(0);
  });
});

describe('applyTopK', () => {
  it('keeps only top-k tokens', () => {
    const logits = new Float32Array([1.0, 5.0, 3.0, 2.0, 4.0]);
    const filtered = applyTopK(logits, 2);

    // Indices 1 (5.0) and 4 (4.0) should be kept
    expect(filtered[1]).toBe(5.0);
    expect(filtered[4]).toBe(4.0);
    expect(filtered[0]).toBe(-Infinity);
    expect(filtered[2]).toBe(-Infinity);
    expect(filtered[3]).toBe(-Infinity);
  });

  it('k >= vocab size returns original logits', () => {
    const logits = new Float32Array([1.0, 2.0, 3.0]);
    const filtered = applyTopK(logits, 5);
    for (let i = 0; i < logits.length; i++) {
      expect(filtered[i]).toBe(logits[i]);
    }
  });

  it('k=0 returns original logits (disabled)', () => {
    const logits = new Float32Array([1.0, 2.0, 3.0]);
    const filtered = applyTopK(logits, 0);
    for (let i = 0; i < logits.length; i++) {
      expect(filtered[i]).toBe(logits[i]);
    }
  });

  it('k=1 keeps only the maximum', () => {
    const logits = new Float32Array([1.0, 3.0, 2.0]);
    const filtered = applyTopK(logits, 1);
    expect(filtered[1]).toBe(3.0);
    expect(filtered[0]).toBe(-Infinity);
    expect(filtered[2]).toBe(-Infinity);
  });

  it('softmax after top-k concentrates probability on kept tokens', () => {
    const logits = new Float32Array([1.0, 5.0, 3.0, 2.0, 4.0]);
    const filtered = applyTopK(logits, 2);
    const probs = softmax(filtered);
    // All probability on indices 1 and 4
    expect(probs[0]).toBeCloseTo(0, 5);
    expect(probs[2]).toBeCloseTo(0, 5);
    expect(probs[3]).toBeCloseTo(0, 5);
    expect(probs[1] + probs[4]).toBeCloseTo(1.0, 5);
  });
});

describe('applyTopP', () => {
  it('keeps smallest set with cumulative prob >= p', () => {
    // Create logits where one token dominates
    const logits = new Float32Array([0.0, 0.0, 10.0, 0.0]);
    const filtered = applyTopP(logits, 0.9);
    // Token 2 has most probability, should be kept
    expect(filtered[2]).toBe(10.0);
  });

  it('p=1.0 returns original logits (disabled)', () => {
    const logits = new Float32Array([1.0, 2.0, 3.0]);
    const filtered = applyTopP(logits, 1.0);
    for (let i = 0; i < logits.length; i++) {
      expect(filtered[i]).toBe(logits[i]);
    }
  });

  it('throws for p <= 0', () => {
    const logits = new Float32Array([1.0, 2.0]);
    expect(() => applyTopP(logits, 0)).toThrow('Top-p must be > 0');
    expect(() => applyTopP(logits, -0.5)).toThrow('Top-p must be > 0');
  });

  it('small p keeps fewer tokens', () => {
    const logits = new Float32Array([1.0, 2.0, 3.0, 4.0, 5.0]);
    const narrowFiltered = applyTopP(logits, 0.5);
    const wideFiltered = applyTopP(logits, 0.95);

    const narrowKept = Array.from(narrowFiltered).filter((v) => v !== -Infinity).length;
    const wideKept = Array.from(wideFiltered).filter((v) => v !== -Infinity).length;
    expect(narrowKept).toBeLessThanOrEqual(wideKept);
  });

  it('filtered distribution sums to 1 after softmax', () => {
    const logits = new Float32Array([1.0, 3.0, 2.0, 5.0, 0.5]);
    const filtered = applyTopP(logits, 0.7);
    const probs = softmax(filtered);
    const sum = probs.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1.0, 5);
  });
});

describe('applyRepetitionPenalty', () => {
  it('reduces positive logits for repeated tokens', () => {
    const logits = new Float32Array([3.0, 5.0, 2.0]);
    const result = applyRepetitionPenalty(logits, [1], 2.0);
    expect(result[0]).toBe(3.0); // unchanged
    expect(result[1]).toBe(2.5); // 5.0 / 2.0
    expect(result[2]).toBe(2.0); // unchanged
  });

  it('amplifies negative logits for repeated tokens', () => {
    const logits = new Float32Array([-3.0, 2.0, -1.0]);
    const result = applyRepetitionPenalty(logits, [0, 2], 2.0);
    expect(result[0]).toBe(-6.0); // -3.0 * 2.0
    expect(result[1]).toBe(2.0); // unchanged
    expect(result[2]).toBe(-2.0); // -1.0 * 2.0
  });

  it('penalty of 1.0 is a no-op', () => {
    const logits = new Float32Array([1.0, 2.0, 3.0]);
    const result = applyRepetitionPenalty(logits, [0, 1, 2], 1.0);
    // Returns same reference when penalty is 1.0
    expect(result).toBe(logits);
  });

  it('handles duplicate token IDs', () => {
    const logits = new Float32Array([4.0, 2.0]);
    const result = applyRepetitionPenalty(logits, [0, 0, 0], 2.0);
    // Should only penalize once
    expect(result[0]).toBe(2.0);
  });

  it('ignores out-of-range token IDs', () => {
    const logits = new Float32Array([1.0, 2.0]);
    const result = applyRepetitionPenalty(logits, [5, -1, 100], 2.0);
    expect(result[0]).toBe(1.0);
    expect(result[1]).toBe(2.0);
  });

  it('makes repeated tokens less likely to be sampled', () => {
    const logits = new Float32Array([3.0, 3.0, 1.0]);
    const penalized = applyRepetitionPenalty(logits, [0], 2.0);
    const probs = softmax(penalized);
    // Token 0 was penalized, so token 1 should now be most probable
    expect(probs[1]).toBeGreaterThan(probs[0]);
  });
});

describe('multinomialSample', () => {
  it('samples from distribution using provided random value', () => {
    // Probs: [0.2, 0.3, 0.5]
    const probs = new Float32Array([0.2, 0.3, 0.5]);

    // r=0.1 → cumulative 0.2 > 0.1, select token 0
    expect(multinomialSample(probs, 0.1).tokenId).toBe(0);

    // r=0.3 → cumulative 0.2 < 0.3, 0.5 > 0.3, select token 1
    expect(multinomialSample(probs, 0.3).tokenId).toBe(1);

    // r=0.6 → cumulative 0.2 < 0.6, 0.5 < 0.6, 1.0 > 0.6, select token 2
    expect(multinomialSample(probs, 0.6).tokenId).toBe(2);
  });

  it('returns probability of selected token', () => {
    const probs = new Float32Array([0.2, 0.3, 0.5]);
    const result = multinomialSample(probs, 0.6);
    expect(result.probability).toBeCloseTo(0.5, 5);
  });

  it('handles edge case r=0 (selects first non-zero token)', () => {
    const probs = new Float32Array([0.0, 0.5, 0.5]);
    // r=0 < cumulative of 0.0? No. 0 < 0.5? Yes, select token 1
    const result = multinomialSample(probs, 0.0);
    expect(result.tokenId).toBe(1);
  });

  it('handles edge case near r=1 (selects last token)', () => {
    const probs = new Float32Array([0.3, 0.3, 0.4]);
    const result = multinomialSample(probs, 0.999);
    expect(result.tokenId).toBe(2);
  });

  it('falls back to last token for rounding issues', () => {
    const probs = new Float32Array([0.3, 0.3, 0.3]); // sums to 0.9 due to float
    const result = multinomialSample(probs, 0.95);
    expect(result.tokenId).toBe(2); // fallback
  });
});

describe('sampleToken', () => {
  it('greedy: temperature=0 selects argmax', () => {
    const logits = new Float32Array([1.0, 5.0, 3.0, 2.0]);
    const result = sampleToken(logits, { temperature: 0 });
    expect(result.tokenId).toBe(1);
  });

  it('default config (temperature=1, no filtering) samples from full distribution', () => {
    // With known random value, should produce deterministic result
    const logits = new Float32Array([0.0, 0.0, 10.0, 0.0]);
    const result = sampleToken(logits, {}, undefined, 0.5);
    // Token 2 dominates, should be selected
    expect(result.tokenId).toBe(2);
  });

  it('top-k filtering restricts sampling to top-k tokens', () => {
    const logits = new Float32Array([1.0, 5.0, 3.0, 2.0, 4.0]);
    // With top-k=2, only tokens 1 (5.0) and 4 (4.0) should be possible
    const result = sampleToken(logits, { topK: 2 }, undefined, 0.5);
    expect([1, 4]).toContain(result.tokenId);
  });

  it('top-p filtering restricts to nucleus', () => {
    // Token 2 has ~95% probability → top-p=0.9 should basically just pick token 2
    const logits = new Float32Array([0.0, 0.0, 10.0, 0.0]);
    const result = sampleToken(logits, { topP: 0.9 }, undefined, 0.5);
    expect(result.tokenId).toBe(2);
  });

  it('repetition penalty reduces probability of existing tokens', () => {
    // Tokens 0 and 1 have equal logits; penalize token 0
    const logits = new Float32Array([5.0, 5.0, 0.0]);
    const result = sampleToken(
      logits,
      { temperature: 0, repetitionPenalty: 2.0 },
      [0],
    );
    // Token 0 is penalized from 5.0 to 2.5, so token 1 (5.0) should win
    expect(result.tokenId).toBe(1);
  });

  it('combined strategies: temperature + top-k + top-p', () => {
    const logits = new Float32Array([1.0, 5.0, 3.0, 2.0, 4.0]);
    const result = sampleToken(
      logits,
      { temperature: 0.5, topK: 3, topP: 0.95 },
      undefined,
      0.1,
    );
    // Should be one of the top-3 tokens: 1 (5.0), 4 (4.0), 2 (3.0)
    expect([1, 2, 4]).toContain(result.tokenId);
  });

  it('returns probability > 0 for selected token', () => {
    const logits = new Float32Array([1.0, 2.0, 3.0]);
    const result = sampleToken(logits, { temperature: 1.0 }, undefined, 0.5);
    expect(result.probability).toBeGreaterThan(0);
  });

  it('no config defaults work correctly', () => {
    const logits = new Float32Array([1.0, 2.0, 3.0]);
    // Should not throw, uses defaults
    const result = sampleToken(logits, undefined, undefined, 0.5);
    expect(result.tokenId).toBeGreaterThanOrEqual(0);
    expect(result.tokenId).toBeLessThan(3);
    expect(result.probability).toBeGreaterThan(0);
  });

  it('temperature 0 with repetition penalty still works greedy', () => {
    const logits = new Float32Array([3.0, 5.0, 4.0]);
    const result = sampleToken(
      logits,
      { temperature: 0, repetitionPenalty: 1.5 },
      [1],
    );
    // Token 1 penalized: 5.0/1.5 = 3.33, token 2 is 4.0 → wins
    expect(result.tokenId).toBe(2);
  });
});

describe('sampling distribution properties', () => {
  it('higher temperature produces more uniform distribution', () => {
    const logits = new Float32Array([1.0, 2.0, 5.0]);

    const lowTempProbs = softmax(applyTemperature(logits, 0.1));
    const highTempProbs = softmax(applyTemperature(logits, 10.0));

    // Entropy-like measure: min probability
    const lowTempMin = Math.min(...lowTempProbs);
    const highTempMin = Math.min(...highTempProbs);

    // Higher temperature → more uniform → higher minimum probability
    expect(highTempMin).toBeGreaterThan(lowTempMin);
  });

  it('top-k=1 is equivalent to greedy', () => {
    const logits = new Float32Array([1.0, 5.0, 3.0, 2.0]);
    const topK1Result = sampleToken(logits, { topK: 1 }, undefined, 0.5);
    const greedyResult = sampleToken(logits, { temperature: 0 });
    expect(topK1Result.tokenId).toBe(greedyResult.tokenId);
  });

  it('very small top-p approximates greedy for peaked distribution', () => {
    // Token 2 has overwhelming probability
    const logits = new Float32Array([0.0, 0.0, 20.0, 0.0]);
    const result = sampleToken(logits, { topP: 0.01 }, undefined, 0.99);
    expect(result.tokenId).toBe(2);
  });
});
