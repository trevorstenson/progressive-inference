import { describe, it, expect } from 'vitest';
import { QualityTracker, cosineSimilarity } from '../quality-tracker.js';

// ─── cosineSimilarity ────────────────────────────────────────────────

describe('cosineSimilarity', () => {
  it('returns 1 for identical vectors', () => {
    const a = new Float32Array([1, 2, 3]);
    expect(cosineSimilarity(a, a)).toBeCloseTo(1.0, 5);
  });

  it('returns -1 for opposite vectors', () => {
    const a = new Float32Array([1, 0, 0]);
    const b = new Float32Array([-1, 0, 0]);
    expect(cosineSimilarity(a, b)).toBeCloseTo(-1.0, 5);
  });

  it('returns 0 for orthogonal vectors', () => {
    const a = new Float32Array([1, 0, 0]);
    const b = new Float32Array([0, 1, 0]);
    expect(cosineSimilarity(a, b)).toBeCloseTo(0.0, 5);
  });

  it('returns 0 for empty vectors', () => {
    expect(cosineSimilarity(new Float32Array([]), new Float32Array([]))).toBe(0);
  });

  it('returns 0 for different-length vectors', () => {
    const a = new Float32Array([1, 2]);
    const b = new Float32Array([1, 2, 3]);
    expect(cosineSimilarity(a, b)).toBe(0);
  });

  it('returns 0 for zero vectors', () => {
    const a = new Float32Array([0, 0, 0]);
    const b = new Float32Array([1, 2, 3]);
    expect(cosineSimilarity(a, b)).toBe(0);
  });

  it('handles non-unit vectors correctly', () => {
    const a = new Float32Array([3, 4]);
    const b = new Float32Array([6, 8]); // same direction, different magnitude
    expect(cosineSimilarity(a, b)).toBeCloseTo(1.0, 5);
  });
});

// ─── QualityTracker: generation task ─────────────────────────────────

describe('QualityTracker — generation', () => {
  it('uses tokenProbability as confidence when provided', () => {
    const tracker = new QualityTracker('generation');
    const snapshot = tracker.record({
      layersUsed: 5,
      layersTotal: 10,
      output: 'hello',
      tokenProbability: 0.85,
    });

    expect(snapshot.confidence).toBe(0.85);
    expect(snapshot.layersUsed).toBe(5);
    expect(snapshot.layersTotal).toBe(10);
    expect(snapshot.output).toBe('hello');
  });

  it('falls back to layer ratio when tokenProbability is not provided', () => {
    const tracker = new QualityTracker('generation');
    const snapshot = tracker.record({
      layersUsed: 6,
      layersTotal: 12,
      output: 'world',
    });

    expect(snapshot.confidence).toBeCloseTo(0.5, 5);
  });

  it('returns 0 confidence when layersTotal is 0 and no tokenProbability', () => {
    const tracker = new QualityTracker('generation');
    const snapshot = tracker.record({
      layersUsed: 0,
      layersTotal: 0,
      output: '',
    });

    expect(snapshot.confidence).toBe(0);
  });

  it('uses tokenProbability of 0 when explicitly set', () => {
    const tracker = new QualityTracker('generation');
    const snapshot = tracker.record({
      layersUsed: 5,
      layersTotal: 10,
      output: 'test',
      tokenProbability: 0,
    });

    expect(snapshot.confidence).toBe(0);
  });
});

// ─── QualityTracker: classification task ─────────────────────────────

describe('QualityTracker — classification', () => {
  it('uses top class probability as confidence', () => {
    const tracker = new QualityTracker('classification');
    const output = [
      { label: 'POSITIVE', score: 0.92 },
      { label: 'NEGATIVE', score: 0.08 },
    ];
    const snapshot = tracker.record({
      layersUsed: 4,
      layersTotal: 6,
      output,
    });

    expect(snapshot.confidence).toBeCloseTo(0.92, 5);
  });

  it('handles single-class output', () => {
    const tracker = new QualityTracker('classification');
    const output = [{ label: 'LABEL_0', score: 0.75 }];
    const snapshot = tracker.record({
      layersUsed: 2,
      layersTotal: 6,
      output,
    });

    expect(snapshot.confidence).toBeCloseTo(0.75, 5);
  });

  it('returns 0 for empty output array', () => {
    const tracker = new QualityTracker('classification');
    const snapshot = tracker.record({
      layersUsed: 3,
      layersTotal: 6,
      output: [],
    });

    expect(snapshot.confidence).toBe(0);
  });

  it('returns 0 for non-array output', () => {
    const tracker = new QualityTracker('classification');
    const snapshot = tracker.record({
      layersUsed: 3,
      layersTotal: 6,
      output: 'not an array',
    });

    expect(snapshot.confidence).toBe(0);
  });

  it('handles items without score property', () => {
    const tracker = new QualityTracker('classification');
    const output = [{ label: 'POSITIVE' }, { label: 'NEGATIVE', score: 0.6 }];
    const snapshot = tracker.record({
      layersUsed: 3,
      layersTotal: 6,
      output,
    });

    expect(snapshot.confidence).toBeCloseTo(0.6, 5);
  });
});

// ─── QualityTracker: embedding task ──────────────────────────────────

describe('QualityTracker — embedding', () => {
  it('returns 0 confidence on first inference (no previous to compare)', () => {
    const tracker = new QualityTracker('embedding');
    const output = new Float32Array([1, 2, 3, 4]);
    const snapshot = tracker.record({
      layersUsed: 2,
      layersTotal: 8,
      output,
    });

    expect(snapshot.confidence).toBe(0);
  });

  it('returns cosine similarity between current and previous embedding', () => {
    const tracker = new QualityTracker('embedding');

    // First call — sets baseline
    tracker.record({
      layersUsed: 2,
      layersTotal: 8,
      output: new Float32Array([1, 0, 0, 0]),
    });

    // Second call — same direction
    const snapshot2 = tracker.record({
      layersUsed: 4,
      layersTotal: 8,
      output: new Float32Array([2, 0, 0, 0]),
    });

    expect(snapshot2.confidence).toBeCloseTo(1.0, 5);
  });

  it('returns low similarity for different embeddings', () => {
    const tracker = new QualityTracker('embedding');

    tracker.record({
      layersUsed: 2,
      layersTotal: 8,
      output: new Float32Array([1, 0, 0]),
    });

    const snapshot2 = tracker.record({
      layersUsed: 4,
      layersTotal: 8,
      output: new Float32Array([0, 1, 0]),
    });

    expect(snapshot2.confidence).toBeCloseTo(0.0, 5);
  });

  it('compares each call against the immediately previous embedding', () => {
    const tracker = new QualityTracker('embedding');

    tracker.record({ layersUsed: 1, layersTotal: 6, output: new Float32Array([1, 0, 0]) });
    tracker.record({ layersUsed: 2, layersTotal: 6, output: new Float32Array([0, 1, 0]) });

    // Third call should compare against [0, 1, 0], not [1, 0, 0]
    const snapshot3 = tracker.record({
      layersUsed: 3,
      layersTotal: 6,
      output: new Float32Array([0, 1, 0]),
    });
    expect(snapshot3.confidence).toBeCloseTo(1.0, 5);
  });

  it('returns 0 for non-Float32Array output', () => {
    const tracker = new QualityTracker('embedding');
    const snapshot = tracker.record({
      layersUsed: 2,
      layersTotal: 8,
      output: [1, 2, 3],
    });

    expect(snapshot.confidence).toBe(0);
  });
});

// ─── QualityTracker: history management ──────────────────────────────

describe('QualityTracker — history', () => {
  it('accumulates snapshots in order', () => {
    const tracker = new QualityTracker('generation');

    tracker.record({ layersUsed: 2, layersTotal: 8, output: 'a', tokenProbability: 0.5 });
    tracker.record({ layersUsed: 4, layersTotal: 8, output: 'ab', tokenProbability: 0.7 });
    tracker.record({ layersUsed: 8, layersTotal: 8, output: 'abc', tokenProbability: 0.9 });

    const history = tracker.getHistory();
    expect(history).toHaveLength(3);
    expect(history[0].layersUsed).toBe(2);
    expect(history[0].confidence).toBe(0.5);
    expect(history[1].layersUsed).toBe(4);
    expect(history[1].confidence).toBe(0.7);
    expect(history[2].layersUsed).toBe(8);
    expect(history[2].confidence).toBe(0.9);
  });

  it('returns a copy of history (not a reference)', () => {
    const tracker = new QualityTracker('generation');
    tracker.record({ layersUsed: 1, layersTotal: 4, output: 'x', tokenProbability: 0.3 });

    const history1 = tracker.getHistory();
    tracker.record({ layersUsed: 2, layersTotal: 4, output: 'xy', tokenProbability: 0.6 });
    const history2 = tracker.getHistory();

    expect(history1).toHaveLength(1);
    expect(history2).toHaveLength(2);
  });

  it('returns empty array when no snapshots recorded', () => {
    const tracker = new QualityTracker('classification');
    expect(tracker.getHistory()).toEqual([]);
  });

  it('clear() resets history', () => {
    const tracker = new QualityTracker('generation');
    tracker.record({ layersUsed: 1, layersTotal: 4, output: 'a', tokenProbability: 0.5 });
    tracker.record({ layersUsed: 2, layersTotal: 4, output: 'ab', tokenProbability: 0.7 });

    tracker.clear();
    expect(tracker.getHistory()).toEqual([]);
  });

  it('clear() resets embedding comparison state', () => {
    const tracker = new QualityTracker('embedding');

    // Record two embeddings so the tracker has a previous state
    tracker.record({ layersUsed: 2, layersTotal: 8, output: new Float32Array([1, 0, 0]) });
    tracker.record({ layersUsed: 4, layersTotal: 8, output: new Float32Array([1, 0, 0]) });

    tracker.clear();

    // After clear, first record should return confidence 0 (no previous)
    const snapshot = tracker.record({
      layersUsed: 6,
      layersTotal: 8,
      output: new Float32Array([1, 0, 0]),
    });
    expect(snapshot.confidence).toBe(0);
  });
});
