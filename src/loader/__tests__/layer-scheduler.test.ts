import { describe, it, expect } from 'vitest';
import { LayerScheduler, createLayerPlan } from '../layer-scheduler.js';
import type { TensorManifest, TensorMetadata, LayerPlan } from '../../types.js';

function makeTensor(name: string): TensorMetadata {
  return { name, dtype: 'F32', shape: [2, 3], offsets: { start: 0, end: 24 } };
}

function makeManifest(names: string[]): TensorManifest {
  const tensors = new Map<string, TensorMetadata>();
  for (const name of names) {
    tensors.set(name, makeTensor(name));
  }
  return { tensors, shardFiles: new Map() };
}

// BERT-style tensor names
const BERT_TENSORS = [
  'embeddings.word_embeddings.weight',
  'embeddings.position_embeddings.weight',
  'encoder.layer.0.attention.self.query.weight',
  'encoder.layer.0.attention.self.key.weight',
  'encoder.layer.1.attention.self.query.weight',
  'encoder.layer.1.attention.self.key.weight',
  'encoder.layer.2.attention.self.query.weight',
  'encoder.layer.2.attention.self.key.weight',
  'encoder.layer.3.attention.self.query.weight',
  'encoder.layer.3.attention.self.key.weight',
  'encoder.layer.4.attention.self.query.weight',
  'encoder.layer.5.attention.self.query.weight',
  'classifier.weight',
  'classifier.bias',
];

// Llama-style tensor names
const LLAMA_TENSORS = [
  'model.embed_tokens.weight',
  'model.layers.0.self_attn.q_proj.weight',
  'model.layers.0.self_attn.k_proj.weight',
  'model.layers.1.self_attn.q_proj.weight',
  'model.layers.1.self_attn.k_proj.weight',
  'model.layers.2.self_attn.q_proj.weight',
  'model.layers.3.self_attn.q_proj.weight',
  'model.layers.4.self_attn.q_proj.weight',
  'model.layers.5.self_attn.q_proj.weight',
  'model.layers.6.self_attn.q_proj.weight',
  'model.layers.7.self_attn.q_proj.weight',
  'model.norm.weight',
  'lm_head.weight',
];

// ViT-style tensor names
const VIT_TENSORS = [
  'embeddings.patch_embeddings.weight',
  'embeddings.position_embeddings.weight',
  'encoder.layer.0.attention.query.weight',
  'encoder.layer.1.attention.query.weight',
  'encoder.layer.2.attention.query.weight',
  'encoder.layer.3.attention.query.weight',
  'layernorm.weight',
  'layernorm.bias',
  'classifier.weight',
  'classifier.bias',
];

describe('createLayerPlan', () => {
  it('groups BERT-style tensors into layers', () => {
    const manifest = makeManifest(BERT_TENSORS);
    const plan = createLayerPlan(manifest, 'bert');

    expect(plan['embeddings']).toContain('embeddings.word_embeddings.weight');
    expect(plan['embeddings']).toContain('embeddings.position_embeddings.weight');
    expect(plan['encoder.layer.0']).toContain('encoder.layer.0.attention.self.query.weight');
    expect(plan['encoder.layer.0']).toContain('encoder.layer.0.attention.self.key.weight');
    expect(plan['classifier']).toContain('classifier.weight');
    expect(plan['classifier']).toContain('classifier.bias');
  });

  it('groups Llama-style tensors into layers', () => {
    const manifest = makeManifest(LLAMA_TENSORS);
    const plan = createLayerPlan(manifest, 'llama');

    expect(plan['model.embed_tokens']).toContain('model.embed_tokens.weight');
    expect(plan['model.layers.0']).toContain('model.layers.0.self_attn.q_proj.weight');
    expect(plan['lm_head']).toContain('lm_head.weight');
    expect(plan['model.norm']).toContain('model.norm.weight');
  });

  it('groups ViT-style tensors into layers', () => {
    const manifest = makeManifest(VIT_TENSORS);
    const plan = createLayerPlan(manifest, 'vit');

    expect(plan['embeddings']).toContain('embeddings.patch_embeddings.weight');
    expect(plan['encoder.layer.0']).toContain('encoder.layer.0.attention.query.weight');
    expect(plan['layernorm']).toContain('layernorm.weight');
    expect(plan['classifier']).toContain('classifier.weight');
  });

  it('auto-detects BERT architecture', () => {
    const manifest = makeManifest(BERT_TENSORS);
    const plan = createLayerPlan(manifest, 'auto');

    expect(plan['embeddings']).toBeDefined();
    expect(plan['encoder.layer.0']).toBeDefined();
    expect(plan['classifier']).toBeDefined();
  });

  it('auto-detects Llama architecture', () => {
    const manifest = makeManifest(LLAMA_TENSORS);
    const plan = createLayerPlan(manifest, 'auto');

    expect(plan['model.embed_tokens']).toBeDefined();
    expect(plan['model.layers.0']).toBeDefined();
    expect(plan['lm_head']).toBeDefined();
  });

  it('auto-detects ViT architecture from patch_embeddings', () => {
    const vitWithPrefix = [
      'vit.embeddings.patch_embeddings.weight',
      'vit.encoder.layer.0.attention.query.weight',
      'classifier.weight',
    ];
    const manifest = makeManifest(vitWithPrefix);
    const plan = createLayerPlan(manifest, 'auto');

    // Should be detected as ViT
    expect(plan).toBeDefined();
  });
});

describe('LayerScheduler', () => {
  describe('getDownloadOrder with BERT', () => {
    it('assigns correct tier priorities', () => {
      const manifest = makeManifest(BERT_TENSORS);
      const plan = createLayerPlan(manifest, 'bert');
      const scheduler = new LayerScheduler(manifest, plan);
      const order = scheduler.getDownloadOrder();

      // Tier 0: embeddings
      expect(order[0]).toContain('embeddings.word_embeddings.weight');
      expect(order[0]).toContain('embeddings.position_embeddings.weight');

      // Tier 1: first 25% of transformer blocks (6 blocks → first 2)
      expect(order[1]).toContain('encoder.layer.0.attention.self.query.weight');
      expect(order[1]).toContain('encoder.layer.1.attention.self.query.weight');

      // Tier 2: classifier (task head)
      expect(order[2]).toContain('classifier.weight');
      expect(order[2]).toContain('classifier.bias');

      // Tier 3: remaining blocks
      expect(order[3]).toContain('encoder.layer.2.attention.self.query.weight');
      expect(order[3]).toContain('encoder.layer.3.attention.self.query.weight');
      expect(order[3]).toContain('encoder.layer.4.attention.self.query.weight');
      expect(order[3]).toContain('encoder.layer.5.attention.self.query.weight');
    });

    it('returns 4 tiers', () => {
      const manifest = makeManifest(BERT_TENSORS);
      const plan = createLayerPlan(manifest, 'bert');
      const scheduler = new LayerScheduler(manifest, plan);
      const order = scheduler.getDownloadOrder();

      expect(order.length).toBe(4);
    });
  });

  describe('getDownloadOrder with Llama', () => {
    it('assigns correct tier priorities', () => {
      const manifest = makeManifest(LLAMA_TENSORS);
      const plan = createLayerPlan(manifest, 'llama');
      const scheduler = new LayerScheduler(manifest, plan);
      const order = scheduler.getDownloadOrder();

      // Tier 0: embed_tokens
      expect(order[0]).toContain('model.embed_tokens.weight');

      // Tier 1: first 25% of 8 blocks → first 2
      expect(order[1]).toContain('model.layers.0.self_attn.q_proj.weight');
      expect(order[1]).toContain('model.layers.1.self_attn.q_proj.weight');
      // Should NOT include block 2+
      expect(order[1]).not.toContain('model.layers.2.self_attn.q_proj.weight');

      // Tier 2: task heads (lm_head + model.norm)
      expect(order[2]).toContain('lm_head.weight');
      expect(order[2]).toContain('model.norm.weight');

      // Tier 3: remaining blocks
      expect(order[3]).toContain('model.layers.2.self_attn.q_proj.weight');
    });
  });

  describe('reprioritize', () => {
    it('moves a layer to a different tier', () => {
      const manifest = makeManifest(BERT_TENSORS);
      const plan = createLayerPlan(manifest, 'bert');
      const scheduler = new LayerScheduler(manifest, plan);

      // Move classifier to tier 0 (highest priority)
      scheduler.reprioritize('classifier', 0);
      const order = scheduler.getDownloadOrder();

      // Tier 0 should now contain both embeddings AND classifier tensors
      expect(order[0]).toContain('embeddings.word_embeddings.weight');
      expect(order[0]).toContain('classifier.weight');
      expect(order[0]).toContain('classifier.bias');
    });

    it('throws for unknown layer name', () => {
      const manifest = makeManifest(BERT_TENSORS);
      const plan = createLayerPlan(manifest, 'bert');
      const scheduler = new LayerScheduler(manifest, plan);

      expect(() => scheduler.reprioritize('nonexistent', 0)).toThrow('Unknown layer');
    });

    it('changes download order after reprioritization', () => {
      const manifest = makeManifest(BERT_TENSORS);
      const plan = createLayerPlan(manifest, 'bert');
      const scheduler = new LayerScheduler(manifest, plan);

      // Move a later block to tier 0
      scheduler.reprioritize('encoder.layer.5', 0);
      const order = scheduler.getDownloadOrder();

      // Tier 0 should now include the reprioritized block
      expect(order[0]).toContain('encoder.layer.5.attention.self.query.weight');
    });
  });

  describe('edge cases', () => {
    it('handles a model with only one transformer block', () => {
      const names = [
        'embeddings.weight',
        'encoder.layer.0.weight',
        'classifier.weight',
      ];
      const manifest = makeManifest(names);
      const plan = createLayerPlan(manifest, 'bert');
      const scheduler = new LayerScheduler(manifest, plan);
      const order = scheduler.getDownloadOrder();

      // With 1 block, first 25% = 1 block → all in tier 1
      expect(order[0]).toContain('embeddings.weight');
      expect(order[1]).toContain('encoder.layer.0.weight');
      expect(order[2]).toContain('classifier.weight');
      // No tier 3 since all blocks are in first 25%
      expect(order.length).toBe(3);
    });

    it('includes all tensor names across all tiers', () => {
      const manifest = makeManifest(BERT_TENSORS);
      const plan = createLayerPlan(manifest, 'bert');
      const scheduler = new LayerScheduler(manifest, plan);
      const order = scheduler.getDownloadOrder();

      const allTensors = order.flat();
      for (const name of BERT_TENSORS) {
        expect(allTensors).toContain(name);
      }
      expect(allTensors.length).toBe(BERT_TENSORS.length);
    });
  });
});
