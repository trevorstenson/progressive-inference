import type { TensorManifest, LayerPlan } from '../types.js';

type Architecture = 'bert' | 'llama' | 'vit' | 'auto';

/**
 * Assigns priority tiers to layer groups and returns tensor names
 * in download order (most critical first).
 */
export class LayerScheduler {
  private manifest: TensorManifest;
  private plan: LayerPlan;
  private tiers: Map<string, number>;

  constructor(manifest: TensorManifest, plan: LayerPlan) {
    this.manifest = manifest;
    this.plan = plan;
    this.tiers = new Map();
    this.assignDefaultTiers();
  }

  /**
   * Returns tensor names grouped by priority tier.
   * First group downloads first, second group next, etc.
   */
  getDownloadOrder(): string[][] {
    // Group layer names by tier
    const tierGroups = new Map<number, string[]>();
    for (const [layerName] of Object.entries(this.plan)) {
      const tier = this.tiers.get(layerName) ?? 3;
      if (!tierGroups.has(tier)) {
        tierGroups.set(tier, []);
      }
      tierGroups.get(tier)!.push(layerName);
    }

    // Sort tiers ascending and collect tensor names per tier
    const sortedTiers = [...tierGroups.keys()].sort((a, b) => a - b);
    return sortedTiers.map((tier) => {
      const layers = tierGroups.get(tier)!;
      const tensors: string[] = [];
      for (const layerName of layers) {
        const layerTensors = this.plan[layerName];
        if (layerTensors) {
          tensors.push(...layerTensors);
        }
      }
      return tensors;
    });
  }

  /**
   * Moves a layer group to a different priority tier.
   */
  reprioritize(layerName: string, newTier: number): void {
    if (!(layerName in this.plan)) {
      throw new Error(`Unknown layer: ${layerName}`);
    }
    this.tiers.set(layerName, newTier);
  }

  private assignDefaultTiers(): void {
    for (const layerName of Object.keys(this.plan)) {
      if (isEmbeddingLayer(layerName)) {
        this.tiers.set(layerName, 0);
      } else if (isTaskHead(layerName)) {
        // Task heads (classifier, lm_head, final norm) are small and essential
        // for producing any output via the early-exit head. Download them
        // alongside embeddings so progressive inference can start ASAP.
        this.tiers.set(layerName, 0);
      } else {
        // Transformer blocks — classify as tier 1 (first 25%) or tier 3 (rest)
        this.tiers.set(layerName, 3);
      }
    }

    // Now find all transformer block layers, sort them, and assign first 25% to tier 1
    const blockLayers = Object.keys(this.plan)
      .filter((name) => isTransformerBlock(name))
      .sort(compareBlockIndex);

    const firstQuarterCount = Math.max(1, Math.ceil(blockLayers.length * 0.25));
    for (let i = 0; i < firstQuarterCount && i < blockLayers.length; i++) {
      this.tiers.set(blockLayers[i], 1);
    }
  }
}

/**
 * Infers layer groupings from tensor names for a given architecture.
 */
export function createLayerPlan(
  manifest: TensorManifest,
  architecture: Architecture = 'auto',
): LayerPlan {
  const resolved = architecture === 'auto' ? detectArchitecture(manifest) : architecture;
  const plan: LayerPlan = {};

  for (const [tensorName] of manifest.tensors) {
    const layerName = getLayerName(tensorName, resolved);
    if (!plan[layerName]) {
      plan[layerName] = [];
    }
    plan[layerName].push(tensorName);
  }

  return plan;
}

function detectArchitecture(manifest: TensorManifest): 'bert' | 'llama' | 'vit' {
  for (const [name] of manifest.tensors) {
    if (name.startsWith('model.layers.') || name.startsWith('model.embed_tokens')) {
      return 'llama';
    }
    // ViT uses "vit." prefix or patch embeddings patterns
    if (name.startsWith('vit.') || name.includes('patch_embeddings')) {
      return 'vit';
    }
  }
  // Default to BERT-style (covers BERT, RoBERTa, DistilBERT, etc.)
  return 'bert';
}

/**
 * Extracts the layer group name from a fully qualified tensor name.
 */
function getLayerName(tensorName: string, architecture: 'bert' | 'llama' | 'vit'): string {
  switch (architecture) {
    case 'bert':
      return getBertLayerName(tensorName);
    case 'llama':
      return getLlamaLayerName(tensorName);
    case 'vit':
      return getVitLayerName(tensorName);
  }
}

function getBertLayerName(name: string): string {
  // Strip known model-specific prefixes (distilbert., bert., roberta.)
  const stripped = stripModelPrefixForPlan(name);

  // embeddings.*
  if (stripped.includes('embeddings.') || stripped.startsWith('embeddings')) {
    return 'embeddings';
  }
  // encoder.layer.N.* (standard BERT) or transformer.layer.N.* (DistilBERT)
  const blockMatch = stripped.match(/(?:encoder|transformer)\.layer\.(\d+)/);
  if (blockMatch) {
    // Normalize to the prefix found in the stripped name
    const prefix = stripped.startsWith('transformer.') ? 'transformer' : 'encoder';
    return `${prefix}.layer.${blockMatch[1]}`;
  }
  // classifier.* or pooler.* or pre_classifier.*
  if (stripped.includes('classifier') || stripped.startsWith('classifier') || stripped.startsWith('pre_classifier')) {
    return 'classifier';
  }
  if (stripped.includes('pooler') || stripped.startsWith('pooler')) {
    return 'pooler';
  }
  // Catch-all
  return 'other';
}

const KNOWN_PREFIXES = ['distilbert.', 'bert.', 'roberta.'];

function stripModelPrefixForPlan(name: string): string {
  for (const prefix of KNOWN_PREFIXES) {
    if (name.startsWith(prefix)) {
      return name.slice(prefix.length);
    }
  }
  return name;
}

function getLlamaLayerName(name: string): string {
  // model.embed_tokens.*
  if (name.includes('embed_tokens')) {
    return 'model.embed_tokens';
  }
  // model.layers.N.*
  const blockMatch = name.match(/model\.layers\.(\d+)/);
  if (blockMatch) {
    return `model.layers.${blockMatch[1]}`;
  }
  // lm_head.*
  if (name.includes('lm_head')) {
    return 'lm_head';
  }
  // model.norm.*
  if (name.includes('model.norm')) {
    return 'model.norm';
  }
  return 'other';
}

function getVitLayerName(name: string): string {
  // embeddings.*
  if (name.includes('embeddings') || name.startsWith('embeddings')) {
    return 'embeddings';
  }
  // encoder.layer.N.*
  const blockMatch = name.match(/encoder\.layer\.(\d+)/);
  if (blockMatch) {
    return `encoder.layer.${blockMatch[1]}`;
  }
  // layernorm.*
  if (name.includes('layernorm') || name.startsWith('layernorm')) {
    return 'layernorm';
  }
  // classifier.*
  if (name.includes('classifier') || name.startsWith('classifier')) {
    return 'classifier';
  }
  return 'other';
}

function isEmbeddingLayer(name: string): boolean {
  return (
    name === 'embeddings' ||
    name === 'model.embed_tokens' ||
    name.startsWith('embeddings')
  );
}

function isTaskHead(name: string): boolean {
  return (
    name === 'lm_head' ||
    name === 'classifier' ||
    name === 'pooler' ||
    name === 'layernorm' ||
    name === 'model.norm'
  );
}

function isTransformerBlock(name: string): boolean {
  return !isEmbeddingLayer(name) && !isTaskHead(name) && name !== 'other';
}

/**
 * Sort transformer block layer names by their numeric index.
 */
function compareBlockIndex(a: string, b: string): number {
  const aIdx = extractBlockIndex(a);
  const bIdx = extractBlockIndex(b);
  return aIdx - bIdx;
}

function extractBlockIndex(name: string): number {
  const match = name.match(/(\d+)$/);
  return match ? parseInt(match[1], 10) : 0;
}
