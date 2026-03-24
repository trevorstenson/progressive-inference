import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  resolveConfigUrl,
  normalizeConfig,
  parseModelConfig,
  fetchModelConfig,
  detectArchitectureInfo,
  detectFamily,
  detectNormType,
  detectActivation,
  detectAttentionType,
} from '../model-config.js';
import type { HuggingFaceConfig } from '../model-config.js';

// ---------------------------------------------------------------------------
// Real config.json fixtures from known HuggingFace models
// ---------------------------------------------------------------------------

const LLAMA_2_7B_CONFIG = {
  architectures: ['LlamaForCausalLM'],
  model_type: 'llama',
  hidden_size: 4096,
  num_hidden_layers: 32,
  num_attention_heads: 32,
  num_key_value_heads: 32,
  intermediate_size: 11008,
  vocab_size: 32000,
  max_position_embeddings: 4096,
  rms_norm_eps: 1e-5,
  hidden_act: 'silu',
  bos_token_id: 1,
  eos_token_id: 2,
};

const LLAMA_3_8B_CONFIG = {
  architectures: ['LlamaForCausalLM'],
  model_type: 'llama',
  hidden_size: 4096,
  num_hidden_layers: 32,
  num_attention_heads: 32,
  num_key_value_heads: 8,
  intermediate_size: 14336,
  vocab_size: 128256,
  max_position_embeddings: 8192,
  rms_norm_eps: 1e-5,
  hidden_act: 'silu',
};

const BERT_BASE_CONFIG = {
  architectures: ['BertForMaskedLM'],
  model_type: 'bert',
  hidden_size: 768,
  num_hidden_layers: 12,
  num_attention_heads: 12,
  intermediate_size: 3072,
  vocab_size: 30522,
  max_position_embeddings: 512,
  layer_norm_eps: 1e-12,
  hidden_act: 'gelu',
  type_vocab_size: 2,
};

const MISTRAL_7B_CONFIG = {
  architectures: ['MistralForCausalLM'],
  model_type: 'mistral',
  hidden_size: 4096,
  num_hidden_layers: 32,
  num_attention_heads: 32,
  num_key_value_heads: 8,
  intermediate_size: 14336,
  vocab_size: 32000,
  max_position_embeddings: 32768,
  rms_norm_eps: 1e-5,
  hidden_act: 'silu',
};

const GPT2_CONFIG = {
  architectures: ['GPT2LMHeadModel'],
  model_type: 'gpt2',
  n_embd: 768,
  n_layer: 12,
  n_head: 12,
  vocab_size: 50257,
  n_positions: 1024,
  layer_norm_epsilon: 1e-5,
  activation_function: 'gelu_new',
};

const VIT_BASE_CONFIG = {
  architectures: ['ViTForImageClassification'],
  model_type: 'vit',
  hidden_size: 768,
  num_hidden_layers: 12,
  num_attention_heads: 12,
  intermediate_size: 3072,
  vocab_size: 0,
  layer_norm_eps: 1e-12,
  hidden_act: 'gelu',
  image_size: 224,
  patch_size: 16,
};

// MQA config (single KV head)
const MQA_CONFIG: HuggingFaceConfig = {
  architectures: ['CustomModel'],
  model_type: 'custom',
  hidden_size: 2048,
  num_hidden_layers: 24,
  num_attention_heads: 16,
  num_key_value_heads: 1,
  intermediate_size: 8192,
  vocab_size: 32000,
  rms_norm_eps: 1e-5,
  hidden_act: 'silu',
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe('resolveConfigUrl', () => {
  it('resolves model ID to HuggingFace Hub URL', () => {
    expect(resolveConfigUrl('meta-llama/Llama-2-7b-hf')).toBe(
      'https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/config.json',
    );
  });

  it('resolves model ID with nested organization', () => {
    expect(resolveConfigUrl('microsoft/phi-2')).toBe(
      'https://huggingface.co/microsoft/phi-2/resolve/main/config.json',
    );
  });

  it('replaces filename in full safetensors URL', () => {
    expect(
      resolveConfigUrl(
        'https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/model.safetensors',
      ),
    ).toBe('https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/config.json');
  });

  it('replaces filename in sharded safetensors URL', () => {
    expect(
      resolveConfigUrl(
        'https://huggingface.co/bigscience/bloom/resolve/main/model-00001-of-00072.safetensors',
      ),
    ).toBe('https://huggingface.co/bigscience/bloom/resolve/main/config.json');
  });

  it('handles custom domain URLs', () => {
    const result = resolveConfigUrl('https://models.example.com/path/to/model.safetensors');
    expect(result).toBe('https://models.example.com/path/to/config.json');
  });
});

describe('normalizeConfig', () => {
  it('passes through standard HuggingFace fields unchanged', () => {
    const normalized = normalizeConfig(LLAMA_2_7B_CONFIG);
    expect(normalized.hidden_size).toBe(4096);
    expect(normalized.num_hidden_layers).toBe(32);
    expect(normalized.num_attention_heads).toBe(32);
    expect(normalized.intermediate_size).toBe(11008);
    expect(normalized.vocab_size).toBe(32000);
  });

  it('maps GPT-2 field names to standard names', () => {
    const normalized = normalizeConfig(GPT2_CONFIG);
    expect(normalized.hidden_size).toBe(768);
    expect(normalized.num_hidden_layers).toBe(12);
    expect(normalized.num_attention_heads).toBe(12);
    expect(normalized.intermediate_size).toBe(768 * 4);
    expect(normalized.max_position_embeddings).toBe(1024);
    expect(normalized.hidden_act).toBe('gelu_new');
  });

  it('maps layer_norm_epsilon to layer_norm_eps', () => {
    const normalized = normalizeConfig(GPT2_CONFIG);
    expect(normalized.layer_norm_eps).toBe(1e-5);
  });

  it('preserves extra fields', () => {
    const normalized = normalizeConfig(BERT_BASE_CONFIG);
    expect(normalized.type_vocab_size).toBe(2);
  });
});

describe('detectFamily', () => {
  it('detects Llama from architectures', () => {
    expect(detectFamily(LLAMA_2_7B_CONFIG as HuggingFaceConfig)).toBe('llama');
  });

  it('detects Mistral as llama family', () => {
    expect(detectFamily(MISTRAL_7B_CONFIG as HuggingFaceConfig)).toBe('llama');
  });

  it('detects BERT from architectures', () => {
    expect(detectFamily(BERT_BASE_CONFIG as HuggingFaceConfig)).toBe('bert');
  });

  it('detects ViT from architectures', () => {
    expect(detectFamily(VIT_BASE_CONFIG as HuggingFaceConfig)).toBe('vit');
  });

  it('detects GPT from architectures', () => {
    const normalized = normalizeConfig(GPT2_CONFIG);
    expect(detectFamily(normalized)).toBe('gpt');
  });

  it('falls back to model_type when architectures is missing', () => {
    expect(
      detectFamily({ model_type: 'llama', hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, intermediate_size: 1, vocab_size: 1 }),
    ).toBe('llama');
  });

  it('detects Qwen as llama family', () => {
    expect(
      detectFamily({ architectures: ['Qwen2ForCausalLM'], model_type: 'qwen2', hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, intermediate_size: 1, vocab_size: 1 }),
    ).toBe('llama');
  });

  it('detects Gemma as llama family', () => {
    expect(
      detectFamily({ architectures: ['GemmaForCausalLM'], model_type: 'gemma', hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, intermediate_size: 1, vocab_size: 1 }),
    ).toBe('llama');
  });

  it('detects RoBERTa as bert family', () => {
    expect(
      detectFamily({ architectures: ['RobertaForMaskedLM'], model_type: 'roberta', hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, intermediate_size: 1, vocab_size: 1 }),
    ).toBe('bert');
  });

  it('returns unknown for unrecognized architecture', () => {
    expect(
      detectFamily({ architectures: ['CustomModel'], model_type: 'custom', hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, intermediate_size: 1, vocab_size: 1 }),
    ).toBe('unknown');
  });
});

describe('detectNormType', () => {
  it('detects RMSNorm when rms_norm_eps is present', () => {
    expect(detectNormType(LLAMA_2_7B_CONFIG as HuggingFaceConfig)).toBe('rmsnorm');
  });

  it('detects LayerNorm when layer_norm_eps is present', () => {
    expect(detectNormType(BERT_BASE_CONFIG as HuggingFaceConfig)).toBe('layernorm');
  });

  it('defaults to LayerNorm when neither epsilon is present', () => {
    expect(
      detectNormType({ hidden_size: 1, num_hidden_layers: 1, num_attention_heads: 1, intermediate_size: 1, vocab_size: 1 }),
    ).toBe('layernorm');
  });
});

describe('detectActivation', () => {
  it('detects SwiGLU for Llama with silu', () => {
    expect(detectActivation(LLAMA_2_7B_CONFIG as HuggingFaceConfig)).toBe('swiglu');
  });

  it('detects GELU for BERT', () => {
    expect(detectActivation(BERT_BASE_CONFIG as HuggingFaceConfig)).toBe('gelu');
  });

  it('detects GELU for gelu_new activation', () => {
    const normalized = normalizeConfig(GPT2_CONFIG);
    expect(detectActivation(normalized)).toBe('gelu');
  });

  it('detects SiLU for non-Llama model with silu', () => {
    expect(
      detectActivation({
        architectures: ['CustomModel'],
        model_type: 'custom',
        hidden_size: 1,
        num_hidden_layers: 1,
        num_attention_heads: 1,
        intermediate_size: 1,
        vocab_size: 1,
        hidden_act: 'silu',
      }),
    ).toBe('silu');
  });

  it('detects relu', () => {
    expect(
      detectActivation({
        hidden_size: 1,
        num_hidden_layers: 1,
        num_attention_heads: 1,
        intermediate_size: 1,
        vocab_size: 1,
        hidden_act: 'relu',
      }),
    ).toBe('relu');
  });

  it('defaults to SwiGLU for Llama family when hidden_act is missing', () => {
    expect(
      detectActivation({
        architectures: ['LlamaForCausalLM'],
        hidden_size: 1,
        num_hidden_layers: 1,
        num_attention_heads: 1,
        intermediate_size: 1,
        vocab_size: 1,
      }),
    ).toBe('swiglu');
  });

  it('defaults to GELU for BERT family when hidden_act is missing', () => {
    expect(
      detectActivation({
        architectures: ['BertForMaskedLM'],
        hidden_size: 1,
        num_hidden_layers: 1,
        num_attention_heads: 1,
        intermediate_size: 1,
        vocab_size: 1,
      }),
    ).toBe('gelu');
  });

  it('returns unknown when no info available', () => {
    expect(
      detectActivation({
        hidden_size: 1,
        num_hidden_layers: 1,
        num_attention_heads: 1,
        intermediate_size: 1,
        vocab_size: 1,
      }),
    ).toBe('unknown');
  });
});

describe('detectAttentionType', () => {
  it('detects MHA when num_key_value_heads equals num_attention_heads', () => {
    expect(detectAttentionType(LLAMA_2_7B_CONFIG as HuggingFaceConfig)).toBe('mha');
  });

  it('detects MHA when num_key_value_heads is absent', () => {
    expect(detectAttentionType(BERT_BASE_CONFIG as HuggingFaceConfig)).toBe('mha');
  });

  it('detects GQA when 1 < num_key_value_heads < num_attention_heads', () => {
    expect(detectAttentionType(LLAMA_3_8B_CONFIG as HuggingFaceConfig)).toBe('gqa');
    expect(detectAttentionType(MISTRAL_7B_CONFIG as HuggingFaceConfig)).toBe('gqa');
  });

  it('detects MQA when num_key_value_heads is 1', () => {
    expect(detectAttentionType(MQA_CONFIG)).toBe('mqa');
  });
});

describe('detectArchitectureInfo', () => {
  it('returns complete architecture info for Llama-2-7B', () => {
    const info = detectArchitectureInfo(LLAMA_2_7B_CONFIG as HuggingFaceConfig);
    expect(info).toEqual({
      family: 'llama',
      normType: 'rmsnorm',
      activation: 'swiglu',
      attentionType: 'mha',
    });
  });

  it('returns complete architecture info for Llama-3-8B', () => {
    const info = detectArchitectureInfo(LLAMA_3_8B_CONFIG as HuggingFaceConfig);
    expect(info).toEqual({
      family: 'llama',
      normType: 'rmsnorm',
      activation: 'swiglu',
      attentionType: 'gqa',
    });
  });

  it('returns complete architecture info for BERT', () => {
    const info = detectArchitectureInfo(BERT_BASE_CONFIG as HuggingFaceConfig);
    expect(info).toEqual({
      family: 'bert',
      normType: 'layernorm',
      activation: 'gelu',
      attentionType: 'mha',
    });
  });

  it('returns complete architecture info for Mistral-7B', () => {
    const info = detectArchitectureInfo(MISTRAL_7B_CONFIG as HuggingFaceConfig);
    expect(info).toEqual({
      family: 'llama',
      normType: 'rmsnorm',
      activation: 'swiglu',
      attentionType: 'gqa',
    });
  });

  it('returns complete architecture info for ViT', () => {
    const info = detectArchitectureInfo(VIT_BASE_CONFIG as HuggingFaceConfig);
    expect(info).toEqual({
      family: 'vit',
      normType: 'layernorm',
      activation: 'gelu',
      attentionType: 'mha',
    });
  });
});

describe('parseModelConfig', () => {
  it('parses Llama-2-7B config correctly', () => {
    const parsed = parseModelConfig(LLAMA_2_7B_CONFIG);
    expect(parsed.hiddenSize).toBe(4096);
    expect(parsed.numHiddenLayers).toBe(32);
    expect(parsed.numAttentionHeads).toBe(32);
    expect(parsed.numKeyValueHeads).toBe(32);
    expect(parsed.intermediateSize).toBe(11008);
    expect(parsed.vocabSize).toBe(32000);
    expect(parsed.maxPositionEmbeddings).toBe(4096);
    expect(parsed.normEpsilon).toBe(1e-5);
    expect(parsed.architecture.family).toBe('llama');
    expect(parsed.architecture.normType).toBe('rmsnorm');
    expect(parsed.architecture.activation).toBe('swiglu');
    expect(parsed.architecture.attentionType).toBe('mha');
  });

  it('parses Llama-3-8B with GQA correctly', () => {
    const parsed = parseModelConfig(LLAMA_3_8B_CONFIG);
    expect(parsed.numAttentionHeads).toBe(32);
    expect(parsed.numKeyValueHeads).toBe(8);
    expect(parsed.architecture.attentionType).toBe('gqa');
    expect(parsed.vocabSize).toBe(128256);
    expect(parsed.maxPositionEmbeddings).toBe(8192);
  });

  it('parses BERT config correctly', () => {
    const parsed = parseModelConfig(BERT_BASE_CONFIG);
    expect(parsed.hiddenSize).toBe(768);
    expect(parsed.numHiddenLayers).toBe(12);
    expect(parsed.numAttentionHeads).toBe(12);
    expect(parsed.numKeyValueHeads).toBe(12); // defaults to numAttentionHeads
    expect(parsed.intermediateSize).toBe(3072);
    expect(parsed.vocabSize).toBe(30522);
    expect(parsed.maxPositionEmbeddings).toBe(512);
    expect(parsed.normEpsilon).toBe(1e-12);
    expect(parsed.architecture.family).toBe('bert');
    expect(parsed.architecture.normType).toBe('layernorm');
  });

  it('parses GPT-2 config with non-standard field names', () => {
    const parsed = parseModelConfig(GPT2_CONFIG);
    expect(parsed.hiddenSize).toBe(768);
    expect(parsed.numHiddenLayers).toBe(12);
    expect(parsed.numAttentionHeads).toBe(12);
    expect(parsed.intermediateSize).toBe(3072); // 768 * 4
    expect(parsed.vocabSize).toBe(50257);
    expect(parsed.maxPositionEmbeddings).toBe(1024);
    expect(parsed.normEpsilon).toBe(1e-5);
    expect(parsed.architecture.family).toBe('gpt');
    expect(parsed.architecture.activation).toBe('gelu');
  });

  it('parses ViT config correctly', () => {
    const parsed = parseModelConfig(VIT_BASE_CONFIG);
    expect(parsed.hiddenSize).toBe(768);
    expect(parsed.numHiddenLayers).toBe(12);
    expect(parsed.architecture.family).toBe('vit');
    expect(parsed.maxPositionEmbeddings).toBe(0); // ViT has no max_position_embeddings
  });

  it('defaults numKeyValueHeads to numAttentionHeads when absent', () => {
    const parsed = parseModelConfig(BERT_BASE_CONFIG);
    expect(parsed.numKeyValueHeads).toBe(parsed.numAttentionHeads);
  });

  it('defaults normEpsilon to 1e-5 when neither epsilon field is present', () => {
    const parsed = parseModelConfig({
      architectures: ['CustomModel'],
      hidden_size: 512,
      num_hidden_layers: 6,
      num_attention_heads: 8,
      intermediate_size: 2048,
      vocab_size: 10000,
    });
    expect(parsed.normEpsilon).toBe(1e-5);
  });

  it('preserves raw config for downstream use', () => {
    const parsed = parseModelConfig(LLAMA_2_7B_CONFIG);
    expect(parsed.raw.bos_token_id).toBe(1);
    expect(parsed.raw.eos_token_id).toBe(2);
  });

  it('parses Mistral-7B with GQA correctly', () => {
    const parsed = parseModelConfig(MISTRAL_7B_CONFIG);
    expect(parsed.architecture.family).toBe('llama');
    expect(parsed.architecture.attentionType).toBe('gqa');
    expect(parsed.numKeyValueHeads).toBe(8);
    expect(parsed.maxPositionEmbeddings).toBe(32768);
  });
});

describe('fetchModelConfig', () => {
  let originalFetch: typeof globalThis.fetch;

  beforeEach(() => {
    originalFetch = globalThis.fetch;
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it('fetches and parses config from network', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: () => Promise.resolve(LLAMA_2_7B_CONFIG),
    });

    const result = await fetchModelConfig('meta-llama/Llama-2-7b-hf');
    expect(result.hiddenSize).toBe(4096);
    expect(result.architecture.family).toBe('llama');

    expect(globalThis.fetch).toHaveBeenCalledWith(
      'https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/config.json',
    );
  });

  it('throws on network error', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 404,
      statusText: 'Not Found',
    });

    await expect(fetchModelConfig('nonexistent/model')).rejects.toThrow(
      'Failed to fetch model config',
    );
  });

  it('uses cache when available', async () => {
    const encoder = new TextEncoder();
    const cachedData = encoder.encode(JSON.stringify(BERT_BASE_CONFIG)).buffer as ArrayBuffer;

    const mockCache = {
      has: vi.fn().mockResolvedValue(true),
      get: vi.fn().mockResolvedValue(cachedData),
      put: vi.fn().mockResolvedValue(undefined),
      getCachedTensorNames: vi.fn().mockResolvedValue([]),
      clear: vi.fn().mockResolvedValue(undefined),
    };

    globalThis.fetch = vi.fn();

    const result = await fetchModelConfig('bert-base-uncased', mockCache as any);
    expect(result.hiddenSize).toBe(768);
    expect(result.architecture.family).toBe('bert');

    // fetch should NOT have been called since cache had data
    expect(globalThis.fetch).not.toHaveBeenCalled();
    expect(mockCache.get).toHaveBeenCalledWith('bert-base-uncased', '__config__');
  });

  it('fetches from network when cache misses', async () => {
    const mockCache = {
      has: vi.fn().mockResolvedValue(false),
      get: vi.fn().mockResolvedValue(null),
      put: vi.fn().mockResolvedValue(undefined),
      getCachedTensorNames: vi.fn().mockResolvedValue([]),
      clear: vi.fn().mockResolvedValue(undefined),
    };

    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: () => Promise.resolve(MISTRAL_7B_CONFIG),
    });

    const result = await fetchModelConfig('mistralai/Mistral-7B-v0.1', mockCache as any);
    expect(result.hiddenSize).toBe(4096);
    expect(result.architecture.attentionType).toBe('gqa');

    // Verify it was cached for next time
    expect(mockCache.put).toHaveBeenCalledWith(
      'mistralai/Mistral-7B-v0.1',
      '__config__',
      expect.any(ArrayBuffer),
    );
  });

  it('skips cache when no cache manager provided', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: () => Promise.resolve(LLAMA_3_8B_CONFIG),
    });

    const result = await fetchModelConfig('meta-llama/Llama-3-8B');
    expect(result.numKeyValueHeads).toBe(8);
    expect(result.architecture.attentionType).toBe('gqa');
  });

  it('works with full safetensors URL', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: () => Promise.resolve(BERT_BASE_CONFIG),
    });

    await fetchModelConfig(
      'https://huggingface.co/bert-base-uncased/resolve/main/model.safetensors',
    );

    expect(globalThis.fetch).toHaveBeenCalledWith(
      'https://huggingface.co/bert-base-uncased/resolve/main/config.json',
    );
  });
});
