import { describe, it, expect } from 'vitest';
import {
  parseSafetensorsWithData,
  buildSafetensors,
  float32ToFloat16Buffer,
  float16BitsToFloat32,
  dtypeByteSize,
} from '../safetensors-writer.js';
import type { WritableTensor } from '../safetensors-writer.js';
import {
  detectLayerSkipCheckpoint,
  detectArchitectureFamily,
  getEarlyExitSourceTensors,
  convertToEarlyExit,
  formatConvertStats,
} from '../early-exit-converter.js';
import type { ConvertStats } from '../early-exit-converter.js';

// ─── Helpers ───────────────────────────────────────────────────────────────

/** Create a Float32 tensor with the given shape and sequential values */
function makeF32Tensor(shape: number[], startVal = 1): WritableTensor {
  const numElements = shape.reduce((a, b) => a * b, 1);
  const data = new Float32Array(numElements);
  for (let i = 0; i < numElements; i++) {
    data[i] = startVal + i;
  }
  return { dtype: 'F32', shape, data: data.buffer as ArrayBuffer };
}

/** Create a minimal TinyLlama-like model (2 layers, hidden_size=4, vocab_size=8) */
function makeTinyLlamaModel(): {
  tensors: Map<string, WritableTensor>;
  config: Record<string, unknown>;
} {
  const hiddenSize = 4;
  const vocabSize = 8;
  const intermediateSize = 8;

  const tensors = new Map<string, WritableTensor>();

  // Embeddings
  tensors.set('model.embed_tokens.weight', makeF32Tensor([vocabSize, hiddenSize]));

  // 2 transformer layers
  for (let i = 0; i < 2; i++) {
    const prefix = `model.layers.${i}`;
    tensors.set(`${prefix}.self_attn.q_proj.weight`, makeF32Tensor([hiddenSize, hiddenSize]));
    tensors.set(`${prefix}.self_attn.k_proj.weight`, makeF32Tensor([hiddenSize, hiddenSize]));
    tensors.set(`${prefix}.self_attn.v_proj.weight`, makeF32Tensor([hiddenSize, hiddenSize]));
    tensors.set(`${prefix}.self_attn.o_proj.weight`, makeF32Tensor([hiddenSize, hiddenSize]));
    tensors.set(`${prefix}.mlp.gate_proj.weight`, makeF32Tensor([intermediateSize, hiddenSize]));
    tensors.set(`${prefix}.mlp.up_proj.weight`, makeF32Tensor([intermediateSize, hiddenSize]));
    tensors.set(`${prefix}.mlp.down_proj.weight`, makeF32Tensor([hiddenSize, intermediateSize]));
    tensors.set(`${prefix}.input_layernorm.weight`, makeF32Tensor([hiddenSize]));
    tensors.set(`${prefix}.post_attention_layernorm.weight`, makeF32Tensor([hiddenSize]));
  }

  // Final norm + LM head
  tensors.set('model.norm.weight', makeF32Tensor([hiddenSize], 100));
  tensors.set('lm_head.weight', makeF32Tensor([vocabSize, hiddenSize], 200));

  const config = {
    architectures: ['LlamaForCausalLM'],
    model_type: 'llama',
    hidden_size: hiddenSize,
    num_hidden_layers: 2,
    num_attention_heads: 2,
    num_key_value_heads: 2,
    intermediate_size: intermediateSize,
    vocab_size: vocabSize,
    max_position_embeddings: 128,
    rms_norm_eps: 1e-5,
    hidden_act: 'silu',
  };

  return { tensors, config };
}

/** Create a minimal BERT-like model */
function makeTinyBertModel(): {
  tensors: Map<string, WritableTensor>;
  config: Record<string, unknown>;
} {
  const hiddenSize = 4;
  const vocabSize = 8;

  const tensors = new Map<string, WritableTensor>();
  tensors.set('bert.embeddings.word_embeddings.weight', makeF32Tensor([vocabSize, hiddenSize]));
  tensors.set('bert.embeddings.position_embeddings.weight', makeF32Tensor([32, hiddenSize]));
  tensors.set('bert.encoder.layer.0.attention.self.query.weight', makeF32Tensor([hiddenSize, hiddenSize]));
  tensors.set('cls.predictions.transform.LayerNorm.weight', makeF32Tensor([hiddenSize], 50));
  tensors.set('cls.predictions.transform.LayerNorm.bias', makeF32Tensor([hiddenSize], 60));
  tensors.set('cls.predictions.decoder.weight', makeF32Tensor([vocabSize, hiddenSize], 70));

  const config = {
    architectures: ['BertForMaskedLM'],
    model_type: 'bert',
    hidden_size: hiddenSize,
    num_hidden_layers: 1,
    num_attention_heads: 2,
    intermediate_size: 8,
    vocab_size: vocabSize,
    layer_norm_eps: 1e-12,
    hidden_act: 'gelu',
  };

  return { tensors, config };
}

/** Create a model with LayerSkip-style early-exit heads already present */
function makeLayerSkipModel(): {
  tensors: Map<string, WritableTensor>;
  config: Record<string, unknown>;
} {
  const { tensors, config } = makeTinyLlamaModel();

  // Add pre-existing early-exit head tensors
  tensors.set('early_exit.0.norm.weight', makeF32Tensor([4], 300));
  tensors.set('early_exit.0.lm_head.weight', makeF32Tensor([8, 4], 400));
  tensors.set('early_exit.1.norm.weight', makeF32Tensor([4], 500));
  tensors.set('early_exit.1.lm_head.weight', makeF32Tensor([8, 4], 600));

  return { tensors, config };
}

// ─── safetensors-writer tests ──────────────────────────────────────────────

describe('parseSafetensorsWithData', () => {
  it('round-trips through build and parse', () => {
    const tensors = new Map<string, WritableTensor>();
    tensors.set('weight_a', makeF32Tensor([2, 3]));
    tensors.set('weight_b', makeF32Tensor([4]));

    const buffer = buildSafetensors(tensors, { format: 'pt' });
    const parsed = parseSafetensorsWithData(buffer);

    expect(parsed.tensors.size).toBe(2);
    expect(parsed.metadata).toEqual({ format: 'pt' });

    const a = parsed.tensors.get('weight_a')!;
    expect(a.dtype).toBe('F32');
    expect(a.shape).toEqual([2, 3]);
    expect(a.data.byteLength).toBe(24); // 6 floats * 4 bytes

    const b = parsed.tensors.get('weight_b')!;
    expect(b.dtype).toBe('F32');
    expect(b.shape).toEqual([4]);
    expect(b.data.byteLength).toBe(16);
  });

  it('preserves tensor data values through round-trip', () => {
    const original = new Float32Array([1.5, 2.5, 3.5, 4.5]);
    const tensors = new Map<string, WritableTensor>();
    tensors.set('test', {
      dtype: 'F32',
      shape: [4],
      data: original.buffer as ArrayBuffer,
    });

    const buffer = buildSafetensors(tensors);
    const parsed = parseSafetensorsWithData(buffer);

    const roundTripped = new Float32Array(parsed.tensors.get('test')!.data);
    expect([...roundTripped]).toEqual([1.5, 2.5, 3.5, 4.5]);
  });

  it('handles empty metadata', () => {
    const tensors = new Map<string, WritableTensor>();
    tensors.set('w', makeF32Tensor([2]));

    const buffer = buildSafetensors(tensors);
    const parsed = parseSafetensorsWithData(buffer);

    expect(parsed.metadata).toBeUndefined();
    expect(parsed.tensors.size).toBe(1);
  });

  it('handles multiple tensors with correct offsets', () => {
    const tensors = new Map<string, WritableTensor>();
    const dataA = new Float32Array([1, 2, 3]);
    const dataB = new Float32Array([10, 20]);
    const dataC = new Float32Array([100]);

    tensors.set('a', { dtype: 'F32', shape: [3], data: dataA.buffer as ArrayBuffer });
    tensors.set('b', { dtype: 'F32', shape: [2], data: dataB.buffer as ArrayBuffer });
    tensors.set('c', { dtype: 'F32', shape: [1], data: dataC.buffer as ArrayBuffer });

    const buffer = buildSafetensors(tensors);
    const parsed = parseSafetensorsWithData(buffer);

    expect([...new Float32Array(parsed.tensors.get('a')!.data)]).toEqual([1, 2, 3]);
    expect([...new Float32Array(parsed.tensors.get('b')!.data)]).toEqual([10, 20]);
    expect([...new Float32Array(parsed.tensors.get('c')!.data)]).toEqual([100]);
  });

  it('throws on truncated buffer', () => {
    const buffer = new ArrayBuffer(16); // Large enough for uint64 but not for claimed header
    const view = new DataView(buffer);
    view.setUint32(0, 1000, true); // Claim 1000-byte header
    view.setUint32(4, 0, true);

    expect(() => parseSafetensorsWithData(buffer)).toThrow('Header size');
  });
});

describe('buildSafetensors', () => {
  it('produces valid safetensors binary format', () => {
    const tensors = new Map<string, WritableTensor>();
    tensors.set('weight', makeF32Tensor([2, 2]));

    const buffer = buildSafetensors(tensors);
    const view = new DataView(buffer);

    // First 8 bytes: header size
    const headerSize = view.getUint32(0, true);
    expect(headerSize).toBeGreaterThan(0);

    // Parse header JSON
    const headerBytes = new Uint8Array(buffer, 8, headerSize);
    const header = JSON.parse(new TextDecoder().decode(headerBytes));
    expect(header.weight).toBeDefined();
    expect(header.weight.dtype).toBe('F32');
    expect(header.weight.shape).toEqual([2, 2]);
    expect(header.weight.data_offsets).toEqual([0, 16]);
  });

  it('sorts tensors alphabetically', () => {
    const tensors = new Map<string, WritableTensor>();
    tensors.set('z_weight', makeF32Tensor([2]));
    tensors.set('a_weight', makeF32Tensor([2]));
    tensors.set('m_weight', makeF32Tensor([2]));

    const buffer = buildSafetensors(tensors);
    const view = new DataView(buffer);
    const headerSize = view.getUint32(0, true);
    const header = JSON.parse(
      new TextDecoder().decode(new Uint8Array(buffer, 8, headerSize)),
    );

    // a_weight should be first (offset 0), then m_weight, then z_weight
    expect(header.a_weight.data_offsets[0]).toBe(0);
    expect(header.m_weight.data_offsets[0]).toBe(8); // 2 floats = 8 bytes
    expect(header.z_weight.data_offsets[0]).toBe(16);
  });

  it('includes metadata in header', () => {
    const tensors = new Map<string, WritableTensor>();
    tensors.set('w', makeF32Tensor([1]));

    const buffer = buildSafetensors(tensors, { format: 'pt', tool: 'test' });
    const view = new DataView(buffer);
    const headerSize = view.getUint32(0, true);
    const header = JSON.parse(
      new TextDecoder().decode(new Uint8Array(buffer, 8, headerSize)),
    );

    expect(header.__metadata__).toEqual({ format: 'pt', tool: 'test' });
  });
});

describe('float32ToFloat16Buffer', () => {
  it('converts simple values correctly', () => {
    const f32 = new Float32Array([1.0, 2.0, 0.5, -1.0, 0.0]);
    const f16Buffer = float32ToFloat16Buffer(f32.buffer as ArrayBuffer);
    const f16 = new Uint16Array(f16Buffer);

    expect(float16BitsToFloat32(f16[0])).toBeCloseTo(1.0, 3);
    expect(float16BitsToFloat32(f16[1])).toBeCloseTo(2.0, 3);
    expect(float16BitsToFloat32(f16[2])).toBeCloseTo(0.5, 3);
    expect(float16BitsToFloat32(f16[3])).toBeCloseTo(-1.0, 3);
    expect(float16BitsToFloat32(f16[4])).toBe(0);
  });

  it('halves the buffer size', () => {
    const f32 = new Float32Array(100);
    const f16Buffer = float32ToFloat16Buffer(f32.buffer as ArrayBuffer);

    expect(f16Buffer.byteLength).toBe(200); // 100 elements * 2 bytes
  });

  it('handles infinity', () => {
    const f32 = new Float32Array([Infinity, -Infinity]);
    const f16Buffer = float32ToFloat16Buffer(f32.buffer as ArrayBuffer);
    const f16 = new Uint16Array(f16Buffer);

    expect(float16BitsToFloat32(f16[0])).toBe(Infinity);
    expect(float16BitsToFloat32(f16[1])).toBe(-Infinity);
  });

  it('handles NaN', () => {
    const f32 = new Float32Array([NaN]);
    const f16Buffer = float32ToFloat16Buffer(f32.buffer as ArrayBuffer);
    const f16 = new Uint16Array(f16Buffer);

    expect(float16BitsToFloat32(f16[0])).toBeNaN();
  });

  it('overflows large values to infinity', () => {
    const f32 = new Float32Array([100000.0]); // > fp16 max (~65504)
    const f16Buffer = float32ToFloat16Buffer(f32.buffer as ArrayBuffer);
    const f16 = new Uint16Array(f16Buffer);

    expect(float16BitsToFloat32(f16[0])).toBe(Infinity);
  });

  it('underflows tiny values to zero', () => {
    const f32 = new Float32Array([1e-10]); // Way below fp16 subnormal range
    const f16Buffer = float32ToFloat16Buffer(f32.buffer as ArrayBuffer);
    const f16 = new Uint16Array(f16Buffer);

    expect(float16BitsToFloat32(f16[0])).toBe(0);
  });

  it('preserves sign for negative zero', () => {
    const f32 = new Float32Array([-0.0]);
    const f16Buffer = float32ToFloat16Buffer(f32.buffer as ArrayBuffer);
    const f16 = new Uint16Array(f16Buffer);

    // -0 should have sign bit set
    expect(f16[0] & 0x8000).toBe(0x8000);
  });
});

describe('float16BitsToFloat32', () => {
  it('converts known fp16 bit patterns', () => {
    expect(float16BitsToFloat32(0x3c00)).toBeCloseTo(1.0, 5); // 1.0 in fp16
    expect(float16BitsToFloat32(0x4000)).toBeCloseTo(2.0, 5); // 2.0 in fp16
    expect(float16BitsToFloat32(0x0000)).toBe(0); // +0
    expect(float16BitsToFloat32(0x7c00)).toBe(Infinity); // +Inf
    expect(float16BitsToFloat32(0xfc00)).toBe(-Infinity); // -Inf
  });
});

describe('dtypeByteSize', () => {
  it('returns correct sizes for all dtypes', () => {
    expect(dtypeByteSize('F32')).toBe(4);
    expect(dtypeByteSize('F16')).toBe(2);
    expect(dtypeByteSize('BF16')).toBe(2);
    expect(dtypeByteSize('F64')).toBe(8);
    expect(dtypeByteSize('I8')).toBe(1);
    expect(dtypeByteSize('U8')).toBe(1);
    expect(dtypeByteSize('BOOL')).toBe(1);
    expect(dtypeByteSize('I32')).toBe(4);
    expect(dtypeByteSize('I64')).toBe(8);
  });

  it('is case-insensitive', () => {
    expect(dtypeByteSize('f32')).toBe(4);
    expect(dtypeByteSize('f16')).toBe(2);
  });
});

// ─── early-exit-converter tests ────────────────────────────────────────────

describe('detectLayerSkipCheckpoint', () => {
  it('returns false for standard models', () => {
    const names = [
      'model.layers.0.self_attn.q_proj.weight',
      'model.norm.weight',
      'lm_head.weight',
    ];
    expect(detectLayerSkipCheckpoint(names)).toBe(false);
  });

  it('returns true when early_exit. prefix tensors exist', () => {
    const names = [
      'model.layers.0.self_attn.q_proj.weight',
      'early_exit.0.norm.weight',
      'early_exit.0.lm_head.weight',
    ];
    expect(detectLayerSkipCheckpoint(names)).toBe(true);
  });

  it('returns true when .early_exit. infix tensors exist', () => {
    const names = ['model.layers.0.early_exit.weight'];
    expect(detectLayerSkipCheckpoint(names)).toBe(true);
  });
});

describe('detectArchitectureFamily', () => {
  it('detects llama from architectures field', () => {
    const config = { architectures: ['LlamaForCausalLM'] };
    expect(detectArchitectureFamily(config, [])).toBe('llama');
  });

  it('detects bert from architectures field', () => {
    const config = { architectures: ['BertForMaskedLM'] };
    expect(detectArchitectureFamily(config, [])).toBe('bert');
  });

  it('detects gpt from architectures field', () => {
    const config = { architectures: ['GPT2LMHeadModel'] };
    expect(detectArchitectureFamily(config, [])).toBe('gpt');
  });

  it('detects llama variants (mistral, qwen, gemma, phi)', () => {
    expect(detectArchitectureFamily({ architectures: ['MistralForCausalLM'] }, [])).toBe('llama');
    expect(detectArchitectureFamily({ architectures: ['Qwen2ForCausalLM'] }, [])).toBe('llama');
    expect(detectArchitectureFamily({ architectures: ['GemmaForCausalLM'] }, [])).toBe('llama');
    expect(detectArchitectureFamily({ architectures: ['PhiForCausalLM'] }, [])).toBe('llama');
  });

  it('falls back to model_type', () => {
    expect(detectArchitectureFamily({ model_type: 'llama' }, [])).toBe('llama');
    expect(detectArchitectureFamily({ model_type: 'gpt2' }, [])).toBe('gpt');
    expect(detectArchitectureFamily({ model_type: 'bert' }, [])).toBe('bert');
  });

  it('falls back to tensor name patterns', () => {
    expect(detectArchitectureFamily({}, ['model.layers.0.weight'])).toBe('llama');
    expect(detectArchitectureFamily({}, ['bert.encoder.layer.0.weight'])).toBe('bert');
    expect(detectArchitectureFamily({}, ['transformer.h.0.weight'])).toBe('gpt');
  });

  it('returns unknown when nothing matches', () => {
    expect(detectArchitectureFamily({}, ['some.random.weight'])).toBe('unknown');
  });
});

describe('getEarlyExitSourceTensors', () => {
  it('returns llama tensor names', () => {
    const sources = getEarlyExitSourceTensors('llama');
    expect(sources.normWeight).toBe('model.norm.weight');
    expect(sources.normBias).toBeNull();
    expect(sources.lmHeadWeight).toBe('lm_head.weight');
    expect(sources.embeddingWeight).toBe('model.embed_tokens.weight');
  });

  it('returns bert tensor names', () => {
    const sources = getEarlyExitSourceTensors('bert');
    expect(sources.normWeight).toBe('cls.predictions.transform.LayerNorm.weight');
    expect(sources.normBias).toBe('cls.predictions.transform.LayerNorm.bias');
    expect(sources.lmHeadWeight).toBe('cls.predictions.decoder.weight');
  });

  it('returns gpt tensor names', () => {
    const sources = getEarlyExitSourceTensors('gpt');
    expect(sources.normWeight).toBe('transformer.ln_f.weight');
    expect(sources.normBias).toBe('transformer.ln_f.bias');
    expect(sources.lmHeadWeight).toBe('lm_head.weight');
    expect(sources.embeddingWeight).toBe('transformer.wte.weight');
  });

  it('returns llama-style defaults for unknown family', () => {
    const sources = getEarlyExitSourceTensors('unknown');
    expect(sources.normWeight).toBe('model.norm.weight');
    expect(sources.lmHeadWeight).toBe('lm_head.weight');
  });
});

describe('convertToEarlyExit', () => {
  describe('standard Llama model', () => {
    it('adds early_exit tensors from final norm + LM head', () => {
      const { tensors, config } = makeTinyLlamaModel();
      const result = convertToEarlyExit(tensors, config);

      expect(result.tensors.has('early_exit.norm.weight')).toBe(true);
      expect(result.tensors.has('early_exit.lm_head.weight')).toBe(true);
      // RMSNorm has no bias
      expect(result.tensors.has('early_exit.norm.bias')).toBe(false);
    });

    it('early_exit.norm.weight matches model.norm.weight data', () => {
      const { tensors, config } = makeTinyLlamaModel();
      const result = convertToEarlyExit(tensors, config);

      const originalNorm = new Float32Array(tensors.get('model.norm.weight')!.data);
      const earlyNorm = new Float32Array(result.tensors.get('early_exit.norm.weight')!.data);
      expect([...earlyNorm]).toEqual([...originalNorm]);
    });

    it('early_exit.lm_head.weight matches lm_head.weight data', () => {
      const { tensors, config } = makeTinyLlamaModel();
      const result = convertToEarlyExit(tensors, config);

      const originalLm = new Float32Array(tensors.get('lm_head.weight')!.data);
      const earlyLm = new Float32Array(result.tensors.get('early_exit.lm_head.weight')!.data);
      expect([...earlyLm]).toEqual([...originalLm]);
    });

    it('preserves all original tensors', () => {
      const { tensors, config } = makeTinyLlamaModel();
      const originalNames = [...tensors.keys()].sort();
      const result = convertToEarlyExit(tensors, config);

      for (const name of originalNames) {
        expect(result.tensors.has(name)).toBe(true);
      }
    });

    it('sets early_exit and weight_tied in config', () => {
      const { tensors, config } = makeTinyLlamaModel();
      const result = convertToEarlyExit(tensors, config);

      expect(result.config.early_exit).toBe(true);
      expect(result.config.early_exit_mode).toBe('weight_tied');
    });

    it('sets converter metadata', () => {
      const { tensors, config } = makeTinyLlamaModel();
      const result = convertToEarlyExit(tensors, config);

      expect(result.metadata.early_exit).toBe('true');
      expect(result.metadata.early_exit_mode).toBe('weight_tied');
      expect(result.metadata.converter).toBe('progressive-inference');
    });

    it('computes correct stats', () => {
      const { tensors, config } = makeTinyLlamaModel();
      const result = convertToEarlyExit(tensors, config);

      expect(result.stats.earlyExitTensorCount).toBe(2); // norm + lm_head
      expect(result.stats.tensorCount).toBe(tensors.size + 2);
      expect(result.stats.earlyExitBytes).toBeGreaterThan(0);
      expect(result.stats.totalBytes).toBe(
        result.stats.originalBytes + result.stats.earlyExitBytes,
      );
    });
  });

  describe('standard BERT model', () => {
    it('adds early_exit tensors including bias', () => {
      const { tensors, config } = makeTinyBertModel();
      const result = convertToEarlyExit(tensors, config);

      expect(result.tensors.has('early_exit.norm.weight')).toBe(true);
      expect(result.tensors.has('early_exit.norm.bias')).toBe(true);
      expect(result.tensors.has('early_exit.lm_head.weight')).toBe(true);
    });

    it('early_exit norm data matches BERT LayerNorm', () => {
      const { tensors, config } = makeTinyBertModel();
      const result = convertToEarlyExit(tensors, config);

      const origWeight = new Float32Array(
        tensors.get('cls.predictions.transform.LayerNorm.weight')!.data,
      );
      const earlyWeight = new Float32Array(
        result.tensors.get('early_exit.norm.weight')!.data,
      );
      expect([...earlyWeight]).toEqual([...origWeight]);

      const origBias = new Float32Array(
        tensors.get('cls.predictions.transform.LayerNorm.bias')!.data,
      );
      const earlyBias = new Float32Array(
        result.tensors.get('early_exit.norm.bias')!.data,
      );
      expect([...earlyBias]).toEqual([...origBias]);
    });
  });

  describe('weight tying fallback', () => {
    it('uses embedding weight when lm_head.weight is absent', () => {
      const { tensors, config } = makeTinyLlamaModel();
      tensors.delete('lm_head.weight');

      const result = convertToEarlyExit(tensors, config);

      // Should fall back to model.embed_tokens.weight
      expect(result.tensors.has('early_exit.lm_head.weight')).toBe(true);
      const embeddingData = new Float32Array(
        tensors.get('model.embed_tokens.weight')!.data,
      );
      const earlyLm = new Float32Array(
        result.tensors.get('early_exit.lm_head.weight')!.data,
      );
      expect([...earlyLm]).toEqual([...embeddingData]);
    });
  });

  describe('LayerSkip model', () => {
    it('preserves existing early-exit tensors', () => {
      const { tensors, config } = makeLayerSkipModel();
      const result = convertToEarlyExit(tensors, config);

      expect(result.tensors.has('early_exit.0.norm.weight')).toBe(true);
      expect(result.tensors.has('early_exit.0.lm_head.weight')).toBe(true);
      expect(result.tensors.has('early_exit.1.norm.weight')).toBe(true);
      expect(result.tensors.has('early_exit.1.lm_head.weight')).toBe(true);
    });

    it('does not add additional early_exit tensors', () => {
      const { tensors, config } = makeLayerSkipModel();
      const result = convertToEarlyExit(tensors, config);

      // Should NOT have generic early_exit.norm.weight / early_exit.lm_head.weight
      expect(result.tensors.has('early_exit.norm.weight')).toBe(false);
      expect(result.tensors.has('early_exit.lm_head.weight')).toBe(false);
    });

    it('sets layer_skip mode in config and metadata', () => {
      const { tensors, config } = makeLayerSkipModel();
      const result = convertToEarlyExit(tensors, config);

      expect(result.config.early_exit_mode).toBe('layer_skip');
      expect(result.metadata.early_exit_mode).toBe('layer_skip');
    });

    it('counts early-exit tensors correctly', () => {
      const { tensors, config } = makeLayerSkipModel();
      const result = convertToEarlyExit(tensors, config);

      expect(result.stats.earlyExitTensorCount).toBe(4);
    });
  });

  describe('fp16 quantization', () => {
    it('converts F32 tensors to F16 when quantize=true', () => {
      const { tensors, config } = makeTinyLlamaModel();
      const result = convertToEarlyExit(tensors, config, { quantize: true });

      for (const [, tensor] of result.tensors) {
        expect(tensor.dtype).toBe('F16');
      }
    });

    it('halves the total data size', () => {
      const { tensors, config } = makeTinyLlamaModel();
      const unquantized = convertToEarlyExit(tensors, config);
      const quantized = convertToEarlyExit(tensors, config, { quantize: true });

      expect(quantized.stats.totalBytes).toBeCloseTo(
        unquantized.stats.totalBytes / 2,
        -1,
      );
    });

    it('quantized values are approximately correct', () => {
      const f32 = new Float32Array([1.0, 2.0, 0.5, -1.0]);
      const tensor: WritableTensor = {
        dtype: 'F32',
        shape: [4],
        data: f32.buffer as ArrayBuffer,
      };
      const tensors = new Map<string, WritableTensor>();
      tensors.set('model.norm.weight', tensor);
      tensors.set('model.embed_tokens.weight', makeF32Tensor([4]));

      const result = convertToEarlyExit(
        tensors,
        { architectures: ['LlamaForCausalLM'] },
        { quantize: true },
      );

      const normTensor = result.tensors.get('model.norm.weight')!;
      expect(normTensor.dtype).toBe('F16');
      expect(normTensor.data.byteLength).toBe(8); // 4 elements * 2 bytes

      // Verify values are approximately correct
      const f16 = new Uint16Array(normTensor.data);
      expect(float16BitsToFloat32(f16[0])).toBeCloseTo(1.0, 2);
      expect(float16BitsToFloat32(f16[1])).toBeCloseTo(2.0, 2);
      expect(float16BitsToFloat32(f16[2])).toBeCloseTo(0.5, 2);
      expect(float16BitsToFloat32(f16[3])).toBeCloseTo(-1.0, 2);
    });

    it('does not quantize non-F32 tensors', () => {
      const tensors = new Map<string, WritableTensor>();
      const f16Data = new Uint16Array([0x3c00, 0x4000]); // 1.0, 2.0 in fp16
      tensors.set('model.norm.weight', {
        dtype: 'F16',
        shape: [2],
        data: f16Data.buffer as ArrayBuffer,
      });
      tensors.set('model.embed_tokens.weight', {
        dtype: 'F16',
        shape: [2],
        data: f16Data.buffer as ArrayBuffer,
      });

      const result = convertToEarlyExit(
        tensors,
        { architectures: ['LlamaForCausalLM'] },
        { quantize: true },
      );

      const normTensor = result.tensors.get('model.norm.weight')!;
      expect(normTensor.dtype).toBe('F16');
      expect(normTensor.data.byteLength).toBe(4); // Unchanged
    });
  });

  describe('data isolation', () => {
    it('does not modify input tensors', () => {
      const { tensors, config } = makeTinyLlamaModel();
      const originalNormData = new Float32Array(
        tensors.get('model.norm.weight')!.data,
      );
      const before = [...originalNormData];

      convertToEarlyExit(tensors, config);

      const after = [...new Float32Array(tensors.get('model.norm.weight')!.data)];
      expect(after).toEqual(before);
    });

    it('does not modify input config', () => {
      const { tensors, config } = makeTinyLlamaModel();
      const configBefore = JSON.stringify(config);

      convertToEarlyExit(tensors, config);

      expect(JSON.stringify(config)).toBe(configBefore);
    });
  });
});

describe('end-to-end: convert → build → parse round-trip', () => {
  it('TinyLlama-like model round-trips through safetensors', () => {
    const { tensors, config } = makeTinyLlamaModel();
    const result = convertToEarlyExit(tensors, config);

    // Build safetensors binary
    const buffer = buildSafetensors(result.tensors, result.metadata);

    // Parse it back
    const parsed = parseSafetensorsWithData(buffer);

    // Verify all tensors present
    expect(parsed.tensors.size).toBe(result.tensors.size);
    expect(parsed.tensors.has('early_exit.norm.weight')).toBe(true);
    expect(parsed.tensors.has('early_exit.lm_head.weight')).toBe(true);

    // Verify metadata
    expect(parsed.metadata?.early_exit).toBe('true');
    expect(parsed.metadata?.converter).toBe('progressive-inference');

    // Verify data integrity
    const originalNorm = new Float32Array(tensors.get('model.norm.weight')!.data);
    const parsedNorm = new Float32Array(parsed.tensors.get('early_exit.norm.weight')!.data);
    expect([...parsedNorm]).toEqual([...originalNorm]);
  });

  it('quantized model round-trips correctly', () => {
    const { tensors, config } = makeTinyLlamaModel();
    const result = convertToEarlyExit(tensors, config, { quantize: true });

    const buffer = buildSafetensors(result.tensors, result.metadata);
    const parsed = parseSafetensorsWithData(buffer);

    // All tensors should be F16
    for (const [, tensor] of parsed.tensors) {
      expect(tensor.dtype).toBe('F16');
    }

    // Verify values are approximately correct after round-trip
    const normData = new Uint16Array(parsed.tensors.get('model.norm.weight')!.data);
    // model.norm.weight was created with startVal=100
    expect(float16BitsToFloat32(normData[0])).toBeCloseTo(100.0, 0);
  });

  it('LayerSkip model round-trips with existing early-exit heads', () => {
    const { tensors, config } = makeLayerSkipModel();
    const result = convertToEarlyExit(tensors, config);

    const buffer = buildSafetensors(result.tensors, result.metadata);
    const parsed = parseSafetensorsWithData(buffer);

    expect(parsed.tensors.has('early_exit.0.norm.weight')).toBe(true);
    expect(parsed.tensors.has('early_exit.1.lm_head.weight')).toBe(true);
    expect(parsed.metadata?.early_exit_mode).toBe('layer_skip');
  });
});

describe('formatConvertStats', () => {
  it('formats stats into readable string', () => {
    const stats: ConvertStats = {
      totalBytes: 1024 * 1024, // 1 MB
      originalBytes: 900 * 1024,
      earlyExitBytes: 124 * 1024,
      layerSizes: new Map([
        ['model.layers.0', 400 * 1024],
        ['model.layers.1', 400 * 1024],
        ['early_exit', 124 * 1024],
        ['model.embed_tokens', 100 * 1024],
      ]),
      tensorCount: 25,
      earlyExitTensorCount: 2,
    };

    const output = formatConvertStats(stats);

    expect(output).toContain('Total tensors: 25');
    expect(output).toContain('Early-exit: 2 tensors');
    expect(output).toContain('Total size: 1.0 MB');
    expect(output).toContain('Per-layer breakdown:');
    expect(output).toContain('early_exit:');
    expect(output).toContain('model.layers.0:');
  });

  it('handles small byte values', () => {
    const stats: ConvertStats = {
      totalBytes: 100,
      originalBytes: 80,
      earlyExitBytes: 20,
      layerSizes: new Map([['test', 100]]),
      tensorCount: 1,
      earlyExitTensorCount: 0,
    };

    const output = formatConvertStats(stats);
    expect(output).toContain('100 B');
  });

  it('handles KB range', () => {
    const stats: ConvertStats = {
      totalBytes: 5000,
      originalBytes: 4000,
      earlyExitBytes: 1000,
      layerSizes: new Map([['test', 5000]]),
      tensorCount: 2,
      earlyExitTensorCount: 1,
    };

    const output = formatConvertStats(stats);
    expect(output).toContain('4.9 KB');
  });
});
