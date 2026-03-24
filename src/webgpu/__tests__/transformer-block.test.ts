import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  TransformerBlock,
  getBlockWeightMapping,
  cpuTransformerBlockForward,
} from '../transformer-block.js';
import type {
  TransformerBlockConfig,
  TransformerBlockWeights,
} from '../transformer-block.js';
import {
  cpuGelu,
  cpuSilu,
  cpuAdd,
  cpuMul,
  generateGeluShader,
  generateSiluShader,
  generateAddShader,
  generateMulShader,
  ELEMENTWISE_WORKGROUP_SIZE,
  computeElementWiseWorkgroups,
} from '../kernels/activations.js';

// ─── Mock setup ─────────────────────────────────────────────────────

function setupGPUBufferUsage() {
  (globalThis as Record<string, unknown>).GPUBufferUsage = {
    STORAGE: 0x0080,
    COPY_DST: 0x0008,
    COPY_SRC: 0x0004,
    UNIFORM: 0x0040,
  };
}

let bufferIdCounter = 0;

function createMockDevice() {
  bufferIdCounter = 0;
  const mockDevice = {
    createShaderModule: vi.fn(() => ({})),
    createComputePipeline: vi.fn(() => ({
      getBindGroupLayout: vi.fn().mockReturnValue({}),
    })),
    createBindGroup: vi.fn(() => ({})),
    createCommandEncoder: vi.fn(() => ({
      beginComputePass: vi.fn(() => ({
        setPipeline: vi.fn(),
        setBindGroup: vi.fn(),
        dispatchWorkgroups: vi.fn(),
        end: vi.fn(),
      })),
      finish: vi.fn(() => ({})),
    })),
    createBuffer: vi.fn((descriptor: { label?: string; size: number; usage: number }) => ({
      __id: bufferIdCounter++,
      label: descriptor.label ?? '',
      size: descriptor.size,
      usage: descriptor.usage,
      destroy: vi.fn(),
    })),
    queue: {
      writeBuffer: vi.fn(),
      submit: vi.fn(),
    },
  };

  return mockDevice as unknown as GPUDevice;
}

function createMockBuffer(label: string = ''): GPUBuffer {
  return { label, destroy: vi.fn() } as unknown as GPUBuffer;
}

function createPreNormConfig(): TransformerBlockConfig {
  return {
    hiddenSize: 8,
    intermediateSize: 16,
    numAttentionHeads: 2,
    numKVHeads: 2,
    headDim: 4,
    normType: 'rmsnorm',
    normEpsilon: 1e-5,
    activation: 'swiglu',
    archStyle: 'pre-norm',
    causal: true,
    useF16: false,
  };
}

function createPostNormConfig(): TransformerBlockConfig {
  return {
    hiddenSize: 8,
    intermediateSize: 16,
    numAttentionHeads: 2,
    numKVHeads: 2,
    headDim: 4,
    normType: 'layernorm',
    normEpsilon: 1e-12,
    activation: 'gelu',
    archStyle: 'post-norm',
    causal: false,
    useF16: false,
  };
}

function createPreNormWeights(): TransformerBlockWeights {
  return {
    attnNormWeight: createMockBuffer('attnNormWeight'),
    attnQWeight: createMockBuffer('attnQWeight'),
    attnKWeight: createMockBuffer('attnKWeight'),
    attnVWeight: createMockBuffer('attnVWeight'),
    attnOutWeight: createMockBuffer('attnOutWeight'),
    ffnNormWeight: createMockBuffer('ffnNormWeight'),
    ffnGateWeight: createMockBuffer('ffnGateWeight'),
    ffnUpWeight: createMockBuffer('ffnUpWeight'),
    ffnDownWeight: createMockBuffer('ffnDownWeight'),
  };
}

function createPostNormWeights(): TransformerBlockWeights {
  return {
    attnNormWeight: createMockBuffer('attnNormWeight'),
    attnNormBias: createMockBuffer('attnNormBias'),
    attnQWeight: createMockBuffer('attnQWeight'),
    attnQBias: createMockBuffer('attnQBias'),
    attnKWeight: createMockBuffer('attnKWeight'),
    attnKBias: createMockBuffer('attnKBias'),
    attnVWeight: createMockBuffer('attnVWeight'),
    attnVBias: createMockBuffer('attnVBias'),
    attnOutWeight: createMockBuffer('attnOutWeight'),
    attnOutBias: createMockBuffer('attnOutBias'),
    ffnNormWeight: createMockBuffer('ffnNormWeight'),
    ffnNormBias: createMockBuffer('ffnNormBias'),
    ffnUpWeight: createMockBuffer('ffnUpWeight'),
    ffnUpBias: createMockBuffer('ffnUpBias'),
    ffnDownWeight: createMockBuffer('ffnDownWeight'),
    ffnDownBias: createMockBuffer('ffnDownBias'),
  };
}

// ─── Activation kernel tests ────────────────────────────────────────

describe('activation kernels', () => {
  describe('generateGeluShader', () => {
    it('generates fp32 GELU shader', () => {
      const code = generateGeluShader({ useF16: false });
      expect(code).toContain('array<f32>');
      expect(code).toContain('SQRT_2_OVER_PI');
      expect(code).toContain('GELU_COEFF');
      expect(code).toContain('tanh(inner)');
      expect(code).toContain(`@workgroup_size(${ELEMENTWISE_WORKGROUP_SIZE})`);
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 GELU shader', () => {
      const code = generateGeluShader({ useF16: true });
      expect(code).toContain('array<f16>');
      expect(code).toContain('enable f16');
    });
  });

  describe('generateSiluShader', () => {
    it('generates fp32 SiLU shader', () => {
      const code = generateSiluShader({ useF16: false });
      expect(code).toContain('array<f32>');
      expect(code).toContain('exp(-x)');
      expect(code).not.toContain('enable f16');
    });

    it('generates fp16 SiLU shader', () => {
      const code = generateSiluShader({ useF16: true });
      expect(code).toContain('array<f16>');
      expect(code).toContain('enable f16');
    });
  });

  describe('generateAddShader', () => {
    it('generates fp32 add shader with two inputs', () => {
      const code = generateAddShader({ useF16: false });
      expect(code).toContain('var<storage, read> a: array<f32>');
      expect(code).toContain('var<storage, read> b: array<f32>');
      expect(code).toContain('a[idx] + b[idx]');
    });
  });

  describe('generateMulShader', () => {
    it('generates fp32 mul shader with two inputs', () => {
      const code = generateMulShader({ useF16: false });
      expect(code).toContain('var<storage, read> a: array<f32>');
      expect(code).toContain('var<storage, read> b: array<f32>');
      expect(code).toContain('a[idx] * b[idx]');
    });
  });

  describe('computeElementWiseWorkgroups', () => {
    it('computes workgroups for exact multiple of workgroup size', () => {
      const wg = computeElementWiseWorkgroups(256);
      expect(wg).toEqual({ x: 1, y: 1, z: 1 });
    });

    it('rounds up for non-exact sizes', () => {
      const wg = computeElementWiseWorkgroups(257);
      expect(wg).toEqual({ x: 2, y: 1, z: 1 });
    });

    it('handles large sizes', () => {
      const wg = computeElementWiseWorkgroups(100000);
      expect(wg.x).toBe(Math.ceil(100000 / 256));
    });
  });

  describe('cpuGelu', () => {
    it('returns 0 for input 0', () => {
      const result = cpuGelu(new Float32Array([0]));
      expect(result[0]).toBeCloseTo(0, 5);
    });

    it('is approximately identity for large positive values', () => {
      const result = cpuGelu(new Float32Array([3.0]));
      expect(result[0]).toBeCloseTo(3.0, 1);
    });

    it('is approximately 0 for large negative values', () => {
      const result = cpuGelu(new Float32Array([-3.0]));
      expect(result[0]).toBeCloseTo(0, 1);
    });

    it('handles multiple elements', () => {
      const input = new Float32Array([-1, 0, 1, 2]);
      const result = cpuGelu(input);
      expect(result.length).toBe(4);
      expect(result[0]).toBeCloseTo(-0.1588, 3);
      expect(result[1]).toBeCloseTo(0, 5);
      expect(result[2]).toBeCloseTo(0.8412, 3);
    });
  });

  describe('cpuSilu', () => {
    it('returns 0 for input 0', () => {
      const result = cpuSilu(new Float32Array([0]));
      expect(result[0]).toBeCloseTo(0, 5);
    });

    it('is approximately identity for large positive values', () => {
      const result = cpuSilu(new Float32Array([5.0]));
      expect(result[0]).toBeCloseTo(5.0, 1);
    });

    it('is approximately 0 for large negative values', () => {
      const result = cpuSilu(new Float32Array([-5.0]));
      expect(result[0]).toBeCloseTo(0, 1);
    });

    it('handles multiple elements', () => {
      const input = new Float32Array([-1, 0, 1]);
      const result = cpuSilu(input);
      expect(result.length).toBe(3);
      // SiLU(-1) = -1 / (1 + e^1) ≈ -0.2689
      expect(result[0]).toBeCloseTo(-0.2689, 3);
      expect(result[1]).toBeCloseTo(0, 5);
      // SiLU(1) = 1 / (1 + e^-1) ≈ 0.7311
      expect(result[2]).toBeCloseTo(0.7311, 3);
    });
  });

  describe('cpuAdd', () => {
    it('adds two arrays element-wise', () => {
      const a = new Float32Array([1, 2, 3]);
      const b = new Float32Array([4, 5, 6]);
      const result = cpuAdd(a, b);
      expect(Array.from(result)).toEqual([5, 7, 9]);
    });
  });

  describe('cpuMul', () => {
    it('multiplies two arrays element-wise', () => {
      const a = new Float32Array([1, 2, 3]);
      const b = new Float32Array([4, 5, 6]);
      const result = cpuMul(a, b);
      expect(Array.from(result)).toEqual([4, 10, 18]);
    });
  });
});

// ─── Weight mapping tests ───────────────────────────────────────────

describe('getBlockWeightMapping', () => {
  describe('Llama architecture', () => {
    it('maps layer 0 tensors correctly', () => {
      const mapping = getBlockWeightMapping('llama', 0);
      expect(mapping.attnNormWeight).toBe('model.layers.0.input_layernorm.weight');
      expect(mapping.attnQWeight).toBe('model.layers.0.self_attn.q_proj.weight');
      expect(mapping.attnKWeight).toBe('model.layers.0.self_attn.k_proj.weight');
      expect(mapping.attnVWeight).toBe('model.layers.0.self_attn.v_proj.weight');
      expect(mapping.attnOutWeight).toBe('model.layers.0.self_attn.o_proj.weight');
      expect(mapping.ffnNormWeight).toBe('model.layers.0.post_attention_layernorm.weight');
      expect(mapping.ffnGateWeight).toBe('model.layers.0.mlp.gate_proj.weight');
      expect(mapping.ffnUpWeight).toBe('model.layers.0.mlp.up_proj.weight');
      expect(mapping.ffnDownWeight).toBe('model.layers.0.mlp.down_proj.weight');
    });

    it('maps higher layer indices correctly', () => {
      const mapping = getBlockWeightMapping('llama', 15);
      expect(mapping.attnQWeight).toBe('model.layers.15.self_attn.q_proj.weight');
      expect(mapping.ffnGateWeight).toBe('model.layers.15.mlp.gate_proj.weight');
    });

    it('does not include bias fields', () => {
      const mapping = getBlockWeightMapping('llama', 0);
      expect(mapping.attnQBias).toBeUndefined();
      expect(mapping.attnKBias).toBeUndefined();
      expect(mapping.attnVBias).toBeUndefined();
      expect(mapping.attnOutBias).toBeUndefined();
      expect(mapping.attnNormBias).toBeUndefined();
      expect(mapping.ffnNormBias).toBeUndefined();
      expect(mapping.ffnUpBias).toBeUndefined();
      expect(mapping.ffnDownBias).toBeUndefined();
    });
  });

  describe('BERT architecture', () => {
    it('maps layer 0 tensors correctly', () => {
      const mapping = getBlockWeightMapping('bert', 0);
      expect(mapping.attnNormWeight).toBe('encoder.layer.0.attention.output.LayerNorm.weight');
      expect(mapping.attnNormBias).toBe('encoder.layer.0.attention.output.LayerNorm.bias');
      expect(mapping.attnQWeight).toBe('encoder.layer.0.attention.self.query.weight');
      expect(mapping.attnQBias).toBe('encoder.layer.0.attention.self.query.bias');
      expect(mapping.attnKWeight).toBe('encoder.layer.0.attention.self.key.weight');
      expect(mapping.attnKBias).toBe('encoder.layer.0.attention.self.key.bias');
      expect(mapping.attnVWeight).toBe('encoder.layer.0.attention.self.value.weight');
      expect(mapping.attnVBias).toBe('encoder.layer.0.attention.self.value.bias');
      expect(mapping.attnOutWeight).toBe('encoder.layer.0.attention.output.dense.weight');
      expect(mapping.attnOutBias).toBe('encoder.layer.0.attention.output.dense.bias');
      expect(mapping.ffnNormWeight).toBe('encoder.layer.0.output.LayerNorm.weight');
      expect(mapping.ffnNormBias).toBe('encoder.layer.0.output.LayerNorm.bias');
      expect(mapping.ffnUpWeight).toBe('encoder.layer.0.intermediate.dense.weight');
      expect(mapping.ffnUpBias).toBe('encoder.layer.0.intermediate.dense.bias');
      expect(mapping.ffnDownWeight).toBe('encoder.layer.0.output.dense.weight');
      expect(mapping.ffnDownBias).toBe('encoder.layer.0.output.dense.bias');
    });

    it('does not include gate weight (BERT has no SwiGLU)', () => {
      const mapping = getBlockWeightMapping('bert', 0);
      expect(mapping.ffnGateWeight).toBeUndefined();
    });

    it('includes all bias fields', () => {
      const mapping = getBlockWeightMapping('bert', 0);
      expect(mapping.attnQBias).toBeDefined();
      expect(mapping.attnKBias).toBeDefined();
      expect(mapping.attnVBias).toBeDefined();
      expect(mapping.attnOutBias).toBeDefined();
      expect(mapping.attnNormBias).toBeDefined();
      expect(mapping.ffnNormBias).toBeDefined();
      expect(mapping.ffnUpBias).toBeDefined();
      expect(mapping.ffnDownBias).toBeDefined();
    });
  });
});

// ─── TransformerBlock construction ──────────────────────────────────

describe('TransformerBlock', () => {
  beforeEach(() => {
    setupGPUBufferUsage();
  });

  describe('constructor', () => {
    it('creates pipelines for pre-norm (Llama) config', () => {
      const device = createMockDevice();
      const config = createPreNormConfig();
      const block = new TransformerBlock(device, config);

      // Should create pipelines: norm, linear, attnScore, softmax, attnOutput, rope, silu, add, mul
      // Plus a dummy buffer
      const createPipelineFn = (device as unknown as Record<string, ReturnType<typeof vi.fn>>)
        .createComputePipeline;
      expect(createPipelineFn).toHaveBeenCalledTimes(9);

      block.dispose();
    });

    it('creates pipelines for post-norm (BERT) config', () => {
      const device = createMockDevice();
      const config = createPostNormConfig();
      const block = new TransformerBlock(device, config);

      // Should create pipelines: norm, linear, linearBias, attnScore, softmax, attnOutput, gelu, add
      // No rope, no mul (no SwiGLU)
      const createPipelineFn = (device as unknown as Record<string, ReturnType<typeof vi.fn>>)
        .createComputePipeline;
      expect(createPipelineFn).toHaveBeenCalledTimes(8);

      block.dispose();
    });

    it('creates a dummy buffer for RMSNorm beta', () => {
      const device = createMockDevice();
      const config = createPreNormConfig();
      const block = new TransformerBlock(device, config);

      // Check that a buffer was created (dummy buffer for beta)
      const createBufferFn = (device as unknown as Record<string, ReturnType<typeof vi.fn>>)
        .createBuffer;
      const dummyCalls = createBufferFn.mock.calls.filter(
        (c: unknown[]) => (c[0] as { label?: string }).label === 'dummy_beta',
      );
      expect(dummyCalls.length).toBe(1);
      expect((dummyCalls[0] as unknown[])[0]).toEqual(
        expect.objectContaining({ size: 32, usage: 0x0080 }), // 8 * 4 bytes, STORAGE
      );

      block.dispose();
    });
  });

  describe('forward (pre-norm)', () => {
    it('returns an output buffer', () => {
      const device = createMockDevice();
      const config = createPreNormConfig();
      const block = new TransformerBlock(device, config);
      const input = createMockBuffer('input');
      const positions = createMockBuffer('positions');
      const weights = createPreNormWeights();

      const output = block.forward(input, 2, weights, positions);

      expect(output).toBeDefined();
      expect((output as unknown as { label: string }).label).toBe('block_output');
      block.dispose();
    });

    it('creates and destroys temporary buffers', () => {
      const device = createMockDevice();
      const config = createPreNormConfig();
      const block = new TransformerBlock(device, config);
      const input = createMockBuffer('input');
      const positions = createMockBuffer('positions');
      const weights = createPreNormWeights();

      const output = block.forward(input, 2, weights, positions);

      // All temp buffers should be destroyed, but output should not be
      const createBufferFn = (device as unknown as Record<string, ReturnType<typeof vi.fn>>)
        .createBuffer;

      // Count buffers created during forward (excluding the constructor's dummy buffer)
      // Pre-norm temps: normed1, Q, K, V, attnOut, projected, residual1, normed2, gate, up,
      //   gateActivated, gated, down = 13 temps + 1 output + buffers from dispatchAttention (2 internal)
      // Plus temporary uniform buffers from dispatches (destroyed by kernels themselves)
      const allBuffers = createBufferFn.mock.results.map(
        (r: { type: string; value: unknown }) => r.value as { destroy: ReturnType<typeof vi.fn>; label: string },
      );

      // The output buffer should NOT be destroyed
      const outputBuf = allBuffers.find((b: { label: string }) => b.label === 'block_output');
      expect(outputBuf).toBeDefined();
      expect(outputBuf!.destroy).not.toHaveBeenCalled();

      // Temp buffers (normed1, Q, K, V, attnOut, projected, residual1, normed2, gate, up,
      // gateActivated, gated, down) should all be destroyed
      const tempLabels = [
        'normed1', 'Q', 'K', 'V', 'attnOut', 'projected', 'residual1',
        'normed2', 'gate', 'up', 'gateActivated', 'gated', 'down',
      ];
      for (const label of tempLabels) {
        const tempBuf = allBuffers.find((b: { label: string }) => b.label === label);
        expect(tempBuf).toBeDefined();
        expect(tempBuf!.destroy).toHaveBeenCalled();
      }

      block.dispose();
    });

    it('dispatches commands to the GPU queue', () => {
      const device = createMockDevice();
      const config = createPreNormConfig();
      const block = new TransformerBlock(device, config);
      const input = createMockBuffer('input');
      const positions = createMockBuffer('positions');
      const weights = createPreNormWeights();

      block.forward(input, 2, weights, positions);

      // Should have multiple queue.submit calls for all the dispatches
      const submitFn = (device as unknown as { queue: { submit: ReturnType<typeof vi.fn> } }).queue
        .submit;
      expect(submitFn.mock.calls.length).toBeGreaterThan(0);

      block.dispose();
    });
  });

  describe('forward (post-norm)', () => {
    it('returns an output buffer', () => {
      const device = createMockDevice();
      const config = createPostNormConfig();
      const block = new TransformerBlock(device, config);
      const input = createMockBuffer('input');
      const weights = createPostNormWeights();

      const output = block.forward(input, 2, weights);

      expect(output).toBeDefined();
      expect((output as unknown as { label: string }).label).toBe('block_output');
      block.dispose();
    });

    it('creates and destroys temporary buffers', () => {
      const device = createMockDevice();
      const config = createPostNormConfig();
      const block = new TransformerBlock(device, config);
      const input = createMockBuffer('input');
      const weights = createPostNormWeights();

      block.forward(input, 2, weights);

      const createBufferFn = (device as unknown as Record<string, ReturnType<typeof vi.fn>>)
        .createBuffer;
      const allBuffers = createBufferFn.mock.results.map(
        (r: { type: string; value: unknown }) => r.value as { destroy: ReturnType<typeof vi.fn>; label: string },
      );

      // Output buffer should not be destroyed
      const outputBuf = allBuffers.find((b: { label: string }) => b.label === 'block_output');
      expect(outputBuf).toBeDefined();
      expect(outputBuf!.destroy).not.toHaveBeenCalled();

      // Post-norm temps: Q, K, V, attnOut, projected, residual1, normed1, intermediate,
      //   activated, down, residual2 = 11 temps
      const tempLabels = [
        'Q', 'K', 'V', 'attnOut', 'projected', 'residual1', 'normed1',
        'intermediate', 'activated', 'down', 'residual2',
      ];
      for (const label of tempLabels) {
        const tempBuf = allBuffers.find((b: { label: string }) => b.label === label);
        expect(tempBuf).toBeDefined();
        expect(tempBuf!.destroy).toHaveBeenCalled();
      }
    });
  });

  describe('dispose', () => {
    it('destroys the dummy buffer', () => {
      const device = createMockDevice();
      const config = createPreNormConfig();
      const block = new TransformerBlock(device, config);

      block.dispose();

      const createBufferFn = (device as unknown as Record<string, ReturnType<typeof vi.fn>>)
        .createBuffer;
      const dummyBuf = createBufferFn.mock.results.find(
        (r: { type: string; value: unknown }) =>
          (r.value as { label: string }).label === 'dummy_beta',
      );
      expect((dummyBuf!.value as { destroy: ReturnType<typeof vi.fn> }).destroy).toHaveBeenCalled();
    });
  });
});

// ─── CPU reference integration tests ────────────────────────────────

describe('cpuTransformerBlockForward', () => {
  describe('pre-norm (Llama-style)', () => {
    const config = createPreNormConfig();

    it('produces output of correct length', () => {
      const seqLen = 2;
      const input = new Float32Array(seqLen * config.hiddenSize).fill(1.0);
      const weights = createCpuPreNormWeights(config);
      const positions = new Uint32Array([0, 1]);

      const output = cpuTransformerBlockForward(input, seqLen, config, weights, positions);

      expect(output.length).toBe(seqLen * config.hiddenSize);
    });

    it('produces finite values', () => {
      const seqLen = 2;
      const input = new Float32Array(seqLen * config.hiddenSize);
      for (let i = 0; i < input.length; i++) input[i] = (i + 1) * 0.1;
      const weights = createCpuPreNormWeights(config);
      const positions = new Uint32Array([0, 1]);

      const output = cpuTransformerBlockForward(input, seqLen, config, weights, positions);

      for (let i = 0; i < output.length; i++) {
        expect(isFinite(output[i])).toBe(true);
      }
    });

    it('with zero projection weights, output equals input (residual passthrough)', () => {
      const seqLen = 2;
      const input = new Float32Array(seqLen * config.hiddenSize);
      for (let i = 0; i < input.length; i++) input[i] = (i + 1) * 0.5;
      const weights = createCpuPreNormWeights(config, { zeroProjections: true });
      const positions = new Uint32Array([0, 1]);

      const output = cpuTransformerBlockForward(input, seqLen, config, weights, positions);

      for (let i = 0; i < output.length; i++) {
        expect(output[i]).toBeCloseTo(input[i], 4);
      }
    });

    it('produces different output for different inputs', () => {
      const seqLen = 2;
      const input1 = new Float32Array(seqLen * config.hiddenSize).fill(1.0);
      const input2 = new Float32Array(seqLen * config.hiddenSize).fill(2.0);
      const weights = createCpuPreNormWeights(config);
      const positions = new Uint32Array([0, 1]);

      const output1 = cpuTransformerBlockForward(input1, seqLen, config, weights, positions);
      const output2 = cpuTransformerBlockForward(input2, seqLen, config, weights, positions);

      let different = false;
      for (let i = 0; i < output1.length; i++) {
        if (Math.abs(output1[i] - output2[i]) > 1e-6) {
          different = true;
          break;
        }
      }
      expect(different).toBe(true);
    });
  });

  describe('post-norm (BERT-style)', () => {
    const config = createPostNormConfig();

    it('produces output of correct length', () => {
      const seqLen = 2;
      const input = new Float32Array(seqLen * config.hiddenSize).fill(1.0);
      const weights = createCpuPostNormWeights(config);

      const output = cpuTransformerBlockForward(input, seqLen, config, weights);

      expect(output.length).toBe(seqLen * config.hiddenSize);
    });

    it('produces finite values', () => {
      const seqLen = 2;
      const input = new Float32Array(seqLen * config.hiddenSize);
      for (let i = 0; i < input.length; i++) input[i] = (i + 1) * 0.1;
      const weights = createCpuPostNormWeights(config);

      const output = cpuTransformerBlockForward(input, seqLen, config, weights);

      for (let i = 0; i < output.length; i++) {
        expect(isFinite(output[i])).toBe(true);
      }
    });

    it('produces different output for different inputs', () => {
      const seqLen = 2;
      // Use non-constant inputs so LayerNorm doesn't normalize away differences
      const input1 = new Float32Array(seqLen * config.hiddenSize);
      const input2 = new Float32Array(seqLen * config.hiddenSize);
      for (let i = 0; i < input1.length; i++) {
        input1[i] = (i + 1) * 0.1;
        input2[i] = (i + 1) * 0.3 + 0.5;
      }
      const weights = createCpuPostNormWeights(config);

      const output1 = cpuTransformerBlockForward(input1, seqLen, config, weights);
      const output2 = cpuTransformerBlockForward(input2, seqLen, config, weights);

      let different = false;
      for (let i = 0; i < output1.length; i++) {
        if (Math.abs(output1[i] - output2[i]) > 1e-6) {
          different = true;
          break;
        }
      }
      expect(different).toBe(true);
    });

    it('output is normalized (LayerNorm as final step)', () => {
      const seqLen = 1;
      const input = new Float32Array(config.hiddenSize);
      for (let i = 0; i < input.length; i++) input[i] = (i + 1) * 10; // large values
      const weights = createCpuPostNormWeights(config);

      const output = cpuTransformerBlockForward(input, seqLen, config, weights);

      // Output should have reasonable magnitude due to final LayerNorm
      let sumSq = 0;
      for (let i = 0; i < output.length; i++) {
        sumSq += output[i] * output[i];
      }
      const rms = Math.sqrt(sumSq / output.length);
      // With gamma=1 and beta=0, LayerNorm output should have roughly unit variance
      expect(rms).toBeGreaterThan(0.1);
      expect(rms).toBeLessThan(10);
    });
  });
});

// ─── CPU weight helpers ─────────────────────────────────────────────

function createCpuPreNormWeights(
  config: TransformerBlockConfig,
  options?: { zeroProjections?: boolean },
) {
  const { hiddenSize, intermediateSize, numAttentionHeads, numKVHeads, headDim } = config;
  const zero = options?.zeroProjections;

  return {
    attnNormWeight: new Float32Array(hiddenSize).fill(1.0),
    attnQWeight: zero
      ? new Float32Array(numAttentionHeads * headDim * hiddenSize).fill(0)
      : createSmallWeights(numAttentionHeads * headDim, hiddenSize),
    attnKWeight: zero
      ? new Float32Array(numKVHeads * headDim * hiddenSize).fill(0)
      : createSmallWeights(numKVHeads * headDim, hiddenSize),
    attnVWeight: zero
      ? new Float32Array(numKVHeads * headDim * hiddenSize).fill(0)
      : createSmallWeights(numKVHeads * headDim, hiddenSize),
    attnOutWeight: zero
      ? new Float32Array(hiddenSize * numAttentionHeads * headDim).fill(0)
      : createSmallWeights(hiddenSize, numAttentionHeads * headDim),
    ffnNormWeight: new Float32Array(hiddenSize).fill(1.0),
    ffnGateWeight: zero
      ? new Float32Array(intermediateSize * hiddenSize).fill(0)
      : createSmallWeights(intermediateSize, hiddenSize),
    ffnUpWeight: zero
      ? new Float32Array(intermediateSize * hiddenSize).fill(0)
      : createSmallWeights(intermediateSize, hiddenSize),
    ffnDownWeight: zero
      ? new Float32Array(hiddenSize * intermediateSize).fill(0)
      : createSmallWeights(hiddenSize, intermediateSize),
  };
}

function createCpuPostNormWeights(config: TransformerBlockConfig) {
  const { hiddenSize, intermediateSize, numAttentionHeads, numKVHeads, headDim } = config;

  return {
    attnNormWeight: new Float32Array(hiddenSize).fill(1.0),
    attnNormBias: new Float32Array(hiddenSize).fill(0),
    attnQWeight: createSmallWeights(numAttentionHeads * headDim, hiddenSize),
    attnQBias: new Float32Array(numAttentionHeads * headDim).fill(0),
    attnKWeight: createSmallWeights(numKVHeads * headDim, hiddenSize),
    attnKBias: new Float32Array(numKVHeads * headDim).fill(0),
    attnVWeight: createSmallWeights(numKVHeads * headDim, hiddenSize),
    attnVBias: new Float32Array(numKVHeads * headDim).fill(0),
    attnOutWeight: createSmallWeights(hiddenSize, numAttentionHeads * headDim),
    attnOutBias: new Float32Array(hiddenSize).fill(0),
    ffnNormWeight: new Float32Array(hiddenSize).fill(1.0),
    ffnNormBias: new Float32Array(hiddenSize).fill(0),
    ffnUpWeight: createSmallWeights(intermediateSize, hiddenSize),
    ffnUpBias: new Float32Array(intermediateSize).fill(0),
    ffnDownWeight: createSmallWeights(hiddenSize, intermediateSize),
    ffnDownBias: new Float32Array(hiddenSize).fill(0),
  };
}

/** Creates small weight values using a deterministic pattern (Xavier-like initialization) */
function createSmallWeights(rows: number, cols: number): Float32Array {
  const w = new Float32Array(rows * cols);
  const scale = Math.sqrt(2.0 / (rows + cols));
  for (let i = 0; i < w.length; i++) {
    // Simple deterministic pseudo-random pattern
    w[i] = scale * Math.sin(i * 1.5 + 0.7);
  }
  return w;
}
