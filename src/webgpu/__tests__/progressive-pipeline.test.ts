import { describe, it, expect, vi, beforeEach } from 'vitest';
import {
  ProgressivePipeline,
  cpuProgressivePipelineForward,
} from '../progressive-pipeline.js';
import type { ProgressivePipelineResult } from '../progressive-pipeline.js';
import { cpuEarlyExitForward } from '../early-exit-head.js';
import type { EarlyExitHeadConfig, EarlyExitHeadWeights } from '../early-exit-head.js';
import { cpuTransformerBlockForward } from '../transformer-block.js';
import type { TransformerBlockConfig, TransformerBlockWeights } from '../transformer-block.js';

// ─── Mock helpers ───────────────────────────────────────────────────

function setupGPUBufferUsage() {
  (globalThis as Record<string, unknown>).GPUBufferUsage = {
    STORAGE: 0x0080,
    COPY_DST: 0x0008,
    COPY_SRC: 0x0004,
    UNIFORM: 0x0040,
  };
}

function createMockDevice() {
  const mockShaderModule = {};
  const mockBindGroupLayout = {};
  const mockPipeline = {
    getBindGroupLayout: vi.fn().mockReturnValue(mockBindGroupLayout),
  };
  const mockBindGroup = {};
  const mockComputePass = {
    setPipeline: vi.fn(),
    setBindGroup: vi.fn(),
    dispatchWorkgroups: vi.fn(),
    end: vi.fn(),
  };
  const mockCommandBuffer = {};
  const mockEncoder = {
    beginComputePass: vi.fn().mockReturnValue(mockComputePass),
    finish: vi.fn().mockReturnValue(mockCommandBuffer),
  };

  const mockDevice = {
    createShaderModule: vi.fn().mockReturnValue(mockShaderModule),
    createComputePipeline: vi.fn().mockReturnValue(mockPipeline),
    createBindGroup: vi.fn().mockReturnValue(mockBindGroup),
    createCommandEncoder: vi.fn().mockReturnValue(mockEncoder),
    createBuffer: vi.fn((descriptor: { label?: string; size: number; usage: number }) => ({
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

  return {
    device: mockDevice as unknown as GPUDevice,
    mocks: {
      pipeline: mockPipeline as unknown as GPUComputePipeline,
      encoder: mockEncoder,
      computePass: mockComputePass,
    },
  };
}

function createMockBuffer(label = 'mock'): GPUBuffer {
  return {
    label,
    size: 64,
    usage: 0x0080,
    destroy: vi.fn(),
    mapAsync: vi.fn(),
    getMappedRange: vi.fn(),
    unmap: vi.fn(),
    mapState: 'unmapped',
  } as unknown as GPUBuffer;
}

function createMockTransformerBlock() {
  const forwardFn = vi.fn((): GPUBuffer => createMockBuffer('block_output'));
  return {
    forward: forwardFn,
    dispose: vi.fn(),
  };
}

function createMockEarlyExitHead() {
  const forwardFn = vi.fn((): GPUBuffer => createMockBuffer('exit_output'));
  return {
    forward: forwardFn,
    dispose: vi.fn(),
    attachedAfterBlock: 0,
    outputSize: 100,
  };
}

function createMockBlockWeights(): TransformerBlockWeights {
  return {
    attnNormWeight: createMockBuffer('attnNormWeight'),
    attnQWeight: createMockBuffer('attnQWeight'),
    attnKWeight: createMockBuffer('attnKWeight'),
    attnVWeight: createMockBuffer('attnVWeight'),
    attnOutWeight: createMockBuffer('attnOutWeight'),
    ffnNormWeight: createMockBuffer('ffnNormWeight'),
    ffnUpWeight: createMockBuffer('ffnUpWeight'),
    ffnDownWeight: createMockBuffer('ffnDownWeight'),
  };
}

function createMockEarlyExitWeights(): EarlyExitHeadWeights {
  return {
    normWeight: createMockBuffer('normWeight'),
  };
}

// ─── Tests ──────────────────────────────────────────────────────────

describe('ProgressivePipeline', () => {
  beforeEach(() => {
    setupGPUBufferUsage();
  });

  describe('constructor', () => {
    it('creates pipeline with correct layersTotal', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(12, head as any);
      expect(pipeline.layersTotal).toBe(12);
    });

    it('starts with zero layers ready', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(6, head as any);
      expect(pipeline.layersReady).toBe(0);
    });

    it('throws for negative layersTotal', () => {
      const head = createMockEarlyExitHead();
      expect(() => new ProgressivePipeline(-1, head as any)).toThrow('non-negative');
    });

    it('allows zero layersTotal', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(0, head as any);
      expect(pipeline.layersTotal).toBe(0);
      expect(pipeline.layersReady).toBe(0);
    });
  });

  describe('setBlock / removeBlock / hasBlock', () => {
    it('registers a block and reports it as ready', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(4, head as any);
      const block = createMockTransformerBlock();

      pipeline.setBlock(0, block as any);
      expect(pipeline.hasBlock(0)).toBe(true);
      expect(pipeline.layersReady).toBe(1);
    });

    it('counts contiguous blocks from index 0', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(4, head as any);

      pipeline.setBlock(0, createMockTransformerBlock() as any);
      pipeline.setBlock(1, createMockTransformerBlock() as any);
      // Skip index 2
      pipeline.setBlock(3, createMockTransformerBlock() as any);

      // Only 0 and 1 are contiguous from start
      expect(pipeline.layersReady).toBe(2);
    });

    it('removeBlock clears a block', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(4, head as any);

      pipeline.setBlock(0, createMockTransformerBlock() as any);
      pipeline.setBlock(1, createMockTransformerBlock() as any);
      expect(pipeline.layersReady).toBe(2);

      pipeline.removeBlock(0);
      expect(pipeline.hasBlock(0)).toBe(false);
      expect(pipeline.layersReady).toBe(0); // block 1 exists but not contiguous from 0
    });

    it('setBlock throws for out-of-range index', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(3, head as any);

      expect(() => pipeline.setBlock(-1, createMockTransformerBlock() as any)).toThrow('out of range');
      expect(() => pipeline.setBlock(3, createMockTransformerBlock() as any)).toThrow('out of range');
    });

    it('hasBlock returns false for out-of-range index', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(3, head as any);

      expect(pipeline.hasBlock(-1)).toBe(false);
      expect(pipeline.hasBlock(3)).toBe(false);
    });
  });

  describe('forward - zero blocks ready', () => {
    it('applies early-exit head directly to embeddings', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(4, head as any);

      const embeddings = createMockBuffer('embeddings');
      const earlyExitWeights = createMockEarlyExitWeights();

      const result = pipeline.forward(embeddings, 2, [null, null, null, null], earlyExitWeights);

      expect(head.forward).toHaveBeenCalledWith(embeddings, 2, earlyExitWeights);
      expect(result.layersUsed).toBe(0);
      expect(result.layersTotal).toBe(4);
      expect(result.confidence).toBe(0);
      expect(result.output).toBeDefined();
    });

    it('does not destroy embeddings buffer', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(4, head as any);

      const embeddings = createMockBuffer('embeddings');
      const earlyExitWeights = createMockEarlyExitWeights();

      pipeline.forward(embeddings, 2, [null, null, null, null], earlyExitWeights);

      expect(embeddings.destroy).not.toHaveBeenCalled();
    });
  });

  describe('forward - single block', () => {
    it('executes one block then early-exit head', () => {
      const head = createMockEarlyExitHead();
      const block0 = createMockTransformerBlock();
      const pipeline = new ProgressivePipeline(4, head as any);
      pipeline.setBlock(0, block0 as any);

      const embeddings = createMockBuffer('embeddings');
      const blockWeights = createMockBlockWeights();
      const earlyExitWeights = createMockEarlyExitWeights();
      const positions = createMockBuffer('positions');

      const result = pipeline.forward(
        embeddings, 3,
        [blockWeights, null, null, null],
        earlyExitWeights,
        positions,
      );

      // Block 0 called with embeddings
      expect(block0.forward).toHaveBeenCalledWith(embeddings, 3, blockWeights, positions);

      // Early-exit head called with block output
      const blockOutput = block0.forward.mock.results[0].value;
      expect(head.forward).toHaveBeenCalledWith(blockOutput, 3, earlyExitWeights);

      // Block output destroyed after early-exit head
      expect(blockOutput.destroy).toHaveBeenCalled();

      expect(result.layersUsed).toBe(1);
      expect(result.layersTotal).toBe(4);
      expect(result.confidence).toBe(0.25);
    });
  });

  describe('forward - multiple blocks', () => {
    it('chains blocks in order', () => {
      const head = createMockEarlyExitHead();
      const block0 = createMockTransformerBlock();
      const block1 = createMockTransformerBlock();
      const block2 = createMockTransformerBlock();
      const pipeline = new ProgressivePipeline(4, head as any);
      pipeline.setBlock(0, block0 as any);
      pipeline.setBlock(1, block1 as any);
      pipeline.setBlock(2, block2 as any);

      const embeddings = createMockBuffer('embeddings');
      const w0 = createMockBlockWeights();
      const w1 = createMockBlockWeights();
      const w2 = createMockBlockWeights();
      const earlyExitWeights = createMockEarlyExitWeights();

      const result = pipeline.forward(
        embeddings, 2,
        [w0, w1, w2, null],
        earlyExitWeights,
      );

      // Block 0 gets embeddings
      expect(block0.forward).toHaveBeenCalledWith(embeddings, 2, w0, undefined);

      // Block 1 gets block 0's output
      const out0 = block0.forward.mock.results[0].value;
      expect(block1.forward).toHaveBeenCalledWith(out0, 2, w1, undefined);

      // Block 2 gets block 1's output
      const out1 = block1.forward.mock.results[0].value;
      expect(block2.forward).toHaveBeenCalledWith(out1, 2, w2, undefined);

      // Early-exit head gets block 2's output
      const out2 = block2.forward.mock.results[0].value;
      expect(head.forward).toHaveBeenCalledWith(out2, 2, earlyExitWeights);

      expect(result.layersUsed).toBe(3);
      expect(result.confidence).toBe(0.75);
    });

    it('stops at first missing block', () => {
      const head = createMockEarlyExitHead();
      const block0 = createMockTransformerBlock();
      const block2 = createMockTransformerBlock();
      const pipeline = new ProgressivePipeline(4, head as any);
      pipeline.setBlock(0, block0 as any);
      // Skip block 1
      pipeline.setBlock(2, block2 as any);

      const embeddings = createMockBuffer('embeddings');
      const w0 = createMockBlockWeights();
      const w2 = createMockBlockWeights();
      const earlyExitWeights = createMockEarlyExitWeights();

      const result = pipeline.forward(
        embeddings, 2,
        [w0, null, w2, null],
        earlyExitWeights,
      );

      expect(block0.forward).toHaveBeenCalled();
      expect(block2.forward).not.toHaveBeenCalled();
      expect(result.layersUsed).toBe(1);
    });

    it('stops when blockWeights entry is null even if block exists', () => {
      const head = createMockEarlyExitHead();
      const block0 = createMockTransformerBlock();
      const block1 = createMockTransformerBlock();
      const pipeline = new ProgressivePipeline(4, head as any);
      pipeline.setBlock(0, block0 as any);
      pipeline.setBlock(1, block1 as any);

      const embeddings = createMockBuffer('embeddings');
      const w0 = createMockBlockWeights();
      const earlyExitWeights = createMockEarlyExitWeights();

      const result = pipeline.forward(
        embeddings, 2,
        [w0, null, null, null],
        earlyExitWeights,
      );

      expect(block0.forward).toHaveBeenCalled();
      expect(block1.forward).not.toHaveBeenCalled();
      expect(result.layersUsed).toBe(1);
    });
  });

  describe('forward - intermediate buffer cleanup', () => {
    it('destroys intermediate buffers between blocks', () => {
      const head = createMockEarlyExitHead();
      const block0 = createMockTransformerBlock();
      const block1 = createMockTransformerBlock();
      const block2 = createMockTransformerBlock();
      const pipeline = new ProgressivePipeline(3, head as any);
      pipeline.setBlock(0, block0 as any);
      pipeline.setBlock(1, block1 as any);
      pipeline.setBlock(2, block2 as any);

      const embeddings = createMockBuffer('embeddings');
      const earlyExitWeights = createMockEarlyExitWeights();

      pipeline.forward(
        embeddings, 1,
        [createMockBlockWeights(), createMockBlockWeights(), createMockBlockWeights()],
        earlyExitWeights,
      );

      // Intermediate outputs from block 0 and block 1 should be destroyed
      const out0 = block0.forward.mock.results[0].value;
      const out1 = block1.forward.mock.results[0].value;
      const out2 = block2.forward.mock.results[0].value;

      expect(out0.destroy).toHaveBeenCalled();
      expect(out1.destroy).toHaveBeenCalled();
      // Last block output also destroyed (early-exit head creates its own)
      expect(out2.destroy).toHaveBeenCalled();
      // Embeddings input never destroyed
      expect(embeddings.destroy).not.toHaveBeenCalled();
    });
  });

  describe('forward - incremental layer addition', () => {
    it('output changes as blocks are added', () => {
      // Track which early-exit output is returned per call
      let callCount = 0;
      const head = {
        forward: vi.fn(() => {
          callCount++;
          return createMockBuffer(`exit_output_${callCount}`);
        }),
        dispose: vi.fn(),
        attachedAfterBlock: 0,
        outputSize: 100,
      };

      const pipeline = new ProgressivePipeline(3, head as any);
      const embeddings = createMockBuffer('embeddings');
      const earlyExitWeights = createMockEarlyExitWeights();

      // Call 1: zero blocks → head sees embeddings
      const result1 = pipeline.forward(embeddings, 2, [null, null, null], earlyExitWeights);
      expect(result1.layersUsed).toBe(0);
      expect(head.forward).toHaveBeenLastCalledWith(embeddings, 2, earlyExitWeights);

      // Add block 0
      const block0 = createMockTransformerBlock();
      pipeline.setBlock(0, block0 as any);
      const w0 = createMockBlockWeights();

      // Call 2: one block → head sees block 0 output
      const result2 = pipeline.forward(embeddings, 2, [w0, null, null], earlyExitWeights);
      expect(result2.layersUsed).toBe(1);
      const block0Out = block0.forward.mock.results[0].value;
      expect(head.forward).toHaveBeenLastCalledWith(block0Out, 2, earlyExitWeights);

      // Add block 1
      const block1 = createMockTransformerBlock();
      pipeline.setBlock(1, block1 as any);
      const w1 = createMockBlockWeights();

      // Call 3: two blocks → head sees block 1 output
      const result3 = pipeline.forward(embeddings, 2, [w0, w1, null], earlyExitWeights);
      expect(result3.layersUsed).toBe(2);
      const block1Out = block1.forward.mock.results[0].value;
      expect(head.forward).toHaveBeenLastCalledWith(block1Out, 2, earlyExitWeights);

      // Each call returns a different output buffer
      expect(result1.output.label).toBe('exit_output_1');
      expect(result2.output.label).toBe('exit_output_2');
      expect(result3.output.label).toBe('exit_output_3');

      // Confidence increases
      expect(result1.confidence).toBeCloseTo(0);
      expect(result2.confidence).toBeCloseTo(1 / 3);
      expect(result3.confidence).toBeCloseTo(2 / 3);
    });
  });

  describe('forward - zero layersTotal model', () => {
    it('works with zero total layers (embedding-only model)', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(0, head as any);

      const embeddings = createMockBuffer('embeddings');
      const earlyExitWeights = createMockEarlyExitWeights();

      const result = pipeline.forward(embeddings, 2, [], earlyExitWeights);

      expect(head.forward).toHaveBeenCalledWith(embeddings, 2, earlyExitWeights);
      expect(result.layersUsed).toBe(0);
      expect(result.layersTotal).toBe(0);
      expect(result.confidence).toBe(0);
    });
  });

  describe('dispose', () => {
    it('clears all block references', () => {
      const head = createMockEarlyExitHead();
      const pipeline = new ProgressivePipeline(3, head as any);
      pipeline.setBlock(0, createMockTransformerBlock() as any);
      pipeline.setBlock(1, createMockTransformerBlock() as any);

      expect(pipeline.layersReady).toBe(2);
      pipeline.dispose();
      expect(pipeline.layersReady).toBe(0);
      expect(pipeline.hasBlock(0)).toBe(false);
      expect(pipeline.hasBlock(1)).toBe(false);
    });
  });
});

// ─── CPU reference tests ────────────────────────────────────────────

describe('cpuProgressivePipelineForward', () => {
  const hiddenSize = 4;
  const intermediateSize = 8;
  const numHeads = 2;
  const numKVHeads = 2;
  const headDim = 2;

  function makeBlockConfig(): TransformerBlockConfig {
    return {
      hiddenSize,
      intermediateSize,
      numAttentionHeads: numHeads,
      numKVHeads,
      headDim,
      normType: 'rmsnorm',
      normEpsilon: 1e-5,
      activation: 'swiglu',
      archStyle: 'pre-norm',
      causal: true,
      useF16: false,
    };
  }

  function makeBlockWeights() {
    return {
      attnNormWeight: new Float32Array(hiddenSize).fill(1),
      attnQWeight: Float32Array.from({ length: numHeads * headDim * hiddenSize }, (_, i) => (i % 3) * 0.01),
      attnKWeight: Float32Array.from({ length: numKVHeads * headDim * hiddenSize }, (_, i) => (i % 5) * 0.01),
      attnVWeight: Float32Array.from({ length: numKVHeads * headDim * hiddenSize }, (_, i) => (i % 7) * 0.01),
      attnOutWeight: Float32Array.from({ length: hiddenSize * numHeads * headDim }, (_, i) => (i % 4) * 0.01),
      ffnNormWeight: new Float32Array(hiddenSize).fill(1),
      ffnGateWeight: Float32Array.from({ length: intermediateSize * hiddenSize }, (_, i) => (i % 6) * 0.01),
      ffnUpWeight: Float32Array.from({ length: intermediateSize * hiddenSize }, (_, i) => (i % 3) * 0.01),
      ffnDownWeight: Float32Array.from({ length: hiddenSize * intermediateSize }, (_, i) => (i % 5) * 0.01),
    };
  }

  function makeEarlyExitConfig(): EarlyExitHeadConfig {
    return {
      hiddenSize,
      task: 'embedding',
      normType: 'rmsnorm',
      normEpsilon: 1e-5,
      useF16: false,
      pooling: 'mean',
    };
  }

  function makeEarlyExitWeights() {
    return {
      normWeight: new Float32Array(hiddenSize).fill(1),
    };
  }

  it('with zero blocks, matches cpuEarlyExitForward on raw embeddings', () => {
    const seqLen = 2;
    const embeddings = Float32Array.from({ length: seqLen * hiddenSize }, (_, i) => 0.1 * (i + 1));
    const exitConfig = makeEarlyExitConfig();
    const exitWeights = makeEarlyExitWeights();

    const { output, layersUsed } = cpuProgressivePipelineForward(
      embeddings, seqLen, [], [], exitConfig, exitWeights,
    );

    const expected = cpuEarlyExitForward(embeddings, seqLen, exitConfig, exitWeights);

    expect(layersUsed).toBe(0);
    expect(output.length).toBe(expected.length);
    for (let i = 0; i < output.length; i++) {
      expect(output[i]).toBeCloseTo(expected[i], 4);
    }
  });

  it('with one block, matches chained cpuTransformerBlockForward + cpuEarlyExitForward', () => {
    const seqLen = 1;
    const embeddings = Float32Array.from({ length: seqLen * hiddenSize }, (_, i) => 0.5 * (i + 1));
    const blockConfig = makeBlockConfig();
    const blockW = makeBlockWeights();
    const exitConfig = makeEarlyExitConfig();
    const exitWeights = makeEarlyExitWeights();
    const positions = new Uint32Array([0]);

    const { output, layersUsed } = cpuProgressivePipelineForward(
      embeddings, seqLen, [blockConfig], [blockW], exitConfig, exitWeights, positions,
    );

    // Manually chain the two CPU references
    const blockOut = cpuTransformerBlockForward(embeddings, seqLen, blockConfig, blockW, positions);
    const expected = cpuEarlyExitForward(blockOut, seqLen, exitConfig, exitWeights);

    expect(layersUsed).toBe(1);
    expect(output.length).toBe(expected.length);
    for (let i = 0; i < output.length; i++) {
      expect(output[i]).toBeCloseTo(expected[i], 4);
    }
  });

  it('with two blocks, chains outputs correctly', () => {
    const seqLen = 1;
    const embeddings = Float32Array.from({ length: seqLen * hiddenSize }, (_, i) => 0.3 * (i + 1));
    const blockConfig = makeBlockConfig();
    const blockW0 = makeBlockWeights();
    const blockW1 = makeBlockWeights();
    const exitConfig = makeEarlyExitConfig();
    const exitWeights = makeEarlyExitWeights();

    const { output, layersUsed } = cpuProgressivePipelineForward(
      embeddings, seqLen, [blockConfig, blockConfig], [blockW0, blockW1], exitConfig, exitWeights,
    );

    // Manually chain
    const out0 = cpuTransformerBlockForward(embeddings, seqLen, blockConfig, blockW0);
    const out1 = cpuTransformerBlockForward(out0, seqLen, blockConfig, blockW1);
    const expected = cpuEarlyExitForward(out1, seqLen, exitConfig, exitWeights);

    expect(layersUsed).toBe(2);
    expect(output.length).toBe(expected.length);
    for (let i = 0; i < output.length; i++) {
      expect(output[i]).toBeCloseTo(expected[i], 4);
    }
  });

  it('output differs between zero blocks and one block', () => {
    const seqLen = 1;
    const embeddings = Float32Array.from({ length: seqLen * hiddenSize }, (_, i) => 0.5 * (i + 1));
    const blockConfig = makeBlockConfig();
    const blockW = makeBlockWeights();
    const exitConfig = makeEarlyExitConfig();
    const exitWeights = makeEarlyExitWeights();

    const { output: out0 } = cpuProgressivePipelineForward(
      embeddings, seqLen, [], [], exitConfig, exitWeights,
    );
    const { output: out1 } = cpuProgressivePipelineForward(
      embeddings, seqLen, [blockConfig], [blockW], exitConfig, exitWeights,
    );

    // Outputs should differ since the transformer block transforms the embeddings
    let allSame = true;
    for (let i = 0; i < out0.length; i++) {
      if (Math.abs(out0[i] - out1[i]) > 1e-4) {
        allSame = false;
        break;
      }
    }
    expect(allSame).toBe(false);
  });

  it('output differs between one block and two blocks', () => {
    const seqLen = 1;
    const embeddings = Float32Array.from({ length: seqLen * hiddenSize }, (_, i) => 0.5 * (i + 1));
    const blockConfig = makeBlockConfig();
    const blockW0 = makeBlockWeights();
    const blockW1 = makeBlockWeights();
    const exitConfig = makeEarlyExitConfig();
    const exitWeights = makeEarlyExitWeights();

    const { output: out1 } = cpuProgressivePipelineForward(
      embeddings, seqLen, [blockConfig], [blockW0], exitConfig, exitWeights,
    );
    const { output: out2 } = cpuProgressivePipelineForward(
      embeddings, seqLen, [blockConfig, blockConfig], [blockW0, blockW1], exitConfig, exitWeights,
    );

    let allSame = true;
    for (let i = 0; i < out1.length; i++) {
      if (Math.abs(out1[i] - out2[i]) > 1e-4) {
        allSame = false;
        break;
      }
    }
    expect(allSame).toBe(false);
  });
});
