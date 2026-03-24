import { describe, it, expect, vi, beforeEach } from 'vitest';

// Mock engine
const mockCreate = vi.fn();
const mockUnload = vi.fn();

function createMockEngine(chunks: { content?: string }[]) {
  return {
    chat: {
      completions: {
        create: mockCreate,
      },
    },
    unload: mockUnload,
  };
}

// Mock @mlc-ai/web-llm
const mockCreateMLCEngine = vi.fn();

vi.mock('@mlc-ai/web-llm', () => ({
  CreateMLCEngine: (...args: unknown[]) => mockCreateMLCEngine(...args),
}));

import { WebLLMAdapter } from '../webllm-adapter.js';

describe('WebLLMAdapter', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockCreate.mockReset();
    mockUnload.mockReset();
    mockCreateMLCEngine.mockReset();
  });

  describe('constructor', () => {
    it('stores model ID', () => {
      const adapter = new WebLLMAdapter('Llama-3-8B-q4f16_1');
      expect(adapter.model).toBe('Llama-3-8B-q4f16_1');
    });

    it('is not ready before load', () => {
      const adapter = new WebLLMAdapter('model');
      expect(adapter.ready).toBe(false);
    });
  });

  describe('load', () => {
    it('calls CreateMLCEngine with model ID', async () => {
      const engine = createMockEngine([]);
      mockCreateMLCEngine.mockResolvedValue(engine);

      const adapter = new WebLLMAdapter('Llama-3-8B-q4f16_1');
      await adapter.load();

      expect(mockCreateMLCEngine).toHaveBeenCalledWith('Llama-3-8B-q4f16_1', {
        initProgressCallback: undefined,
      });
      expect(adapter.ready).toBe(true);
    });

    it('passes onProgress callback to CreateMLCEngine', async () => {
      const engine = createMockEngine([]);
      mockCreateMLCEngine.mockResolvedValue(engine);

      const onProgress = vi.fn();
      const adapter = new WebLLMAdapter('model', { onProgress });
      await adapter.load();

      expect(mockCreateMLCEngine).toHaveBeenCalledWith('model', {
        initProgressCallback: onProgress,
      });
    });
  });

  describe('generate', () => {
    it('streams tokens and returns full text', async () => {
      const chunks = [
        { choices: [{ delta: { content: 'Hello' } }] },
        { choices: [{ delta: { content: ' world' } }] },
        { choices: [{ delta: { content: '!' } }] },
      ];

      // Create async iterable from chunks
      async function* streamChunks() {
        for (const chunk of chunks) {
          yield chunk;
        }
      }

      const engine = createMockEngine([]);
      mockCreate.mockResolvedValue(streamChunks());
      mockCreateMLCEngine.mockResolvedValue(engine);

      const adapter = new WebLLMAdapter('model');
      await adapter.load();

      const tokens: string[] = [];
      const result = await adapter.generate('Say hello', {
        onToken: (t) => tokens.push(t),
      });

      expect(result).toBe('Hello world!');
      expect(tokens).toEqual(['Hello', ' world', '!']);
    });

    it('passes maxTokens to chat.completions.create', async () => {
      async function* empty() {
        // no chunks
      }

      const engine = createMockEngine([]);
      mockCreate.mockResolvedValue(empty());
      mockCreateMLCEngine.mockResolvedValue(engine);

      const adapter = new WebLLMAdapter('model');
      await adapter.load();

      await adapter.generate('test', { maxTokens: 100 });

      expect(mockCreate).toHaveBeenCalledWith({
        messages: [{ role: 'user', content: 'test' }],
        max_tokens: 100,
        stream: true,
      });
    });

    it('works without onToken callback', async () => {
      const chunks = [
        { choices: [{ delta: { content: 'Hi' } }] },
      ];

      async function* streamChunks() {
        for (const chunk of chunks) {
          yield chunk;
        }
      }

      const engine = createMockEngine([]);
      mockCreate.mockResolvedValue(streamChunks());
      mockCreateMLCEngine.mockResolvedValue(engine);

      const adapter = new WebLLMAdapter('model');
      await adapter.load();

      const result = await adapter.generate('test');
      expect(result).toBe('Hi');
    });

    it('handles chunks with empty/undefined content', async () => {
      const chunks = [
        { choices: [{ delta: { content: 'A' } }] },
        { choices: [{ delta: {} }] },
        { choices: [{ delta: { content: undefined } }] },
        { choices: [{ delta: { content: 'B' } }] },
      ];

      async function* streamChunks() {
        for (const chunk of chunks) {
          yield chunk;
        }
      }

      const engine = createMockEngine([]);
      mockCreate.mockResolvedValue(streamChunks());
      mockCreateMLCEngine.mockResolvedValue(engine);

      const adapter = new WebLLMAdapter('model');
      await adapter.load();

      const tokens: string[] = [];
      const result = await adapter.generate('test', {
        onToken: (t) => tokens.push(t),
      });

      expect(result).toBe('AB');
      expect(tokens).toEqual(['A', 'B']);
    });

    it('throws if not loaded', async () => {
      const adapter = new WebLLMAdapter('model');
      await expect(adapter.generate('test')).rejects.toThrow('not loaded');
    });
  });

  describe('embed', () => {
    it('throws not supported (inherited from BackendAdapter)', async () => {
      const engine = createMockEngine([]);
      mockCreateMLCEngine.mockResolvedValue(engine);

      const adapter = new WebLLMAdapter('model');
      await adapter.load();
      await expect(adapter.embed('test')).rejects.toThrow('not supported');
    });
  });

  describe('classify', () => {
    it('throws not supported (inherited from BackendAdapter)', async () => {
      const engine = createMockEngine([]);
      mockCreateMLCEngine.mockResolvedValue(engine);

      const adapter = new WebLLMAdapter('model');
      await adapter.load();
      await expect(adapter.classify('test')).rejects.toThrow('not supported');
    });
  });

  describe('dispose', () => {
    it('calls engine.unload() and resets ready state', async () => {
      const engine = createMockEngine([]);
      mockUnload.mockResolvedValue(undefined);
      mockCreateMLCEngine.mockResolvedValue(engine);

      const adapter = new WebLLMAdapter('model');
      await adapter.load();
      expect(adapter.ready).toBe(true);

      await adapter.dispose();
      expect(mockUnload).toHaveBeenCalled();
      expect(adapter.ready).toBe(false);
    });

    it('is safe to call when not loaded', async () => {
      const adapter = new WebLLMAdapter('model');
      await expect(adapter.dispose()).resolves.not.toThrow();
    });
  });
});
