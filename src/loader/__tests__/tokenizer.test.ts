import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  resolveTokenizerUrl,
  resolveTokenizerConfigUrl,
  bytesToUnicode,
  unicodeToBytes,
  applyBpeMerges,
  wordPieceTokenize,
  bertPreTokenize,
  Tokenizer,
  TOKENIZER_DOWNLOAD_TIER,
} from '../tokenizer.js';
import type { TokenizerJSON, TokenizerConfigJSON } from '../tokenizer.js';

// ---------------------------------------------------------------------------
// Test fixtures: small but realistic tokenizer data
// ---------------------------------------------------------------------------

/**
 * BPE tokenizer fixture (GPT-2/Llama style).
 * Uses byte-level encoding where space (byte 32) maps to 'Ġ'.
 */
const BPE_TOKENIZER_DATA: TokenizerJSON = {
  model: {
    type: 'BPE',
    vocab: {
      // Individual byte-level characters (ASCII bytes map to themselves)
      'Ġ': 3,    // space (byte 32)
      'h': 4,
      'e': 5,
      'l': 6,
      'o': 7,
      'w': 8,
      'r': 9,
      'd': 10,
      't': 11,
      'i': 12,
      's': 13,
      'a': 14,
      // Merged tokens
      'he': 256,
      'lo': 257,
      'llo': 258,
      'Ġw': 259,
      'or': 260,
      'ld': 261,
      'hello': 262,
      'Ġwor': 263,
      'Ġworld': 264,
      'Ġi': 265,
      'Ġis': 266,
      'Ġa': 267,
      'te': 268,
      'st': 269,
      'test': 270,
    },
    merges: [
      'h e',        // rank 0
      'l o',        // rank 1
      'l lo',       // rank 2
      'Ġ w',        // rank 3
      'o r',        // rank 4
      'l d',        // rank 5
      'he llo',     // rank 6
      'Ġw or',      // rank 7
      'Ġwor ld',    // rank 8
      'Ġ i',        // rank 9
      'Ġi s',       // rank 10
      'Ġ a',        // rank 11
      't e',        // rank 12
      's t',        // rank 13
      'te st',      // rank 14
    ],
  },
  pre_tokenizer: { type: 'ByteLevel', add_prefix_space: false },
  decoder: { type: 'ByteLevel' },
  added_tokens: [
    { id: 0, content: '<s>', special: true },
    { id: 1, content: '</s>', special: true },
    { id: 2, content: '<unk>', special: true },
  ],
};

const BPE_TOKENIZER_CONFIG: TokenizerConfigJSON = {
  bos_token: '<s>',
  eos_token: '</s>',
  unk_token: '<unk>',
  model_type: 'llama',
};

/**
 * WordPiece tokenizer fixture (BERT style).
 */
const WORDPIECE_TOKENIZER_DATA: TokenizerJSON = {
  model: {
    type: 'WordPiece',
    vocab: {
      '[PAD]': 0,
      '[UNK]': 1,
      '[CLS]': 2,
      '[SEP]': 3,
      'hello': 4,
      'world': 5,
      'the': 6,
      'a': 7,
      'is': 8,
      'test': 9,
      'un': 10,
      '##known': 11,
      '##ing': 12,
      '.': 13,
      ',': 14,
      'this': 15,
    },
    unk_token: '[UNK]',
    continuing_subword_prefix: '##',
    max_input_chars_per_word: 100,
  },
  pre_tokenizer: { type: 'BertPreTokenizer' },
  added_tokens: [
    { id: 0, content: '[PAD]', special: true },
    { id: 1, content: '[UNK]', special: true },
    { id: 2, content: '[CLS]', special: true },
    { id: 3, content: '[SEP]', special: true },
  ],
  normalizer: { type: 'BertNormalizer', lowercase: true },
};

const WORDPIECE_TOKENIZER_CONFIG: TokenizerConfigJSON = {
  bos_token: '[CLS]',
  eos_token: '[SEP]',
  unk_token: '[UNK]',
  pad_token: '[PAD]',
  model_type: 'bert',
};

// ---------------------------------------------------------------------------
// URL resolution
// ---------------------------------------------------------------------------

describe('resolveTokenizerUrl', () => {
  it('resolves model ID to HuggingFace Hub URL', () => {
    expect(resolveTokenizerUrl('meta-llama/Llama-2-7b-hf')).toBe(
      'https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/tokenizer.json',
    );
  });

  it('resolves model ID with simple org name', () => {
    expect(resolveTokenizerUrl('bert-base-uncased')).toBe(
      'https://huggingface.co/bert-base-uncased/resolve/main/tokenizer.json',
    );
  });

  it('replaces filename in full safetensors URL', () => {
    expect(
      resolveTokenizerUrl(
        'https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/model.safetensors',
      ),
    ).toBe(
      'https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/tokenizer.json',
    );
  });

  it('handles custom domain URLs', () => {
    expect(
      resolveTokenizerUrl('https://models.example.com/path/to/model.safetensors'),
    ).toBe('https://models.example.com/path/to/tokenizer.json');
  });
});

describe('resolveTokenizerConfigUrl', () => {
  it('resolves model ID to HuggingFace Hub URL', () => {
    expect(resolveTokenizerConfigUrl('meta-llama/Llama-2-7b-hf')).toBe(
      'https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/tokenizer_config.json',
    );
  });

  it('replaces filename in full URL', () => {
    expect(
      resolveTokenizerConfigUrl(
        'https://huggingface.co/bert-base-uncased/resolve/main/model.safetensors',
      ),
    ).toBe(
      'https://huggingface.co/bert-base-uncased/resolve/main/tokenizer_config.json',
    );
  });
});

// ---------------------------------------------------------------------------
// Byte-level encoding
// ---------------------------------------------------------------------------

describe('bytesToUnicode', () => {
  it('maps all 256 bytes', () => {
    const mapping = bytesToUnicode();
    expect(mapping.size).toBe(256);
  });

  it('maps printable ASCII bytes to themselves', () => {
    const mapping = bytesToUnicode();
    // 'A' = 65, 'Z' = 90
    expect(mapping.get(65)).toBe('A');
    expect(mapping.get(90)).toBe('Z');
    expect(mapping.get(97)).toBe('a');  // 'a'
    expect(mapping.get(122)).toBe('z'); // 'z'
    expect(mapping.get(48)).toBe('0');  // '0'
    expect(mapping.get(57)).toBe('9');  // '9'
  });

  it('maps space (byte 32) to Ġ (U+0120)', () => {
    const mapping = bytesToUnicode();
    expect(mapping.get(32)).toBe('Ġ');
  });

  it('maps null byte (0) to Ā (U+0100)', () => {
    const mapping = bytesToUnicode();
    expect(mapping.get(0)).toBe('Ā');
  });

  it('maps newline (byte 10) to Ċ (U+010A)', () => {
    const mapping = bytesToUnicode();
    expect(mapping.get(10)).toBe('Ċ');
  });

  it('produces unique characters for all 256 bytes', () => {
    const mapping = bytesToUnicode();
    const chars = new Set(mapping.values());
    expect(chars.size).toBe(256);
  });
});

describe('unicodeToBytes', () => {
  it('reverses bytesToUnicode', () => {
    const forward = bytesToUnicode();
    const reverse = unicodeToBytes();
    expect(reverse.size).toBe(256);

    for (const [byte, char] of forward) {
      expect(reverse.get(char)).toBe(byte);
    }
  });
});

// ---------------------------------------------------------------------------
// BPE algorithm
// ---------------------------------------------------------------------------

describe('applyBpeMerges', () => {
  const mergeRanks = new Map<string, number>([
    ['h e', 0],
    ['l o', 1],
    ['l lo', 2],
    ['he llo', 3],
  ]);

  it('returns single-char words unchanged', () => {
    expect(applyBpeMerges(['h'], mergeRanks)).toEqual(['h']);
  });

  it('returns empty array for empty input', () => {
    expect(applyBpeMerges([], mergeRanks)).toEqual([]);
  });

  it('applies single merge', () => {
    expect(applyBpeMerges(['h', 'e'], mergeRanks)).toEqual(['he']);
  });

  it('applies cascading merges', () => {
    // ['h', 'e', 'l', 'l', 'o']
    // rank 0: h+e → ['he', 'l', 'l', 'o']
    // rank 1: l+o → ['he', 'l', 'lo']
    // rank 2: l+lo → ['he', 'llo']
    // rank 3: he+llo → ['hello']
    expect(applyBpeMerges(['h', 'e', 'l', 'l', 'o'], mergeRanks)).toEqual([
      'hello',
    ]);
  });

  it('leaves unmerged tokens alone', () => {
    expect(applyBpeMerges(['x', 'y', 'z'], mergeRanks)).toEqual([
      'x',
      'y',
      'z',
    ]);
  });

  it('respects merge priority (lower rank applied first)', () => {
    const ranks = new Map<string, number>([
      ['a b', 0],
      ['b c', 1],
    ]);
    // ['a', 'b', 'c'] → rank 0: a+b → ['ab', 'c'] (b+c not applicable anymore)
    expect(applyBpeMerges(['a', 'b', 'c'], ranks)).toEqual(['ab', 'c']);
  });
});

// ---------------------------------------------------------------------------
// WordPiece algorithm
// ---------------------------------------------------------------------------

describe('wordPieceTokenize', () => {
  const vocab = new Map<string, number>([
    ['hello', 4],
    ['world', 5],
    ['un', 10],
    ['##known', 11],
    ['##ing', 12],
    ['test', 9],
    ['[UNK]', 1],
  ]);

  it('tokenizes known whole word', () => {
    expect(wordPieceTokenize('hello', vocab, '[UNK]', '##', 100)).toEqual([
      'hello',
    ]);
  });

  it('splits into subwords with ## prefix', () => {
    // "unknown" → "un" + "##known"
    expect(wordPieceTokenize('unknown', vocab, '[UNK]', '##', 100)).toEqual([
      'un',
      '##known',
    ]);
  });

  it('splits into multiple subwords', () => {
    // "testing" → "test" + "##ing"
    expect(wordPieceTokenize('testing', vocab, '[UNK]', '##', 100)).toEqual([
      'test',
      '##ing',
    ]);
  });

  it('returns [UNK] for completely unknown words', () => {
    expect(wordPieceTokenize('xyz', vocab, '[UNK]', '##', 100)).toEqual([
      '[UNK]',
    ]);
  });

  it('returns [UNK] for words exceeding max chars', () => {
    expect(wordPieceTokenize('hello', vocab, '[UNK]', '##', 3)).toEqual([
      '[UNK]',
    ]);
  });
});

// ---------------------------------------------------------------------------
// BERT pre-tokenization
// ---------------------------------------------------------------------------

describe('bertPreTokenize', () => {
  it('splits on whitespace', () => {
    expect(bertPreTokenize('hello world')).toEqual(['hello', 'world']);
  });

  it('splits punctuation into separate tokens', () => {
    expect(bertPreTokenize('hello, world.')).toEqual([
      'hello',
      ',',
      'world',
      '.',
    ]);
  });

  it('handles multiple spaces', () => {
    expect(bertPreTokenize('hello   world')).toEqual(['hello', 'world']);
  });

  it('handles empty string', () => {
    expect(bertPreTokenize('')).toEqual([]);
  });

  it('handles punctuation-only input', () => {
    expect(bertPreTokenize('.,!')).toEqual(['.', ',', '!']);
  });
});

// ---------------------------------------------------------------------------
// Tokenizer class: BPE
// ---------------------------------------------------------------------------

describe('Tokenizer (BPE)', () => {
  let tokenizer: Tokenizer;

  beforeEach(() => {
    tokenizer = new Tokenizer(BPE_TOKENIZER_DATA, BPE_TOKENIZER_CONFIG);
  });

  it('reports type as BPE', () => {
    expect(tokenizer.tokenizerType).toBe('BPE');
  });

  it('reports vocabulary size', () => {
    // 27 vocab entries + 3 added tokens (all added are new IDs, not in vocab)
    expect(tokenizer.vocabSize).toBe(30);
  });

  it('encodes "hello world" correctly', () => {
    // "hello world" → pre-tokenize → ["hello", " world"]
    // "hello" → bytes → ['h','e','l','l','o'] → BPE → ['hello'] → [262]
    // " world" → bytes → ['Ġ','w','o','r','l','d'] → BPE → ['Ġworld'] → [264]
    expect(tokenizer.encode('hello world')).toEqual([262, 264]);
  });

  it('encodes single word', () => {
    expect(tokenizer.encode('hello')).toEqual([262]);
  });

  it('encodes text with multiple merges', () => {
    // "test" → pre-tokenize → ["test"]
    // "test" → bytes → ['t','e','s','t'] → BPE merges:
    //   rank 12: t+e → ['te','s','t']
    //   rank 13: s+t → ['te','st']
    //   rank 14: te+st → ['test']
    // → [270]
    expect(tokenizer.encode('test')).toEqual([270]);
  });

  it('decodes back to original text', () => {
    // [262, 264] → 'hello' + 'Ġworld' → byte decode → "hello world"
    expect(tokenizer.decode([262, 264])).toBe('hello world');
  });

  it('decodes single token', () => {
    expect(tokenizer.decode([262])).toBe('hello');
  });

  it('decode filters out special tokens', () => {
    // Decode with <s> and </s> around the sequence
    expect(tokenizer.decode([0, 262, 264, 1])).toBe('hello world');
  });

  it('handles empty encode', () => {
    expect(tokenizer.encode('')).toEqual([]);
  });

  it('handles empty decode', () => {
    expect(tokenizer.decode([])).toBe('');
  });

  it('exposes BOS/EOS token strings', () => {
    expect(tokenizer.bosToken).toBe('<s>');
    expect(tokenizer.eosToken).toBe('</s>');
  });

  it('exposes BOS/EOS token IDs', () => {
    expect(tokenizer.bosTokenId).toBe(0);
    expect(tokenizer.eosTokenId).toBe(1);
  });

  it('handles add_prefix_space option', () => {
    const data: TokenizerJSON = {
      ...BPE_TOKENIZER_DATA,
      pre_tokenizer: { type: 'ByteLevel', add_prefix_space: true },
    };
    const tok = new Tokenizer(data, BPE_TOKENIZER_CONFIG);
    // "hello" with prefix space becomes " hello"
    // Pre-tokenize: [" hello"]
    // " hello" → bytes → ['Ġ','h','e','l','l','o'] → merges
    // Ġ doesn't merge with h (no 'Ġ h' merge), so partial merges:
    //   h+e → ['Ġ','he','l','l','o']
    //   l+o → ['Ġ','he','l','lo']
    //   l+lo → ['Ġ','he','llo']
    //   he+llo → ['Ġ','hello']
    // Look up: 'Ġ' → 3, 'hello' → 262
    expect(tok.encode('hello')).toEqual([3, 262]);
  });
});

// ---------------------------------------------------------------------------
// Tokenizer class: WordPiece
// ---------------------------------------------------------------------------

describe('Tokenizer (WordPiece)', () => {
  let tokenizer: Tokenizer;

  beforeEach(() => {
    tokenizer = new Tokenizer(
      WORDPIECE_TOKENIZER_DATA,
      WORDPIECE_TOKENIZER_CONFIG,
    );
  });

  it('reports type as WordPiece', () => {
    expect(tokenizer.tokenizerType).toBe('WordPiece');
  });

  it('encodes "hello world" correctly', () => {
    expect(tokenizer.encode('hello world')).toEqual([4, 5]);
  });

  it('encodes with subword splitting', () => {
    // "testing" → lowercase → "testing" → ["testing"]
    // WordPiece: "test" + "##ing" → [9, 12]
    expect(tokenizer.encode('testing')).toEqual([9, 12]);
  });

  it('encodes with multiple subwords', () => {
    // "unknown" → "un" + "##known" → [10, 11]
    expect(tokenizer.encode('unknown')).toEqual([10, 11]);
  });

  it('handles punctuation', () => {
    // "hello, world." → ["hello", ",", "world", "."]
    // After lowercase: same. IDs: [4, 14, 5, 13]
    expect(tokenizer.encode('hello, world.')).toEqual([4, 14, 5, 13]);
  });

  it('returns UNK for completely unknown words', () => {
    // "xyz" → lowercase → "xyz" → WordPiece: [UNK] → [1]
    expect(tokenizer.encode('xyz')).toEqual([1]);
  });

  it('lowercases input when normalizer says so', () => {
    // "Hello World" → "hello world" → [4, 5]
    expect(tokenizer.encode('Hello World')).toEqual([4, 5]);
  });

  it('decodes back to text with spaces', () => {
    // [4, 5] → "hello" + " " + "world"
    expect(tokenizer.decode([4, 5])).toBe('hello world');
  });

  it('decodes subwords correctly (removes ## prefix)', () => {
    // [9, 12] → "test" + "ing" → "testing"
    expect(tokenizer.decode([9, 12])).toBe('testing');
  });

  it('decode filters out special tokens', () => {
    // [2, 4, 5, 3] → [CLS] filtered, "hello" + " " + "world", [SEP] filtered
    expect(tokenizer.decode([2, 4, 5, 3])).toBe('hello world');
  });

  it('handles empty encode', () => {
    expect(tokenizer.encode('')).toEqual([]);
  });

  it('handles empty decode', () => {
    expect(tokenizer.decode([])).toBe('');
  });

  it('exposes BOS/EOS token strings', () => {
    expect(tokenizer.bosToken).toBe('[CLS]');
    expect(tokenizer.eosToken).toBe('[SEP]');
  });

  it('exposes BOS/EOS token IDs', () => {
    expect(tokenizer.bosTokenId).toBe(2);
    expect(tokenizer.eosTokenId).toBe(3);
  });

  it('does not lowercase when normalizer is absent', () => {
    const data: TokenizerJSON = {
      ...WORDPIECE_TOKENIZER_DATA,
      normalizer: undefined,
    };
    const tok = new Tokenizer(data);
    // "Hello" → no lowercase → "Hello" → not in vocab → [UNK]
    expect(tok.encode('Hello')).toEqual([1]);
  });
});

// ---------------------------------------------------------------------------
// Tokenizer config parsing
// ---------------------------------------------------------------------------

describe('Tokenizer config', () => {
  it('handles token as string', () => {
    const config: TokenizerConfigJSON = { bos_token: '<s>' };
    const tok = new Tokenizer(BPE_TOKENIZER_DATA, config);
    expect(tok.bosToken).toBe('<s>');
  });

  it('handles token as object with content', () => {
    const config: TokenizerConfigJSON = {
      bos_token: { content: '<s>' },
      eos_token: { content: '</s>' },
    };
    const tok = new Tokenizer(BPE_TOKENIZER_DATA, config);
    expect(tok.bosToken).toBe('<s>');
    expect(tok.eosToken).toBe('</s>');
  });

  it('handles null/undefined tokens', () => {
    const config: TokenizerConfigJSON = {
      bos_token: null as unknown as string,
      eos_token: undefined,
    };
    const tok = new Tokenizer(BPE_TOKENIZER_DATA, config);
    expect(tok.bosToken).toBeUndefined();
    expect(tok.eosToken).toBeUndefined();
    expect(tok.bosTokenId).toBeUndefined();
    expect(tok.eosTokenId).toBeUndefined();
  });

  it('defaults to empty config when not provided', () => {
    const tok = new Tokenizer(BPE_TOKENIZER_DATA);
    expect(tok.bosToken).toBeUndefined();
    expect(tok.eosToken).toBeUndefined();
  });
});

// ---------------------------------------------------------------------------
// Tokenizer.fromPretrained (network + cache)
// ---------------------------------------------------------------------------

describe('Tokenizer.fromPretrained', () => {
  let originalFetch: typeof globalThis.fetch;

  beforeEach(() => {
    originalFetch = globalThis.fetch;
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it('fetches tokenizer.json and tokenizer_config.json from network', async () => {
    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.includes('tokenizer_config.json')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve(BPE_TOKENIZER_CONFIG),
        });
      }
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve(BPE_TOKENIZER_DATA),
      });
    });

    const tok = await Tokenizer.fromPretrained('meta-llama/Llama-2-7b-hf');
    expect(tok.tokenizerType).toBe('BPE');
    expect(tok.bosToken).toBe('<s>');

    expect(globalThis.fetch).toHaveBeenCalledWith(
      'https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/tokenizer.json',
    );
    expect(globalThis.fetch).toHaveBeenCalledWith(
      'https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/tokenizer_config.json',
    );
  });

  it('throws on network error for tokenizer.json', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 404,
      statusText: 'Not Found',
    });

    await expect(
      Tokenizer.fromPretrained('nonexistent/model'),
    ).rejects.toThrow('Failed to fetch');
  });

  it('succeeds even when tokenizer_config.json is missing', async () => {
    let callCount = 0;
    globalThis.fetch = vi.fn().mockImplementation(() => {
      callCount++;
      if (callCount === 1) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve(BPE_TOKENIZER_DATA),
        });
      }
      return Promise.resolve({ ok: false, status: 404, statusText: 'Not Found' });
    });

    const tok = await Tokenizer.fromPretrained('some/model');
    expect(tok.tokenizerType).toBe('BPE');
    expect(tok.bosToken).toBeUndefined(); // no config loaded
  });

  it('uses cache when available', async () => {
    const encoder = new TextEncoder();
    const cachedTokenizer = encoder.encode(JSON.stringify(WORDPIECE_TOKENIZER_DATA)).buffer as ArrayBuffer;
    const cachedConfig = encoder.encode(JSON.stringify(WORDPIECE_TOKENIZER_CONFIG)).buffer as ArrayBuffer;

    const mockCache = {
      has: vi.fn().mockResolvedValue(true),
      get: vi.fn().mockImplementation((_url: string, key: string) => {
        if (key === '__tokenizer__') return Promise.resolve(cachedTokenizer);
        if (key === '__tokenizer_config__') return Promise.resolve(cachedConfig);
        return Promise.resolve(null);
      }),
      put: vi.fn().mockResolvedValue(undefined),
      getCachedTensorNames: vi.fn().mockResolvedValue([]),
      clear: vi.fn().mockResolvedValue(undefined),
    };

    globalThis.fetch = vi.fn();

    const tok = await Tokenizer.fromPretrained('bert-base-uncased', mockCache as any);
    expect(tok.tokenizerType).toBe('WordPiece');
    expect(tok.bosToken).toBe('[CLS]');

    // fetch should NOT have been called since cache had data
    expect(globalThis.fetch).not.toHaveBeenCalled();
    expect(mockCache.get).toHaveBeenCalledWith('bert-base-uncased', '__tokenizer__');
    expect(mockCache.get).toHaveBeenCalledWith('bert-base-uncased', '__tokenizer_config__');
  });

  it('fetches from network and caches on cache miss', async () => {
    const mockCache = {
      has: vi.fn().mockResolvedValue(false),
      get: vi.fn().mockResolvedValue(null),
      put: vi.fn().mockResolvedValue(undefined),
      getCachedTensorNames: vi.fn().mockResolvedValue([]),
      clear: vi.fn().mockResolvedValue(undefined),
    };

    globalThis.fetch = vi.fn().mockImplementation((url: string) => {
      if (url.includes('tokenizer_config.json')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve(BPE_TOKENIZER_CONFIG),
        });
      }
      return Promise.resolve({
        ok: true,
        json: () => Promise.resolve(BPE_TOKENIZER_DATA),
      });
    });

    const tok = await Tokenizer.fromPretrained('some/model', mockCache as any);
    expect(tok.tokenizerType).toBe('BPE');

    // Verify cache was populated
    expect(mockCache.put).toHaveBeenCalledWith(
      'some/model',
      '__tokenizer__',
      expect.any(ArrayBuffer),
    );
    expect(mockCache.put).toHaveBeenCalledWith(
      'some/model',
      '__tokenizer_config__',
      expect.any(ArrayBuffer),
    );
  });
});

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

describe('TOKENIZER_DOWNLOAD_TIER', () => {
  it('is tier 0 (same as embeddings and config)', () => {
    expect(TOKENIZER_DOWNLOAD_TIER).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// Roundtrip tests
// ---------------------------------------------------------------------------

describe('BPE encode/decode roundtrip', () => {
  let tokenizer: Tokenizer;

  beforeEach(() => {
    tokenizer = new Tokenizer(BPE_TOKENIZER_DATA, BPE_TOKENIZER_CONFIG);
  });

  it('roundtrips "hello world"', () => {
    const ids = tokenizer.encode('hello world');
    expect(tokenizer.decode(ids)).toBe('hello world');
  });

  it('roundtrips single word', () => {
    const ids = tokenizer.encode('test');
    expect(tokenizer.decode(ids)).toBe('test');
  });
});

describe('WordPiece encode/decode roundtrip', () => {
  let tokenizer: Tokenizer;

  beforeEach(() => {
    tokenizer = new Tokenizer(
      WORDPIECE_TOKENIZER_DATA,
      WORDPIECE_TOKENIZER_CONFIG,
    );
  });

  it('roundtrips "hello world"', () => {
    const ids = tokenizer.encode('hello world');
    expect(tokenizer.decode(ids)).toBe('hello world');
  });

  it('roundtrips subword-tokenized text', () => {
    // "testing" → encode → decode → "testing"
    const ids = tokenizer.encode('testing');
    expect(tokenizer.decode(ids)).toBe('testing');
  });

  it('roundtrips multi-subword text', () => {
    // "unknown" → [10, 11] → decode → "unknown"
    const ids = tokenizer.encode('unknown');
    expect(tokenizer.decode(ids)).toBe('unknown');
  });
});
