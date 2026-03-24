/**
 * Tokenizer integration — loads tokenizer files from HuggingFace Hub,
 * supports BPE (GPT/Llama-family) and WordPiece (BERT-family) tokenization.
 * Caches tokenizer files via the existing TensorCacheManager.
 */

import type { TensorCacheManager } from './cache-manager.js';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/** Structure of tokenizer.json from HuggingFace Hub */
export interface TokenizerJSON {
  version?: string;
  model: {
    type: string;
    vocab: Record<string, number>;
    merges?: string[];
    unk_token?: string;
    continuing_subword_prefix?: string;
    max_input_chars_per_word?: number;
    byte_fallback?: boolean;
  };
  added_tokens?: Array<{
    id: number;
    content: string;
    special: boolean;
  }>;
  pre_tokenizer?: {
    type: string;
    add_prefix_space?: boolean;
    [key: string]: unknown;
  };
  decoder?: {
    type: string;
    [key: string]: unknown;
  };
  normalizer?: {
    type: string;
    lowercase?: boolean;
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

/** Structure of tokenizer_config.json from HuggingFace Hub */
export interface TokenizerConfigJSON {
  bos_token?: string | { content: string };
  eos_token?: string | { content: string };
  unk_token?: string | { content: string };
  pad_token?: string | { content: string } | null;
  model_type?: string;
  [key: string]: unknown;
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const TOKENIZER_CACHE_KEY = '__tokenizer__';
const TOKENIZER_CONFIG_CACHE_KEY = '__tokenizer_config__';

/**
 * Download priority tier for tokenizer files.
 * Tier 0 = before weights (same as embeddings and config).
 */
export const TOKENIZER_DOWNLOAD_TIER = 0;

// ---------------------------------------------------------------------------
// URL resolution
// ---------------------------------------------------------------------------

/**
 * Resolves the tokenizer.json URL from a model identifier or file URL.
 *
 * Accepts:
 * - Model ID: "meta-llama/Llama-2-7b-hf" → HuggingFace Hub URL
 * - Full URL: "https://example.com/.../model.safetensors" → replaces filename
 */
export function resolveTokenizerUrl(modelUrl: string): string {
  if (!modelUrl.includes('://')) {
    return `https://huggingface.co/${modelUrl}/resolve/main/tokenizer.json`;
  }
  const url = new URL(modelUrl);
  const pathParts = url.pathname.split('/');
  pathParts[pathParts.length - 1] = 'tokenizer.json';
  url.pathname = pathParts.join('/');
  return url.toString();
}

/**
 * Resolves the tokenizer_config.json URL from a model identifier or file URL.
 */
export function resolveTokenizerConfigUrl(modelUrl: string): string {
  if (!modelUrl.includes('://')) {
    return `https://huggingface.co/${modelUrl}/resolve/main/tokenizer_config.json`;
  }
  const url = new URL(modelUrl);
  const pathParts = url.pathname.split('/');
  pathParts[pathParts.length - 1] = 'tokenizer_config.json';
  url.pathname = pathParts.join('/');
  return url.toString();
}

// ---------------------------------------------------------------------------
// Byte-level BPE helpers (GPT-2 byte-to-unicode mapping)
// ---------------------------------------------------------------------------

/**
 * Creates the GPT-2 byte-to-unicode character mapping.
 * Maps each byte (0-255) to a printable unicode character so that BPE
 * operates on a clean character set with no control characters.
 */
export function bytesToUnicode(): Map<number, string> {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);   // ! to ~
  for (let i = 161; i <= 172; i++) bs.push(i);  // ¡ to ¬
  for (let i = 174; i <= 255; i++) bs.push(i);  // ® to ÿ

  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }

  const result = new Map<number, string>();
  for (let i = 0; i < bs.length; i++) {
    result.set(bs[i], String.fromCharCode(cs[i]));
  }
  return result;
}

/**
 * Creates the reverse mapping: unicode character → byte value.
 */
export function unicodeToBytes(): Map<string, number> {
  const forward = bytesToUnicode();
  const result = new Map<string, number>();
  for (const [byte, char] of forward) {
    result.set(char, byte);
  }
  return result;
}

// ---------------------------------------------------------------------------
// BPE algorithm
// ---------------------------------------------------------------------------

/**
 * Applies BPE merges to a token (sequence of characters/subwords).
 * Returns the final list of BPE tokens after all applicable merges.
 */
export function applyBpeMerges(
  word: string[],
  mergeRanks: Map<string, number>,
): string[] {
  if (word.length <= 1) return word;

  let current = [...word];

  while (current.length > 1) {
    // Find the pair with the lowest merge rank
    let bestPair: [string, string] | null = null;
    let bestRank = Infinity;

    for (let i = 0; i < current.length - 1; i++) {
      const pair = `${current[i]} ${current[i + 1]}`;
      const rank = mergeRanks.get(pair);
      if (rank !== undefined && rank < bestRank) {
        bestRank = rank;
        bestPair = [current[i], current[i + 1]];
      }
    }

    if (bestPair === null) break;

    // Apply the merge
    const newWord: string[] = [];
    let i = 0;
    while (i < current.length) {
      if (
        i < current.length - 1 &&
        current[i] === bestPair[0] &&
        current[i + 1] === bestPair[1]
      ) {
        newWord.push(bestPair[0] + bestPair[1]);
        i += 2;
      } else {
        newWord.push(current[i]);
        i++;
      }
    }
    current = newWord;
  }

  return current;
}

// ---------------------------------------------------------------------------
// WordPiece algorithm
// ---------------------------------------------------------------------------

/**
 * Tokenizes a word using the WordPiece algorithm.
 * Returns an array of subword tokens, or [unkToken] if the word cannot
 * be fully tokenized.
 */
export function wordPieceTokenize(
  word: string,
  vocab: Map<string, number>,
  unkToken: string,
  prefix: string,
  maxChars: number,
): string[] {
  if (word.length > maxChars) return [unkToken];

  const tokens: string[] = [];
  let start = 0;

  while (start < word.length) {
    let end = word.length;
    let found: string | null = null;

    while (start < end) {
      const substr = (start > 0 ? prefix : '') + word.slice(start, end);
      if (vocab.has(substr)) {
        found = substr;
        break;
      }
      end--;
    }

    if (found === null) return [unkToken];
    tokens.push(found);
    start = end;
  }

  return tokens;
}

// ---------------------------------------------------------------------------
// Pre-tokenization
// ---------------------------------------------------------------------------

/**
 * GPT-2 style pre-tokenization regex.
 * Splits text into words, contractions, numbers, and whitespace-prefixed tokens.
 */
const GPT2_PRE_TOKENIZE_RE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+/gu;

/**
 * BERT-style pre-tokenization: splits on whitespace and punctuation.
 */
export function bertPreTokenize(text: string): string[] {
  const words = text.trim().split(/\s+/);
  const tokens: string[] = [];

  for (const word of words) {
    if (!word) continue;
    let current = '';
    for (const char of word) {
      if (/[\p{P}\p{S}]/u.test(char)) {
        if (current) tokens.push(current);
        tokens.push(char);
        current = '';
      } else {
        current += char;
      }
    }
    if (current) tokens.push(current);
  }

  return tokens;
}

// ---------------------------------------------------------------------------
// Tokenizer class
// ---------------------------------------------------------------------------

export class Tokenizer {
  private vocab: Map<string, number>;
  private reverseVocab: Map<number, string>;
  private mergeRanks: Map<string, number>;
  private type: 'BPE' | 'WordPiece';
  private specialTokens: Set<string>;
  private unkToken: string;
  private continuingPrefix: string;
  private maxInputCharsPerWord: number;
  private byteEncoder: Map<number, string>;
  private byteDecoder: Map<string, number>;
  private useByteLevelBpe: boolean;
  private addPrefixSpace: boolean;
  private lowercase: boolean;
  private _config: TokenizerConfigJSON;

  constructor(data: TokenizerJSON, config: TokenizerConfigJSON = {}) {
    this.type = data.model.type === 'WordPiece' ? 'WordPiece' : 'BPE';
    this._config = config;

    // Build vocab maps
    this.vocab = new Map(Object.entries(data.model.vocab));
    this.reverseVocab = new Map<number, string>();
    for (const [token, id] of this.vocab) {
      this.reverseVocab.set(id, token);
    }

    // Added tokens extend the vocab and mark special tokens
    this.specialTokens = new Set<string>();
    if (data.added_tokens) {
      for (const token of data.added_tokens) {
        if (!this.vocab.has(token.content)) {
          this.vocab.set(token.content, token.id);
        }
        this.reverseVocab.set(token.id, token.content);
        if (token.special) {
          this.specialTokens.add(token.content);
        }
      }
    }

    // Build merge ranks for BPE
    this.mergeRanks = new Map<string, number>();
    if (data.model.merges) {
      for (let i = 0; i < data.model.merges.length; i++) {
        this.mergeRanks.set(data.model.merges[i], i);
      }
    }

    // WordPiece config
    this.unkToken = data.model.unk_token ?? '[UNK]';
    this.continuingPrefix = data.model.continuing_subword_prefix ?? '##';
    this.maxInputCharsPerWord = data.model.max_input_chars_per_word ?? 100;

    // Byte-level BPE (GPT-2/Llama style)
    this.byteEncoder = bytesToUnicode();
    this.byteDecoder = unicodeToBytes();
    this.useByteLevelBpe =
      data.pre_tokenizer?.type === 'ByteLevel' ||
      data.decoder?.type === 'ByteLevel';
    this.addPrefixSpace = data.pre_tokenizer?.add_prefix_space ?? false;

    // Normalizer settings
    this.lowercase = data.normalizer?.lowercase ?? false;
  }

  /**
   * Fetches tokenizer files from HuggingFace Hub and creates a Tokenizer.
   * Uses the cache manager when provided. Should be called at tier 0
   * (before weights) for optimal progressive loading.
   */
  static async fromPretrained(
    modelUrl: string,
    cache?: TensorCacheManager,
  ): Promise<Tokenizer> {
    const data = await fetchTokenizerFile<TokenizerJSON>(
      resolveTokenizerUrl(modelUrl),
      modelUrl,
      TOKENIZER_CACHE_KEY,
      cache,
    );

    let config: TokenizerConfigJSON = {};
    try {
      config = await fetchTokenizerFile<TokenizerConfigJSON>(
        resolveTokenizerConfigUrl(modelUrl),
        modelUrl,
        TOKENIZER_CONFIG_CACHE_KEY,
        cache,
      );
    } catch {
      // tokenizer_config.json is optional
    }

    return new Tokenizer(data, config);
  }

  /**
   * Encodes text into a sequence of token IDs.
   */
  encode(text: string): number[] {
    if (this.type === 'WordPiece') {
      return this.encodeWordPiece(text);
    }
    return this.encodeBpe(text);
  }

  /**
   * Decodes a sequence of token IDs back into text.
   * Filters out special tokens.
   */
  decode(ids: number[]): string {
    const tokens = ids.map((id) => this.reverseVocab.get(id) ?? this.unkToken);
    const filtered = tokens.filter((t) => !this.specialTokens.has(t));

    if (this.type === 'BPE' && this.useByteLevelBpe) {
      return this.decodeByteLevelBpe(filtered);
    }

    return this.decodeWordPiece(filtered);
  }

  /** BOS token string (if configured) */
  get bosToken(): string | undefined {
    return extractTokenString(this._config.bos_token);
  }

  /** EOS token string (if configured) */
  get eosToken(): string | undefined {
    return extractTokenString(this._config.eos_token);
  }

  /** BOS token ID */
  get bosTokenId(): number | undefined {
    const t = this.bosToken;
    if (t === undefined) return undefined;
    return this.vocab.get(t);
  }

  /** EOS token ID */
  get eosTokenId(): number | undefined {
    const t = this.eosToken;
    if (t === undefined) return undefined;
    return this.vocab.get(t);
  }

  /** Vocabulary size */
  get vocabSize(): number {
    return this.vocab.size;
  }

  /** Tokenizer type: 'BPE' or 'WordPiece' */
  get tokenizerType(): 'BPE' | 'WordPiece' {
    return this.type;
  }

  // -----------------------------------------------------------------------
  // Private encoding methods
  // -----------------------------------------------------------------------

  private encodeBpe(text: string): number[] {
    if (this.addPrefixSpace && text.length > 0 && text[0] !== ' ') {
      text = ' ' + text;
    }

    const matches = text.match(GPT2_PRE_TOKENIZE_RE);
    if (!matches) return [];

    const ids: number[] = [];

    for (const match of matches) {
      // Convert to byte-level representation
      const encoded = new TextEncoder().encode(match);
      const byteTokens: string[] = [];
      for (const byte of encoded) {
        byteTokens.push(this.byteEncoder.get(byte) ?? '?');
      }

      // Apply BPE merges
      const bpeTokens = applyBpeMerges(byteTokens, this.mergeRanks);

      // Look up IDs
      for (const token of bpeTokens) {
        const id = this.vocab.get(token);
        if (id !== undefined) {
          ids.push(id);
        } else {
          // Unknown token
          const unkId = this.vocab.get(this.unkToken);
          if (unkId !== undefined) {
            ids.push(unkId);
          }
        }
      }
    }

    return ids;
  }

  private encodeWordPiece(text: string): number[] {
    let normalized = text;
    if (this.lowercase) {
      normalized = normalized.toLowerCase();
    }

    const words = bertPreTokenize(normalized);
    const ids: number[] = [];

    for (const word of words) {
      const tokens = wordPieceTokenize(
        word,
        this.vocab,
        this.unkToken,
        this.continuingPrefix,
        this.maxInputCharsPerWord,
      );

      for (const token of tokens) {
        const id = this.vocab.get(token);
        if (id !== undefined) {
          ids.push(id);
        } else {
          const unkId = this.vocab.get(this.unkToken);
          if (unkId !== undefined) {
            ids.push(unkId);
          }
        }
      }
    }

    return ids;
  }

  private decodeByteLevelBpe(tokens: string[]): string {
    const joined = tokens.join('');
    const bytes: number[] = [];
    for (const char of joined) {
      const byte = this.byteDecoder.get(char);
      if (byte !== undefined) {
        bytes.push(byte);
      }
    }
    return new TextDecoder('utf-8', { fatal: false }).decode(
      new Uint8Array(bytes),
    );
  }

  private decodeWordPiece(tokens: string[]): string {
    let result = '';
    for (let i = 0; i < tokens.length; i++) {
      const token = tokens[i];
      if (token.startsWith(this.continuingPrefix)) {
        result += token.slice(this.continuingPrefix.length);
      } else {
        if (i > 0) result += ' ';
        result += token;
      }
    }
    return result;
  }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function extractTokenString(
  token: string | { content: string } | null | undefined,
): string | undefined {
  if (token === null || token === undefined) return undefined;
  if (typeof token === 'string') return token;
  return token.content;
}

async function fetchTokenizerFile<T>(
  url: string,
  modelUrl: string,
  cacheKey: string,
  cache?: TensorCacheManager,
): Promise<T> {
  // Try cache first
  if (cache) {
    const cached = await cache.get(modelUrl, cacheKey);
    if (cached) {
      const decoder = new TextDecoder();
      return JSON.parse(decoder.decode(cached)) as T;
    }
  }

  // Fetch from network
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(
      `Failed to fetch ${url}: ${response.status} ${response.statusText}`,
    );
  }

  const raw = (await response.json()) as T;

  // Cache for future use
  if (cache) {
    const encoder = new TextEncoder();
    const encoded = encoder.encode(JSON.stringify(raw));
    await cache.put(modelUrl, cacheKey, encoded.buffer as ArrayBuffer);
  }

  return raw;
}
