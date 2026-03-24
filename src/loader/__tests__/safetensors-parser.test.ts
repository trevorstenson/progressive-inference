import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  parseSafetensorsHeader,
  fetchSafetensorsHeader,
  parseShardedIndex,
} from '../safetensors-parser.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const FIXTURE_PATH = resolve(__dirname, '../../../tests/fixtures/tiny-model.safetensors');

/**
 * Helper: build a minimal safetensors binary buffer.
 * Format: [8 bytes header_size LE uint64] [JSON header] [tensor data]
 */
function buildSafetensorsBuffer(
  header: Record<string, unknown>,
  dataSize: number = 0,
): ArrayBuffer {
  const headerJson = JSON.stringify(header);
  const headerBytes = new TextEncoder().encode(headerJson);
  const headerSize = headerBytes.length;

  // 8 bytes for header size + header + data
  const buffer = new ArrayBuffer(8 + headerSize + dataSize);
  const view = new DataView(buffer);

  // Write header size as LE uint64
  view.setUint32(0, headerSize, true);
  view.setUint32(4, 0, true); // high bits (0 for small headers)

  // Write header JSON
  new Uint8Array(buffer, 8, headerSize).set(headerBytes);

  return buffer;
}

describe('parseSafetensorsHeader', () => {
  it('parses tensor metadata from a safetensors header', () => {
    const header = {
      'weight_a': {
        dtype: 'F32',
        shape: [2, 3],
        data_offsets: [0, 24], // 2*3*4 = 24 bytes of float32
      },
      'weight_b': {
        dtype: 'F16',
        shape: [4],
        data_offsets: [24, 32], // 4*2 = 8 bytes of float16
      },
    };

    const buffer = buildSafetensorsBuffer(header, 32);
    const manifest = parseSafetensorsHeader(buffer);

    expect(manifest.tensors.size).toBe(2);

    const headerJson = JSON.stringify(header);
    const headerSize = new TextEncoder().encode(headerJson).length;
    const dataOffset = 8 + headerSize;

    const a = manifest.tensors.get('weight_a')!;
    expect(a.name).toBe('weight_a');
    expect(a.dtype).toBe('F32');
    expect(a.shape).toEqual([2, 3]);
    expect(a.offsets.start).toBe(dataOffset + 0);
    expect(a.offsets.end).toBe(dataOffset + 24);

    const b = manifest.tensors.get('weight_b')!;
    expect(b.name).toBe('weight_b');
    expect(b.dtype).toBe('F16');
    expect(b.shape).toEqual([4]);
    expect(b.offsets.start).toBe(dataOffset + 24);
    expect(b.offsets.end).toBe(dataOffset + 32);
  });

  it('skips __metadata__ key', () => {
    const header = {
      __metadata__: { format: 'pt' },
      'tensor_0': {
        dtype: 'F32',
        shape: [2],
        data_offsets: [0, 8],
      },
    };

    const buffer = buildSafetensorsBuffer(header, 8);
    const manifest = parseSafetensorsHeader(buffer);

    expect(manifest.tensors.size).toBe(1);
    expect(manifest.tensors.has('__metadata__')).toBe(false);
    expect(manifest.tensors.has('tensor_0')).toBe(true);
  });

  it('calculates absolute byte offsets correctly', () => {
    const header = {
      'my_tensor': {
        dtype: 'F32',
        shape: [10],
        data_offsets: [100, 140],
      },
    };

    const buffer = buildSafetensorsBuffer(header, 200);
    const manifest = parseSafetensorsHeader(buffer);

    const headerJson = JSON.stringify(header);
    const headerSize = new TextEncoder().encode(headerJson).length;
    const expectedDataStart = 8 + headerSize;

    const tensor = manifest.tensors.get('my_tensor')!;
    expect(tensor.offsets.start).toBe(expectedDataStart + 100);
    expect(tensor.offsets.end).toBe(expectedDataStart + 140);
  });

  it('throws on truncated buffer', () => {
    // Create a buffer that says header is 1000 bytes but buffer is only 16 bytes
    const buffer = new ArrayBuffer(16);
    const view = new DataView(buffer);
    view.setUint32(0, 1000, true);
    view.setUint32(4, 0, true);

    expect(() => parseSafetensorsHeader(buffer)).toThrow('Header size');
  });

  it('returns empty tensors map for header with only __metadata__', () => {
    const header = {
      __metadata__: { format: 'pt' },
    };

    const buffer = buildSafetensorsBuffer(header, 0);
    const manifest = parseSafetensorsHeader(buffer);

    expect(manifest.tensors.size).toBe(0);
  });
});

describe('parseSafetensorsHeader (binary fixture)', () => {
  /**
   * The fixture tests/fixtures/tiny-model.safetensors contains:
   * - __metadata__: { format: 'pt', description: 'test fixture' }
   * - layer_0.weight: F32 [2,3] values [[1,2,3],[4,5,6]]
   * - layer_1.weight: F32 [2,3] values [[7,8,9],[10,11,12]]
   * Header size: 200 bytes, data offset: 208
   */
  let fixtureBuffer: ArrayBuffer;

  beforeEach(() => {
    const fileBytes = readFileSync(FIXTURE_PATH);
    fixtureBuffer = fileBytes.buffer.slice(
      fileBytes.byteOffset,
      fileBytes.byteOffset + fileBytes.byteLength,
    );
  });

  it('parses correct number of tensors from fixture (excludes __metadata__)', () => {
    const manifest = parseSafetensorsHeader(fixtureBuffer);
    expect(manifest.tensors.size).toBe(2);
    expect(manifest.tensors.has('__metadata__')).toBe(false);
  });

  it('extracts correct tensor names', () => {
    const manifest = parseSafetensorsHeader(fixtureBuffer);
    expect(manifest.tensors.has('layer_0.weight')).toBe(true);
    expect(manifest.tensors.has('layer_1.weight')).toBe(true);
  });

  it('extracts correct dtype for each tensor', () => {
    const manifest = parseSafetensorsHeader(fixtureBuffer);
    expect(manifest.tensors.get('layer_0.weight')!.dtype).toBe('F32');
    expect(manifest.tensors.get('layer_1.weight')!.dtype).toBe('F32');
  });

  it('extracts correct shape for each tensor', () => {
    const manifest = parseSafetensorsHeader(fixtureBuffer);
    expect(manifest.tensors.get('layer_0.weight')!.shape).toEqual([2, 3]);
    expect(manifest.tensors.get('layer_1.weight')!.shape).toEqual([2, 3]);
  });

  it('extracts correct absolute byte offsets', () => {
    const manifest = parseSafetensorsHeader(fixtureBuffer);
    // Header size = 200, data offset = 8 + 200 = 208
    const dataOffset = 208;

    const t0 = manifest.tensors.get('layer_0.weight')!;
    expect(t0.offsets.start).toBe(dataOffset + 0);
    expect(t0.offsets.end).toBe(dataOffset + 24);

    const t1 = manifest.tensors.get('layer_1.weight')!;
    expect(t1.offsets.start).toBe(dataOffset + 24);
    expect(t1.offsets.end).toBe(dataOffset + 48);
  });

  it('tensor data at parsed offsets contains correct float32 values', () => {
    const manifest = parseSafetensorsHeader(fixtureBuffer);

    // Read layer_0.weight data directly from fixture buffer
    const t0 = manifest.tensors.get('layer_0.weight')!;
    const t0Data = new Float32Array(
      fixtureBuffer.slice(t0.offsets.start, t0.offsets.end),
    );
    expect(Array.from(t0Data)).toEqual([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // Read layer_1.weight data
    const t1 = manifest.tensors.get('layer_1.weight')!;
    const t1Data = new Float32Array(
      fixtureBuffer.slice(t1.offsets.start, t1.offsets.end),
    );
    expect(Array.from(t1Data)).toEqual([7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
  });
});

describe('fetchSafetensorsHeader', () => {
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it('fetches header via two Range requests', async () => {
    const header = {
      'tensor_x': {
        dtype: 'F32',
        shape: [5],
        data_offsets: [0, 20],
      },
    };

    const fullBuffer = buildSafetensorsBuffer(header, 20);
    const calls: { url: string; range: string }[] = [];

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.toString();
      const range = (init?.headers as Record<string, string>)?.Range ?? '';
      calls.push({ url, range });

      if (range === 'bytes=0-7') {
        // Return first 8 bytes (header size)
        return new Response(fullBuffer.slice(0, 8), { status: 206 });
      }

      // Return full header
      const match = range.match(/bytes=0-(\d+)/);
      if (match) {
        const end = parseInt(match[1], 10) + 1;
        return new Response(fullBuffer.slice(0, end), { status: 206 });
      }

      return new Response(null, { status: 400 });
    });

    const manifest = await fetchSafetensorsHeader('https://example.com/model.safetensors');

    expect(calls.length).toBe(2);
    expect(calls[0].range).toBe('bytes=0-7');
    expect(calls[1].range).toMatch(/^bytes=0-\d+$/);

    expect(manifest.tensors.size).toBe(1);
    expect(manifest.tensors.has('tensor_x')).toBe(true);
  });

  it('passes abort signal to fetch calls', async () => {
    const controller = new AbortController();
    controller.abort();

    globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      if (init?.signal?.aborted) {
        throw new DOMException('Aborted', 'AbortError');
      }
      return new Response(null, { status: 200 });
    });

    await expect(
      fetchSafetensorsHeader('https://example.com/model.safetensors', {
        signal: controller.signal,
      }),
    ).rejects.toThrow('Aborted');
  });

  it('throws on non-206/non-200 responses', async () => {
    globalThis.fetch = vi.fn(async () => {
      return new Response(null, { status: 403, statusText: 'Forbidden' });
    });

    await expect(
      fetchSafetensorsHeader('https://example.com/model.safetensors'),
    ).rejects.toThrow('Failed to fetch header size: 403 Forbidden');
  });
});

describe('parseShardedIndex', () => {
  it('parses weight_map to tensor→shard mapping', () => {
    const indexJson = {
      metadata: { total_size: 12345 },
      weight_map: {
        'model.embed_tokens.weight': 'model-00001-of-00002.safetensors',
        'model.layers.0.self_attn.q_proj.weight': 'model-00001-of-00002.safetensors',
        'model.layers.1.self_attn.q_proj.weight': 'model-00002-of-00002.safetensors',
        'lm_head.weight': 'model-00002-of-00002.safetensors',
      },
    };

    const result = parseShardedIndex(indexJson);

    expect(result.size).toBe(4);
    expect(result.get('model.embed_tokens.weight')).toBe('model-00001-of-00002.safetensors');
    expect(result.get('model.layers.0.self_attn.q_proj.weight')).toBe('model-00001-of-00002.safetensors');
    expect(result.get('model.layers.1.self_attn.q_proj.weight')).toBe('model-00002-of-00002.safetensors');
    expect(result.get('lm_head.weight')).toBe('model-00002-of-00002.safetensors');
  });

  it('throws on missing weight_map', () => {
    expect(() => parseShardedIndex({} as { weight_map: Record<string, string> })).toThrow(
      'Invalid sharded index: missing or invalid weight_map',
    );
  });

  it('handles empty weight_map', () => {
    const result = parseShardedIndex({ weight_map: {} });
    expect(result.size).toBe(0);
  });
});
