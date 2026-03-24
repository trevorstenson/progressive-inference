import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { TensorFetcher, type TensorFetchProgress } from '../tensor-fetcher.js';
import type { TensorManifest, TensorMetadata } from '../../types.js';

/** Helper: create a TensorManifest from a list of tensor definitions */
function createManifest(
  tensors: { name: string; dtype: string; shape: number[]; start: number; end: number }[],
): TensorManifest {
  const map = new Map<string, TensorMetadata>();
  for (const t of tensors) {
    map.set(t.name, {
      name: t.name,
      dtype: t.dtype,
      shape: t.shape,
      offsets: { start: t.start, end: t.end },
    });
  }
  return { tensors: map, shardFiles: new Map() };
}

/** Helper: create a mock data buffer of a given size filled with a byte value */
function createDataBuffer(size: number, fillByte: number = 0): ArrayBuffer {
  const buf = new ArrayBuffer(size);
  new Uint8Array(buf).fill(fillByte);
  return buf;
}

describe('TensorFetcher', () => {
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  describe('fetchTensors', () => {
    it('fetches tensors via Range requests and yields results', async () => {
      // Two non-contiguous tensors
      const manifest = createManifest([
        { name: 'weight_a', dtype: 'F32', shape: [2, 3], start: 100, end: 124 },
        { name: 'weight_b', dtype: 'F32', shape: [4], start: 200, end: 216 },
      ]);

      const rangeRequests: string[] = [];
      globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        const range = (init?.headers as Record<string, string>)?.Range ?? '';
        rangeRequests.push(range);
        // Parse the range and return a buffer of the correct size
        const match = range.match(/bytes=(\d+)-(\d+)/);
        if (match) {
          const start = parseInt(match[1], 10);
          const end = parseInt(match[2], 10);
          const size = end - start + 1;
          return new Response(createDataBuffer(size, start & 0xff), { status: 206 });
        }
        return new Response(null, { status: 400 });
      });

      const fetcher = new TensorFetcher('https://example.com/model.safetensors', manifest);
      const results: { name: string; data: ArrayBuffer }[] = [];

      for await (const tensor of fetcher.fetchTensors(['weight_a', 'weight_b'])) {
        results.push(tensor);
      }

      expect(results.length).toBe(2);
      expect(results.map((r) => r.name).sort()).toEqual(['weight_a', 'weight_b']);

      // Verify Range headers were sent
      expect(rangeRequests.length).toBe(2);
      expect(rangeRequests).toContain('bytes=100-123'); // weight_a: 100 to 124-1
      expect(rangeRequests).toContain('bytes=200-215'); // weight_b: 200 to 216-1

      // Verify data sizes
      const a = results.find((r) => r.name === 'weight_a')!;
      expect(a.data.byteLength).toBe(24); // 124 - 100
      const b = results.find((r) => r.name === 'weight_b')!;
      expect(b.data.byteLength).toBe(16); // 216 - 200
    });

    it('merges contiguous tensors into a single Range request', async () => {
      // Two contiguous tensors: weight_a ends at 124, weight_b starts at 124
      const manifest = createManifest([
        { name: 'weight_a', dtype: 'F32', shape: [2, 3], start: 100, end: 124 },
        { name: 'weight_b', dtype: 'F32', shape: [4], start: 124, end: 140 },
      ]);

      const rangeRequests: string[] = [];
      globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        const range = (init?.headers as Record<string, string>)?.Range ?? '';
        rangeRequests.push(range);
        const match = range.match(/bytes=(\d+)-(\d+)/);
        if (match) {
          const start = parseInt(match[1], 10);
          const end = parseInt(match[2], 10);
          const size = end - start + 1;
          // Fill with sequential bytes so we can verify splitting
          const buf = new ArrayBuffer(size);
          const view = new Uint8Array(buf);
          for (let i = 0; i < size; i++) {
            view[i] = (start + i) & 0xff;
          }
          return new Response(buf, { status: 206 });
        }
        return new Response(null, { status: 400 });
      });

      const fetcher = new TensorFetcher('https://example.com/model.safetensors', manifest);
      const results: { name: string; data: ArrayBuffer }[] = [];

      for await (const tensor of fetcher.fetchTensors(['weight_a', 'weight_b'])) {
        results.push(tensor);
      }

      // Should be a single merged Range request
      expect(rangeRequests.length).toBe(1);
      expect(rangeRequests[0]).toBe('bytes=100-139'); // merged: 100 to 140-1

      // Both tensors should still be yielded separately
      expect(results.length).toBe(2);

      const a = results.find((r) => r.name === 'weight_a')!;
      expect(a.data.byteLength).toBe(24);
      // First byte of weight_a should be 100 & 0xff = 100
      expect(new Uint8Array(a.data)[0]).toBe(100);

      const b = results.find((r) => r.name === 'weight_b')!;
      expect(b.data.byteLength).toBe(16);
      // First byte of weight_b should be 124 & 0xff = 124
      expect(new Uint8Array(b.data)[0]).toBe(124);
    });

    it('respects concurrency limit', async () => {
      // Create 8 tensors so we can verify at most 4 in-flight at a time
      const tensors = Array.from({ length: 8 }, (_, i) => ({
        name: `t_${i}`,
        dtype: 'F32',
        shape: [1],
        start: i * 100,
        end: i * 100 + 4,
      }));
      const manifest = createManifest(tensors);

      let activeFetches = 0;
      let peakActiveFetches = 0;
      const resolvers: (() => void)[] = [];

      globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        activeFetches++;
        peakActiveFetches = Math.max(peakActiveFetches, activeFetches);

        // Wait for manual resolution
        await new Promise<void>((resolve) => {
          resolvers.push(resolve);
        });

        activeFetches--;
        const range = (init?.headers as Record<string, string>)?.Range ?? '';
        const match = range.match(/bytes=(\d+)-(\d+)/);
        const size = match ? parseInt(match[2], 10) - parseInt(match[1], 10) + 1 : 4;
        return new Response(createDataBuffer(size), { status: 206 });
      });

      const fetcher = new TensorFetcher('https://example.com/model.safetensors', manifest, {
        concurrency: 4,
      });

      const gen = fetcher.fetchTensors(tensors.map((t) => t.name));

      // Start pulling from the generator in the background
      const allResults: { name: string; data: ArrayBuffer }[] = [];
      const done = (async () => {
        for await (const tensor of gen) {
          allResults.push(tensor);
        }
      })();

      // Wait a tick for the initial fetches to start
      await new Promise((r) => setTimeout(r, 10));

      // Should have exactly 4 pending fetches
      expect(resolvers.length).toBe(4);
      expect(peakActiveFetches).toBe(4);

      // Resolve all pending fetches one by one
      while (resolvers.length > 0) {
        resolvers.shift()!();
        await new Promise((r) => setTimeout(r, 10));
      }

      await done;
      expect(allResults.length).toBe(8);
      // Peak should never exceed concurrency
      expect(peakActiveFetches).toBeLessThanOrEqual(4);
    });

    it('retries on 503 with exponential backoff', async () => {
      const manifest = createManifest([
        { name: 'weight', dtype: 'F32', shape: [2], start: 0, end: 8 },
      ]);

      let attempt = 0;
      const sleepDelays: number[] = [];

      globalThis.fetch = vi.fn(async () => {
        attempt++;
        if (attempt <= 2) {
          return new Response(null, { status: 503, statusText: 'Service Unavailable' });
        }
        return new Response(createDataBuffer(8), { status: 206 });
      });

      const fetcher = new TensorFetcher('https://example.com/model.safetensors', manifest, {
        retries: 3,
      });

      // Mock the private sleep method to be instant but record the requested delays
      (fetcher as any).sleep = vi.fn(async (ms: number) => { sleepDelays.push(ms); });

      const results: { name: string; data: ArrayBuffer }[] = [];
      for await (const tensor of fetcher.fetchTensors(['weight'])) {
        results.push(tensor);
      }

      expect(results.length).toBe(1);
      expect(results[0].name).toBe('weight');
      expect(attempt).toBe(3); // 2 failures + 1 success
      expect(sleepDelays).toEqual([1000, 2000]); // exponential backoff: 1s, 2s
    });

    it('aborts in-flight fetches when signal is aborted', async () => {
      const manifest = createManifest([
        { name: 'weight', dtype: 'F32', shape: [2], start: 0, end: 8 },
      ]);

      const controller = new AbortController();

      globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        // Simulate a fetch that respects abort signal
        if (init?.signal?.aborted) {
          throw new DOMException('The operation was aborted.', 'AbortError');
        }
        // Simulate slow fetch by waiting
        return new Promise<Response>((_, reject) => {
          const onAbort = () => {
            reject(new DOMException('The operation was aborted.', 'AbortError'));
          };
          init?.signal?.addEventListener('abort', onAbort);
        });
      });

      const fetcher = new TensorFetcher('https://example.com/model.safetensors', manifest, {
        signal: controller.signal,
      });

      const resultPromise = (async () => {
        const results: { name: string; data: ArrayBuffer }[] = [];
        for await (const tensor of fetcher.fetchTensors(['weight'])) {
          results.push(tensor);
        }
        return results;
      })();

      // Abort after a tick
      await new Promise((r) => setTimeout(r, 10));
      controller.abort();

      await expect(resultPromise).rejects.toThrow();
    });

    it('emits progress via onProgress callback', async () => {
      const manifest = createManifest([
        { name: 'weight_a', dtype: 'F32', shape: [2], start: 100, end: 108 },
        { name: 'weight_b', dtype: 'F32', shape: [3], start: 200, end: 212 },
      ]);

      globalThis.fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        const range = (init?.headers as Record<string, string>)?.Range ?? '';
        const match = range.match(/bytes=(\d+)-(\d+)/);
        if (match) {
          const size = parseInt(match[2], 10) - parseInt(match[1], 10) + 1;
          return new Response(createDataBuffer(size), { status: 206 });
        }
        return new Response(null, { status: 400 });
      });

      const progressEvents: TensorFetchProgress[] = [];

      const fetcher = new TensorFetcher('https://example.com/model.safetensors', manifest, {
        onProgress: (progress) => progressEvents.push({ ...progress }),
      });

      const results: { name: string; data: ArrayBuffer }[] = [];
      for await (const tensor of fetcher.fetchTensors(['weight_a', 'weight_b'])) {
        results.push(tensor);
      }

      expect(results.length).toBe(2);
      expect(progressEvents.length).toBe(2);

      // Total bytes: 8 + 12 = 20
      // Check that overall percent increases
      const percents = progressEvents.map((p) => p.overallPercent);
      expect(percents[percents.length - 1]).toBe(100);
      for (let i = 1; i < percents.length; i++) {
        expect(percents[i]).toBeGreaterThanOrEqual(percents[i - 1]);
      }
    });

    it('throws for unknown tensor names', async () => {
      const manifest = createManifest([
        { name: 'weight', dtype: 'F32', shape: [2], start: 0, end: 8 },
      ]);

      const fetcher = new TensorFetcher('https://example.com/model.safetensors', manifest);

      const resultPromise = (async () => {
        for await (const _ of fetcher.fetchTensors(['nonexistent'])) {
          // should not reach here
        }
      })();

      await expect(resultPromise).rejects.toThrow('Tensor "nonexistent" not found in manifest');
    });

    it('handles empty tensor list', async () => {
      const manifest = createManifest([
        { name: 'weight', dtype: 'F32', shape: [2], start: 0, end: 8 },
      ]);

      globalThis.fetch = vi.fn();

      const fetcher = new TensorFetcher('https://example.com/model.safetensors', manifest);
      const results: { name: string; data: ArrayBuffer }[] = [];

      for await (const tensor of fetcher.fetchTensors([])) {
        results.push(tensor);
      }

      expect(results.length).toBe(0);
      expect(globalThis.fetch).not.toHaveBeenCalled();
    });

    it('exhausts retries and throws on persistent failure', async () => {
      const manifest = createManifest([
        { name: 'weight', dtype: 'F32', shape: [2], start: 0, end: 8 },
      ]);

      let fetchCount = 0;
      globalThis.fetch = vi.fn(async () => {
        fetchCount++;
        return new Response(null, { status: 503, statusText: 'Service Unavailable' });
      });

      const fetcher = new TensorFetcher('https://example.com/model.safetensors', manifest, {
        retries: 2,
      });

      // Mock sleep to be instant
      (fetcher as any).sleep = vi.fn(async () => {});

      const resultPromise = (async () => {
        for await (const _ of fetcher.fetchTensors(['weight'])) {
          // should not reach here
        }
      })();

      await expect(resultPromise).rejects.toThrow('503');
      expect(fetchCount).toBe(3); // initial + 2 retries
    });
  });
});
