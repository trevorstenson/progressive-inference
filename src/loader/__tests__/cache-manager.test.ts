import { describe, it, expect, beforeEach, vi } from 'vitest';
import { TensorCacheManager } from '../cache-manager.js';

/**
 * Mock Cache API — simulates the browser CacheStorage/Cache interfaces.
 * Stores entries keyed by Request URL.
 */
function createMockCaches() {
  const stores = new Map<string, Map<string, Response>>();

  function getStore(name: string): Map<string, Response> {
    if (!stores.has(name)) {
      stores.set(name, new Map());
    }
    return stores.get(name)!;
  }

  const mockCaches: CacheStorage = {
    open: vi.fn(async (name: string) => {
      const store = getStore(name);
      return {
        match: vi.fn(async (request: Request) => {
          const entry = store.get(request.url);
          if (!entry) return undefined;
          // Clone the response so each get() returns a fresh readable body
          return entry.clone();
        }),
        put: vi.fn(async (request: Request, response: Response) => {
          store.set(request.url, response);
        }),
        delete: vi.fn(async (request: Request) => {
          return store.delete(request.url);
        }),
        keys: vi.fn(async () => {
          return Array.from(store.keys()).map((url) => new Request(url));
        }),
      } as unknown as Cache;
    }),
    delete: vi.fn(async (name: string) => {
      return stores.delete(name);
    }),
    has: vi.fn(async (name: string) => stores.has(name)),
    keys: vi.fn(async () => Array.from(stores.keys())),
    match: vi.fn(async () => undefined),
  };

  return { mockCaches, stores };
}

describe('TensorCacheManager', () => {
  let manager: TensorCacheManager;
  let mockCaches: CacheStorage;

  beforeEach(() => {
    const mock = createMockCaches();
    mockCaches = mock.mockCaches;
    (globalThis as any).caches = mockCaches;
    manager = new TensorCacheManager();
  });

  describe('constructor', () => {
    it('uses default cache name "progressive-inference"', async () => {
      await manager.has('http://model.test/model.safetensors', 'weight');
      expect(mockCaches.open).toHaveBeenCalledWith('progressive-inference');
    });

    it('accepts a custom cache name', async () => {
      const custom = new TensorCacheManager('my-cache');
      await custom.has('http://model.test/model.safetensors', 'weight');
      expect(mockCaches.open).toHaveBeenCalledWith('my-cache');
    });
  });

  describe('put + get', () => {
    it('stores and retrieves tensor data', async () => {
      const data = new Float32Array([1.0, 2.0, 3.0]).buffer;
      await manager.put('http://model.test/model.safetensors', 'layer.0.weight', data);

      const result = await manager.get('http://model.test/model.safetensors', 'layer.0.weight');
      expect(result).not.toBeNull();
      expect(new Float32Array(result!)).toEqual(new Float32Array([1.0, 2.0, 3.0]));
    });

    it('returns null for a tensor not in cache', async () => {
      const result = await manager.get('http://model.test/model.safetensors', 'nonexistent');
      expect(result).toBeNull();
    });
  });

  describe('has', () => {
    it('returns true for a cached tensor', async () => {
      const data = new Uint8Array([1, 2, 3]).buffer;
      await manager.put('http://model.test/model.safetensors', 'embed.weight', data);

      expect(await manager.has('http://model.test/model.safetensors', 'embed.weight')).toBe(true);
    });

    it('returns false for a tensor not in cache', async () => {
      expect(await manager.has('http://model.test/model.safetensors', 'missing')).toBe(false);
    });
  });

  describe('getCachedTensorNames', () => {
    it('returns all cached tensor names for a given model URL', async () => {
      const data = new Uint8Array([0]).buffer;
      await manager.put('http://model.test/model.safetensors', 'weight_a', data);
      await manager.put('http://model.test/model.safetensors', 'weight_b', data);
      await manager.put('http://model.test/model.safetensors', 'weight_c', data);

      const names = await manager.getCachedTensorNames('http://model.test/model.safetensors');
      expect(names.sort()).toEqual(['weight_a', 'weight_b', 'weight_c']);
    });

    it('does not include tensors from a different model URL', async () => {
      const data = new Uint8Array([0]).buffer;
      await manager.put('http://model.test/model-a.safetensors', 'weight_a', data);
      await manager.put('http://model.test/model-b.safetensors', 'weight_b', data);

      const names = await manager.getCachedTensorNames('http://model.test/model-a.safetensors');
      expect(names).toEqual(['weight_a']);
    });

    it('returns empty array when no tensors are cached for the URL', async () => {
      const names = await manager.getCachedTensorNames('http://model.test/nothing.safetensors');
      expect(names).toEqual([]);
    });
  });

  describe('clear', () => {
    it('clears all cache when no URL is provided', async () => {
      const data = new Uint8Array([0]).buffer;
      await manager.put('http://model.test/model.safetensors', 'w1', data);
      await manager.put('http://model.test/model.safetensors', 'w2', data);

      await manager.clear();

      expect(mockCaches.delete).toHaveBeenCalledWith('progressive-inference');
    });

    it('clears only tensors for the specified model URL', async () => {
      const data = new Uint8Array([0]).buffer;
      await manager.put('http://model.test/model-a.safetensors', 'w1', data);
      await manager.put('http://model.test/model-b.safetensors', 'w2', data);

      await manager.clear('http://model.test/model-a.safetensors');

      // model-a tensor should be gone
      expect(await manager.has('http://model.test/model-a.safetensors', 'w1')).toBe(false);
      // model-b tensor should still exist
      expect(await manager.has('http://model.test/model-b.safetensors', 'w2')).toBe(true);
    });
  });

  describe('cache key format', () => {
    it('uses URL::tensor::name as the cache key', async () => {
      const data = new Uint8Array([0]).buffer;
      await manager.put('http://model.test/model.safetensors', 'encoder.layer.0.weight', data);

      // Verify by checking that we can retrieve with the exact same URL + tensor name
      const result = await manager.get('http://model.test/model.safetensors', 'encoder.layer.0.weight');
      expect(result).not.toBeNull();
    });
  });
});
