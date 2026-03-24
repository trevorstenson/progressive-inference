/**
 * TensorCacheManager — caches fetched tensors using the browser Cache API
 * so repeat visits skip re-downloading.
 */

/** Builds a cache key from a model URL and tensor name */
function cacheKey(url: string, tensorName: string): string {
  return `${url}::tensor::${tensorName}`;
}

export class TensorCacheManager {
  private cacheName: string;

  constructor(cacheName: string = 'progressive-inference') {
    this.cacheName = cacheName;
  }

  /** Check if a tensor is already cached */
  async has(url: string, tensorName: string): Promise<boolean> {
    const cache = await caches.open(this.cacheName);
    const match = await cache.match(new Request(cacheKey(url, tensorName)));
    return match !== undefined;
  }

  /** Retrieve cached tensor data, or null if not cached */
  async get(url: string, tensorName: string): Promise<ArrayBuffer | null> {
    const cache = await caches.open(this.cacheName);
    const match = await cache.match(new Request(cacheKey(url, tensorName)));
    if (!match) return null;
    return match.arrayBuffer();
  }

  /** Store tensor data in the cache */
  async put(url: string, tensorName: string, data: ArrayBuffer): Promise<void> {
    const cache = await caches.open(this.cacheName);
    const request = new Request(cacheKey(url, tensorName));
    const response = new Response(data);
    await cache.put(request, response);
  }

  /** Return list of all cached tensor names for a model URL */
  async getCachedTensorNames(url: string): Promise<string[]> {
    const cache = await caches.open(this.cacheName);
    const keys = await cache.keys();
    const prefix = `${url}::tensor::`;
    const names: string[] = [];
    for (const request of keys) {
      if (request.url.includes(prefix)) {
        const tensorName = request.url.split('::tensor::')[1];
        if (tensorName) {
          names.push(tensorName);
        }
      }
    }
    return names;
  }

  /** Clear cache for a specific model URL, or all if no URL provided */
  async clear(url?: string): Promise<void> {
    if (!url) {
      await caches.delete(this.cacheName);
      return;
    }
    const cache = await caches.open(this.cacheName);
    const keys = await cache.keys();
    const prefix = `${url}::tensor::`;
    for (const request of keys) {
      if (request.url.includes(prefix)) {
        await cache.delete(request);
      }
    }
  }
}
