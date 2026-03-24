import type { TensorManifest, TensorMetadata } from '../types.js';

/** Progress callback payload */
export interface TensorFetchProgress {
  tensor: string;
  bytesLoaded: number;
  bytesTotal: number;
  overallPercent: number;
}

/** Options for TensorFetcher */
export interface TensorFetcherOptions {
  concurrency?: number;
  retries?: number;
  signal?: AbortSignal;
  onProgress?: (progress: TensorFetchProgress) => void;
}

/** A group of contiguous tensors that can be fetched in a single Range request */
interface TensorGroup {
  tensors: TensorMetadata[];
  start: number; // absolute byte offset
  end: number;   // absolute byte offset (exclusive)
}

/**
 * Fetches individual tensors by HTTP Range request from safetensors files.
 * Supports concurrent downloads, contiguous tensor merging, retry with
 * exponential backoff, and abort signal cancellation.
 */
export class TensorFetcher {
  private url: string;
  private manifest: TensorManifest;
  private concurrency: number;
  private retries: number;
  private signal?: AbortSignal;
  private onProgress?: (progress: TensorFetchProgress) => void;

  constructor(url: string, manifest: TensorManifest, options: TensorFetcherOptions = {}) {
    this.url = url;
    this.manifest = manifest;
    this.concurrency = options.concurrency ?? 4;
    this.retries = options.retries ?? 3;
    this.signal = options.signal;
    this.onProgress = options.onProgress;
  }

  /**
   * Fetch tensors by name, yielding each as it completes.
   * Contiguous tensors are merged into single Range requests.
   */
  async *fetchTensors(names: string[]): AsyncGenerator<{ name: string; data: ArrayBuffer }> {
    // Resolve tensor metadata
    const tensors: TensorMetadata[] = [];
    for (const name of names) {
      const meta = this.manifest.tensors.get(name);
      if (!meta) {
        throw new Error(`Tensor "${name}" not found in manifest`);
      }
      tensors.push(meta);
    }

    // Group contiguous tensors
    const groups = this.groupContiguousTensors(tensors);

    // Track overall progress
    const totalBytes = tensors.reduce((sum, t) => sum + (t.offsets.end - t.offsets.start), 0);
    let overallBytesLoaded = 0;

    // Concurrency pool
    const pending: Promise<{ name: string; data: ArrayBuffer }[]>[] = [];
    const results: { name: string; data: ArrayBuffer }[][] = [];
    let nextGroup = 0;

    const launchNext = (): Promise<{ name: string; data: ArrayBuffer }[]> | null => {
      if (nextGroup >= groups.length) return null;
      const group = groups[nextGroup++];
      return this.fetchGroup(group, totalBytes, () => overallBytesLoaded, (loaded) => {
        overallBytesLoaded = loaded;
      });
    };

    // Fill initial pool
    while (pending.length < this.concurrency && nextGroup < groups.length) {
      const p = launchNext()!;
      pending.push(p);
    }

    // Process results as they complete
    while (pending.length > 0) {
      // Wait for any promise to settle
      const settled = await Promise.race(
        pending.map((p, i) => p.then((result) => ({ index: i, result }))),
      );

      // Remove the settled promise
      pending.splice(settled.index, 1);

      // Yield all tensors from this group
      for (const tensor of settled.result) {
        yield tensor;
      }

      // Launch next group if available
      const next = launchNext();
      if (next) {
        pending.push(next);
      }
    }
  }

  /**
   * Group contiguous tensors into single Range requests.
   * Tensors are sorted by start offset; adjacent tensors (end of one == start of next) are merged.
   */
  private groupContiguousTensors(tensors: TensorMetadata[]): TensorGroup[] {
    if (tensors.length === 0) return [];

    // Sort by start offset
    const sorted = [...tensors].sort((a, b) => a.offsets.start - b.offsets.start);
    const groups: TensorGroup[] = [];

    let currentGroup: TensorGroup = {
      tensors: [sorted[0]],
      start: sorted[0].offsets.start,
      end: sorted[0].offsets.end,
    };

    for (let i = 1; i < sorted.length; i++) {
      const tensor = sorted[i];
      if (tensor.offsets.start === currentGroup.end) {
        // Contiguous — merge into current group
        currentGroup.tensors.push(tensor);
        currentGroup.end = tensor.offsets.end;
      } else {
        // Gap — start new group
        groups.push(currentGroup);
        currentGroup = {
          tensors: [tensor],
          start: tensor.offsets.start,
          end: tensor.offsets.end,
        };
      }
    }
    groups.push(currentGroup);

    return groups;
  }

  /**
   * Fetch a group of tensors via a single Range request, then split the response.
   */
  private async fetchGroup(
    group: TensorGroup,
    totalBytes: number,
    getOverallLoaded: () => number,
    setOverallLoaded: (loaded: number) => void,
  ): Promise<{ name: string; data: ArrayBuffer }[]> {
    const rangeStart = group.start;
    const rangeEnd = group.end - 1; // Range header is inclusive

    const buffer = await this.fetchWithRetry(rangeStart, rangeEnd);

    // Split the merged buffer into individual tensors
    const results: { name: string; data: ArrayBuffer }[] = [];
    for (const tensor of group.tensors) {
      const localStart = tensor.offsets.start - group.start;
      const localEnd = tensor.offsets.end - group.start;
      const data = buffer.slice(localStart, localEnd);
      results.push({ name: tensor.name, data });

      // Update progress
      const tensorBytes = tensor.offsets.end - tensor.offsets.start;
      const newOverall = getOverallLoaded() + tensorBytes;
      setOverallLoaded(newOverall);

      if (this.onProgress) {
        this.onProgress({
          tensor: tensor.name,
          bytesLoaded: tensorBytes,
          bytesTotal: tensorBytes,
          overallPercent: totalBytes > 0 ? (newOverall / totalBytes) * 100 : 100,
        });
      }
    }

    return results;
  }

  /**
   * Fetch a byte range with exponential backoff retry on failure.
   */
  private async fetchWithRetry(start: number, end: number): Promise<ArrayBuffer> {
    let lastError: Error | undefined;

    for (let attempt = 0; attempt <= this.retries; attempt++) {
      try {
        this.signal?.throwIfAborted();

        const response = await fetch(this.url, {
          headers: { Range: `bytes=${start}-${end}` },
          signal: this.signal,
        });

        if (response.status === 503 || response.status === 429) {
          throw new Error(`Server returned ${response.status}`);
        }

        if (!response.ok && response.status !== 206) {
          throw new Error(`HTTP ${response.status} ${response.statusText}`);
        }

        return await response.arrayBuffer();
      } catch (error) {
        // Don't retry aborts
        if (error instanceof DOMException && error.name === 'AbortError') {
          throw error;
        }
        // Check if signal property matches abort error patterns
        if (this.signal?.aborted) {
          throw error;
        }

        lastError = error instanceof Error ? error : new Error(String(error));

        if (attempt < this.retries) {
          const delay = 1000 * 2 ** attempt; // 1s, 2s, 4s
          await this.sleep(delay);
        }
      }
    }

    throw lastError ?? new Error('Fetch failed after retries');
  }

  private sleep(ms: number): Promise<void> {
    return new Promise((resolve) => {
      setTimeout(resolve, ms);
    });
  }
}
