import { BackendAdapter } from './base.js';

export type TransformersTask = 'feature-extraction' | 'text-classification' | 'zero-shot-classification';

// Dynamic import type — avoids hard dependency on @huggingface/transformers
type Pipeline = (input: string, ...args: unknown[]) => Promise<unknown>;

/**
 * Backend adapter wrapping @huggingface/transformers for
 * embeddings and classification tasks.
 */
export interface TransformersAdapterOptions {
  onProgress?: (info: { status: string; progress?: number; file?: string }) => void;
}

export class TransformersAdapter extends BackendAdapter {
  readonly model: string;
  readonly task: TransformersTask;

  private pipeline: Pipeline | null = null;
  private onProgress?: TransformersAdapterOptions['onProgress'];

  constructor(model: string, task?: string, options?: TransformersAdapterOptions) {
    super();
    this.model = model;
    this.task = (task as TransformersTask) ?? 'feature-extraction';
    this.onProgress = options?.onProgress;
  }

  async load(): Promise<void> {
    const { pipeline } = await import('@huggingface/transformers');
    const opts: Record<string, unknown> = {};
    if (this.onProgress) {
      opts.progress_callback = this.onProgress;
    }
    this.pipeline = (await pipeline(this.task, this.model, opts)) as unknown as Pipeline;
    this.ready = true;
  }

  async embed(input: string): Promise<Float32Array> {
    if (!this.pipeline) {
      throw new Error('TransformersAdapter: not loaded — call load() first');
    }
    if (this.task !== 'feature-extraction') {
      throw new Error('embed is not supported for this backend');
    }

    const output = await this.pipeline(input, { pooling: 'mean', normalize: true });

    // Transformers.js returns a Tensor with .data (typed array) and .tolist()
    const tensor = output as { data: Float32Array };
    return new Float32Array(tensor.data);
  }

  async classify(input: string): Promise<{ label: string; score: number }[]> {
    if (!this.pipeline) {
      throw new Error('TransformersAdapter: not loaded — call load() first');
    }
    if (this.task !== 'text-classification' && this.task !== 'zero-shot-classification') {
      throw new Error('classify is not supported for this backend');
    }

    const output = await this.pipeline(input);

    // Transformers.js returns an array of { label, score }
    const results = output as { label: string; score: number }[];
    return results.map((r) => ({ label: r.label, score: r.score }));
  }

  async dispose(): Promise<void> {
    if (this.pipeline) {
      // Transformers.js pipelines have a dispose method
      const p = this.pipeline as unknown as { dispose?: () => Promise<void> };
      if (typeof p.dispose === 'function') {
        await p.dispose();
      }
      this.pipeline = null;
    }
    await super.dispose();
  }
}
