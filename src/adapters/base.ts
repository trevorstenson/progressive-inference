import type { BackendAdapter as IBackendAdapter } from '../types.js';

/**
 * Abstract base class for backend adapters.
 * Provides default implementations that throw 'not supported' so
 * subclasses only need to implement the methods they support.
 */
export abstract class BackendAdapter implements IBackendAdapter {
  private _ready = false;

  get ready(): boolean {
    return this._ready;
  }

  protected set ready(value: boolean) {
    this._ready = value;
  }

  abstract load(config?: unknown): Promise<void>;

  async embed(_input: string): Promise<Float32Array> {
    throw new Error('embed is not supported for this backend');
  }

  async classify(_input: string): Promise<{ label: string; score: number }[]> {
    throw new Error('classify is not supported for this backend');
  }

  async generate(
    _input: string,
    _options?: { maxTokens?: number; onToken?: (token: string) => void },
  ): Promise<string> {
    throw new Error('generate is not supported for this backend');
  }

  async dispose(): Promise<void> {
    this._ready = false;
  }
}
