import { BackendAdapter } from './base.js';

// Dynamic import type — avoids hard dependency on @mlc-ai/web-llm
type MLCEngine = {
  chat: {
    completions: {
      create: (params: {
        messages: { role: string; content: string }[];
        max_tokens?: number;
        stream?: boolean;
      }) => Promise<AsyncIterable<{ choices: { delta: { content?: string } }[] }> | { choices: { message: { content: string } }[] }>;
    };
  };
  unload: () => Promise<void>;
};

type InitProgressReport = {
  text: string;
  progress: number;
};

/**
 * Backend adapter wrapping @mlc-ai/web-llm for text generation
 * with streaming token output.
 */
export class WebLLMAdapter extends BackendAdapter {
  readonly model: string;

  private engine: MLCEngine | null = null;
  private onProgress?: (report: InitProgressReport) => void;

  constructor(model: string, options?: { onProgress?: (report: InitProgressReport) => void }) {
    super();
    this.model = model;
    this.onProgress = options?.onProgress;
  }

  async load(): Promise<void> {
    const { CreateMLCEngine } = await import('@mlc-ai/web-llm');
    this.engine = await CreateMLCEngine(this.model, {
      initProgressCallback: this.onProgress,
    }) as unknown as MLCEngine;
    this.ready = true;
  }

  async generate(
    input: string,
    options?: { maxTokens?: number; onToken?: (token: string) => void },
  ): Promise<string> {
    if (!this.engine) {
      throw new Error('WebLLMAdapter: not loaded — call load() first');
    }

    const response = await this.engine.chat.completions.create({
      messages: [{ role: 'user', content: input }],
      max_tokens: options?.maxTokens,
      stream: true,
    });

    let fullText = '';
    const stream = response as AsyncIterable<{ choices: { delta: { content?: string } }[] }>;
    for await (const chunk of stream) {
      const token = chunk.choices[0]?.delta?.content;
      if (token) {
        fullText += token;
        options?.onToken?.(token);
      }
    }

    return fullText;
  }

  async dispose(): Promise<void> {
    if (this.engine) {
      await this.engine.unload();
      this.engine = null;
    }
    await super.dispose();
  }
}
