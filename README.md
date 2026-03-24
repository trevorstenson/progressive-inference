# progressive-inference

Useful ML inference output before a model finishes downloading. Uses speculative cascade loading — a tiny preview model returns results instantly while the full model streams in the background via safetensors Range requests. Wraps [Transformers.js](https://huggingface.co/docs/transformers.js) and [WebLLM](https://webllm.mlc.ai/) as backends.

## Installation

```bash
npm install progressive-inference
```

Install the backend(s) you need as peer dependencies:

```bash
# For embeddings / classification (Transformers.js)
npm install @huggingface/transformers

# For text generation (WebLLM)
npm install @mlc-ai/web-llm
```

## Quick Start

```ts
import { ProgressiveModel } from 'progressive-inference';

const model = new ProgressiveModel({
  task: 'feature-extraction',
  preview: {
    backend: 'transformers',
    model: 'Xenova/all-MiniLM-L6-v2',
    task: 'feature-extraction',
  },
  full: {
    backend: 'transformers',
    model: 'Xenova/bge-base-en-v1.5',
    task: 'feature-extraction',
  },
  cascade: {
    strategy: 'immediate',
    architecture: 'auto',
  },
});

// Listen for events
model.on('cascade:preview-ready', () => {
  console.log('Preview model ready — fast results available');
});

model.on('download:progress', (progress) => {
  console.log(`Full model: ${progress.percent.toFixed(1)}%`);
});

model.on('cascade:transition', () => {
  console.log('Switched to full model');
});

// Start loading
await model.load();

// Get an embedding — returns instantly from the preview model,
// then transparently upgrades to the full model once downloaded
const { result, modelSource } = await model.embed('Hello world');
console.log(`Embedding from ${modelSource} model:`, result);

// Clean up
await model.dispose();
```

## API Reference

### `ProgressiveModel`

The main entry point for the library.

| Method / Property | Description |
|---|---|
| `new ProgressiveModel(config)` | Create a new instance with `ProgressiveModelConfig` |
| `load(): Promise<void>` | Start loading preview + full models |
| `embed(text): Promise<InferenceResult>` | Get text embeddings |
| `classify(text): Promise<InferenceResult>` | Classify text |
| `generate(prompt, options?): Promise<InferenceResult>` | Generate text (options: `maxTokens`, `onToken`) |
| `on(event, handler)` | Subscribe to events |
| `off(event, handler)` | Unsubscribe from events |
| `dispose(): Promise<void>` | Abort downloads, free resources |
| `state` | Current cascade state: `idle` \| `loading-preview` \| `preview-ready` \| `loading-full` \| `full-ready` \| `transitioned` |
| `downloadProgress` | Current `DownloadProgress` for the full model |

### Events

| Event | Payload | Description |
|---|---|---|
| `download:progress` | `DownloadProgress` | Full model download progress update |
| `layer:ready` | `{ layer, tensors }` | A model layer finished downloading |
| `cascade:preview-ready` | — | Preview model loaded and serving requests |
| `cascade:full-ready` | — | Full model downloaded and ready |
| `cascade:transition` | `{ from: 'preview', to: 'full' }` | Inference routing switched to full model |

### Configuration

```ts
interface ProgressiveModelConfig {
  task: 'feature-extraction' | 'text-classification' | 'zero-shot-classification' | 'text-generation';
  preview: ModelConfig;
  full: ModelConfig;
  cascade?: {
    strategy?: 'immediate' | 'graceful'; // default: 'immediate'
    architecture?: 'bert' | 'llama' | 'vit' | 'auto'; // default: 'auto'
    concurrency?: number; // parallel download connections, default: 4
  };
}

interface ModelConfig {
  backend: 'transformers' | 'webllm';
  model: string; // HuggingFace model ID or WebLLM model ID
  task?: string;  // pipeline task (for Transformers.js backend)
}
```

### `InferenceResult`

```ts
interface InferenceResult {
  result: unknown;          // The inference output
  modelSource: 'preview' | 'full'; // Which model produced the result
  downloadProgress: DownloadProgress;
}
```

## Benchmark Results

<!-- Benchmark results will be added after running the benchmark suite -->

_Run `npm run bench:ttfuo`, `npm run bench:quality`, or `npm run bench:memory` to generate benchmarks._

## Demo

See the `demo/` directory for a live side-by-side comparison of progressive vs. standard model loading.

```bash
npm run demo:dev
```

## License

[MIT](LICENSE)
