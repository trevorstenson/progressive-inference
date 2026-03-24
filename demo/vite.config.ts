import { defineConfig } from 'vite';
import { resolve } from 'path';

export default defineConfig({
  root: resolve(__dirname),
  build: {
    outDir: 'dist',
    rollupOptions: {
      external: ['@huggingface/transformers'],
    },
  },
  resolve: {
    alias: {
      'progressive-inference': resolve(__dirname, '../src/index.ts'),
    },
  },
});
