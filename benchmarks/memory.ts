/**
 * Memory Efficiency Benchmark
 *
 * Measures peak and steady-state JS heap usage during progressive loading
 * vs standard Transformers.js loading. Optionally tracks WebGPU buffer
 * allocations when WebGPU is available.
 *
 * Requires cross-origin isolation for performance.measureUserAgentSpecificMemory().
 * Server uses COEP: credentialless to enable isolation while allowing CDN modules.
 *
 * Preview model: Xenova/all-MiniLM-L6-v2
 * Full model: Xenova/bge-base-en-v1.5
 */
import { chromium } from 'playwright';
import { createServer } from './server.js';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, '..');

const PORT = 8790;
const BASE_URL = `http://localhost:${PORT}`;
const PROGRESSIVE_URL = `${BASE_URL}/benchmarks/pages/memory.html`;
const BASELINE_URL = `${BASE_URL}/benchmarks/pages/memory-baseline.html`;

interface HeapSample {
  timeMs: number;
  bytes: number;
}

interface MemoryPageResult {
  approach: string;
  idleHeap: number | null;
  peakHeap: number;
  steadyStateHeap: number | null;
  peakGpuAllocation: number;
  gpuAvailable: boolean;
  heapSamples: HeapSample[];
  totalTimeMs: number;
  error?: string;
}

interface MemoryBenchmarkResults {
  timestamp: string;
  models: { preview: string; full: string };
  progressive: MemoryPageResult;
  baseline: MemoryPageResult;
  comparison: {
    peakHeapOverheadRatio: number | null;
    steadyStateOverheadRatio: number | null;
    peakGpuOverheadRatio: number | null;
  };
}

function formatBytes(bytes: number | null): string {
  if (bytes === null || bytes === 0) return 'N/A';
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

function generateMarkdown(results: MemoryBenchmarkResults): string {
  const p = results.progressive;
  const b = results.baseline;
  const c = results.comparison;

  let md = '# Memory Efficiency Benchmark Results\n\n';
  md += `**Date:** ${results.timestamp}\n`;
  md += `**Preview model:** ${results.models.preview}\n`;
  md += `**Full model:** ${results.models.full}\n\n`;

  md += '## JS Heap Usage\n\n';
  md += '| Metric | Progressive | Baseline | Overhead Ratio |\n';
  md += '|--------|------------|----------|----------------|\n';
  md += `| Idle heap | ${formatBytes(p.idleHeap)} | ${formatBytes(b.idleHeap)} | — |\n`;
  md += `| Peak heap | ${formatBytes(p.peakHeap)} | ${formatBytes(b.peakHeap)} | ${c.peakHeapOverheadRatio !== null ? c.peakHeapOverheadRatio.toFixed(2) + 'x' : 'N/A'} |\n`;
  md += `| Steady-state heap | ${formatBytes(p.steadyStateHeap)} | ${formatBytes(b.steadyStateHeap)} | ${c.steadyStateOverheadRatio !== null ? c.steadyStateOverheadRatio.toFixed(2) + 'x' : 'N/A'} |\n\n`;

  md += '## GPU Allocation\n\n';
  md += '| Metric | Progressive | Baseline | Overhead Ratio |\n';
  md += '|--------|------------|----------|----------------|\n';
  md += `| WebGPU available | ${p.gpuAvailable ? 'Yes' : 'No'} | ${b.gpuAvailable ? 'Yes' : 'No'} | — |\n`;
  md += `| Peak GPU allocation | ${formatBytes(p.peakGpuAllocation)} | ${formatBytes(b.peakGpuAllocation)} | ${c.peakGpuOverheadRatio !== null ? c.peakGpuOverheadRatio.toFixed(2) + 'x' : 'N/A'} |\n\n`;

  md += '## Heap Timeline (Progressive)\n\n';
  md += '| Time (ms) | Heap (MB) |\n';
  md += '|-----------|----------|\n';
  for (const s of p.heapSamples) {
    md += `| ${s.timeMs.toFixed(0)} | ${(s.bytes / 1024 / 1024).toFixed(2)} |\n`;
  }
  md += '\n';

  md += '## Heap Timeline (Baseline)\n\n';
  md += '| Time (ms) | Heap (MB) |\n';
  md += '|-----------|----------|\n';
  for (const s of b.heapSamples) {
    md += `| ${s.timeMs.toFixed(0)} | ${(s.bytes / 1024 / 1024).toFixed(2)} |\n`;
  }
  md += '\n';

  md += `**Progressive total time:** ${(p.totalTimeMs / 1000).toFixed(1)}s\n`;
  md += `**Baseline total time:** ${(b.totalTimeMs / 1000).toFixed(1)}s\n`;

  return md;
}

async function runPage(url: string, label: string): Promise<MemoryPageResult> {
  const browser = await chromium.launch();
  const context = await browser.newContext();
  const page = await context.newPage();

  page.on('console', (msg) => {
    if (msg.type() === 'log' || msg.type() === 'error') {
      console.log(`  [${label}] ${msg.text()}`);
    }
  });

  console.log(`Navigating to ${url}`);
  await page.goto(url, { waitUntil: 'load' });

  // Model loading + inference can take a while — allow up to 10 minutes
  console.log(`Waiting for ${label} benchmark to complete...`);
  await page.waitForFunction(
    () => (globalThis as Record<string, unknown>).__BENCHMARK_RESULTS__ !== undefined,
    { timeout: 600_000 },
  );

  const results: MemoryPageResult = await page.evaluate(() => {
    return (globalThis as Record<string, unknown>).__BENCHMARK_RESULTS__ as MemoryPageResult;
  });

  await browser.close();
  return results;
}

async function main(): Promise<void> {
  // Use credentialless COEP to enable crossOriginIsolated while allowing CDN modules
  const server = createServer(PROJECT_ROOT, PORT, {
    crossOriginIsolation: 'credentialless',
  });

  await new Promise<void>((resolve) =>
    server.listen(PORT, () => {
      console.log(`Memory benchmark server listening on ${BASE_URL}`);
      console.log(`Serving from ${PROJECT_ROOT}`);
      resolve();
    }),
  );

  try {
    console.log('\n=== Running progressive memory benchmark ===');
    const progressive = await runPage(PROGRESSIVE_URL, 'progressive');

    if (progressive.error) {
      console.error(`Progressive benchmark failed: ${progressive.error}`);
      process.exit(1);
    }

    console.log('\n=== Running baseline memory benchmark ===');
    const baseline = await runPage(BASELINE_URL, 'baseline');

    if (baseline.error) {
      console.error(`Baseline benchmark failed: ${baseline.error}`);
      process.exit(1);
    }

    // Compute comparison ratios
    const peakHeapOverheadRatio =
      progressive.peakHeap > 0 && baseline.peakHeap > 0
        ? progressive.peakHeap / baseline.peakHeap
        : null;

    const steadyStateOverheadRatio =
      progressive.steadyStateHeap && baseline.steadyStateHeap
        ? progressive.steadyStateHeap / baseline.steadyStateHeap
        : null;

    const peakGpuOverheadRatio =
      progressive.peakGpuAllocation > 0 && baseline.peakGpuAllocation > 0
        ? progressive.peakGpuAllocation / baseline.peakGpuAllocation
        : null;

    const results: MemoryBenchmarkResults = {
      timestamp: new Date().toISOString(),
      models: {
        preview: 'Xenova/all-MiniLM-L6-v2',
        full: 'Xenova/bge-base-en-v1.5',
      },
      progressive,
      baseline,
      comparison: {
        peakHeapOverheadRatio,
        steadyStateOverheadRatio,
        peakGpuOverheadRatio,
      },
    };

    // Print summary
    console.log('\n=== Memory Benchmark Results ===');
    console.log(`Progressive peak heap:    ${formatBytes(progressive.peakHeap)}`);
    console.log(`Baseline peak heap:       ${formatBytes(baseline.peakHeap)}`);
    console.log(`Peak heap overhead ratio: ${peakHeapOverheadRatio !== null ? peakHeapOverheadRatio.toFixed(2) + 'x' : 'N/A'}`);
    console.log(`Progressive steady-state: ${formatBytes(progressive.steadyStateHeap)}`);
    console.log(`Baseline steady-state:    ${formatBytes(baseline.steadyStateHeap)}`);
    console.log(`Steady-state overhead:    ${steadyStateOverheadRatio !== null ? steadyStateOverheadRatio.toFixed(2) + 'x' : 'N/A'}`);
    console.log(`Progressive peak GPU:     ${formatBytes(progressive.peakGpuAllocation)}`);
    console.log(`Baseline peak GPU:        ${formatBytes(baseline.peakGpuAllocation)}`);

    // Save results
    const ts = new Date().toISOString().replace(/[:.]/g, '-');
    const resultsDir = path.join(__dirname, 'results');
    if (!fs.existsSync(resultsDir)) {
      fs.mkdirSync(resultsDir, { recursive: true });
    }

    const jsonPath = path.join(resultsDir, `memory-${ts}.json`);
    fs.writeFileSync(jsonPath, JSON.stringify(results, null, 2));
    console.log(`\nJSON results saved to ${jsonPath}`);

    const mdContent = generateMarkdown(results);
    const mdPath = path.join(resultsDir, `memory-${ts}.md`);
    fs.writeFileSync(mdPath, mdContent);
    console.log(`Markdown summary saved to ${mdPath}`);
  } finally {
    server.close();
  }
}

main().catch((err) => {
  console.error('Memory benchmark failed:', err);
  process.exit(1);
});
