/**
 * TTFUO Benchmark — Time to First Useful Output
 *
 * Measures how quickly progressive-inference.js produces first results
 * compared to standard Transformers.js loading across multiple network profiles.
 *
 * Preview model: Xenova/all-MiniLM-L6-v2 (~23MB)
 * Full model: Xenova/bge-base-en-v1.5 (~134MB)
 */
import {
  runBenchmark,
  NETWORK_PROFILES,
  type BenchmarkResult,
} from './harness.js';
import { createServer } from './server.js';
import type { Page } from 'playwright';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, '..');

const PORT = 8788;
const BASE_URL = `http://localhost:${PORT}`;
const RUNS = 10;

const PROGRESSIVE_URL = `${BASE_URL}/benchmarks/pages/ttfuo.html`;
const BASELINE_URL = `${BASE_URL}/benchmarks/pages/ttfuo-baseline.html`;

const PREVIEW_MODEL = 'Xenova/all-MiniLM-L6-v2';
const FULL_MODEL = 'Xenova/bge-base-en-v1.5';

interface SpeedupMetric {
  mean: number;
  p50: number;
  p95: number;
}

interface TTFUOCombinedResults {
  timestamp: string;
  previewModel: string;
  fullModel: string;
  runsPerConfig: number;
  profiles: Record<
    string,
    {
      progressive: BenchmarkResult;
      baseline: BenchmarkResult;
      speedup: SpeedupMetric;
    }
  >;
}

/**
 * Wait for the benchmark page to finish and return its recorded timestamps.
 * Both pages store results on window.__BENCHMARK_RESULTS__ when done.
 */
async function measurePage(page: Page): Promise<Record<string, number>> {
  // Model download can take a while — allow up to 5 minutes
  await page.waitForFunction(
    () => (globalThis as Record<string, unknown>).__BENCHMARK_RESULTS__ !== undefined,
    { timeout: 300_000 },
  );

  return page.evaluate(() => {
    const r = (globalThis as Record<string, unknown>).__BENCHMARK_RESULTS__ as Record<string, unknown>;
    const numeric: Record<string, number> = {};
    for (const [key, value] of Object.entries(r)) {
      if (typeof value === 'number') {
        numeric[key] = value;
      }
    }
    return numeric;
  });
}

function computeSpeedup(
  progressive: BenchmarkResult,
  baseline: BenchmarkResult,
): SpeedupMetric {
  const prog = progressive.summary['timeToFirstResult'];
  const base = baseline.summary['timeToFirstResult'];
  if (!prog || !base || prog.mean === 0) {
    return { mean: 0, p50: 0, p95: 0 };
  }
  return {
    mean: base.mean / prog.mean,
    p50: prog.p50 > 0 ? base.p50 / prog.p50 : 0,
    p95: prog.p95 > 0 ? base.p95 / prog.p95 : 0,
  };
}

function generateMarkdown(results: TTFUOCombinedResults): string {
  const profileNames = Object.keys(results.profiles);

  let md = '# TTFUO Benchmark Results\n\n';
  md += `**Date:** ${results.timestamp}\n`;
  md += `**Preview model:** ${results.previewModel}\n`;
  md += `**Full model:** ${results.fullModel}\n`;
  md += `**Runs per configuration:** ${results.runsPerConfig}\n\n`;

  md += '## Summary\n\n';
  md += '| Network Profile | Progressive TTFUO (ms) | Baseline TTFUO (ms) | Speedup |\n';
  md += '|----------------|----------------------|--------------------|---------|\n';

  for (const name of profileNames) {
    const data = results.profiles[name];
    const prog = data.progressive.summary['timeToFirstResult'];
    const base = data.baseline.summary['timeToFirstResult'];
    md += `| ${name} | `;
    md += `${prog?.mean.toFixed(0) ?? 'N/A'} (p50: ${prog?.p50.toFixed(0) ?? 'N/A'}, p95: ${prog?.p95.toFixed(0) ?? 'N/A'}) | `;
    md += `${base?.mean.toFixed(0) ?? 'N/A'} (p50: ${base?.p50.toFixed(0) ?? 'N/A'}, p95: ${base?.p95.toFixed(0) ?? 'N/A'}) | `;
    md += `${data.speedup.mean.toFixed(1)}x |\n`;
  }

  md += '\n## Per-Run Details\n\n';
  for (const name of profileNames) {
    const data = results.profiles[name];
    md += `### ${name}\n\n`;

    md += '#### Progressive (ms)\n\n';
    for (let i = 0; i < data.progressive.runs.length; i++) {
      const r = data.progressive.runs[i];
      md += `- Run ${i + 1}: TTFUO=${r['timeToFirstResult']?.toFixed(0) ?? 'N/A'}`;
      if (r['previewReady']) md += `, previewReady=${r['previewReady'].toFixed(0)}`;
      if (r['fullModelReady']) md += `, fullModelReady=${r['fullModelReady'].toFixed(0)}`;
      md += '\n';
    }

    md += '\n#### Baseline (ms)\n\n';
    for (let i = 0; i < data.baseline.runs.length; i++) {
      const r = data.baseline.runs[i];
      md += `- Run ${i + 1}: TTFUO=${r['timeToFirstResult']?.toFixed(0) ?? 'N/A'}`;
      if (r['modelLoaded']) md += `, modelLoaded=${r['modelLoaded'].toFixed(0)}`;
      md += '\n';
    }
    md += '\n';
  }

  return md;
}

async function main(): Promise<void> {
  // Serve from project root so both /dist/ and /benchmarks/ are accessible.
  // Disable COEP so CDN-loaded modules (Transformers.js) aren't blocked.
  const server = createServer(PROJECT_ROOT, PORT, {
    crossOriginIsolation: false,
  });

  await new Promise<void>((resolve) =>
    server.listen(PORT, () => {
      console.log(`TTFUO benchmark server listening on ${BASE_URL}`);
      console.log(`Serving from ${PROJECT_ROOT}`);
      resolve();
    }),
  );

  const profileNames = Object.keys(NETWORK_PROFILES);
  const combinedResults: TTFUOCombinedResults = {
    timestamp: new Date().toISOString(),
    previewModel: PREVIEW_MODEL,
    fullModel: FULL_MODEL,
    runsPerConfig: RUNS,
    profiles: {},
  };

  try {
    for (const profileName of profileNames) {
      console.log(`\n--- Profile: ${profileName} ---`);

      console.log('  Running progressive benchmark...');
      const progressive = await runBenchmark({
        name: `ttfuo-progressive-${profileName}`,
        url: PROGRESSIVE_URL,
        measure: measurePage,
        runs: RUNS,
        networkProfile: profileName,
      });

      console.log('  Running baseline benchmark...');
      const baseline = await runBenchmark({
        name: `ttfuo-baseline-${profileName}`,
        url: BASELINE_URL,
        measure: measurePage,
        runs: RUNS,
        networkProfile: profileName,
      });

      const speedup = computeSpeedup(progressive, baseline);
      combinedResults.profiles[profileName] = { progressive, baseline, speedup };

      const progMean = progressive.summary['timeToFirstResult']?.mean;
      const baseMean = baseline.summary['timeToFirstResult']?.mean;
      console.log(`  Progressive TTFUO mean: ${progMean?.toFixed(0) ?? 'N/A'}ms`);
      console.log(`  Baseline TTFUO mean: ${baseMean?.toFixed(0) ?? 'N/A'}ms`);
      console.log(`  Speedup: ${speedup.mean.toFixed(1)}x`);
    }

    // Save results
    const ts = new Date().toISOString().replace(/[:.]/g, '-');
    const resultsDir = path.join(__dirname, 'results');
    if (!fs.existsSync(resultsDir)) {
      fs.mkdirSync(resultsDir, { recursive: true });
    }

    const jsonPath = path.join(resultsDir, `ttfuo-${ts}.json`);
    fs.writeFileSync(jsonPath, JSON.stringify(combinedResults, null, 2));
    console.log(`\nJSON results saved to ${jsonPath}`);

    const mdContent = generateMarkdown(combinedResults);
    const mdPath = path.join(resultsDir, `ttfuo-${ts}.md`);
    fs.writeFileSync(mdPath, mdContent);
    console.log(`Markdown summary saved to ${mdPath}`);
  } finally {
    server.close();
  }
}

main().catch((err) => {
  console.error('TTFUO benchmark failed:', err);
  process.exit(1);
});
