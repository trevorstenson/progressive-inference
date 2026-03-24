/**
 * Quality Degradation Benchmark
 *
 * Measures the quality tradeoff between preview and full models for
 * both embedding (STS-B Spearman correlation) and classification (SST-2 accuracy/F1).
 *
 * Preview embedding model: Xenova/all-MiniLM-L6-v2
 * Full embedding model: Xenova/bge-base-en-v1.5
 * Preview classification model: Xenova/distilbert-base-uncased-finetuned-sst-2-english
 * Full classification model: Xenova/bert-base-uncased-finetuned-sst-2-english
 */
import { chromium } from 'playwright';
import { createServer } from './server.js';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, '..');

const PORT = 8789;
const BASE_URL = `http://localhost:${PORT}`;
const QUALITY_URL = `${BASE_URL}/benchmarks/pages/quality.html`;

interface QualityResults {
  models: {
    previewEmbed: string;
    fullEmbed: string;
    previewCls: string;
    fullCls: string;
  };
  datasetSizes: {
    stsb: number;
    sst2: number;
  };
  preview: {
    stsb: { spearmanRho: number; meanCosineSim: number };
    sst2: { accuracy: number; f1: number } | null;
  };
  full: {
    stsb: { spearmanRho: number; meanCosineSim: number };
    sst2: { accuracy: number; f1: number } | null;
  };
  comparison: {
    spearmanDelta: number;
    meanPairwiseCosine: number;
    accuracyDelta: number | null;
    f1Delta: number | null;
    agreementRate: number | null;
  };
  timeline: Array<{
    seconds_since_load: number;
    quality_metric: number | null;
    model_phase: string;
    metric_name: string;
  }>;
  totalTimeSeconds: number;
  error?: string;
}

function generateMarkdown(results: QualityResults, timestamp: string): string {
  let md = '# Quality Degradation Benchmark Results\n\n';
  md += `**Date:** ${timestamp}\n\n`;

  md += '## Models\n\n';
  md += `| Role | Model |\n`;
  md += `|------|-------|\n`;
  md += `| Preview Embedding | ${results.models.previewEmbed} |\n`;
  md += `| Full Embedding | ${results.models.fullEmbed} |\n`;
  md += `| Preview Classification | ${results.models.previewCls} |\n`;
  md += `| Full Classification | ${results.models.fullCls} |\n\n`;

  md += '## Embedding Quality (STS-B)\n\n';
  md += `| Metric | Preview | Full | Delta |\n`;
  md += `|--------|---------|------|-------|\n`;
  md += `| Spearman rho | ${results.preview.stsb.spearmanRho.toFixed(4)} | ${results.full.stsb.spearmanRho.toFixed(4)} | ${results.comparison.spearmanDelta >= 0 ? '+' : ''}${results.comparison.spearmanDelta.toFixed(4)} |\n`;
  md += `| Mean cosine sim | ${results.preview.stsb.meanCosineSim.toFixed(4)} | ${results.full.stsb.meanCosineSim.toFixed(4)} | — |\n`;
  md += `| Mean pairwise cosine (preview vs full) | — | — | ${results.comparison.meanPairwiseCosine.toFixed(4)} |\n\n`;

  if (results.preview.sst2 && results.full.sst2) {
    md += '## Classification Quality (SST-2)\n\n';
    md += `| Metric | Preview | Full | Delta |\n`;
    md += `|--------|---------|------|-------|\n`;
    md += `| Accuracy | ${results.preview.sst2.accuracy.toFixed(4)} | ${results.full.sst2.accuracy.toFixed(4)} | ${results.comparison.accuracyDelta !== null ? ((results.comparison.accuracyDelta >= 0 ? '+' : '') + results.comparison.accuracyDelta.toFixed(4)) : 'N/A'} |\n`;
    md += `| F1 | ${results.preview.sst2.f1.toFixed(4)} | ${results.full.sst2.f1.toFixed(4)} | ${results.comparison.f1Delta !== null ? ((results.comparison.f1Delta >= 0 ? '+' : '') + results.comparison.f1Delta.toFixed(4)) : 'N/A'} |\n`;
    md += `| Agreement Rate | — | — | ${results.comparison.agreementRate !== null ? results.comparison.agreementRate.toFixed(4) : 'N/A'} |\n\n`;
  } else {
    md += '## Classification Quality (SST-2)\n\nClassification benchmark was skipped (model loading failed).\n\n';
  }

  md += '## Quality Timeline\n\n';
  md += `| Time (s) | Phase | Metric | Value |\n`;
  md += `|----------|-------|--------|-------|\n`;
  for (const entry of results.timeline) {
    md += `| ${entry.seconds_since_load.toFixed(1)} | ${entry.model_phase} | ${entry.metric_name} | ${entry.quality_metric !== null ? entry.quality_metric.toFixed(4) : 'N/A'} |\n`;
  }
  md += '\n';

  md += `**Total benchmark time:** ${results.totalTimeSeconds.toFixed(1)}s\n`;

  return md;
}

async function main(): Promise<void> {
  // Serve from project root; disable COEP so CDN modules load
  const server = createServer(PROJECT_ROOT, PORT, {
    crossOriginIsolation: false,
  });

  await new Promise<void>((resolve) =>
    server.listen(PORT, () => {
      console.log(`Quality benchmark server listening on ${BASE_URL}`);
      console.log(`Serving from ${PROJECT_ROOT}`);
      resolve();
    }),
  );

  try {
    console.log('Launching browser...');
    const browser = await chromium.launch();
    const context = await browser.newContext();
    const page = await context.newPage();

    // Log console messages from the page
    page.on('console', (msg) => {
      if (msg.type() === 'log' || msg.type() === 'error') {
        console.log(`  [page] ${msg.text()}`);
      }
    });

    console.log(`Navigating to ${QUALITY_URL}`);
    await page.goto(QUALITY_URL, { waitUntil: 'load' });

    // Quality benchmark can take a long time (model downloads + 800 inferences)
    // Allow up to 30 minutes
    console.log('Waiting for benchmark to complete (this may take several minutes)...');
    await page.waitForFunction(
      () => (globalThis as Record<string, unknown>).__BENCHMARK_RESULTS__ !== undefined,
      { timeout: 1_800_000 },
    );

    const results: QualityResults = await page.evaluate(() => {
      return (globalThis as Record<string, unknown>).__BENCHMARK_RESULTS__ as QualityResults;
    });

    await browser.close();

    if (results.error) {
      console.error(`Benchmark failed with error: ${results.error}`);
      process.exit(1);
    }

    // Print summary
    console.log('\n=== Quality Benchmark Results ===');
    console.log(`Preview STS-B Spearman: ${results.preview.stsb.spearmanRho.toFixed(4)}`);
    console.log(`Full STS-B Spearman:    ${results.full.stsb.spearmanRho.toFixed(4)}`);
    console.log(`Spearman delta:         ${results.comparison.spearmanDelta.toFixed(4)}`);
    console.log(`Mean pairwise cosine:   ${results.comparison.meanPairwiseCosine.toFixed(4)}`);

    if (results.preview.sst2 && results.full.sst2) {
      console.log(`Preview SST-2 Acc/F1:   ${results.preview.sst2.accuracy.toFixed(4)} / ${results.preview.sst2.f1.toFixed(4)}`);
      console.log(`Full SST-2 Acc/F1:      ${results.full.sst2.accuracy.toFixed(4)} / ${results.full.sst2.f1.toFixed(4)}`);
      console.log(`Agreement rate:         ${results.comparison.agreementRate?.toFixed(4) ?? 'N/A'}`);
    }

    // Save results
    const ts = new Date().toISOString().replace(/[:.]/g, '-');
    const resultsDir = path.join(__dirname, 'results');
    if (!fs.existsSync(resultsDir)) {
      fs.mkdirSync(resultsDir, { recursive: true });
    }

    const jsonPath = path.join(resultsDir, `quality-${ts}.json`);
    fs.writeFileSync(jsonPath, JSON.stringify(results, null, 2));
    console.log(`\nJSON results saved to ${jsonPath}`);

    const mdContent = generateMarkdown(results, new Date().toISOString());
    const mdPath = path.join(resultsDir, `quality-${ts}.md`);
    fs.writeFileSync(mdPath, mdContent);
    console.log(`Markdown summary saved to ${mdPath}`);
  } finally {
    server.close();
  }
}

main().catch((err) => {
  console.error('Quality benchmark failed:', err);
  process.exit(1);
});
