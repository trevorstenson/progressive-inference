import { chromium, type Page, type Browser } from 'playwright';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export interface NetworkProfile {
  name: string;
  /** Download throughput in bytes per second */
  downloadThroughput: number;
  /** Upload throughput in bytes per second */
  uploadThroughput: number;
  /** Round-trip latency in milliseconds */
  latency: number;
}

/** Built-in network profiles for benchmark throttling */
export const NETWORK_PROFILES: Record<string, NetworkProfile> = {
  broadband: {
    name: 'broadband',
    downloadThroughput: 6_250_000,  // 50 Mbps
    uploadThroughput: 6_250_000,
    latency: 20,
  },
  slow: {
    name: 'slow',
    downloadThroughput: 625_000,    // 5 Mbps
    uploadThroughput: 625_000,
    latency: 50,
  },
  '4g': {
    name: '4g',
    downloadThroughput: 187_500,    // 1.5 Mbps
    uploadThroughput: 187_500,
    latency: 100,
  },
};

export interface BenchmarkConfig {
  /** Name of the benchmark */
  name: string;
  /** URL to navigate to for the benchmark page */
  url: string;
  /** Optional setup function run before each measurement */
  setup?: (page: Page) => Promise<void>;
  /** Measurement function — returns a map of metric names to numeric values */
  measure: (page: Page) => Promise<Record<string, number>>;
  /** Optional teardown function run after each measurement */
  teardown?: (page: Page) => Promise<void>;
  /** Number of runs per configuration */
  runs: number;
  /** Network profile name (key of NETWORK_PROFILES) or custom NetworkProfile */
  networkProfile: string | NetworkProfile;
}

export interface BenchmarkResult {
  name: string;
  networkProfile: string;
  timestamp: string;
  environment: {
    browserVersion: string;
    os: string;
    arch: string;
    nodeVersion: string;
  };
  runs: Record<string, number>[];
  summary: Record<string, { mean: number; p50: number; p95: number }>;
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0];
  const index = (p / 100) * (sorted.length - 1);
  const lower = Math.floor(index);
  const upper = Math.ceil(index);
  if (lower === upper) return sorted[lower];
  const weight = index - lower;
  return sorted[lower] * (1 - weight) + sorted[upper] * weight;
}

function computeSummary(
  runs: Record<string, number>[]
): Record<string, { mean: number; p50: number; p95: number }> {
  if (runs.length === 0) return {};

  const keys = Object.keys(runs[0]);
  const summary: Record<string, { mean: number; p50: number; p95: number }> = {};

  for (const key of keys) {
    const values = runs.map((r) => r[key]).sort((a, b) => a - b);
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    summary[key] = {
      mean,
      p50: percentile(values, 50),
      p95: percentile(values, 95),
    };
  }

  return summary;
}

/**
 * Run a benchmark with Playwright Chromium and CDP network throttling.
 *
 * Launches a headless Chromium browser, applies the specified network profile
 * via Chrome DevTools Protocol, and runs the measure function `runs` times.
 */
export async function runBenchmark(config: BenchmarkConfig): Promise<BenchmarkResult> {
  const profile =
    typeof config.networkProfile === 'string'
      ? NETWORK_PROFILES[config.networkProfile]
      : config.networkProfile;

  if (!profile) {
    throw new Error(
      `Unknown network profile: ${config.networkProfile}. ` +
        `Available: ${Object.keys(NETWORK_PROFILES).join(', ')}`
    );
  }

  const browser: Browser = await chromium.launch();
  const browserVersion = browser.version();
  const context = await browser.newContext();
  const page = await context.newPage();

  // Apply CDP network throttling
  const cdpSession = await context.newCDPSession(page);
  await cdpSession.send('Network.emulateNetworkConditions', {
    offline: false,
    downloadThroughput: profile.downloadThroughput,
    uploadThroughput: profile.uploadThroughput,
    latency: profile.latency,
  });

  const runs: Record<string, number>[] = [];

  for (let i = 0; i < config.runs; i++) {
    await page.goto(config.url, { waitUntil: 'load' });

    if (config.setup) {
      await config.setup(page);
    }

    const measurement = await config.measure(page);
    runs.push(measurement);

    if (config.teardown) {
      await config.teardown(page);
    }
  }

  await cdpSession.detach();
  await browser.close();

  const summary = computeSummary(runs);

  const result: BenchmarkResult = {
    name: config.name,
    networkProfile: profile.name,
    timestamp: new Date().toISOString(),
    environment: {
      browserVersion,
      os: `${os.type()} ${os.release()}`,
      arch: os.arch(),
      nodeVersion: process.version,
    },
    runs,
    summary,
  };

  return result;
}

/**
 * Save benchmark results as JSON to the benchmarks/results/ directory.
 */
export function saveResults(result: BenchmarkResult, filename: string): string {
  const resultsDir = path.join(__dirname, 'results');
  if (!fs.existsSync(resultsDir)) {
    fs.mkdirSync(resultsDir, { recursive: true });
  }
  const filePath = path.join(resultsDir, filename);
  fs.writeFileSync(filePath, JSON.stringify(result, null, 2));
  return filePath;
}
