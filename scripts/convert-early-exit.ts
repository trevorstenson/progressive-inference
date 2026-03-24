#!/usr/bin/env tsx
/**
 * CLI tool to convert a standard transformer checkpoint to include early-exit
 * head weights for use with the progressive inference engine.
 *
 * Usage:
 *   tsx scripts/convert-early-exit.ts <input> [--output <dir>] [--quantize]
 *
 * Input can be:
 *   - A HuggingFace model ID: "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
 *   - A local safetensors file path: "./model.safetensors"
 *
 * Options:
 *   --output <dir>   Output directory (default: ./output)
 *   --quantize       Quantize F32 weights to F16 to reduce file size
 *
 * Output:
 *   <output>/model.safetensors   Weights with early-exit head tensors included
 *   <output>/config.json         Updated config with early_exit: true
 */

import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { resolve, basename } from 'node:path';
import {
  parseSafetensorsWithData,
  buildSafetensors,
} from '../src/tools/safetensors-writer.js';
import {
  convertToEarlyExit,
  formatConvertStats,
} from '../src/tools/early-exit-converter.js';

interface CliArgs {
  input: string;
  output: string;
  quantize: boolean;
}

function parseArgs(): CliArgs {
  const args = process.argv.slice(2);

  if (args.length === 0 || args.includes('--help') || args.includes('-h')) {
    console.log(`
Usage: tsx scripts/convert-early-exit.ts <input> [options]

Arguments:
  input              HuggingFace model ID or local .safetensors path

Options:
  --output <dir>     Output directory (default: ./output)
  --quantize         Quantize F32 weights to F16
  -h, --help         Show this help message
`);
    process.exit(0);
  }

  let input = '';
  let output = './output';
  let quantize = false;

  let i = 0;
  while (i < args.length) {
    if (args[i] === '--output' && i + 1 < args.length) {
      output = args[i + 1];
      i += 2;
    } else if (args[i] === '--quantize') {
      quantize = true;
      i += 1;
    } else if (!args[i].startsWith('-')) {
      input = args[i];
      i += 1;
    } else {
      console.error(`Unknown option: ${args[i]}`);
      process.exit(1);
    }
  }

  if (!input) {
    console.error('Error: input is required');
    process.exit(1);
  }

  return { input, output, quantize };
}

async function fetchFromHuggingFace(
  modelId: string,
): Promise<{ safetensorsBuffer: ArrayBuffer; config: Record<string, unknown> }> {
  const baseUrl = `https://huggingface.co/${modelId}/resolve/main`;

  // Fetch config.json
  console.log(`Fetching config.json from ${baseUrl}/config.json ...`);
  const configResponse = await fetch(`${baseUrl}/config.json`);
  if (!configResponse.ok) {
    throw new Error(
      `Failed to fetch config.json: ${configResponse.status} ${configResponse.statusText}`,
    );
  }
  const config = (await configResponse.json()) as Record<string, unknown>;

  // Try single safetensors file first
  const safetensorsUrl = `${baseUrl}/model.safetensors`;
  console.log(`Fetching ${safetensorsUrl} ...`);
  const safetensorsResponse = await fetch(safetensorsUrl);
  if (!safetensorsResponse.ok) {
    throw new Error(
      `Failed to fetch model.safetensors: ${safetensorsResponse.status} ${safetensorsResponse.statusText}.\n` +
        `Sharded models are not yet supported. Please download the safetensors file locally first.`,
    );
  }

  console.log('Downloading model weights...');
  const safetensorsBuffer = await safetensorsResponse.arrayBuffer();
  console.log(
    `Downloaded ${(safetensorsBuffer.byteLength / (1024 * 1024)).toFixed(1)} MB`,
  );

  return { safetensorsBuffer, config };
}

function loadLocalFiles(
  inputPath: string,
): { safetensorsBuffer: ArrayBuffer; config: Record<string, unknown> } {
  const resolvedPath = resolve(inputPath);

  if (!existsSync(resolvedPath)) {
    throw new Error(`File not found: ${resolvedPath}`);
  }

  console.log(`Reading ${resolvedPath} ...`);
  const fileBuffer = readFileSync(resolvedPath);
  const safetensorsBuffer = fileBuffer.buffer.slice(
    fileBuffer.byteOffset,
    fileBuffer.byteOffset + fileBuffer.byteLength,
  ) as ArrayBuffer;
  console.log(
    `Read ${(safetensorsBuffer.byteLength / (1024 * 1024)).toFixed(1)} MB`,
  );

  // Look for config.json next to the safetensors file
  const dir = resolve(resolvedPath, '..');
  const configPath = resolve(dir, 'config.json');
  let config: Record<string, unknown> = {};

  if (existsSync(configPath)) {
    console.log(`Reading ${configPath} ...`);
    config = JSON.parse(readFileSync(configPath, 'utf-8')) as Record<
      string,
      unknown
    >;
  } else {
    console.log(
      'Warning: config.json not found next to safetensors file. Using empty config.',
    );
  }

  return { safetensorsBuffer, config };
}

async function main() {
  const args = parseArgs();

  console.log('=== Early-Exit Model Weight Converter ===\n');

  // Load input
  let safetensorsBuffer: ArrayBuffer;
  let config: Record<string, unknown>;

  const isLocal =
    args.input.endsWith('.safetensors') || args.input.startsWith('/') || args.input.startsWith('.');
  if (isLocal) {
    ({ safetensorsBuffer, config } = loadLocalFiles(args.input));
  } else {
    ({ safetensorsBuffer, config } = await fetchFromHuggingFace(args.input));
  }

  // Parse safetensors
  console.log('\nParsing safetensors...');
  const { tensors, metadata: existingMetadata } =
    parseSafetensorsWithData(safetensorsBuffer);
  console.log(`Found ${tensors.size} tensors`);

  // Convert
  console.log(
    `\nConverting${args.quantize ? ' with fp16 quantization' : ''}...`,
  );
  const result = convertToEarlyExit(tensors, config, {
    quantize: args.quantize,
  });

  // Build output safetensors
  console.log('\nBuilding output safetensors...');
  const outputBuffer = buildSafetensors(result.tensors, {
    ...existingMetadata,
    ...result.metadata,
  });

  // Write output files
  const outputDir = resolve(args.output);
  if (!existsSync(outputDir)) {
    mkdirSync(outputDir, { recursive: true });
  }

  const outputSafetensors = resolve(
    outputDir,
    isLocal ? basename(args.input) : 'model.safetensors',
  );
  const outputConfig = resolve(outputDir, 'config.json');

  writeFileSync(outputSafetensors, Buffer.from(outputBuffer));
  console.log(`Written ${outputSafetensors}`);

  writeFileSync(outputConfig, JSON.stringify(result.config, null, 2));
  console.log(`Written ${outputConfig}`);

  // Print stats
  console.log('\n=== Conversion Statistics ===\n');
  console.log(formatConvertStats(result.stats));

  if (args.quantize) {
    console.log(
      `\nQuantized from F32 to F16 (${((1 - result.stats.totalBytes / (safetensorsBuffer.byteLength + result.stats.earlyExitBytes * 2)) * 100).toFixed(0)}% size reduction)`,
    );
  }
}

main().catch((err) => {
  console.error('\nError:', (err as Error).message);
  process.exit(1);
});
