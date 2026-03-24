#!/usr/bin/env node
/**
 * Generate a tiny safetensors fixture for unit tests.
 * Creates a valid safetensors file with 2 tensors of shape [2,3] (F32)
 * and a __metadata__ key that should be skipped by the parser.
 *
 * Tensor values:
 *   layer_0.weight: [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
 *   layer_1.weight: [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]
 */
import { writeFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));

// Build header JSON
const header = {
  __metadata__: { format: 'pt', description: 'test fixture' },
  'layer_0.weight': {
    dtype: 'F32',
    shape: [2, 3],
    data_offsets: [0, 24], // 2*3*4 = 24 bytes
  },
  'layer_1.weight': {
    dtype: 'F32',
    shape: [2, 3],
    data_offsets: [24, 48], // next 24 bytes
  },
};

const headerJson = JSON.stringify(header);
const headerBytes = Buffer.from(headerJson, 'utf-8');
const headerSize = headerBytes.length;

// Tensor data: 12 float32 values (6 per tensor)
const dataSize = 48; // 12 * 4 bytes
const dataBuffer = Buffer.alloc(dataSize);
const values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
for (let i = 0; i < values.length; i++) {
  dataBuffer.writeFloatLE(values[i], i * 4);
}

// Assemble: [8 bytes header size LE uint64] [header JSON] [tensor data]
const totalSize = 8 + headerSize + dataSize;
const output = Buffer.alloc(totalSize);

// Write header size as LE uint64
output.writeUInt32LE(headerSize, 0);
output.writeUInt32LE(0, 4); // high 32 bits = 0

// Write header JSON
headerBytes.copy(output, 8);

// Write tensor data
dataBuffer.copy(output, 8 + headerSize);

const outPath = resolve(__dirname, '..', 'tests', 'fixtures', 'tiny-model.safetensors');
writeFileSync(outPath, output);

console.log(`Written ${totalSize} bytes to ${outPath}`);
console.log(`  Header size: ${headerSize} bytes`);
console.log(`  Data offset: ${8 + headerSize}`);
console.log(`  Header JSON: ${headerJson}`);
