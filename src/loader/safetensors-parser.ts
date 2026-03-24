import type { TensorManifest, TensorMetadata } from '../types.js';

/**
 * Safetensors binary format:
 * [8 bytes: header_size as LE uint64] [header_size bytes: JSON header] [tensor data...]
 *
 * JSON header maps tensor names to { dtype, shape, data_offsets: [start, end] }.
 * data_offsets are relative to the start of the data section (after header).
 */

interface SafetensorsHeaderEntry {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

type SafetensorsHeader = Record<string, SafetensorsHeaderEntry | Record<string, string>>;

/**
 * Parse a safetensors header from a buffer containing at least the header portion of the file.
 * The buffer must start at byte 0 of the safetensors file.
 */
export function parseSafetensorsHeader(buffer: ArrayBuffer): TensorManifest {
  const view = new DataView(buffer);

  // Read 8-byte little-endian uint64 header length
  // DataView doesn't have getUint64, so read as two 32-bit values
  const low = view.getUint32(0, true);
  const high = view.getUint32(4, true);
  const headerSize = low + high * 2 ** 32;

  if (headerSize > buffer.byteLength - 8) {
    throw new Error(
      `Header size ${headerSize} exceeds buffer size ${buffer.byteLength - 8}`,
    );
  }

  // Decode the JSON header
  const headerBytes = new Uint8Array(buffer, 8, headerSize);
  const headerJson = new TextDecoder().decode(headerBytes);
  const header: SafetensorsHeader = JSON.parse(headerJson);

  const dataOffset = 8 + headerSize; // absolute offset where tensor data begins
  const tensors = new Map<string, TensorMetadata>();

  for (const [name, entry] of Object.entries(header)) {
    // Skip __metadata__ key — it's not a tensor
    if (name === '__metadata__') continue;

    const tensorEntry = entry as SafetensorsHeaderEntry;
    if (!tensorEntry.dtype || !tensorEntry.shape || !tensorEntry.data_offsets) {
      continue; // skip malformed entries
    }

    tensors.set(name, {
      name,
      dtype: tensorEntry.dtype,
      shape: tensorEntry.shape,
      offsets: {
        start: dataOffset + tensorEntry.data_offsets[0],
        end: dataOffset + tensorEntry.data_offsets[1],
      },
    });
  }

  return {
    tensors,
    shardFiles: new Map<string, string>(),
  };
}

/**
 * Fetch only the header of a remote safetensors file using two Range requests:
 * 1. Fetch the first 8 bytes to learn the header size
 * 2. Fetch the full header (8 + headerSize bytes)
 */
export async function fetchSafetensorsHeader(
  url: string,
  options?: { signal?: AbortSignal },
): Promise<TensorManifest> {
  // First request: get the header size (first 8 bytes)
  const sizeResponse = await fetch(url, {
    headers: { Range: 'bytes=0-7' },
    signal: options?.signal,
  });

  if (!sizeResponse.ok && sizeResponse.status !== 206) {
    throw new Error(`Failed to fetch header size: ${sizeResponse.status} ${sizeResponse.statusText}`);
  }

  const sizeBuffer = await sizeResponse.arrayBuffer();
  const sizeView = new DataView(sizeBuffer);
  const low = sizeView.getUint32(0, true);
  const high = sizeView.getUint32(4, true);
  const headerSize = low + high * 2 ** 32;

  // Second request: fetch the entire header (8 bytes size + headerSize bytes JSON)
  const headerResponse = await fetch(url, {
    headers: { Range: `bytes=0-${8 + headerSize - 1}` },
    signal: options?.signal,
  });

  if (!headerResponse.ok && headerResponse.status !== 206) {
    throw new Error(`Failed to fetch header: ${headerResponse.status} ${headerResponse.statusText}`);
  }

  const headerBuffer = await headerResponse.arrayBuffer();
  return parseSafetensorsHeader(headerBuffer);
}

/**
 * Parse a sharded safetensors index JSON (model.safetensors.index.json).
 * Returns a map of tensor name → shard filename.
 *
 * The index JSON has the shape:
 * { "weight_map": { "tensor.name": "model-00001-of-00002.safetensors", ... } }
 */
export function parseShardedIndex(
  indexJson: { weight_map?: Record<string, string> },
): Map<string, string> {
  const weightMap = indexJson.weight_map;
  if (!weightMap || typeof weightMap !== 'object') {
    throw new Error('Invalid sharded index: missing or invalid weight_map');
  }

  return new Map(Object.entries(weightMap));
}
