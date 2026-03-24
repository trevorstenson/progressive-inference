/**
 * Safetensors binary writer and format utilities.
 * Produces valid safetensors files from tensor data, and provides
 * fp16 quantization for weight conversion.
 */

/** A tensor with its raw data, ready to be written to a safetensors file */
export interface WritableTensor {
  dtype: string;
  shape: number[];
  data: ArrayBuffer;
}

/**
 * Parse a safetensors file buffer and extract both metadata and tensor data.
 * Unlike `parseSafetensorsHeader` (which only reads metadata), this reads
 * the actual tensor bytes too.
 */
export function parseSafetensorsWithData(buffer: ArrayBuffer): {
  tensors: Map<string, WritableTensor>;
  metadata?: Record<string, string>;
} {
  const view = new DataView(buffer);

  // Read 8-byte LE uint64 header length
  const low = view.getUint32(0, true);
  const high = view.getUint32(4, true);
  const headerSize = low + high * 2 ** 32;

  if (headerSize > buffer.byteLength - 8) {
    throw new Error(
      `Header size ${headerSize} exceeds buffer size ${buffer.byteLength - 8}`,
    );
  }

  // Decode JSON header
  const headerBytes = new Uint8Array(buffer, 8, headerSize);
  const headerJson = new TextDecoder().decode(headerBytes);
  const header: Record<string, unknown> = JSON.parse(headerJson);

  const dataOffset = 8 + headerSize;
  const tensors = new Map<string, WritableTensor>();
  let metadata: Record<string, string> | undefined;

  for (const [name, entry] of Object.entries(header)) {
    if (name === '__metadata__') {
      metadata = entry as Record<string, string>;
      continue;
    }

    const tensorEntry = entry as {
      dtype: string;
      shape: number[];
      data_offsets: [number, number];
    };
    if (!tensorEntry.dtype || !tensorEntry.shape || !tensorEntry.data_offsets) {
      continue;
    }

    const [start, end] = tensorEntry.data_offsets;
    const data = buffer.slice(dataOffset + start, dataOffset + end);

    tensors.set(name, {
      dtype: tensorEntry.dtype,
      shape: tensorEntry.shape,
      data,
    });
  }

  return { tensors, metadata };
}

/**
 * Build a safetensors binary file from tensor data.
 * Tensors are sorted alphabetically by name for deterministic output.
 */
export function buildSafetensors(
  tensors: Map<string, WritableTensor>,
  metadata?: Record<string, string>,
): ArrayBuffer {
  // Sort tensor names for deterministic output (matches Python safetensors convention)
  const sortedNames = [...tensors.keys()].sort();

  // Build header JSON with data offsets
  const header: Record<string, unknown> = {};

  if (metadata) {
    header['__metadata__'] = metadata;
  }

  let currentOffset = 0;
  const orderedTensors: WritableTensor[] = [];

  for (const name of sortedNames) {
    const tensor = tensors.get(name)!;
    const byteLength = tensor.data.byteLength;
    header[name] = {
      dtype: tensor.dtype,
      shape: tensor.shape,
      data_offsets: [currentOffset, currentOffset + byteLength],
    };
    orderedTensors.push(tensor);
    currentOffset += byteLength;
  }

  // Encode header as JSON
  const headerJson = JSON.stringify(header);
  const headerBytes = new TextEncoder().encode(headerJson);
  const headerSize = headerBytes.byteLength;

  // Total file size: 8 (header size) + header + all tensor data
  const totalSize = 8 + headerSize + currentOffset;
  const output = new ArrayBuffer(totalSize);
  const outputView = new DataView(output);
  const outputBytes = new Uint8Array(output);

  // Write header size as LE uint64
  outputView.setUint32(0, headerSize, true);
  outputView.setUint32(4, 0, true);

  // Write header JSON
  outputBytes.set(headerBytes, 8);

  // Write tensor data
  let offset = 8 + headerSize;
  for (const tensor of orderedTensors) {
    outputBytes.set(new Uint8Array(tensor.data), offset);
    offset += tensor.data.byteLength;
  }

  return output;
}

/**
 * Convert a Float32 buffer to Float16 (IEEE 754 half-precision).
 * Returns a new ArrayBuffer with half the size.
 */
export function float32ToFloat16Buffer(data: ArrayBuffer): ArrayBuffer {
  const f32 = new Float32Array(data);
  const u32 = new Uint32Array(data);
  const u16 = new Uint16Array(f32.length);

  for (let i = 0; i < f32.length; i++) {
    u16[i] = float32BitsToFloat16Bits(u32[i]);
  }

  return u16.buffer;
}

/**
 * Convert float16 bits back to a float32 number (for testing/verification).
 */
export function float16BitsToFloat32(bits: number): number {
  const sign = (bits >> 15) & 1;
  const exp = (bits >> 10) & 0x1f;
  const frac = bits & 0x3ff;

  if (exp === 0) {
    if (frac === 0) return sign ? -0 : 0;
    // Subnormal
    const value = frac / 1024 * (2 ** -14);
    return sign ? -value : value;
  }

  if (exp === 0x1f) {
    if (frac === 0) return sign ? -Infinity : Infinity;
    return NaN;
  }

  const value = (1 + frac / 1024) * (2 ** (exp - 15));
  return sign ? -value : value;
}

/** Convert a single float32 bit pattern to float16 bit pattern */
function float32BitsToFloat16Bits(bits: number): number {
  const sign = (bits >> 31) & 1;
  const exp = (bits >> 23) & 0xff;
  const frac = bits & 0x7fffff;

  if (exp === 0) {
    // Zero or subnormal float32 → zero in float16
    return sign << 15;
  }

  if (exp === 0xff) {
    // Inf or NaN
    if (frac === 0) {
      return (sign << 15) | (0x1f << 10); // Inf
    }
    return (sign << 15) | (0x1f << 10) | 0x200; // NaN
  }

  // Normal number — rebias exponent
  const newExp = exp - 127 + 15;

  if (newExp >= 31) {
    // Overflow → Inf
    return (sign << 15) | (0x1f << 10);
  }

  if (newExp <= 0) {
    // Underflow → subnormal or zero
    if (newExp < -10) {
      return sign << 15; // Too small → zero
    }
    // Subnormal: shift mantissa with hidden bit
    const subnormalFrac = (frac | 0x800000) >> (1 - newExp + 13);
    return (sign << 15) | subnormalFrac;
  }

  // Normal float16
  return (sign << 15) | (newExp << 10) | (frac >> 13);
}

/**
 * Get the byte size per element for a given safetensors dtype.
 */
export function dtypeByteSize(dtype: string): number {
  switch (dtype.toUpperCase()) {
    case 'F64':
    case 'I64':
    case 'U64':
      return 8;
    case 'F32':
    case 'I32':
    case 'U32':
      return 4;
    case 'F16':
    case 'BF16':
    case 'I16':
    case 'U16':
      return 2;
    case 'F8_E4M3':
    case 'F8_E5M2':
    case 'I8':
    case 'U8':
    case 'BOOL':
      return 1;
    default:
      return 4;
  }
}
