const MAGIC = "FRNANO3\0";
const HEADER_BYTES = 24;
const BLOCK_VALUES = 128;
const BLOCK_BYTES = 68;

export class NanoV3ModelFile {
  static async fromUrl(url, signal) {
    return NanoV3ModelFile.open(new HttpRangeSource(url, signal));
  }

  static async fromFile(file) {
    return NanoV3ModelFile.open(new BlobRangeSource(file));
  }

  static async open(source) {
    const header = await source.read(0, HEADER_BYTES);
    if (new TextDecoder().decode(header.subarray(0, 8)) !== MAGIC) throw new Error("Expected a Nano v3 file.");
    const view = new DataView(header.buffer, header.byteOffset, header.byteLength);
    const version = view.getUint32(8, true);
    const manifestBytes = view.getUint32(12, true);
    const payloadBytes = Number(view.getBigUint64(16, true));
    if (version !== 3 || !Number.isSafeInteger(payloadBytes) || payloadBytes <= 0) throw new Error("Unsupported or invalid Nano v3 header.");
    const payloadOffset = HEADER_BYTES + manifestBytes;
    if (payloadOffset > source.size || payloadBytes !== source.size - payloadOffset) throw new Error("Nano v3 file length does not match its header.");
    const manifestBuffer = await source.read(HEADER_BYTES, payloadOffset);
    const manifest = JSON.parse(new TextDecoder().decode(manifestBuffer));
    if (manifest?.format_version !== 3 || manifest?.container !== "friday-nano-native-blocks" || manifest?.payload_size_bytes !== payloadBytes) {
      throw new Error("Nano v3 manifest does not describe this numeric model format.");
    }
    if (!Array.isArray(manifest.tensors) || !Array.isArray(manifest.shards)) throw new Error("Nano v3 manifest is missing tensor or shard descriptors.");
    for (const tensor of manifest.tensors) {
      if (!Number.isSafeInteger(tensor.payload_offset) || !Number.isSafeInteger(tensor.payload_bytes) ||
          tensor.payload_offset < 0 || tensor.payload_bytes < 0 || tensor.payload_offset + tensor.payload_bytes > payloadBytes) {
        throw new Error(`Nano v3 tensor has an invalid payload range: ${tensor.name || "unknown"}`);
      }
    }
    const model = new NanoV3ModelFile(source, manifest, payloadOffset, payloadBytes);
    if (source instanceof HttpRangeSource) model.header = new Blob([header, manifestBuffer]);
    return model;
  }

  constructor(source, manifest, payloadOffset, payloadBytes) {
    this.source = source;
    this.manifest = manifest;
    this.payloadOffset = payloadOffset;
    this.payloadBytes = payloadBytes;
    this.metadata = manifest.model_metadata || null;
    this.tensorIndex = new Map();
    for (const tensor of manifest.tensors) {
      if (typeof tensor.name !== "string" || this.tensorIndex.has(tensor.name)) {
        throw new Error(`Nano v3 manifest has an invalid or duplicate tensor name: ${tensor.name}`);
      }
      this.tensorIndex.set(tensor.name, tensor);
    }
  }

  findTensor(name) {
    const tensor = this.tensorIndex.get(name);
    if (!tensor) throw new Error(`Tensor is not present in this Nano v3 model: ${name}`);
    return tensor;
  }

  async readTensorBytes(name, signal) {
    const tensor = this.findTensor(name);
    const start = this.payloadOffset + tensor.payload_offset;
    const end = start + tensor.payload_bytes;
    return { tensor, bytes: await this.source.read(start, end, signal) };
  }

  async readA4B128Matrix(name, signal) {
    const tensor = this.findTensor(name);
    if (tensor.encoding !== "NANO_A4B128") throw new Error(`Tensor ${name} is encoded as ${tensor.encoding}, not NANO_A4B128.`);
    const [columns, rows, depth = 1, batches = 1] = tensor.dimensions;
    if (!Number.isSafeInteger(columns) || !Number.isSafeInteger(rows) || columns <= 0 || rows <= 0 || depth !== 1 || batches !== 1 || columns % BLOCK_VALUES !== 0) {
      throw new Error(`Tensor ${name} cannot be represented as a row-major A4B128 matrix.`);
    }
    const expectedBytes = rows * (columns / BLOCK_VALUES) * BLOCK_BYTES;
    if (tensor.payload_bytes !== expectedBytes || (tensor.payload_offset & 3) !== 0) throw new Error(`Tensor ${name} does not meet the A4B128 block layout.`);
    const { bytes: encoded } = await this.readTensorBytes(name, signal);
    return { name, rows, columns, encoded, descriptor: tensor };
  }

  async readA4B128Rows(name, firstRow, rowCount, signal) {
    const tensor = this.findTensor(name);
    if (tensor.encoding !== "NANO_A4B128") throw new Error(`Tensor ${name} is encoded as ${tensor.encoding}, not NANO_A4B128.`);
    const [columns, rows, depth = 1, batches = 1] = tensor.dimensions;
    if (!Number.isSafeInteger(columns) || !Number.isSafeInteger(rows) || columns <= 0 || depth !== 1 || batches !== 1 || columns % BLOCK_VALUES !== 0 ||
        !Number.isSafeInteger(firstRow) || !Number.isSafeInteger(rowCount) || firstRow < 0 || rowCount <= 0 || firstRow + rowCount > rows) {
      throw new Error(`Requested rows do not fit the A4B128 tensor ${name}.`);
    }
    const rowBytes = columns / BLOCK_VALUES * BLOCK_BYTES;
    const localStart = firstRow * rowBytes;
    const byteLength = rowCount * rowBytes;
    if (tensor.payload_bytes !== rows * rowBytes || (tensor.payload_offset & 3) !== 0) throw new Error(`Tensor ${name} does not meet the A4B128 block layout.`);
    const start = this.payloadOffset + tensor.payload_offset + localStart;
    return { name, rows: rowCount, columns, encoded: await this.source.read(start, start + byteLength, signal), descriptor: tensor };
  }

  async readF32Vector(name, signal) {
    const tensor = this.findTensor(name);
    const byteLength = tensor.elements * 4;
    if (tensor.encoding !== "GGML_0_PRESERVED" || !Number.isSafeInteger(byteLength) || byteLength > tensor.payload_bytes) {
      throw new Error(`Tensor ${name} is not a packed F32 vector.`);
    }
    const start = this.payloadOffset + tensor.payload_offset;
    const bytes = await this.source.read(start, start + byteLength, signal);
    const aligned = bytes.byteOffset % 4 === 0 ? bytes : bytes.slice();
    return { name, values: new Float32Array(aligned.buffer, aligned.byteOffset, tensor.elements), descriptor: tensor };
  }

  async readBF16Matrix(name, signal) {
    const { tensor, bytes } = await this.readTensorBytes(name, signal);
    if (tensor.encoding !== "GGML_30_PRESERVED") throw new Error(`Tensor ${name} is not a preserved BF16 tensor.`);
    const [columns, rows, depth = 1, batches = 1] = tensor.dimensions;
    if (!Number.isSafeInteger(columns) || !Number.isSafeInteger(rows) || depth !== 1 || batches !== 1 || tensor.payload_bytes !== columns * rows * 2) {
      throw new Error(`Tensor ${name} is not a dense row-major BF16 matrix.`);
    }
    return { name, rows, columns, encoded: bytes, descriptor: tensor };
  }
}

export class BlobRangeSource {
  constructor(file) {
    this.file = file;
    this.size = file.size;
  }

  async read(start, end) {
    if (start < 0 || end < start || end > this.size) throw new Error("Nano v3 file range is out of bounds.");
    return new Uint8Array(await this.file.slice(start, end).arrayBuffer());
  }
}

export class HttpRangeSource {
  constructor(url, signal) {
    this.url = url;
    this.signal = signal;
    this.size = null;
  }

  async read(start, end, signal = this.signal) {
    if (this.size !== null && (start < 0 || end < start || end > this.size)) throw new Error("Nano v3 HTTP range is out of bounds.");
    const response = await fetch(this.url, { cache: "no-store", headers: { Range: `bytes=${start}-${end - 1}` }, signal });
    if (!response.ok) throw new Error(`Model not found or inaccessible: server returned ${response.status}.`);
    if (response.status !== 206) throw new Error(`Nano v3 requires HTTP byte-range support; server returned ${response.status}.`);
    const match = response.headers.get("Content-Range")?.match(/^bytes\s+(\d+)-(\d+)\/(\d+)$/i);
    if (!match || Number(match[1]) !== start || Number(match[2]) !== end - 1) throw new Error("Nano v3 server returned an invalid Content-Range.");
    if (this.size !== null && this.size !== Number(match[3])) throw Error("Nano model changed during download");
    if(this.validateVersion){
      const etag=response.headers.get("ETag");
      if(this.etag!==undefined&&this.etag!==etag)throw Error("GGUF changed during download");
      this.etag=etag;
    }
    this.noStore ||= /\bno-store\b/i.test(response.headers.get("Cache-Control") ?? "");
    this.size = Number(match[3]);
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (bytes.byteLength !== end - start) throw new Error("Nano v3 range response has an unexpected length.");
    return bytes;
  }
}

export const NANO_V3_A4B128 = Object.freeze({ blockValues: BLOCK_VALUES, blockBytes: BLOCK_BYTES });
