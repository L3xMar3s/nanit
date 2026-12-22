const BUFFER_USAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

/** Demand-grown GPU KV storage with circular addressing for configured sliding windows. */
export class NanoGpuKvCache {
  constructor(device, maxContextLength) {
    if (!Number.isSafeInteger(maxContextLength) || maxContextLength <= 0) throw new Error("Model manifest has no valid context length.");
    this.device = device;
    this.maxContextLength = maxContextLength;
    this.layers = new Map();
  }

  async encodeAppend(encoder, { layer, keyInput, valueInput, position, kvHeads, headSize, windowSize = 0, retired }) {
    if (!Number.isSafeInteger(layer) || layer < 0 || !Number.isSafeInteger(position) || position < 0 ||
        !Number.isSafeInteger(kvHeads) || kvHeads <= 0 || !Number.isSafeInteger(headSize) || headSize <= 0) {
      throw new Error("KV-cache layer or tensor dimensions are invalid.");
    }
    const sliding = Number.isSafeInteger(windowSize) && windowSize > 0;
    const limit = sliding ? Math.min(windowSize, this.maxContextLength) : this.maxContextLength;
    if (position >= limit && !sliding) throw new Error("Prompt exceeded the model context length.");
    let entry = this.layers.get(layer);
    if (!entry) {
      entry = { kvHeads, headSize, capacity: 0, totalTokens: 0, keys: null, values: null, sliding };
      this.layers.set(layer, entry);
    }
    if (entry.packed || entry.kvHeads !== kvHeads || entry.headSize !== headSize || entry.sliding !== sliding) throw new Error("KV-cache layout changed within a layer.");
    if (entry.totalTokens !== position) throw new Error(`KV-cache expected position ${entry.totalTokens}, received ${position}.`);

    const requestedCapacity = sliding ? limit : Math.max(position + 1, this.reservedTokens ?? limit);
    if (requestedCapacity > entry.capacity) this.#grow(entry, requestedCapacity, encoder, retired);
    const vectorBytes = kvHeads * headSize * 4;
    const physicalPosition = sliding ? position % entry.capacity : position;
    const byteOffset = physicalPosition * vectorBytes;
    encoder.copyBufferToBuffer(keyInput, 0, entry.keys, byteOffset, vectorBytes);
    encoder.copyBufferToBuffer(valueInput, 0, entry.values, byteOffset, vectorBytes);
    entry.totalTokens++;
    const contextLength = Math.min(entry.totalTokens, entry.capacity);
    const startPosition = sliding ? (entry.totalTokens - contextLength) % entry.capacity : 0;
    return { keys: entry.keys, values: entry.values, contextLength, cacheCapacity: entry.capacity, startPosition, kvHeads, headSize };
  }

  // One fixed page arena per layer and K/V stream. Table offsets are in
  // words. The same mapping is used by every layer and survives logical resets.
  reservePacked() {
    const {pages,pageBytes,poolBytes,layers,kv,context} = this.plan;
    if (this.pageTable) return;
    this.offsets = new Uint32Array(pages);
    this.freePages = Uint32Array.from({length:pages},(_,i)=>i*(pageBytes/4));
    this.mappedPages = 0;
    this.pageTable = this.device.createBuffer({size:this.offsets.byteLength, usage:BUFFER_USAGE});
    const pool = label => this.device.createBuffer({size:poolBytes, usage:BUFFER_USAGE, label});
    for (let layer=0;layer<layers;layer++) {
      this.layers.set(layer,{kvHeads:kv,headSize:this.plan.headSize,capacity:context,totalTokens:0,packed:true,
        keys:pool("Nano K pages"),values:pool("Nano V pages")});
    }
    this.reservedTokens = context;
    this.mapThrough(3); // pipeline warm-up
  }

  // Bind the entire turn, including speculative tail, before any dispatch.
  // Popping a free offset never relocates a page used by the retained prefix.
  mapThrough(end) {
    const count = Math.ceil(Math.min(this.plan.slots,end)/128);
    const first = this.mappedPages;
    if (count<=first) return;
    while (this.mappedPages<count) {
      const index = this.mappedPages++;
      this.offsets[index] = this.sharedPool ? this.sharedPool.take() : this.freePages[this.freePages.length-1-index];
    }
    this.device.queue.writeBuffer(this.pageTable,first*4,this.offsets,first,count-first);
  }

  #grow(entry, capacity, encoder, retired) {
    const vectorBytes = entry.kvHeads * entry.headSize * (entry.packed ? 2 : 4);
    const byteLength = capacity * vectorBytes;
    if (byteLength > this.device.limits.maxBufferSize || byteLength > this.device.limits.maxStorageBufferBindingSize) {
      throw new Error(`KV-cache allocation exceeds this GPU's storage-buffer limit (${byteLength} bytes).`);
    }
    const keys = this.device.createBuffer({ size: byteLength, usage: BUFFER_USAGE, label: "Nanit KV keys" });
    const values = this.device.createBuffer({ size: byteLength, usage: BUFFER_USAGE, label: "Nanit KV values" });
    if (entry.capacity) {
      const copyBytes = entry.totalTokens * vectorBytes;
      if (copyBytes > 0) {
        encoder.copyBufferToBuffer(entry.keys, 0, keys, 0, copyBytes);
        encoder.copyBufferToBuffer(entry.values, 0, values, 0, copyBytes);
      }
      // Retain copy sources until the enclosing prefill submission completes.
      retired.push(entry.keys, entry.values);
    }
    entry.keys = keys;
    entry.values = values;
    entry.capacity = capacity;
  }

  reset() {
    for (const entry of this.layers.values()) {
      entry.keys?.destroy();
      entry.values?.destroy();
    }
    this.pageTable?.destroy();
    this.pageTable = this.offsets = this.freePages = undefined;
    this.mappedPages = 0;
    this.layers.clear();
    this.reservedTokens = 0;
  }

  truncate(length) {
    if (!Number.isSafeInteger(length) || length < 0) throw new Error("Invalid KV-cache length.");
    for (const entry of this.layers.values()) {
      if (length > entry.totalTokens || (entry.sliding && entry.totalTokens - length > entry.capacity)) throw new Error("KV-cache prefix is unavailable.");
      entry.totalTokens = length;
    }
    if (this.pageTable) {
      const keep = Math.ceil(Math.min(this.plan.slots,length)/128);
      while (this.mappedPages>keep) {
        const index = --this.mappedPages;
        if(this.sharedPool)this.sharedPool.free.push(this.offsets[index]);
        else this.freePages[this.freePages.length-1-index] = this.offsets[index];
      }
    }
  }

  dispose() { this.reset(); }
}
