import { NanoV3ModelFile } from "./nano-v3-reader.js";
import { digest, openStorage, transact } from "./nano-storage.js";

const MiB = 1024 ** 2;
const get = (db,store,key) => transact(db,store,s => s.get(key));
const put = (db,store,key,value) => transact(db,store,s => s.put(value,key),true);

function checkShards(model) {
  let offset = 0;
  for (const part of model.manifest.shards) {
    if (part.offset_bytes !== offset || !Number.isSafeInteger(part.size_bytes) || part.size_bytes <= 0 ||
        !/^[a-f0-9]{64}$/i.test(part.sha256)) throw Error("Invalid Nano shard table");
    offset += part.size_bytes;
  }
  if (offset !== model.payloadBytes) throw Error("Incomplete Nano shard table");
}

async function remove(db, record) {
  await new Promise((resolve,reject) => {
    const tx = db.transaction(["parts","models"],"readwrite");
    tx.objectStore("parts").delete(IDBKeyRange.bound([record.id,0],[record.id,Number.MAX_SAFE_INTEGER]));
    tx.objectStore("models").delete(record.id);
    tx.oncomplete = resolve;
    tx.onabort = () => reject(tx.error);
  });
}

// Reserve space for the whole download, even if only some shards exist.
// Eviction touches only this runtime's least recently used model versions.
async function reserve(db, records, current, limit) {
  if (current.size > limit) return false;
  const estimate = await navigator.storage?.estimate?.().catch(() => null);
  const existing = records.find(r => r.id === current.id);
  let available = (estimate?.quota ?? Infinity) - (estimate?.usage ?? 0);
  let used = current.size;
  const older = records.filter(r => r.id !== current.id).sort((a,b) => a.used-b.used);
  for (const record of older) used += record.size;
  const need = existing ? 0 : current.size;
  for (const record of older) {
    if (used <= limit && available >= need) break;
    await remove(db,record);
    used -= record.size;
    if (record.complete) available += record.size;
  }
  return available >= need;
}

async function cachedHeader(record) {
  if (!record || await digest(await record.header.arrayBuffer()) !== record.version)
    throw Error("No verified offline Nano model for this URL");
  return NanoV3ModelFile.open({
    size:record.size,
    read:async (a,b) => new Uint8Array(await record.header.slice(a,b).arrayBuffer())
  });
}

async function acquire(url,options,signal,progress) {
  if (![true,false,"offline",undefined].includes(options.modelCache)) throw Error("Invalid modelCache option");
  const offline = options.modelCache === "offline";
  const limit = options.cacheBudgetMiB ?? 4096;
  if (!Number.isSafeInteger(limit) || limit < 1) throw Error("Invalid cacheBudgetMiB");
  const sourceKey = await digest(url);
  let db, records = [], reason;
  try {
    if (options.modelCache !== false) {
      try {
        db = await openStorage();
        records = await transact(db,"models",s => s.getAll());
      } catch (error) {
        db?.close(); db = null; reason = error.name;
      }
    }
    const previous = records.filter(r => r.sourceKey === sourceKey && r.complete)
      .sort((a,b) => b.used-a.used)[0];
    const model = offline ? await cachedHeader(previous) : await NanoV3ModelFile.fromUrl(url,signal);
    checkShards(model);
    const header = offline ? previous.header : model.header;
    const version = offline ? previous.version : await digest(await header.arrayBuffer());
    const id = sourceKey + "-" + version;
    const record = {id, sourceKey, version, header, size:model.source.size, used:Date.now(), complete:false};
    let persistent = !!db && !model.source.noStore;
    if (persistent && !offline) {
      try {
        persistent = await reserve(db,records,record,limit*MiB);
        if (persistent && !records.some(r => r.id === id)) await put(db,"models",id,record);
        if (!persistent) reason = "disk budget";
      } catch (error) { persistent = false; reason = error.name; }
    }
    // When the local cache is unavailable the WASM reader can request
    // verified shards lazily. Avoid a multi-GB composite memory Blob.
    if(options.backend==="wasm"&&!persistent&&!offline)return model;
    const parts = [header];
    let reusedBytes=0, downloadedBytes=0;
    for (const [index,part] of model.manifest.shards.entries()) {
      signal.throwIfAborted();
      const key = [id,index], expected = part.sha256.toLowerCase();
      let blob;
      if (persistent) {
        try {
          blob = await get(db,"parts",key);
          if (blob && (blob.size !== part.size_bytes || await digest(await blob.arrayBuffer()) !== expected)) blob = null;
        } catch (error) { persistent = false; reason = error.name; blob = null; }
      }
      if (blob) {
        reusedBytes += blob.size;
      } else {
        if (offline) throw Error("Missing or damaged offline Nano shard " + index);
        const start = model.payloadOffset + part.offset_bytes;
        const bytes = await model.source.read(start,start+part.size_bytes,signal);
        if (await digest(bytes) !== expected) throw Error("SHA-256 mismatch in Nano shard " + index);
        blob = new Blob([bytes]);
        downloadedBytes += blob.size;
        if (model.source.noStore) persistent = false;
        if (persistent) {
          try { await put(db,"parts",key,blob); }
          catch (error) { persistent = false; reason = error.name; }
        }
      }
      parts.push(blob);
      progress({type:"PROGRESS",phase:"model",completedBytes:reusedBytes+downloadedBytes,
        totalBytes:model.payloadBytes,message:"Verified model shard "+(index+1)+"/"+model.manifest.shards.length});
    }
    signal.throwIfAborted();
    if (persistent) {
      try { await put(db,"models",id,{...record,complete:true,used:Date.now()}); }
      catch (error) { persistent=false; reason=error.name; }
    }
    // A composite Blob supports tensor slices without concatenating the
    // whole model in a JS ArrayBuffer or keeping a transaction open.
    const result = await NanoV3ModelFile.fromFile(new Blob(parts));
    result.storage = {version,persistent,offline,reusedBytes,downloadedBytes,reason};
    return result;
  } finally { db?.close(); }
}

export async function acquireModel(data,signal,progress) {
  if (data.file) return NanoV3ModelFile.fromFile(data.file);
  const run = () => acquire(data.url,data.options ?? {},signal,progress);
  // Serialize cache mutations across tabs. Release before GPU initialization.
  return navigator.locks ? navigator.locks.request("nano-v3-storage",{signal},run) : run();
}
