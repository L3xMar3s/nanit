export { NanoConversation } from "./nano-conversation.js";
/** @typedef {{ type: "PREFILL", requestId: string, completed: number, total: number } | { type: "PROGRESS", phase: string, completedBytes: number, totalBytes: number, message: string } | { type: "READY", modelPath: string, modelName: string, payloadBytes: number, shardCount: number, cache: "created" | "reused", backend: string, runtime: string } | { type: "TOKEN", requestId: string, text: string, firstTokenMs?: number } | { type: "METRICS", requestId: string, tokenCount: number, streamedChunks: number, tokensPerSecond: number, firstTokenMs: number, elapsedMs: number } | { type: "DONE", requestId: string, tokenCount: number, tokensPerSecond: number, firstTokenMs: number | null, decodeMs: number, totalMs: number } | { type: "ERROR", requestId?: string, message: string }} WorkerEvent */

export class NanoWorkerClient {
  constructor(workerUrl = new URL("./nano.worker.js", import.meta.url), { releaseOnHidden = true } = {}) {
    if (typeof releaseOnHidden !== "boolean") throw new TypeError("releaseOnHidden must be boolean");
    this.releaseOnHidden = releaseOnHidden;
    this.url = new URL(workerUrl,globalThis.location?.href);
    this.listeners = new Set();
    // Drop this port only. Other visible consumers can keep the shared device.
    this.suspend = () => {
      if (!this.worker || !this.source || this.source.options.buildShard) return;
      this.disconnect();
      this.emit({ type: "SUSPENDED", message: "Nanit paused while the page is hidden." });
    };
    this.resume = () => {
      if (!this.source || this.worker || (this.shouldRelease() && globalThis.document?.hidden)) return;
      const { url, file, options } = this.source;
      try {
        this.connect(url, options);
        this.worker.postMessage({ type: "INIT_NANO_GRAPH", url, file, options });
      } catch (error) {
        this.disconnect();
        this.emit({ type: "ERROR", message: error.message });
      }
    };
    // This flag controls tab visibility only. Actual page teardown always disconnects.
    this.visibility = () => {
      if (!document.hidden) this.resume();
      else if (this.shouldRelease()) this.suspend();
    };
    globalThis.document?.addEventListener("visibilitychange", this.visibility);
    globalThis.addEventListener?.("pagehide", this.suspend);
    globalThis.addEventListener?.("pageshow", this.resume);
  }

  emit(event) {
    for (const listener of this.listeners) listener(event);
  }

  shouldRelease() {
    return !this.source?.options.buildShard &&
      (this.source?.releaseOnHidden ?? this.releaseOnHidden);
  }

  select(source) {
    // Visibility is local to this port, never part of shared model identity.
    const { releaseOnHidden = this.releaseOnHidden, ...options } = source.options;
    if (typeof releaseOnHidden !== "boolean") throw new TypeError("releaseOnHidden must be boolean");
    options.backend??="auto";
    if(!["auto","webgpu","wasm"].includes(options.backend))throw TypeError("Invalid inference backend");
    this.disconnect();
    this.lastRecovery = -Infinity;
    this.source = { ...source, options, releaseOnHidden };
    this.resume();
  }

  connect(model,options) {
    this.disconnect();
    const url=new URL(this.url);
    const emit=event=>{for(const listener of this.listeners)listener(event);};
    let endpoint;
    // wllama starts nested workers. Chrome does not expose Worker in SharedWorkerGlobalScope.
    if(options.backend!=="wasm" && model && typeof SharedWorker==="function" && url.searchParams.get("profile")!=="1" && !options.buildShard){
      // A chat limit and a system prompt do not change device resources.
      options.maxTokens??=Number(url.searchParams.get("maxTokens")??128);
      url.searchParams.delete("maxTokens");
      url.searchParams.sort();
      const worker=new SharedWorker(url,{type:"module",name:"Nano v3 "+model});
      this.shared=worker;
      endpoint=worker.port;
    }else{
      endpoint=new Worker(url,{type:"module",name:"Nanit model loader"});
    }
    this.worker=endpoint;
    (this.shared??endpoint).onerror=event=>{
      if(this.worker===endpoint)emit({type:"ERROR",message:event.message||"Nanit worker failed. Check the browser console."});
    };
    endpoint.onmessage=event=>{
      if (this.worker !== endpoint) return;
      const data=event.data;
      if(data.type==="ERROR" && !data.requestId && data.canFallback && options.backend==="auto"){
        // A shared GPU worker cannot start wllama's nested CPU workers.
        // Retry once in a dedicated worker and keep that choice on resume.
        const source=this.source;
        this.disconnect();
        source.options={...options,backend:"wasm"};
        source.fallbackReason=data.message;
        emit({type:"PROGRESS",phase:"fallback",backend:"WASM CPU",
          message:"WebGPU unavailable. Loading on CPU…",reason:data.message});
        if(this.source===source)this.resume();
        return;
      }
      if(this.source?.fallbackReason && (data.type==="NANO_GRAPH_READY"||data.type==="ERROR"))
        data.fallbackReason=this.source.fallbackReason;
      if (data.type !== "DEVICE_LOST") return emit(data);
      this.disconnect();
      const now = performance.now();
      if (now-this.lastRecovery < 30000 || options.buildShard) {
        emit({type:"ERROR",message:"GPU unavailable after recovery. "+event.data.message});
        return;
      }
      this.lastRecovery = now;
      // Rebuild the model and KV arena, never replay a partially emitted request.
      emit({type:"SUSPENDED",message:"GPU device lost. Reloading Nanit."});
      this.resume();
    };
  }

  disconnect(){
    if(this.shared){
      this.worker.postMessage({type:"CLOSE"});
      // The worker closes the port after processing CLOSE.
      this.shared=null;
    }else this.worker?.terminate();
    this.worker=null;
  }

  /** @param {(event: WorkerEvent) => void} listener */
  subscribe(listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  loadFromUrl(url, options = {}) {
    url=new URL(url,globalThis.location.href).href;
    options={...options};
    this.select({ url, options });
  }

  loadFromFile(file, options = {}) {
    this.select({ file, options: { ...options } });
  }

  // Run on a dedicated browser worker at site build time. The caller
  // decides where to publish the Blob and its trusted descriptor.
  buildSystemShard(url,systemPrompt) {
    return new Promise((resolve,reject)=>{
      const off=this.subscribe(event=>{
        if(event.type==="ERROR"){off();reject(Error(event.message));}
        if(event.type==="NANO_GRAPH_READY"){
          off();
          if(!event.prefix?.shard)reject(Error("No prefix shard produced"));
          else resolve(event.prefix.shard);
        }
      });
      this.loadFromUrl(url,{systemPrompt,buildShard:true});
    });
  }

  run(messages, requestId, compacted=false, responseFormat, generationOptions) {
    this.worker.postMessage({ type: "RUN", messages, requestId, compacted, responseFormat, generationOptions });
  }

  newChat() {
    this.worker?.postMessage({type:"RESET_CHAT"});
  }

  cancel() {
    this.worker?.postMessage({ type: "CANCEL" });
  }

  dispose() {
    globalThis.document?.removeEventListener("visibilitychange", this.visibility);
    globalThis.removeEventListener?.("pagehide", this.suspend);
    globalThis.removeEventListener?.("pageshow", this.resume);
    this.source = null;
    this.disconnect();
    this.listeners.clear();
  }
}

/** Prepare cached GGUF ranges without allocating a GPU device. */
export function createPrefetchWorker() {
  const url = new URL("./prefetch.worker.js", import.meta.url);
  return new Worker(url, { type: "module", name: "Nanit prefetch" });
}
