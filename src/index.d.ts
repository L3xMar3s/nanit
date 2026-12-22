export interface Model {
  type: "NANO_GRAPH_READY";
  architecture: string;
  sourceFormat?: "nano" | "gguf";
  backend?: "WebGPU" | "WASM CPU";
  fallbackReason?: string;
  toolFormat: "chatml" | null;
  modelName: string;
  instance?: string;
  cache: "direct" | "shared-load" | "shared-reuse";
  warmupMs: number;
  storage?: {version: string; persistent: boolean; offline: boolean; downloadedBytes: number; reusedBytes: number; reason?: string};
  diagnostics?: {
    tuning?: Record<string,{selected:boolean;parity?:boolean;baseMs?:number;candidateMs?:number;reason?:string;
      cols?:number;rows?:number;mode?:string;fused?:boolean;calibrationMs?:number;
      packedBytes?:number;packMs?:number;tests?:{name:string;parity?:boolean;ms?:number;reason?:string}[]}> | null;
    expertPool?: {slots:number;layerSlots?:number[];diversity?:number[];gpuMiB:number;ramMiB:number;expertBytes:number;fixedBytes:number};
    threads?:number; cachePrompt?:boolean; batchSize?:number;
    stream?: {reads:number;bytes:number;waitMs:number;prepareMs:number;flushes:number;uploadWaitMs:number;peakPendingBytes:number};
    format: string; ffWidth?: number; ffWidths?: number[];
    width?: number; layers?: number; heads?: number; kv?: number; tied?: boolean; recurrentLayers?: number;
    payloadBytes: number; bytes?: number; codecs?: string[];
    adapterCount?: number; dispatches?: number; burst?: number; context: number;
  };
  gpuPlan: null | {
    format: "fp16" | "q8";
    quantization: {requested:"auto"|"fp16"|"q8"; kv:"fp16"|"q8"; weights:"A4B128"; fallback?:string};
    memory: {budgetBytes:number; estimateBytes:number; weightBytes:number; scratchBytes:number; reserveBytes:number; attempt:number; contextLimited:boolean};
    tuning?: {source:"cached" | "measured" | "fallback"; reason?:string; samples:{dotThreads:number;argmaxThreads:number;ms:number}[]};
    dotThreads: number; argmaxThreads: number;
    slotCount: number; commandCount: number;
    headSize: number; queryWidth: number; kvWidth: number;
    heads: number; kv: number; hidden: number; ffn: number; layers: number;
    normalizeQK: boolean; ropeLayout: "adjacent" | "neox";
    activationType: "f16" | "f32"; attention: "flash" | "tiled";
    batch: number; context: number; nativeContext: number; kvBytes: number;
  };
}
export interface Message {
  role: "user" | "assistant" | "system";
  content: string;
  context?: string;
}
export type ResponseFormat = {type:"text" | "json_object"} | {type:"json_schema"; schema:Record<string,unknown>};
export interface Result {
  gpuStages?: Record<string,number>[];
  expertCache?: {ledWindow?:{startup:number;lookahead:number;windows:number;cycles:number;replays:number;replayedTokens:number;changedTokens:number;checkpointBytes:number};window?:{prefetch?:{slots:number;requested:number;needed:number;predicted:number;ready:number;used:number;errors:number;readBytes:number;uploadBytes:number};threshold?:number;skipped?:number;triggers?:Record<string,number>;checks?:{token:number;reason:string;gap:number;correctedToken?:number}[];overlap:number;lookahead:number;windows:number;drafted:number;verified:number;matched:number;corrections:number;replayedInputs:number;groups:number;discarded:number;checkpointBytes:number;eosVerified:boolean};verification?:{restarted:boolean;period?:number;draftTokens:number;draftMs?:number;firstReplayToken?:number};refinement?:{firstReplayToken?:number;replays:number;stale:number;nonzero:number;energy:number;ageTokens:number};correction?:{checks:number;applied:number;experts:number;prepareMs:number;readbackMs:number;layers:Record<number,number>};rollback?:{windows:number;restores:number;discardedLayers:number;validated:number;missing:number;routeBytes:number;groups:number;writes:number;ramHitBytes:number;prefetched:number;span:number;hits:number;loadMs:number;graphAndMapMs:number;uploadBytes:number;readBytes:number;undoBytes:number};mode:"full"|"layer-prefill"|"same-prefix"|"dynamic"|"exact"|"rollback"|"selective";predictor?:{geometry?:boolean;evaluated?:number;excluded?:number;outsideTop?:number;outsideHits?:number;outsideChecked?:number;pretrained:boolean;updates:number;predictions:number;hits:number;actions:number[]};decodeSteps?:number;chunk?:number;batches?:number;slots:number;reused?:number;changed?:number;
    refresh?:{samples:number;requested:number;applied:number;checked:number;useful:number;errors:number;
      readBytes:number;uploadBytes:number;routerBytes:number;topHits:number;topTotal:number};
    readBytes?:number;ramHitBytes?:number;uploadBytes?:number;ramBytes?:number;prepareMs?:number;routerReads?:number};
  json?: unknown;
  text: string;
  tokenIds: number[];
  tokenIdSource?: "retokenized";
  reusedTokens?: number;
  burstSize?: number;
  totalMs?: number;
  decodeMs?: number;
  promptTokenCount?: number;
  tokenCount: number;
  firstTokenMs: number | null;
  tokensPerSecond: number;
  stopReason: string;
  lastStopTokenId: number | null;
}
export interface Tool {
  type: "function";
  function: { name: string; description: string; parameters: Record<string, unknown> };
}
export interface Loader {
  readonly model: Model | null | undefined;
  load(url: string | URL | Blob, options?: { releaseOnHidden?: boolean; format?: "gguf" | "nano"; backend?: "auto" | "webgpu" | "wasm"; cpuThreads?: number; cpuCache?: boolean; wasmBase?: string; architecture?: "qwen35"; lora?: boolean; burst?: 1 | 4 | 8; systemPrompt?: string; maxTokens?: number; modelCache?: boolean | "offline"; cacheBudgetMiB?: number; gpuBudgetMiB?: number; moe?: { verify?: "always" | "onRepeat" | "window" | "selective" | "ledWindow"; margin?: number; prefetch?: boolean; asyncRefine?: boolean; residualCorrection?: boolean; gpuMiB?: number; ramMiB?: number; routing?: "prefix" | "dynamic" | "exact" | "rollback"; predictor?: "dqn" | "dqn-pretrained" | "dqn-teacher" | "geometry" }; autotune?: boolean; profileStages?: boolean; context?: number; quantization?: "auto" | "fp16" | "q8" }): Promise<Model>;
  chat(messages: Message[], options?: { temperature?:number; topP?:number; topK?:number; seed?:number; maxTokens?:number; burstSize?:1|4|8; manageHistory?:boolean; tools?: Tool[]; responseFormat?:ResponseFormat }): Promise<Result>;
  cancel(): void;
  dispose(): void;
}
export function createLoader(options?: {
  workerUrl?: string | URL;
  /** Release the model when hidden and reload on return. Defaults to true. */
  releaseOnHidden?: boolean;
  onEvent?: (event: { type: string; text?: string; message?: string; requestId?: string; phase?: string; completedBytes?: number; totalBytes?: number; downloadedBytes?: number; reusedBytes?: number; uploadedBytes?: number; completed?: number; total?: number; tokenCount?:number; firstTokenMs?:number|null; decodeMs?:number; backend?:string }) => void;
}): Loader;

/** Persisted GGUF ranges only. Does not release active models. */
export const modelCache: {
  inspect(url?:string|URL):Promise<{bytes:number; ranges:number; entries:number}>;
  remove(url:string|URL):Promise<boolean>;
  clear():Promise<number>;
};
