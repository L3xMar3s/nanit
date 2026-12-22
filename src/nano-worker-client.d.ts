export type WorkerEvent =
  | import("./index.js").Model
  | { type: "SUSPENDED"; message: string }
  | { type: "PROGRESS"; phase: string; completedBytes?: number; totalBytes?: number; message?: string; downloadedBytes?: number; reusedBytes?: number; uploadedBytes?: number }
  | { type: "READY"; modelPath: string; modelName: string; payloadBytes: number; shardCount: number; cache: "created" | "reused"; backend: string; runtime: string }
  | { type: "TOKEN"; requestId: string; text: string; firstTokenMs?: number }
  | { type: "METRICS"; requestId: string; tokenCount: number; streamedChunks: number; tokensPerSecond: number; firstTokenMs: number; elapsedMs: number }
  | { type: "DONE"; requestId: string; tokenCount: number; tokensPerSecond: number; firstTokenMs: number | null; decodeMs: number; totalMs: number }
  | { type: "ERROR"; requestId?: string; message: string };

export declare class NanoWorkerClient {
  constructor(workerUrl?: string | URL, options?: { releaseOnHidden?: boolean });
  subscribe(listener: (event: WorkerEvent) => void): () => void;
  loadFromUrl(url: string, options?: Parameters<import("./index.js").Loader["load"]>[1]): void;
  loadFromFile(file: Blob, options?: Parameters<import("./index.js").Loader["load"]>[1]): void;
  run(messages: Array<{ role: "user" | "assistant" | "system"; content: string }>, requestId: string): void;
  cancel(): void;
  dispose(): void;
}

export declare function createPrefetchWorker(): Worker;
