// A dedicated database keeps model eviction separate from application data,
// saved conversations and the existing prefix cache.
export function openStorage() {
  return new Promise((resolve,reject) => {
    const request = indexedDB.open("friday-nano-v3",1);
    request.onupgradeneeded = () => {
      for (const name of ["models","parts","tuning"]) request.result.createObjectStore(name);
    };
    request.onerror = () => reject(request.error);
    request.onsuccess = () => {
      const db = request.result;
      db.onversionchange = () => db.close();
      resolve(db);
    };
  });
}

// Wait for commit, including quota checks, before reporting success.
export function transact(db, store, action, write = false) {
  return new Promise((resolve,reject) => {
    const tx = db.transaction(store, write ? "readwrite" : "readonly");
    tx.onabort = () => reject(tx.error ?? Error("Storage transaction aborted"));
    const request = action(tx.objectStore(store));
    tx.oncomplete = () => resolve(request.result);
  });
}

export async function digest(data) {
  const bytes = typeof data === "string" ? new TextEncoder().encode(data) : data;
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256",bytes));
  return Array.from(hash,b => b.toString(16).padStart(2,"0")).join("");
}
