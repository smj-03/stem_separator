import assert from "node:assert/strict";
import { afterEach, beforeEach, describe, it } from "node:test";

import { clearStemCache, pruneStemCache, readCachedStem, storeStem } from "./stemCache.ts";

class MemoryCache {
  private entries = new Map<string, Uint8Array>();
  onPut: (() => Promise<void>) | null = null;

  async match(url: string): Promise<Response | undefined> {
    const bytes = this.entries.get(url);
    return bytes ? new Response(new Uint8Array(bytes)) : undefined;
  }

  async put(url: string, res: Response): Promise<void> {
    const bytes = new Uint8Array(await res.arrayBuffer());
    if (this.onPut) await this.onPut();
    this.entries.set(url, bytes);
  }
}

class MemoryCacheStorage {
  stores = new Map<string, MemoryCache>();
  nextPutGate: Promise<void> | null = null;

  async open(name: string): Promise<MemoryCache> {
    let cache = this.stores.get(name);
    if (!cache) {
      cache = new MemoryCache();
      this.stores.set(name, cache);
    }
    if (this.nextPutGate) {
      const gate = this.nextPutGate;
      this.nextPutGate = null;
      cache.onPut = () => gate;
    }
    return cache;
  }

  async has(name: string): Promise<boolean> {
    return this.stores.has(name);
  }

  async keys(): Promise<string[]> {
    return [...this.stores.keys()];
  }

  async delete(name: string): Promise<boolean> {
    return this.stores.delete(name);
  }
}

class MemoryStorage {
  private map = new Map<string, string>();
  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }
  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }
}

describe("stemCache", () => {
  let cacheStorage: MemoryCacheStorage;
  let storage: MemoryStorage;
  const origCaches = globalThis.caches;
  const origLocalStorage = globalThis.localStorage;

  beforeEach(() => {
    cacheStorage = new MemoryCacheStorage();
    storage = new MemoryStorage();
    Object.defineProperty(globalThis, "caches", { value: cacheStorage, configurable: true });
    Object.defineProperty(globalThis, "localStorage", { value: storage, configurable: true });
  });

  afterEach(() => {
    Object.defineProperty(globalThis, "caches", { value: origCaches, configurable: true });
    Object.defineProperty(globalThis, "localStorage", {
      value: origLocalStorage,
      configurable: true,
    });
  });

  it("stores, reads, prunes and clears cached stems", async () => {
    const payload = new Uint8Array([1, 2, 3, 4]).buffer;
    await storeStem("job-1", "/api/jobs/job-1/stems/vocals", payload);
    await storeStem("job-2", "/api/jobs/job-2/stems/vocals", payload);

    const hit = await readCachedStem("job-1", "/api/jobs/job-1/stems/vocals");
    assert.ok(hit);
    assert.deepEqual([...new Uint8Array(hit)], [1, 2, 3, 4]);

    await pruneStemCache(["job-1"]);
    assert.ok(await readCachedStem("job-1", "/api/jobs/job-1/stems/vocals"));
    assert.equal(await readCachedStem("job-2", "/api/jobs/job-2/stems/vocals"), null);

    await clearStemCache();
    assert.equal(await readCachedStem("job-1", "/api/jobs/job-1/stems/vocals"), null);
  });

  it("does not resurrect a deleted job when storeStem finishes after pruneStemCache", async () => {
    let releasePut!: () => void;
    cacheStorage.nextPutGate = new Promise<void>((resolve) => {
      releasePut = resolve;
    });

    const payload = new Uint8Array([9, 8, 7]).buffer;
    const pendingStore = storeStem("deleted-job", "/api/jobs/deleted-job/stems/drums", payload);

    // Podczas trwającego zapisu zadanie znika z listy (usunięcie lub wylogowanie)
    await pruneStemCache(["other-job"]);
    releasePut();
    await pendingStore;

    assert.equal(await readCachedStem("deleted-job", "/api/jobs/deleted-job/stems/drums"), null);
    assert.deepEqual(await cacheStorage.keys(), []);
  });
});
