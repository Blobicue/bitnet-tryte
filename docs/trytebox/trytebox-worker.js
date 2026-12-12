// Zero-dependency Browser Web Worker for `trytebox` inside `bitnet-tryte`.
// Handles IndexedDB caching (SHA-256 verified), lazy Tier 2 loading (Python/SQLite/jq/Git),
// auto-snapshot rollback, read-only /inputs mounting, and O(1) multi-agent VM forking.

import { TryteboxRuntime } from "./trytebox-runtime.js";

const IDB_NAME = "trytebox-cache-v1";
const IDB_STORE = "blobs";

let runtime = null;
let tier2Url = null;
let tier2Sha256 = null;
let tier2Loading = null;

function openCacheDb() {
  if (typeof indexedDB === "undefined") return Promise.resolve(null);
  return new Promise((resolve) => {
    let settled = false;
    const done = (val) => {
      if (!settled) {
        settled = true;
        resolve(val);
      }
    };
    const timer = setTimeout(() => done(null), 2000);
    try {
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains(IDB_STORE)) {
          req.result.createObjectStore(IDB_STORE);
        }
      };
      req.onsuccess = () => {
        clearTimeout(timer);
        done(req.result);
      };
      req.onerror = () => {
        clearTimeout(timer);
        done(null);
      };
      req.onblocked = () => {
        clearTimeout(timer);
        done(null);
      };
    } catch (_) {
      clearTimeout(timer);
      done(null);
    }
  });
}

async function idbGet(key) {
  const db = await openCacheDb();
  if (!db) return null;
  return new Promise((resolve) => {
    let settled = false;
    const done = (val) => {
      if (!settled) {
        settled = true;
        try { db.close(); } catch (_) {}
        resolve(val);
      }
    };
    try {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => done(req.result || null);
      req.onerror = () => done(null);
      tx.onabort = () => done(null);
    } catch (_) {
      done(null);
    }
  });
}

async function idbPut(key, value) {
  const db = await openCacheDb();
  if (!db) return;
  await new Promise((resolve) => {
    let settled = false;
    const done = () => {
      if (!settled) {
        settled = true;
        try { db.close(); } catch (_) {}
        resolve();
      }
    };
    try {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).put(value, key);
      tx.oncomplete = () => done();
      tx.onerror = () => done();
      tx.onabort = () => done();
    } catch (_) {
      done();
    }
  });
}

async function sha256Hex(u8) {
  const buf = await crypto.subtle.digest("SHA-256", u8);
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function fetchCached(url, expectedSha256, label) {
  // Only cache content-addressed SHA-256 blobs in IndexedDB so unpinned updates never go stale!
  const cacheKey = expectedSha256 ? `sha256:${expectedSha256}` : null;
  if (cacheKey) {
    const cached = await idbGet(cacheKey);
    if (cached instanceof Uint8Array || cached instanceof ArrayBuffer) {
      const u8 = cached instanceof Uint8Array ? cached : new Uint8Array(cached);
      postProgress(label, "cache-hit", u8.length, u8.length);
      return u8;
    }
  }
  postProgress(label, "downloading", 0, 0);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${label} (${url}): HTTP ${res.status}`);
  const u8 = new Uint8Array(await res.arrayBuffer());
  if (expectedSha256) {
    const actual = await sha256Hex(u8);
    if (actual !== expectedSha256) {
      throw new Error(`SHA-256 mismatch for ${label}: expected ${expectedSha256}, got ${actual}`);
    }
  }
  if (cacheKey) {
    await idbPut(cacheKey, u8);
  }
  postProgress(label, "ready", u8.length, u8.length);
  return u8;
}

function postProgress(stage, status, loaded, total) {
  if (typeof self !== "undefined" && typeof self.postMessage === "function") {
    self.postMessage({ type: "progress", stage, status, loaded, total });
  }
}

async function ensureTier2(vmId) {
  if (runtime.tier2Loaded && runtime.hasPath("/usr/bin/python3", vmId)) return false;
  if (!tier2Url) throw new Error("Tier 2 layer URL not configured in init()");
  if (!tier2Loading) {
    tier2Loading = (async () => {
      try {
        const bytes = await fetchCached(tier2Url, tier2Sha256, "tier2");
        const n = runtime.loadRootfsLayer(bytes, vmId);
        runtime.tier2Loaded = true;
        return n;
      } catch (err) {
        tier2Loading = null;
        throw err;
      }
    })();
  }
  await tier2Loading;
  // Re-apply if a previous rollback reverted this VM's VFS before Tier 2 was loaded
  if (!runtime.hasPath("/usr/bin/python3", vmId)) {
    const bytes = await fetchCached(tier2Url, tier2Sha256, "tier2");
    runtime.loadRootfsLayer(bytes, vmId);
    runtime.tier2Loaded = true;
  }
  return true;
}

export async function handleRpc(op, payload = {}) {
  if (op !== "init" && !runtime) {
    throw new Error("trytebox VM not initialized — call init() first");
  }
  switch (op) {
    case "init": {
      const {
        wasmUrl,
        wasmBytes,
        wasmSha256,
        baseUrl,
        baseBytes,
        baseSha256,
        tier2Url: t2Url,
        tier2Sha256: t2Sha,
        ramMb = 128,
        seed = 0x2026cafe,
        deterministic = true,
      } = payload;
      tier2Url = t2Url || null;
      tier2Sha256 = t2Sha || null;
      tier2Loading = null;

      const wBytes = wasmBytes
        ? new Uint8Array(wasmBytes)
        : await fetchCached(wasmUrl, wasmSha256 || null, "wasm");
      runtime = await TryteboxRuntime.fromBytes(wBytes);
      const vmId = runtime.createVm({ ramMb, seed, deterministic });

      const bBytes = baseBytes
        ? new Uint8Array(baseBytes)
        : await fetchCached(baseUrl, baseSha256, "base");
      const baseEntries = runtime.loadRootfsLayer(bBytes, vmId);
      const baseSnapId = runtime.markBaselineSnapshot(vmId);
      return {
        vmId,
        baseEntries,
        baseSnapId,
        fs_root: runtime.merkleRoot("/", vmId),
        tier2Loaded: false,
      };
    }

    case "load_tier2": {
      if (payload.tier2Bytes) {
        const n = runtime.loadRootfsLayer(new Uint8Array(payload.tier2Bytes), payload.vmId);
        runtime.tier2Loaded = true;
        return { loaded: true, entries: n, fs_root: runtime.merkleRoot("/", payload.vmId) };
      }
      await ensureTier2(payload.vmId);
      return { loaded: true, fs_root: runtime.merkleRoot("/", payload.vmId) };
    }

    case "mount_inputs":
      return {
        mounted: runtime.mountInputs(payload.files || {}, payload.vmId, {
          replace: !!payload.replace,
        }),
      };

    case "shell_exec": {
      // Auto-load Tier 2 lazily if the command invokes python3, git, sqlite3, or jq!
      if (tier2Url && /\b(python3?|sqlite3|jq|git)\b/.test(payload.command || "")) {
        await ensureTier2(payload.vmId);
      }
      return runtime.shellExec(payload.command, payload);
    }

    case "python_exec": {
      if (tier2Url) {
        await ensureTier2(payload.vmId);
      }
      return runtime.pythonExec(payload.code, payload);
    }

    case "fs_read":
      return {
        path: payload.path,
        content: runtime.fsRead(payload.path, payload),
      };

    case "fs_write":
      return runtime.fsWrite(payload.path, payload.content, payload);

    case "fs_list":
      return { dir: payload.dir || "/workspace", entries: runtime.fsList(payload.dir, payload.vmId) };

    case "fs_diff":
      return {
        prefix: payload.prefix || "/workspace",
        changes: runtime.fsDiff(payload.sinceSnapId, payload.prefix, payload.vmId),
      };

    case "export_workspace_tar": {
      const tar = runtime.exportWorkspaceTar(payload.prefix || "/workspace", payload.sinceSnapId || 0, payload.vmId);
      return { tar };
    }

    case "vm_rollback":
      return runtime.rollback(payload.steps || 1, payload.vmId);

    case "checkpoint_create":
      return runtime.checkpointCreate(payload.name, payload.vmId);

    case "checkpoint_restore":
      return runtime.checkpointRestore(payload.name, payload.vmId);

    case "fork_vm":
      return { vmId: runtime.forkVm(payload.vmId) };

    case "destroy_vm":
      return { destroyed: runtime.destroyVm(payload.vmId) };

    default:
      throw new Error(`Unknown trytebox worker op: ${op}`);
  }
}

if (typeof self !== "undefined" && typeof self.onmessage !== "undefined") {
  self.onmessage = async (ev) => {
    const { id, op, payload } = ev.data || {};
    try {
      const result = await handleRpc(op, payload);
      const transfer = result && result.tar instanceof Uint8Array ? [result.tar.buffer] : [];
      self.postMessage({ id, ok: true, result }, transfer);
    } catch (err) {
      self.postMessage({ id, ok: false, error: err instanceof Error ? err.message : String(err) });
    }
  };
}
