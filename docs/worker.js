// Zero-dependency Web Worker for bitnet-tryte WASM simd128 streaming LLM chat & IndexedDB cache.
'use strict';

const PRESETS = {
  'smollm2-135m': {
    name: 'SmolLM2-135M-Instruct (Q4_K_M)',
    sizeMB: 105.5,
    url: 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf',
  },
  'qwen25-05b': {
    name: 'Qwen2.5-0.5B-Instruct (Q4_K_M)',
    sizeMB: 491.4,
    url: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf',
  },
};

const DB_NAME = 'bitnet-tryte-gguf-v1';
const STORE_NAME = 'models';
const td = new TextDecoder();
const te = new TextEncoder();

let wasm = null;
let abortRequested = false;
let generating = false;

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(STORE_NAME)) {
        req.result.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function idbGet(key) {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  } catch (_) {
    return null;
  }
}

async function idbPut(key, bytes) {
  try {
    const db = await openDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).put(bytes, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (_) {
    // Ignore storage quota errors cleanly; model still runs in RAM.
  }
}

async function idbKeys() {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAllKeys();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
    });
  } catch (_) {
    return [];
  }
}

async function idbClear() {
  try {
    const db = await openDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (_) {}
}

function readResultJson() {
  const ptr = wasm.wasm_result_ptr();
  const len = wasm.wasm_result_len();
  const bytes = new Uint8Array(wasm.memory.buffer, ptr, len);
  return JSON.parse(td.decode(bytes));
}

function withWasmBytes(uint8, fn) {
  const ptr = wasm.wasm_alloc(uint8.length);
  new Uint8Array(wasm.memory.buffer, ptr, uint8.length).set(uint8);
  try {
    return fn(ptr, uint8.length);
  } finally {
    wasm.wasm_free(ptr, uint8.length);
  }
}

async function initWasm() {
  if (wasm) return;
  const resp = await fetch('./bitnet_tryte.wasm');
  let inst;
  if (WebAssembly.instantiateStreaming) {
    try {
      inst = (await WebAssembly.instantiateStreaming(resp.clone(), {})).instance;
    } catch (_) {
      inst = (await WebAssembly.instantiate(await resp.arrayBuffer(), {})).instance;
    }
  } else {
    inst = (await WebAssembly.instantiate(await resp.arrayBuffer(), {})).instance;
  }
  wasm = inst.exports;
  wasm.wasm_info();
  const info = readResultJson();
  const cachedKeys = await idbKeys();
  self.postMessage({ type: 'ready', info, cachedKeys });
}

async function fetchWithProgress(url, fallbackBytes) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching model`);
  const total = Number(resp.headers.get('content-length')) || fallbackBytes;
  const reader = resp.body.getReader();
  const out = new Uint8Array(total);
  let loaded = 0;
  let lastEmit = 0;
  const chunks = [];
  let overflow = false;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (!overflow && loaded + value.byteLength <= out.byteLength) {
      out.set(value, loaded);
    } else {
      if (!overflow && loaded > 0) {
        chunks.push(out.slice(0, loaded));
      }
      overflow = true;
      chunks.push(value);
    }
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastEmit > 100 || loaded >= total) {
      lastEmit = now;
      self.postMessage({
        type: 'progress',
        stage: 'downloading',
        loaded,
        total,
        pct: Math.min(100, (100 * loaded) / Math.max(total, 1)),
      });
    }
  }
  if (!overflow) {
    return loaded === out.byteLength ? out : out.subarray(0, loaded);
  }
  const merged = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  return merged;
}

async function loadPreset(id) {
  const preset = PRESETS[id];
  if (!preset) throw new Error('Unknown preset: ' + id);
  abortRequested = true;
  await initWasm();
  wasm.wasm_unload_model();

  let bytes = await idbGet(id);
  let fromCache = true;
  if (!bytes) {
    fromCache = false;
    self.postMessage({ type: 'progress', stage: 'downloading', loaded: 0, total: Math.round(preset.sizeMB * 1048576), pct: 0 });
    bytes = await fetchWithProgress(preset.url, Math.round(preset.sizeMB * 1048576));
    self.postMessage({ type: 'progress', stage: 'caching', loaded: bytes.byteLength, total: bytes.byteLength, pct: 100 });
    await idbPut(id, bytes);
  }
  self.postMessage({ type: 'progress', stage: 'compiling', loaded: bytes.byteLength, total: bytes.byteLength, pct: 100 });
  const t0 = performance.now();
  withWasmBytes(bytes, (p, n) => wasm.wasm_load_gguf_bytes(p, n));
  const res = readResultJson();
  const loadMs = performance.now() - t0;
  if (res.error) throw new Error(res.error);
  const cachedKeys = await idbKeys();
  self.postMessage({ type: 'loaded', id, label: preset.name, model: res, loadMs, fromCache, cachedKeys });
}

async function loadDemo() {
  abortRequested = true;
  await initWasm();
  wasm.wasm_unload_model();
  const t0 = performance.now();
  wasm.wasm_load_demo_gguf();
  const res = readResultJson();
  const loadMs = performance.now() - t0;
  if (res.error) throw new Error(res.error);
  const cachedKeys = await idbKeys();
  self.postMessage({ type: 'loaded', id: 'demo-tq1', label: 'Built-In TQ1_0 BitNet Demo', model: res, loadMs, fromCache: true, cachedKeys });
}

async function loadLocalFile(name, fileSize, headerBytes, fullBytes) {
  await initWasm();
  const t0 = performance.now();
  withWasmBytes(new Uint8Array(headerBytes), (p, n) => wasm.wasm_inspect_gguf_header(p, n));
  const summary = readResultJson();
  const hdrMs = performance.now() - t0;
  if (summary.error) throw new Error(summary.error);
  self.postMessage({ type: 'inspected', name, fileSize, summary, hdrMs });

  if (fullBytes) {
    abortRequested = true;
    wasm.wasm_unload_model();
    self.postMessage({ type: 'progress', stage: 'compiling', loaded: fileSize, total: fileSize, pct: 100 });
    const tl = performance.now();
    withWasmBytes(new Uint8Array(fullBytes), (p, n) => wasm.wasm_load_gguf_bytes(p, n));
    const res = readResultJson();
    const loadMs = performance.now() - tl;
    if (res.error) throw new Error(res.error);
    const cachedKeys = await idbKeys();
    self.postMessage({ type: 'loaded', id: 'local', label: name, model: res, loadMs, fromCache: true, cachedKeys });
  }
}

function startChat(msg) {
  if (!wasm) {
    self.postMessage({ type: 'error', error: 'WASM not initialized' });
    return;
  }
  abortRequested = false;
  generating = true;
  const parts = [msg.system || ''];
  for (const pair of (msg.history || [])) {
    parts.push(`${pair[0]}\x1f${pair[1]}`);
  }
  parts.push(msg.user || '');
  const payload = msg.rawPrompt ? (msg.user || '') : parts.join('\x1e');
  const payloadBytes = te.encode(payload);

  const tPre = performance.now();
  withWasmBytes(payloadBytes, (p, n) =>
    wasm.wasm_chat_begin_turns(p, n, msg.maxTokens || 128, msg.temp ?? 0.2, msg.seed || 42)
  );
  const pre = readResultJson();
  const prefillMs = performance.now() - tPre;
  if (pre.error) {
    generating = false;
    self.postMessage({ type: 'error', error: pre.error });
    return;
  }
  self.postMessage({ type: 'prefill', ...pre, prefillMs });
  if (pre.done) {
    generating = false;
    self.postMessage({ type: 'done', generated: 0, decodeMs: 0, decodeTps: 0, kvBytes: pre.kv_bytes, stopped: false });
    return;
  }

  const tDec = performance.now();
  let generated = 0;
  let lastKv = pre.kv_bytes;

  function stepOnce() {
    if (abortRequested) {
      generating = false;
      const decodeMs = performance.now() - tDec;
      const decodeTps = generated > 1 ? ((generated - 1) / Math.max(decodeMs / 1000, 1e-6)) : (generated / Math.max(decodeMs / 1000, 1e-6));
      self.postMessage({ type: 'done', generated, decodeMs, decodeTps, kvBytes: lastKv, stopped: true });
      return;
    }
    wasm.wasm_chat_step();
    const st = readResultJson();
    if (st.error) {
      generating = false;
      self.postMessage({ type: 'error', error: st.error });
      return;
    }
    if (st.done) {
      generating = false;
      const decodeMs = performance.now() - tDec;
      const decodeTps = generated > 1 ? ((generated - 1) / Math.max(decodeMs / 1000, 1e-6)) : (generated / Math.max(decodeMs / 1000, 1e-6));
      self.postMessage({ type: 'done', generated, decodeMs, decodeTps, kvBytes: st.kv_bytes || lastKv, stopped: false });
      return;
    }
    generated = st.generated || (generated + 1);
    lastKv = st.kv_bytes || lastKv;
    const decodeMs = performance.now() - tDec;
    const decodeTps = generated > 1 ? ((generated - 1) / Math.max(decodeMs / 1000, 1e-6)) : 0;
    self.postMessage({ type: 'token', token: st.token, generated, decodeTps, kvBytes: lastKv });
    if (st.finished_after) {
      generating = false;
      self.postMessage({ type: 'done', generated, decodeMs, decodeTps, kvBytes: lastKv, stopped: false });
      return;
    }
    setTimeout(stepOnce, 0);
  }
  setTimeout(stepOnce, 0);
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  try {
    if (msg.type === 'init') {
      await initWasm();
    } else if (msg.type === 'load_preset') {
      await loadPreset(msg.id);
    } else if (msg.type === 'load_demo') {
      await loadDemo();
    } else if (msg.type === 'load_file') {
      await loadLocalFile(msg.name, msg.fileSize, msg.headerBytes, msg.fullBytes);
    } else if (msg.type === 'chat') {
      if (!generating) startChat(msg);
    } else if (msg.type === 'stop') {
      abortRequested = true;
    } else if (msg.type === 'reset') {
      abortRequested = true;
      if (wasm) wasm.wasm_chat_reset();
      self.postMessage({ type: 'reset_ok' });
    } else if (msg.type === 'clear_cache') {
      await idbClear();
      const cachedKeys = await idbKeys();
      self.postMessage({ type: 'cache_cleared', cachedKeys });
    }
  } catch (err) {
    generating = false;
    self.postMessage({ type: 'error', error: String(err && err.message ? err.message : err) });
  }
};
