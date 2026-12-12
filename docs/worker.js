// Zero-dependency Web Worker for bitnet-tryte Full-Model WebGPU WGSL + WASM simd128 LLM chat & IndexedDB cache (v0.9.0).
'use strict';

importScripts('./webgpu_llm.js');
importScripts('./multicore_wasm_llm.js');

const PRESETS = {
  'smolvlm-256m': {
    name: 'HuggingFace SmolVLM-256M-Instruct (Vision VLM + mmproj)',
    sizeMB: 166.9,
    url: 'https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/SmolVLM-256M-Instruct-Q8_0.gguf',
    mmprojKey: 'smolvlm-256m-mmproj',
    mmprojMB: 99.0,
    mmprojUrl: 'https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf',
  },
  'smolvlm-500m': {
    name: 'HuggingFace SmolVLM-500M-Instruct (500M Vision VLM + mmproj)',
    sizeMB: 417.0,
    url: 'https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/SmolVLM-500M-Instruct-Q8_0.gguf',
    mmprojKey: 'smolvlm-500m-mmproj',
    mmprojMB: 103.7,
    mmprojUrl: 'https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf',
  },
  'smollm2-135m': {
    name: 'SmolLM2-135M-Instruct (Q4_K_M)',
    sizeMB: 105.5,
    url: 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf',
  },
  'gemma-3-270m': {
    name: 'Google Gemma-3-270M-IT (Q4_K_M, GeGLU + QK-Norm)',
    sizeMB: 241.4,
    url: 'https://huggingface.co/bartowski/google_gemma-3-270m-it-GGUF/resolve/main/google_gemma-3-270m-it-Q4_K_M.gguf',
  },
  'smollm2-360m': {
    name: 'SmolLM2-360M-Instruct (Q4_K_M)',
    sizeMB: 258.1,
    url: 'https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf',
  },
  'qwen3-06b-q2k': {
    name: 'Alibaba Qwen3-0.6B (Q2_K, Ultra-Fast Thinking)',
    sizeMB: 283.0,
    url: 'https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q2_K.gguf',
  },
  'danube3-500m': {
    name: 'H2O-Danube3-500M-Chat (Q4_K_M, Llama)',
    sizeMB: 303.2,
    url: 'https://huggingface.co/bartowski/h2o-danube3-500m-chat-GGUF/resolve/main/h2o-danube3-500m-chat-Q4_K_M.gguf',
  },
  'qwen25-05b-q2k': {
    name: 'Qwen2.5-0.5B-Instruct (Q2_K, Edge)',
    sizeMB: 323.0,
    url: 'https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q2_K.gguf',
  },
  'bitnet-large-07b': {
    name: '1bitLLM BitNet-b1.58-Large (0.7B, Q4_K_M Base Completion)',
    sizeMB: 430.0,
    rawCompletion: true,
    url: 'https://huggingface.co/RichardErkhov/1bitLLM_-_bitnet_b1_58-large-gguf/resolve/main/bitnet_b1_58-large.Q4_K_M.gguf',
  },
  'tinyllama-q2k': {
    name: 'TinyLlama-1.1B-Chat (Q2_K, 1.1B)',
    sizeMB: 460.7,
    url: 'https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q2_K.gguf',
  },
  'qwen3-06b': {
    name: 'Alibaba Qwen3-0.6B (Q4_K_M, Thinking + QK-Norm)',
    sizeMB: 462.0,
    url: 'https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF/resolve/main/Qwen_Qwen3-0.6B-Q4_K_M.gguf',
  },
  'qwen25-coder-05b': {
    name: 'Qwen2.5-Coder-0.5B-Instruct (Q4_K_M, Coding)',
    sizeMB: 468.6,
    url: 'https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf',
  },
  'qwen25-05b': {
    name: 'Qwen2.5-0.5B-Instruct (Q4_K_M)',
    sizeMB: 491.4,
    url: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf',
  },
  'granite-moe-400m': {
    name: 'IBM Granite-3.1-1B-A400M (Q2_K, 400M Active Sparse MoE)',
    sizeMB: 489.0,
    url: 'https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF/resolve/main/granite-3.1-1b-a400m-instruct-Q2_K.gguf',
  },
  'llama-32-1b-q2k': {
    name: 'Meta Llama-3.2-1B-Instruct (Q2_K, 1.24B)',
    sizeMB: 554.0,
    url: 'https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q2_K.gguf',
  },
  'dolphin-30-1b-q2k': {
    name: 'Dolphin 3.0 Llama-3.2-1B (Q2_K, Uncensored)',
    sizeMB: 554.0,
    url: 'https://huggingface.co/bartowski/Dolphin3.0-Llama3.2-1B-GGUF/resolve/main/Dolphin3.0-Llama3.2-1B-Q2_K.gguf',
  },
  'olmo-2-1b-q2k': {
    name: 'AllenAI OLMo-2-0425-1B-Instruct (Q2_K, Post-Norm)',
    sizeMB: 604.0,
    url: 'https://huggingface.co/unsloth/OLMo-2-0425-1B-Instruct-GGUF/resolve/main/OLMo-2-0425-1B-Instruct-Q2_K.gguf',
  },
  'gemma-3-1b-q2k': {
    name: 'Google Gemma-3-1B-IT (Q2_K, Browser 1B)',
    sizeMB: 658.0,
    url: 'https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q2_K.gguf',
  },
  'gemma-3-1b': {
    name: 'Google Gemma-3-1B-IT (Q4_K_M — WebGPU Q4_32)',
    sizeMB: 806.0,
    url: 'https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf',
  },
  'llama-32-1b': {
    name: 'Meta Llama-3.2-1B-Instruct (Q4_K_M — WebGPU Q4_32)',
    sizeMB: 808.0,
    url: 'https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf',
  },
  'deepseek-coder-13b': {
    name: 'DeepSeek-Coder-1.3B-Instruct (Q4_K_M — WebGPU Q4_32)',
    sizeMB: 833.0,
    url: 'https://huggingface.co/TheBloke/deepseek-coder-1.3b-instruct-GGUF/resolve/main/deepseek-coder-1.3b-instruct.Q4_K_M.gguf',
  },
  'olmo-2-1b': {
    name: 'AllenAI OLMo-2-0425-1B-Instruct (Q4_K_M — WebGPU Q4_32)',
    sizeMB: 892.0,
    url: 'https://huggingface.co/unsloth/OLMo-2-0425-1B-Instruct-GGUF/resolve/main/OLMo-2-0425-1B-Instruct-Q4_K_M.gguf',
  },
  'eurollm-17b': {
    name: 'EuroLLM-1.7B-Instruct (Q4_K_M, 35 EU Langs — WebGPU Q4_32)',
    sizeMB: 997.0,
    url: 'https://huggingface.co/mradermacher/EuroLLM-1.7B-Instruct-GGUF/resolve/main/EuroLLM-1.7B-Instruct.Q4_K_M.gguf',
  },
  'deepseek-r1-15b': {
    name: 'DeepSeek-R1-Distill-Qwen-1.5B (Q4_K_M — WebGPU Q4_32)',
    sizeMB: 1065.6,
    url: 'https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf',
  },
  'bitnet-2b': {
    name: 'Microsoft BitNet-b1.58-2B-4T (I2_S 1.58b — WebGPU Q4_32)',
    sizeMB: 1180.0,
    url: 'https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf',
  },
  'exaone-24b-q2k': {
    name: 'LG EXAONE-3.5-2.4B-Instruct (Q2_K — Streaming WebGPU)',
    sizeMB: 1045.7,
    url: 'https://huggingface.co/bartowski/EXAONE-3.5-2.4B-Instruct-GGUF/resolve/main/EXAONE-3.5-2.4B-Instruct-Q2_K.gguf',
  },
  'qwen3-17b': {
    name: 'Alibaba Qwen3-1.7B (Q4_K_M — Streaming WebGPU Q4_32)',
    sizeMB: 1223.0,
    url: 'https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF/resolve/main/Qwen_Qwen3-1.7B-Q4_K_M.gguf',
  },
  'smollm3-3b-q2k': {
    name: 'HuggingFace SmolLM3-3B (Q2_K NoPE — Streaming WebGPU)',
    sizeMB: 1195.2,
    url: 'https://huggingface.co/bartowski/HuggingFaceTB_SmolLM3-3B-GGUF/resolve/main/HuggingFaceTB_SmolLM3-3B-Q2_K.gguf',
  },
  'llama-32-3b-q2k': {
    name: 'Meta Llama-3.2-3B-Instruct (Q2_K 3.2B — Streaming WebGPU)',
    sizeMB: 1300.7,
    url: 'https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q2_K.gguf',
  },
};

function parseHfSpecJs(spec) {
  const s = (spec || '').trim();
  if (/^hf:/i.test(s)) {
    const rest = s.slice(3);
    const colon = rest.indexOf(':');
    if (colon <= 0) throw new Error('Use hf:<owner>/<repo>:<file.gguf>');
    const repo = rest.slice(0, colon).replace(/^\/+|\/+$/g, '');
    const file = rest.slice(colon + 1).replace(/^\/+/, '');
    if (!repo.includes('/') || !file) throw new Error('Use hf:<owner>/<repo>:<file.gguf>');
    return {
      url: `https://huggingface.co/${repo}/resolve/main/${file}`,
      label: file.split('/').pop() || file,
    };
  }
  if (/^https?:\/\//i.test(s)) {
    const clean = s.split('?')[0];
    return { url: s, label: clean.split('/').pop() || 'custom.gguf' };
  }
  throw new Error('Enter hf:<owner>/<repo>:<file.gguf> or a direct https://huggingface.co/.../*.gguf URL');
}

const DB_NAME = 'bitnet-tryte-gguf-v1';
const STORE_NAME = 'models';
const td = new TextDecoder();
const te = new TextEncoder();

let wasm = null;
let wasmModule = null;
let gpuProbe = null;
let gpuEngine = null;
let mtEngine = null;
let activeBackend = 'wasm';
let activeModelId = null;
let activeModelLabel = null;
let activeVisionInfo = null;
let gpuVision = null;
let whisperLoaded = false;
const WHISPER_TINY_URL = 'https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q8_0.bin';
const WHISPER_IDB_KEY = 'whisper-tiny-en-q8_0';
let activeLocalBytes = null;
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
    // Ignore storage quota errors cleanly; model still runs in RAM/VRAM.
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
  const ptr = wasm.wasm_result_ptr() >>> 0;
  const len = wasm.wasm_result_len() >>> 0;
  const bytes = new Uint8Array(wasm.memory.buffer, ptr, len);
  return JSON.parse(td.decode(bytes));
}

function withWasmBytes(uint8, fn) {
  const ptr = wasm.wasm_alloc(uint8.length) >>> 0;
  new Uint8Array(wasm.memory.buffer, ptr, uint8.length).set(uint8);
  try {
    return fn(ptr, uint8.length);
  } finally {
    wasm.wasm_free(ptr, uint8.length);
  }
}

function unloadAll() {
  if (gpuEngine) {
    gpuEngine.destroy();
    gpuEngine = null;
  }
  if (mtEngine) {
    mtEngine.dispose();
    mtEngine = null;
  }
  if (gpuVision) {
    gpuVision.destroy();
    gpuVision = null;
  }
  activeBackend = 'wasm';
  if (wasm) wasm.wasm_unload_model();
}

async function initWasm() {
  if (wasm) return;
  const resp = await fetch('./bitnet_tryte.wasm');
  let inst;
  if (WebAssembly.instantiateStreaming) {
    try {
      const out = await WebAssembly.instantiateStreaming(resp.clone(), {});
      wasmModule = out.module;
      inst = out.instance;
    } catch (_) {
      const buf = await resp.arrayBuffer();
      const out = await WebAssembly.instantiate(buf, {});
      wasmModule = out.module;
      inst = out.instance;
    }
  } else {
    const buf = await resp.arrayBuffer();
    const out = await WebAssembly.instantiate(buf, {});
    wasmModule = out.module;
    inst = out.instance;
  }
  wasm = inst.exports;
  wasm.wasm_info();
  const info = readResultJson();
  gpuProbe = await self.WebGpuLlmEngine.probe();
  const cachedKeys = await idbKeys();
  self.postMessage({
    type: 'ready',
    info,
    cachedKeys,
    coi: !!(self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined'),
    cores: (navigator && navigator.hardwareConcurrency) || 1,
    webgpu: {
      available: gpuProbe.available,
      adapterName: gpuProbe.adapterName || '',
      reason: gpuProbe.reason || '',
    },
  });
}

async function loadRawBytesWithStreaming(rawBytes, enginePref) {
  const pref = enginePref || 'auto';
  const wantGpu = (pref === 'webgpu' || pref === 'webgpu-q4' || pref === 'webgpu-q8' || pref === 'webgpu-f32kv') || (pref !== 'wasm' && pref !== 'wasm-mt' && gpuProbe && gpuProbe.available);
  const quantMode = pref === 'webgpu-q8' ? 'q8' : 'q4';
  const kvMode = pref === 'webgpu-f32kv' ? 'f32' : 'q8';
  if (wantGpu && gpuProbe && gpuProbe.available && wasm.wasm_stream_open_header) {
    try {
      gpuEngine = new self.WebGpuLlmEngine(gpuProbe.device, gpuProbe.adapterName);
      const gpuStats = await gpuEngine.loadFromStream(wasm, rawBytes, readResultJson, (li, total) => {
        if (li === 0 || li + 1 === total || li % 3 === 0) {
          self.postMessage({
            type: 'progress',
            stage: 'uploading_gpu',
            loaded: li + 1,
            total,
            pct: Math.min(100, (100 * (li + 1)) / Math.max(total, 1)),
          });
        }
      }, quantMode, kvMode);
      activeBackend = 'webgpu';
      const m = gpuEngine.meta;
      return {
        res: {
          loaded: true,
          arch: m.arch,
          name: m.name,
          layers: m.n_layers,
          d_model: m.d_model,
          n_heads: m.n_heads,
          n_kv_heads: m.n_kv_heads,
          d_ff: m.d_ff,
          vocab_size: m.vocab_size,
          tmac_kb: Math.round(gpuStats.vramBytes / 1024),
          emb_kb: 0,
          streamed: true,
        },
        backendInfo: {
          backend: 'webgpu',
          vramBytes: gpuStats.vramBytes,
          maxSeq: gpuStats.maxSeq,
          quantLabel: gpuStats.quantLabel || 'Q4_32',
          kvLabel: gpuStats.kvLabel || 'Q8',
          streamLoaded: true,
          adapterName: gpuProbe.adapterName,
          fallbackReason: '',
        },
      };
    } catch (err) {
      if (gpuEngine) {
        gpuEngine.destroy();
        gpuEngine = null;
      }
      if (pref.startsWith('webgpu')) throw err;
    }
  }
  const wantMt = (pref === 'wasm-mt' || (pref === 'auto' && (!gpuProbe || !gpuProbe.available))) && self.MultiCoreWasmLlmEngine && self.MultiCoreWasmLlmEngine.isSupported() && wasmModule && wasm.wasm_stream_open_header;
  if (wantMt) {
    try {
      const hdrLen = Math.min(rawBytes.byteLength, 24 * 1024 * 1024);
      withWasmBytes(rawBytes.subarray(0, hdrLen), (p, n) => wasm.wasm_stream_open_header(p, n));
      const meta = readResultJson();
      if (meta.error) throw new Error(meta.error);
      mtEngine = new self.MultiCoreWasmLlmEngine();
      const mtStats = await mtEngine.loadFromStream(wasm, wasmModule, rawBytes, meta, (msgText) => {
        self.postMessage({ type: 'progress', stage: 'loading', pct: 50, loaded: 0, total: 0, message: msgText });
      });
      activeBackend = 'wasm-mt';
      return {
        res: {
          loaded: true,
          arch: meta.arch,
          name: meta.name,
          layers: meta.n_layers,
          d_model: meta.d_model,
          n_heads: meta.n_heads,
          n_kv_heads: meta.n_kv_heads,
          d_ff: meta.d_ff,
          vocab_size: meta.vocab_size,
          tmac_kb: Math.round(mtStats.shardMB * 1024),
          emb_kb: 0,
          streamed: true,
        },
        backendInfo: {
          backend: 'wasm-mt',
          threads: mtStats.threads,
          vramBytes: Math.round(mtStats.shardMB * 1048576),
          maxSeq: mtEngine.maxSeq,
          quantLabel: `SAB ${mtStats.threads}T Q8_32`,
          kvLabel: 'F32',
          streamLoaded: true,
          adapterName: `${mtStats.threads}-Core WASM simd128 (SharedArrayBuffer)`,
          fallbackReason: '',
        },
      };
    } catch (err) {
      if (mtEngine) {
        mtEngine.dispose();
        mtEngine = null;
      }
      if (pref === 'wasm-mt') throw err;
    }
  }
  const loadIntoWasm = () => {
    withWasmBytes(rawBytes, (p, n) => wasm.wasm_load_gguf_bytes(p, n));
    return readResultJson();
  };
  const res = loadIntoWasm();
  if (res.error) throw new Error(res.error);
  const backendInfo = await maybePromoteToWebGpu(pref, loadIntoWasm);
  return { res, backendInfo };
}

async function maybePromoteToWebGpu(enginePref, reloadWasmFn) {
  const pref = enginePref || 'auto';
  const wantGpu = (pref === 'webgpu' || pref === 'webgpu-q4' || pref === 'webgpu-q8') || (pref !== 'wasm' && gpuProbe && gpuProbe.available);
  const quantMode = pref === 'webgpu-q8' ? 'q8' : 'q4';
  if (!wantGpu) {
    activeBackend = 'wasm';
    return { backend: 'wasm', vramBytes: 0, quantLabel: 'simd128', fallbackReason: '' };
  }
  if (!gpuProbe || !gpuProbe.available) {
    if (pref.startsWith('webgpu')) {
      throw new Error('WebGPU requested but unavailable: ' + ((gpuProbe && gpuProbe.reason) || 'no adapter'));
    }
    activeBackend = 'wasm';
    return { backend: 'wasm', vramBytes: 0, quantLabel: 'simd128', fallbackReason: (gpuProbe && gpuProbe.reason) || '' };
  }
  try {
    gpuEngine = new self.WebGpuLlmEngine(gpuProbe.device, gpuProbe.adapterName);
    const gpuStats = await gpuEngine.loadFromWasm(wasm, readResultJson, (li, total) => {
      if (li === 0 || li + 1 === total || li % 3 === 0) {
        self.postMessage({
          type: 'progress',
          stage: 'uploading_gpu',
          loaded: li + 1,
          total,
          pct: Math.min(100, (100 * (li + 1)) / Math.max(total, 1)),
        });
      }
    }, quantMode);
    activeBackend = 'webgpu';
    return {
      backend: 'webgpu',
      vramBytes: gpuStats.vramBytes,
      maxSeq: gpuStats.maxSeq,
      quantLabel: gpuStats.quantLabel || 'Q4_32',
      adapterName: gpuProbe.adapterName,
      fallbackReason: '',
    };
  } catch (err) {
    const reason = String(err && err.message ? err.message : err);
    if (gpuEngine) {
      gpuEngine.destroy();
      gpuEngine = null;
    }
    if (pref.startsWith('webgpu')) {
      throw err;
    }
    // Automatic graceful fallback to WASM simd128
    if (reloadWasmFn) reloadWasmFn();
    activeBackend = 'wasm';
    return { backend: 'wasm', vramBytes: 0, quantLabel: 'simd128', fallbackReason: reason };
  }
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

async function loadPreset(id, enginePref) {
  const preset = PRESETS[id];
  if (!preset) throw new Error('Unknown preset: ' + id);
  abortRequested = true;
  await initWasm();
  unloadAll();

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
  const { res, backendInfo } = await loadRawBytesWithStreaming(bytes, enginePref || 'auto');

  // If this preset is a Vision VLM (e.g. SmolVLM-256M), also fetch/cache & load its mmproj GGUF!
  activeVisionInfo = null;
  if (wasm.wasm_vision_unload) wasm.wasm_vision_unload();
  if (preset.mmprojUrl) {
    let mmBytes = await idbGet(preset.mmprojKey);
    if (!mmBytes) {
      self.postMessage({ type: 'progress', stage: 'downloading', loaded: 0, total: Math.round(preset.mmprojMB * 1048576), pct: 0 });
      mmBytes = await fetchWithProgress(preset.mmprojUrl, Math.round(preset.mmprojMB * 1048576));
      await idbPut(preset.mmprojKey, mmBytes);
    }
    self.postMessage({ type: 'progress', stage: 'compiling', loaded: mmBytes.byteLength, total: mmBytes.byteLength, pct: 100 });
    withWasmBytes(mmBytes, (p, n) => wasm.wasm_vision_load_mmproj(p, n));
    const vres = readResultJson();
    if (!vres.ok) throw new Error('mmproj load failed: ' + (vres.error || 'unknown'));
    if (gpuProbe && gpuProbe.available && self.WebGpuVisionEncoder && (enginePref || 'auto') !== 'wasm') {
      try {
        gpuVision = new self.WebGpuVisionEncoder(gpuProbe.device);
        const vg = await gpuVision.loadFromWasm(wasm, readResultJson);
        vres.gpuAccelerated = true;
        vres.gpuVramBytes = vg.vramBytes;
      } catch (verr) {
        if (gpuVision) { gpuVision.destroy(); gpuVision = null; }
        vres.gpuAccelerated = false;
        vres.gpuFallback = String(verr && verr.message ? verr.message : verr);
      }
    }
    activeVisionInfo = vres;
  }

  const loadMs = performance.now() - t0;
  const cachedKeys = await idbKeys();
  activeModelId = id;
  activeModelLabel = preset.name;
  activeLocalBytes = null;
  self.postMessage({
    type: 'loaded',
    id,
    label: preset.name,
    model: res,
    vision: activeVisionInfo,
    loadMs,
    fromCache,
    cachedKeys,
    ...backendInfo,
  });
}

async function loadHfUrl(spec, enginePref) {
  const { url, label } = parseHfSpecJs(spec);
  abortRequested = true;
  await initWasm();
  unloadAll();

  const cacheKey = 'hf:' + label;
  let bytes = await idbGet(cacheKey);
  let fromCache = true;
  if (!bytes) {
    fromCache = false;
    self.postMessage({ type: 'progress', stage: 'downloading', loaded: 0, total: 250 * 1048576, pct: 0 });
    bytes = await fetchWithProgress(url, 250 * 1048576);
    self.postMessage({ type: 'progress', stage: 'caching', loaded: bytes.byteLength, total: bytes.byteLength, pct: 100 });
    await idbPut(cacheKey, bytes);
  }
  self.postMessage({ type: 'progress', stage: 'compiling', loaded: bytes.byteLength, total: bytes.byteLength, pct: 100 });
  const t0 = performance.now();
  const { res, backendInfo } = await loadRawBytesWithStreaming(bytes, enginePref || 'auto');
  const loadMs = performance.now() - t0;
  const cachedKeys = await idbKeys();
  activeModelId = cacheKey;
  activeModelLabel = label;
  activeLocalBytes = null;
  self.postMessage({
    type: 'loaded',
    id: cacheKey,
    label,
    model: res,
    loadMs,
    fromCache,
    cachedKeys,
    ...backendInfo,
  });
}

async function embedActiveModelToChain(chunkKb, difficulty, lastPrompt, lastReply) {
  await initWasm();
  if (!activeModelId) {
    throw new Error('Load a HuggingFace model in Tab 1 first (e.g., SmolLM2-135M or Gemma-3-270M).');
  }
  let rawBytes = activeLocalBytes;
  if (!rawBytes && activeModelId !== 'demo-tq1') {
    rawBytes = await idbGet(activeModelId);
  }
  const t0 = performance.now();
  let report;
  const cleanId = activeModelId.replace(/^hf:/, '').replace(/\.gguf$/i, '');
  if (!rawBytes && activeModelId === 'demo-tq1') {
    wasm.wasm_chain_build_demo(chunkKb || 64, difficulty || 8);
    report = readResultJson();
  } else if (!rawBytes) {
    throw new Error(`Cached bytes for '${activeModelId}' not found in IndexedDB (re-load the model in Tab 1).`);
  } else {
    const autoChunkKb = rawBytes.byteLength > 16 * 1048576
      ? Math.max(chunkKb || 4096, 4096)
      : Math.max(chunkKb || 64, 64);
    const nameU8 = te.encode(cleanId);
    withWasmBytes(nameU8, (np, nl) => {
      withWasmBytes(rawBytes, (gp, gl) => {
        wasm.wasm_chain_embed_raw_model(np, nl, gp, gl, autoChunkKb, difficulty || 8);
      });
    });
    report = readResultJson();
    if (!report.valid) {
      throw new Error(report.error || (report.errors || []).join('; ') || 'Failed to embed model');
    }
    if (lastPrompt && lastReply) {
      const pU8 = te.encode(lastPrompt);
      const rU8 = te.encode(lastReply);
      withWasmBytes(nameU8, (np, nl) => {
        withWasmBytes(pU8, (pp, pl) => {
          withWasmBytes(rU8, (rp, rl) => {
            wasm.wasm_chain_append_receipt(np, nl, pp, pl, rp, rl, Math.max(1, lastPrompt.split(/\s+/).length), Math.max(1, lastReply.split(/\s+/).length));
          });
        });
      });
      report = readResultJson();
    }
  }
  const ptr = wasm.wasm_chain_bytes_ptr() >>> 0;
  const len = wasm.wasm_chain_bytes_len() >>> 0;
  const chainCopy = new Uint8Array(wasm.memory.buffer, ptr, len).slice();
  const ms = performance.now() - t0;
  self.postMessage(
    {
      type: 'chain_embedded',
      modelId: cleanId,
      label: activeModelLabel || cleanId,
      report,
      ms,
      chainBytes: chainCopy.buffer,
    },
    [chainCopy.buffer],
  );
}

async function loadDemo(enginePref) {
  abortRequested = true;
  await initWasm();
  unloadAll();
  const t0 = performance.now();
  const loadIntoWasm = () => {
    wasm.wasm_load_demo_gguf();
    return readResultJson();
  };
  const res = loadIntoWasm();
  if (res.error) throw new Error(res.error);
  const backendInfo = await maybePromoteToWebGpu(enginePref || 'auto', loadIntoWasm);
  const loadMs = performance.now() - t0;
  const cachedKeys = await idbKeys();
  activeModelId = 'demo-tq1';
  activeModelLabel = 'Built-In TQ1_0 BitNet Demo';
  activeLocalBytes = null;
  self.postMessage({
    type: 'loaded',
    id: 'demo-tq1',
    label: 'Built-In TQ1_0 BitNet Demo',
    model: res,
    loadMs,
    fromCache: true,
    cachedKeys,
    ...backendInfo,
  });
}

async function loadLocalFile(name, fileSize, headerBytes, fullBytes, enginePref) {
  await initWasm();
  const t0 = performance.now();
  withWasmBytes(new Uint8Array(headerBytes), (p, n) => wasm.wasm_inspect_gguf_header(p, n));
  const summary = readResultJson();
  const hdrMs = performance.now() - t0;
  if (summary.error) throw new Error(summary.error);
  self.postMessage({ type: 'inspected', name, fileSize, summary, hdrMs });

  if (fullBytes) {
    abortRequested = true;
    unloadAll();
    const fullU8 = new Uint8Array(fullBytes);
    self.postMessage({ type: 'progress', stage: 'compiling', loaded: fileSize, total: fileSize, pct: 100 });
    const tl = performance.now();
    const { res, backendInfo } = await loadRawBytesWithStreaming(fullU8, enginePref || 'auto');
    const loadMs = performance.now() - tl;
    const cachedKeys = await idbKeys();
    activeModelId = name.replace(/\.gguf$/i, '');
    activeModelLabel = name;
    activeLocalBytes = fullU8.byteLength <= 300 * 1048576 ? fullU8 : null;
    self.postMessage({
      type: 'loaded',
      id: 'local',
      label: name,
      model: res,
      loadMs,
      fromCache: true,
      cachedKeys,
      ...backendInfo,
    });
  }
}

async function loadChainModel(chainBytes, modelId, enginePref) {
  abortRequested = true;
  await initWasm();
  unloadAll();
  const chainU8 = new Uint8Array(chainBytes);
  const nameU8 = te.encode(modelId);
  self.postMessage({ type: 'progress', stage: 'compiling', loaded: chainU8.byteLength, total: chainU8.byteLength, pct: 100 });
  const t0 = performance.now();
  const loadIntoWasm = () => {
    withWasmBytes(chainU8, (cp, cn) => wasm.wasm_chain_inspect_verify(cp, cn));
    const vres = readResultJson();
    if (!vres.valid) {
      throw new Error('Chain verification failed: ' + (vres.errors || [vres.error]).join('; '));
    }
    withWasmBytes(nameU8, (np, nn) => wasm.wasm_chain_load_model(np, nn));
    return readResultJson();
  };
  const res = loadIntoWasm();
  if (res.error) throw new Error(res.error);
  const backendInfo = await maybePromoteToWebGpu(enginePref || 'auto', loadIntoWasm);
  const loadMs = performance.now() - t0;
  const cachedKeys = await idbKeys();
  self.postMessage({
    type: 'loaded',
    id: modelId === 'bitnet-demo-inline' || modelId === 'bitnet-demo-sharded' ? 'demo-tq1' : 'chain',
    label: `chain://${modelId}`,
    model: res,
    loadMs,
    fromCache: true,
    cachedKeys,
    ...backendInfo,
  });
}

async function startChatWebGpu(msg, payloadBytes) {
  const nIds = withWasmBytes(payloadBytes, (p, n) => wasm.wasm_tok_encode_turns(p, n));
  if (!nIds) {
    generating = false;
    self.postMessage({ type: 'error', error: 'Tokenizer not loaded' });
    return;
  }
  const idPtr = wasm.wasm_gpu_u32_ptr() >>> 0;
  const promptIds = Array.from(new Uint32Array(wasm.memory.buffer, idPtr, nIds));
  const temp = Math.max(0.0, msg.temp ?? 0.2);
  const maxTokens = Math.min(512, Math.max(1, msg.maxTokens || 128));
  let rng = BigInt(Math.max(1, msg.seed || 42));

  const tPre = performance.now();
  const pre = await gpuEngine.prefillIncremental(promptIds);
  const prefillMs = performance.now() - tPre;
  const recent = promptIds.slice();
  let pos = promptIds.length;

  let sampled = self.sampleTokenJs(pre.logits, recent, temp, 40, 0.9, 1.1, rng);
  rng = sampled.rng;
  let nextTok = sampled.token;
  wasm.wasm_tok_decode_one(nextTok);
  let dec = readResultJson();

  const kvBytes = gpuEngine.kvBytesActive();
  self.postMessage({
    type: 'prefill',
    prompt_tokens: promptIds.length,
    kv_reused: pre.reused,
    new_prefill: pre.newPrefill,
    kv_bytes: kvBytes,
    done: !!dec.stop,
    prefillMs,
    backend: 'webgpu',
  });
  if (dec.stop) {
    generating = false;
    self.postMessage({ type: 'done', generated: 0, decodeMs: 0, decodeTps: 0, kvBytes, stopped: false, backend: 'webgpu' });
    return;
  }

  const tDec = performance.now();
  let generated = 0;
  let lastKv = kvBytes;

  while (!abortRequested && generated < maxTokens) {
    if (dec.stop) break;
    recent.push(nextTok);
    generated += 1;
    const decodeMs = performance.now() - tDec;
    const decodeTps = generated > 1 ? ((generated - 1) / Math.max(decodeMs / 1000, 1e-6)) : 0;
    lastKv = gpuEngine.kvBytesActive();
    self.postMessage({
      type: 'token',
      token: dec.token,
      generated,
      decodeTps,
      kvBytes: lastKv,
      backend: 'webgpu',
    });

    if (generated >= maxTokens || pos >= gpuEngine.maxSeq) break;

    const logits = await gpuEngine.forwardTokenLogits(nextTok, pos);
    pos += 1;
    sampled = self.sampleTokenJs(logits, recent, temp, 40, 0.9, 1.1, rng);
    rng = sampled.rng;
    nextTok = sampled.token;
    wasm.wasm_tok_decode_one(nextTok);
    dec = readResultJson();
    // Yield a macrotask so `stop` messages interrupt immediately
    await new Promise((r) => setTimeout(r, 0));
  }

  generating = false;
  const decodeMs = performance.now() - tDec;
  const decodeTps = generated > 1
    ? ((generated - 1) / Math.max(decodeMs / 1000, 1e-6))
    : (generated / Math.max(decodeMs / 1000, 1e-6));
  self.postMessage({
    type: 'done',
    generated,
    decodeMs,
    decodeTps,
    kvBytes: gpuEngine.kvBytesActive(),
    stopped: abortRequested,
    backend: 'webgpu',
  });
}

function startChatWasm(msg, payloadBytes) {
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
  self.postMessage({ type: 'prefill', ...pre, prefillMs, backend: 'wasm' });
  if (pre.done) {
    generating = false;
    self.postMessage({ type: 'done', generated: 0, decodeMs: 0, decodeTps: 0, kvBytes: pre.kv_bytes, stopped: false, backend: 'wasm' });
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
      self.postMessage({ type: 'done', generated, decodeMs, decodeTps, kvBytes: lastKv, stopped: true, backend: 'wasm' });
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
      self.postMessage({ type: 'done', generated, decodeMs, decodeTps, kvBytes: st.kv_bytes || lastKv, stopped: false, backend: 'wasm' });
      return;
    }
    generated = st.generated || (generated + 1);
    lastKv = st.kv_bytes || lastKv;
    const decodeMs = performance.now() - tDec;
    const decodeTps = generated > 1 ? ((generated - 1) / Math.max(decodeMs / 1000, 1e-6)) : 0;
    self.postMessage({ type: 'token', token: st.token, generated, decodeTps, kvBytes: lastKv, backend: 'wasm' });
    if (st.finished_after) {
      generating = false;
      self.postMessage({ type: 'done', generated, decodeMs, decodeTps, kvBytes: lastKv, stopped: false, backend: 'wasm' });
      return;
    }
    setTimeout(stepOnce, 0);
  }
  setTimeout(stepOnce, 0);
}

async function startChatMultiCoreWasm(msg, payloadBytes) {
  const nIds = withWasmBytes(payloadBytes, (p, n) => wasm.wasm_tok_encode_turns(p, n));
  if (!nIds) {
    generating = false;
    self.postMessage({ type: 'error', error: 'Tokenizer not loaded' });
    return;
  }
  const idPtr = wasm.wasm_gpu_u32_ptr() >>> 0;
  const promptIds = Array.from(new Uint32Array(wasm.memory.buffer, idPtr, nIds));
  const temp = Math.max(0.0, msg.temp ?? 0.2);
  const maxTokens = Math.min(512, Math.max(1, msg.maxTokens || 128));
  let rng = BigInt(Math.max(1, msg.seed || 42));

  const tPre = performance.now();
  const pre = mtEngine.prefillIncremental(promptIds);
  const prefillMs = performance.now() - tPre;
  const recent = promptIds.slice();
  let pos = promptIds.length;

  let sampled = self.sampleTokenJs(pre.logits, recent, temp, 40, 0.9, 1.1, rng);
  rng = sampled.rng;
  let nextTok = sampled.token;
  wasm.wasm_tok_decode_one(nextTok);
  let dec = readResultJson();

  const kvBytes = mtEngine.kvLength() * mtEngine.meta.n_layers * mtEngine.meta.n_kv_heads * mtEngine.meta.head_dim * 8;
  self.postMessage({
    type: 'prefill',
    prompt_tokens: promptIds.length,
    kv_reused: pre.reused,
    new_prefill: pre.prefilled,
    kv_bytes: kvBytes,
    done: !!dec.stop,
    prefillMs,
    backend: 'wasm-mt',
  });
  if (dec.stop) {
    generating = false;
    self.postMessage({ type: 'done', generated: 0, decodeMs: 0, decodeTps: 0, kvBytes, stopped: false, backend: 'wasm-mt' });
    return;
  }

  const tDec = performance.now();
  let generated = 0;
  while (!abortRequested && generated < maxTokens) {
    if (dec.stop) break;
    recent.push(nextTok);
    generated += 1;
    const decodeMs = performance.now() - tDec;
    const decodeTps = generated > 1 ? ((generated - 1) / Math.max(decodeMs / 1000, 1e-6)) : 0;
    const curKv = mtEngine.kvLength() * mtEngine.meta.n_layers * mtEngine.meta.n_kv_heads * mtEngine.meta.head_dim * 8;
    self.postMessage({
      type: 'token',
      token: dec.token,
      generated,
      decodeTps,
      kvBytes: curKv,
      backend: 'wasm-mt',
    });
    if (generated >= maxTokens || pos >= mtEngine.maxSeq) break;
    const logits = mtEngine.forwardToken(nextTok, pos, true);
    pos += 1;
    sampled = self.sampleTokenJs(logits, recent, temp, 40, 0.9, 1.1, rng);
    rng = sampled.rng;
    nextTok = sampled.token;
    wasm.wasm_tok_decode_one(nextTok);
    dec = readResultJson();
    await new Promise((r) => setTimeout(r, 0));
  }

  generating = false;
  const decodeMs = performance.now() - tDec;
  const decodeTps = generated > 1
    ? ((generated - 1) / Math.max(decodeMs / 1000, 1e-6))
    : (generated / Math.max(decodeMs / 1000, 1e-6));
  const finalKv = mtEngine.kvLength() * mtEngine.meta.n_layers * mtEngine.meta.n_kv_heads * mtEngine.meta.head_dim * 8;
  self.postMessage({
    type: 'done',
    generated,
    decodeMs,
    decodeTps,
    kvBytes: finalKv,
    stopped: abortRequested,
    backend: 'wasm-mt',
  });
}

async function startChat(msg) {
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
  const useRaw = !!(msg.rawPrompt || (activeModelId && PRESETS[activeModelId] && PRESETS[activeModelId].rawCompletion));
  const payload = useRaw ? (msg.user || '') : parts.join('\x1e');
  const payloadBytes = te.encode(payload);

  if (activeBackend === 'webgpu' && gpuEngine) {
    await startChatWebGpu(msg, payloadBytes);
  } else if (activeBackend === 'wasm-mt' && mtEngine) {
    await startChatMultiCoreWasm(msg, payloadBytes);
  } else {
    startChatWasm(msg, payloadBytes);
  }
}

async function embedTextBatch(reqId, texts) {
  if (!wasm) throw new Error('WASM not initialized');
  const vectors = [];
  let dim = 0;
  for (let i = 0; i < texts.length; i++) {
    const t = String(texts[i] || '').replace(/\x1e/g, ' ');
    if (activeBackend === 'webgpu' && gpuEngine) {
      const b = te.encode(t);
      const nIds = withWasmBytes(b, (p, n) => wasm.wasm_tok_encode_turns(p, n));
      if (!nIds) throw new Error('Tokenizer not loaded');
      const idPtr = wasm.wasm_gpu_u32_ptr() >>> 0;
      const ids = Array.from(new Uint32Array(wasm.memory.buffer, idPtr, nIds));
      const vec = await gpuEngine.embedTokens(ids);
      dim = vec.length;
      vectors.push(Array.from(vec));
    } else {
      const b = te.encode(t);
      withWasmBytes(b, (p, n) => wasm.wasm_embed_text(p, n));
      const res = readResultJson();
      if (res.error) throw new Error(res.error);
      dim = res.dim || 0;
      const ptr = wasm.wasm_gpu_f32_ptr() >>> 0;
      const view = new Float32Array(wasm.memory.buffer, ptr, dim);
      vectors.push(Array.from(view));
    }
  }
  self.postMessage({ type: 'embed_result', reqId, dim, vectors, backend: activeBackend });
}

async function startVisionChat(msg) {
  if (!wasm) throw new Error('WASM not initialized');
  if (!activeVisionInfo) throw new Error('Load SmolVLM-256M or SmolVLM-500M (Vision VLM) first to chat with images.');
  abortRequested = false;
  generating = true;

  const tEnc = performance.now();
  const imgList = Array.isArray(msg.images) && msg.images.length
    ? msg.images
    : [{ rgbBytes: msg.rgbBytes, width: msg.width, height: msg.height }];
  let visionBackend = 'wasm';
  const encodedImgs = [];
  let totalImgTokens = 0;
  let dim = 0;

  for (const item of imgList) {
    const rgb = new Uint8Array(item.rgbBytes);
    let encRes;
    if (gpuVision) {
      const useGpuPatch = !!(gpuVision.patchMat && wasm.wasm_vision_gather_patches_rgb);
      if (useGpuPatch) {
        withWasmBytes(rgb, (p, _n) => wasm.wasm_vision_gather_patches_rgb(p, item.width, item.height));
      } else {
        withWasmBytes(rgb, (p, _n) => wasm.wasm_vision_embed_patches_rgb(p, item.width, item.height));
      }
      const pInfo = readResultJson();
      if (pInfo.error) {
        generating = false;
        self.postMessage({ type: 'error', error: pInfo.error });
        return;
      }
      const pPtr = wasm.wasm_gpu_f32_ptr() >>> 0;
      const flatLen = useGpuPatch ? (pInfo.n_seq * pInfo.patch_in_dim) : (pInfo.n_seq * pInfo.d_model);
      const xPatches = new Float32Array(wasm.memory.buffer, pPtr, flatLen).slice();
      const gpuFeat = await gpuVision.encodePatches(xPatches, pInfo.n_seq, useGpuPatch);
      const fBytes = gpuFeat.byteLength;
      const dstPtr = wasm.wasm_alloc(fBytes) >>> 0;
      try {
        new Float32Array(wasm.memory.buffer, dstPtr, gpuFeat.length).set(gpuFeat);
        wasm.wasm_vision_project_features(dstPtr, pInfo.n_seq, pInfo.d_model);
      } finally {
        wasm.wasm_free(dstPtr, fBytes);
      }
      encRes = readResultJson();
      visionBackend = 'webgpu';
    } else {
      withWasmBytes(rgb, (p, _n) => wasm.wasm_vision_encode_rgb(p, item.width, item.height));
      encRes = readResultJson();
    }
    if (encRes.error) {
      generating = false;
      self.postMessage({ type: 'error', error: encRes.error });
      return;
    }
    dim = encRes.dim;
    const fPtr = wasm.wasm_gpu_f32_ptr() >>> 0;
    const chunk = new Float32Array(wasm.memory.buffer, fPtr, encRes.n_tokens * dim).slice();
    encodedImgs.push(chunk);
    totalImgTokens += encRes.n_tokens;
  }
  const encMs = performance.now() - tEnc;
  const nImg = totalImgTokens;
  const imgF32 = new Float32Array(nImg * dim);
  let fOff = 0;
  for (const ch of encodedImgs) {
    imgF32.set(ch, fOff);
    fOff += ch.length;
  }

  const qBytes = te.encode(msg.user || 'Describe this image concisely.');
  withWasmBytes(qBytes, (p, n) => wasm.wasm_vision_format_prompt(p, n));
  const fmt = readResultJson();
  if (fmt.error) {
    generating = false;
    self.postMessage({ type: 'error', error: fmt.error });
    return;
  }
  const prefixIds = fmt.prefix || [];
  const suffixIds = fmt.suffix || [];
  const temp = Math.max(0.0, msg.temp ?? 0.0);
  const maxTokens = Math.min(256, Math.max(1, msg.maxTokens || 96));
  let rng = BigInt(Math.max(1, msg.seed || 42));

  if (activeBackend === 'webgpu' && gpuEngine) {
    const tPre = performance.now();
    const pre = await gpuEngine.prefillMultimodal(prefixIds, imgF32, nImg, suffixIds);
    const prefillMs = performance.now() - tPre;
    const recent = suffixIds.slice();
    let pos = prefixIds.length + nImg + suffixIds.length;
    let sampled = self.sampleTokenJs(pre.logits, recent, temp, 40, 0.9, 1.08, rng);
    rng = sampled.rng;
    let nextTok = sampled.token;
    wasm.wasm_tok_decode_one(nextTok);
    let dec = readResultJson();
    const kvBytes = gpuEngine.kvBytesActive();
    self.postMessage({
      type: 'prefill',
      prompt_tokens: pos,
      kv_reused: 0,
      new_prefill: pos,
      kv_bytes: kvBytes,
      done: !!dec.stop,
      prefillMs: prefillMs + encMs,
      visionEncMs: encMs,
      visionBackend,
      visionTokens: nImg,
      backend: 'webgpu',
    });
    const tDec = performance.now();
    let generated = 0;
    while (!abortRequested && !dec.stop && generated < maxTokens) {
      recent.push(nextTok);
      generated += 1;
      const decodeMs = performance.now() - tDec;
      const decodeTps = generated > 1 ? ((generated - 1) / Math.max(decodeMs / 1000, 1e-6)) : 0;
      self.postMessage({ type: 'token', token: dec.token, generated, decodeTps, kvBytes: gpuEngine.kvBytesActive(), backend: 'webgpu' });
      if (generated >= maxTokens || pos >= gpuEngine.maxSeq) break;
      const logits = await gpuEngine.forwardTokenLogits(nextTok, pos);
      pos += 1;
      sampled = self.sampleTokenJs(logits, recent, temp, 40, 0.9, 1.08, rng);
      rng = sampled.rng;
      nextTok = sampled.token;
      wasm.wasm_tok_decode_one(nextTok);
      dec = readResultJson();
      await new Promise((r) => setTimeout(r, 0));
    }
    generating = false;
    const decodeMs = performance.now() - tDec;
    const decodeTps = generated > 1 ? ((generated - 1) / Math.max(decodeMs / 1000, 1e-6)) : (generated / Math.max(decodeMs / 1000, 1e-6));
    self.postMessage({ type: 'done', generated, decodeMs, decodeTps, kvBytes: gpuEngine.kvBytesActive(), stopped: abortRequested, backend: 'webgpu', visionEncMs: encMs, visionBackend });
  } else {
    const preU32 = new Uint32Array(prefixIds);
    const sufU32 = new Uint32Array(suffixIds);
    const pPtr = wasm.wasm_alloc(Math.max(4, preU32.byteLength)) >>> 0;
    const sPtr = wasm.wasm_alloc(Math.max(4, sufU32.byteLength)) >>> 0;
    if (preU32.byteLength) new Uint32Array(wasm.memory.buffer, pPtr, preU32.length).set(preU32);
    if (sufU32.byteLength) new Uint32Array(wasm.memory.buffer, sPtr, sufU32.length).set(sufU32);
    const tPre = performance.now();
    try {
      wasm.wasm_chat_begin_multimodal(pPtr, preU32.length, nImg, sPtr, sufU32.length, maxTokens, temp, msg.seed || 42);
    } finally {
      wasm.wasm_free(pPtr, Math.max(4, preU32.byteLength));
      wasm.wasm_free(sPtr, Math.max(4, sufU32.byteLength));
    }
    const pre = readResultJson();
    const prefillMs = performance.now() - tPre;
    if (pre.error) {
      generating = false;
      self.postMessage({ type: 'error', error: pre.error });
      return;
    }
    self.postMessage({ type: 'prefill', ...pre, prefillMs: prefillMs + encMs, visionEncMs: encMs, visionTokens: nImg, backend: 'wasm' });
    const tDec = performance.now();
    let generated = 0;
    let lastKv = pre.kv_bytes;
    function stepV() {
      if (abortRequested) {
        generating = false;
        const decodeMs = performance.now() - tDec;
        self.postMessage({ type: 'done', generated, decodeMs, decodeTps: generated / Math.max(decodeMs / 1000, 1e-6), kvBytes: lastKv, stopped: true, backend: 'wasm' });
        return;
      }
      wasm.wasm_chat_step();
      const st = readResultJson();
      if (st.done || st.error) {
        generating = false;
        const decodeMs = performance.now() - tDec;
        self.postMessage({ type: 'done', generated, decodeMs, decodeTps: generated / Math.max(decodeMs / 1000, 1e-6), kvBytes: st.kv_bytes || lastKv, stopped: false, backend: 'wasm' });
        return;
      }
      generated = st.generated || (generated + 1);
      lastKv = st.kv_bytes || lastKv;
      const decodeMs = performance.now() - tDec;
      self.postMessage({ type: 'token', token: st.token, generated, decodeTps: generated / Math.max(decodeMs / 1000, 1e-6), kvBytes: lastKv, backend: 'wasm' });
      if (st.finished_after) {
        generating = false;
        self.postMessage({ type: 'done', generated, decodeMs, decodeTps: generated / Math.max(decodeMs / 1000, 1e-6), kvBytes: lastKv, stopped: false, backend: 'wasm' });
        return;
      }
      setTimeout(stepV, 0);
    }
    setTimeout(stepV, 0);
  }
}

async function runAgentStep(msg) {
  if (!wasm) throw new Error('WASM not initialized');
  const parts = [msg.system || ''];
  for (const pair of (msg.history || [])) parts.push(`${pair[0]}\x1f${pair[1]}`);
  parts.push(msg.user || '');
  const payloadBytes = te.encode(parts.join('\x1e'));
  const maxTokens = Math.min(160, Math.max(16, msg.maxTokens || 96));
  const temp = 0.0;
  let rng = BigInt(42);
  let outText = '';
  let generated = 0;
  const t0 = performance.now();

  if (activeBackend === 'webgpu' && gpuEngine) {
    const nIds = withWasmBytes(payloadBytes, (p, n) => wasm.wasm_tok_encode_turns(p, n));
    const idPtr = wasm.wasm_gpu_u32_ptr() >>> 0;
    const promptIds = Array.from(new Uint32Array(wasm.memory.buffer, idPtr, nIds));
    const pre = await gpuEngine.prefillIncremental(promptIds);
    const recent = promptIds.slice();
    let pos = promptIds.length;
    let sampled = self.sampleTokenJs(pre.logits, recent, temp, 40, 0.9, 1.08, rng);
    rng = sampled.rng;
    let nextTok = sampled.token;
    wasm.wasm_tok_decode_one(nextTok);
    let dec = readResultJson();
    while (!dec.stop && generated < maxTokens) {
      outText += dec.token;
      recent.push(nextTok);
      generated += 1;
      if (generated >= maxTokens || pos >= gpuEngine.maxSeq) break;
      const logits = await gpuEngine.forwardTokenLogits(nextTok, pos);
      pos += 1;
      sampled = self.sampleTokenJs(logits, recent, temp, 40, 0.9, 1.08, rng);
      rng = sampled.rng;
      nextTok = sampled.token;
      wasm.wasm_tok_decode_one(nextTok);
      dec = readResultJson();
    }
  } else {
    withWasmBytes(payloadBytes, (p, n) => wasm.wasm_chat_begin_turns(p, n, maxTokens, temp, 42));
    const pre = readResultJson();
    if (!pre.done && !pre.error) {
      for (let i = 0; i < maxTokens; i++) {
        wasm.wasm_chat_step();
        const st = readResultJson();
        if (st.done || st.error) break;
        outText += st.token;
        generated += 1;
        if (st.finished_after) break;
      }
    }
  }
  const ms = Math.max(performance.now() - t0, 1);
  self.postMessage({
    type: 'agent_step_result',
    reqId: msg.reqId,
    text: outText.trim(),
    generated,
    decodeTps: generated / (ms / 1000),
    backend: activeBackend,
  });
}

async function loadWhisper() {
  await initWasm();
  if (whisperLoaded) {
    self.postMessage({ type: 'whisper_ready', fromCache: true, cachedKeys: await idbKeys() });
    return;
  }
  let bytes = await idbGet(WHISPER_IDB_KEY);
  let fromCache = true;
  if (!bytes) {
    fromCache = false;
    self.postMessage({ type: 'progress', stage: 'downloading', loaded: 0, total: 43550795, pct: 0 });
    bytes = await fetchWithProgress(WHISPER_TINY_URL, 43550795);
    self.postMessage({ type: 'progress', stage: 'caching', loaded: bytes.byteLength, total: bytes.byteLength, pct: 100 });
    await idbPut(WHISPER_IDB_KEY, bytes);
  }
  self.postMessage({ type: 'progress', stage: 'compiling', loaded: bytes.byteLength, total: bytes.byteLength, pct: 100 });
  const t0 = performance.now();
  withWasmBytes(bytes, (p, n) => wasm.wasm_whisper_load(p, n));
  const res = readResultJson();
  if (!res.loaded) throw new Error(res.error || 'Whisper load failed');
  whisperLoaded = true;
  const cachedKeys = await idbKeys();
  self.postMessage({
    type: 'whisper_ready',
    meta: res,
    fromCache,
    loadMs: performance.now() - t0,
    cachedKeys,
  });
}

async function transcribePcm16k(pcmBuf, reqId) {
  await loadWhisper();
  const f32 = new Float32Array(pcmBuf);
  const byteLen = f32.byteLength;
  const ptr = wasm.wasm_alloc(Math.max(4, byteLen)) >>> 0;
  const t0 = performance.now();
  try {
    if (byteLen > 0) new Float32Array(wasm.memory.buffer, ptr, f32.length).set(f32);
    wasm.wasm_whisper_transcribe_pcm16k(ptr, f32.length);
  } finally {
    wasm.wasm_free(ptr, Math.max(4, byteLen));
  }
  const res = readResultJson();
  if (res.error) throw new Error(res.error);
  self.postMessage({
    type: 'whisper_result',
    reqId,
    text: res.text || '',
    audioSec: res.audio_sec || (f32.length / 16000),
    tokens: res.tokens || 0,
    elapsedMs: performance.now() - t0,
  });
}

async function transcribeWav(wavBuf, reqId) {
  await loadWhisper();
  const u8 = new Uint8Array(wavBuf);
  const t0 = performance.now();
  withWasmBytes(u8, (p, n) => wasm.wasm_whisper_transcribe_wav(p, n));
  const res = readResultJson();
  if (res.error) throw new Error(res.error);
  self.postMessage({
    type: 'whisper_result',
    reqId,
    text: res.text || '',
    audioSec: res.audio_sec || 0,
    tokens: res.tokens || 0,
    elapsedMs: performance.now() - t0,
  });
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  try {
    if (msg.type === 'init') {
      await initWasm();
    } else if (msg.type === 'load_preset') {
      await loadPreset(msg.id, msg.engine);
    } else if (msg.type === 'load_hf_url') {
      await loadHfUrl(msg.spec, msg.engine);
    } else if (msg.type === 'load_demo') {
      await loadDemo(msg.engine);
    } else if (msg.type === 'load_file') {
      await loadLocalFile(msg.name, msg.fileSize, msg.headerBytes, msg.fullBytes, msg.engine);
    } else if (msg.type === 'load_chain_model') {
      await loadChainModel(msg.chainBytes, msg.modelId, msg.engine);
    } else if (msg.type === 'embed_active_to_chain') {
      await embedActiveModelToChain(msg.chunkKb, msg.difficulty, msg.lastPrompt, msg.lastReply);
    } else if (msg.type === 'embed_batch') {
      await embedTextBatch(msg.reqId, msg.texts || []);
    } else if (msg.type === 'vision_chat') {
      if (!generating) await startVisionChat(msg);
    } else if (msg.type === 'load_whisper') {
      await loadWhisper();
    } else if (msg.type === 'transcribe_pcm16k') {
      await transcribePcm16k(msg.pcmBytes, msg.reqId);
    } else if (msg.type === 'transcribe_wav') {
      await transcribeWav(msg.wavBytes, msg.reqId);
    } else if (msg.type === 'agent_step') {
      await runAgentStep(msg);
    } else if (msg.type === 'chat') {
      if (!generating) await startChat(msg);
    } else if (msg.type === 'stop') {
      abortRequested = true;
    } else if (msg.type === 'reset') {
      abortRequested = true;
      if (gpuEngine) gpuEngine.resetKv();
      if (mtEngine) mtEngine.resetKv();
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
