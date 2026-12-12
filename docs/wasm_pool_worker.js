// bitnet-tryte v0.22.0 — Multi-Core SharedArrayBuffer + Atomics WASM Shard Worker
// Loads ONLY this worker's disjoint row slice [rowStart..rowEnd) of each matrix into
// WASM simd128 Q8_32 memory (1x total RAM across all N workers) and executes parallel matvecs.
'use strict';

let wasm = null;
let ctrl = null;
let xF32 = null;
let yF32 = null;
let workerId = 0;
let slotMeta = []; // slotMeta[slotId] = { rowStart, rows }
let xPtr = 0;
let xCap = 0;
let yPtr = 0;
let yCap = 0;

function ensureScratch(xLen, yLen) {
  if (xLen > xCap) {
    if (xPtr) wasm.wasm_free(xPtr, xCap * 4);
    xCap = Math.max(xLen, 4096);
    xPtr = wasm.wasm_alloc(xCap * 4) >>> 0;
  }
  if (yLen > yCap) {
    if (yPtr) wasm.wasm_free(yPtr, yCap * 4);
    yCap = Math.max(yLen, 8192);
    yPtr = wasm.wasm_alloc(yCap * 4) >>> 0;
  }
}

function runComputeLoop() {
  let lastEpoch = Atomics.load(ctrl, 0);
  for (;;) {
    while (Atomics.load(ctrl, 0) === lastEpoch) {
      Atomics.wait(ctrl, 0, lastEpoch, 50);
    }
    lastEpoch = Atomics.load(ctrl, 0);
    const cmd = Atomics.load(ctrl, 1);
    if (cmd === 2) {
      // EXIT_LOOP
      if (Atomics.sub(ctrl, 4, 1) === 1) Atomics.notify(ctrl, 4);
      break;
    }
    if (cmd === 1) {
      // MATVEC: y[rowStart..rowStart+rows] = W_shard[slotId] * x[0..xLen]
      const slotId = Atomics.load(ctrl, 2);
      const xLen = Atomics.load(ctrl, 3);
      const meta = slotMeta[slotId];
      if (meta && meta.rows > 0) {
        ensureScratch(xLen, meta.rows);
        new Float32Array(wasm.memory.buffer, xPtr, xLen).set(xF32.subarray(0, xLen));
        wasm.wasm_shard_matvec(slotId, xPtr, xLen, yPtr);
        yF32.set(new Float32Array(wasm.memory.buffer, yPtr, meta.rows), meta.rowStart);
      }
      if (Atomics.sub(ctrl, 4, 1) === 1) Atomics.notify(ctrl, 4);
    } else if (cmd === 3) {
      // DEQUANT_ROW: if globalRow falls in this worker's shard, dequantize into yF32[0..outLen]
      const slotId = Atomics.load(ctrl, 2);
      const globalRow = Atomics.load(ctrl, 5);
      const outLen = Atomics.load(ctrl, 6);
      const meta = slotMeta[slotId];
      if (meta && globalRow >= meta.rowStart && globalRow < meta.rowStart + meta.rows) {
        ensureScratch(16, outLen);
        wasm.wasm_shard_dequant_row(slotId, globalRow - meta.rowStart, yPtr, outLen);
        yF32.set(new Float32Array(wasm.memory.buffer, yPtr, outLen), 0);
      }
      if (Atomics.sub(ctrl, 4, 1) === 1) Atomics.notify(ctrl, 4);
    }
  }
}

self.onmessage = async (ev) => {
  const m = ev.data || {};
  try {
    if (m.type === 'init') {
      workerId = m.workerId;
      ctrl = new Int32Array(m.ctrlSab);
      xF32 = new Float32Array(m.xSab);
      yF32 = new Float32Array(m.ySab);
      const inst = await WebAssembly.instantiate(m.wasmModule, {});
      wasm = inst.exports;
      wasm.wasm_shard_reset();
      slotMeta = [];
      self.postMessage({ type: 'ready', workerId });
      return;
    }
    if (m.type === 'reset') {
      if (wasm) wasm.wasm_shard_reset();
      slotMeta = [];
      self.postMessage({ type: 'reset_ok', workerId });
      return;
    }
    if (m.type === 'load_shards') {
      // Batch-load an array of { slotId, dtypeId, rows, cols, rowStart, postScale, rawBytes (Uint8Array) }
      let totalBytes = 0;
      for (const s of m.shards) {
        const raw = s.rawBytes;
        const p = wasm.wasm_alloc(Math.max(4, raw.byteLength)) >>> 0;
        if (raw.byteLength) new Uint8Array(wasm.memory.buffer, p, raw.byteLength).set(raw);
        let b = 0;
        try {
          b = wasm.wasm_shard_load_raw(
            s.slotId,
            s.dtypeId,
            s.rows,
            s.cols,
            p,
            raw.byteLength,
            s.postScale || 1.0
          ) >>> 0;
        } finally {
          wasm.wasm_free(p, Math.max(4, raw.byteLength));
        }
        slotMeta[s.slotId] = { rowStart: s.rowStart, rows: s.rows };
        totalBytes += b;
      }
      self.postMessage({ type: 'loaded_shards', workerId, totalBytes });
      return;
    }
    if (m.type === 'enter_loop') {
      self.postMessage({ type: 'loop_entered', workerId });
      runComputeLoop();
      self.postMessage({ type: 'loop_exited', workerId });
      return;
    }
  } catch (err) {
    self.postMessage({ type: 'error', workerId, message: String(err && err.message ? err.message : err) });
  }
};
