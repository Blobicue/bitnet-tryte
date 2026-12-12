// bitnet-tryte v0.23.0 — Fused Multi-Core SharedArrayBuffer + Atomics WASM Shard Worker
// Supports fused Q+K+V & Gate+Up multi-matrix dispatches (quantizing x ONCE per worker)
// plus adaptive spin-before-Atomics.wait to eliminate OS futex wakeup latency!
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
    xCap = Math.max(xLen, 8192);
    xPtr = wasm.wasm_alloc(xCap * 4) >>> 0;
  }
  if (yLen > yCap) {
    if (yPtr) wasm.wasm_free(yPtr, yCap * 4);
    yCap = Math.max(yLen, 32768);
    yPtr = wasm.wasm_alloc(yCap * 4) >>> 0;
  }
}

function runComputeLoop() {
  let lastEpoch = Atomics.load(ctrl, 0);
  let hot = false;
  for (;;) {
    // Only spin briefly right after finishing a layer op; when idle sleep with 0% CPU!
    if (hot) {
      let spins = 0;
      while (Atomics.load(ctrl, 0) === lastEpoch && spins < 800) {
        spins++;
      }
      if (Atomics.load(ctrl, 0) === lastEpoch) {
        hot = false;
      }
    }
    while (Atomics.load(ctrl, 0) === lastEpoch) {
      Atomics.wait(ctrl, 0, lastEpoch);
    }
    lastEpoch = Atomics.load(ctrl, 0);
    hot = true;
    const cmd = Atomics.load(ctrl, 1);
    if (cmd === 2) {
      // EXIT_LOOP
      if (Atomics.sub(ctrl, 4, 1) === 1) Atomics.notify(ctrl, 4);
      break;
    }
    if (cmd === 1) {
      // MATVEC: single matrix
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
    } else if (cmd === 4) {
      // FUSED MATVEC_MULTI (Q+K+V or Gate+Up): 1 barrier, 1 x copy, 1 Q8 quantization!
      const count = Atomics.load(ctrl, 2);
      const xLen = Atomics.load(ctrl, 3);
      const s0 = Atomics.load(ctrl, 5);
      const s1 = Atomics.load(ctrl, 6);
      const s2 = Atomics.load(ctrl, 7);
      const o0 = Atomics.load(ctrl, 8);
      const o1 = Atomics.load(ctrl, 9);
      const o2 = Atomics.load(ctrl, 10);
      const m0 = slotMeta[s0];
      const m1 = count >= 2 ? slotMeta[s1] : null;
      const m2 = count >= 3 ? slotMeta[s2] : null;
      const r0 = m0 ? m0.rows : 0;
      const r1 = m1 ? m1.rows : 0;
      const r2 = m2 ? m2.rows : 0;
      const totalR = r0 + r1 + r2;
      if (totalR > 0) {
        ensureScratch(xLen, totalR);
        new Float32Array(wasm.memory.buffer, xPtr, xLen).set(xF32.subarray(0, xLen));
        const p0 = yPtr;
        const p1 = (yPtr + r0 * 4) >>> 0;
        const p2 = (yPtr + (r0 + r1) * 4) >>> 0;
        wasm.wasm_shard_matvec_multi(count, s0, s1, s2, xPtr, xLen, p0, p1, p2);
        const yAll = new Float32Array(wasm.memory.buffer, yPtr, totalR);
        if (r0 > 0) yF32.set(yAll.subarray(0, r0), o0 + m0.rowStart);
        if (r1 > 0) yF32.set(yAll.subarray(r0, r0 + r1), o1 + m1.rowStart);
        if (r2 > 0) yF32.set(yAll.subarray(r0 + r1, totalR), o2 + m2.rowStart);
      }
      if (Atomics.sub(ctrl, 4, 1) === 1) Atomics.notify(ctrl, 4);
    } else if (cmd === 3) {
      // DEQUANT_ROW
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
