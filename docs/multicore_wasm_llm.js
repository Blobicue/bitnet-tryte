// bitnet-tryte v0.22.0 — Multi-Core SharedArrayBuffer + Atomics Browser WASM LLM Engine
// Parallelizes all dense linear projections (Q, K, V, O, Gate, Up, Down, LM-Head) across
// N WASM simd128 Web Workers with 1x total weight RAM (row-sharded Q8_32) and zero
// per-layer postMessage overhead (pure SharedArrayBuffer + Atomics.wait / Atomics.notify).
'use strict';

(function (globalScope) {
  function rmsNorm(out, x, w, n, eps) {
    let ss = 0.0;
    for (let i = 0; i < n; i++) ss += x[i] * x[i];
    const inv = 1.0 / Math.sqrt(ss / n + eps);
    if (w) {
      for (let i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
    } else {
      for (let i = 0; i < n; i++) out[i] = x[i] * inv;
    }
  }

  function headRmsNormInplace(vec, w, nHeads, headDim, eps) {
    if (!w) return;
    if (w.length === nHeads * headDim) {
      // OLMo 2 full-vector QK-norm
      rmsNorm(vec, vec, w, nHeads * headDim, eps);
      return;
    }
    for (let h = 0; h < nHeads; h++) {
      const off = h * headDim;
      let ss = 0.0;
      for (let i = 0; i < headDim; i++) ss += vec[off + i] * vec[off + i];
      const inv = 1.0 / Math.sqrt(ss / headDim + eps);
      for (let i = 0; i < headDim; i++) vec[off + i] = vec[off + i] * inv * w[i];
    }
  }

  function applyRopeInplace(vec, nHeads, headDim, rotDim, pos, invFreqs, neox) {
    const half = rotDim >> 1;
    for (let h = 0; h < nHeads; h++) {
      const off = h * headDim;
      if (neox) {
        for (let i = 0; i < half; i++) {
          const ang = pos * invFreqs[i];
          const c = Math.cos(ang);
          const s = Math.sin(ang);
          const x0 = vec[off + i];
          const x1 = vec[off + i + half];
          vec[off + i] = x0 * c - x1 * s;
          vec[off + i + half] = x0 * s + x1 * c;
        }
      } else {
        for (let i = 0; i < half; i++) {
          const ang = pos * invFreqs[i];
          const c = Math.cos(ang);
          const s = Math.sin(ang);
          const x0 = vec[off + 2 * i];
          const x1 = vec[off + 2 * i + 1];
          vec[off + 2 * i] = x0 * c - x1 * s;
          vec[off + 2 * i + 1] = x0 * s + x1 * c;
        }
      }
    }
  }

  class MultiCoreWasmLlmEngine {
    constructor(nThreads) {
      const hw = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4;
      this.nThreads = Math.min(4, Math.max(2, nThreads || Math.min(hw, 4)));
      this.workers = [];
      this.ctrlSab = null;
      this.ctrl = null;
      this.xSab = null;
      this.xF32 = null;
      this.ySab = null;
      this.yF32 = null;
      this.inLoop = false;
      this.meta = null;
      this.layers = [];
      this.outNorm = null;
      this.invFreqsGlobal = null;
      this.invFreqsLocal = null;
      this.embSlot = 0;
      this.lmHeadSlot = 0;
      this.totalShardBytes = 0;
      this.maxSeq = 2048;
      this.kvTokens = [];
      this.kvK = [];
      this.kvV = [];
      // Scratch buffers on coordinator
      this.x = null;
      this.xn = null;
      this.q = null;
      this.k = null;
      this.v = null;
      this.attnOut = null;
      this.proj = null;
      this.gate = null;
      this.up = null;
      this.scores = null;
      this.logits = null;
    }

    static isSupported() {
      return (
        typeof SharedArrayBuffer !== 'undefined' &&
        typeof Atomics !== 'undefined' &&
        typeof Worker !== 'undefined' &&
        typeof self !== 'undefined' &&
        self.crossOriginIsolated === true
      );
    }

    async _initWorkers(wasmModule, maxX, maxY) {
      this.ctrlSab = new SharedArrayBuffer(256);
      this.ctrl = new Int32Array(this.ctrlSab);
      this.xSab = new SharedArrayBuffer(Math.max(maxX, 32768) * 4);
      this.xF32 = new Float32Array(this.xSab);
      this.ySab = new SharedArrayBuffer(Math.max(maxY, 262144) * 4);
      this.yF32 = new Float32Array(this.ySab);

      this.workers = [];
      const readyPromises = [];
      for (let i = 0; i < this.nThreads; i++) {
        const w = new Worker('./wasm_pool_worker.js');
        this.workers.push(w);
        readyPromises.push(
          new Promise((resolve, reject) => {
            const onMsg = (ev) => {
              const d = ev.data || {};
              if (d.type === 'ready') {
                w.removeEventListener('message', onMsg);
                resolve();
              } else if (d.type === 'error') {
                w.removeEventListener('message', onMsg);
                reject(new Error(d.message));
              }
            };
            w.addEventListener('message', onMsg);
            w.onerror = (e) => reject(new Error(e.message || 'wasm_pool_worker error'));
            w.postMessage({
              type: 'init',
              workerId: i,
              ctrlSab: this.ctrlSab,
              xSab: this.xSab,
              ySab: this.ySab,
              wasmModule,
            });
          })
        );
      }
      await Promise.all(readyPromises);
    }

    async _enterComputeLoop() {
      if (this.inLoop) return;
      await Promise.all(
        this.workers.map(
          (w) =>
            new Promise((resolve, reject) => {
              const onMsg = (ev) => {
                const d = ev.data || {};
                if (d.type === 'loop_entered') {
                  w.removeEventListener('message', onMsg);
                  resolve();
                } else if (d.type === 'error') {
                  w.removeEventListener('message', onMsg);
                  reject(new Error(d.message));
                }
              };
              w.addEventListener('message', onMsg);
              w.postMessage({ type: 'enter_loop' });
            })
        )
      );
      this.inLoop = true;
    }

    _exitComputeLoop() {
      if (!this.inLoop || !this.ctrl) return;
      Atomics.store(this.ctrl, 1, 2); // EXIT_LOOP
      Atomics.store(this.ctrl, 4, this.nThreads);
      Atomics.add(this.ctrl, 0, 1);
      Atomics.notify(this.ctrl, 0);
      while (true) {
        const rem = Atomics.load(this.ctrl, 4);
        if (rem <= 0) break;
        Atomics.wait(this.ctrl, 4, rem, 50);
      }
      this.inLoop = false;
    }

    _waitAllDone() {
      let spins = 0;
      while (true) {
        const rem = Atomics.load(this.ctrl, 4);
        if (rem <= 0) break;
        if (spins < 800) {
          spins++;
        } else {
          Atomics.wait(this.ctrl, 4, rem, 50);
          spins = 0;
        }
      }
    }

    _dispatchMatvec(slotId, xVec, outVec, outLen) {
      this.xF32.set(xVec);
      Atomics.store(this.ctrl, 1, 1); // MATVEC
      Atomics.store(this.ctrl, 2, slotId);
      Atomics.store(this.ctrl, 3, xVec.length);
      Atomics.store(this.ctrl, 4, this.nThreads);
      Atomics.add(this.ctrl, 0, 1);
      Atomics.notify(this.ctrl, 0);
      this._waitAllDone();
      outVec.set(this.yF32.subarray(0, outLen));
    }

    _dispatchMatvec2(s0, s1, xVec, out0, len0, out1, len1) {
      this.xF32.set(xVec);
      Atomics.store(this.ctrl, 1, 4); // FUSED MATVEC_MULTI (2)
      Atomics.store(this.ctrl, 2, 2);
      Atomics.store(this.ctrl, 3, xVec.length);
      Atomics.store(this.ctrl, 5, s0);
      Atomics.store(this.ctrl, 6, s1);
      Atomics.store(this.ctrl, 7, 0);
      Atomics.store(this.ctrl, 8, 0);
      Atomics.store(this.ctrl, 9, len0);
      Atomics.store(this.ctrl, 10, 0);
      Atomics.store(this.ctrl, 4, this.nThreads);
      Atomics.add(this.ctrl, 0, 1);
      Atomics.notify(this.ctrl, 0);
      this._waitAllDone();
      out0.set(this.yF32.subarray(0, len0));
      out1.set(this.yF32.subarray(len0, len0 + len1));
    }

    _dispatchMatvec3(s0, s1, s2, xVec, out0, len0, out1, len1, out2, len2) {
      this.xF32.set(xVec);
      Atomics.store(this.ctrl, 1, 4); // FUSED MATVEC_MULTI (3)
      Atomics.store(this.ctrl, 2, 3);
      Atomics.store(this.ctrl, 3, xVec.length);
      Atomics.store(this.ctrl, 5, s0);
      Atomics.store(this.ctrl, 6, s1);
      Atomics.store(this.ctrl, 7, s2);
      Atomics.store(this.ctrl, 8, 0);
      Atomics.store(this.ctrl, 9, len0);
      Atomics.store(this.ctrl, 10, len0 + len1);
      Atomics.store(this.ctrl, 4, this.nThreads);
      Atomics.add(this.ctrl, 0, 1);
      Atomics.notify(this.ctrl, 0);
      this._waitAllDone();
      out0.set(this.yF32.subarray(0, len0));
      out1.set(this.yF32.subarray(len0, len0 + len1));
      out2.set(this.yF32.subarray(len0 + len1, len0 + len1 + len2));
    }

    _dispatchDequantRow(slotId, globalRow, outVec, outLen) {
      Atomics.store(this.ctrl, 1, 3); // DEQUANT_ROW
      Atomics.store(this.ctrl, 2, slotId);
      Atomics.store(this.ctrl, 5, globalRow);
      Atomics.store(this.ctrl, 6, outLen);
      Atomics.store(this.ctrl, 4, this.nThreads);
      Atomics.add(this.ctrl, 0, 1);
      Atomics.notify(this.ctrl, 0);
      this._waitAllDone();
      outVec.set(this.yF32.subarray(0, outLen));
    }

    async loadFromStream(wasm, wasmModule, rawBytes, meta, onProgress) {
      if ((meta.n_experts || 0) > 0) {
        throw new Error('Sparse MoE uses WebGPU or single-thread WASM backend');
      }
      this.meta = meta;
      const d = meta.d_model;
      const q_dim = meta.q_dim;
      const kv_dim = meta.n_kv_heads * meta.head_dim;
      const d_ff = meta.d_ff;
      const vocab = meta.vocab_size;

      await this._initWorkers(
        wasmModule,
        Math.max(d, q_dim, d_ff, 4096),
        Math.max(vocab, d_ff, q_dim, d, 4096)
      );

      const tMap = meta.tensors || {};
      const withSlice = (u8, fn) => {
        const p = wasm.wasm_alloc(Math.max(4, u8.byteLength)) >>> 0;
        if (u8.byteLength) new Uint8Array(wasm.memory.buffer, p, u8.byteLength).set(u8);
        try {
          return fn(p, u8.byteLength);
        } finally {
          wasm.wasm_free(p, Math.max(4, u8.byteLength));
        }
      };

      const stageVec = (name) => {
        const ti = tMap[name];
        if (!ti) return null;
        const [off, blen, dtypeId, , d0, d1] = ti;
        const nElems = d0 * Math.max(1, d1);
        const got = withSlice(rawBytes.subarray(off, off + blen), (p, n) =>
          wasm.wasm_stream_stage_vec_f32(dtypeId, nElems, p, n) >>> 0
        );
        if (!got) return null;
        const fp = wasm.wasm_gpu_f32_ptr() >>> 0;
        return new Float32Array(wasm.memory.buffer, fp, got).slice();
      };

      const stageRope = (theta) => {
        const ti = tMap['rope_freqs.weight'];
        let got = 0;
        if (ti) {
          const [off, blen, dtypeId] = ti;
          got = withSlice(rawBytes.subarray(off, off + blen), (p, n) =>
            wasm.wasm_stream_stage_rope_freqs(
              meta.head_dim,
              meta.rot_dim,
              theta,
              meta.rope_scale_linear || 1.0,
              p,
              n,
              dtypeId
            ) >>> 0
          );
        } else {
          got = wasm.wasm_stream_stage_rope_freqs(
            meta.head_dim,
            meta.rot_dim,
            theta,
            meta.rope_scale_linear || 1.0,
            0,
            0,
            0
          ) >>> 0;
        }
        const fp = wasm.wasm_gpu_f32_ptr() >>> 0;
        return new Float32Array(wasm.memory.buffer, fp, got).slice();
      };

      const readScalarScale = (name) => {
        const v = stageVec(name);
        return v && v.length > 0 ? v[0] : 1.0;
      };

      this.invFreqsGlobal = stageRope(meta.rope_theta || 10000.0);
      this.invFreqsLocal = meta.has_local_rope
        ? stageRope(meta.local_theta || 10000.0)
        : this.invFreqsGlobal;
      this.outNorm = stageVec('output_norm.weight');

      // Queue per-worker shard batches so all N workers decode in parallel!
      const perWorker = Array.from({ length: this.nThreads }, () => []);
      let nextSlot = 0;

      const queueMat = (name, rowOffset, rowCount, scaleName) => {
        const ti = tMap[name];
        if (!ti) return -1;
        const [baseOff, , dtypeId, rowBytes, cols, totalRows] = ti;
        const r0 = rowOffset || 0;
        const nRows = rowCount || totalRows;
        const postScale = scaleName ? readScalarScale(scaleName) : 1.0;
        const slotId = nextSlot++;
        const chunk = Math.ceil(nRows / this.nThreads);
        for (let w = 0; w < this.nThreads; w++) {
          const s0 = w * chunk;
          const s1 = Math.min(nRows, s0 + chunk);
          const cnt = Math.max(0, s1 - s0);
          const byteStart = baseOff + (r0 + s0) * rowBytes;
          const byteLen = cnt * rowBytes;
          perWorker[w].push({
            slotId,
            dtypeId,
            rows: cnt,
            cols,
            rowStart: s0,
            postScale,
            rawBytes: cnt > 0 ? rawBytes.subarray(byteStart, byteStart + byteLen) : new Uint8Array(0),
          });
        }
        return slotId;
      };

      const flushShards = async () => {
        const results = await Promise.all(
          this.workers.map((w, idx) => {
            const batch = perWorker[idx];
            perWorker[idx] = [];
            if (!batch.length) return Promise.resolve(0);
            return new Promise((resolve, reject) => {
              const onMsg = (ev) => {
                const d = ev.data || {};
                if (d.type === 'loaded_shards') {
                  w.removeEventListener('message', onMsg);
                  resolve(d.totalBytes || 0);
                } else if (d.type === 'error') {
                  w.removeEventListener('message', onMsg);
                  reject(new Error(d.message));
                }
              };
              w.addEventListener('message', onMsg);
              w.postMessage({ type: 'load_shards', shards: batch });
            });
          })
        );
        for (const b of results) this.totalShardBytes += b;
      };

      if (onProgress) onProgress(`Sharding embeddings across ${this.nThreads} WASM cores...`);
      this.embSlot = queueMat('token_embd.weight', 0, vocab, null);
      if (meta.has_untied_lm_head && tMap['output.weight']) {
        this.lmHeadSlot = queueMat('output.weight', 0, vocab, null);
      } else {
        this.lmHeadSlot = this.embSlot;
      }
      await flushShards();

      this.layers = [];
      const sw = meta.sliding_window || 0;
      const noRopeStep = meta.no_rope_layer_step || 0;
      for (let li = 0; li < meta.n_layers; li++) {
        const pfx = `blk.${li}`;
        const attnNorm = stageVec(`${pfx}.attn_norm.weight`);
        const attnSubNorm = stageVec(`${pfx}.attn_sub_norm.weight`);
        const ffnNorm = stageVec(`${pfx}.ffn_norm.weight`);
        const ffnSubNorm = stageVec(`${pfx}.ffn_sub_norm.weight`);
        const postAttnNorm = stageVec(`${pfx}.post_attention_norm.weight`);
        const postFfnNorm = stageVec(`${pfx}.post_ffw_norm.weight`);
        const qNorm = stageVec(`${pfx}.attn_q_norm.weight`);
        const kNorm = stageVec(`${pfx}.attn_k_norm.weight`);
        const qBias = stageVec(`${pfx}.attn_q.bias`);
        const kBias = stageVec(`${pfx}.attn_k.bias`);
        const vBias = stageVec(`${pfx}.attn_v.bias`);

        let wq, wk, wv;
        if (tMap[`${pfx}.attn_q.weight`]) {
          wq = queueMat(`${pfx}.attn_q.weight`, 0, q_dim, `${pfx}.attn_q.weight.scale`);
          wk = queueMat(`${pfx}.attn_k.weight`, 0, kv_dim, `${pfx}.attn_k.weight.scale`);
          wv = queueMat(`${pfx}.attn_v.weight`, 0, kv_dim, `${pfx}.attn_v.weight.scale`);
        } else {
          const qkvName = `${pfx}.attn_qkv.weight`;
          wq = queueMat(qkvName, 0, q_dim, null);
          wk = queueMat(qkvName, q_dim, kv_dim, null);
          wv = queueMat(qkvName, q_dim + kv_dim, kv_dim, null);
        }
        const wo = queueMat(`${pfx}.attn_output.weight`, 0, d, `${pfx}.attn_output.weight.scale`);

        let wGate, wUp;
        if (tMap[`${pfx}.ffn_gate.weight`]) {
          wGate = queueMat(`${pfx}.ffn_gate.weight`, 0, d_ff, `${pfx}.ffn_gate.weight.scale`);
          wUp = queueMat(`${pfx}.ffn_up.weight`, 0, d_ff, `${pfx}.ffn_up.weight.scale`);
        } else {
          const upName = `${pfx}.ffn_up.weight`;
          wGate = queueMat(upName, 0, d_ff, null);
          wUp = queueMat(upName, d_ff, d_ff, null);
        }
        const wDown = queueMat(`${pfx}.ffn_down.weight`, 0, d, `${pfx}.ffn_down.weight.scale`);

        const isLocalSwa =
          sw > 0 &&
          (meta.arch === 'gemma3'
            ? (li + 1) % 6 !== 0
            : meta.arch === 'gemma2'
              ? li % 2 === 0
              : false);
        const skipRope = noRopeStep > 0 && (li + 1) % noRopeStep === 0;

        this.layers.push({
          attnNorm,
          attnSubNorm,
          ffnNorm,
          ffnSubNorm,
          postAttnNorm,
          postFfnNorm,
          qNorm,
          kNorm,
          qBias,
          kBias,
          vBias,
          wq,
          wk,
          wv,
          wo,
          wGate,
          wUp,
          wDown,
          isLocalSwa,
          skipRope,
        });

        // Flush every 4 layers so memory stays flat & progress ticks smoothly!
        if ((li + 1) % 4 === 0 || li + 1 === meta.n_layers) {
          await flushShards();
          if (onProgress) {
            onProgress(
              `Multi-Core WASM (${this.nThreads}T): staged ${li + 1}/${meta.n_layers} layers (${(
                this.totalShardBytes / 1048576
              ).toFixed(1)} MB Q8_32)...`
            );
          }
        }
      }

      // Allocate coordinator scratch & KV cache
      this.x = new Float32Array(d);
      this.xn = new Float32Array(Math.max(d, q_dim, d_ff));
      this.q = new Float32Array(q_dim);
      this.k = new Float32Array(kv_dim);
      this.v = new Float32Array(kv_dim);
      this.attnOut = new Float32Array(q_dim);
      this.proj = new Float32Array(d);
      this.gate = new Float32Array(d_ff);
      this.up = new Float32Array(d_ff);
      this.scores = new Float32Array(this.maxSeq);
      this.logits = new Float32Array(vocab);

      this.resetKv();
      await this._enterComputeLoop();
      return {
        threads: this.nThreads,
        shardMB: +(this.totalShardBytes / 1048576).toFixed(1),
      };
    }

    resetKv() {
      this.kvTokens = [];
      const kv_dim = this.meta.n_kv_heads * this.meta.head_dim;
      this.kvK = Array.from({ length: this.meta.n_layers }, () => new Float32Array(this.maxSeq * kv_dim));
      this.kvV = Array.from({ length: this.meta.n_layers }, () => new Float32Array(this.maxSeq * kv_dim));
    }

    forwardToken(tokenId, pos, computeLogits) {
      const m = this.meta;
      const d = m.d_model;
      const q_dim = m.q_dim;
      const nH = m.n_heads;
      const nKv = m.n_kv_heads;
      const hd = m.head_dim;
      const kv_dim = nKv * hd;
      const d_ff = m.d_ff;
      const eps = m.rms_eps || 1e-5;
      const embScale = m.embed_scale || 1.0;
      const attnScale = m.attn_scale || 1.0 / Math.sqrt(hd);
      const attnSoftcap = m.attn_logit_softcap || 0.0;
      const resScale = m.residual_scale || 1.0;
      const sw = m.sliding_window || 0;
      const actMode = m.ffn_act === 'relu2' ? 1 : m.ffn_act === 'geglu' ? 2 : m.use_relu2 ? 1 : 0;
      const headsPerKv = Math.max(1, (nH / nKv) | 0);

      const tid = Math.min(Math.max(0, tokenId | 0), m.vocab_size - 1);
      this._dispatchDequantRow(this.embSlot, tid, this.x, d);
      if (embScale !== 1.0) {
        for (let i = 0; i < d; i++) this.x[i] *= embScale;
      }

      const seqLen = pos + 1;
      for (let li = 0; li < m.n_layers; li++) {
        const L = this.layers[li];
        const xnD = this.xn.subarray(0, d);
        if (L.attnNorm) rmsNorm(xnD, this.x, L.attnNorm, d, eps);
        else xnD.set(this.x);

        this._dispatchMatvec3(L.wq, L.wk, L.wv, xnD, this.q, q_dim, this.k, kv_dim, this.v, kv_dim);

        if (L.qBias) for (let i = 0; i < q_dim; i++) this.q[i] += L.qBias[i];
        if (L.kBias) for (let i = 0; i < kv_dim; i++) this.k[i] += L.kBias[i];
        if (L.vBias) for (let i = 0; i < kv_dim; i++) this.v[i] += L.vBias[i];

        if (L.qNorm) headRmsNormInplace(this.q, L.qNorm, nH, hd, eps);
        if (L.kNorm) headRmsNormInplace(this.k, L.kNorm, nKv, hd, eps);

        if (!L.skipRope) {
          const freqs = L.isLocalSwa ? this.invFreqsLocal : this.invFreqsGlobal;
          applyRopeInplace(this.q, nH, hd, m.rot_dim, pos, freqs, !!m.neox_rope);
          applyRopeInplace(this.k, nKv, hd, m.rot_dim, pos, freqs, !!m.neox_rope);
        }

        // Write K, V into layer cache
        const kCache = this.kvK[li];
        const vCache = this.kvV[li];
        const kvBase = pos * kv_dim;
        kCache.set(this.k, kvBase);
        vCache.set(this.v, kvBase);

        // Causal GQA Attention
        const tStart = L.isLocalSwa && sw > 0 && seqLen > sw ? seqLen - sw : 0;
        for (let h = 0; h < nH; h++) {
          const kvH = (h / headsPerKv) | 0;
          const qOff = h * hd;
          const kvOff = kvH * hd;
          let maxS = -Infinity;
          for (let t = tStart; t < seqLen; t++) {
            const kOff = t * kv_dim + kvOff;
            let dot = 0.0;
            for (let i = 0; i < hd; i++) dot += this.q[qOff + i] * kCache[kOff + i];
            let s = dot * attnScale;
            if (attnSoftcap > 0.0) s = attnSoftcap * Math.tanh(s / attnSoftcap);
            this.scores[t] = s;
            if (s > maxS) maxS = s;
          }
          let sumE = 0.0;
          for (let t = tStart; t < seqLen; t++) {
            const e = Math.exp(this.scores[t] - maxS);
            this.scores[t] = e;
            sumE += e;
          }
          const invSum = 1.0 / sumE;
          for (let i = 0; i < hd; i++) this.attnOut[qOff + i] = 0.0;
          for (let t = tStart; t < seqLen; t++) {
            const w = this.scores[t] * invSum;
            const vOff = t * kv_dim + kvOff;
            for (let i = 0; i < hd; i++) this.attnOut[qOff + i] += w * vCache[vOff + i];
          }
        }

        let oIn = this.attnOut;
        if (L.attnSubNorm) {
          oIn = this.xn.subarray(0, q_dim);
          rmsNorm(oIn, this.attnOut, L.attnSubNorm, q_dim, eps);
        }
        this._dispatchMatvec(L.wo, oIn, this.proj, d);
        if (L.postAttnNorm) rmsNorm(this.proj, this.proj, L.postAttnNorm, d, eps);
        for (let i = 0; i < d; i++) this.x[i] += this.proj[i] * resScale;

        // FFN
        if (L.ffnNorm) rmsNorm(xnD, this.x, L.ffnNorm, d, eps);
        else xnD.set(this.x);

        this._dispatchMatvec2(L.wGate, L.wUp, xnD, this.gate, d_ff, this.up, d_ff);
        for (let i = 0; i < d_ff; i++) {
          const g = this.gate[i];
          let a;
          if (actMode === 1) {
            const r = g > 0.0 ? g : 0.0;
            a = r * r;
          } else if (actMode === 2) {
            a = 0.5 * g * (1.0 + Math.tanh(0.7978845608 * (g + 0.044715 * g * g * g)));
          } else {
            a = g / (1.0 + Math.exp(-g));
          }
          this.gate[i] = a * this.up[i];
        }
        let dIn = this.gate;
        if (L.ffnSubNorm) {
          dIn = this.xn.subarray(0, d_ff);
          rmsNorm(dIn, this.gate, L.ffnSubNorm, d_ff, eps);
        }
        this._dispatchMatvec(L.wDown, dIn, this.proj, d);
        if (L.postFfnNorm) rmsNorm(this.proj, this.proj, L.postFfnNorm, d, eps);
        for (let i = 0; i < d; i++) this.x[i] += this.proj[i] * resScale;
      }

      if (pos < this.kvTokens.length) this.kvTokens[pos] = tid;
      else this.kvTokens.push(tid);

      if (!computeLogits) return null;

      const xnD = this.xn.subarray(0, d);
      rmsNorm(xnD, this.x, this.outNorm, d, eps);
      this._dispatchMatvec(this.lmHeadSlot, xnD, this.logits, m.vocab_size);
      const ls = m.logit_scale || 1.0;
      const fsc = m.final_logit_softcap || 0.0;
      if (ls !== 1.0 || fsc > 0.0) {
        for (let i = 0; i < m.vocab_size; i++) {
          let v = this.logits[i] * ls;
          if (fsc > 0.0) v = fsc * Math.tanh(v / fsc);
          this.logits[i] = v;
        }
      }
      return this.logits;
    }

    prefillIncremental(promptIds) {
      if (!promptIds.length) return { reused: 0, prefilled: 0, logits: this.logits };
      const maxReuse = Math.max(0, promptIds.length - 1);
      let reuse = 0;
      const lim = Math.min(this.kvTokens.length, maxReuse);
      while (reuse < lim && this.kvTokens[reuse] === promptIds[reuse]) reuse++;
      this.kvTokens.length = reuse;
      let lastLogits = this.logits;
      for (let i = reuse; i < promptIds.length; i++) {
        lastLogits = this.forwardToken(promptIds[i], i, i + 1 === promptIds.length);
      }
      return { reused: reuse, prefilled: promptIds.length - reuse, logits: lastLogits };
    }

    kvLength() {
      return this.kvTokens.length;
    }

    dispose() {
      try {
        this._exitComputeLoop();
      } catch (_) {}
      for (const w of this.workers) {
        try {
          w.terminate();
        } catch (_) {}
      }
      this.workers = [];
      this.layers = [];
      this.kvK = [];
      this.kvV = [];
      this.kvTokens = [];
    }
  }

  globalScope.MultiCoreWasmLlmEngine = MultiCoreWasmLlmEngine;
})(typeof self !== 'undefined' ? self : globalThis);
