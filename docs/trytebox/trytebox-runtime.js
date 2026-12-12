// Zero-dependency Trytebox WASM Runtime Core (works in Browser Workers & Node v24).
// All WASM pointers are coerced with `>>> 0` to remain safe above 2 GiB linear memory.

const td = new TextDecoder();
const te = new TextEncoder();

export class TryteboxRuntime {
  /** @param {WebAssembly.Instance} instance */
  constructor(instance) {
    this.instance = instance;
    this.ex = instance.exports;
    this.defaultVmId = 0;
    this.baseSnapId = 0;
    this.tier2Loaded = false;
  }

  /** @param {Uint8Array | ArrayBuffer} wasmBytes */
  static async fromBytes(wasmBytes) {
    const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new TryteboxRuntime(instance);
  }

  _withBuf(u8, fn) {
    const len = u8.length;
    const ptr = this.ex.tb_alloc(len || 1) >>> 0;
    if (ptr === 0) throw new Error("trytebox WASM out of memory");
    if (len > 0) {
      new Uint8Array(this.ex.memory.buffer, ptr, len).set(u8);
    }
    try {
      return fn(ptr, len);
    } finally {
      this.ex.tb_free(ptr, len || 1);
    }
  }

  _readLastOut() {
    const ptr = this.ex.tb_last_out_ptr() >>> 0;
    const len = this.ex.tb_last_out_len() >>> 0;
    return new Uint8Array(this.ex.memory.buffer.slice(ptr, ptr + len));
  }

  _resolveVm(vmId) {
    const id = vmId || this.defaultVmId;
    if (!id) throw new Error("trytebox VM not initialized");
    return id;
  }

  createVm({ ramMb = 128, seed = 0x2026cafe, deterministic = true } = {}) {
    const lo = seed >>> 0;
    const hi = Math.floor(seed / 0x100000000) >>> 0;
    const id = this.ex.tb_create(ramMb >>> 0, lo, hi, deterministic ? 1 : 0) >>> 0;
    if (!id) throw new Error("tb_create failed");
    if (!this.defaultVmId) this.defaultVmId = id;
    return id;
  }

  forkVm(vmId) {
    const src = this._resolveVm(vmId);
    const child = this.ex.tb_fork_vm(src) >>> 0;
    if (!child) throw new Error("tb_fork_vm failed");
    return child;
  }

  destroyVm(vmId) {
    const id = this._resolveVm(vmId);
    const rc = this.ex.tb_destroy(id);
    if (id === this.defaultVmId) this.defaultVmId = 0;
    return rc === 0;
  }

  loadRootfsLayer(archiveBytes, vmId) {
    const id = this._resolveVm(vmId);
    const u8 = archiveBytes instanceof Uint8Array ? archiveBytes : new Uint8Array(archiveBytes);
    const n = this._withBuf(u8, (p, l) => this.ex.tb_load_rootfs(id, p, l));
    if (n < 0) throw new Error(`tb_load_rootfs failed (${n})`);
    return n;
  }

  markBaselineSnapshot(vmId) {
    const id = this._resolveVm(vmId);
    this.baseSnapId = this.ex.tb_snapshot_create(id) >>> 0;
    return this.baseSnapId;
  }

  clearInputs(vmId) {
    const id = this._resolveVm(vmId);
    if (typeof this.ex.tb_inputs_clear === "function") {
      const rc = this.ex.tb_inputs_clear(id);
      if (rc !== 0) throw new Error(`tb_inputs_clear failed (${rc})`);
    }
  }

  mountInputs(files, vmId, { replace = false } = {}) {
    const id = this._resolveVm(vmId);
    if (replace) this.clearInputs(id);
    let count = 0;
    for (const [relPath, content] of Object.entries(files)) {
      const data = typeof content === "string" ? te.encode(content) : new Uint8Array(content);
      const rc = this._withBuf(te.encode(relPath), (rp, rl) =>
        this._withBuf(data, (dp, dl) => this.ex.tb_inputs_write(id, rp, rl, dp, dl))
      );
      if (rc !== 0) throw new Error(`tb_inputs_write(${relPath}) failed (${rc})`);
      count++;
    }
    return count;
  }

  hasPath(path, vmId) {
    const id = this._resolveVm(vmId);
    const n = this._withBuf(te.encode(path), (pp, pl) => this.ex.tb_fs_read(id, pp, pl));
    return n >= 0;
  }

  shellExec(command, { cwd = "/workspace", stdin = "", maxInstructions = 200_000_000, vmId } = {}) {
    const id = this._resolveVm(vmId);
    const lo = maxInstructions >>> 0;
    const hi = Math.floor(maxInstructions / 0x100000000) >>> 0;
    const inU8 = typeof stdin === "string" ? te.encode(stdin) : new Uint8Array(stdin);
    return this._withBuf(te.encode(command), (cp, cl) =>
      this._withBuf(te.encode(cwd), (wp, wl) =>
        this._withBuf(inU8, (ip, il) => {
          const n = this.ex.tb_shell_exec(id, cp, cl, wp, wl, ip, il, lo, hi);
          const out = td.decode(this._readLastOut());
          if (n <= 0) throw new Error(`tb_shell_exec failed (${n}): ${out}`);
          return JSON.parse(out);
        })
      )
    );
  }

  pythonExec(code, { cwd = "/workspace", stdin = "", maxInstructions = 400_000_000, vmId } = {}) {
    const id = this._resolveVm(vmId);
    const lo = maxInstructions >>> 0;
    const hi = Math.floor(maxInstructions / 0x100000000) >>> 0;
    const inU8 = typeof stdin === "string" ? te.encode(stdin) : new Uint8Array(stdin);
    return this._withBuf(te.encode(code), (cp, cl) =>
      this._withBuf(te.encode(cwd), (wp, wl) =>
        this._withBuf(inU8, (ip, il) => {
          const n = this.ex.tb_python_exec(id, cp, cl, wp, wl, ip, il, lo, hi);
          const out = td.decode(this._readLastOut());
          if (n <= 0) throw new Error(`tb_python_exec failed (${n}): ${out}`);
          return JSON.parse(out);
        })
      )
    );
  }

  fsWrite(path, content, { mode = 0o644, vmId } = {}) {
    const id = this._resolveVm(vmId);
    const data = typeof content === "string" ? te.encode(content) : new Uint8Array(content);
    const rc = this._withBuf(te.encode(path), (pp, pl) =>
      this._withBuf(data, (dp, dl) => this.ex.tb_fs_write(id, pp, pl, dp, dl, mode >>> 0))
    );
    if (rc !== 0) throw new Error(`tb_fs_write(${path}) failed (${rc})`);
    return { ok: true, path, bytes: data.length, fs_root: this.merkleRoot("/workspace", id) };
  }

  fsRead(path, { encoding = "utf8", vmId } = {}) {
    const id = this._resolveVm(vmId);
    const n = this._withBuf(te.encode(path), (pp, pl) => this.ex.tb_fs_read(id, pp, pl));
    if (n < 0) throw new Error(`tb_fs_read(${path}) not found (${n})`);
    const raw = this._readLastOut();
    return encoding === "bytes" ? raw : td.decode(raw);
  }

  fsList(dir = "/workspace", vmId) {
    const id = this._resolveVm(vmId);
    const n = this._withBuf(te.encode(dir), (dp, dl) => this.ex.tb_fs_list(id, dp, dl));
    if (n < 0) throw new Error(`tb_fs_list(${dir}) failed (${n})`);
    return JSON.parse(td.decode(this._readLastOut()));
  }

  fsDiff(sinceSnapId, prefix = "/workspace", vmId) {
    const id = this._resolveVm(vmId);
    const snap = sinceSnapId || this.baseSnapId;
    const n = this._withBuf(te.encode(prefix), (pp, pl) => this.ex.tb_fs_diff(id, snap >>> 0, pp, pl));
    if (n < 0) throw new Error(`tb_fs_diff failed (${n})`);
    return JSON.parse(td.decode(this._readLastOut()));
  }

  exportWorkspaceTar(prefix = "/workspace", sinceSnapId = 0, vmId) {
    const id = this._resolveVm(vmId);
    const n = this._withBuf(te.encode(prefix), (pp, pl) =>
      this.ex.tb_fs_export_tar(id, sinceSnapId >>> 0, pp, pl)
    );
    if (n < 0) throw new Error(`tb_fs_export_tar failed (${n})`);
    return this._readLastOut();
  }

  merkleRoot(prefix = "/", vmId) {
    const id = this._resolveVm(vmId);
    const n = this._withBuf(te.encode(prefix), (pp, pl) => this.ex.tb_fs_merkle_root(id, pp, pl));
    if (n < 0) throw new Error(`tb_fs_merkle_root failed (${n})`);
    return td.decode(this._readLastOut());
  }

  rollback(steps = 1, vmId) {
    const id = this._resolveVm(vmId);
    const rc = this.ex.tb_rollback(id, steps >>> 0);
    if (rc !== 0) throw new Error(`tb_rollback(${steps}) failed: no snapshot available`);
    return { ok: true, steps, fs_root: this.merkleRoot("/workspace", id) };
  }

  checkpointCreate(name, vmId) {
    const id = this._resolveVm(vmId);
    const rc = this._withBuf(te.encode(name), (np, nl) => this.ex.tb_checkpoint_create(id, np, nl));
    if (rc !== 0) throw new Error(`tb_checkpoint_create(${name}) failed`);
    return { ok: true, name };
  }

  checkpointRestore(name, vmId) {
    const id = this._resolveVm(vmId);
    const rc = this._withBuf(te.encode(name), (np, nl) => this.ex.tb_checkpoint_restore(id, np, nl));
    if (rc !== 0) throw new Error(`tb_checkpoint_restore(${name}) failed`);
    return { ok: true, name, fs_root: this.merkleRoot("/workspace", id) };
  }
}
