// Zero-dependency main-thread SDK + 5-tool LLM schema for `bitnet-tryte` Tab 1 Agent.

/**
 * Tight 5-tool schema tailored for 0.5B-3B local models in `bitnet-tryte`:
 * `shell_exec`, `python_exec`, `fs_read`, `fs_write`, `vm_rollback`.
 */
export const TRYTEBOX_AGENT_TOOLS = [
  {
    type: "function",
    function: {
      name: "shell_exec",
      description:
        "Run a shell command in the sandboxed Alpine Linux VM (cwd=/workspace; /inputs is read-only). Auto-snapshots before execution.",
      parameters: {
        type: "object",
        properties: {
          command: { type: "string", description: "POSIX sh command to execute" },
          cwd: { type: "string", description: "Working directory (default: /workspace)" },
        },
        required: ["command"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "python_exec",
      description:
        "Run Python 3.14 code directly (stdlib: json, math, sqlite3, hashlib, csv, re, pathlib) in /workspace without shell escaping.",
      parameters: {
        type: "object",
        properties: {
          code: { type: "string", description: "Python 3 source code to execute" },
          cwd: { type: "string", description: "Working directory (default: /workspace)" },
        },
        required: ["code"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "fs_read",
      description: "Read a UTF-8 file from /workspace or read-only /inputs.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string", description: "Absolute path (e.g. /inputs/data.json or /workspace/out.txt)" },
        },
        required: ["path"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "fs_write",
      description: "Write a UTF-8 file inside /workspace (auto-snapshots before writing).",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string", description: "Absolute path inside /workspace" },
          content: { type: "string", description: "File contents to write" },
        },
        required: ["path", "content"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "vm_rollback",
      description: "Undo the last N mutating tool calls using instant Copy-on-Write VM snapshots.",
      parameters: {
        type: "object",
        properties: {
          steps: { type: "integer", description: "Number of steps to roll back (default: 1)" },
        },
      },
    },
  },
];

export class TryteboxClient {
  /** @param {string | URL} workerUrl */
  constructor(workerUrl, { onProgress } = {}) {
    this.worker = new Worker(workerUrl, { type: "module" });
    this._nextId = 1;
    this._pending = new Map();
    this.onProgress = onProgress || null;

    this.worker.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === "progress") {
        if (this.onProgress) this.onProgress(msg);
        return;
      }
      const p = this._pending.get(msg.id);
      if (!p) return;
      this._pending.delete(msg.id);
      if (msg.ok) p.resolve(msg.result);
      else p.reject(new Error(msg.error || "trytebox worker error"));
    };

    this.worker.onerror = (ev) => {
      const err = new Error(ev && ev.message ? `trytebox worker crashed: ${ev.message}` : "trytebox worker error");
      for (const p of this._pending.values()) p.reject(err);
      this._pending.clear();
    };
  }

  call(op, payload = {}) {
    const id = this._nextId++;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, op, payload });
    });
  }

  init(opts) { return this.call("init", opts); }
  loadTier2(opts = {}) { return this.call("load_tier2", opts); }
  mountInputs(files, vmId) { return this.call("mount_inputs", { files, vmId }); }
  shellExec(command, opts = {}) { return this.call("shell_exec", { command, ...opts }); }
  pythonExec(code, opts = {}) { return this.call("python_exec", { code, ...opts }); }
  fsRead(path, opts = {}) { return this.call("fs_read", { path, ...opts }); }
  fsWrite(path, content, opts = {}) { return this.call("fs_write", { path, content, ...opts }); }
  fsList(dir = "/workspace", vmId) { return this.call("fs_list", { dir, vmId }); }
  fsDiff(sinceSnapId, prefix = "/workspace", vmId) { return this.call("fs_diff", { sinceSnapId, prefix, vmId }); }
  exportWorkspaceTar(prefix = "/workspace", sinceSnapId = 0, vmId) {
    return this.call("export_workspace_tar", { prefix, sinceSnapId, vmId });
  }
  rollback(steps = 1, vmId) { return this.call("vm_rollback", { steps, vmId }); }
  checkpointCreate(name, vmId) { return this.call("checkpoint_create", { name, vmId }); }
  checkpointRestore(name, vmId) { return this.call("checkpoint_restore", { name, vmId }); }
  forkVm(vmId) { return this.call("fork_vm", { vmId }); }
  destroyVm(vmId) { return this.call("destroy_vm", { vmId }); }

  terminate() {
    this.worker.terminate();
  }
}

/**
 * Unified tool dispatcher for `bitnet-tryte`'s agent loop.
 * Returns `{ text, receipt, exit_code }` so `bitnet-tryte` can both feed `text`
 * back to the LLM and Ed25519-sign `receipt.receipt_sha256` into `.tchain` (`BlockKind::ExecReceipt = 6`).
 */
export async function dispatchAgentTool(client, toolName, args = {}, vmId) {
  switch (toolName) {
    case "shell_exec": {
      const r = await client.shellExec(args.command || "", { cwd: args.cwd || "/workspace", vmId });
      const text = [
        r.stdout ? r.stdout.trimEnd() : "",
        r.stderr ? `[stderr]\n${r.stderr.trimEnd()}` : "",
        `[exit=${r.exit_code} insns=${r.instructions_used}${r.timed_out ? " TIMED_OUT" : ""}]`,
      ].filter(Boolean).join("\n");
      return { text, receipt: r.receipt, exit_code: r.exit_code };
    }
    case "python_exec": {
      const r = await client.pythonExec(args.code || "", { cwd: args.cwd || "/workspace", vmId });
      const text = [
        r.stdout ? r.stdout.trimEnd() : "",
        r.stderr ? `[stderr]\n${r.stderr.trimEnd()}` : "",
        `[exit=${r.exit_code} insns=${r.instructions_used}${r.timed_out ? " TIMED_OUT" : ""}]`,
      ].filter(Boolean).join("\n");
      return { text, receipt: r.receipt, exit_code: r.exit_code };
    }
    case "fs_read": {
      const r = await client.fsRead(args.path || "", { vmId });
      return { text: r.content, receipt: null, exit_code: 0 };
    }
    case "fs_write": {
      const r = await client.fsWrite(args.path || "", args.content ?? "", { vmId });
      return { text: `Wrote ${r.bytes} bytes to ${r.path} (fs_root=${r.fs_root.slice(0, 12)})`, receipt: null, exit_code: 0 };
    }
    case "vm_rollback": {
      const r = await client.rollback(args.steps || 1, vmId);
      return { text: `Rolled back ${r.steps} step(s) (fs_root=${r.fs_root.slice(0, 12)})`, receipt: null, exit_code: 0 };
    }
    default:
      throw new Error(`Unknown trytebox tool: ${toolName}`);
  }
}
