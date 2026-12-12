// Lazy-loaded trytebox Linux Sandbox controller for bitnet-tryte Tab 1.
// Fetches pre-built WASM + Alpine + Tier 2 assets same-origin from blobicue.github.io/trytebox/
// (or local ./trytebox/ when present during offline development), keeping bitnet-tryte slim.

const PAGES_BASE = "https://blobicue.github.io/trytebox/";

export function createTryteboxController(host) {
  const { $, getRagDocs, signExecReceipt, isAutoSignEnabled } = host;
  let mod = null;
  let client = null;
  let initPromise = null;
  let ready = false;
  let bound = false;

  function log(line) {
    const el = $("tb-term");
    if (!el) return;
    const next = (el.textContent ? el.textContent + "\n" : "") + String(line);
    el.textContent = next.length > 24000 ? "...(truncated)...\n" + next.slice(-24000) : next;
    el.scrollTop = el.scrollHeight;
  }

  function setStatus(txt, color = "var(--muted)") {
    const el = $("tb-status");
    if (!el) return;
    el.textContent = `(${txt})`;
    el.style.color = color;
  }

  function enableControls(on) {
    ["btn-tb-rollback", "btn-tb-diff", "btn-tb-export"].forEach((id) => {
      if ($(id)) $(id).disabled = !on;
    });
  }

  async function resolveAssetBase() {
    if (location.hostname === "127.0.0.1" || location.hostname === "localhost") {
      try {
        const localUrl = new URL("./trytebox/manifest.json", location.href).href;
        const r = await fetch(localUrl);
        if (r.ok) return { base: new URL("./trytebox/", location.href).href, manifest: await r.json() };
      } catch (_) {}
    }
    const r = await fetch(`${PAGES_BASE}manifest.json`);
    if (!r.ok) throw new Error(`Failed to fetch trytebox manifest (${r.status})`);
    return { base: PAGES_BASE, manifest: await r.json() };
  }

  function makeWorkerSpec(workerScriptUrl) {
    const sameOrigin = new URL(workerScriptUrl).origin === location.origin;
    // Use a blob: ES-module shim whenever cross-origin OR crossOriginIsolated (COEP: credentialless),
    // because a Dedicated Worker outside coi-serviceworker.js's /bitnet-tryte/ scope (e.g. /trytebox/)
    // lacks COEP headers on GitHub Pages, whereas a blob: Worker inherits the document's COEP policy.
    if (sameOrigin && !window.crossOriginIsolated) {
      return { url: workerScriptUrl, blobUrl: null };
    }
    const shim = `import ${JSON.stringify(workerScriptUrl)};`;
    const blobUrl = URL.createObjectURL(new Blob([shim], { type: "text/javascript" }));
    return { url: blobUrl, blobUrl };
  }

  async function syncInputs() {
    if (!client) return 0;
    const files = {};
    for (const [name, txt] of getRagDocs()) {
      const clean = String(name || "doc.txt")
        .replace(/^\/+/, "")
        .split("/")
        .filter((p) => p && p !== "." && p !== "..")
        .join("/") || "doc.txt";
      files[clean] = String(txt || "");
    }
    const res = await client.call("mount_inputs", { files, replace: true });
    return res && res.mounted ? res.mounted : Object.keys(files).length;
  }

  async function ensure() {
    if (ready && client) return client;
    if (initPromise) return initPromise;
    initPromise = (async () => {
      let blobUrl = null;
      let nextClient = null;
      try {
        setStatus("Loading trytebox...", "var(--cyan)");
        const { base, manifest } = await resolveAssetBase();
        mod = await import(`${base}trytebox-client.js`);
        const spec = makeWorkerSpec(`${base}trytebox-worker.js`);
        blobUrl = spec.blobUrl;
        nextClient = new mod.TryteboxClient(spec.url, {
          onProgress: (p) => {
            if (p.stage === "tier2") {
              setStatus(
                p.status === "ready" || p.status === "cache-hit"
                  ? `Alpine + Python 3.14 / Git Ready (${p.status})`
                  : `Loading Tier 2 (${p.status})...`,
                p.status === "ready" || p.status === "cache-hit" ? "var(--emerald)" : "var(--cyan)"
              );
            } else {
              setStatus(`${p.stage}: ${p.status}`, "var(--cyan)");
            }
          },
        });
        const info = await nextClient.init({
          wasmUrl: `${base}${manifest.wasm.file}`,
          wasmSha256: manifest.wasm.sha256,
          baseUrl: `${base}${manifest.base.file}`,
          baseSha256: manifest.base.sha256,
          tier2Url: `${base}${manifest.tier2.file}`,
          tier2Sha256: manifest.tier2.sha256,
          ramMb: 128,
          deterministic: true,
        });
        client = nextClient;
        const mounted = await syncInputs();
        ready = true;
        enableControls(true);
        setStatus(`Alpine Ready · ${info.baseEntries} entries · /inputs=${mounted}`, "var(--emerald)");
        log(`[trytebox] Booted VM #${info.vmId} (${info.baseEntries} entries, fs_root=${info.fs_root.slice(0, 12)}, /inputs=${mounted})`);
        return client;
      } catch (err) {
        if (nextClient) {
          try { nextClient.terminate(); } catch (_) {}
        }
        client = null;
        ready = false;
        enableControls(false);
        initPromise = null;
        setStatus(`Error: ${err.message}`, "#f87171");
        log(`[trytebox] Boot error: ${err.message}`);
        throw err;
      } finally {
        if (blobUrl) {
          try { URL.revokeObjectURL(blobUrl); } catch (_) {}
        }
      }
    })();
    return initPromise;
  }

  async function runTool(name, args = {}) {
    const c = await ensure();
    await syncInputs();
    const res = await mod.dispatchAgentTool(c, name, args);
    if (name === "python_exec" || (name === "shell_exec" && /\b(python3?|sqlite3|jq|git)\b/.test(String(args.command || "")))) {
      setStatus("Alpine + Python 3.14 / SQLite / jq / Git Ready", "var(--emerald)");
    }
    return {
      text: res.text,
      receipt: res.receipt || null,
      sandboxMutating: name === "shell_exec" || name === "python_exec" || name === "fs_write",
    };
  }

  async function runDrawerCommand(toolName, raw) {
    const trimmed = String(raw || "").trim();
    if (!trimmed) return;
    try {
      log(toolName === "python_exec" ? `>>> ${trimmed}` : `$ ${trimmed}`);
      const res = await runTool(
        toolName,
        toolName === "python_exec" ? { code: trimmed } : { command: trimmed }
      );
      log(res.text);
      if (isAutoSignEnabled() && res.receipt) {
        const signed = signExecReceipt(toolName, trimmed, res.receipt);
        if (signed && signed.execRcpt && signed.rep && signed.rep.valid) {
          log(`  ⛓ .tchain #${signed.execRcpt.height} · exec=${signed.execRcpt.receipt_sha256.slice(0, 12)}.. ✓Ed25519`);
        }
      }
    } catch (err) {
      log(`[error] ${err.message}`);
    }
  }

  function bindDrawerControls() {
    if (bound) return;
    bound = true;
    if ($("btn-tb-rollback")) {
      $("btn-tb-rollback").addEventListener("click", async () => {
        try {
          const r = await (await ensure()).rollback(1);
          log(`[trytebox] ↩ Rolled back ${r.steps} step(s) (fs_root=${(r.fs_root || "").slice(0, 12)})`);
        } catch (err) {
          log(`[trytebox] Rollback: ${err.message}`);
        }
      });
    }
    if ($("btn-tb-diff")) {
      $("btn-tb-diff").addEventListener("click", async () => {
        try {
          const r = await (await ensure()).fsDiff(0, "/workspace");
          const ch = (r && r.changes) || [];
          log(ch.length ? "[trytebox] /workspace diff:\n" + ch.map((c) => `  ${c.kind || "M"} ${c.path}`).join("\n") : "[trytebox] /workspace diff: (clean)");
        } catch (err) {
          log(`[trytebox] Diff error: ${err.message}`);
        }
      });
    }
    if ($("btn-tb-export")) {
      $("btn-tb-export").addEventListener("click", async () => {
        try {
          const r = await (await ensure()).exportWorkspaceTar("/workspace", 0);
          if (!r || !r.tar || !r.tar.byteLength) return log("[trytebox] Export: /workspace is empty");
          const a = document.createElement("a");
          a.href = URL.createObjectURL(new Blob([r.tar], { type: "application/x-tar" }));
          a.download = "trytebox-workspace.tar";
          a.click();
          setTimeout(() => URL.revokeObjectURL(a.href), 5000);
          log(`[trytebox] Exported trytebox-workspace.tar (${r.tar.byteLength} B)`);
        } catch (err) {
          log(`[trytebox] Export error: ${err.message}`);
        }
      });
    }
  }

  return {
    bindDrawerControls,
    ensure,
    syncInputs,
    runTool,
    runDrawerCommand,
    rollback: async (steps = 1) => (await ensure()).rollback(steps),
    log,
    isReady: () => ready,
  };
}
