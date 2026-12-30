/* Tintype inference worker.
   Runs model download, ONNX Runtime Web initialization, and every forward pass
   off the main UI thread so the page stays responsive and model switches can
   terminate old work immediately. */

const ORT_VERSION = "1.21.0";
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

let ortReady = false;
let session = null;

function ensureOrt() {
  if (ortReady) return;
  importScripts(`${ORT_BASE}ort.min.js`);
  if (typeof ort === "undefined") {
    throw new Error("ONNX Runtime Web failed to load");
  }
  ort.env.wasm.wasmPaths = ORT_BASE;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;
  ortReady = true;
}

async function fetchWithProgress(url, id) {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Model download failed (HTTP ${resp.status})`);
  }
  const total = parseInt(resp.headers.get("content-length") || "0", 10) || 0;
  if (!resp.body || !resp.body.getReader) {
    const ab = await resp.arrayBuffer();
    return new Uint8Array(ab);
  }

  const reader = resp.body.getReader();
  let loaded = 0;
  let lastPost = 0;

  if (total > 0) {
    const out = new Uint8Array(total);
    let offset = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (offset + value.byteLength <= total) {
        out.set(value, offset);
      }
      offset += value.byteLength;
      loaded = offset;
      const now = performance.now();
      if (now - lastPost > 80) {
        lastPost = now;
        self.postMessage({ type: "progress", id, loaded, total });
      }
    }
    self.postMessage({ type: "progress", id, loaded: total, total });
    return offset === total ? out : out.subarray(0, offset);
  }

  const chunks = [];
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastPost > 120) {
      lastPost = now;
      self.postMessage({ type: "progress", id, loaded, total: 0 });
    }
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

self.onmessage = async (e) => {
  const msg = e.data;
  if (!msg) return;

  if (msg.type === "load") {
    const { id, modelUrl } = msg;
    try {
      ensureOrt();
      if (session) {
        try {
          await session.release();
        } catch (_) {}
        session = null;
      }
      let bytes = await fetchWithProgress(modelUrl, id);
      self.postMessage({ type: "phase", id, phase: "init" });
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      bytes = null;
      self.postMessage({ type: "loaded", id });
    } catch (err) {
      self.postMessage({
        type: "error",
        id,
        message: err && err.message ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "run") {
    const { id, inputIds, seqLen } = msg;
    try {
      if (!session) throw new Error("Model not loaded");
      const tensor = new ort.Tensor("int64", inputIds, [1, seqLen]);
      const outputs = await session.run({ input_ids: tensor });
      const raw = outputs.logits.data;
      const logits = new Float32Array(raw.length);
      logits.set(raw);
      self.postMessage({ type: "logits", id, logits }, [logits.buffer]);
    } catch (err) {
      self.postMessage({
        type: "error",
        id,
        message: err && err.message ? err.message : String(err),
      });
    }
  }
};
