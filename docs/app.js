/**
 * Tintype: client-side parallel text-diffusion writing playground.
 * Runs ONNX Runtime Web directly in the browser with zero backend.
 */

import { TintypeTokenizer } from "./tokenizer.js?v=7";

const MODELS = {
  pocket: { label: "Pocket", repo: "rexmhall09/tintype-pocket", localDir: "./model" },
  portrait: { label: "Portrait", repo: "rexmhall09/tintype-portrait", localDir: "./model-portrait" },
  folio: { label: "Folio", repo: "rexmhall09/tintype-folio", localDir: "./model-folio" },
};
const URL_PARAMS = new URLSearchParams(window.location.search);
const RAW_MODEL_PARAM = (URL_PARAMS.get("model") || "").trim();
const INITIAL_SIZE = MODELS[RAW_MODEL_PARAM.toLowerCase()] ? RAW_MODEL_PARAM.toLowerCase() : "portrait";
const CUSTOM_HF_REPO = RAW_MODEL_PARAM && !MODELS[RAW_MODEL_PARAM.toLowerCase()] ? RAW_MODEL_PARAM : null;
const IS_MAC = typeof navigator !== "undefined" && /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent);
const STORAGE_KEY = "tintype_draft_v1";
const WORKER_URL = "./worker.js?v=7";

const IDLE_WORDS = [
  " harbor", " lantern", " glass", " midnight", " quiet", " rain", " cedar", " frost",
  " shadow", " brass", " paper", " window", " silver", " tide", " ember", " echo",
  " river", " margin", " stone", " autumn", " compass", " thread", " stillness", " gold",
];

// Only a local copy of the site can have ./model beside it, so the public page never
// probes for it and never logs a 404.
function isLocalHost() {
  const h = window.location.hostname;
  return (
    h === "" || h === "localhost" || h === "0.0.0.0" || h === "[::1]" || h.endsWith(".local") ||
    /^(127|10)\./.test(h) || /^192\.168\./.test(h) || /^172\.(1[6-9]|2\d|3[01])\./.test(h)
  );
}

async function resolveModelBase(sizeKey) {
  const spec = MODELS[sizeKey] || MODELS.portrait;
  const repo = CUSTOM_HF_REPO || spec.repo;
  const hfBase = `https://huggingface.co/${repo}/resolve/main`;
  if (!isLocalHost() || CUSTOM_HF_REPO) return { base: hfBase, repo };
  try {
    const probe = await fetch(`${spec.localDir}/config.json`, { method: "HEAD" });
    if (probe.ok) return { base: spec.localDir, repo };
  } catch (_) {}
  return { base: hfBase, repo };
}

const els = {
  statusWrap: document.getElementById("statusWrap"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  btnRetryLoad: document.getElementById("btnRetryLoad"),
  modelSelect: document.getElementById("modelSelect"),
  exampleSelect: document.getElementById("exampleSelect"),
  hfLink: document.getElementById("hfLink"),
  plateFrame: document.getElementById("plateFrame"),
  tabCompose: document.getElementById("tabCompose"),
  tabPlate: document.getElementById("tabPlate"),
  composeView: document.getElementById("composeView"),
  plateView: document.getElementById("plateView"),
  captionCompose: document.getElementById("captionCompose"),
  captionPlate: document.getElementById("captionPlate"),
  emulsionCanvas: document.getElementById("emulsionCanvas"),
  veilCanvas: document.getElementById("veilCanvas"),
  washCanvas: document.getElementById("washCanvas"),
  selectionIdle: document.getElementById("selectionIdle"),
  selectionBar: document.getElementById("selectionBar"),
  selContinue: document.getElementById("selContinue"),
  selRewrite: document.getElementById("selRewrite"),
  selExpand: document.getElementById("selExpand"),
  selStartFrom: document.getElementById("selStartFrom"),
  draftInput: document.getElementById("draftInput"),
  composeNote: document.getElementById("composeNote"),
  tokenBudget: document.getElementById("tokenBudget"),
  plateSurface: document.getElementById("plateSurface"),
  waveReadout: document.getElementById("waveReadout"),
  timingReadout: document.getElementById("timingReadout"),
  progressFill: document.getElementById("progressFill"),
  btnSettings: document.getElementById("btnSettings"),
  settingsDrawer: document.getElementById("settingsDrawer"),
  exposureRange: document.getElementById("exposureRange"),
  exposureVal: document.getElementById("exposureVal"),
  wavesRange: document.getElementById("wavesRange"),
  wavesVal: document.getElementById("wavesVal"),
  gapRange: document.getElementById("gapRange"),
  gapVal: document.getElementById("gapVal"),
  btnInsertBlank: document.getElementById("btnInsertBlank"),
  btnRestoreAll: document.getElementById("btnRestoreAll"),
  btnCopy: document.getElementById("btnCopy"),
  btnExportPlate: document.getElementById("btnExportPlate"),
  btnDevelop: document.getElementById("btnDevelop"),
  kbdDevelop: document.getElementById("kbdDevelop"),
  exportCanvas: document.getElementById("exportCanvas"),
};

const state = {
  worker: null,
  workerReady: false,
  pendingReq: null,
  reqSeq: 0,
  loadGen: 0,
  fetchAbort: null,
  tokenizer: null,
  cleanWordIds: [],
  sizeKey: INITIAL_SIZE,
  loadingModel: false,
  config: {
    max_seq_len: 256,
    vocab_size: 50368,
    bos_token_id: 50281,
    eos_token_id: 50282,
    mask_token_id: 50284,
    pad_token_id: 50283,
    valid_vocab_start: 2,
    valid_vocab_end: 50254,
  },
  mode: "plate",
  userVisitedWrite: false,
  developing: false,
  abortFlag: false,
  queuedRestart: false,
  idleTimer: null,
  ids: [],
  ghostIds: [],
  waveMap: [],
  confMap: [],
  savedBeforeWash: [],
  savedWaveMap: [],
  lastSegments: null,
  selStart: 0,
  selEnd: 0,
  isBrushing: false,
  brushMode: "wash",
  restingNote: "",
};

const REDUCED_MOTION = window.matchMedia("(prefers-reduced-motion: reduce)");

function setStatus(text, kind = "loading") {
  els.statusText.textContent = text;
  els.statusDot.className = "status-dot" + (kind === "loading" ? "" : ` ${kind}`);
  els.btnRetryLoad.classList.toggle("hidden", kind !== "error");
  if (els.statusWrap) els.statusWrap.classList.toggle("hidden", kind === "ready");
}

// Caption under the plate. Hovering a word borrows this line; leaving gives it back.
function note(text) {
  state.restingNote = text;
  els.waveReadout.textContent = text;
}

// 0 is a clear plate, 1 is fully fogged
function setFog(v) {
  els.plateFrame.style.setProperty("--fog", Math.max(0, Math.min(1, v)).toFixed(3));
}

// Short passages are set large, long ones smaller, so the text always sits well on the plate
function applyFit(tokenCount) {
  const fit = tokenCount > 150 ? "long" : tokenCount > 84 ? "mid" : "short";
  if (els.plateFrame.dataset.fit !== fit) els.plateFrame.dataset.fit = fit;
}

const HAS_FIELD_SIZING = typeof CSS !== "undefined" && CSS.supports("field-sizing", "content");

function growDraft() {
  if (HAS_FIELD_SIZING || state.mode !== "compose") return;
  const ta = els.draftInput;
  const scrollY = window.scrollY;
  ta.style.minHeight = "0";
  ta.style.height = "0";
  const needed = ta.scrollHeight;
  ta.style.height = "";
  ta.style.minHeight = `${needed}px`;
  window.scrollTo(0, scrollY);
}

function markStarter() {
  if (!els.exampleSelect) return;
  const val = els.draftInput.value;
  let matched = "";
  for (const opt of els.exampleSelect.options) {
    if (opt.value && opt.value === val) {
      matched = opt.value;
      break;
    }
  }
  els.exampleSelect.value = matched;
}

function updatePrimaryButton() {
  const label = els.btnDevelop.querySelector(".develop-label");
  if (!label) return;
  if (state.developing) {
    label.textContent = "Stop";
    return;
  }
  const hasMasks = state.ids.includes(state.config.mask_token_id);
  if (state.mode === "plate" && state.ids.length > 0 && !hasMasks) {
    label.textContent = "Re-roll";
  } else {
    label.textContent = "Develop";
  }
}

function setProgress(pct) {
  els.progressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
}

function buildCleanWordPool(tokenizer) {
  const pool = [];
  const vLo = state.config.valid_vocab_start ?? 2;
  const vHi = Math.min(state.config.valid_vocab_end ?? 50254, 14000);
  for (let id = vLo; id < vHi; id++) {
    const piece = tokenizer.decodePiece(id);
    if (/^ [a-zA-Z]{3,11}$/.test(piece)) pool.push(id);
  }
  return pool.length > 50 ? pool : [200, 300, 400, 500, 600];
}

function randomNoiseWordId() {
  const pool = state.cleanWordIds;
  return pool[Math.floor(Math.random() * pool.length)];
}

function stopIdleDrift() {
  if (state.idleTimer !== null) {
    clearInterval(state.idleTimer);
    state.idleTimer = null;
  }
}

// Each drifting word sits at its own depth, some nearly legible and some far out of focus
function ghostBlurFor(i, base) {
  return (base * (0.55 + (((i * 37) % 11) / 10) * 0.9)).toFixed(2);
}

function startIdleDriftPreview() {
  stopIdleDrift();
  const prefix = "The rain stopped just before midnight.";
  const suffix = " Only the brass key remained on the table, still warm from her hand.";
  const nSlots = 28;

  const addSpan = (cls, text) => {
    const sp = document.createElement("span");
    sp.className = cls;
    sp.textContent = text;
    els.plateSurface.appendChild(sp);
    return sp;
  };

  els.plateSurface.replaceChildren();
  addSpan("tok pinned", prefix);
  const slots = [];
  const shuffled = IDLE_WORDS.slice().sort(() => Math.random() - 0.5);
  for (let i = 0; i < nSlots; i++) {
    const sp = addSpan("tok drifting", shuffled[i % shuffled.length]);
    sp.style.filter = `blur(${ghostBlurFor(i, 2.4)}px)`;
    sp.style.animationDelay = `${-(i % 7) * 370}ms`;
    slots.push(sp);
  }
  addSpan("tok pinned", suffix);
  setFog(1);
  if (REDUCED_MOTION.matches) return;

  // Trade a few words at a time for others of similar length, so the lines barely shift
  state.idleTimer = setInterval(() => {
    if (state.workerReady || state.mode !== "plate") {
      stopIdleDrift();
      return;
    }
    for (let k = 0; k < 4; k++) {
      const sp = slots[Math.floor(Math.random() * slots.length)];
      const near = IDLE_WORDS.filter(
        (w) =>
          w !== sp.textContent &&
          w !== sp.previousSibling.textContent &&
          w !== sp.nextSibling.textContent &&
          Math.abs(w.length - sp.textContent.length) <= 1
      );
      if (near.length) sp.textContent = near[Math.floor(Math.random() * near.length)];
    }
  }, 260);
}

function switchMode(mode) {
  state.mode = mode;
  const isCompose = mode === "compose";
  if (isCompose) {
    state.userVisitedWrite = true;
    stopIdleDrift();
  }
  els.tabCompose.classList.toggle("active", isCompose);
  els.tabPlate.classList.toggle("active", !isCompose);
  els.tabCompose.setAttribute("aria-selected", String(isCompose));
  els.tabPlate.setAttribute("aria-selected", String(!isCompose));

  els.composeView.classList.toggle("hidden", !isCompose);
  els.plateView.classList.toggle("hidden", isCompose);
  els.btnInsertBlank.classList.toggle("hidden", !isCompose);
  els.captionCompose.classList.toggle("hidden", !isCompose);
  els.captionPlate.classList.toggle("hidden", isCompose);
  els.plateFrame.classList.toggle("is-plate", !isCompose);
  els.btnRestoreAll.classList.toggle(
    "hidden",
    isCompose || !state.ids.includes(state.config.mask_token_id) || state.developing
  );
  updatePrimaryButton();

  if (isCompose) {
    updateTokenBudget();
    updateSelectionBar();
    growDraft();
  } else if (state.ids.length) {
    applyFit(state.ids.length);
  }
}

function parseTemplate(text, defaultGap) {
  const re = /\[\s*(?:\.\.\.|(\d+))\s*\]/g;
  if (!re.test(text)) {
    const trimmed = text.trimEnd();
    return trimmed ? [trimmed, defaultGap] : [defaultGap];
  }
  re.lastIndex = 0;
  const segs = [];
  let last = 0;
  let m;
  while ((m = re.exec(text)) !== null) {
    const chunk = text.slice(last, m.index);
    if (chunk) segs.push(chunk);
    segs.push(m[1] ? Math.max(1, parseInt(m[1], 10)) : defaultGap);
    last = m.index + m[0].length;
  }
  const tail = text.slice(last);
  if (tail) segs.push(tail);
  return segs;
}

function normalizeGapBoundary(str, prevIsGap, nextIsGap) {
  let s = str;
  if (nextIsGap) s = s.replace(/ +$/, "");
  if (prevIsGap && s.length > 0) {
    const isClosing = /^[\s.,!?;:)\]}\u2014-]/.test(s);
    const isContraction = /^'(?:s|t|re|ve|m|ll|d)\b/i.test(s);
    const isQuoteBeforeWord = /^["'][A-Za-z0-9]/.test(s);
    const isQuoteOther = /^["']/.test(s) && !isQuoteBeforeWord;
    if (!isClosing && !isContraction && !isQuoteOther) {
      s = " " + s;
    }
  }
  return s;
}

function buildCanvasFromSegments(segs) {
  const maskId = state.config.mask_token_id;
  const maxContent = state.config.max_seq_len - 2;
  const encodedParts = [];
  let pinnedTotal = 0;
  let gapTotal = 0;

  for (let idx = 0; idx < segs.length; idx++) {
    const seg = segs[idx];
    if (typeof seg === "number") {
      const g = Math.max(0, seg);
      encodedParts.push(g);
      gapTotal += g;
    } else if (seg) {
      const s = normalizeGapBoundary(
        seg,
        idx > 0 && typeof segs[idx - 1] === "number",
        idx + 1 < segs.length && typeof segs[idx + 1] === "number"
      );
      const toks = state.tokenizer.encode(s).filter((t) => !state.tokenizer.specialIdSet.has(t));
      encodedParts.push(toks);
      pinnedTotal += toks.length;
    }
  }

  const rawTotal = pinnedTotal + gapTotal;
  const overPinned = pinnedTotal > maxContent;
  const remainingForGaps = Math.max(0, maxContent - pinnedTotal);
  const shrunkGaps = !overPinned && gapTotal > remainingForGaps;

  const ids = [];
  const ghostIds = [];
  const waveMap = [];
  const confMap = [];

  if (shrunkGaps && gapTotal > 0) {
    const scale = remainingForGaps / gapTotal;
    let left = remainingForGaps;
    for (const part of encodedParts) {
      if (typeof part === "number") {
        const g = Math.min(left, Math.max(left > 0 && part > 0 ? 1 : 0, Math.round(part * scale)));
        for (let i = 0; i < g; i++) {
          ids.push(maskId);
          ghostIds.push(randomNoiseWordId());
          waveMap.push(-1);
          confMap.push(0);
        }
        left -= g;
      } else {
        for (const t of part) {
          if (ids.length >= maxContent) break;
          ids.push(t);
          ghostIds.push(t);
          waveMap.push(0);
          confMap.push(1.0);
        }
      }
    }
  } else {
    for (const part of encodedParts) {
      if (typeof part === "number") {
        for (let i = 0; i < part && ids.length < maxContent; i++) {
          ids.push(maskId);
          ghostIds.push(randomNoiseWordId());
          waveMap.push(-1);
          confMap.push(0);
        }
      } else {
        for (const t of part) {
          if (ids.length >= maxContent) break;
          ids.push(t);
          ghostIds.push(t);
          waveMap.push(0);
          confMap.push(1.0);
        }
      }
    }
  }

  return { ids, ghostIds, waveMap, confMap, rawTotal, pinnedTotal, overPinned, shrunkGaps };
}

function buildCanvasFromCompose(saveSegments = true) {
  const defaultGap = parseInt(els.gapRange.value, 10);
  const segs = parseTemplate(els.draftInput.value, defaultGap);
  if (saveSegments) state.lastSegments = segs;
  return buildCanvasFromSegments(segs);
}

function setComposeHint() {
  els.composeNote.innerHTML =
    'Use <span class="token">[...]</span> for a blank, or highlight text.';
}

function updateTokenBudget() {
  if (!state.tokenizer) return;
  const maxContent = state.config.max_seq_len - 2;
  const { rawTotal, pinnedTotal, overPinned, shrunkGaps } = buildCanvasFromCompose(false);
  if (state.mode === "compose") applyFit(rawTotal);
  els.tokenBudget.textContent = `${rawTotal} / ${maxContent}`;
  els.tokenBudget.classList.toggle("over-budget", overPinned || shrunkGaps);
  if (overPinned) {
    els.composeNote.textContent = `Over ${maxContent} tokens. Shorten the draft to develop.`;
    els.composeNote.classList.add("over-budget");
  } else if (shrunkGaps) {
    els.composeNote.textContent = `Blanks will shrink to fit ${maxContent} tokens.`;
    els.composeNote.classList.add("over-budget");
  } else {
    setComposeHint();
    els.composeNote.classList.remove("over-budget");
  }
}

function updateSelectionBar() {
  if (state.mode !== "compose" || !state.workerReady) {
    els.selectionBar.classList.add("hidden");
    els.selectionIdle.classList.remove("hidden");
    return;
  }
  const ta = els.draftInput;
  const s = ta.selectionStart ?? 0;
  const e = ta.selectionEnd ?? 0;
  const selected = ta.value.slice(s, e).trim();
  if (selected.length >= 2) {
    state.selStart = s;
    state.selEnd = e;
    els.selectionIdle.classList.add("hidden");
    els.selectionBar.classList.remove("hidden");
  } else {
    els.selectionBar.classList.add("hidden");
    els.selectionIdle.classList.remove("hidden");
  }
}

function parseOptionalPart(str, defaultGap) {
  if (!str) return [];
  const re = /\[\s*(?:\.\.\.|(\d+))\s*\]/g;
  if (!re.test(str)) return [str];
  return parseTemplate(str, defaultGap);
}

function launchSelectionAction(kind) {
  if (!state.tokenizer || !state.workerReady || state.developing) return;
  const full = els.draftInput.value;
  const before = full.slice(0, state.selStart);
  const selected = full.slice(state.selStart, state.selEnd);
  const after = full.slice(state.selEnd);
  const gap = parseInt(els.gapRange.value, 10);
  const selTokLen = Math.max(4, state.tokenizer.encode(selected).length);

  let segs = [];
  if (kind === "continue") {
    segs = [
      ...parseOptionalPart(before + selected, gap),
      gap,
      ...parseOptionalPart(after, gap),
    ];
  } else if (kind === "rewrite") {
    segs = [
      ...parseOptionalPart(before, gap),
      selTokLen,
      ...parseOptionalPart(after, gap),
    ];
  } else if (kind === "expand") {
    // Preserve line breaks while splitting near the midpoint of the selected passage
    const lines = selected.split("\n");
    if (lines.length >= 2) {
      const midLine = Math.ceil(lines.length / 2);
      const leftPart = lines.slice(0, midLine).join("\n") + "\n";
      const rightPart = "\n" + lines.slice(midLine).join("\n");
      segs = [
        ...parseOptionalPart(before + leftPart, gap),
        Math.max(12, Math.round(gap * 0.75)),
        ...parseOptionalPart(rightPart + after, gap),
      ];
    } else {
      const tokens = selected.match(/\S+\s*/g) || [selected];
      if (tokens.length >= 4) {
        const mid = Math.ceil(tokens.length / 2);
        const leftPart = tokens.slice(0, mid).join("");
        const rightPart = tokens.slice(mid).join("");
        segs = [
          ...parseOptionalPart(before + leftPart, gap),
          Math.max(12, Math.round(gap * 0.75)),
          ...parseOptionalPart(rightPart + after, gap),
        ];
      } else {
        segs = [
          ...parseOptionalPart(before + selected, gap),
          Math.max(14, Math.round(gap * 0.75)),
          ...parseOptionalPart(after, gap),
        ];
      }
    }
  } else {
    // Start fresh plate from only the highlighted passage
    segs = [selected.trim(), gap];
  }

  const built = buildCanvasFromSegments(segs);
  if (built.overPinned) {
    els.composeNote.textContent = `That would pass ${state.config.max_seq_len - 2} tokens. Shorten the draft, or select again and use "Start from this".`;
    els.composeNote.classList.add("over-budget");
    els.selectionBar.classList.add("hidden");
    els.selectionIdle.classList.remove("hidden");
    return;
  }

  state.lastSegments = segs;
  state.ids = built.ids;
  state.ghostIds = built.ghostIds;
  state.waveMap = built.waveMap;
  state.confMap = built.confMap;
  state.savedBeforeWash = built.ids.slice();
  state.savedWaveMap = built.waveMap.slice();
  switchMode("plate");
  runDevelop(true);
}

// Compute display strings while handling multi-token UTF-8 cleanly
function decodeDisplayPieces(ids, ghostIds, maskId) {
  const n = ids.length;
  const out = new Array(n);
  let i = 0;
  while (i < n) {
    if (ids[i] === maskId) {
      const gid = ghostIds[i] ?? randomNoiseWordId();
      out[i] = state.tokenizer.decodePiece(gid) || " ·";
      i++;
    } else {
      const single = state.tokenizer.decodePiece(ids[i]);
      if (single.includes("\uFFFD") && i + 1 < n && ids[i + 1] !== maskId) {
        // Merge adjacent UTF-8 continuation tokens onto the first span
        const run = [ids[i]];
        let j = i + 1;
        while (j < n && ids[j] !== maskId && run.length < 4) {
          run.push(ids[j]);
          const merged = state.tokenizer.decode(run);
          if (!merged.includes("\uFFFD")) {
            out[i] = merged;
            for (let k = i + 1; k <= j; k++) out[k] = "";
            i = j + 1;
            break;
          }
          j++;
        }
        if (out[i] === undefined) {
          out[i] = single;
          i++;
        }
      } else {
        out[i] = single;
        i++;
      }
    }
  }
  return out;
}

// Update spans in place when length matches so the blur and tint-to-silver transitions animate smoothly
function renderPlate(freshWave = -1, totalWaves = 18) {
  const maskId = state.config.mask_token_id;
  const n = state.ids.length;
  const progress = totalWaves > 0 ? Math.max(0, freshWave) / totalWaves : 0;
  const ghostBlur = Math.max(0.3, (1.0 - progress * 0.85) * 2.6);
  const pieces = decodeDisplayPieces(state.ids, state.ghostIds, maskId);

  if (state.mode === "plate") applyFit(n);

  let spans = els.plateSurface.children;
  if (spans.length !== n) {
    const frag = document.createDocumentFragment();
    for (let i = 0; i < n; i++) {
      const sp = document.createElement("span");
      sp.dataset.idx = String(i);
      frag.appendChild(sp);
    }
    els.plateSurface.replaceChildren(frag);
    spans = els.plateSurface.children;
  }

  for (let i = 0; i < n; i++) {
    const sp = spans[i];
    const id = state.ids[i];
    const w = state.waveMap[i];
    const text = pieces[i];
    if (sp.textContent !== text) sp.textContent = text;

    if (id === maskId) {
      const cls = progress > 0.55 ? "tok drifting drifting-near" : "tok drifting";
      if (sp.className !== cls) sp.className = cls;
      sp.style.filter = `blur(${ghostBlurFor(i, ghostBlur)}px)`;
      sp.style.animationDelay = `${-(i % 7) * 370}ms`;
    } else {
      let cls = "tok settled";
      if (w === 0) cls = "tok pinned";
      else if (w === freshWave && freshWave > 0) cls = "tok fresh";
      if (sp.className !== cls) sp.className = cls;
      sp.style.filter = "none";
      sp.style.animationDelay = "";
      sp.style.setProperty("--density", `${Math.round(Math.sqrt(state.confMap[i] || 0) * 100)}%`);
    }
  }

  const hasMasks = state.ids.includes(maskId);
  els.btnRestoreAll.classList.toggle("hidden", state.mode !== "plate" || !hasMasks || state.developing);
  updatePrimaryButton();
}

function sampleToken(logits, offset, vocabSize, temperature, topP, minP = 0.06) {
  let maxVal = -Infinity;
  for (let v = 0; v < vocabSize; v++) {
    const val = logits[offset + v];
    if (Number.isFinite(val) && val > maxVal) maxVal = val;
  }
  if (!Number.isFinite(maxVal)) {
    return { token: randomNoiseWordId(), conf: 0, margin: 0 };
  }

  const rawProbs = new Float32Array(vocabSize);
  let rawSum = 0;
  let top1 = -1;
  let top2 = -1;
  for (let v = 0; v < vocabSize; v++) {
    const val = logits[offset + v];
    const e = Number.isFinite(val) ? Math.exp(val - maxVal) : 0;
    rawProbs[v] = e;
    rawSum += e;
    if (e > top1) {
      top2 = top1;
      top1 = e;
    } else if (e > top2) {
      top2 = e;
    }
  }
  if (rawSum <= 0) {
    return { token: randomNoiseWordId(), conf: 0, margin: 0 };
  }
  const margin = (top1 - Math.max(0, top2)) / rawSum;

  if (temperature <= 0.01) {
    let bestV = state.config.valid_vocab_start ?? 2;
    let bestP = -1;
    for (let v = 0; v < vocabSize; v++) {
      if (rawProbs[v] > bestP) {
        bestP = rawProbs[v];
        bestV = v;
      }
    }
    return { token: bestV, conf: bestP / rawSum, margin };
  }

  const invT = 1.0 / temperature;
  const scaled = new Float32Array(vocabSize);
  let sMax = -Infinity;
  for (let v = 0; v < vocabSize; v++) {
    const val = logits[offset + v];
    const sv = Number.isFinite(val) ? (val - maxVal) * invT : -1e9;
    scaled[v] = sv;
    if (sv > sMax) sMax = sv;
  }
  let sSum = 0;
  let sPeak = 0;
  for (let v = 0; v < vocabSize; v++) {
    const e = Math.exp(scaled[v] - sMax);
    scaled[v] = e;
    sSum += e;
    if (e > sPeak) sPeak = e;
  }

  const topK = [];
  const minThresh = Math.max(1e-4 * sSum, sPeak * minP);
  for (let v = 0; v < vocabSize; v++) {
    if (scaled[v] >= minThresh) topK.push([scaled[v] / sSum, v]);
  }
  if (topK.length === 0) {
    return { token: randomNoiseWordId(), conf: 0, margin: 0 };
  }
  topK.sort((a, b) => b[0] - a[0]);

  let cum = 0;
  const kept = [];
  for (let i = 0; i < topK.length; i++) {
    kept.push(topK[i]);
    cum += topK[i][0];
    if (cum >= topP && kept.length >= 1) break;
  }

  let r = Math.random() * cum;
  let chosen = kept[0][1];
  for (let i = 0; i < kept.length; i++) {
    r -= kept[i][0];
    if (r <= 0) {
      chosen = kept[i][1];
      break;
    }
  }
  return { token: chosen, conf: rawProbs[chosen] / rawSum, margin };
}

function killWorker() {
  if (state.fetchAbort) {
    try { state.fetchAbort.abort(); } catch (_) {}
    state.fetchAbort = null;
  }
  if (state.pendingReq) {
    const { reject } = state.pendingReq;
    state.pendingReq = null;
    const err = new Error("Aborted");
    err.aborted = true;
    reject(err);
  }
  if (state.worker) {
    try { state.worker.terminate(); } catch (_) {}
    state.worker = null;
  }
  state.workerReady = false;
}

function createInferenceWorker(gen) {
  killWorker();
  const worker = new Worker(WORKER_URL);
  state.worker = worker;
  worker.onmessage = (e) => {
    if (gen !== state.loadGen) return;
    const msg = e.data;
    if (!msg) return;
    if (msg.type === "progress") {
      const spec = MODELS[state.sizeKey] || MODELS.portrait;
      if (msg.total > 0) {
        const pct = Math.min(99, Math.round((msg.loaded / msg.total) * 100));
        setProgress(12 + pct * 0.78);
        setStatus(`Loading ${spec.label} ${pct}%`, "loading");
        note(`Loading ${spec.label} (${pct}%)…`);
      } else {
        const mb = (msg.loaded / 1e6).toFixed(0);
        setStatus(`Loading ${spec.label} (${mb} MB)`, "loading");
        note(`Loading ${spec.label} (${mb} MB)…`);
      }
      return;
    }
    if (msg.type === "phase" && msg.phase === "init") {
      const spec = MODELS[state.sizeKey] || MODELS.portrait;
      setProgress(93);
      setStatus(`Preparing ${spec.label}…`, "loading");
      note(`Preparing ${spec.label}…`);
      return;
    }
    const pending = state.pendingReq;
    if (!pending || pending.id !== msg.id) return;
    state.pendingReq = null;
    if (msg.type === "error") {
      pending.reject(new Error(msg.message || "Worker error"));
    } else {
      pending.resolve(msg);
    }
  };
  worker.onerror = (e) => {
    if (gen !== state.loadGen) return;
    const pending = state.pendingReq;
    state.pendingReq = null;
    if (pending) pending.reject(new Error(e.message || "Worker failed"));
  };
  return worker;
}

function workerCall(payload, transfer = []) {
  return new Promise((resolve, reject) => {
    if (!state.worker) {
      const err = new Error("Aborted");
      err.aborted = true;
      reject(err);
      return;
    }
    const id = ++state.reqSeq;
    state.pendingReq = { id, resolve, reject };
    state.worker.postMessage({ ...payload, id }, transfer);
  });
}

async function runDevelop(useExistingPlate = false) {
  if (!state.workerReady || !state.tokenizer) return;

  if (state.developing) {
    state.abortFlag = true;
    els.btnDevelop.querySelector(".develop-label").textContent = "Stopping…";
    return;
  }

  const runGen = state.loadGen;
  stopIdleDrift();
  const maskId = state.config.mask_token_id;
  const bosId = state.config.bos_token_id;
  const eosId = state.config.eos_token_id;

  if (!useExistingPlate && (state.mode === "compose" || !state.ids.includes(maskId))) {
    const built =
      state.mode === "plate" && state.lastSegments
        ? buildCanvasFromSegments(state.lastSegments)
        : buildCanvasFromCompose(true);
    if (built.overPinned) {
      updateTokenBudget();
      return;
    }
    state.ids = built.ids;
    state.ghostIds = built.ghostIds;
    state.waveMap = built.waveMap;
    state.confMap = built.confMap;
    state.savedBeforeWash = built.ids.slice();
    state.savedWaveMap = built.waveMap.slice();
    switchMode("plate");
  }

  const totalMasked = state.ids.filter((id) => id === maskId).length;
  if (totalMasked === 0) {
    note("Drag words to wash.");
    return;
  }

  const steps = Math.min(parseInt(els.wavesRange.value, 10), totalMasked);
  const polishWaves = totalMasked >= 4 ? 4 : 0;
  const totalWaves = steps + polishWaves;
  const editablePositions = [];
  for (let i = 0; i < state.ids.length; i++) {
    if (state.ids[i] === maskId) editablePositions.push(i);
  }
  const temperature = parseFloat(els.exposureRange.value);
  const topP = 0.88;
  const minP = 0.06;
  const repPenalty = 1.15;
  const vocabSize = state.config.vocab_size;
  const vLo = state.config.valid_vocab_start ?? 2;
  const vHi = state.config.valid_vocab_end ?? 50254;
  const isValidTok = (id) => id >= vLo && id < vHi;

  state.developing = true;
  state.abortFlag = false;
  els.plateFrame.classList.add("developing");
  els.btnDevelop.querySelector(".develop-label").textContent = "Stop";
  setStatus("Developing…", "working");
  setProgress(3);
  const startFog = 0.45 + 0.55 * (totalMasked / state.ids.length);
  setFog(startFog);

  // Wave 0: show random drifting noise words before crystallization begins
  for (let i = 0; i < state.ids.length; i++) {
    if (state.ids[i] === maskId) state.ghostIds[i] = randomNoiseWordId();
  }
  renderPlate(0, totalWaves);
  await new Promise((r) => setTimeout(r, 220));
  if (runGen !== state.loadGen) return;

  const t0 = performance.now();

  async function runLogitsPass(idsList) {
    const L = idsList.length + 2;
    const inputArr = new BigInt64Array(L);
    inputArr[0] = BigInt(bosId);
    for (let i = 0; i < idsList.length; i++) {
      inputArr[i + 1] = BigInt(idsList[i]);
    }
    inputArr[L - 1] = BigInt(eosId);
    const res = await workerCall({ type: "run", inputIds: inputArr, seqLen: L }, [inputArr.buffer]);
    if (runGen !== state.loadGen) {
      const err = new Error("Aborted");
      err.aborted = true;
      throw err;
    }
    const data = res.logits;
    if (data.length !== L * vocabSize) {
      throw new Error(`Unexpected logit tensor size (${data.length} vs ${L * vocabSize})`);
    }
    return data;
  }

  function maskInvalidRow(logits, offset) {
    for (let b = 0; b < vLo; b++) logits[offset + b] = -1e9;
    for (let b = vHi; b < vocabSize; b++) logits[offset + b] = -1e9;
  }

  try {
    for (let wave = 1; wave <= steps; wave++) {
      if (state.abortFlag) break;

      const maskedPos = [];
      for (let i = 0; i < state.ids.length; i++) {
        if (state.ids[i] === maskId) maskedPos.push(i);
      }
      if (maskedPos.length === 0) break;

      const logits = await runLogitsPass(state.ids);
      const counts = new Map();
      for (const id of state.ids) {
        if (isValidTok(id)) counts.set(id, (counts.get(id) || 0) + 1);
      }

      const proposals = [];
      for (const pos of maskedPos) {
        const offset = (pos + 1) * vocabSize;
        maskInvalidRow(logits, offset);
        for (const [cid, cnt] of counts.entries()) {
          const pen = cid < 400 ? Math.pow(1.04, Math.min(cnt, 3)) : Math.pow(repPenalty, Math.min(cnt, 4));
          const val = logits[offset + cid];
          logits[offset + cid] = val > 0 ? val / pen : val * pen;
        }
        if (pos > 0 && isValidTok(state.ids[pos - 1])) logits[offset + state.ids[pos - 1]] -= 2.5;
        if (pos + 1 < state.ids.length && isValidTok(state.ids[pos + 1])) logits[offset + state.ids[pos + 1]] -= 2.5;

        const { token, conf, margin } = sampleToken(logits, offset, vocabSize, temperature, topP, minP);
        state.ghostIds[pos] = token;
        const adjLeft = pos > 0 && state.ids[pos - 1] !== maskId ? 0.34 : (pos === 0 ? 0.16 : 0);
        const adjRight = pos + 1 < state.ids.length && state.ids[pos + 1] !== maskId ? 0.14 : 0;
        const jitter = temperature <= 0.01 ? 0 : Math.random() * 0.015 * temperature;
        proposals.push({ score: margin + adjLeft + adjRight + jitter, conf, pos, token });
      }

      const frac = wave / steps;
      const targetRem = wave === steps ? 0 : Math.round(totalMasked * (1 - frac));
      const nCommit = wave === steps ? maskedPos.length : Math.max(1, maskedPos.length - targetRem);

      proposals.sort((a, b) => b.score - a.score);
      for (let k = 0; k < nCommit; k++) {
        const p = proposals[k];
        state.ids[p.pos] = p.token;
        state.waveMap[p.pos] = wave;
        state.confMap[p.pos] = p.conf;
      }

      renderPlate(wave, totalWaves);
      setProgress((wave / totalWaves) * 100);
      setFog(startFog * (1 - wave / totalWaves));
      note(`Developing ${wave} / ${totalWaves}`);
      await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 34)));
    }

    const spanWaves = totalMasked >= 8 ? Math.floor(polishWaves / 2) : 0;
    const editableSet = new Set(editablePositions);
    for (let pIdx = 1; pIdx <= polishWaves; pIdx++) {
      if (state.abortFlag) break;
      const wave = steps + pIdx;
      const logitsFull = await runLogitsPass(state.ids);

      const posProbs = new Map();
      for (const pos of editablePositions) {
        const offset = (pos + 1) * vocabSize;
        maskInvalidRow(logitsFull, offset);
        let maxV = -Infinity;
        for (let v = vLo; v < vHi; v++) {
          if (logitsFull[offset + v] > maxV) maxV = logitsFull[offset + v];
        }
        let sumE = 0;
        for (let v = vLo; v < vHi; v++) sumE += Math.exp(logitsFull[offset + v] - maxV);
        let pCur = Math.exp(logitsFull[offset + state.ids[pos]] - maxV) / Math.max(sumE, 1e-8);
        if (
          (pos > 0 && state.ids[pos] === state.ids[pos - 1]) ||
          (pos + 1 < state.ids.length && state.ids[pos] === state.ids[pos + 1])
        ) {
          pCur *= 0.05;
        }
        posProbs.set(pos, pCur);
      }

      const polishTemp = Math.max(0.0, temperature * (pIdx <= spanWaves ? 0.60 : 0.45));

      if (pIdx <= spanWaves) {
        const pairScores = [];
        for (const pos of editablePositions) {
          if (editableSet.has(pos + 1)) {
            pairScores.push([posProbs.get(pos) * posProbs.get(pos + 1), pos]);
          }
        }
        if (pairScores.length === 0) continue;
        pairScores.sort((a, b) => a[0] - b[0]);
        const spanStart = pairScores[0][1];
        const spanPositions = [spanStart, spanStart + 1];
        const maskedIds = state.ids.slice();
        for (const sp of spanPositions) maskedIds[sp] = maskId;

        for (const sp of spanPositions) {
          if (state.abortFlag) break;
          const logitsM = await runLogitsPass(maskedIds);
          const countsM = new Map();
          for (const id of maskedIds) {
            if (isValidTok(id)) countsM.set(id, (countsM.get(id) || 0) + 1);
          }
          const offset = (sp + 1) * vocabSize;
          maskInvalidRow(logitsM, offset);
          for (const [cid, cnt] of countsM.entries()) {
            const pen = cid < 400 ? Math.pow(1.04, Math.min(cnt, 3)) : Math.pow(repPenalty, Math.min(cnt, 4));
            const val = logitsM[offset + cid];
            logitsM[offset + cid] = val > 0 ? val / pen : val * pen;
          }
          if (sp > 0 && isValidTok(maskedIds[sp - 1])) logitsM[offset + maskedIds[sp - 1]] -= 2.5;
          if (sp + 1 < maskedIds.length && isValidTok(maskedIds[sp + 1])) logitsM[offset + maskedIds[sp + 1]] -= 2.5;
          const { token, conf } = sampleToken(logitsM, offset, vocabSize, polishTemp, topP, minP);
          maskedIds[sp] = token;
          state.ids[sp] = token;
          state.ghostIds[sp] = token;
          state.waveMap[sp] = wave;
          state.confMap[sp] = conf;
        }
      } else {
        const scored = Array.from(posProbs.entries()).map(([pos, pCur]) => [pCur, pos]);
        scored.sort((a, b) => a[0] - b[0]);

        const nRemask = Math.max(1, Math.round(totalMasked * 0.16));
        const chosen = [];
        const chosenSet = new Set();
        for (const [, pos] of scored) {
          if (chosenSet.has(pos - 1) || chosenSet.has(pos + 1)) continue;
          chosen.push(pos);
          chosenSet.add(pos);
          if (chosen.length >= nRemask) break;
        }
        if (chosen.length === 0) break;

        const maskedIds = state.ids.slice();
        for (const pos of chosen) maskedIds[pos] = maskId;
        const logitsM = await runLogitsPass(maskedIds);
        const countsM = new Map();
        for (const id of maskedIds) {
          if (isValidTok(id)) countsM.set(id, (countsM.get(id) || 0) + 1);
        }

        for (const pos of chosen) {
          const offset = (pos + 1) * vocabSize;
          maskInvalidRow(logitsM, offset);
          for (const [cid, cnt] of countsM.entries()) {
            const pen = cid < 400 ? Math.pow(1.04, Math.min(cnt, 3)) : Math.pow(repPenalty, Math.min(cnt, 4));
            const val = logitsM[offset + cid];
            logitsM[offset + cid] = val > 0 ? val / pen : val * pen;
          }
          if (pos > 0 && isValidTok(state.ids[pos - 1])) logitsM[offset + state.ids[pos - 1]] -= 2.5;
          if (pos + 1 < state.ids.length && isValidTok(state.ids[pos + 1])) logitsM[offset + state.ids[pos + 1]] -= 2.5;
          const { token, conf } = sampleToken(logitsM, offset, vocabSize, polishTemp, topP, minP);
          state.ids[pos] = token;
          state.ghostIds[pos] = token;
          state.waveMap[pos] = wave;
          state.confMap[pos] = conf;
        }
      }

      renderPlate(wave, totalWaves);
      setProgress((wave / totalWaves) * 100);
      setFog(startFog * (1 - wave / totalWaves));
      note(`Polishing ${wave} / ${totalWaves}`);
      await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 38)));
    }

    const elapsedMs = performance.now() - t0;
    if (runGen !== state.loadGen) return;
    if (state.abortFlag) {
      renderPlate(0, totalWaves);
      note("Stopped.");
      setStatus("Ready", "ready");
    } else {
      state.savedBeforeWash = state.ids.slice();
      state.savedWaveMap = state.waveMap.slice();
      renderPlate(-1, totalWaves);
      note("Drag words to wash.");
      els.timingReadout.textContent = `${(elapsedMs / 1000).toFixed(1)}s`;
      setStatus("Ready", "ready");
    }
  } catch (err) {
    if (err && err.aborted) return;
    if (runGen !== state.loadGen) return;
    console.error(err);
    setStatus("Error", "error");
    note(`Error: ${err.message}`);
  } finally {
    if (runGen !== state.loadGen) return;
    state.developing = false;
    setFog(0);
    els.plateFrame.classList.remove("developing");
    const hasMasks = state.ids.includes(maskId);
    els.btnRestoreAll.classList.toggle("hidden", state.mode !== "plate" || !hasMasks);
    updatePrimaryButton();
    if (state.queuedRestart && state.workerReady) {
      state.queuedRestart = false;
      const built = buildCanvasFromCompose(true);
      state.ids = built.ids;
      state.ghostIds = built.ghostIds;
      state.waveMap = built.waveMap;
      state.confMap = built.confMap;
      state.savedBeforeWash = built.ids.slice();
      state.savedWaveMap = built.waveMap.slice();
      switchMode("plate");
      runDevelop(true);
      return;
    }
    setTimeout(() => {
      if (runGen === state.loadGen) setProgress(0);
    }, 600);
  }
}

// Snap a token index to its full word boundaries so dragging washes whole words cleanly
function getWordSpan(idx) {
  const n = state.ids.length;
  const maskId = state.config.mask_token_id;
  if (state.ids[idx] === maskId) return [idx, idx];
  const isWordBreak = (id) => {
    if (id === maskId) return true;
    const p = state.tokenizer.decodePiece(id);
    return p.startsWith(" ") || p.includes("\n");
  };
  let start = idx;
  while (start > 0 && !isWordBreak(state.ids[start])) {
    start--;
  }
  let end = idx;
  while (end + 1 < n && !isWordBreak(state.ids[end + 1])) {
    const nxt = state.tokenizer.decodePiece(state.ids[end + 1]);
    if (/^[.,!?;:)\]}]+$/.test(nxt)) break;
    end++;
  }
  return [start, end];
}

function applyBrushAtElement(el) {
  if (!el || !el.classList || !el.classList.contains("tok") || state.developing || !state.tokenizer) return;
  const idx = parseInt(el.dataset.idx, 10);
  if (Number.isNaN(idx)) return;
  const maskId = state.config.mask_token_id;

  const [start, end] = getWordSpan(idx);
  let changed = false;
  for (let i = start; i <= end; i++) {
    if (state.brushMode === "wash") {
      if (state.ids[i] !== maskId) {
        state.ids[i] = maskId;
        state.ghostIds[i] = randomNoiseWordId();
        state.waveMap[i] = -1;
        state.confMap[i] = 0;
        changed = true;
      }
    } else if (state.ids[i] === maskId && state.savedBeforeWash[i] !== undefined) {
      state.ids[i] = state.savedBeforeWash[i];
      state.ghostIds[i] = state.savedBeforeWash[i];
      state.waveMap[i] = state.savedWaveMap[i] ?? 0;
      state.confMap[i] = 1.0;
      changed = true;
    }
  }
  if (changed) {
    renderPlate(0, 18);
    if (state.brushMode === "wash") {
      note("Washed.");
    } else if (!state.ids.includes(maskId)) {
      note("Drag words to wash.");
    }
  }
}

function persistDraft() {
  try {
    localStorage.setItem(STORAGE_KEY, els.draftInput.value);
  } catch (_) {}
}

function wireEvents() {
  els.kbdDevelop.textContent = IS_MAC ? "⌘↵" : "Ctrl↵";
  els.btnInsertBlank.title = IS_MAC ? "Insert blank at cursor (⌘K)" : "Insert blank at cursor (Ctrl+K)";

  els.exposureRange.addEventListener("input", () => {
    els.exposureVal.textContent = parseFloat(els.exposureRange.value).toFixed(2);
  });
  els.wavesRange.addEventListener("input", () => {
    els.wavesVal.textContent = els.wavesRange.value;
  });
  els.gapRange.addEventListener("input", () => {
    els.gapVal.textContent = els.gapRange.value;
    updateTokenBudget();
  });

  els.draftInput.addEventListener("input", () => {
    persistDraft();
    updateTokenBudget();
    updateSelectionBar();
    markStarter();
    growDraft();
  });
  document.addEventListener("selectionchange", () => {
    if (document.activeElement === els.draftInput) updateSelectionBar();
  });
  els.draftInput.addEventListener("mouseup", updateSelectionBar);
  els.draftInput.addEventListener("keyup", updateSelectionBar);

  els.selContinue.addEventListener("click", () => launchSelectionAction("continue"));
  els.selRewrite.addEventListener("click", () => launchSelectionAction("rewrite"));
  els.selExpand.addEventListener("click", () => launchSelectionAction("expand"));
  els.selStartFrom.addEventListener("click", () => launchSelectionAction("start_from"));

  els.tabCompose.addEventListener("click", () => {
    // Carry developed plate text seamlessly into Write mode
    if (state.mode === "plate" && state.tokenizer && state.ids.length > 0 && !state.developing) {
      const maskId = state.config.mask_token_id;
      if (state.ids.includes(maskId)) {
        const out = [];
        let buf = [];
        let mRun = 0;
        const flushText = () => {
          if (buf.length) { out.push(state.tokenizer.decode(buf)); buf = []; }
        };
        const flushMasks = () => {
          if (mRun > 0) { out.push(` [${mRun}] `); mRun = 0; }
        };
        for (const id of state.ids) {
          if (id === maskId) { flushText(); mRun++; }
          else { flushMasks(); buf.push(id); }
        }
        flushMasks();
        flushText();
        els.draftInput.value = out.join("").replace(/\] +(?=[.,!?;:)\s])/g, "]");
      } else {
        els.draftInput.value = state.tokenizer.decode(state.ids);
      }
      persistDraft();
      markStarter();
    }
    switchMode("compose");
    els.draftInput.focus();
  });
  els.tabPlate.addEventListener("click", () => {
    if (state.ids.length === 0 && state.tokenizer) {
      const built = buildCanvasFromCompose(true);
      state.ids = built.ids;
      state.ghostIds = built.ghostIds;
      state.waveMap = built.waveMap;
      state.confMap = built.confMap;
      state.savedBeforeWash = built.ids.slice();
      state.savedWaveMap = built.waveMap.slice();
      renderPlate(0, 18);
    }
    switchMode("plate");
  });

  els.btnInsertBlank.addEventListener("click", () => {
    const ta = els.draftInput;
    const gap = els.gapRange.value;
    const snippet = ` [${gap}] `;
    const start = ta.selectionStart ?? ta.value.length;
    const end = ta.selectionEnd ?? ta.value.length;
    ta.value = ta.value.slice(0, start) + snippet + ta.value.slice(end);
    ta.focus();
    ta.selectionStart = ta.selectionEnd = start + snippet.length;
    persistDraft();
    markStarter();
    growDraft();
    updateTokenBudget();
    updateSelectionBar();
  });

  els.btnSettings.addEventListener("click", () => {
    const open = els.settingsDrawer.classList.toggle("hidden") === false;
    els.btnSettings.setAttribute("aria-expanded", String(open));
  });

  els.btnRestoreAll.addEventListener("click", () => {
    if (state.savedBeforeWash.length === state.ids.length) {
      state.ids = state.savedBeforeWash.slice();
      state.ghostIds = state.savedBeforeWash.slice();
      state.waveMap = state.savedWaveMap.length === state.ids.length
        ? state.savedWaveMap.slice()
        : state.ids.map(() => 0);
      renderPlate(-1);
      note("Drag words to wash.");
    }
  });

  els.btnCopy.addEventListener("click", async () => {
    const text =
      state.mode === "plate" && state.tokenizer && state.ids.length
        ? state.tokenizer.decode(state.ids)
        : els.draftInput.value;
    try {
      await navigator.clipboard.writeText(text);
      const old = els.btnCopy.textContent;
      els.btnCopy.textContent = "Copied";
      setTimeout(() => (els.btnCopy.textContent = old), 1200);
    } catch (_) {
      note("Clipboard access denied. Copy directly from Write mode.");
    }
  });

  els.btnDevelop.addEventListener("click", () => runDevelop(false));
  els.btnRetryLoad.addEventListener("click", () => loadModel());

  window.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      runDevelop(false);
    } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k" && state.mode === "compose") {
      e.preventDefault();
      els.btnInsertBlank.click();
    }
  });

  els.plateSurface.addEventListener("pointerdown", (e) => {
    if (state.developing || !state.tokenizer) return;
    const tokEl = e.target.closest(".tok");
    if (!tokEl) return;
    const idx = parseInt(tokEl.dataset.idx, 10);
    if (Number.isNaN(idx)) return;
    state.brushMode = state.ids[idx] === state.config.mask_token_id ? "unwash" : "wash";
    state.isBrushing = true;
    wetPlate(e);
    applyBrushAtElement(tokEl);
  });

  els.plateSurface.addEventListener("pointermove", (e) => {
    if (!state.isBrushing) return;
    const tokEl = document.elementFromPoint(e.clientX, e.clientY)?.closest?.(".tok");
    wetPlate(e);
    applyBrushAtElement(tokEl);
  });

  const endBrush = () => {
    state.isBrushing = false;
    wash.last = null;
  };
  window.addEventListener("pointerup", endBrush);
  window.addEventListener("pointercancel", endBrush);

  els.exampleSelect.addEventListener("change", () => {
    const template = els.exampleSelect.value;
    if (!template) return;
    els.draftInput.value = template;
    persistDraft();
    updateTokenBudget();
    growDraft();
    if (state.developing) {
      state.queuedRestart = true;
      state.abortFlag = true;
      return;
    }
    if (state.workerReady && state.tokenizer) {
      const built = buildCanvasFromCompose(true);
      state.ids = built.ids;
      state.ghostIds = built.ghostIds;
      state.waveMap = built.waveMap;
      state.confMap = built.confMap;
      state.savedBeforeWash = built.ids.slice();
      state.savedWaveMap = built.waveMap.slice();
      switchMode("plate");
      runDevelop(true);
    } else {
      switchMode("compose");
    }
  });

  els.modelSelect.addEventListener("change", () => {
    const next = els.modelSelect.value;
    if (!next || next === state.sizeKey) return;
    state.sizeKey = next;
    updateSizeButtons();
    loadModel(true);
  });

  els.btnExportPlate.addEventListener("click", exportTintypePlatePNG);
}

function updateSizeButtons() {
  if (els.modelSelect) {
    els.modelSelect.value = state.sizeKey;
  }
  const spec = MODELS[state.sizeKey] || MODELS.portrait;
  if (els.hfLink) {
    els.hfLink.href = `https://huggingface.co/${CUSTOM_HF_REPO || spec.repo}`;
  }
}

/* The plate as a material: japanned iron with a hand-poured collodion film.
   The same painter draws the plate on screen and the plate in the PNG. */

function makeNoise(seed) {
  const table = new Float32Array(4096);
  let s = seed >>> 0;
  for (let i = 0; i < table.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    table[i] = s / 4294967296;
  }
  const at = (x, y) => table[(Math.imul(x, 73) + Math.imul(y, 1259)) & 4095];
  const smooth = (x, y) => {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    const fx = x - xi;
    const fy = y - yi;
    const u = fx * fx * (3 - 2 * fx);
    const v = fy * fy * (3 - 2 * fy);
    const top = at(xi, yi) * (1 - u) + at(xi + 1, yi) * u;
    const bot = at(xi, yi + 1) * (1 - u) + at(xi + 1, yi + 1) * u;
    return top * (1 - v) + bot * v;
  };
  const cloud = (x, y) =>
    smooth(x, y) * 0.53 + smooth(x * 2.1 + 9, y * 2.1 + 4) * 0.28 + smooth(x * 4.3 + 31, y * 4.3 + 17) * 0.19;
  return { smooth, cloud, table };
}

function smoothstep(a, b, x) {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

// Paints the poured film into a w by h canvas. `unit` is canvas pixels per design pixel.
function paintEmulsion(canvas, w, h, unit, seed) {
  const { smooth, cloud, table } = makeNoise(seed);
  const cw = Math.max(1, Math.round(w / unit));
  const ch = Math.max(1, Math.round(h / unit));
  const film = document.createElement("canvas");
  film.width = cw;
  film.height = ch;
  const fctx = film.getContext("2d");
  const img = fctx.createImageData(cw, ch);
  const px = img.data;

  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      const ex = Math.min(x, cw - x);
      const ey = Math.min(y, ch - y);
      const corner = (ex + ey - 26) * 0.7071;
      // The pour never quite reaches the edge, and leaves one corner bare where it was drained
      const drain = Math.hypot((cw - x) * 0.62, ch - y) - 40 - smooth(x / 30, y / 30) * 16;
      const wander = smooth(x / 150 + 3, y / 150) * 30 + smooth(x / 31, y / 31) * 7 + smooth(x / 7, y / 7) * 2;
      const inside = Math.min(ex, ey, corner, drain) + 11 - wander;
      const film01 = smoothstep(0, 1.6, inside);
      const uneven = smoothstep(0.3, 0.8, cloud(x / 120 + 60, y / 120 + 8));

      const body = 0.03 + cloud(x / 330, y / 240) * 0.062;
      const flow = (smooth((x + y * 0.35) / 460, (y - x * 0.24) / 9) - 0.5) * 0.013;
      const pooled = Math.exp(-Math.max(0, inside) / 34) * 0.2 * uneven;
      const ridge = film01 * Math.exp(-inside / 1.8) * 0.2 * uneven;
      const grain = (table[(x * 911 + y * 3571 + ((x * y) & 1023)) & 4095] - 0.5) * 0.014;
      const v = film01 * (body + flow + pooled) + ridge + grain;

      const i = (y * cw + x) * 4;
      px[i] = 17 + v * 226;
      px[i + 1] = 15 + v * 230;
      px[i + 2] = 14 + v * 234;
      px[i + 3] = 255;
    }
  }
  fctx.putImageData(img, 0, 0);

  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(film, 0, 0, w, h);

  // Dust and a few short comets, as if the plate had been handled
  const count = Math.round((cw * ch) / 5200);
  for (let i = 0; i < count; i++) {
    const a = table[i * 5];
    const b = table[i * 5 + 1];
    const c = table[i * 5 + 2];
    const r = (0.35 + c * c * 0.9) * unit;
    ctx.fillStyle = `rgba(226, 230, 232, ${0.06 + table[i * 5 + 3] * 0.2})`;
    ctx.beginPath();
    ctx.arc(a * w, b * h, r, 0, Math.PI * 2);
    ctx.fill();
    if (i % 19 === 0) {
      ctx.strokeStyle = "rgba(226, 230, 232, 0.08)";
      ctx.lineWidth = 0.8 * unit;
      ctx.beginPath();
      ctx.moveTo(a * w, b * h);
      ctx.lineTo((a * cw + 5 + c * 20) * unit, (b * ch + 14 + c * 30) * unit);
      ctx.stroke();
    }
  }
}

function paintVeil(canvas, w, h, seed) {
  const { cloud } = makeNoise(seed);
  canvas.width = Math.max(1, Math.round(w / 5));
  canvas.height = Math.max(1, Math.round(h / 5));
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(canvas.width, canvas.height);
  for (let y = 0; y < canvas.height; y++) {
    for (let x = 0; x < canvas.width; x++) {
      const i = (y * canvas.width + x) * 4;
      const edge = Math.min(x, y, canvas.width - x, canvas.height - y);
      // Bend the noise with more noise so the fog drifts like fluid instead of sitting in blocks
      const bendX = cloud(x / 46 + 11, y / 46) * 3.4;
      const bendY = cloud(x / 46, y / 46 + 23) * 3.4;
      img.data[i] = 146;
      img.data[i + 1] = 163;
      img.data[i + 2] = 178;
      img.data[i + 3] = smoothstep(0, 16, edge) * (18 + smoothstep(0.22, 0.82, cloud(x / 62 + bendX, y / 44 + bendY)) * 88);
    }
  }
  ctx.putImageData(img, 0, 0);
}

function preparePlate() {
  let lastW = 0;
  let lastH = 0;
  let timer = null;
  const paint = () => {
    const { width, height } = els.plateFrame.getBoundingClientRect();
    if (Math.abs(width - lastW) < 2 && Math.abs(height - lastH) < 2) return;
    lastW = width;
    lastH = height;
    const unit = Math.min(2, window.devicePixelRatio || 1);
    paintEmulsion(els.emulsionCanvas, Math.round(width * unit), Math.round(height * unit), unit, 1856);
    paintVeil(els.veilCanvas, width, height, 77);
    els.washCanvas.width = Math.round(width);
    els.washCanvas.height = Math.round(height);
  };
  paint();
  new ResizeObserver(() => {
    clearTimeout(timer);
    timer = setTimeout(paint, 140);
  }).observe(els.plateFrame);
}

/* Wash Brush: leaves a wet streak that dries off the plate */
const wash = { drops: [], last: null, frame: 0 };
const WASH_LIFE = 1500;

function wetPlate(e) {
  if (REDUCED_MOTION.matches) return;
  const box = els.washCanvas.getBoundingClientRect();
  const x = e.clientX - box.left;
  const y = e.clientY - box.top;
  const from = wash.last || { x, y };
  const steps = Math.max(1, Math.ceil(Math.hypot(x - from.x, y - from.y) / 7));
  const born = performance.now();
  for (let i = 1; i <= steps; i++) {
    wash.drops.push({
      x: from.x + ((x - from.x) * i) / steps,
      y: from.y + ((y - from.y) * i) / steps + (Math.random() - 0.5) * 5,
      r: 19 + Math.random() * 9,
      born,
    });
  }
  if (wash.drops.length > 500) wash.drops.splice(0, wash.drops.length - 500);
  wash.last = { x, y };
  if (!wash.frame) wash.frame = requestAnimationFrame(dryPlate);
}

function dryPlate(now) {
  const ctx = els.washCanvas.getContext("2d");
  ctx.clearRect(0, 0, els.washCanvas.width, els.washCanvas.height);
  wash.drops = wash.drops.filter((d) => now - d.born < WASH_LIFE);
  for (const d of wash.drops) {
    const age = Math.max(0, (now - d.born) / WASH_LIFE);
    const r = d.r * (1 + age * 0.35);
    const g = ctx.createRadialGradient(d.x, d.y, 0, d.x, d.y, r);
    const a = 0.085 * (1 - age) * (1 - age);
    g.addColorStop(0, `rgba(178, 196, 210, ${a})`);
    g.addColorStop(0.72, `rgba(178, 196, 210, ${a * 0.8})`);
    g.addColorStop(1, "rgba(178, 196, 210, 0)");
    ctx.fillStyle = g;
    ctx.fillRect(d.x - r, d.y - r, r * 2, r * 2);
  }
  wash.frame = wash.drops.length ? requestAnimationFrame(dryPlate) : 0;
}

/* PNG export: the plate mounted on board with a short label beneath it */

// What to print, as pieces of text tagged pinned, settled or ghost
function collectPrintPieces() {
  if (state.mode === "plate" && state.tokenizer && state.ids.length) {
    const maskId = state.config.mask_token_id;
    return decodeDisplayPieces(state.ids, state.ghostIds, maskId).map((text, i) => ({
      text,
      tone: state.ids[i] === maskId ? "ghost" : state.waveMap[i] === 0 ? "pinned" : "settled",
    }));
  }
  if (!els.draftInput.value.trim()) return [];
  const pieces = [];
  const segs = parseOptionalPart(els.draftInput.value, parseInt(els.gapRange.value, 10));
  segs.forEach((seg, k) => {
    if (typeof seg === "number") {
      for (let i = 0; i < Math.min(seg, 96); i++) {
        pieces.push({ text: IDLE_WORDS[Math.floor(Math.random() * IDLE_WORDS.length)], tone: "ghost" });
      }
    } else {
      pieces.push({
        text: normalizeGapBoundary(seg, typeof segs[k - 1] === "number", typeof segs[k + 1] === "number"),
        tone: "pinned",
      });
    }
  });
  return pieces;
}

// Break tagged pieces into lines of words, where a word may change tone partway through
function layoutPrint(ctx, pieces, maxW) {
  const space = ctx.measureText(" ").width;
  const lines = [];
  let line = { words: [], width: 0 };
  let word = null;
  const closeWord = () => {
    if (!word) return;
    const gap = line.words.length ? space : 0;
    if (line.words.length && line.width + gap + word.width > maxW) closeLine();
    word.x = line.words.length ? line.width + space : 0;
    line.width = word.x + word.width;
    line.words.push(word);
    word = null;
  };
  const closeLine = () => {
    lines.push(line);
    line = { words: [], width: 0 };
  };
  for (const { text, tone } of pieces) {
    for (const part of text.match(/\n|[^\S\n]+|\S+/g) || []) {
      if (part === "\n") {
        closeWord();
        closeLine();
      } else if (!part.trim()) {
        closeWord();
      } else {
        const width = ctx.measureText(part).width;
        if (!word) word = { runs: [], width: 0 };
        word.runs.push({ text: part, tone, dx: word.width });
        word.width += width;
      }
    }
  }
  closeWord();
  if (line.words.length) lines.push(line);
  return lines;
}

function clippedPath(ctx, x, y, w, h, c) {
  ctx.beginPath();
  ctx.moveTo(x + c, y);
  ctx.lineTo(x + w - c, y);
  ctx.lineTo(x + w, y + c);
  ctx.lineTo(x + w, y + h - c);
  ctx.lineTo(x + w - c, y + h);
  ctx.lineTo(x + c, y + h);
  ctx.lineTo(x, y + h - c);
  ctx.lineTo(x, y + c);
  ctx.closePath();
}

async function exportTintypePlatePNG() {
  const pieces = collectPrintPieces();
  if (!pieces.some((p) => p.text.trim())) return;

  const SERIF = '"Old Standard TT", "Bodoni 72", "Times New Roman", serif';
  try {
    await Promise.all([
      document.fonts.load('400 40px "Old Standard TT"'),
      document.fonts.load('italic 400 40px "Old Standard TT"'),
    ]);
  } catch (_) {}

  const W = 1600;
  const H = 2000;
  const plate = { x: 130, y: 130, w: 1340, h: 1590, c: 58 };
  const canvas = els.exportCanvas;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#cbcdc9";
  ctx.fillRect(0, 0, W, H);

  // Contact shadow, then the plate itself
  ctx.save();
  ctx.shadowColor = "rgba(20, 20, 18, 0.42)";
  ctx.shadowBlur = 54;
  ctx.shadowOffsetY = 26;
  ctx.fillStyle = "#131110";
  clippedPath(ctx, plate.x, plate.y, plate.w, plate.h, plate.c);
  ctx.fill();
  ctx.restore();

  const film = document.createElement("canvas");
  paintEmulsion(film, plate.w, plate.h, 58 / 26, 1 + Math.floor(Math.random() * 1e6));
  ctx.save();
  clippedPath(ctx, plate.x, plate.y, plate.w, plate.h, plate.c);
  ctx.clip();
  ctx.drawImage(film, plate.x, plate.y);
  ctx.restore();

  // Largest size that fits the plate, so nothing is ever cut off
  const box = { x: plate.x + 134, w: plate.w - 268, h: plate.h - 300 };
  let size = 86;
  let lead = 1.42;
  let lines = [];
  for (; size >= 20; size -= 2) {
    ctx.font = `400 ${size}px ${SERIF}`;
    lines = layoutPrint(ctx, pieces, box.w);
    if (lines.length * size * lead <= box.h && lines.every((l) => l.width <= box.w)) break;
  }

  const step = size * lead;
  const top = plate.y + 150 + (box.h - lines.length * step) * 0.46;
  const canBlur = "filter" in ctx;
  ctx.textBaseline = "alphabetic";
  lines.forEach((line, row) => {
    const y = top + row * step + size;
    for (const word of line.words) {
      for (const run of word.runs) {
        const ghost = run.tone === "ghost";
        if (canBlur) ctx.filter = ghost ? `blur(${(size * 0.075).toFixed(1)}px)` : "none";
        ctx.fillStyle = ghost
          ? `rgba(185, 192, 198, ${canBlur ? 0.62 : 0.3})`
          : run.tone === "pinned" ? "#f3f2ee" : "#d3cec4";
        ctx.fillText(run.text, box.x + word.x + run.dx, y);
      }
    }
  });
  if (canBlur) ctx.filter = "none";

  // Label
  const baseline = 1868;
  ctx.fillStyle = "#171615";
  ctx.font = `400 58px ${SERIF}`;
  ctx.fillText("Tintype", plate.x, baseline);
  ctx.fillStyle = "#4a4b47";
  ctx.font = `400 30px ${SERIF}`;
  ctx.textAlign = "right";
  ctx.fillText(
    `Exposure ${parseFloat(els.exposureRange.value).toFixed(2)}, ${els.wavesRange.value} waves`,
    plate.x + plate.w,
    baseline - 42
  );
  ctx.font = `italic 400 30px ${SERIF}`;
  ctx.fillText("tintype.rexmhall.com", plate.x + plate.w, baseline);
  ctx.textAlign = "left";

  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.download = `tintype-plate-${Date.now()}.png`;
    link.href = url;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }, "image/png");
}

async function loadModel(autoDevelopAfterSwitch = false) {
  const gen = ++state.loadGen;
  state.abortFlag = true;
  state.developing = false;
  state.queuedRestart = false;
  state.loadingModel = true;
  els.plateFrame.classList.remove("developing");
  els.btnDevelop.disabled = true;
  updatePrimaryButton();
  updateSizeButtons();

  // Immediately terminate any previous model download, compile, or inference pass
  killWorker();
  const ac = new AbortController();
  state.fetchAbort = ac;

  try {
    const spec = MODELS[state.sizeKey] || MODELS.portrait;
    setStatus(`Loading ${spec.label}…`, "loading");
    note(`Loading ${spec.label}…`);
    els.timingReadout.textContent = "";
    setProgress(8);

    const { base, repo } = await resolveModelBase(state.sizeKey);
    if (gen !== state.loadGen) return;
    const isRemote = base.startsWith("http");

    const [cfgResp, tokResp] = await Promise.all([
      fetch(`${base}/config.json`, { signal: ac.signal }),
      fetch(`${base}/tokenizer.json`, { signal: ac.signal }),
    ]);
    if (gen !== state.loadGen) return;
    if (!cfgResp.ok || !tokResp.ok) {
      throw new Error(`Could not load model files from ${isRemote ? repo : base}`);
    }
    state.config = await cfgResp.json();
    const tokJson = await tokResp.json();
    if (gen !== state.loadGen) return;

    state.tokenizer = new TintypeTokenizer(tokJson, state.config);
    state.cleanWordIds = buildCleanWordPool(state.tokenizer);
    updateTokenBudget();

    setProgress(12);
    createInferenceWorker(gen);
    const modelUrl = isRemote
      ? `${base}/tintype_q4.onnx`
      : new URL(`${base}/tintype_q4.onnx`, window.location.href).href;
    await workerCall({ type: "load", modelUrl });
    if (gen !== state.loadGen) return;

    state.workerReady = true;
    state.loadingModel = false;
    setProgress(100);
    setStatus("Ready", "ready");
    els.btnDevelop.disabled = false;
    updateSizeButtons();
    updatePrimaryButton();
    setTimeout(() => {
      if (gen === state.loadGen && !state.developing) setProgress(0);
    }, 400);

    // If the visitor stayed on the opening plate (or just switched model size on the plate), develop now
    if ((!state.userVisitedWrite || autoDevelopAfterSwitch) && state.mode === "plate") {
      const built = state.lastSegments && autoDevelopAfterSwitch
        ? buildCanvasFromSegments(state.lastSegments)
        : buildCanvasFromCompose(true);
      state.ids = built.ids;
      state.ghostIds = built.ghostIds;
      state.waveMap = built.waveMap;
      state.confMap = built.confMap;
      state.savedBeforeWash = built.ids.slice();
      state.savedWaveMap = built.waveMap.slice();
      runDevelop(true);
    }
  } catch (err) {
    if (gen !== state.loadGen || (err && (err.aborted || err.name === "AbortError"))) return;
    console.error(err);
    stopIdleDrift();
    state.loadingModel = false;
    state.workerReady = false;
    updateSizeButtons();
    setProgress(0);
    setStatus("Load failed", "error");
    note(`${err.message}. Press Retry, or switch to Write.`);
  }
}

function init() {
  // Restore saved draft if user wrote one previously
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved && saved.trim()) els.draftInput.value = saved;
  } catch (_) {}

  state.restingNote = els.waveReadout.textContent;
  setComposeHint();
  markStarter();
  updateSizeButtons();
  wireEvents();
  preparePlate();
  startIdleDriftPreview();
  loadModel(false);
}

init();
