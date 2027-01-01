import init, { WasmTpkDecoder } from "./pkg/tokpack_wasm.js";

const PRESET_FINEWEB_URL =
  "https://huggingface.co/datasets/SANTHOSHSACHIN/fineweb-tokpack-sample/resolve/main/fineweb_o200k_32m.tpk";
const PRESET_DOCS_URL = new URL("./samples/v2_u32_docs.tpk", window.location.href).href;
const PRESET_RVQ_URL = new URL("./samples/v3_multimodal_rvq_u16.tpk", window.location.href).href;
const TAIL_PREFETCH_BYTES = 64 * 1024;
const PREFIX_PREFETCH_BYTES = 4 * 1024 * 1024;

const el = (id) => document.getElementById(id);

const ui = {
  wasmStatus: el("wasm-status"),
  tabRemote: el("tab-remote"),
  tabLocal: el("tab-local"),
  paneRemote: el("pane-remote"),
  paneLocal: el("pane-local"),
  remoteForm: el("remote-form"),
  urlInput: el("url-input"),
  btnOpenUrl: el("btn-open-url"),
  btnPresetFineweb: el("btn-preset-fineweb"),
  btnPresetDocs: el("btn-preset-docs"),
  btnPresetRvq: el("btn-preset-rvq"),
  dropzone: el("dropzone"),
  fileInput: el("file-input"),
  statusLine: el("status-line"),
  telemetryPanel: el("telemetry-panel"),
  heatmapPanel: el("heatmap-panel"),
  seekerPanel: el("seeker-panel"),
  mFormat: el("m-format"),
  mCodec: el("m-codec"),
  mDtype: el("m-dtype"),
  mTokens: el("m-tokens"),
  mBlocks: el("m-blocks"),
  mDocs: el("m-docs"),
  mShape: el("m-shape"),
  mSize: el("m-size"),
  mBpt: el("m-bpt"),
  mCrc: el("m-crc"),
  mSha256: el("m-sha256"),
  mOpenStats: el("m-open-stats"),
  heatmapLegend: el("heatmap-legend"),
  canvas: el("heatmap-canvas"),
  tooltip: el("heatmap-tooltip"),
  seekForm: el("seek-form"),
  offsetInput: el("offset-input"),
  windowSelect: el("window-select"),
  btnSeek: el("btn-seek"),
  btnPrevBlock: el("btn-prev-block"),
  btnNextBlock: el("btn-next-block"),
  sLatency: el("s-latency"),
  sEgress: el("s-egress"),
  sSaved: el("s-saved"),
  seekDetail: el("seek-detail"),
  tokenGrid: el("token-grid"),
};

const state = {
  wasmReady: false,
  decoder: null,
  source: null, // { kind: 'remote'|'local', readRange(start, end) -> Promise<Uint8Array>, size: number }
  blockBpt: [],
  blockSizes: [],
  activeBlock: 0,
  bptMin: 0,
  bptMax: 0,
};

function fmtBytes(n) {
  if (!Number.isFinite(n)) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
}

function fmtInt(n) {
  return Number.isFinite(n) ? Math.floor(n).toLocaleString("en-US") : "—";
}

function setStatus(msg, tone = "") {
  ui.statusLine.textContent = msg;
  ui.statusLine.className = tone ? `status-line ${tone}` : "status-line";
}

function setMode(mode) {
  const isRemote = mode === "remote";
  ui.tabRemote.classList.toggle("active", isRemote);
  ui.tabLocal.classList.toggle("active", !isRemote);
  ui.tabRemote.setAttribute("aria-selected", String(isRemote));
  ui.tabLocal.setAttribute("aria-selected", String(!isRemote));
  ui.paneRemote.classList.toggle("hidden", !isRemote);
  ui.paneLocal.classList.toggle("hidden", isRemote);
}

function makeRemoteSource(url) {
  return {
    kind: "remote",
    label: url,
    async stat() {
      const res = await fetch(url, { method: "HEAD" });
      if (!res.ok) {
        throw new Error(`HEAD failed with HTTP ${res.status}`);
      }
      const lenHeader = res.headers.get("content-length");
      const size = lenHeader ? Number(lenHeader) : NaN;
      if (!Number.isFinite(size) || size <= 0) {
        throw new Error("Server did not return a valid Content-Length header (check CORS Expose-Headers)");
      }
      return size;
    },
    async readRange(start, end) {
      if (end <= start) return new Uint8Array(0);
      const res = await fetch(url, {
        method: "GET",
        headers: { Range: `bytes=${start}-${end - 1}` },
      });
      if (res.status !== 206 && !(res.status === 200 && start === 0)) {
        throw new Error(`Range request failed with HTTP ${res.status} (bytes=${start}-${end - 1})`);
      }
      const buf = new Uint8Array(await res.arrayBuffer());
      if (res.status === 200 && buf.length > end - start) {
        return buf.slice(start, end);
      }
      if (buf.length !== end - start) {
        throw new Error(`Short read: expected ${end - start} bytes, got ${buf.length}`);
      }
      return buf;
    },
  };
}

function makeLocalSource(file) {
  return {
    kind: "local",
    label: file.name,
    async stat() {
      return file.size;
    },
    async readRange(start, end) {
      if (end <= start) return new Uint8Array(0);
      const slice = file.slice(start, end);
      return new Uint8Array(await slice.arrayBuffer());
    },
  };
}

function disposeDecoder() {
  if (state.decoder) {
    state.decoder.free();
    state.decoder = null;
  }
}

async function openShard(source) {
  if (!state.wasmReady) {
    throw new Error("WASM module is not initialized yet");
  }
  disposeDecoder();
  setStatus(`Opening ${source.label}...`);
  const t0 = performance.now();
  let requests = 0;
  let bytesFetched = 0;

  const fileSize = await source.stat();
  requests += 1;
  if (fileSize < 72) {
    throw new Error(`File too small to be a TPK1 container (${fileSize} bytes)`);
  }

  // Request 2: tail slice covering the trailing 8-byte footer offset and typical footer index.
  const tailLen = Math.min(fileSize, TAIL_PREFETCH_BYTES);
  const tailStart = fileSize - tailLen;
  const tailBuf = await source.readRange(tailStart, fileSize);
  requests += 1;
  bytesFetched += tailBuf.length;

  const tail8 = tailBuf.subarray(tailBuf.length - 8);
  const footerOffset = WasmTpkDecoder.parse_footer_offset(tail8, fileSize);

  let footerBytes;
  if (footerOffset >= tailStart) {
    const rel = footerOffset - tailStart;
    footerBytes = tailBuf.subarray(rel, tailBuf.length - 8);
  } else {
    footerBytes = await source.readRange(footerOffset, fileSize - 8);
    requests += 1;
    bytesFetched += footerBytes.length;
  }

  // Request 3: prefix covering header + model (grows only if a large model exceeds PREFIX_PREFETCH_BYTES).
  let prefixLen = Math.min(footerOffset, PREFIX_PREFETCH_BYTES);
  let decoder = null;
  let lastErr = null;
  while (true) {
    const prefixBuf = await source.readRange(0, prefixLen);
    requests += 1;
    bytesFetched += prefixBuf.length;
    try {
      decoder = new WasmTpkDecoder(prefixBuf, footerBytes, footerOffset, fileSize);
      break;
    } catch (err) {
      lastErr = err;
      if (prefixLen >= footerOffset) {
        throw err;
      }
      prefixLen = Math.min(footerOffset, prefixLen * 2);
    }
  }
  if (!decoder) {
    throw lastErr || new Error("Failed to construct WasmTpkDecoder");
  }

  const openMs = performance.now() - t0;
  state.decoder = decoder;
  state.source = { ...source, size: fileSize };
  state.activeBlock = 0;

  renderTelemetry(decoder, openMs, requests, bytesFetched);
  computeHeatmapData(decoder);
  renderHeatmap();

  ui.telemetryPanel.classList.remove("hidden");
  ui.heatmapPanel.classList.remove("hidden");
  ui.seekerPanel.classList.remove("hidden");
  ui.offsetInput.max = String(Math.max(0, decoder.total_tokens() - 1));
  ui.offsetInput.value = "0";

  setStatus(`Opened ${source.label} in ${openMs.toFixed(1)} ms (${requests} requests, ${fmtBytes(bytesFetched)})`, "ok");

  if (decoder.total_tokens() > 0) {
    await seekWindow(0, Number(ui.windowSelect.value));
  } else {
    ui.seekDetail.textContent = "Empty shard (0 tokens).";
    ui.tokenGrid.innerHTML = "";
  }
}

function renderTelemetry(dec, openMs, requests, bytesFetched) {
  const dtype = dec.dtype();
  const elemBytes = dtype === "u16" ? 2 : 4;
  const totalTokens = dec.total_tokens();
  const fileLen = dec.file_len();
  const rawBytes = totalTokens * elemBytes;
  const bpt = totalTokens > 0 ? (fileLen * 8) / totalTokens : 0;
  const docs = dec.doc_count();
  const shape = dec.tensor_shape();
  const hasCrc = dec.has_metadata_crc32();

  ui.mFormat.textContent = `TPK1 v${dec.format_version()}`;
  ui.mCodec.textContent = dec.codec();
  ui.mDtype.textContent = dtype;
  ui.mTokens.textContent = fmtInt(totalTokens);
  ui.mBlocks.textContent = fmtInt(dec.num_blocks());
  ui.mDocs.textContent = docs === undefined ? "none" : fmtInt(docs);
  ui.mShape.textContent = shape ? `[${Array.from(shape).join(", ")}]` : "—";
  ui.mSize.textContent = `${fmtBytes(fileLen)} / ${fmtBytes(rawBytes)}`;
  ui.mBpt.textContent = totalTokens > 0 ? `${bpt.toFixed(2)} b/tok` : "—";
  ui.mCrc.textContent = hasCrc ? "verified" : "none";
  ui.mCrc.className = hasCrc ? "metric-value accent-emerald" : "metric-value";
  ui.mSha256.textContent = dec.sha256_hex();
  ui.mOpenStats.textContent = `${openMs.toFixed(1)} ms · ${requests} reqs · ${fmtBytes(bytesFetched)}`;
}

function computeHeatmapData(dec) {
  const sizes = Array.from(dec.block_sizes());
  const blockTokens = dec.block_tokens();
  const totalTokens = dec.total_tokens();
  const bpt = new Array(sizes.length);
  let minV = Infinity;
  let maxV = 0;

  for (let i = 0; i < sizes.length; i += 1) {
    const startTok = i * blockTokens;
    const count = Math.min(blockTokens, Math.max(0, totalTokens - startTok));
    const val = count > 0 ? (sizes[i] * 8) / count : 0;
    bpt[i] = val;
    if (val < minV) minV = val;
    if (val > maxV) maxV = val;
  }

  state.blockSizes = sizes;
  state.blockBpt = bpt;
  state.bptMin = Number.isFinite(minV) ? minV : 0;
  state.bptMax = maxV > 0 ? maxV : 1;

  if (sizes.length > 0) {
    ui.heatmapLegend.textContent = `${state.bptMin.toFixed(2)} – ${state.bptMax.toFixed(2)} bits/token · ${fmtInt(sizes.length)} blocks`;
  } else {
    ui.heatmapLegend.textContent = "0 blocks";
  }
}

function bptColor(val, minV, maxV, isActive) {
  if (isActive) return "#f59e0b";
  const span = Math.max(0.01, maxV - minV);
  const t = Math.min(1, Math.max(0, (val - minV) / span));
  // Emerald (#34d399) for low entropy -> Cyan (#22d3ee) -> Deep Cobalt (#38bdf8 / #818cf8)
  const r = Math.round(52 + (129 - 52) * t);
  const g = Math.round(211 + (140 - 211) * t);
  const b = Math.round(153 + (248 - 153) * t);
  return `rgb(${r}, ${g}, ${b})`;
}

function renderHeatmap() {
  const canvas = ui.canvas;
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(300, Math.floor(rect.width));
  const height = 148;
  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const n = state.blockBpt.length;
  if (n === 0) {
    ctx.fillStyle = "#8b96ad";
    ctx.font = "12px monospace";
    ctx.fillText("No blocks in shard.", 12, height / 2);
    return;
  }

  const padTop = 10;
  const padBottom = 18;
  const chartH = height - padTop - padBottom;
  const maxVal = state.bptMax * 1.06;

  // Faint horizontal guide lines
  ctx.strokeStyle = "#1e2636";
  ctx.lineWidth = 1;
  for (let g = 0; g <= 2; g += 1) {
    const y = Math.round(padTop + (chartH * g) / 2) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  // Bucket blocks when num_blocks > pixel width.
  const numBars = Math.min(n, width);
  const barW = width / numBars;
  for (let b = 0; b < numBars; b += 1) {
    const i0 = Math.floor((b * n) / numBars);
    const i1 = Math.max(i0 + 1, Math.floor(((b + 1) * n) / numBars));
    let sum = 0;
    let containsActive = false;
    for (let i = i0; i < i1; i += 1) {
      sum += state.blockBpt[i];
      if (i === state.activeBlock) containsActive = true;
    }
    const avg = sum / (i1 - i0);
    const barH = Math.max(3, (avg / maxVal) * chartH);
    const x = b * barW;
    const w = Math.max(1, barW - (numBars < width / 2 ? 1 : 0));
    ctx.fillStyle = bptColor(avg, state.bptMin, state.bptMax, containsActive);
    ctx.fillRect(x, padTop + chartH - barH, w, barH);
  }

  ctx.fillStyle = "#8b96ad";
  ctx.font = "10px monospace";
  ctx.fillText("block 0", 2, height - 4);
  const endLabel = `block ${n - 1}`;
  const tw = ctx.measureText(endLabel).width;
  ctx.fillText(endLabel, width - tw - 2, height - 4);
}

function blockIndexFromCanvasEvent(ev) {
  const n = state.blockBpt.length;
  if (n === 0) return -1;
  const rect = ui.canvas.getBoundingClientRect();
  const relX = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
  return Math.min(n - 1, Math.floor(relX * n));
}

async function seekWindow(rawOffset, windowSize) {
  const dec = state.decoder;
  const src = state.source;
  if (!dec || !src) return;

  const totalTokens = dec.total_tokens();
  if (totalTokens === 0) return;

  const offset = Math.max(0, Math.min(totalTokens - 1, Math.floor(rawOffset)));
  const len = Math.max(1, Math.min(windowSize, totalTokens - offset));
  const endTok = offset + len;
  const bt = dec.block_tokens();
  const firstBlock = Math.floor(offset / bt);
  const lastBlock = Math.floor((endTok - 1) / bt);
  const elemBytes = dec.dtype() === "u16" ? 2 : 4;

  ui.offsetInput.value = String(offset);
  ui.btnSeek.disabled = true;
  const t0 = performance.now();
  let bytesFetched = 0;

  try {
    const out = new Uint32Array(len);
    let writePos = 0;

    for (let blk = firstBlock; blk <= lastBlock; blk += 1) {
      const range = dec.block_byte_range(blk);
      const byteStart = range[0];
      const byteEnd = range[1];
      const payload = await src.readRange(byteStart, byteEnd);
      bytesFetched += payload.length;

      const decoded = dec.decode_block_u32(blk, payload);
      const blkStartTok = blk * bt;
      const sliceStart = blk === firstBlock ? offset - blkStartTok : 0;
      const sliceEnd = blk === lastBlock ? endTok - blkStartTok : decoded.length;
      const chunk = decoded.subarray(sliceStart, sliceEnd);
      out.set(chunk, writePos);
      writePos += chunk.length;
    }

    const elapsedMs = performance.now() - t0;
    const rawShardBytes = totalTokens * elemBytes;
    const savedPct = rawShardBytes > 0 ? (1 - bytesFetched / rawShardBytes) * 100 : 0;

    state.activeBlock = firstBlock;
    renderHeatmap();

    ui.sLatency.textContent = `${elapsedMs.toFixed(1)} ms`;
    ui.sEgress.textContent = `${fmtBytes(bytesFetched)} fetched`;
    ui.sSaved.textContent = `${savedPct.toFixed(3)}% egress saved`;
    ui.seekDetail.textContent =
      `tokens [${fmtInt(offset)}..${fmtInt(endTok)}) · blocks ${firstBlock}..${lastBlock} · ` +
      `${fmtBytes(bytesFetched)} / ${fmtBytes(src.size)} shard`;

    renderTokenGrid(out, offset);
  } catch (err) {
    setStatus(`Seek failed: ${err.message || err}`, "error");
  } finally {
    ui.btnSeek.disabled = false;
  }
}

function renderTokenGrid(tokens, baseOffset) {
  const frag = document.createDocumentFragment();
  for (let i = 0; i < tokens.length; i += 1) {
    const cell = document.createElement("div");
    cell.className = "tok-cell";
    const idx = document.createElement("span");
    idx.className = "tok-idx";
    idx.textContent = String(baseOffset + i);
    const val = document.createElement("span");
    val.className = "tok-id";
    val.textContent = String(tokens[i]);
    cell.append(idx, val);
    frag.appendChild(cell);
  }
  ui.tokenGrid.innerHTML = "";
  ui.tokenGrid.appendChild(frag);
}

async function handleOpenUrl(url) {
  const trimmed = url.trim();
  if (!trimmed) return;
  ui.btnOpenUrl.disabled = true;
  try {
    await openShard(makeRemoteSource(trimmed));
  } catch (err) {
    setStatus(`Failed to open remote shard: ${err.message || err}`, "error");
  } finally {
    ui.btnOpenUrl.disabled = false;
  }
}

async function handleOpenFile(file) {
  if (!file) return;
  try {
    await openShard(makeLocalSource(file));
  } catch (err) {
    setStatus(`Failed to open local shard: ${err.message || err}`, "error");
  }
}

// Event wiring
ui.tabRemote.addEventListener("click", () => setMode("remote"));
ui.tabLocal.addEventListener("click", () => setMode("local"));

ui.remoteForm.addEventListener("submit", (ev) => {
  ev.preventDefault();
  handleOpenUrl(ui.urlInput.value);
});

ui.btnPresetFineweb.addEventListener("click", () => {
  ui.urlInput.value = PRESET_FINEWEB_URL;
  handleOpenUrl(PRESET_FINEWEB_URL);
});

ui.btnPresetDocs.addEventListener("click", () => {
  ui.urlInput.value = PRESET_DOCS_URL;
  handleOpenUrl(PRESET_DOCS_URL);
});

ui.btnPresetRvq.addEventListener("click", () => {
  ui.urlInput.value = PRESET_RVQ_URL;
  handleOpenUrl(PRESET_RVQ_URL);
});

ui.fileInput.addEventListener("change", () => {
  const file = ui.fileInput.files?.[0];
  handleOpenFile(file);
});

ui.dropzone.addEventListener("dragover", (ev) => {
  ev.preventDefault();
  ui.dropzone.classList.add("dragover");
});

ui.dropzone.addEventListener("dragleave", () => {
  ui.dropzone.classList.remove("dragover");
});

ui.dropzone.addEventListener("drop", (ev) => {
  ev.preventDefault();
  ui.dropzone.classList.remove("dragover");
  const file = ev.dataTransfer?.files?.[0];
  handleOpenFile(file);
});

ui.seekForm.addEventListener("submit", (ev) => {
  ev.preventDefault();
  seekWindow(Number(ui.offsetInput.value || 0), Number(ui.windowSelect.value));
});

ui.btnPrevBlock.addEventListener("click", () => {
  if (!state.decoder) return;
  const target = Math.max(0, state.activeBlock - 1);
  seekWindow(target * state.decoder.block_tokens(), Number(ui.windowSelect.value));
});

ui.btnNextBlock.addEventListener("click", () => {
  if (!state.decoder) return;
  const maxBlk = Math.max(0, state.decoder.num_blocks() - 1);
  const target = Math.min(maxBlk, state.activeBlock + 1);
  seekWindow(target * state.decoder.block_tokens(), Number(ui.windowSelect.value));
});

ui.canvas.addEventListener("mousemove", (ev) => {
  const idx = blockIndexFromCanvasEvent(ev);
  if (idx < 0) {
    ui.tooltip.classList.add("hidden");
    return;
  }
  const bpt = state.blockBpt[idx];
  const sz = state.blockSizes[idx];
  ui.tooltip.textContent = `block ${idx} · ${fmtBytes(sz)} · ${bpt.toFixed(2)} b/tok`;
  const wrapRect = ui.canvas.parentElement.getBoundingClientRect();
  const left = Math.min(wrapRect.width - 190, Math.max(8, ev.clientX - wrapRect.left + 10));
  ui.tooltip.style.left = `${left}px`;
  ui.tooltip.style.top = "8px";
  ui.tooltip.classList.remove("hidden");
});

ui.canvas.addEventListener("mouseleave", () => {
  ui.tooltip.classList.add("hidden");
});

ui.canvas.addEventListener("click", (ev) => {
  const idx = blockIndexFromCanvasEvent(ev);
  if (idx < 0 || !state.decoder) return;
  seekWindow(idx * state.decoder.block_tokens(), Number(ui.windowSelect.value));
});

window.addEventListener("resize", () => {
  if (state.decoder) renderHeatmap();
});

async function boot() {
  try {
    await init();
    state.wasmReady = true;
    ui.wasmStatus.textContent = "WASM ready";
    ui.wasmStatus.classList.add("ready");
  } catch (err) {
    ui.wasmStatus.textContent = "WASM error";
    ui.wasmStatus.classList.add("error");
    setStatus(`Failed to initialize WASM module: ${err.message || err}`, "error");
  }
}

boot();
