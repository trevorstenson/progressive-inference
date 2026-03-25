/**
 * Progressive WebGPU Inference demo tab.
 *
 * Shows model output updating in real-time as layers download,
 * with a quality graph and side-by-side comparison against
 * waiting for the full download.
 */

import { ProgressiveModel } from 'progressive-inference';
import type { DownloadProgress, ProgressiveModelConfig, QualitySnapshot } from 'progressive-inference';

// ── DOM elements ────────────────────────────────────────────────────
const taskSelect = document.getElementById('wg-task-select') as HTMLSelectElement;
const textInput = document.getElementById('wg-text-input') as HTMLInputElement;
const startBtn = document.getElementById('wg-start-btn') as HTMLButtonElement;
const notice = document.getElementById('webgpu-notice') as HTMLDivElement;

// Progressive panel
const progStatus = document.getElementById('wg-prog-status') as HTMLSpanElement;
const progProgressBar = document.getElementById('wg-prog-progress-bar') as HTMLDivElement;
const progProgressText = document.getElementById('wg-prog-progress-text') as HTMLSpanElement;
const progProgressDetails = document.getElementById('wg-prog-progress-details') as HTMLDivElement;
const progTimer = document.getElementById('wg-prog-timer') as HTMLSpanElement;
const progResult = document.getElementById('wg-prog-result') as HTMLDivElement;
const progBadge = document.getElementById('wg-prog-badge') as HTMLSpanElement;
const progLayerMap = document.getElementById('wg-prog-layer-map') as HTMLDivElement;
const layersUsedEl = document.getElementById('wg-layers-used') as HTMLSpanElement;
const layersTotalEl = document.getElementById('wg-layers-total') as HTMLSpanElement;

// Standard panel
const stdStatus = document.getElementById('wg-std-status') as HTMLSpanElement;
const stdProgressBar = document.getElementById('wg-std-progress-bar') as HTMLDivElement;
const stdProgressText = document.getElementById('wg-std-progress-text') as HTMLSpanElement;
const stdTimer = document.getElementById('wg-std-timer') as HTMLSpanElement;
const stdResult = document.getElementById('wg-std-result') as HTMLDivElement;
const stdBadge = document.getElementById('wg-std-badge') as HTMLSpanElement;
const waitingMessage = document.getElementById('wg-waiting-message') as HTMLDivElement;

// Quality graph
const qualityCanvas = document.getElementById('wg-quality-canvas') as HTMLCanvasElement;
const qualitySubtitle = document.getElementById('wg-quality-subtitle') as HTMLSpanElement;

// Console log
const consoleLog = document.getElementById('wg-console-log') as HTMLDivElement;
const consoleClearBtn = document.getElementById('wg-console-clear-btn') as HTMLButtonElement;

let running = false;
let progTimerInterval: ReturnType<typeof setInterval> | null = null;
let stdTimerInterval: ReturnType<typeof setInterval> | null = null;
let runStartTime = 0;

// ── Layer map state ─────────────────────────────────────────────────
type LayerStatus = 'pending' | 'downloading' | 'loaded';
interface LayerEntry { name: string; status: LayerStatus; el: HTMLDivElement }
let layerEntries: LayerEntry[] = [];

// ── Quality graph state ─────────────────────────────────────────────
let qualitySnapshots: { time: number; confidence: number; layers: number; total: number }[] = [];

// ── Helpers ─────────────────────────────────────────────────────────
function formatTime(ms: number): string {
  if (ms < 1000) return `${ms.toFixed(0)}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

function formatBytes(bytes: number): string {
  if (bytes === 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function elapsedSinceStart(): string {
  const ms = performance.now() - runStartTime;
  return `+${(ms / 1000).toFixed(2)}s`;
}

// ── Console log ─────────────────────────────────────────────────────
type ConsoleEventType = 'progress' | 'layer' | 'quality' | 'full' | 'transition' | 'error' | 'info';

function logEvent(eventType: ConsoleEventType, eventName: string, detail: string): void {
  const entry = document.createElement('div');
  entry.className = 'console-entry';
  entry.innerHTML = `<span class="console-time">${elapsedSinceStart()}</span><span class="console-event console-event-${eventType}">${eventName}</span><span class="console-detail">${detail}</span>`;
  consoleLog.appendChild(entry);
  consoleLog.scrollTop = consoleLog.scrollHeight;
}

function clearConsole(): void {
  consoleLog.innerHTML = '';
}

consoleClearBtn.addEventListener('click', clearConsole);

// ── Layer map rendering ─────────────────────────────────────────────
function initLayerMap(count: number): void {
  progLayerMap.innerHTML = '';
  layerEntries = [];
  for (let i = 0; i < count; i++) {
    const name = `layer.${i}`;
    const el = document.createElement('div');
    el.className = 'layer-box layer-box-pending';
    const shortLabel = i === 0 ? 'E' : i === count - 1 ? 'H' : `${i}`;
    el.textContent = shortLabel;
    el.title = name;
    progLayerMap.appendChild(el);
    layerEntries.push({ name, status: 'pending', el });
  }
}

function setLayerStatus(index: number, status: LayerStatus): void {
  if (index < 0 || index >= layerEntries.length) return;
  const entry = layerEntries[index];
  if (entry.status === status) return;
  entry.status = status;
  entry.el.className = `layer-box layer-box-${status}`;
  if (status === 'loaded') {
    entry.el.classList.add('layer-box-loaded-flash');
    setTimeout(() => entry.el.classList.remove('layer-box-loaded-flash'), 500);
  }
}

// ── Badge helpers ───────────────────────────────────────────────────
function setBadge(badge: HTMLSpanElement, text: string, type: 'idle' | 'loading' | 'preview' | 'full'): void {
  badge.textContent = text;
  badge.className = `model-badge model-badge-${type}`;
}

// ── Timer ───────────────────────────────────────────────────────────
function startTimer(timerEl: HTMLSpanElement, startTime: number): ReturnType<typeof setInterval> {
  return setInterval(() => {
    const elapsed = performance.now() - startTime;
    timerEl.textContent = formatTime(elapsed);
    timerEl.className = 'timer-value timer-running';
  }, 50);
}

function stopTimer(interval: ReturnType<typeof setInterval>, timerEl: HTMLSpanElement, startTime: number): void {
  clearInterval(interval);
  const elapsed = performance.now() - startTime;
  timerEl.textContent = formatTime(elapsed);
  timerEl.className = 'timer-value timer-done';
}

// ── Quality graph rendering ─────────────────────────────────────────
function drawQualityGraph(): void {
  const ctx = qualityCanvas.getContext('2d');
  if (!ctx) return;

  const dpr = window.devicePixelRatio || 1;
  const rect = qualityCanvas.getBoundingClientRect();
  qualityCanvas.width = rect.width * dpr;
  qualityCanvas.height = rect.height * dpr;
  ctx.scale(dpr, dpr);

  const w = rect.width;
  const h = rect.height;
  const pad = { top: 20, right: 20, bottom: 30, left: 50 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  // Clear
  ctx.clearRect(0, 0, w, h);

  // Background grid
  ctx.strokeStyle = '#21262d';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (plotH / 4) * i;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
  }

  // Y-axis labels
  ctx.fillStyle = '#8b949e';
  ctx.font = '10px SF Mono, Fira Code, monospace';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (plotH / 4) * i;
    const val = 1 - i * 0.25;
    ctx.fillText(val.toFixed(2), pad.left - 6, y + 3);
  }

  // X-axis label
  ctx.textAlign = 'center';
  ctx.fillText('Time (seconds)', pad.left + plotW / 2, h - 4);

  if (qualitySnapshots.length === 0) {
    ctx.fillStyle = '#484f58';
    ctx.font = '12px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Quality data will appear as inference runs', pad.left + plotW / 2, pad.top + plotH / 2);
    return;
  }

  const maxTime = Math.max(qualitySnapshots[qualitySnapshots.length - 1].time, 1);

  // X-axis time labels
  ctx.fillStyle = '#8b949e';
  ctx.font = '10px SF Mono, Fira Code, monospace';
  ctx.textAlign = 'center';
  const xTicks = 5;
  for (let i = 0; i <= xTicks; i++) {
    const t = (maxTime / xTicks) * i;
    const x = pad.left + (t / maxTime) * plotW;
    ctx.fillText(`${(t / 1000).toFixed(1)}s`, x, h - 16);
  }

  // Plot line
  ctx.beginPath();
  ctx.strokeStyle = '#58a6ff';
  ctx.lineWidth = 2;
  ctx.lineJoin = 'round';

  for (let i = 0; i < qualitySnapshots.length; i++) {
    const s = qualitySnapshots[i];
    const x = pad.left + (s.time / maxTime) * plotW;
    const y = pad.top + (1 - s.confidence) * plotH;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Fill area under curve
  if (qualitySnapshots.length > 1) {
    ctx.beginPath();
    for (let i = 0; i < qualitySnapshots.length; i++) {
      const s = qualitySnapshots[i];
      const x = pad.left + (s.time / maxTime) * plotW;
      const y = pad.top + (1 - s.confidence) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    const lastX = pad.left + (qualitySnapshots[qualitySnapshots.length - 1].time / maxTime) * plotW;
    ctx.lineTo(lastX, pad.top + plotH);
    ctx.lineTo(pad.left + (qualitySnapshots[0].time / maxTime) * plotW, pad.top + plotH);
    ctx.closePath();
    ctx.fillStyle = 'rgba(88, 166, 255, 0.1)';
    ctx.fill();
  }

  // Plot dots with layer annotations
  for (let i = 0; i < qualitySnapshots.length; i++) {
    const s = qualitySnapshots[i];
    const x = pad.left + (s.time / maxTime) * plotW;
    const y = pad.top + (1 - s.confidence) * plotH;

    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fillStyle = '#58a6ff';
    ctx.fill();
    ctx.strokeStyle = '#0d1117';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Layer count label above dot
    ctx.fillStyle = '#8b949e';
    ctx.font = '9px SF Mono, Fira Code, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`${s.layers}/${s.total}`, x, y - 8);
  }
}

function resetQualityGraph(): void {
  qualitySnapshots = [];
  drawQualityGraph();
}

// ── Result formatting ───────────────────────────────────────────────
function formatEmbeddingResult(embedding: Float32Array, layers: number, total: number, updated?: boolean): string {
  const dims = embedding.length;
  const preview = Array.from(embedding.slice(0, 5)).map(v => v.toFixed(4)).join(', ');
  const badge = updated ? '<span class="result-diff-badge">Updated</span>' : '';
  return `
    <div class="result-content${updated ? ' result-updated' : ''}">
      <span class="result-tag result-tag-preview">Layers ${layers}/${total}${badge}</span>
      <div class="result-data">
        <div><strong>Dimensions:</strong> ${dims}</div>
        <div><strong>Values:</strong> [${preview}, ...]</div>
      </div>
    </div>
  `;
}

function formatClassificationResult(labels: { label: string; score: number }[], layers: number, total: number, updated?: boolean): string {
  const badge = updated ? '<span class="result-diff-badge">Updated</span>' : '';
  const rows = labels.slice(0, 5).map(l => `
    <div class="label-row">
      <span class="label-name">${l.label}</span>
      <div class="label-bar-container">
        <div class="label-bar" style="width: ${(l.score * 100).toFixed(1)}%"></div>
      </div>
      <span class="label-score">${(l.score * 100).toFixed(1)}%</span>
    </div>
  `).join('');
  return `
    <div class="result-content${updated ? ' result-updated' : ''}">
      <span class="result-tag result-tag-preview">Layers ${layers}/${total}${badge}</span>
      <div class="result-data">${rows}</div>
    </div>
  `;
}

function formatGenerationResult(text: string, layers: number, total: number, updated?: boolean): string {
  const badge = updated ? '<span class="result-diff-badge">Updated</span>' : '';
  return `
    <div class="result-content${updated ? ' result-updated' : ''}">
      <span class="result-tag result-tag-preview">Layers ${layers}/${total}${badge}</span>
      <div class="result-data">
        <div class="wg-generated-text">${escapeHtml(text)}</div>
      </div>
    </div>
  `;
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

// ── Panel reset ─────────────────────────────────────────────────────
function resetProgressivePanel(): void {
  progStatus.textContent = 'Idle';
  progStatus.className = 'status-value';
  progProgressBar.style.width = '0%';
  progProgressText.textContent = '0%';
  progProgressDetails.textContent = '';
  progTimer.textContent = '\u2014';
  progTimer.className = 'timer-value';
  progResult.innerHTML = '<span class="result-placeholder">Output will update in real-time as layers download</span>';
  setBadge(progBadge, 'Idle', 'idle');
  progLayerMap.innerHTML = '<span class="layer-map-placeholder">Layers will appear during download</span>';
  layerEntries = [];
  layersUsedEl.textContent = '0';
  layersTotalEl.textContent = '0';
}

function resetStandardPanel(): void {
  stdStatus.textContent = 'Idle';
  stdStatus.className = 'status-value';
  stdProgressBar.style.width = '0%';
  stdProgressText.textContent = '0%';
  stdTimer.textContent = '\u2014';
  stdTimer.className = 'timer-value';
  stdResult.innerHTML = '<span class="result-placeholder">No output until model fully downloads</span>';
  setBadge(stdBadge, 'Idle', 'idle');
  waitingMessage.style.display = 'none';
}

// ── Config ──────────────────────────────────────────────────────────
function getWebGPUConfig(): ProgressiveModelConfig {
  const task = taskSelect.value;
  // Use original HuggingFace models (not Xenova) because the WebGPU progressive
  // pipeline needs safetensors files. Xenova models only have ONNX files.
  if (task === 'embeddings') {
    return {
      task: 'feature-extraction',
      preview: { backend: 'webgpu', model: 'sentence-transformers/all-MiniLM-L6-v2' },
      full: { backend: 'webgpu', model: 'sentence-transformers/all-MiniLM-L6-v2' },
      cascade: { strategy: 'immediate' },
    };
  }
  if (task === 'generation') {
    return {
      task: 'text-generation',
      preview: { backend: 'webgpu', model: 'openai-community/gpt2' },
      full: { backend: 'webgpu', model: 'openai-community/gpt2' },
      cascade: { strategy: 'immediate' },
    };
  }
  return {
    task: 'text-classification',
    preview: { backend: 'webgpu', model: 'lxyuan/distilbert-base-multilingual-cased-sentiments-student' },
    full: { backend: 'webgpu', model: 'lxyuan/distilbert-base-multilingual-cased-sentiments-student' },
    cascade: { strategy: 'immediate' },
  };
}

// ── Progressive runner ──────────────────────────────────────────────
async function runProgressive(model: ProgressiveModel, inputText: string): Promise<void> {
  const config = getWebGPUConfig();
  const startTime = performance.now();
  let firstResultReceived = false;
  let downloadStartTime: number | null = null;
  let layerMapInitialized = false;
  let latestLayers = 0;
  let latestTotal = 0;
  let inferenceCount = 0;

  progStatus.textContent = 'Initializing WebGPU...';
  progStatus.className = 'status-value status-loading';
  setBadge(progBadge, 'Loading', 'loading');
  progTimerInterval = startTimer(progTimer, startTime);

  logEvent('info', 'webgpu:start', `Task: ${config.task}, Model: ${config.full.model}`);

  // ── Event: download:progress ──
  model.on('download:progress', (progress: DownloadProgress) => {
    if (!downloadStartTime) downloadStartTime = performance.now();

    const pct = Math.round(progress.percent * 100);
    progProgressBar.style.width = `${pct}%`;
    progProgressText.textContent = `${pct}% (${progress.layersReady}/${progress.layersTotal} layers)`;
    latestLayers = progress.layersReady;
    latestTotal = progress.layersTotal;
    layersUsedEl.textContent = String(progress.layersReady);
    layersTotalEl.textContent = String(progress.layersTotal);

    const loaded = formatBytes(progress.bytesLoaded);
    const total = formatBytes(progress.bytesTotal);
    let etaStr = '';
    if (progress.percent > 0 && progress.percent < 1 && downloadStartTime) {
      const elapsed = performance.now() - downloadStartTime;
      const estimatedTotal = elapsed / progress.percent;
      const remaining = estimatedTotal - elapsed;
      etaStr = ` \u2014 ETA: ${formatTime(remaining)}`;
    }
    progProgressDetails.textContent = `${loaded} / ${total}${etaStr}`;

    // Initialize layer map
    if (!layerMapInitialized && progress.layersTotal > 0) {
      initLayerMap(progress.layersTotal);
      layerMapInitialized = true;
    }

    // Update layer statuses
    if (layerMapInitialized) {
      for (let i = 0; i < layerEntries.length; i++) {
        if (layerEntries[i].status === 'loaded') continue;
        if (i < progress.layersReady) {
          setLayerStatus(i, 'loaded');
        } else if (i <= progress.layersReady + 1 && progress.percent < 1) {
          if (layerEntries[i].status !== 'downloading') {
            setLayerStatus(i, 'downloading');
          }
        }
      }
    }

    if (pct % 10 === 0 || pct === 100) {
      logEvent('progress', 'download:progress', `${pct}% \u2014 ${loaded}/${total} \u2014 ${progress.layersReady}/${progress.layersTotal} layers`);
    }
  });

  // ── Event: layer:ready ──
  model.on('layer:ready', (data: { layer: string; tensors: Map<string, ArrayBuffer> }) => {
    logEvent('layer', 'layer:ready', `${data.layer} (${data.tensors.size} tensors)`);

    // Update layer map
    const idx = layerEntries.findIndex(e => e.name === data.layer);
    if (idx >= 0) {
      setLayerStatus(idx, 'loaded');
    } else {
      const pending = layerEntries.findIndex(e => e.status !== 'loaded');
      if (pending >= 0) setLayerStatus(pending, 'loaded');
    }
  });

  // ── Event: progressive:quality ──
  model.on('progressive:quality', (snapshot: QualitySnapshot) => {
    inferenceCount++;
    const time = performance.now() - startTime;
    qualitySnapshots.push({
      time,
      confidence: snapshot.confidence,
      layers: snapshot.layersUsed,
      total: snapshot.layersTotal,
    });
    drawQualityGraph();

    logEvent('quality', 'progressive:quality', `Layers ${snapshot.layersUsed}/${snapshot.layersTotal}, confidence: ${snapshot.confidence.toFixed(4)}`);
    qualitySubtitle.textContent = `Inference #${inferenceCount}: ${snapshot.layersUsed}/${snapshot.layersTotal} layers, confidence: ${(snapshot.confidence * 100).toFixed(1)}%`;
  });

  // ── Event: cascade:preview-ready ──
  model.on('cascade:preview-ready', () => {
    progStatus.textContent = 'Running progressive inference...';
    progStatus.className = 'status-value status-preview';
    setBadge(progBadge, 'Progressive', 'preview');
    logEvent('info', 'cascade:preview-ready', 'Model accepting queries with available layers');
  });

  // ── Event: cascade:full-ready ──
  model.on('cascade:full-ready', () => {
    progProgressBar.style.width = '100%';
    progProgressText.textContent = '100%';
    progProgressDetails.textContent = 'Download complete';
    setBadge(progBadge, 'Full Model', 'full');
    for (const entry of layerEntries) {
      if (entry.status !== 'loaded') {
        const idx = layerEntries.indexOf(entry);
        setLayerStatus(idx, 'loaded');
      }
    }
    logEvent('full', 'cascade:full-ready', 'All layers downloaded');
  });

  // ── Event: cascade:transition ──
  model.on('cascade:transition', () => {
    progStatus.textContent = 'Full model ready';
    progStatus.className = 'status-value status-full';
    setBadge(progBadge, 'Full Model', 'full');
    logEvent('transition', 'cascade:transition', 'Switched to full model');
  });

  try {
    await model.load();

    // Run inference — results update progressively as more layers become available
    const task = taskSelect.value;

    // First inference with whatever layers are available
    const runInference = async (updated: boolean): Promise<void> => {
      if (task === 'embeddings') {
        const result = await model.embed(inputText);
        const embedding = result.result as Float32Array;
        progResult.innerHTML = formatEmbeddingResult(embedding, latestLayers, latestTotal, updated);
      } else if (task === 'generation') {
        const result = await model.generate(inputText, { maxTokens: 50 });
        progResult.innerHTML = formatGenerationResult(result.result as string, latestLayers, latestTotal, updated);
      } else {
        const result = await model.classify(inputText);
        const labels = result.result as { label: string; score: number }[];
        progResult.innerHTML = formatClassificationResult(labels, latestLayers, latestTotal, updated);
      }
    };

    // Run initial inference
    await runInference(false);
    if (progTimerInterval) stopTimer(progTimerInterval, progTimer, startTime);
    progTimerInterval = null;
    firstResultReceived = true;

    logEvent('info', 'inference:first-result', `First result at ${formatTime(performance.now() - startTime)}`);

    // Re-run inference as more layers become available
    let rerunScheduled = false;
    const scheduleRerun = (): void => {
      if (rerunScheduled || !firstResultReceived) return;
      rerunScheduled = true;
      setTimeout(async () => {
        rerunScheduled = false;
        try {
          await runInference(true);
          logEvent('info', 'inference:updated', `Re-ran with ${latestLayers}/${latestTotal} layers`);
        } catch {
          // Ignore re-inference errors during download
        }
      }, 500);
    };

    model.on('layer:ready', () => scheduleRerun());
    model.on('cascade:full-ready', () => {
      // Final inference with all layers
      setTimeout(async () => {
        try {
          await runInference(true);
          progStatus.textContent = `Done (all ${latestTotal} layers)`;
          progStatus.className = 'status-value status-done';
          logEvent('info', 'inference:final', `Final result with all ${latestTotal} layers`);
        } catch {
          // ignore
        }
      }, 300);
    });

    // Wait for full download to complete before marking done
    await new Promise<void>((resolve) => {
      if (model.state === 'full-ready' || model.state === 'transitioned') {
        resolve();
        return;
      }
      model.on('cascade:full-ready', () => setTimeout(resolve, 1500));
      model.on('cascade:transition', () => setTimeout(resolve, 1500));
    });

  } catch (err) {
    if (progTimerInterval) {
      clearInterval(progTimerInterval);
      progTimerInterval = null;
    }
    progStatus.textContent = `Error: ${(err as Error).message}`;
    progStatus.className = 'status-value status-error';
    progResult.innerHTML = `<span class="result-error">${escapeHtml((err as Error).message)}</span>`;
    logEvent('error', 'error', (err as Error).message);
  } finally {
    await new Promise(r => setTimeout(r, 1000));
    logEvent('info', 'webgpu:done', 'Progressive panel complete');
  }
}

// ── Standard runner (waits for full download, same model) ───────────
async function runStandard(model: ProgressiveModel, inputText: string): Promise<void> {
  const task = taskSelect.value;
  const startTime = performance.now();

  stdStatus.textContent = 'Waiting for full download...';
  stdStatus.className = 'status-value status-loading';
  setBadge(stdBadge, 'Downloading', 'loading');
  stdTimerInterval = startTimer(stdTimer, startTime);
  waitingMessage.style.display = 'flex';

  logEvent('info', 'standard:start', 'Same model \u2014 waiting for 100% download before inference');

  // Track download progress (shared download with progressive panel)
  model.on('download:progress', (progress: DownloadProgress) => {
    const pct = Math.round(progress.percent * 100);
    stdProgressBar.style.width = `${pct}%`;
    stdProgressText.textContent = `${pct}%`;
  });

  try {
    // Wait for the full model to be ready (all layers downloaded + adapter loaded)
    await new Promise<void>((resolve, reject) => {
      if (model.state === 'full-ready' || model.state === 'transitioned') {
        resolve();
        return;
      }
      model.on('cascade:full-ready', () => resolve());
      model.on('cascade:transition', () => resolve());
      // Safety: reject if progressive panel errors out without ever reaching full-ready
      setTimeout(() => reject(new Error('Timed out waiting for full download')), 120_000);
    });

    stdProgressBar.style.width = '100%';
    stdProgressText.textContent = '100%';
    stdStatus.textContent = 'Running inference...';
    stdStatus.className = 'status-value status-full';
    setBadge(stdBadge, 'Full Model', 'full');
    waitingMessage.style.display = 'none';

    logEvent('info', 'standard:loaded', 'Model fully downloaded, now running inference');

    // Run inference using the same model with all layers
    if (task === 'embeddings') {
      const result = await model.embed(inputText);
      if (stdTimerInterval) stopTimer(stdTimerInterval, stdTimer, startTime);
      stdTimerInterval = null;
      const embedding = result.result as Float32Array;
      const dims = embedding.length;
      const preview = Array.from(embedding.slice(0, 5)).map(v => v.toFixed(4)).join(', ');
      stdResult.innerHTML = `
        <div class="result-content">
          <span class="result-tag result-tag-full">Full Model</span>
          <div class="result-data">
            <div><strong>Dimensions:</strong> ${dims}</div>
            <div><strong>Values:</strong> [${preview}, ...]</div>
          </div>
        </div>
      `;
    } else if (task === 'generation') {
      const result = await model.generate(inputText, { maxTokens: 50 });
      if (stdTimerInterval) stopTimer(stdTimerInterval, stdTimer, startTime);
      stdTimerInterval = null;
      stdResult.innerHTML = `
        <div class="result-content">
          <span class="result-tag result-tag-full">Full Model</span>
          <div class="result-data">
            <div class="wg-generated-text">${escapeHtml(result.result as string)}</div>
          </div>
        </div>
      `;
    } else {
      const result = await model.classify(inputText);
      if (stdTimerInterval) stopTimer(stdTimerInterval, stdTimer, startTime);
      stdTimerInterval = null;
      const labels = result.result as { label: string; score: number }[];
      const rows = labels.slice(0, 5).map(l => `
        <div class="label-row">
          <span class="label-name">${l.label}</span>
          <div class="label-bar-container">
            <div class="label-bar" style="width: ${(l.score * 100).toFixed(1)}%"></div>
          </div>
          <span class="label-score">${(l.score * 100).toFixed(1)}%</span>
        </div>
      `).join('');
      stdResult.innerHTML = `
        <div class="result-content">
          <span class="result-tag result-tag-full">Full Model</span>
          <div class="result-data">${rows}</div>
        </div>
      `;
    }

    stdStatus.textContent = 'Done';
    stdStatus.className = 'status-value status-done';
    logEvent('info', 'standard:result', `Result after ${formatTime(performance.now() - startTime)}`);
  } catch (err) {
    if (stdTimerInterval) {
      clearInterval(stdTimerInterval);
      stdTimerInterval = null;
    }
    waitingMessage.style.display = 'none';
    stdStatus.textContent = `Error: ${(err as Error).message}`;
    stdStatus.className = 'status-value status-error';
    stdResult.innerHTML = `<span class="result-error">${escapeHtml((err as Error).message)}</span>`;
    logEvent('error', 'standard:error', (err as Error).message);
  }
}

// ── Start button ────────────────────────────────────────────────────
startBtn.addEventListener('click', async () => {
  if (running) return;
  running = true;
  startBtn.disabled = true;
  startBtn.textContent = 'Running...';

  resetProgressivePanel();
  resetStandardPanel();
  clearConsole();
  resetQualityGraph();

  runStartTime = performance.now();

  const inputText = textInput.value.trim() || 'This movie was absolutely fantastic and I loved every minute of it';
  const config = getWebGPUConfig();
  const model = new ProgressiveModel(config);
  logEvent('info', 'session:start', `Model: ${config.full.model} | Input: "${inputText.slice(0, 60)}${inputText.length > 60 ? '...' : ''}"`);

  // Run both simultaneously — same model, same download, different inference timing
  await Promise.allSettled([runProgressive(model, inputText), runStandard(model, inputText)]);

  await model.dispose();
  logEvent('info', 'session:complete', `Total time: ${formatTime(performance.now() - runStartTime)}`);

  running = false;
  startBtn.disabled = false;
  startBtn.textContent = 'Generate';
});

// ── WebGPU availability check ───────────────────────────────────────
export function initWebGPUTab(): void {
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
    notice.style.display = 'flex';
    startBtn.disabled = true;
    startBtn.textContent = 'WebGPU Not Available';
  }
  // Initial graph render
  drawQualityGraph();
  // Resize handler
  window.addEventListener('resize', () => drawQualityGraph());
}
