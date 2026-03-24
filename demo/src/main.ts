import { ProgressiveModel } from 'progressive-inference';
import type { DownloadProgress, ProgressiveModelConfig } from 'progressive-inference';
import { initWebGPUTab } from './webgpu-demo.js';

// ── Tab navigation ─────────────────────────────────────────────────
const tabBtns = document.querySelectorAll<HTMLButtonElement>('.tab-btn');
const tabContents = document.querySelectorAll<HTMLDivElement>('.tab-content');

tabBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.tab;
    tabBtns.forEach(b => b.classList.remove('tab-btn-active'));
    tabContents.forEach(c => c.classList.remove('tab-content-active'));
    btn.classList.add('tab-btn-active');
    const panel = document.getElementById(`tab-${target}`);
    if (panel) panel.classList.add('tab-content-active');
  });
});

// Initialize WebGPU tab
initWebGPUTab();

// DOM elements — controls
const taskSelect = document.getElementById('task-select') as HTMLSelectElement;
const throttleSelect = document.getElementById('throttle-select') as HTMLSelectElement;
const textInput = document.getElementById('text-input') as HTMLInputElement;
const startBtn = document.getElementById('start-btn') as HTMLButtonElement;

// Progressive panel elements
const progStatus = document.getElementById('prog-status') as HTMLSpanElement;
const progProgressBar = document.getElementById('prog-progress-bar') as HTMLDivElement;
const progProgressText = document.getElementById('prog-progress-text') as HTMLSpanElement;
const progProgressDetails = document.getElementById('prog-progress-details') as HTMLDivElement;
const progTimer = document.getElementById('prog-timer') as HTMLSpanElement;
const progResult = document.getElementById('prog-result') as HTMLDivElement;
const progBadge = document.getElementById('prog-badge') as HTMLSpanElement;
const progLayerMap = document.getElementById('prog-layer-map') as HTMLDivElement;
const progPanel = document.getElementById('panel-progressive') as HTMLDivElement;

// Standard panel elements
const stdStatus = document.getElementById('std-status') as HTMLSpanElement;
const stdProgressBar = document.getElementById('std-progress-bar') as HTMLDivElement;
const stdProgressText = document.getElementById('std-progress-text') as HTMLSpanElement;
const stdTimer = document.getElementById('std-timer') as HTMLSpanElement;
const stdResult = document.getElementById('std-result') as HTMLDivElement;
const stdBadge = document.getElementById('std-badge') as HTMLSpanElement;

// Console log
const consoleLog = document.getElementById('console-log') as HTMLDivElement;
const consoleClearBtn = document.getElementById('console-clear-btn') as HTMLButtonElement;

let running = false;
let progTimerInterval: ReturnType<typeof setInterval> | null = null;
let stdTimerInterval: ReturnType<typeof setInterval> | null = null;
let runStartTime = 0;

// ── Layer map state ────────────────────────────────────────────
type LayerStatus = 'pending' | 'downloading' | 'loaded';
interface LayerEntry { name: string; status: LayerStatus; el: HTMLDivElement }
let layerEntries: LayerEntry[] = [];

// ── Helpers ────────────────────────────────────────────────────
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

// ── Console log ────────────────────────────────────────────────
type ConsoleEventType = 'progress' | 'layer' | 'preview' | 'full' | 'transition' | 'error' | 'info';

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

// ── Layer map rendering ────────────────────────────────────────
function initLayerMap(layerNames: string[]): void {
  progLayerMap.innerHTML = '';
  layerEntries = layerNames.map((name) => {
    const el = document.createElement('div');
    el.className = 'layer-box layer-box-pending';
    // Shortened label for the box
    const shortLabel = getLayerShortLabel(name);
    el.textContent = shortLabel;
    el.title = name;
    progLayerMap.appendChild(el);
    return { name, status: 'pending', el };
  });
}

function getLayerShortLabel(name: string): string {
  // Extract a short label from layer name
  const blockMatch = name.match(/(?:layer|layers)\.(\d+)/);
  if (blockMatch) return blockMatch[1];
  if (name.includes('embed')) return 'E';
  if (name.includes('lm_head') || name.includes('classifier') || name.includes('pooler')) return 'H';
  if (name.includes('norm') || name.includes('layernorm')) return 'N';
  return name.slice(0, 2).toUpperCase();
}

function setLayerStatus(layerName: string, status: LayerStatus): void {
  const entry = layerEntries.find((e) => e.name === layerName);
  if (!entry) return;
  entry.status = status;
  entry.el.className = `layer-box layer-box-${status}`;
  if (status === 'loaded') {
    entry.el.classList.add('layer-box-loaded-flash');
    // Remove flash class after animation
    setTimeout(() => entry.el.classList.remove('layer-box-loaded-flash'), 500);
  }
}

// ── Badge helpers ──────────────────────────────────────────────
function setBadge(badge: HTMLSpanElement, text: string, type: 'idle' | 'loading' | 'preview' | 'full'): void {
  badge.textContent = text;
  badge.className = `model-badge model-badge-${type}`;
}

function flashBadgeTransition(badge: HTMLSpanElement): void {
  badge.classList.add('model-badge-transition');
  setTimeout(() => badge.classList.remove('model-badge-transition'), 1800);
}

// ── Panel reset ────────────────────────────────────────────────
function resetProgressivePanel(): void {
  progStatus.textContent = 'Idle';
  progStatus.className = 'status-value';
  progProgressBar.style.width = '0%';
  progProgressText.textContent = '0%';
  progProgressDetails.textContent = '';
  progTimer.textContent = '\u2014';
  progTimer.className = 'timer-value';
  progResult.innerHTML = '<span class="result-placeholder">Results will appear here</span>';
  setBadge(progBadge, 'Idle', 'idle');
  progLayerMap.innerHTML = '<span class="layer-map-placeholder">Layers will appear during download</span>';
  layerEntries = [];
  progPanel.classList.remove('panel-transition-flash');
}

function resetStandardPanel(): void {
  stdStatus.textContent = 'Idle';
  stdStatus.className = 'status-value';
  stdProgressBar.style.width = '0%';
  stdProgressText.textContent = '0%';
  stdTimer.textContent = '\u2014';
  stdTimer.className = 'timer-value';
  stdResult.innerHTML = '<span class="result-placeholder">Results will appear here</span>';
  setBadge(stdBadge, 'Idle', 'idle');
}

// ── Timer ──────────────────────────────────────────────────────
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

// ── Result formatting ──────────────────────────────────────────
function formatEmbeddingResult(embedding: Float32Array, source: string, updated?: boolean): string {
  const dims = embedding.length;
  const preview = Array.from(embedding.slice(0, 5))
    .map((v) => v.toFixed(4))
    .join(', ');
  const diffBadge = updated ? '<span class="result-diff-badge">Updated</span>' : '';
  return `
    <div class="result-content${updated ? ' result-updated' : ''}">
      <span class="result-tag result-tag-${source}">${source} model${diffBadge}</span>
      <div class="result-data">
        <div><strong>Dimensions:</strong> ${dims}</div>
        <div><strong>Values:</strong> [${preview}, ...]</div>
      </div>
    </div>
  `;
}

function formatClassificationResult(
  labels: { label: string; score: number }[],
  source: string,
  updated?: boolean,
): string {
  const diffBadge = updated ? '<span class="result-diff-badge">Updated</span>' : '';
  const rows = labels
    .slice(0, 5)
    .map(
      (l) => `<div class="label-row">
      <span class="label-name">${l.label}</span>
      <div class="label-bar-container">
        <div class="label-bar" style="width: ${(l.score * 100).toFixed(1)}%"></div>
      </div>
      <span class="label-score">${(l.score * 100).toFixed(1)}%</span>
    </div>`,
    )
    .join('');
  return `
    <div class="result-content${updated ? ' result-updated' : ''}">
      <span class="result-tag result-tag-${source}">${source} model${diffBadge}</span>
      <div class="result-data">${rows}</div>
    </div>
  `;
}

// ── Config ─────────────────────────────────────────────────────
function getProgressiveConfig(): ProgressiveModelConfig {
  const task = taskSelect.value;
  if (task === 'embeddings') {
    return {
      task: 'feature-extraction',
      preview: { backend: 'transformers', model: 'Xenova/all-MiniLM-L6-v2' },
      full: { backend: 'transformers', model: 'Xenova/bge-base-en-v1.5' },
      cascade: { strategy: 'immediate' },
    };
  }
  return {
    task: 'text-classification',
    preview: {
      backend: 'transformers',
      model: 'Xenova/distilbert-base-uncased-finetuned-sst-2-english',
      task: 'text-classification',
    },
    full: {
      backend: 'transformers',
      model: 'Xenova/bert-base-uncased-finetuned-sst-2-english',
      task: 'text-classification',
    },
    cascade: { strategy: 'immediate' },
  };
}

function getStandardModel(): { model: string; task: string } {
  const task = taskSelect.value;
  if (task === 'embeddings') {
    return { model: 'Xenova/bge-base-en-v1.5', task: 'feature-extraction' };
  }
  return {
    model: 'Xenova/bert-base-uncased-finetuned-sst-2-english',
    task: 'text-classification',
  };
}

// ── Progressive runner ─────────────────────────────────────────
async function runProgressive(inputText: string): Promise<void> {
  const config = getProgressiveConfig();
  const model = new ProgressiveModel(config);
  const startTime = performance.now();
  let firstResultReceived = false;
  let downloadStartTime: number | null = null;
  let layerMapInitialized = false;

  progStatus.textContent = 'Loading preview model...';
  progStatus.className = 'status-value status-loading';
  setBadge(progBadge, 'Loading', 'loading');
  progTimerInterval = startTimer(progTimer, startTime);

  logEvent('info', 'progressive:start', `Task: ${config.task}, Preview: ${config.preview.model}`);

  // ── Event: cascade:preview-ready ──
  model.on('cascade:preview-ready', () => {
    progStatus.textContent = 'Preview ready \u2014 running inference...';
    progStatus.className = 'status-value status-preview';
    setBadge(progBadge, 'Preview Model', 'preview');
    logEvent('preview', 'cascade:preview-ready', 'Preview model loaded, serving requests');
  });

  // ── Event: download:progress ──
  model.on('download:progress', (progress: DownloadProgress) => {
    if (!downloadStartTime) downloadStartTime = performance.now();

    const pct = Math.round(progress.percent * 100);
    progProgressBar.style.width = `${pct}%`;
    progProgressText.textContent = `${pct}% (${progress.layersReady}/${progress.layersTotal} layers)`;

    // Detailed progress info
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

    // Initialize layer map on first progress event
    if (!layerMapInitialized && progress.layersTotal > 0) {
      // Build layer names from progress data
      const count = progress.layersTotal;
      const names: string[] = [];
      for (let i = 0; i < count; i++) {
        names.push(`layer.${i}`);
      }
      initLayerMap(names);
      layerMapInitialized = true;
    }

    // Mark downloading layers — layers between layersReady and total are downloading
    if (layerMapInitialized) {
      for (let i = 0; i < layerEntries.length; i++) {
        if (layerEntries[i].status === 'loaded') continue;
        if (i < progress.layersReady) {
          setLayerStatus(layerEntries[i].name, 'loaded');
        } else if (i <= progress.layersReady + 1 && progress.percent < 1) {
          if (layerEntries[i].status !== 'downloading') {
            setLayerStatus(layerEntries[i].name, 'downloading');
          }
        }
      }
    }

    // Throttle console logging for progress (every 10%)
    if (pct % 10 === 0 || pct === 100) {
      logEvent('progress', 'download:progress', `${pct}% \u2014 ${loaded}/${total} \u2014 ${progress.layersReady}/${progress.layersTotal} layers`);
    }
  });

  // ── Event: layer:ready ──
  model.on('layer:ready', (data: { layer: string; tensors: Map<string, ArrayBuffer> }) => {
    logEvent('layer', 'layer:ready', `${data.layer} (${data.tensors.size} tensors)`);

    // Update layer map — find the matching layer or the next pending one
    const entry = layerEntries.find((e) => e.name === data.layer);
    if (entry) {
      setLayerStatus(data.layer, 'loaded');
    } else {
      // If layer names don't match our generated names, find next pending
      const pending = layerEntries.find((e) => e.status !== 'loaded');
      if (pending) setLayerStatus(pending.name, 'loaded');
    }
  });

  // ── Event: cascade:full-ready ──
  model.on('cascade:full-ready', () => {
    progProgressBar.style.width = '100%';
    progProgressText.textContent = '100%';
    progProgressDetails.textContent = 'Download complete';
    progStatus.textContent = 'Full model ready';
    progStatus.className = 'status-value status-full';
    setBadge(progBadge, 'Full Model', 'full');

    // Mark all layers as loaded
    for (const entry of layerEntries) {
      if (entry.status !== 'loaded') setLayerStatus(entry.name, 'loaded');
    }

    logEvent('full', 'cascade:full-ready', 'Full model loaded and ready');
  });

  // ── Event: cascade:transition ──
  model.on('cascade:transition', () => {
    setBadge(progBadge, 'Full Model', 'full');
    flashBadgeTransition(progBadge);
    progPanel.classList.add('panel-transition-flash');
    setTimeout(() => progPanel.classList.remove('panel-transition-flash'), 800);

    logEvent('transition', 'cascade:transition', 'Switched from preview to full model');

    // Re-inference with full model if first result already shown
    if (firstResultReceived) {
      logEvent('info', 're-inference', 'Re-running with full model...');
      const task = taskSelect.value;
      if (task === 'embeddings') {
        model.embed(inputText).then((result) => {
          progResult.innerHTML = formatEmbeddingResult(result.result as Float32Array, result.modelSource, true);
          logEvent('info', 're-inference:done', 'Updated result with full model output');
        }).catch(() => { /* ignore re-inference errors */ });
      } else {
        model.classify(inputText).then((result) => {
          progResult.innerHTML = formatClassificationResult(
            result.result as { label: string; score: number }[],
            result.modelSource,
            true,
          );
          logEvent('info', 're-inference:done', 'Updated result with full model output');
        }).catch(() => { /* ignore re-inference errors */ });
      }
    }
  });

  try {
    await model.load();

    const task = taskSelect.value;
    if (task === 'embeddings') {
      const result = await model.embed(inputText);
      if (progTimerInterval) stopTimer(progTimerInterval, progTimer, startTime);
      progTimerInterval = null;
      firstResultReceived = true;
      progResult.innerHTML = formatEmbeddingResult(result.result as Float32Array, result.modelSource);
      logEvent('info', 'inference:result', `Embedding from ${result.modelSource} model (${(result.result as Float32Array).length}d)`);
    } else {
      const result = await model.classify(inputText);
      if (progTimerInterval) stopTimer(progTimerInterval, progTimer, startTime);
      progTimerInterval = null;
      firstResultReceived = true;
      progResult.innerHTML = formatClassificationResult(
        result.result as { label: string; score: number }[],
        result.modelSource,
      );
      const topLabel = (result.result as { label: string; score: number }[])[0];
      logEvent('info', 'inference:result', `${topLabel.label} (${(topLabel.score * 100).toFixed(1)}%) from ${result.modelSource} model`);
    }

    progStatus.textContent = `Done (${model.state})`;
    progStatus.className = 'status-value status-done';
  } catch (err) {
    if (progTimerInterval) {
      clearInterval(progTimerInterval);
      progTimerInterval = null;
    }
    progStatus.textContent = `Error: ${(err as Error).message}`;
    progStatus.className = 'status-value status-error';
    progResult.innerHTML = `<span class="result-error">${(err as Error).message}</span>`;
    logEvent('error', 'error', (err as Error).message);
  } finally {
    // Give re-inference a chance to complete before disposing
    await new Promise((r) => setTimeout(r, 2000));
    await model.dispose();
    logEvent('info', 'progressive:done', 'Model disposed');
  }
}

// ── Standard runner ────────────────────────────────────────────
async function runStandard(inputText: string): Promise<void> {
  const { model: modelId, task } = getStandardModel();
  const startTime = performance.now();

  stdStatus.textContent = 'Loading model...';
  stdStatus.className = 'status-value status-loading';
  setBadge(stdBadge, 'Loading', 'loading');
  stdTimerInterval = startTimer(stdTimer, startTime);

  logEvent('info', 'standard:start', `Task: ${task}, Model: ${modelId}`);

  try {
    const transformers = await import('@huggingface/transformers');
    const pipeline = transformers.pipeline;

    stdStatus.textContent = 'Downloading & initializing...';
    const pipe = (await pipeline(task, modelId, {
      progress_callback: (progress: { progress?: number; status?: string }) => {
        if (typeof progress.progress === 'number') {
          const pct = Math.round(progress.progress);
          stdProgressBar.style.width = `${pct}%`;
          stdProgressText.textContent = `${pct}%`;
        }
      },
    })) as (input: string, options?: Record<string, unknown>) => Promise<unknown>;

    stdProgressBar.style.width = '100%';
    stdProgressText.textContent = '100%';
    stdStatus.textContent = 'Model loaded \u2014 running inference...';
    stdStatus.className = 'status-value status-full';
    setBadge(stdBadge, 'Full Model', 'full');

    logEvent('info', 'standard:loaded', 'Model downloaded and initialized');

    if (task === 'feature-extraction') {
      const output = await pipe(inputText, { pooling: 'mean', normalize: true });
      if (stdTimerInterval) stopTimer(stdTimerInterval, stdTimer, startTime);
      stdTimerInterval = null;
      const embedding = new Float32Array((output as { data: ArrayLike<number> }).data);
      stdResult.innerHTML = formatEmbeddingResult(embedding, 'full');
      logEvent('info', 'standard:result', `Embedding (${embedding.length}d)`);
    } else {
      const output = (await pipe(inputText)) as { label: string; score: number }[];
      if (stdTimerInterval) stopTimer(stdTimerInterval, stdTimer, startTime);
      stdTimerInterval = null;
      stdResult.innerHTML = formatClassificationResult(output, 'full');
      logEvent('info', 'standard:result', `${output[0].label} (${(output[0].score * 100).toFixed(1)}%)`);
    }

    stdStatus.textContent = 'Done';
    stdStatus.className = 'status-value status-done';
  } catch (err) {
    if (stdTimerInterval) {
      clearInterval(stdTimerInterval);
      stdTimerInterval = null;
    }
    stdStatus.textContent = `Error: ${(err as Error).message}`;
    stdStatus.className = 'status-value status-error';
    stdResult.innerHTML = `<span class="result-error">${(err as Error).message}</span>`;
    logEvent('error', 'standard:error', (err as Error).message);
  }
}

// ── Start button ───────────────────────────────────────────────
startBtn.addEventListener('click', async () => {
  if (running) return;
  running = true;
  startBtn.disabled = true;
  startBtn.textContent = 'Running...';

  resetProgressivePanel();
  resetStandardPanel();
  clearConsole();

  runStartTime = performance.now();

  const inputText = textInput.value.trim() || 'The quick brown fox jumps over the lazy dog';

  // Show throttle notice if a simulated profile is selected
  const throttle = throttleSelect.value;
  if (throttle !== 'none') {
    const notice = document.querySelector('.throttle-notice') as HTMLSpanElement;
    notice.textContent = `Note: "${throttleSelect.selectedOptions[0].text}" selected \u2014 for accurate results, use browser DevTools > Network > Throttling`;
    notice.style.display = 'inline';
  }

  logEvent('info', 'session:start', `Input: "${inputText.slice(0, 60)}${inputText.length > 60 ? '...' : ''}"`);

  // Run both simultaneously
  await Promise.allSettled([runProgressive(inputText), runStandard(inputText)]);

  logEvent('info', 'session:complete', `Total time: ${formatTime(performance.now() - runStartTime)}`);

  running = false;
  startBtn.disabled = false;
  startBtn.textContent = 'Start';
});
