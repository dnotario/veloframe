import './style.css';
import {
  UpscalerEngine,
  INTERP_MODES,
  VIEW_LAYOUTS,
  OVERLAY_MODES,
} from './engine/UpscalerEngine.js';
import { RifeOnnxEngine } from './engine/RifeOnnxEngine.js';
import { SyntheticSceneSource } from './sources/syntheticScenes.js';
import { VideoExporter } from './export/videoExporter.js';
import { TelemetrySparkline } from './ui/telemetryChart.js';

const MODE_LABELS = {
  [INTERP_MODES.original]: 'Original',
  [INTERP_MODES.blend]: 'Linear Blend',
  [INTERP_MODES.dense]: 'Dense Flow',
  [INTERP_MODES.uiAware]: 'VeloFlow GPU (MEMC)',
  [INTERP_MODES.rife]: 'RIFE Neural',
};

const SPEED_STEPS = [0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4];

function formatSpeed(speed) {
  return `${Number(speed.toFixed(2))}×`;
}

function formatFps(fps) {
  if (!Number.isFinite(fps) || fps <= 0) return '0';
  return fps < 10 ? fps.toFixed(1) : String(Math.round(fps));
}

function formatTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s < 10 ? '0' : ''}${s}`;
}

class VeloFrameApp {
  constructor() {
    this.canvas = document.getElementById('gl-canvas');
    this.viewportWrap = document.getElementById('viewport-wrap');
    this.videoEl = document.getElementById('hidden-video');

    this._cacheDom();
    try {
      this.engine = new UpscalerEngine(this.canvas);
    } catch (err) {
      console.error('VeloFrame init error:', err);
      this._showNotice(err.message || 'WebGL2 initialization failed.', true);
      throw err;
    }

    this.synth = new SyntheticSceneSource(1280, 720);
    this.rife = new RifeOnnxEngine();
    this.exporter = new VideoExporter(this.engine);
    this.sparkline = new TelemetrySparkline(document.getElementById('telemetry-sparkline'));

    // Playback & timing state
    this.sourceKind = 'carplay-nav'; // 'carplay-nav' | 'android-auto' | 'ui-stress' | 'file' | 'screen' | 'camera'
    this.isPlaying = !new URLSearchParams(window.location.search).has('paused');
    this.playbackSpeed = 1.0;
    this.rateMode = '3x'; // '2x' | '3x' | '4x' | '60fps' | '120fps'
    this.simulatedSourceFps = 20;

    this.simTimeSec = 0;
    this.lastSynthFrameIdx = -1;
    this.currentAlpha = 0;
    this.manualAlpha = 0;

    // Synchronized multi-phase RIFE frame cache (prevents stale-frame teleporting)
    this.rifePhaseCache = { pairId: -1, frames: new Map() };
    this._rifeJobSeq = 0;
    this._rifeCurrentPairDone = true;
    this._rifeLoading = false;

    // Video / live media tracking
    this.loadedVideoUrl = null;
    this.activeMediaStream = null;
    this.lastVideoArrivalMs = performance.now();
    this.measuredSourceDeltaMs = 1000 / 24;
    this.lastVideoMediaTime = -1;
    this._rvfcHandle = null;

    // FPS & telemetry smoothing (true sliding-window actual FPS meters)
    this.lastRafMs = performance.now();
    this.emaFrameMs = 16.6;
    this.emaSourceFps = 20;
    this._renderFpsTimes = [];
    this._uniqueFpsTimes = [];
    this._srcFpsTimes = [];
    this._lastUniqueKey = '';
    this.actualRenderFps = 0;
    this.actualRenderMs = 0;
    this.actualUniqueFps = 0;
    this.actualSrcFps = 0;
    this.lastUiUpdateMs = 0;
    this.sceneCutFlashUntilMs = 0;
    this.lastKnownCutCount = 0;

    this._bindEvents();
    this._initHardwareFooter();
    this._updateSplitHandlePosition();
    this._updateBadges();

    // Seed initial frame pair cleanly
    this._seedSyntheticPair();
    requestAnimationFrame((t) => this._loop(t));
  }

  _cacheDom() {
    this.dom = {
      sourceBtns: Array.from(document.querySelectorAll('.source-strip .seg-btn')),
      fileInput: document.getElementById('video-file-input'),
      dropOverlay: document.getElementById('drop-overlay'),
      stageNotice: document.getElementById('stage-notice'),
      splitHandle: document.getElementById('split-handle'),
      badgeLeft: document.getElementById('badge-left'),
      badgeRight: document.getElementById('badge-right'),
      badgeLeftMode: document.getElementById('badge-left-mode'),
      badgeLeftFps: document.getElementById('badge-left-fps'),
      badgeRightMode: document.getElementById('badge-right-mode'),
      badgeRightFps: document.getElementById('badge-right-fps'),
      fpsOverlay: document.getElementById('fps-overlay'),
      fpsOverlayDot: document.getElementById('fps-overlay-dot'),
      fpsOverlayVal: document.getElementById('fps-overlay-val'),
      fpsOverlayMs: document.getElementById('fps-overlay-ms'),
      sceneCutToast: document.getElementById('scene-cut-toast'),

      btnPlayPause: document.getElementById('btn-play-pause'),
      iconPlay: document.getElementById('icon-play'),
      iconPause: document.getElementById('icon-pause'),
      btnStepFrame: document.getElementById('btn-step-frame'),
      btnStepSub: document.getElementById('btn-step-sub'),
      speedBtns: Array.from(document.querySelectorAll('[data-speed]')),
      videoScrubberWrap: document.getElementById('video-scrubber-wrap'),
      videoScrubber: document.getElementById('video-scrubber'),
      videoTimeCurr: document.getElementById('video-time-curr'),
      videoTimeDur: document.getElementById('video-time-dur'),
      synthStatusWrap: document.getElementById('synth-status-wrap'),
      phaseFill: document.getElementById('phase-fill'),
      phaseReadout: document.getElementById('phase-readout'),

      // Telemetry
      telSrcFps: document.getElementById('tel-src-fps'),
      telOutFps: document.getElementById('tel-out-fps'),
      telMult: document.getElementById('tel-mult'),
      telFlowMs: document.getElementById('tel-flow-ms'),
      telSynthMs: document.getElementById('tel-synth-ms'),
      telHudPct: document.getElementById('tel-hud-pct'),
      telMotionPx: document.getElementById('tel-motion-px'),
      telCuts: document.getElementById('tel-cuts'),
      telCutStatus: document.getElementById('tel-cut-status'),

      // Inspector controls
      inspectorRail: document.getElementById('inspector-rail'),
      btnToggleInspector: document.getElementById('btn-toggle-inspector'),
      cadenceSummary: document.getElementById('cadence-summary'),
      rateBtns: Array.from(document.querySelectorAll('[data-rate]')),
      simFpsControl: document.getElementById('sim-fps-control'),
      sliderSimFps: document.getElementById('slider-sim-fps'),
      valSimFps: document.getElementById('val-sim-fps'),
      btnSimFpsDown: document.getElementById('btn-sim-fps-down'),
      btnSimFpsUp: document.getElementById('btn-sim-fps-up'),
      simFpsHintBtns: Array.from(document.querySelectorAll('[data-sim-fps]')),

      selectRightMode: document.getElementById('select-right-mode'),
      selectLeftMode: document.getElementById('select-left-mode'),
      sliderHudLock: document.getElementById('slider-hud-lock'),
      valHudLock: document.getElementById('val-hud-lock'),
      sliderSharpness: document.getElementById('slider-sharpness'),
      valSharpness: document.getElementById('val-sharpness'),
      sliderScenecut: document.getElementById('slider-scenecut'),
      valScenecut: document.getElementById('val-scenecut'),
      radiusBtns: Array.from(document.querySelectorAll('[data-radius]')),

      layoutBtns: Array.from(document.querySelectorAll('[data-layout]')),
      overlayBtns: Array.from(document.querySelectorAll('[data-overlay]')),
      toggleLoupe: document.getElementById('toggle-loupe'),

      // Export
      selectExportFps: document.getElementById('select-export-fps'),
      selectExportBitrate: document.getElementById('select-export-bitrate'),
      toggleExportSplit: document.getElementById('toggle-export-split'),
      btnRecordTop: document.getElementById('btn-record-top'),
      recordTopLabel: document.getElementById('record-top-label'),
      btnRecordPanel: document.getElementById('btn-record-panel'),
      recordPanelLabel: document.getElementById('record-panel-label'),
      btnSnapshotTop: document.getElementById('btn-snapshot-top'),
      btnExportFile: document.getElementById('btn-export-file'),
      exportProgressWrap: document.getElementById('export-progress-wrap'),
      exportProgressLabel: document.getElementById('export-progress-label'),
      exportProgressBar: document.getElementById('export-progress-bar'),
      btnCancelExport: document.getElementById('btn-cancel-export'),

      hwPrecision: document.getElementById('hw-precision'),
      hwGpu: document.getElementById('hw-gpu'),

      // Fullscreen / Theater controls
      appShell: document.getElementById('app'),
      btnFullscreenTop: document.getElementById('btn-fullscreen-top'),
      btnFullscreenFab: document.getElementById('btn-fullscreen-fab'),
      fsDock: document.getElementById('fs-dock'),
      btnFsPlay: document.getElementById('btn-fs-play'),
      btnFsSpeedDown: document.getElementById('btn-fs-speed-down'),
      btnFsSpeedVal: document.getElementById('btn-fs-speed-val'),
      btnFsSpeedUp: document.getElementById('btn-fs-speed-up'),
      fsSourceBtns: Array.from(document.querySelectorAll('[data-fs-source]')),
      btnFsFill: document.getElementById('btn-fs-fill'),
      btnFsSplit: document.getElementById('btn-fs-split'),
      btnFsVectors: document.getElementById('btn-fs-vectors'),
      btnFsHud: document.getElementById('btn-fs-hud'),
      fsFpsReadout: document.getElementById('fs-fps-readout'),
      btnFsExit: document.getElementById('btn-fs-exit'),

      // RIFE ONNX WebGPU loader controls
      btnLoadBuiltinRife: document.getElementById('btn-load-builtin-rife'),
      btnLoadRife: document.getElementById('btn-load-rife'),
      btnBenchRife: document.getElementById('btn-bench-rife'),
      rifeFileInput: document.getElementById('rife-file-input'),
      rifeProviderBadge: document.getElementById('rife-provider-badge'),
      rifeStatus: document.getElementById('rife-status'),
      valRifeMs: document.getElementById('val-rife-ms'),
      rifeHeightBtns: Array.from(document.querySelectorAll('[data-rife-height]')),
    };
  }

  _initHardwareFooter() {
    const t = this.engine.telemetry;
    this.dom.hwPrecision.textContent = t.useFloatFlow ? 'WebGL2 · RGBA16F' : 'WebGL2 · RGBA8';
    this.dom.hwGpu.textContent = t.gpuRenderer;
  }

  _showNotice(msg, sticky = false) {
    const el = this.dom.stageNotice;
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(this._noticeTimer);
    if (!sticky) {
      this._noticeTimer = setTimeout(() => {
        el.hidden = true;
      }, 3600);
    }
  }

  _getPaintedCanvasRect() {
    const wrapRect = this.viewportWrap.getBoundingClientRect();
    const cw = this.canvas.width || 1280;
    const ch = this.canvas.height || 720;
    const isCover = this.canvas.classList.contains('fill-mode');
    const scale = isCover
      ? Math.max(wrapRect.width / cw, wrapRect.height / ch)
      : Math.min(wrapRect.width / cw, wrapRect.height / ch);
    const paintW = cw * scale;
    const paintH = ch * scale;
    const offX = (wrapRect.width - paintW) * 0.5;
    const offY = (wrapRect.height - paintH) * 0.5;
    return {
      left: wrapRect.left + offX,
      top: wrapRect.top + offY,
      offX,
      offY,
      width: paintW,
      height: paintH,
    };
  }

  _updateSplitHandlePosition() {
    const layout = this.engine.params.viewLayout;
    const showSplit = layout === VIEW_LAYOUTS.split;
    this.dom.splitHandle.style.display = showSplit ? 'flex' : 'none';
    this.dom.badgeLeft.style.display = layout === VIEW_LAYOUTS.full ? 'none' : 'inline-flex';

    if (showSplit) {
      const rect = this._getPaintedCanvasRect();
      const xPx = rect.offX + this.engine.params.splitPos * rect.width;
      this.dom.splitHandle.style.left = `${xPx}px`;
      this.dom.splitHandle.setAttribute('aria-valuenow', String(Math.round(this.engine.params.splitPos * 100)));
    }
  }

  _bindEvents() {
    // Source selector strip
    this.dom.sourceBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const src = btn.dataset.source;
        if (src === 'file') {
          this.dom.fileInput.click();
        } else if (src === 'screen') {
          this._startScreenCapture();
        } else if (src === 'camera') {
          this._startCameraCapture();
        } else {
          this._activateSyntheticSource(src);
        }
      });
    });

    this.dom.fileInput.addEventListener('change', (e) => {
      const file = e.target.files?.[0];
      if (file) this._loadVideoFile(file);
      e.target.value = '';
    });

    // Drag-and-drop video upload onto viewport
    let dragCounter = 0;
    this.viewportWrap.addEventListener('dragenter', (e) => {
      e.preventDefault();
      dragCounter++;
      this.dom.dropOverlay.hidden = false;
    });
    this.viewportWrap.addEventListener('dragover', (e) => e.preventDefault());
    this.viewportWrap.addEventListener('dragleave', () => {
      dragCounter = Math.max(0, dragCounter - 1);
      if (dragCounter === 0) this.dom.dropOverlay.hidden = true;
    });
    this.viewportWrap.addEventListener('drop', (e) => {
      e.preventDefault();
      dragCounter = 0;
      this.dom.dropOverlay.hidden = true;
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      if (file.name.toLowerCase().endsWith('.onnx')) {
        this._handleLoadRifeFile(file);
      } else if (file.type.startsWith('video/')) {
        this._loadVideoFile(file);
      } else {
        this._showNotice('Drop a video file (MP4/WebM/MOV) or a RIFE .onnx model.');
      }
    });

    // Split-screen handle drag + double-click reset + keyboard arrows
    let draggingSplit = false;
    const setSplitFromClientX = (clientX) => {
      const rect = this._getPaintedCanvasRect();
      const norm = Math.max(0.02, Math.min(0.98, (clientX - rect.left) / Math.max(1, rect.width)));
      this.engine.params.splitPos = norm;
      this._updateSplitHandlePosition();
    };

    this.dom.splitHandle.addEventListener('pointerdown', (e) => {
      draggingSplit = true;
      this.dom.splitHandle.classList.add('dragging');
      this.dom.splitHandle.setPointerCapture(e.pointerId);
      setSplitFromClientX(e.clientX);
    });
    this.dom.splitHandle.addEventListener('pointermove', (e) => {
      if (!draggingSplit) return;
      setSplitFromClientX(e.clientX);
    });
    this.dom.splitHandle.addEventListener('pointerup', () => {
      draggingSplit = false;
      this.dom.splitHandle.classList.remove('dragging');
    });
    this.dom.splitHandle.addEventListener('dblclick', () => {
      this.engine.params.splitPos = 0.5;
      this._updateSplitHandlePosition();
    });
    this.dom.splitHandle.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft') {
        this.engine.params.splitPos = Math.max(0.02, this.engine.params.splitPos - 0.02);
        this._updateSplitHandlePosition();
      } else if (e.key === 'ArrowRight') {
        this.engine.params.splitPos = Math.min(0.98, this.engine.params.splitPos + 0.02);
        this._updateSplitHandlePosition();
      }
    });

    // Loupe cursor tracking over viewport
    this.viewportWrap.addEventListener('pointermove', (e) => {
      if (!this.engine.params.loupeEnabled) return;
      const rect = this._getPaintedCanvasRect();
      const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
      this.engine.params.loupePos = [nx, ny];
    });

    // Transport controls
    this.dom.btnPlayPause.addEventListener('click', () => this._togglePlay());
    this.dom.btnStepFrame.addEventListener('click', () => this._stepSourceFrame());
    this.dom.btnStepSub.addEventListener('click', () => this._stepSubFrame());

    this.dom.speedBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this._setPlaybackSpeed(parseFloat(btn.dataset.speed));
      });
    });

    // Video timeline scrubbing
    this.dom.videoScrubber.addEventListener('input', () => {
      if (this.sourceKind !== 'file' || !this.videoEl.duration) return;
      const t = (parseFloat(this.dom.videoScrubber.value) / 1000) * this.videoEl.duration;
      this.videoEl.currentTime = t;
      this.engine.resetTemporalState();
    });

    // Rate target buttons
    this.dom.rateBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.rateMode = btn.dataset.rate;
        this.dom.rateBtns.forEach((b) => b.classList.toggle('active', b === btn));
        this._resetFpsMeters();
        this._updateBadges();
        if (this._isRifeActive()) this._scheduleRifeForCurrentPair(true);
      });
    });

    // Simulated source FPS slider, +/- fine steppers, and quick-pick preset chips
    this.dom.sliderSimFps.addEventListener('input', () => {
      this._setSimulatedSourceFps(parseInt(this.dom.sliderSimFps.value, 10));
    });
    this.dom.btnSimFpsDown?.addEventListener('click', () => {
      this._setSimulatedSourceFps(this.simulatedSourceFps - 1);
    });
    this.dom.btnSimFpsUp?.addEventListener('click', () => {
      this._setSimulatedSourceFps(this.simulatedSourceFps + 1);
    });
    this.dom.simFpsHintBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this._setSimulatedSourceFps(parseInt(btn.dataset.simFps, 10));
      });
    });

    const getBuiltinVeloModel = () => {
      const preset = this._builtinVeloPreset || 'balanced';
      if (preset === 'ultra') {
        return ['./models/veloflow_v2_b3_320x192_fp16.onnx', 'veloflow_v2_b3_320x192_fp16.onnx'];
      }
      return ['./models/veloflow_v2_b3_448x256_fp16.onnx', 'veloflow_v2_b3_448x256_fp16.onnx'];
    };

    // Algorithm selectors & tuning sliders
    this.dom.selectRightMode.addEventListener('change', () => {
      this.engine.params.rightMode = INTERP_MODES[this.dom.selectRightMode.value];
      if (this.engine.params.rightMode === INTERP_MODES.rife) {
        if (!this.rife.isReady && !this._rifeLoading) {
          const [url, fname] = getBuiltinVeloModel();
          this._handleLoadRifeSource(url, fname);
        } else if (this.rife.isReady) {
          this._scheduleRifeForCurrentPair(true);
        }
      }
      this._updateBadges();
    });
    this.dom.selectLeftMode.addEventListener('change', () => {
      this.engine.params.leftMode = INTERP_MODES[this.dom.selectLeftMode.value];
      if (this.engine.params.leftMode === INTERP_MODES.rife) {
        if (!this.rife.isReady && !this._rifeLoading) {
          const [url, fname] = getBuiltinVeloModel();
          this._handleLoadRifeSource(url, fname);
        } else if (this.rife.isReady) {
          this._scheduleRifeForCurrentPair(true);
        }
      }
      this._updateBadges();
    });

    // RIFE / VeloFlow Neural ONNX WebGPU Loader
    this.dom.btnLoadBuiltinRife?.addEventListener('click', () => {
      const [url, fname] = getBuiltinVeloModel();
      this._handleLoadRifeSource(url, fname);
    });
    this.dom.btnLoadRife?.addEventListener('click', () => this.dom.rifeFileInput?.click());
    this.dom.btnBenchRife?.addEventListener('click', async () => {
      if (this._rifeLoading) return;
      if (!this.rife.isReady) {
        const [url, fname] = getBuiltinVeloModel();
        await this._handleLoadRifeSource(url, fname);
        if (!this.rife.isReady) return;
      }
      const status = this.dom.rifeStatus;
      const badge = this.dom.rifeProviderBadge;
      if (status) status.textContent = 'Benchmarking 4 WebGPU modes (NHWC/NCHW × GraphCap)…';
      try {
        const out = await this.rife.benchmarkWebGpuModes();
        const summary = out.results
          .map((r) => `${r.short}: ${r.ms !== null ? `${r.ms.toFixed(1)}ms` : r.err}`)
          .join(' · ');
        if (badge) {
          badge.textContent = `${out.provider} · ${out.dtype}`;
          badge.className = 'rife-badge mono ready';
        }
        if (status) {
          status.textContent = out.winner
            ? `Auto-tuned → ${out.winner.short} (${out.winner.ms.toFixed(1)}ms) | ${summary}`
            : `Bench: ${summary}`;
        }
        this.rife.resetSnapshots();
        if (this._isSynthetic()) {
          this._seedSyntheticPair();
        } else if (this.videoEl.readyState >= 2) {
          this.rife.pushSourceSnapshot(this.videoEl);
          this.rife.pushSourceSnapshot(this.videoEl);
          this._scheduleRifeForCurrentPair(true);
        }
      } catch (err) {
        if (status) status.textContent = `Bench failed: ${err.message}`;
      }
    });
    this.dom.rifeFileInput?.addEventListener('change', (e) => {
      const file = e.target.files?.[0];
      if (file) {
        this._isCustomRifeModel = true;
        this._handleLoadRifeSource(file, file.name);
      }
      e.target.value = '';
    });
    this.dom.rifeHeightBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const h = parseInt(btn.dataset.rifeHeight, 10);
        const preset = btn.dataset.veloPreset || '';
        this.rife.setMaxHeight(h);
        this.dom.rifeHeightBtns.forEach((b) => b.classList.toggle('active', b === btn));
        if (preset) {
          this._builtinVeloPreset = preset;
          if (this.rife.isReady && !this._isCustomRifeModel) {
            const [url, fname] = getBuiltinVeloModel();
            if (this.rife.modelName !== fname) {
              this._handleLoadRifeSource(url, fname);
              return;
            }
          }
        }
        if (this.rife.isReady) this._scheduleRifeForCurrentPair(true);
      });
    });

    this.dom.sliderHudLock.addEventListener('input', () => {
      const pct = parseInt(this.dom.sliderHudLock.value, 10);
      this.engine.params.staticLockStrength = pct / 100;
      this.dom.valHudLock.textContent = `${pct}%`;
    });

    this.dom.sliderSharpness.addEventListener('input', () => {
      const pct = parseInt(this.dom.sliderSharpness.value, 10);
      this.engine.params.sharpness = pct / 100;
      this.dom.valSharpness.textContent = `${pct}%`;
    });

    this.dom.sliderScenecut.addEventListener('input', () => {
      const val = parseFloat(this.dom.sliderScenecut.value);
      this.engine.params.sceneCutThreshold = val;
      this.dom.valScenecut.textContent = val.toFixed(3);
    });

    this.dom.radiusBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.engine.params.searchRadius = parseInt(btn.dataset.radius, 10);
        this.engine._splatPairId = -1;
        this.dom.radiusBtns.forEach((b) => b.classList.toggle('active', b === btn));
        if (!this.isPlaying && this._isSynthetic()) {
          this._seedSyntheticPair();
        }
      });
    });

    // View layout & diagnostic overlays
    this.dom.layoutBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.engine.params.viewLayout = VIEW_LAYOUTS[btn.dataset.layout];
        this.dom.layoutBtns.forEach((b) => b.classList.toggle('active', b === btn));
        this._updateSplitHandlePosition();
      });
    });

    this.dom.overlayBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        this.engine.params.overlayMode = OVERLAY_MODES[btn.dataset.overlay];
        this.dom.overlayBtns.forEach((b) => b.classList.toggle('active', b === btn));
      });
    });

    this.dom.toggleLoupe.addEventListener('change', () => {
      this.engine.params.loupeEnabled = this.dom.toggleLoupe.checked;
      this.dom.splitHandle.classList.toggle('loupe-dim', this.dom.toggleLoupe.checked);
    });

    // Export actions
    const toggleRecord = () => this._toggleRecording();
    this.dom.btnRecordTop.addEventListener('click', toggleRecord);
    this.dom.btnRecordPanel.addEventListener('click', toggleRecord);
    this.dom.btnSnapshotTop.addEventListener('click', () => this.exporter.downloadSnapshot());
    this.dom.btnExportFile.addEventListener('click', () => this._startBatchFileExport());
    this.dom.btnCancelExport.addEventListener('click', () => this.exporter.cancelBatchExport());

    // Mobile inspector toggle
    this.dom.btnToggleInspector.addEventListener('click', () => {
      this.dom.inspectorRail.classList.toggle('collapsed-mobile');
      setTimeout(() => this._updateSplitHandlePosition(), 30);
    });

    // Fullscreen / Theater visualization controls
    this.isTheater = false;
    this.fsFillMode = true;
    this.fsHudHidden = false;
    this.dom.btnFullscreenTop?.addEventListener('click', () => this._setFullscreen(true));
    this.dom.btnFullscreenFab?.addEventListener('click', () => this._setFullscreen(true));
    this.dom.btnFsExit?.addEventListener('click', () => this._setFullscreen(false));
    this.dom.btnFsPlay?.addEventListener('click', () => this._togglePlay());
    this.dom.btnFsSpeedDown?.addEventListener('click', () => this._stepPlaybackSpeed(-1));
    this.dom.btnFsSpeedVal?.addEventListener('click', () => this._setPlaybackSpeed(1));
    this.dom.btnFsSpeedUp?.addEventListener('click', () => this._stepPlaybackSpeed(1));
    this.canvas.addEventListener('dblclick', () => this._setFullscreen(!this.isTheater));
    this.dom.fsSourceBtns.forEach((btn) => {
      btn.addEventListener('click', () => this._activateSyntheticSource(btn.dataset.fsSource));
    });
    this.dom.btnFsFill?.addEventListener('click', () => {
      this.fsFillMode = !this.fsFillMode;
      this._applyVideoFillMode();
      this._syncFullscreenDock();
    });
    this.dom.btnFsHud?.addEventListener('click', () => {
      this.fsHudHidden = !this.fsHudHidden;
      this.viewportWrap.classList.toggle('hud-hidden', this.fsHudHidden);
      this._syncFullscreenDock();
    });
    this.dom.btnFsSplit?.addEventListener('click', () => {
      const next = this.engine.params.viewLayout === VIEW_LAYOUTS.split ? VIEW_LAYOUTS.full : VIEW_LAYOUTS.split;
      this.engine.params.viewLayout = next;
      const key = next === VIEW_LAYOUTS.split ? 'split' : 'full';
      this.dom.layoutBtns.forEach((b) => b.classList.toggle('active', b.dataset.layout === key));
      this._syncFullscreenDock();
      this._updateSplitHandlePosition();
    });
    this.dom.btnFsVectors?.addEventListener('click', () => {
      const next = this.engine.params.overlayMode === OVERLAY_MODES.vectors ? OVERLAY_MODES.none : OVERLAY_MODES.vectors;
      this.engine.params.overlayMode = next;
      const key = next === OVERLAY_MODES.vectors ? 'vectors' : 'none';
      this.dom.overlayBtns.forEach((b) => b.classList.toggle('active', b.dataset.overlay === key));
      this._syncFullscreenDock();
    });
    document.addEventListener('fullscreenchange', () => {
      if (!document.fullscreenElement && this.isTheater && this._enteredNativeFs) {
        this._enteredNativeFs = false;
        this._setFullscreen(false);
      } else if (this.isTheater) {
        setTimeout(() => this._applyVideoFillMode(), 60);
      }
      setTimeout(() => this._updateSplitHandlePosition(), 80);
    });

    // Keyboard shortcuts: Space (play/pause), F (fullscreen toggle), H (toggle badges), [/] or -/+ (speed), Esc (exit fullscreen)
    window.addEventListener('keydown', (e) => {
      if (['INPUT', 'SELECT', 'BUTTON'].includes(document.activeElement?.tagName)) return;
      if (e.code === 'Space') {
        e.preventDefault();
        this._togglePlay();
      } else if (e.key === 'f' || e.key === 'F') {
        e.preventDefault();
        this._setFullscreen(!this.isTheater);
      } else if ((e.key === 'h' || e.key === 'H') && this.isTheater) {
        this.fsHudHidden = !this.fsHudHidden;
        this.viewportWrap.classList.toggle('hud-hidden', this.fsHudHidden);
        this._syncFullscreenDock();
      } else if (e.key === '[' || e.key === '-') {
        e.preventDefault();
        this._stepPlaybackSpeed(-1);
      } else if (e.key === ']' || e.key === '+' || e.key === '=') {
        e.preventDefault();
        this._stepPlaybackSpeed(1);
      } else if (e.key === 'Escape' && this.isTheater) {
        this._setFullscreen(false);
      }
    });

    window.addEventListener('resize', () => {
      if (this.isTheater) this._applyVideoFillMode();
      this._updateSplitHandlePosition();
    });
  }

  _setPlaybackSpeed(speed) {
    const min = SPEED_STEPS[0];
    const max = SPEED_STEPS[SPEED_STEPS.length - 1];
    const clamped = Math.max(min, Math.min(max, Number(speed) || 1));
    this.playbackSpeed = clamped;
    this.dom.speedBtns.forEach((b) => {
      const val = parseFloat(b.dataset.speed);
      b.classList.toggle('active', Math.abs(val - clamped) < 1e-4);
    });
    if (this.sourceKind === 'file') {
      this.videoEl.playbackRate = this.playbackSpeed;
    }
    this._resetFpsMeters();
    this._syncFullscreenDock();
  }

  _stepPlaybackSpeed(delta) {
    let idx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < SPEED_STEPS.length; i++) {
      const d = Math.abs(SPEED_STEPS[i] - this.playbackSpeed);
      if (d < bestDist) {
        bestDist = d;
        idx = i;
      }
    }
    const nextIdx = Math.max(0, Math.min(SPEED_STEPS.length - 1, idx + delta));
    this._setPlaybackSpeed(SPEED_STEPS[nextIdx]);
  }

  _applyVideoFillMode() {
    const maximize = this.isTheater && this.fsFillMode;
    if (this._isSynthetic()) {
      this.canvas.classList.remove('fill-mode');
      let targetW = 1280;
      let targetH = 720;
      if (maximize) {
        const r = this.viewportWrap.getBoundingClientRect();
        const aspect = Math.max(1.05, Math.min(2.6, (r.width || 1280) / Math.max(1, r.height || 720)));
        // Keep total pixel budget near ~920k pixels so GPU stays locked at 60-120 FPS
        const area = 1280 * 720;
        targetW = Math.round(Math.sqrt(area * aspect) / 8) * 8;
        targetH = Math.round((targetW / aspect) / 8) * 8;
      }
      if (this.synth.canvas.width !== targetW || this.synth.canvas.height !== targetH) {
        this.synth.setSize(targetW, targetH);
        this.engine.resize(targetW, targetH);
        this._seedSyntheticPair();
      }
    } else {
      this.canvas.classList.toggle('fill-mode', maximize);
    }
    this._updateSplitHandlePosition();
  }

  _setFullscreen(enable) {
    this.isTheater = Boolean(enable);
    this.dom.appShell.classList.toggle('theater-mode', this.isTheater);
    if (this.dom.fsDock) this.dom.fsDock.hidden = !this.isTheater;
    if (!this.isTheater) {
      this.fsHudHidden = false;
      this.viewportWrap.classList.remove('hud-hidden');
    }
    this._syncFullscreenDock();

    if (this.isTheater) {
      if (this.viewportWrap.requestFullscreen && !document.fullscreenElement) {
        this._enteredNativeFs = true;
        this.viewportWrap.requestFullscreen().catch(() => {
          document.documentElement.requestFullscreen?.().catch(() => {
            this._enteredNativeFs = false;
          });
        });
      }
    } else if (document.fullscreenElement && document.exitFullscreen) {
      this._enteredNativeFs = false;
      document.exitFullscreen().catch(() => {});
    }
    requestAnimationFrame(() => this._applyVideoFillMode());
    setTimeout(() => this._applyVideoFillMode(), 110);
  }

  _syncFullscreenDock() {
    if (!this.dom.fsDock) return;
    this.dom.btnFsPlay.textContent = this.isPlaying ? 'Pause' : 'Play';
    if (this.dom.btnFsSpeedVal) {
      this.dom.btnFsSpeedVal.textContent = formatSpeed(this.playbackSpeed);
      this.dom.btnFsSpeedVal.classList.toggle('active', Math.abs(this.playbackSpeed - 1) > 1e-4);
    }
    if (this.dom.btnFsSpeedDown) {
      this.dom.btnFsSpeedDown.disabled = this.playbackSpeed <= SPEED_STEPS[0] + 1e-4;
    }
    if (this.dom.btnFsSpeedUp) {
      this.dom.btnFsSpeedUp.disabled = this.playbackSpeed >= SPEED_STEPS[SPEED_STEPS.length - 1] - 1e-4;
    }
    this.dom.fsSourceBtns.forEach((b) => b.classList.toggle('active', b.dataset.fsSource === this.sourceKind));
    if (this.dom.btnFsFill) {
      this.dom.btnFsFill.textContent = this.fsFillMode ? 'Fill Screen' : 'Fit Video';
      this.dom.btnFsFill.classList.toggle('active', this.fsFillMode);
    }
    if (this.dom.btnFsHud) {
      this.dom.btnFsHud.textContent = this.fsHudHidden ? 'Show Badges' : 'Badges';
      this.dom.btnFsHud.classList.toggle('active', !this.fsHudHidden);
    }
    const isSplit = this.engine.params.viewLayout === VIEW_LAYOUTS.split;
    this.dom.btnFsSplit.textContent = isSplit ? 'Split Wipe' : 'Full View';
    this.dom.btnFsSplit.classList.toggle('active', isSplit);
    const hasVec = this.engine.params.overlayMode === OVERLAY_MODES.vectors;
    this.dom.btnFsVectors.classList.toggle('active', hasVec);
  }

  _setActiveSourceButton(sourceId) {
    this.dom.sourceBtns.forEach((b) => b.classList.toggle('active', b.dataset.source === sourceId));
  }

  _stopActiveMedia() {
    if (this._rvfcHandle && typeof this.videoEl.cancelVideoFrameCallback === 'function') {
      this.videoEl.cancelVideoFrameCallback(this._rvfcHandle);
      this._rvfcHandle = null;
    }
    if (this.activeMediaStream) {
      this.activeMediaStream.getTracks().forEach((t) => t.stop());
      this.activeMediaStream = null;
    }
    this.videoEl.pause();
    this.videoEl.srcObject = null;
  }

  _isSynthetic() {
    return ['carplay-nav', 'android-auto', 'ui-stress'].includes(this.sourceKind);
  }

  _activateSyntheticSource(sceneId) {
    this._stopActiveMedia();
    this.sourceKind = sceneId;
    this.synth.setScene(sceneId);
    this._setActiveSourceButton(sceneId);

    this.dom.simFpsControl.style.display = 'flex';
    this.dom.videoScrubberWrap.hidden = true;
    this.dom.synthStatusWrap.hidden = false;
    this.dom.btnExportFile.disabled = !this.loadedVideoUrl;

    this.currentAlpha = 0;
    this.manualAlpha = 0;
    this.rife.resetSnapshots();
    this.engine.resetTemporalState();
    this._resetFpsMeters();
    this._applyVideoFillMode();
    if (this.engine.framePairCount === 0) this._seedSyntheticPair();
    this._updateBadges();
    this._syncFullscreenDock();
  }

  _setSimulatedSourceFps(fps) {
    const clamped = Math.max(5, Math.min(30, Math.round(Number(fps) || 20)));
    this.simulatedSourceFps = clamped;
    this.dom.sliderSimFps.value = String(clamped);
    this.dom.valSimFps.textContent = `${clamped} FPS`;
    this.dom.simFpsHintBtns.forEach((b) => {
      b.classList.toggle('active', parseInt(b.dataset.simFps, 10) === clamped);
    });
    this.lastSynthFrameIdx = Math.floor(this.simTimeSec * this.simulatedSourceFps);
    this._resetFpsMeters();
    this._updateBadges();
  }

  async _handleLoadRifeSource(source, displayName) {
    const name = displayName || (source instanceof File ? source.name : 'rife49.onnx');
    if (source instanceof File && !name.toLowerCase().endsWith('.onnx')) {
      this._showNotice('Please select a RIFE .onnx model file (e.g. rife49.onnx).');
      return;
    }
    if (this._rifeLoading) return;
    this._rifeLoading = true;

    const badge = this.dom.rifeProviderBadge;
    const status = this.dom.rifeStatus;
    if (badge) {
      badge.textContent = 'LOADING…';
      badge.className = 'rife-badge mono loading';
    }
    if (status) status.textContent = `Initializing ${name} on ${navigator.gpu ? 'WebGPU' : 'WASM'}…`;

    try {
      this._isCustomRifeModel = source instanceof File;
      const info = await this.rife.loadModel(source);
      if (badge) {
        badge.textContent = `${info.provider} · ${info.dtype}`;
        badge.className = 'rife-badge mono ready';
      }
      if (status) {
        const resTag = info.fixedSize ? `${info.fixedSize} ` : '';
        status.textContent = `Loaded ${info.modelName} (${resTag}${info.dtype} on ${info.provider}).`;
      }
      // Automatically activate RIFE Neural on Right output and seed current frames!
      this.engine.params.rightMode = INTERP_MODES.rife;
      this.dom.selectRightMode.value = 'rife';
      this.rife.resetSnapshots();
      if (this._isSynthetic()) {
        this._seedSyntheticPair();
      } else if (this.videoEl.readyState >= 2) {
        this.rife.pushSourceSnapshot(this.videoEl);
        this.rife.pushSourceSnapshot(this.videoEl);
        this._scheduleRifeForCurrentPair(true);
      }
      this._updateBadges();
      this._showNotice(`VeloFlow Turbo v2 active on ${info.provider} (${info.dtype})`);
    } catch (err) {
      if (badge) {
        badge.textContent = 'ERROR';
        badge.className = 'rife-badge mono';
      }
      if (status) status.textContent = err.message || 'Failed to load RIFE .onnx model.';
      this._showNotice(err.message || 'Failed to load RIFE model.');
    } finally {
      this._rifeLoading = false;
    }
  }

  _isRifeActive() {
    return (
      this.rife.isReady &&
      (this.engine.params.rightMode === INTERP_MODES.rife ||
        this.engine.params.leftMode === INTERP_MODES.rife)
    );
  }

  _getRifePhasesForCurrentRate() {
    // Neural-Flow models compute velocity v ONCE at t=0.5; GPU shader scales smoothly to ANY alpha (2x/3x/4x/120fps)!
    if (this.rife.isNeuralFlowModel || this.rife.inputSchema === 'concat6' || this.rife.inputSchema === 'pair') {
      return [0.5];
    }
    const srcFps = this._getEffectiveSourceFps();
    const mult = this._getTargetMultiplier(srcFps);
    const steps = Math.max(2, Math.min(4, Math.round(mult)));
    const phases = [];
    for (let k = 1; k < steps; k++) {
      phases.push(k / steps);
    }
    return phases;
  }

  _needsOpticalFlow() {
    const p = this.engine.params;
    const flowMode =
      p.leftMode === INTERP_MODES.uiAware ||
      p.leftMode === INTERP_MODES.dense ||
      p.rightMode === INTERP_MODES.uiAware ||
      p.rightMode === INTERP_MODES.dense;
    const flowOverlay =
      p.overlayMode === OVERLAY_MODES.vectors ||
      p.overlayMode === OVERLAY_MODES.flow ||
      p.overlayMode === OVERLAY_MODES.occlusion;
    // Live streams keep optical flow warm as zero-jank fallback if RIFE misses a frame budget
    return flowMode || flowOverlay || !this._isSynthetic() || !this._isRifeActive();
  }

  _pushSourceFrame(sourceEl) {
    if (this.isPlaying) {
      this._srcFpsTimes.push(performance.now());
    }
    const skipFlow = !this._needsOpticalFlow();
    if (this.rife.isReady) {
      this.rife.pushSourceSnapshot(sourceEl);
    }
    this.engine.pushSourceFrame(sourceEl, {
      skipFlow,
      sceneDiff: this.rife.isReady ? this.rife.lastSceneDiff : null,
    });
    this.rifePhaseCache.pairId = this.engine.framePairCount;
    this.rifePhaseCache.frames.clear();
    if (this.rife.isReady) {
      if (this._isRifeActive() && !this.engine.telemetry.isSceneCut && this.engine.framePairCount > 0) {
        this._scheduleRifeForCurrentPair(false);
      } else {
        this._rifeCurrentPairDone = true;
      }
    }
  }

  _scheduleRifeForCurrentPair(forceRecompute = false, explicitPhases = null) {
    if (!this.rife.isReady || this.engine.framePairCount <= 0) return;
    const targetPairId = this.engine.framePairCount;
    if (forceRecompute || this.rifePhaseCache.pairId !== targetPairId) {
      this.rifePhaseCache.pairId = targetPairId;
      this.rifePhaseCache.frames.clear();
      this.engine.clearRifeFrame();
    }

    const phases = explicitPhases || this._getRifePhasesForCurrentRate();
    const missing = phases.filter((p) => !this.rifePhaseCache.frames.has(p.toFixed(2)));
    if (missing.length === 0) {
      this._rifeCurrentPairDone = true;
      this._syncRifeTextureForAlpha(this.currentAlpha);
      return;
    }

    const jobSeq = ++this._rifeJobSeq;
    this._rifeCurrentPairDone = false;

    const runQueue = async () => {
      // Wait briefly if a prior inference is finishing so we don't drop the newest pair
      while (this.rife.busy) {
        if (jobSeq !== this._rifeJobSeq || targetPairId !== this.engine.framePairCount) return;
        await new Promise((r) => setTimeout(r, 8));
      }
      for (const p of missing) {
        if (jobSeq !== this._rifeJobSeq || targetPairId !== this.engine.framePairCount) return;
        const key = p.toFixed(2);
        const payload = await this.rife.interpolateLatest(p, `phase_${key}`);
        if (!payload) continue;
        if (jobSeq !== this._rifeJobSeq || targetPairId !== this.engine.framePairCount) return;
        this.rifePhaseCache.frames.set(key, { alpha: p, payload });
        if (this.dom.valRifeMs) {
          const t = this.rife.lastTiming;
          this.dom.valRifeMs.textContent = `${t.totalMs.toFixed(1)} ms (${Math.round(t.packMs)}/${Math.round(t.gpuMs)}/${Math.round(t.readMs)})`;
        }
        this._syncRifeTextureForAlpha(this.currentAlpha);
      }
      if (jobSeq === this._rifeJobSeq && targetPairId === this.engine.framePairCount) {
        this._rifeCurrentPairDone = true;
      }
    };

    runQueue().catch((err) => {
      if (this.dom.rifeStatus) this.dom.rifeStatus.textContent = `Inference error: ${err.message}`;
      this._rifeCurrentPairDone = true;
    });
  }

  _syncRifeTextureForAlpha(alpha) {
    if (!this._isRifeActive()) return;
    if (this.rifePhaseCache.pairId !== this.engine.framePairCount || this.rifePhaseCache.frames.size === 0) {
      return;
    }
    let best = null;
    let bestDist = Infinity;
    for (const entry of this.rifePhaseCache.frames.values()) {
      const d = Math.abs(entry.alpha - alpha);
      if (d < bestDist) {
        bestDist = d;
        best = entry;
      }
    }
    if (!best || !best.payload) return;
    if (
      this.engine.rifePairId !== this.engine.framePairCount ||
      Math.abs(this.engine.rifeAlpha - best.alpha) > 0.005
    ) {
      if (best.payload.kind === 'flow') {
        this.engine.uploadNeuralFlow(best.payload, this.engine.framePairCount, best.alpha);
      } else if (best.payload.canvas) {
        this.engine.uploadRifeFrame(best.payload.canvas, this.engine.framePairCount, best.alpha);
      }
    }
  }

  _seedSyntheticPair() {
    const dt = 1 / this.simulatedSourceFps;
    const frameIdx = Math.max(4, Math.floor(this.simTimeSec / dt));
    this.simTimeSec = frameIdx * dt;
    // Warm up temporal static HUD persistence over 4 prior frames (zero flow cost on warm-up frames!)
    for (let k = 4; k >= 1; k--) {
      this.synth.renderAt((frameIdx - k) * dt);
      this.engine.pushSourceFrame(this.synth.canvas, { skipFlow: true });
      if (k === 1 && this.rife.isReady) {
        this.rife.pushSourceSnapshot(this.synth.canvas);
      }
    }
    this.synth.renderAt(frameIdx * dt);
    this._pushSourceFrame(this.synth.canvas);
    this.lastSynthFrameIdx = frameIdx;
  }

  _loadVideoFile(file) {
    this._stopActiveMedia();
    if (this.loadedVideoUrl) URL.revokeObjectURL(this.loadedVideoUrl);
    this.loadedVideoUrl = URL.createObjectURL(file);

    this.sourceKind = 'file';
    this._setActiveSourceButton('file');
    this.dom.simFpsControl.style.display = 'none';
    this.dom.videoScrubberWrap.hidden = false;
    this.dom.synthStatusWrap.hidden = true;
    this.dom.btnExportFile.disabled = false;

    this.videoEl.src = this.loadedVideoUrl;
    this.videoEl.loop = true;
    this.videoEl.playbackRate = this.playbackSpeed;
    this.videoEl.onloadedmetadata = () => {
      this.dom.videoTimeDur.textContent = formatTime(this.videoEl.duration);
      this.engine.resize(this.videoEl.videoWidth || 1280, this.videoEl.videoHeight || 720);
      this.engine.resetTemporalState();
      this._updateSplitHandlePosition();
      this.videoEl.play().catch(() => {});
      this.isPlaying = true;
      this._syncPlayIcon();
      this._attachVideoFrameCallback();
    };
  }

  async _startScreenCapture() {
    if (!navigator.mediaDevices?.getDisplayMedia) {
      this._showNotice('Screen capture is not available in this browser context.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: { ideal: 30 } },
        audio: false,
      });
      this._attachLiveStream(stream, 'screen');
    } catch {
      this._showNotice('Screen capture canceled.');
    }
  }

  async _startCameraCapture() {
    if (!navigator.mediaDevices?.getUserMedia) {
      this._showNotice('Camera capture is not available in this browser context.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
        audio: false,
      });
      this._attachLiveStream(stream, 'camera');
    } catch {
      this._showNotice('Camera permission denied or no capture device found.');
    }
  }

  _attachLiveStream(stream, kind) {
    this._stopActiveMedia();
    this.activeMediaStream = stream;
    this.sourceKind = kind;
    this._setActiveSourceButton(kind);
    this.dom.simFpsControl.style.display = 'none';
    this.dom.videoScrubberWrap.hidden = true;
    this.dom.synthStatusWrap.hidden = false;

    const track = stream.getVideoTracks()[0];
    if (track) {
      track.onended = () => this._activateSyntheticSource('carplay-nav');
    }

    this.videoEl.srcObject = stream;
    this.videoEl.onloadedmetadata = () => {
      this.engine.resize(this.videoEl.videoWidth || 1280, this.videoEl.videoHeight || 720);
      this.engine.resetTemporalState();
      this._updateSplitHandlePosition();
      this.videoEl.play().catch(() => {});
      this.isPlaying = true;
      this._syncPlayIcon();
      this._attachVideoFrameCallback();
    };
  }

  _attachVideoFrameCallback() {
    if (typeof this.videoEl.requestVideoFrameCallback !== 'function') return;
    const onFrame = (now, meta) => {
      if (this._isSynthetic()) return;
      if (this.videoEl.readyState >= 2) {
        if (this.lastVideoMediaTime >= 0) {
          const dtMediaMs = (meta.mediaTime - this.lastVideoMediaTime) * 1000;
          if (dtMediaMs > 4 && dtMediaMs < 250) {
            this.measuredSourceDeltaMs = this.measuredSourceDeltaMs * 0.8 + dtMediaMs * 0.2;
          }
        }
        this.lastVideoMediaTime = meta.mediaTime;
        this.lastVideoArrivalMs = now;
        this._pushSourceFrame(this.videoEl);
      }
      this._rvfcHandle = this.videoEl.requestVideoFrameCallback(onFrame);
    };
    this._rvfcHandle = this.videoEl.requestVideoFrameCallback(onFrame);
  }

  _togglePlay() {
    this.isPlaying = !this.isPlaying;
    if (this.isPlaying) {
      this._resetFpsMeters();
      this.lastRafMs = performance.now();
    }
    if (!this._isSynthetic()) {
      if (this.isPlaying) this.videoEl.play().catch(() => {});
      else this.videoEl.pause();
    }
    this._syncPlayIcon();
    this._updateBadges();
  }

  _resetFpsMeters() {
    this._renderFpsTimes.length = 0;
    this._uniqueFpsTimes.length = 0;
    this._srcFpsTimes.length = 0;
    this._lastUniqueKey = '';
  }

  _calcWindowFps(arr, nowMs, windowMs = 1000) {
    const cutoff = nowMs - windowMs;
    while (arr.length > 2 && arr[0] < cutoff) arr.shift();
    if (arr.length < 2) return 0;
    const spanMs = arr[arr.length - 1] - arr[0];
    if (spanMs < 20) return 0;
    return ((arr.length - 1) * 1000) / spanMs;
  }

  _syncPlayIcon() {
    this.dom.iconPause.hidden = !this.isPlaying;
    this.dom.iconPlay.hidden = this.isPlaying;
    this._syncFullscreenDock();
  }

  _stepSourceFrame() {
    this.isPlaying = false;
    this._syncPlayIcon();
    if (this._isSynthetic()) {
      const dt = 1 / this.simulatedSourceFps;
      this.simTimeSec += dt;
      const idx = Math.floor(this.simTimeSec / dt);
      this.synth.renderAt(idx * dt);
      this._pushSourceFrame(this.synth.canvas);
      this.lastSynthFrameIdx = idx;
      this.manualAlpha = 0;
      this.currentAlpha = 0;
    } else if (this.sourceKind === 'file') {
      this.videoEl.pause();
      this.videoEl.currentTime = Math.min(this.videoEl.duration || 0, this.videoEl.currentTime + this.measuredSourceDeltaMs / 1000);
      this.manualAlpha = 0;
    }
  }

  _stepSubFrame() {
    this.isPlaying = false;
    this._syncPlayIcon();
    if (this.sourceKind === 'file') this.videoEl.pause();
    this.manualAlpha = (this.manualAlpha + 0.25) % 1.0001;
    if (this.manualAlpha > 0.99) this.manualAlpha = 0;
    this.currentAlpha = this.manualAlpha;
    if (this._isRifeActive() && this.currentAlpha > 0.01 && this.currentAlpha < 0.99) {
      const targetPhase = this.rife.isNeuralFlowModel ? [0.5] : [this.currentAlpha];
      this._scheduleRifeForCurrentPair(false, targetPhase);
    }
  }

  _getEffectiveSourceFps() {
    if (this._isSynthetic()) return this.simulatedSourceFps;
    return Math.max(5, Math.min(120, 1000 / Math.max(8, this.measuredSourceDeltaMs)));
  }

  _getTargetMultiplier(srcFps) {
    if (this.rateMode === '2x') return 2;
    if (this.rateMode === '3x') return 3;
    if (this.rateMode === '4x') return 4;
    if (this.rateMode === '60fps') return Math.max(1, 60 / srcFps);
    if (this.rateMode === '120fps') return Math.max(1, 120 / srcFps);
    return 3;
  }

  _quantizeAlpha(rawAlpha, srcFps) {
    const clamped = Math.min(0.9999, Math.max(0, rawAlpha));
    if (this.rateMode === '2x' || this.rateMode === '3x' || this.rateMode === '4x') {
      const steps = Math.round(this._getTargetMultiplier(srcFps));
      return Math.floor(clamped * steps) / steps;
    }
    // Target FPS mode (60/120 FPS): keep full wall-clock smoothness even in slow-motion!
    if (this.rateMode === '120fps' && !this._isRifeActive()) {
      return clamped;
    }
    const targetFps = this.rateMode === '120fps' ? 120 : 60;
    const effSrcFps = Math.max(1, srcFps * this.playbackSpeed);
    const steps = Math.max(1, Math.round(targetFps / effSrcFps));
    return Math.floor(clamped * steps) / steps;
  }

  _updateBadges() {
    const nominalSrcFps = this._getEffectiveSourceFps();
    const mult = this._getTargetMultiplier(nominalSrcFps);
    const targetOutFps = Math.round(nominalSrcFps * mult);

    const measuredSrcFps = this.isPlaying && this.actualSrcFps > 0.05 ? this.actualSrcFps : nominalSrcFps * this.playbackSpeed;
    const measuredOutFps = this.isPlaying && this.actualUniqueFps > 0.05
      ? this.actualUniqueFps
      : (this.isPlaying && this.actualRenderFps > 0.05 ? this.actualRenderFps : targetOutFps);

    const leftMode = this.engine.params.leftMode;
    const rightMode = this.engine.params.rightMode;

    this.dom.badgeLeftMode.textContent = MODE_LABELS[leftMode];
    this.dom.badgeRightMode.textContent = MODE_LABELS[rightMode];
    this.dom.badgeLeftFps.textContent = leftMode === INTERP_MODES.original
      ? `${formatFps(measuredSrcFps)} FPS`
      : `${formatFps(measuredOutFps)} FPS`;
    this.dom.badgeRightFps.textContent = rightMode === INTERP_MODES.original
      ? `${formatFps(measuredSrcFps)} FPS`
      : `${formatFps(measuredOutFps)} FPS`;
    this.dom.cadenceSummary.textContent = `${mult.toFixed(1)}× · ${targetOutFps} FPS`;

    if (this.dom.fpsOverlayVal && this.dom.fpsOverlayMs && this.dom.fpsOverlayDot) {
      if (!this.isPlaying) {
        this.dom.fpsOverlayVal.textContent = 'PAUSED';
        this.dom.fpsOverlayMs.textContent = this.actualUniqueFps > 0.05
          ? `last ${this.actualUniqueFps.toFixed(1)} FPS`
          : `target ${targetOutFps} FPS`;
        this.dom.fpsOverlayDot.className = 'fps-dot';
      } else if (this.actualRenderFps > 0.05) {
        const displayOut = this.actualUniqueFps > 0.05 ? this.actualUniqueFps : this.actualRenderFps;
        const displayHz = this.actualRenderFps;
        this.dom.fpsOverlayVal.textContent = `${displayOut.toFixed(1)} FPS`;
        if (displayHz > displayOut * 1.18) {
          this.dom.fpsOverlayMs.textContent = `${Math.round(displayHz)}Hz`;
        } else {
          this.dom.fpsOverlayMs.textContent = `${this.actualRenderMs.toFixed(1)}ms`;
        }
        const expectedOut = Math.min(displayHz, targetOutFps * (this.rateMode.endsWith('fps') ? 1 : this.playbackSpeed));
        const tier = displayOut >= Math.min(54, expectedOut * 0.88)
          ? 'good'
          : (displayOut >= 24 ? 'warn' : 'slow');
        this.dom.fpsOverlayDot.className = `fps-dot ${tier}`;
      } else {
        this.dom.fpsOverlayVal.textContent = '-- FPS';
        this.dom.fpsOverlayMs.textContent = '--ms';
        this.dom.fpsOverlayDot.className = 'fps-dot';
      }
    }
  }

  _toggleRecording() {
    if (this.exporter.isRecording) {
      this.exporter.stopRecording();
      this._setRecordingUi(false);
      return;
    }
    const fps = parseInt(this.dom.selectExportFps.value, 10) || 60;
    const bitrateMbps = parseInt(this.dom.selectExportBitrate.value, 10) || 16;
    try {
      this.exporter.startRecording({
        fps,
        bitrateMbps,
        onStop: () => {
          this._setRecordingUi(false);
          this._showNotice('Upscaled WebM video downloaded.');
        },
      });
      this._setRecordingUi(true);
    } catch (err) {
      this._showNotice(err.message);
    }
  }

  _setRecordingUi(active) {
    this.dom.btnRecordTop.classList.toggle('recording', active);
    this.dom.btnRecordPanel.classList.toggle('recording', active);
    if (!active) {
      this.dom.recordTopLabel.textContent = 'Record WebM';
      this.dom.recordPanelLabel.textContent = 'Start Recording (WebM)';
    }
  }

  async _startBatchFileExport() {
    if (!this.loadedVideoUrl) return;
    const srcFps = Math.round(this._getEffectiveSourceFps());
    const mult = Math.max(2, Math.min(4, Math.round(this._getTargetMultiplier(srcFps))));
    const bitrateMbps = parseInt(this.dom.selectExportBitrate.value, 10) || 16;

    const wasPlaying = this.isPlaying;
    this.isPlaying = false;
    this.videoEl.pause();
    this.dom.exportProgressWrap.hidden = false;
    this.dom.btnExportFile.disabled = true;

    try {
      await this.exporter.exportVideoFile({
        videoUrl: this.loadedVideoUrl,
        sourceFps: srcFps,
        multiplier: mult,
        bitrateMbps,
        onProgress: (ratio, cur, total) => {
          const pct = Math.round(ratio * 100);
          this.dom.exportProgressBar.style.width = `${pct}%`;
          this.dom.exportProgressLabel.textContent = `Frame ${cur}/${total} (${pct}%)`;
        },
      });
      this._showNotice(`Frame-exact ${mult}× upscaled WebM exported.`);
    } catch (err) {
      this._showNotice(err.message || 'Export failed.');
    } finally {
      this.dom.exportProgressWrap.hidden = true;
      this.dom.btnExportFile.disabled = !this.loadedVideoUrl;
      if (wasPlaying && this.sourceKind === 'file') {
        this.isPlaying = true;
        this.videoEl.play().catch(() => {});
      }
    }
  }

  _loop(nowMs) {
    requestAnimationFrame((t) => this._loop(t));
    if (this.exporter.isBatchExporting) return;

    const rawDtMs = nowMs - this.lastRafMs;
    const dtMs = Math.min(100, Math.max(1, rawDtMs));
    this.lastRafMs = nowMs;
    this.emaFrameMs = this.emaFrameMs * 0.9 + Math.min(500, Math.max(1, rawDtMs)) * 0.1;

    const srcFps = this._getEffectiveSourceFps();

    // Advance source frame & compute interpolation phase alpha
    if (this._isSynthetic()) {
      if (this.isPlaying) {
        const period = 1 / this.simulatedSourceFps;
        const nextSimTime = this.simTimeSec + (dtMs / 1000) * this.playbackSpeed;
        const nextIdx = Math.floor(nextSimTime / period);

        if (nextIdx !== this.lastSynthFrameIdx) {
          if (this._isRifeActive() && !this._rifeCurrentPairDone) {
            // Wait cleanly for current pair's RIFE frames to finish (never jump ahead & desync!)
            this.simTimeSec = (this.lastSynthFrameIdx + 0.99) * period;
          } else {
            // Advance cleanly by 1 pair when RIFE is active so every frame pair is consecutive
            const targetIdx = this._isRifeActive() ? this.lastSynthFrameIdx + 1 : nextIdx;
            if (targetIdx > this.lastSynthFrameIdx + 1) {
              this.synth.renderAt((targetIdx - 1) * period);
              this._pushSourceFrame(this.synth.canvas);
            }
            this.synth.renderAt(targetIdx * period);
            this._pushSourceFrame(this.synth.canvas);
            this.lastSynthFrameIdx = targetIdx;
            this.simTimeSec = this._isRifeActive() ? targetIdx * period : nextSimTime;
          }
        } else if (this._isRifeActive() && !this._rifeCurrentPairDone) {
          // Hold at raw0 (alpha=0) briefly while current pair's RIFE sub-frames finish so we never flash fallback
          this.simTimeSec = this.lastSynthFrameIdx * period;
        } else {
          this.simTimeSec = nextSimTime;
        }
        const rawAlpha = Math.max(0, Math.min(0.9999, (this.simTimeSec / period) - this.lastSynthFrameIdx));
        this.currentAlpha = this._quantizeAlpha(rawAlpha, srcFps);
      }
    } else {
      // Video file / Screen / Camera
      if (typeof this.videoEl.requestVideoFrameCallback !== 'function' && this.videoEl.readyState >= 2) {
        if (this.videoEl.currentTime !== this.lastVideoMediaTime) {
          const dtM = (this.videoEl.currentTime - this.lastVideoMediaTime) * 1000;
          if (dtM > 4 && dtM < 250) {
            this.measuredSourceDeltaMs = this.measuredSourceDeltaMs * 0.8 + dtM * 0.2;
          }
          this.lastVideoMediaTime = this.videoEl.currentTime;
          this.lastVideoArrivalMs = nowMs;
          this._pushSourceFrame(this.videoEl);
        }
      }
      if (this.isPlaying) {
        const effectivePeriod = this.measuredSourceDeltaMs / Math.max(0.1, this.playbackSpeed);
        const rawAlpha = Math.max(0, Math.min(1, (nowMs - this.lastVideoArrivalMs) / Math.max(4, effectivePeriod)));
        this.currentAlpha = this._quantizeAlpha(rawAlpha, srcFps);
      }
    }

    // Bind exact phase-matched RIFE texture for current source pair before GPU synthesis
    this._syncRifeTextureForAlpha(this.currentAlpha);

    // When paused & idle, skip redundant 60Hz GPU re-draws unless a parameter/phase/loupe changed!
    const p = this.engine.params;
    const renderKey = `${this.engine.framePairCount}|${this.currentAlpha.toFixed(4)}|${p.leftMode}|${p.rightMode}|${p.viewLayout}|${p.splitPos.toFixed(4)}|${p.overlayMode}|${p.sharpness.toFixed(3)}|${p.staticLockStrength.toFixed(3)}|${p.searchRadius}|${p.loupeEnabled}|${p.loupePos[0].toFixed(3)},${p.loupePos[1].toFixed(3)}|${this.engine.rifePairId}|${this.engine.rifeAlpha}|${this.engine.hasRifeTexture}|${this.engine.hasNeuralFlow}`;
    if (this.isPlaying || this.exporter.isRecording || renderKey !== this._lastRenderKey) {
      this.engine.renderInterpolatedFrame(this.currentAlpha, { cleanExport: false });
      this._lastRenderKey = renderKey;
      if (this.isPlaying) {
        if (rawDtMs >= 5000) {
          this._resetFpsMeters();
        }
        this._renderFpsTimes.push(nowMs);
        const uniqueKey = `${this.engine.framePairCount}|${this.currentAlpha.toFixed(4)}`;
        if (uniqueKey !== this._lastUniqueKey) {
          this._uniqueFpsTimes.push(nowMs);
          this._lastUniqueKey = uniqueKey;
        }
        const rFps = this._calcWindowFps(this._renderFpsTimes, nowMs);
        if (rFps > 0) {
          this.actualRenderFps = rFps;
          this.actualRenderMs = 1000 / rFps;
        }
        const uFps = this._calcWindowFps(this._uniqueFpsTimes, nowMs);
        if (uFps > 0) this.actualUniqueFps = uFps;
        const sFps = this._calcWindowFps(this._srcFpsTimes, nowMs);
        if (sFps > 0) this.actualSrcFps = sFps;
      }
    }

    // Capture frame if live recording is active
    if (this.exporter.isRecording) {
      this.exporter.captureCurrentFrame(this.dom.toggleExportSplit.checked, this.currentAlpha);
      const sec = this.exporter.getRecordingElapsedSec();
      const label = `Stop (${formatTime(sec)})`;
      this.dom.recordTopLabel.textContent = label;
      this.dom.recordPanelLabel.textContent = label;
    }

    // Track scene cut events & sparkline
    const tel = this.engine.telemetry;
    if (tel.sceneCutCount !== this.lastKnownCutCount) {
      this.lastKnownCutCount = tel.sceneCutCount;
      this.sceneCutFlashUntilMs = nowMs + 950;
    }

    this.sparkline.push(Math.min(100, Math.max(1, rawDtMs)), tel.gpuSynthMs + (tel.isSceneCut ? 0 : tel.gpuFlowMs * 0.15), tel.isSceneCut);

    // Update DOM telemetry at ~15Hz to keep main thread zero-jank
    if (nowMs - this.lastUiUpdateMs > 65) {
      this.lastUiUpdateMs = nowMs;
      this._updateTelemetryDom(nowMs, srcFps);
      this.sparkline.draw();
    }
  }

  _updateTelemetryDom(nowMs, srcFps) {
    const tel = this.engine.telemetry;
    const targetMult = this._getTargetMultiplier(srcFps);
    const targetOutFps = Math.round(srcFps * targetMult);

    const dispSrcFps = this.isPlaying && this.actualSrcFps > 0.05 ? this.actualSrcFps : srcFps * this.playbackSpeed;
    const measuredOut = this.actualUniqueFps > 0.05 ? this.actualUniqueFps : this.actualRenderFps;
    const dispOutFps = this.isPlaying && measuredOut > 0.05 ? measuredOut : targetOutFps;
    const dispMult = dispSrcFps > 0.05 ? dispOutFps / dispSrcFps : targetMult;

    this.dom.telSrcFps.textContent = formatFps(dispSrcFps);
    this.dom.telOutFps.textContent = this.isPlaying && measuredOut > 0.05
      ? measuredOut.toFixed(1)
      : String(targetOutFps);
    this.dom.telMult.textContent = `${dispMult.toFixed(1)}×`;
    if (this.dom.fsFpsReadout) {
      const outStr = this.isPlaying && measuredOut > 0.05
        ? measuredOut.toFixed(1)
        : String(targetOutFps);
      this.dom.fsFpsReadout.textContent = `${formatFps(dispSrcFps)} → ${outStr} FPS`;
    }
    this.dom.telFlowMs.textContent = tel.gpuFlowMs.toFixed(1);
    this.dom.telSynthMs.textContent = tel.gpuSynthMs.toFixed(2);
    this.dom.telHudPct.textContent = String(Math.round(tel.hudCoveragePct));
    this.dom.telMotionPx.textContent = tel.meanMotionPx.toFixed(1);
    this.dom.telCuts.textContent = String(tel.sceneCutCount);

    const cutActive = nowMs < this.sceneCutFlashUntilMs || tel.isSceneCut;
    this.dom.telCutStatus.textContent = cutActive ? 'CUT' : 'LOCK';
    this.dom.telCutStatus.classList.toggle('active', cutActive);
    this.dom.sceneCutToast.classList.toggle('visible', cutActive);

    // Phase bar or video scrubber sync
    if (this._isSynthetic() || this.sourceKind !== 'file') {
      this.dom.phaseFill.style.width = `${Math.round(this.currentAlpha * 100)}%`;
      this.dom.phaseReadout.textContent = this.currentAlpha.toFixed(2);
    } else if (this.videoEl.duration) {
      this.dom.videoTimeCurr.textContent = formatTime(this.videoEl.currentTime);
      this.dom.videoScrubber.value = String(Math.round((this.videoEl.currentTime / this.videoEl.duration) * 1000));
    }

    this._updateBadges();
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.__veloframe = new VeloFrameApp();
});
