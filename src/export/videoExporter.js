/**
 * Video Export & Live Stream Recording Module
 * Supports:
 *  1. Real-time WebM Recording (MediaRecorder via clean offscreen WebGL/2D canvas mirror)
 *  2. Offline Frame-Exact Video File Upscaling Export (steps source frames & emits M sub-frames)
 *  3. Instant PNG Snapshot download
 */

export function pickSupportedMimeType() {
  const candidates = [
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
    'video/mp4',
  ];
  if (typeof MediaRecorder === 'undefined') return null;
  for (const mime of candidates) {
    if (MediaRecorder.isTypeSupported(mime)) return mime;
  }
  return '';
}

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export class VideoExporter {
  /**
   * @param {import('../engine/UpscalerEngine.js').UpscalerEngine} engine
   */
  constructor(engine) {
    this.engine = engine;
    this.isRecording = false;
    this.isBatchExporting = false;
    this._cancelBatch = false;
    this._recorder = null;
    this._chunks = [];
    this._recordStartMs = 0;

    // Dedicated 2D mirror canvas so we can record clean upscaled frames (or split view) reliably
    this.mirrorCanvas = document.createElement('canvas');
    this.mirrorCtx = this.mirrorCanvas.getContext('2d');
  }

  /**
   * Push the current rendered frame from the WebGL2 canvas into the recording mirror.
   * Call immediately after rendering a frame while recording.
   */
  captureCurrentFrame(includeSplitAndOverlays = false, alpha = 0) {
    if (!this.isRecording) return;
    const src = this.engine.canvas;
    if (this.mirrorCanvas.width !== src.width || this.mirrorCanvas.height !== src.height) {
      this.mirrorCanvas.width = src.width;
      this.mirrorCanvas.height = src.height;
    }
    if (!includeSplitAndOverlays) {
      // Render clean full upscaled frame, copy to mirror, then caller's display render restores viewport
      this.engine.renderInterpolatedFrame(alpha, { cleanExport: true });
      this.mirrorCtx.drawImage(src, 0, 0);
      this.engine.renderInterpolatedFrame(alpha, { cleanExport: false });
    } else {
      this.mirrorCtx.drawImage(src, 0, 0);
    }
  }

  startRecording({ fps = 60, bitrateMbps = 14, onStop = null } = {}) {
    if (this.isRecording || this.isBatchExporting) return false;
    const mimeType = pickSupportedMimeType();
    if (mimeType === null) {
      throw new Error('MediaRecorder API is not supported in this browser.');
    }

    const src = this.engine.canvas;
    this.mirrorCanvas.width = src.width;
    this.mirrorCanvas.height = src.height;
    this.mirrorCtx.drawImage(src, 0, 0);

    const stream = this.mirrorCanvas.captureStream(fps);
    this._chunks = [];

    const options = {
      videoBitsPerSecond: Math.round(bitrateMbps * 1_000_000),
    };
    if (mimeType) options.mimeType = mimeType;

    this._recorder = new MediaRecorder(stream, options);
    this._recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) this._chunks.push(e.data);
    };
    this._recorder.onstop = () => {
      const ext = (mimeType || '').includes('mp4') ? 'mp4' : 'webm';
      const blob = new Blob(this._chunks, { type: mimeType || 'video/webm' });
      const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      triggerBlobDownload(blob, `veloframe-${fps}fps-${ts}.${ext}`);
      this.isRecording = false;
      this._recorder = null;
      this._chunks = [];
      if (onStop) onStop(blob);
    };

    this._recordStartMs = performance.now();
    this.isRecording = true;
    this._recorder.start(250);
    return true;
  }

  stopRecording() {
    if (!this.isRecording || !this._recorder) return;
    if (this._recorder.state !== 'inactive') {
      this._recorder.stop();
    }
  }

  getRecordingElapsedSec() {
    if (!this.isRecording) return 0;
    return (performance.now() - this._recordStartMs) / 1000;
  }

  /**
   * Offline frame-exact transcode for an uploaded video URL.
   * Steps through source frames and writes M interpolated sub-frames per interval.
   */
  async exportVideoFile({
    videoUrl,
    sourceFps = 30,
    multiplier = 2,
    bitrateMbps = 16,
    maxDurationSec = 30,
    onProgress = () => {},
  }) {
    if (this.isRecording || this.isBatchExporting) return;
    const mimeType = pickSupportedMimeType();
    if (mimeType === null) {
      throw new Error('MediaRecorder API is not supported in this browser.');
    }

    this.isBatchExporting = true;
    this._cancelBatch = false;

    const vid = document.createElement('video');
    vid.src = videoUrl;
    vid.muted = true;
    vid.playsInline = true;
    vid.crossOrigin = 'anonymous';

    try {
      await new Promise((resolve, reject) => {
        vid.onloadedmetadata = resolve;
        vid.onerror = () => reject(new Error('Failed to load video for export.'));
      });

      const duration = Math.min(vid.duration || 0, maxDurationSec);
      if (duration <= 0) throw new Error('Video has zero duration.');

      const outFps = Math.min(120, Math.round(sourceFps * multiplier));
      const srcStep = 1 / sourceFps;
      const totalSrcFrames = Math.max(2, Math.floor(duration * sourceFps));

      this.engine.resize(vid.videoWidth, vid.videoHeight);
      this.engine.resetTemporalState();

      this.mirrorCanvas.width = vid.videoWidth;
      this.mirrorCanvas.height = vid.videoHeight;

      const stream = this.mirrorCanvas.captureStream(0);
      const track = stream.getVideoTracks()[0];
      const chunks = [];
      const rec = new MediaRecorder(stream, {
        ...(mimeType ? { mimeType } : {}),
        videoBitsPerSecond: Math.round(bitrateMbps * 1_000_000),
      });
      rec.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunks.push(e.data);
      };

      const stoppedPromise = new Promise((resolve) => {
        rec.onstop = resolve;
      });
      rec.start();

      const seekTo = (tSec) =>
        new Promise((resolve) => {
          const onSeeked = () => {
            vid.removeEventListener('seeked', onSeeked);
            resolve();
          };
          vid.addEventListener('seeked', onSeeked);
          vid.currentTime = Math.min(tSec, Math.max(0, vid.duration - 0.002));
        });

      const frameWaitMs = Math.max(8, Math.round(1000 / Math.min(outFps, 60)));

      for (let i = 0; i < totalSrcFrames; i++) {
        if (this._cancelBatch) break;
        await seekTo(i * srcStep);
        this.engine.pushSourceFrame(vid);

        const subSteps = i === 0 ? 1 : multiplier;
        for (let k = 0; k < subSteps; k++) {
          if (this._cancelBatch) break;
          const alpha = subSteps === 1 ? 1.0 : (k + 1) / subSteps;
          this.engine.renderInterpolatedFrame(alpha, { cleanExport: true });
          this.mirrorCtx.drawImage(this.engine.canvas, 0, 0);
          if (track && typeof track.requestFrame === 'function') {
            track.requestFrame();
          }
          await new Promise((r) => setTimeout(r, frameWaitMs));
        }
        onProgress((i + 1) / totalSrcFrames, i + 1, totalSrcFrames);
      }

      rec.stop();
      await stoppedPromise;

      if (!this._cancelBatch && chunks.length > 0) {
        const blob = new Blob(chunks, { type: mimeType || 'video/webm' });
        triggerBlobDownload(blob, `veloframe-upscaled-${multiplier}x-${outFps}fps.webm`);
      }
    } finally {
      this.isBatchExporting = false;
      this._cancelBatch = false;
      vid.src = '';
    }
  }

  cancelBatchExport() {
    this._cancelBatch = true;
  }

  downloadSnapshot() {
    const src = this.engine.canvas;
    src.toBlob((blob) => {
      if (!blob) return;
      const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      triggerBlobDownload(blob, `veloframe-snapshot-${ts}.png`);
    }, 'image/png');
  }
}
