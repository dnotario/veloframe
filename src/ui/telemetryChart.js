/**
 * Rolling Real-Time Frame-Time Sparkline Canvas
 * Visualizes GPU frame time (ms), 16.6ms (60 FPS) & 8.3ms (120 FPS) budgets,
 * and marks detected UI scene cuts in amber.
 */
export class TelemetrySparkline {
  /**
   * @param {HTMLCanvasElement} canvas
   */
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.capacity = 96;
    this.frameTimes = new Float32Array(this.capacity);
    this.gpuTimes = new Float32Array(this.capacity);
    this.cutFlags = new Uint8Array(this.capacity);
    this.head = 0;
    this.count = 0;
  }

  push(totalMs, gpuMs, isSceneCut) {
    this.frameTimes[this.head] = totalMs;
    this.gpuTimes[this.head] = gpuMs;
    this.cutFlags[this.head] = isSceneCut ? 1 : 0;
    this.head = (this.head + 1) % this.capacity;
    if (this.count < this.capacity) this.count++;
  }

  draw() {
    const { canvas, ctx } = this;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    const targetW = Math.round(rect.width * dpr);
    const targetH = Math.round(rect.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    const w = rect.width;
    const h = rect.height;

    ctx.clearRect(0, 0, w, h);

    // Budget lines (8.3ms = 120 FPS, 16.6ms = 60 FPS)
    const maxScaleMs = 24;
    const y120 = h - (8.33 / maxScaleMs) * (h - 6) - 3;
    const y60 = h - (16.67 / maxScaleMs) * (h - 6) - 3;

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(0, y60);
    ctx.lineTo(w, y60);
    ctx.moveTo(0, y120);
    ctx.lineTo(w, y120);
    ctx.stroke();
    ctx.setLineDash([]);

    // Budget labels
    ctx.fillStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.font = '600 9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    ctx.fillText('16.6ms', w - 2, y60 - 2);
    ctx.fillText('8.3ms', w - 2, y120 - 2);

    if (this.count < 2) {
      ctx.restore();
      return;
    }

    const stepX = w / (this.capacity - 1);
    const startIdx = (this.head - this.count + this.capacity) % this.capacity;

    // Scene cut vertical markers
    for (let i = 0; i < this.count; i++) {
      const idx = (startIdx + i) % this.capacity;
      if (this.cutFlags[idx]) {
        const x = (this.capacity - this.count + i) * stepX;
        ctx.fillStyle = 'rgba(245, 158, 11, 0.28)';
        ctx.fillRect(x - 1, 0, 2.5, h);
      }
    }

    // Total frame interval trace (subtle cyan)
    ctx.beginPath();
    for (let i = 0; i < this.count; i++) {
      const idx = (startIdx + i) % this.capacity;
      const x = (this.capacity - this.count + i) * stepX;
      const ms = Math.min(maxScaleMs, this.frameTimes[idx]);
      const y = h - (ms / maxScaleMs) * (h - 6) - 3;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
    ctx.lineWidth = 1.25;
    ctx.stroke();

    // GPU shader pass time filled area (emerald)
    ctx.beginPath();
    const firstX = (this.capacity - this.count) * stepX;
    for (let i = 0; i < this.count; i++) {
      const idx = (startIdx + i) % this.capacity;
      const x = (this.capacity - this.count + i) * stepX;
      const ms = Math.min(maxScaleMs, this.gpuTimes[idx]);
      const y = h - (ms / maxScaleMs) * (h - 6) - 3;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = '#22c55e';
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.lineTo(w, h);
    ctx.lineTo(firstX, h);
    ctx.closePath();
    ctx.fillStyle = 'rgba(34, 197, 94, 0.14)';
    ctx.fill();

    ctx.restore();
  }
}
