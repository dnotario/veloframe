/**
 * Real-Time Neural RIFE (IFNet v4.x) Engine via ONNX Runtime Web (WebGPU primary / WASM fallback)
 * Tuned for mobile (Pixel / Android Chrome WebGPU) and desktop GPUs.
 *
 * Supports FP32 and FP16 RIFE v4.x ONNX models across standard schemas:
 *   - concat6: (1, 6, H, W) = [I0, I1]
 *   - concat7: (1, 7, H, W) = [I0, I1, timestep_plane]
 *   - pair:    (img0, img1)
 *   - pair_t:  (img0, img1, timestep) — scalar [1] or spatial [1, 1, H, W]
 */

const ORT_CDN_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/';

// Fast IEEE-754 float32 <-> float16 helpers for FP16 RIFE ONNX models
const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);

function float32ToFloat16(val) {
  _f32[0] = val;
  const x = _u32[0];
  const sign = (x >> 16) & 0x8000;
  const exp = ((x >> 23) & 0xff) - 112;
  const mant = x & 0x7fffff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | (mant >> 13);
}

function float16ToFloat32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function toFloat16Array(f32Arr) {
  const out = new Uint16Array(f32Arr.length);
  for (let i = 0; i < f32Arr.length; i++) out[i] = float32ToFloat16(f32Arr[i]);
  return out;
}

export class RifeOnnxEngine {
  constructor() {
    this.ort = null;
    this.session = null;
    this.provider = 'none';
    this.modelName = '';
    this.inputSchema = 'concat6';
    this.isFp16 = false;
    this.timestepRank = 1;
    this.busy = false;
    this.lastInferMs = 0;
    this.hasOutputFrame = false;

    const isMobile = /Android|iPhone|iPad|Pixel/i.test(navigator.userAgent || '');
    this.maxHeight = isMobile ? 360 : 480;

    // 2-frame snapshot ring so async RIFE inference reads stable source frames
    this._snapPrev = document.createElement('canvas');
    this._snapPrevCtx = this._snapPrev.getContext('2d', { willReadFrequently: true });
    this._snapCurr = document.createElement('canvas');
    this._snapCurrCtx = this._snapCurr.getContext('2d', { willReadFrequently: true });

    this._inCanvas = document.createElement('canvas');
    this._inCtx = this._inCanvas.getContext('2d', { willReadFrequently: true });
    this._outCanvas = document.createElement('canvas');
    this._outCtx = this._outCanvas.getContext('2d');
    this._hasPrevSnap = false;
  }

  get isReady() {
    return Boolean(this.session);
  }

  get outputCanvas() {
    return this._outCanvas;
  }

  setMaxHeight(h) {
    this.maxHeight = Math.max(240, Math.min(1080, Math.round(h)));
  }

  resetSnapshots() {
    this._hasPrevSnap = false;
    this.hasOutputFrame = false;
  }

  /**
   * Capture a new source frame into the 2-frame RIFE snapshot buffer.
   */
  pushSourceSnapshot(source) {
    const sw = source.videoWidth || source.width;
    const sh = source.videoHeight || source.height;
    if (!sw || !sh) return;

    // Swap prev <- curr
    [this._snapPrev, this._snapCurr] = [this._snapCurr, this._snapPrev];
    [this._snapPrevCtx, this._snapCurrCtx] = [this._snapCurrCtx, this._snapPrevCtx];

    if (this._snapCurr.width !== sw || this._snapCurr.height !== sh) {
      this._snapCurr.width = sw;
      this._snapCurr.height = sh;
    }
    this._snapCurrCtx.drawImage(source, 0, 0, sw, sh);

    if (!this._hasPrevSnap) {
      this._snapPrev.width = sw;
      this._snapPrev.height = sh;
      this._snapPrevCtx.drawImage(source, 0, 0, sw, sh);
      this._hasPrevSnap = true;
    }
  }

  async _loadOrtRuntime() {
    if (this.ort) return this.ort;
    if (typeof window !== 'undefined' && window.ort) {
      this.ort = window.ort;
    } else {
      try {
        this.ort = await import('onnxruntime-web/webgpu');
      } catch {
        // Standalone HTML opened in Chrome: dynamically load WebGPU ORT from jsDelivr
        try {
          const cdnUrl = `${ORT_CDN_BASE}ort.webgpu.min.mjs`;
          const mod = await import(/* @vite-ignore */ cdnUrl);
          this.ort = mod.default || mod;
          if (this.ort?.env?.wasm) {
            this.ort.env.wasm.wasmPaths = ORT_CDN_BASE;
          }
        } catch {
          throw new Error(
            'Could not load ONNX Runtime Web (WebGPU). If viewing inside a restricted preview iframe, open the hosted HTTPS app directly in Chrome on your Pixel phone.'
          );
        }
      }
    }
    if (this.ort?.env?.wasm && typeof self !== 'undefined' && !self.crossOriginIsolated) {
      this.ort.env.wasm.numThreads = 1;
    }
    return this.ort;
  }

  /**
   * Load any RIFE v4.x `.onnx` File (e.g. picked from Pixel Downloads), ArrayBuffer, or URL.
   */
  async loadModel(modelSource) {
    const ort = await this._loadOrtRuntime();

    let bytes;
    if (modelSource instanceof File) {
      this.modelName = modelSource.name;
      bytes = new Uint8Array(await modelSource.arrayBuffer());
    } else if (modelSource instanceof ArrayBuffer) {
      this.modelName = 'rife.onnx';
      bytes = new Uint8Array(modelSource);
    } else if (typeof modelSource === 'string') {
      this.modelName = modelSource.split('/').pop() || 'rife.onnx';
      const resp = await fetch(modelSource);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading RIFE model`);
      bytes = new Uint8Array(await resp.arrayBuffer());
    } else {
      throw new Error('Invalid RIFE model input.');
    }

    if (this.session) {
      try { await this.session.release(); } catch {}
      this.session = null;
    }

    const providers = navigator.gpu ? ['webgpu', 'wasm'] : ['wasm'];
    let lastErr = null;
    for (const ep of providers) {
      try {
        this.session = await ort.InferenceSession.create(bytes, {
          executionProviders: [ep],
          graphOptimizationLevel: 'all',
        });
        this.provider = ep.toUpperCase();
        break;
      } catch (err) {
        lastErr = err;
      }
    }
    if (!this.session) {
      throw new Error(`Failed to create RIFE session: ${lastErr?.message || 'unsupported ONNX ops'}`);
    }

    this._inspectSchema();
    this.hasOutputFrame = false;
    return {
      modelName: this.modelName,
      provider: this.provider,
      schema: this.inputSchema,
      dtype: this.isFp16 ? 'FP16' : 'FP32',
      inputs: this.session.inputNames,
    };
  }

  _inspectSchema() {
    const names = this.session.inputNames || [];
    const metaMap = this.session.inputMetadata || {};
    const firstMeta = metaMap[names[0]] || {};
    const typeStr = String(firstMeta.type || '').toLowerCase();
    this.isFp16 = typeStr.includes('float16') || typeStr.includes('10');

    const dims = firstMeta.dimensions || firstMeta.shape || [];
    if (names.length === 1) {
      const ch = Number(dims[1]) || 6;
      this.inputChannels = ch;
      this.inputSchema = ch >= 7 ? `concat${ch}` : 'concat6';
    } else if (names.length === 2) {
      this.inputSchema = 'pair';
    } else {
      this.inputSchema = 'pair_t';
      const tMeta = metaMap[names[2]] || {};
      const tDims = tMeta.dimensions || tMeta.shape || [];
      this.timestepRank = tDims.length || 1;
    }
  }

  _makeTensor(f32Arr, dims) {
    if (this.isFp16) {
      return new this.ort.Tensor('float16', toFloat16Array(f32Arr), dims);
    }
    return new this.ort.Tensor('float32', f32Arr, dims);
  }

  _extractRgba(canvas, w, h) {
    if (this._inCanvas.width !== w || this._inCanvas.height !== h) {
      this._inCanvas.width = w;
      this._inCanvas.height = h;
    }
    this._inCtx.drawImage(canvas, 0, 0, w, h);
    return this._inCtx.getImageData(0, 0, w, h).data;
  }

  /**
   * Run RIFE neural interpolation on the latest captured source frame pair.
   * Returns `this._outCanvas` when complete, or `null` if busy/unready.
   */
  async interpolateLatest(alpha = 0.5) {
    if (!this.session || !this._hasPrevSnap || this.busy) return null;
    this.busy = true;
    const t0 = performance.now();

    try {
      const srcW = this._snapCurr.width;
      const srcH = this._snapCurr.height;
      const scale = Math.min(1, this.maxHeight / Math.max(1, srcH));
      const w = Math.max(64, Math.round(srcW * scale));
      const h = Math.max(64, Math.round(srcH * scale));
      const padW = Math.ceil(w / 64) * 64;
      const padH = Math.ceil(h / 64) * 64;
      const planeSize = padW * padH;

      const d0 = this._extractRgba(this._snapPrev, w, h);
      const d1 = this._extractRgba(this._snapCurr, w, h);

      const fillPlane = (srcRgba, outBuf, chOffset) => {
        for (let y = 0; y < padH; y++) {
          const sy = Math.min(y, h - 1);
          const rowOut = y * padW;
          const rowIn = sy * w;
          for (let x = 0; x < padW; x++) {
            const sx = Math.min(x, w - 1);
            const idxIn = (rowIn + sx) * 4;
            const idxOut = rowOut + x;
            outBuf[chOffset * planeSize + idxOut] = srcRgba[idxIn] / 255;
            outBuf[(chOffset + 1) * planeSize + idxOut] = srcRgba[idxIn + 1] / 255;
            outBuf[(chOffset + 2) * planeSize + idxOut] = srcRgba[idxIn + 2] / 255;
          }
        }
      };

      const feeds = {};
      const names = this.session.inputNames;
      if (this.inputSchema.startsWith('concat')) {
        const ch = this.inputChannels || 6;
        const buf = new Float32Array(ch * planeSize);
        fillPlane(d0, buf, 0);
        fillPlane(d1, buf, 3);
        if (ch >= 7) buf.fill(alpha, 6 * planeSize, 7 * planeSize);
        feeds[names[0]] = this._makeTensor(buf, [1, ch, padH, padW]);
      } else {
        const b0 = new Float32Array(3 * planeSize);
        const b1 = new Float32Array(3 * planeSize);
        fillPlane(d0, b0, 0);
        fillPlane(d1, b1, 0);
        feeds[names[0]] = this._makeTensor(b0, [1, 3, padH, padW]);
        feeds[names[1]] = this._makeTensor(b1, [1, 3, padH, padW]);
        if (this.inputSchema === 'pair_t' && names[2]) {
          if (this.timestepRank === 4) {
            const tp = new Float32Array(planeSize);
            tp.fill(alpha);
            feeds[names[2]] = this._makeTensor(tp, [1, 1, padH, padW]);
          } else {
            feeds[names[2]] = this._makeTensor(new Float32Array([alpha]), [1]);
          }
        }
      }

      const results = await this.session.run(feeds);
      const outTensor = results[this.session.outputNames[0]];
      const outData = outTensor.data;
      const outIsFp16 = String(outTensor.type || '').includes('float16');

      if (this._outCanvas.width !== w || this._outCanvas.height !== h) {
        this._outCanvas.width = w;
        this._outCanvas.height = h;
      }
      const imgData = this._outCtx.createImageData(w, h);
      const dst = imgData.data;

      for (let y = 0; y < h; y++) {
        const rOut = y * padW;
        const rDst = y * w;
        for (let x = 0; x < w; x++) {
          const i = rOut + x;
          const j = (rDst + x) * 4;
          const r = outIsFp16 ? float16ToFloat32(outData[i]) : outData[i];
          const g = outIsFp16 ? float16ToFloat32(outData[planeSize + i]) : outData[planeSize + i];
          const b = outIsFp16 ? float16ToFloat32(outData[2 * planeSize + i]) : outData[2 * planeSize + i];
          dst[j] = Math.max(0, Math.min(255, Math.round(r * 255)));
          dst[j + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
          dst[j + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
          dst[j + 3] = 255;
        }
      }
      this._outCtx.putImageData(imgData, 0, 0);
      this.hasOutputFrame = true;
      this.lastInferMs = performance.now() - t0;
      return this._outCanvas;
    } finally {
      this.busy = false;
    }
  }
}
