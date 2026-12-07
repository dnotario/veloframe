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

// Fast 256-entry u8->fp16 and 65536-entry fp16->f32 LUTs (<0.5ms pack/unpack on Pixel!)
const U8_TO_FP16 = new Uint16Array(256);
for (let i = 0; i < 256; i++) U8_TO_FP16[i] = float32ToFloat16(i / 255);
const FP16_ONE_HALF = float32ToFloat16(0.5);

let _FP16_TO_F32 = null;
function getFp16ToF32Lut() {
  if (!_FP16_TO_F32) {
    _FP16_TO_F32 = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) _FP16_TO_F32[i] = float16ToFloat32(i);
  }
  return _FP16_TO_F32;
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

    this.maxHeight = 480;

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

    const epCandidates = navigator.gpu
      ? [
          { label: 'WEBGPU·NHWC', opts: [{ name: 'webgpu', preferredLayout: 'NHWC' }] },
          { label: 'WEBGPU', opts: ['webgpu'] },
          { label: 'WASM', opts: ['wasm'] },
        ]
      : [{ label: 'WASM', opts: ['wasm'] }];
    let lastErr = null;
    for (const cand of epCandidates) {
      try {
        this.session = await ort.InferenceSession.create(bytes, {
          executionProviders: cand.opts,
          graphOptimizationLevel: 'all',
        });
        this.provider = cand.label;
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
      fixedSize: this.fixedW && this.fixedH ? `${this.fixedW}×${this.fixedH}` : null,
      inputs: this.session.inputNames,
    };
  }

  _inspectSchema() {
    const names = this.session.inputNames || [];
    const outNames = this.session.outputNames || [];
    this.isNeuralFlowModel = outNames.includes('flow') && outNames.includes('mask');

    const metaRaw = this.session.inputMetadata;
    const getMeta = (idx) => {
      if (!metaRaw) return {};
      if (Array.isArray(metaRaw)) return metaRaw[idx] || {};
      return metaRaw[names[idx]] || {};
    };
    const firstMeta = getMeta(0);
    const typeStr = String(firstMeta.type || '').toLowerCase();
    this.isFp16 = typeStr.includes('float16') || typeStr.includes('10');

    const dims = firstMeta.dimensions || firstMeta.shape || [];
    const fh = Number(dims[2]);
    const fw = Number(dims[3]);
    this.fixedH = Number.isFinite(fh) && fh >= 64 ? fh : 0;
    this.fixedW = Number.isFinite(fw) && fw >= 64 ? fw : 0;

    this.timestepShapeMode = 'scalar1'; // 'scalar1' ([1]) | 'scalar4' ([1,1,1,1]) | 'spatial4' ([1,1,H,W])
    this.needsBackwarpGrid = names.includes('backwarp_tenGrid') || names.includes('tenFlow_div');

    if (names.length === 1) {
      const ch = Number(dims[1]) || 6;
      this.inputChannels = ch;
      this.inputSchema = ch >= 7 ? `concat${ch}` : 'concat6';
    } else if (names.length === 2) {
      this.inputSchema = 'pair';
    } else {
      const base = this.needsBackwarpGrid ? 'pair_t_grid' : 'pair_t';
      this.inputSchema = this.isNeuralFlowModel ? `${base}_flow` : base;
      const tMeta = getMeta(2);
      const tDims = tMeta.dimensions || tMeta.shape || [];
      this.timestepRank = tDims.length || 1;
      if (this.timestepRank === 4) {
        const d2 = Number(tDims[2]);
        const d3 = Number(tDims[3]);
        this.timestepShapeMode = d2 === 1 && d3 === 1 ? 'scalar4' : 'spatial4';
      } else {
        this.timestepShapeMode = 'scalar1';
      }
    }
  }

  _getBackwarpGrid(w, h) {
    if (this._cachedGrid && this._cachedGridW === w && this._cachedGridH === h) {
      return this._cachedGrid;
    }
    const plane = w * h;
    const grid = new Float32Array(2 * plane);
    const invW = w > 1 ? 2 / (w - 1) : 0;
    const invH = h > 1 ? 2 / (h - 1) : 0;
    for (let y = 0; y < h; y++) {
      const gy = y * invH - 1;
      const row = y * w;
      for (let x = 0; x < w; x++) {
        grid[row + x] = x * invW - 1;
        grid[plane + row + x] = gy;
      }
    }
    this._cachedGrid = grid;
    this._cachedGridW = w;
    this._cachedGridH = h;
    return grid;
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

  _getOutCanvasForSlot(slotKey, w, h) {
    if (!this._outPool) this._outPool = new Map();
    let entry = this._outPool.get(slotKey);
    if (!entry) {
      const canvas = document.createElement('canvas');
      const ctx = canvas.getContext('2d');
      entry = { canvas, ctx };
      this._outPool.set(slotKey, entry);
    }
    if (entry.canvas.width !== w || entry.canvas.height !== h) {
      entry.canvas.width = w;
      entry.canvas.height = h;
    }
    return entry;
  }

  _getFlowBuffersForSlot(slotKey, w, h) {
    if (!this._flowPool) this._flowPool = new Map();
    let entry = this._flowPool.get(slotKey);
    const needed = w * h * 4;
    if (!entry || entry.flowData.length !== needed) {
      entry = {
        flowData: new Float32Array(needed),
        maskData: new Uint8Array(needed),
      };
      this._flowPool.set(slotKey, entry);
    }
    return entry;
  }

  _getReusableInputBuffers(count, isFp16) {
    const key = `${count}_${isFp16 ? 'f16' : 'f32'}`;
    if (this._inBufKey !== key) {
      const Ctor = isFp16 ? Uint16Array : Float32Array;
      this._inBuf0 = new Ctor(count);
      this._inBuf1 = new Ctor(count);
      this._inBufKey = key;
    }
    return [this._inBuf0, this._inBuf1];
  }

  /**
   * Run RIFE / VeloFlow neural inference on `(prevSource, currSource)` at `alpha`.
   * Returns `{ kind: 'flow', width, height, flowData, maskData, alpha }` for our custom Neural-Flow model,
   * or `{ kind: 'rgb', canvas, alpha }` for standard RGB RIFE `.onnx` files.
   */
  async interpolatePair(prevSource, currSource, alpha = 0.5, slotKey = 'default') {
    if (!this.session || !prevSource || !currSource || this.busy) return null;
    this.busy = true;
    const t0 = performance.now();
    const feeds = {};
    let results = null;

    try {
      const srcW = currSource.videoWidth || currSource.width;
      const srcH = currSource.videoHeight || currSource.height;
      if (!srcW || !srcH) return null;

      let w, h, padW, padH;
      if (this.fixedW && this.fixedH) {
        // Static-folded Turbo model (zero dynamic Shape/Range overhead on WebGPU!)
        w = this.fixedW;
        h = this.fixedH;
        padW = w;
        padH = h;
      } else {
        const scale = Math.min(1, this.maxHeight / Math.max(1, srcH));
        w = Math.max(64, Math.round((srcW * scale) / 2) * 2);
        h = Math.max(64, Math.round((srcH * scale) / 2) * 2);
        padW = Math.ceil(w / 64) * 64;
        padH = Math.ceil(h / 64) * 64;
      }
      const planeSize = padW * padH;

      const d0 = this._extractRgba(prevSource, w, h);
      const d1 = this._extractRgba(currSource, w, h);

      const names = this.session.inputNames;
      if (this.isFp16 && !this.inputSchema.startsWith('concat') && w === padW && h === padH) {
        // Ultra-fast LUT-packed native FP16 path (<0.5ms JS CPU, zero allocation!)
        const [u0, u1] = this._getReusableInputBuffers(3 * planeSize, true);
        const p2 = 2 * planeSize;
        for (let i = 0; i < planeSize; i++) {
          const j = i * 4;
          u0[i] = U8_TO_FP16[d0[j]];
          u0[planeSize + i] = U8_TO_FP16[d0[j + 1]];
          u0[p2 + i] = U8_TO_FP16[d0[j + 2]];
          u1[i] = U8_TO_FP16[d1[j]];
          u1[planeSize + i] = U8_TO_FP16[d1[j + 1]];
          u1[p2 + i] = U8_TO_FP16[d1[j + 2]];
        }
        feeds[names[0]] = new this.ort.Tensor('float16', u0, [1, 3, padH, padW]);
        feeds[names[1]] = new this.ort.Tensor('float16', u1, [1, 3, padH, padW]);
        if (this.inputSchema.startsWith('pair_t') && names[2]) {
          const tVal = Math.abs(alpha - 0.5) < 1e-4 ? FP16_ONE_HALF : float32ToFloat16(alpha);
          if (this.timestepShapeMode === 'scalar4') {
            feeds[names[2]] = new this.ort.Tensor('float16', new Uint16Array([tVal]), [1, 1, 1, 1]);
          } else {
            feeds[names[2]] = new this.ort.Tensor('float16', new Uint16Array([tVal]), [1]);
          }
        }
      } else {
        const fillPlane = (srcRgba, outBuf, chOffset) => {
          const inv255 = 1 / 255;
          for (let y = 0; y < padH; y++) {
            const sy = y < h ? y : h - 1;
            const rowOut = y * padW;
            const rowIn = sy * w;
            for (let x = 0; x < padW; x++) {
              const sx = x < w ? x : w - 1;
              const idxIn = (rowIn + sx) * 4;
              const idxOut = rowOut + x;
              outBuf[chOffset * planeSize + idxOut] = srcRgba[idxIn] * inv255;
              outBuf[(chOffset + 1) * planeSize + idxOut] = srcRgba[idxIn + 1] * inv255;
              outBuf[(chOffset + 2) * planeSize + idxOut] = srcRgba[idxIn + 2] * inv255;
            }
          }
        };

        if (this.inputSchema.startsWith('concat')) {
          const ch = this.inputChannels || 6;
          const buf = new Float32Array(ch * planeSize);
          fillPlane(d0, buf, 0);
          fillPlane(d1, buf, 3);
          if (ch >= 7) buf.fill(alpha, 6 * planeSize, 7 * planeSize);
          feeds[names[0]] = this._makeTensor(buf, [1, ch, padH, padW]);
        } else {
          const [b0, b1] = this._getReusableInputBuffers(3 * planeSize, false);
          fillPlane(d0, b0, 0);
          fillPlane(d1, b1, 0);
          feeds[names[0]] = this._makeTensor(b0, [1, 3, padH, padW]);
          feeds[names[1]] = this._makeTensor(b1, [1, 3, padH, padW]);
          if (this.inputSchema.startsWith('pair_t') && names[2]) {
            if (this.timestepShapeMode === 'scalar4') {
              feeds[names[2]] = this._makeTensor(new Float32Array([alpha]), [1, 1, 1, 1]);
            } else if (this.timestepShapeMode === 'spatial4') {
              const tp = new Float32Array(planeSize);
              tp.fill(alpha);
              feeds[names[2]] = this._makeTensor(tp, [1, 1, padH, padW]);
            } else {
              feeds[names[2]] = this._makeTensor(new Float32Array([alpha]), [1]);
            }
          }
          if (this.needsBackwarpGrid) {
            if (names.includes('tenFlow_div')) {
              feeds.tenFlow_div = this._makeTensor(new Float32Array([(padW - 1) / 2, (padH - 1) / 2]), [2]);
            }
            if (names.includes('backwarp_tenGrid')) {
              feeds.backwarp_tenGrid = this._makeTensor(this._getBackwarpGrid(padW, padH), [1, 2, padH, padW]);
            }
          }
        }
      }

      results = await this.session.run(feeds);

      // Fast Native-Resolution Neural-Flow Path (VeloFlow custom ONNX model!)
      if (this.isNeuralFlowModel) {
        const flowT = results.flow;
        const maskT = results.mask;
        const fRaw = typeof flowT.getData === 'function' ? await flowT.getData() : flowT.data;
        const mRaw = typeof maskT.getData === 'function' ? await maskT.getData() : maskT.data;
        const fDecodeU16 = String(flowT.type || '').includes('float16') && (fRaw instanceof Uint16Array);
        const mDecodeU16 = String(maskT.type || '').includes('float16') && (mRaw instanceof Uint16Array);
        const lut = (fDecodeU16 || mDecodeU16) ? getFp16ToF32Lut() : null;

        const fDims = flowT.dims || [1, 4, padH, padW];
        const outH = fDims[fDims.length - 2] || padH;
        const outW = fDims[fDims.length - 1] || padW;
        const outPlane = outH * outW;
        const cropW = Math.min(w, outW);
        const cropH = Math.min(h, outH);

        const { flowData, maskData } = this._getFlowBuffersForSlot(slotKey, cropW, cropH);
        const sx = srcW / cropW;
        const sy = srcH / cropH;
        const p2 = 2 * outPlane;
        const p3 = 3 * outPlane;

        // Flip Y while packing because WebGL2 ignores UNPACK_FLIP_Y_WEBGL on TypedArrays,
        // and negate dy so flow is directly in WebGL2 UV-up pixel coordinates (+X right, +Y up)!
        if (fDecodeU16 && mDecodeU16) {
          for (let y = 0; y < cropH; y++) {
            const rSrc = y * outW;
            const rDst = (cropH - 1 - y) * cropW;
            for (let x = 0; x < cropW; x++) {
              const i = rSrc + x;
              const j = (rDst + x) * 4;
              flowData[j]     =  lut[fRaw[i]] * sx;
              flowData[j + 1] = -lut[fRaw[outPlane + i]] * sy;
              flowData[j + 2] =  lut[fRaw[p2 + i]] * sx;
              flowData[j + 3] = -lut[fRaw[p3 + i]] * sy;

              const mv = lut[mRaw[i]];
              const mu8 = mv <= 0 ? 0 : mv >= 1 ? 255 : (mv * 255 + 0.5) | 0;
              maskData[j] = mu8;
              maskData[j + 1] = mu8;
              maskData[j + 2] = mu8;
              maskData[j + 3] = 255;
            }
          }
        } else {
          for (let y = 0; y < cropH; y++) {
            const rSrc = y * outW;
            const rDst = (cropH - 1 - y) * cropW;
            for (let x = 0; x < cropW; x++) {
              const i = rSrc + x;
              const j = (rDst + x) * 4;
              flowData[j]     =  (fDecodeU16 ? lut[fRaw[i]] : fRaw[i]) * sx;
              flowData[j + 1] = -(fDecodeU16 ? lut[fRaw[outPlane + i]] : fRaw[outPlane + i]) * sy;
              flowData[j + 2] =  (fDecodeU16 ? lut[fRaw[p2 + i]] : fRaw[p2 + i]) * sx;
              flowData[j + 3] = -(fDecodeU16 ? lut[fRaw[p3 + i]] : fRaw[p3 + i]) * sy;

              const mv = mDecodeU16 ? lut[mRaw[i]] : mRaw[i];
              const mu8 = mv <= 0 ? 0 : mv >= 1 ? 255 : (mv * 255 + 0.5) | 0;
              maskData[j] = mu8;
              maskData[j + 1] = mu8;
              maskData[j + 2] = mu8;
              maskData[j + 3] = 255;
            }
          }
        }
        this.hasOutputFrame = true;
        this.lastInferMs = performance.now() - t0;
        return { kind: 'flow', width: cropW, height: cropH, flowData, maskData, alpha };
      }

      // Standard RGB RIFE fallback path (supports any user-picked RGB RIFE .onnx model!)
      const outTensor = results[this.session.outputNames[0]];
      const outData = typeof outTensor.getData === 'function' ? await outTensor.getData() : outTensor.data;
      const outDecodeU16 = String(outTensor.type || '').includes('float16') && (outData instanceof Uint16Array);
      const lut = outDecodeU16 ? getFp16ToF32Lut() : null;
      const dims = outTensor.dims || [1, 3, padH, padW];
      const outH = dims[dims.length - 2] || padH;
      const outW = dims[dims.length - 1] || padW;
      const outPlane = outH * outW;
      const cropW = Math.min(w, outW);
      const cropH = Math.min(h, outH);

      const { canvas, ctx } = this._getOutCanvasForSlot(slotKey, cropW, cropH);
      const imgData = ctx.createImageData(cropW, cropH);
      const dst = imgData.data;

      for (let y = 0; y < cropH; y++) {
        const rOut = y * outW;
        const rDst = y * cropW;
        for (let x = 0; x < cropW; x++) {
          const i = rOut + x;
          const j = (rDst + x) * 4;
          const r = outDecodeU16 ? lut[outData[i]] : outData[i];
          const g = outDecodeU16 ? lut[outData[outPlane + i]] : outData[outPlane + i];
          const b = outDecodeU16 ? lut[outData[2 * outPlane + i]] : outData[2 * outPlane + i];
          dst[j] = r <= 0 ? 0 : r >= 1 ? 255 : (r * 255 + 0.5) | 0;
          dst[j + 1] = g <= 0 ? 0 : g >= 1 ? 255 : (g * 255 + 0.5) | 0;
          dst[j + 2] = b <= 0 ? 0 : b >= 1 ? 255 : (b * 255 + 0.5) | 0;
          dst[j + 3] = 255;
        }
      }
      ctx.putImageData(imgData, 0, 0);
      this._outCanvas = canvas;
      this.hasOutputFrame = true;
      this.lastInferMs = performance.now() - t0;
      return { kind: 'rgb', canvas, alpha };
    } finally {
      for (const k of Object.keys(feeds)) {
        try { feeds[k]?.dispose?.(); } catch {}
      }
      if (results) {
        for (const k of Object.keys(results)) {
          try { results[k]?.dispose?.(); } catch {}
        }
      }
      this.busy = false;
    }
  }

  /**
   * Run neural inference on the latest captured source frame pair.
   */
  async interpolateLatest(alpha = 0.5, slotKey = 'default') {
    if (!this._hasPrevSnap) return null;
    return this.interpolatePair(this._snapPrev, this._snapCurr, alpha, slotKey);
  }
}
