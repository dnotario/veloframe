import {
  FULLSCREEN_VERT,
  PYRAMID_DOWN_FRAG,
  STATIC_MASK_FRAG,
  SCENE_DIFF_FRAG,
  makeFlowSearchFrag,
  makeFlowPropFrag,
  makeFlowFilterFrag,
  makeOcclusionFrag,
  makeSplatMidVert,
  makeSplatMidFrag,
  makeSplatHfillFrag,
  makeTelemetryGridFrag,
  makeTileReduceFrag,
  NEURAL_TILE_REFINE_FRAG,
  makeSynthesizeFrag,
} from './shaders.js';

export const INTERP_MODES = {
  original: 0,
  blend: 1,
  dense: 2,
  uiAware: 3,
  rife: 4,
};

export const VIEW_LAYOUTS = {
  split: 0,
  full: 1,
  sideBySide: 2,
};

export const OVERLAY_MODES = {
  none: 0,
  vectors: 1,
  heatmap: 2,
  hudMask: 3,
  occlusion: 4,
};

export class UpscalerEngine {
  /**
   * @param {HTMLCanvasElement} canvas
   */
  constructor(canvas) {
    this.canvas = canvas;
    /** @type {WebGL2RenderingContext | null} */
    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true, // enables instant PNG snapshot & MediaRecorder stability
    });
    if (!gl) {
      throw new Error('WebGL2 is required for GPU-accelerated frame interpolation.');
    }
    this.gl = gl;

    this.useFloatFlow = this._probeFloatFboSupport();
    this.width = 0;
    this.height = 0;
    this.hasPrevFrame = false;
    this.hasCurrFrame = false;
    this.framePairCount = 0;
    this.flowPairId = -1;
    this._splatPairId = -1;
    this._splatAlphaKey = -1;
    this.hasMidFlow = false;

    // Telemetry state
    this.telemetry = {
      gpuFlowMs: 0,
      gpuSynthMs: 0,
      sceneMAD: 0,
      changedBlockRatio: 0,
      isSceneCut: false,
      sceneCutCount: 0,
      meanMotionPx: 0,
      hudCoveragePct: 0,
      occlusionPct: 0,
      useFloatFlow: this.useFloatFlow,
      gpuRenderer: this._getRendererInfo(),
    };

    // Configurable algorithm parameters
    this.params = {
      staticThresh: 0.018,
      staticLockStrength: 1.0,
      sceneCutThreshold: 0.065,
      sharpness: 0.40,
      searchRadius: 2,
      leftMode: INTERP_MODES.original,
      rightMode: INTERP_MODES.uiAware,
      viewLayout: VIEW_LAYOUTS.split,
      splitPos: 0.5,
      overlayMode: OVERLAY_MODES.none,
      loupeEnabled: false,
      loupePos: [0.5, 0.5],
      computeDenseBaseline: false,
    };

    this._sceneReadBuf = new Uint8Array(16 * 9 * 4);
    this._statsReadBuf = new Uint8Array(16 * 9 * 4);

    this.vao = gl.createVertexArray();
    this._initPrograms();
    this._initSmallFbos();
    this.resize(1280, 720);
  }

  _getRendererInfo() {
    const gl = this.gl;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (ext) {
      return gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || 'WebGL2 GPU';
    }
    return gl.getParameter(gl.RENDERER) || 'WebGL2 GPU';
  }

  _probeFloatFboSupport() {
    const gl = this.gl;
    const ext = gl.getExtension('EXT_color_buffer_float');
    if (!ext) return false;

    const tex = gl.createTexture();
    const fbo = gl.createFramebuffer();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 4, 4, 0, gl.RGBA, gl.HALF_FLOAT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(tex);
    return status === gl.FRAMEBUFFER_COMPLETE;
  }

  _compileShader(type, source) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`Shader compile error:\n${log}`);
    }
    return shader;
  }

  _createProgram(fragSource, vertSource = FULLSCREEN_VERT) {
    const gl = this.gl;
    const vs = this._compileShader(gl.VERTEX_SHADER, vertSource);
    const fs = this._compileShader(gl.FRAGMENT_SHADER, fragSource);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error(`Program link error:\n${log}`);
    }
    const uniforms = {};
    const count = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < count; i++) {
      const info = gl.getActiveUniform(prog, i);
      if (info) {
        uniforms[info.name] = gl.getUniformLocation(prog, info.name);
      }
    }
    return { program: prog, uniforms };
  }

  _initPrograms() {
    this.progPyramid = this._createProgram(PYRAMID_DOWN_FRAG);
    this.progStaticMask = this._createProgram(STATIC_MASK_FRAG);
    this.progSceneDiff = this._createProgram(SCENE_DIFF_FRAG);
    this.progFlowSearch = this._createProgram(makeFlowSearchFrag(this.useFloatFlow));
    this.progFlowProp = this._createProgram(makeFlowPropFrag(this.useFloatFlow));
    this.progFlowFilter = this._createProgram(makeFlowFilterFrag(this.useFloatFlow));
    this.progOcclusion = this._createProgram(makeOcclusionFrag(this.useFloatFlow));
    this.progSplatMid = this._createProgram(
      makeSplatMidFrag(this.useFloatFlow),
      makeSplatMidVert(this.useFloatFlow)
    );
    this.progSplatHfill = this._createProgram(makeSplatHfillFrag(this.useFloatFlow));
    this.progTelemetry = this._createProgram(makeTelemetryGridFrag(this.useFloatFlow));
    this.progTileReduce = this._createProgram(makeTileReduceFrag(this.useFloatFlow));
    this.progTileRefine = this._createProgram(NEURAL_TILE_REFINE_FRAG);
    this.progSynthesize = this._createProgram(makeSynthesizeFrag(this.useFloatFlow));
  }

  _createRenderTarget(w, h, isFloat = false, nearest = false, withDepth = false) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const internalFormat = isFloat && this.useFloatFlow ? gl.RGBA16F : gl.RGBA8;
    const type = isFloat && this.useFloatFlow ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, gl.RGBA, type, null);
    const filt = nearest ? gl.NEAREST : gl.LINEAR;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filt);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filt);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

    let depthRb = null;
    if (withDepth) {
      depthRb = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
      gl.bindRenderbuffer(gl.RENDERBUFFER, null);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    return { tex, fbo, depthRb, width: w, height: h };
  }

  _destroyRenderTarget(rt) {
    if (!rt) return;
    const gl = this.gl;
    if (rt.depthRb) gl.deleteRenderbuffer(rt.depthRb);
    if (rt.fbo) gl.deleteFramebuffer(rt.fbo);
    if (rt.tex) gl.deleteTexture(rt.tex);
  }

  _initSmallFbos() {
    this.rtSceneDiff = this._createRenderTarget(16, 9, false);
    this.rtTelemetry = this._createRenderTarget(16, 9, false);
    this.texRife = this._createSourceTexture(16, 16);
    this.texNeuralFlow = this._createFloatTexture(16, 16);
    this.texNeuralMask = this._createR8Texture(16, 16);
    this._nfTexW = 16;
    this._nfTexH = 16;
    this.hasRifeTexture = false;
    this.hasNeuralFlow = false;
    this.rifePairId = -1;
    this.rifeAlpha = -1;
  }

  _createR8Texture(w, h) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  _createFloatTexture(w, h) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (this.useFloatFlow) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.FLOAT, null);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  /**
   * Upload a neural RIFE RGB synthesized canvas to the GPU (legacy RGB RIFE `.onnx` models).
   */
  uploadRifeFrame(canvas, pairId = this.framePairCount, alpha = 0.5) {
    if (!canvas || !canvas.width || !canvas.height) return;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.texRife);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
    this.hasRifeTexture = true;
    this.hasNeuralFlow = false;
    this.rifePairId = pairId;
    this.rifeAlpha = alpha;
  }

  /**
   * Upload our custom VeloFlow neural bidirectional flow + occlusion mask and run the
   * sub-millisecond GPU Tile-Coherent Rigid-Block Refinement passes (~0.3ms on GPU!).
   */
  uploadNeuralFlow(payload, pairId = this.framePairCount, alpha = 0.5) {
    if (!payload || !payload.flowData || !payload.maskData || !this.useFloatFlow) return;
    const gl = this.gl;
    const { width, height, flowData, maskData } = payload;

    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const sameSize = this._nfTexW === width && this._nfTexH === height;

    gl.bindTexture(gl.TEXTURE_2D, this.texNeuralFlow);
    if (sameSize) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.FLOAT, flowData);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, width, height, 0, gl.RGBA, gl.FLOAT, flowData);
    }

    gl.bindTexture(gl.TEXTURE_2D, this.texNeuralMask);
    if (sameSize) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RED, gl.UNSIGNED_BYTE, maskData);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, width, height, 0, gl.RED, gl.UNSIGNED_BYTE, maskData);
      this._nfTexW = width;
      this._nfTexH = height;
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);

    // Run GPU Tile-Coherent Refinement on tiny ~54x30 tile FBOs
    const tileUvX = 1.0 / this.rtTileFlowA.width;
    const tileUvY = 1.0 / this.rtTileFlowA.height;

    // Pass 1: Reduce neural flow over each 24x24 tile to robust 9-tap vector median
    gl.useProgram(this.progTileReduce.program);
    this._bindTex(0, this.texNeuralFlow, this.progTileReduce.uniforms.uFlowSrc);
    gl.uniform2f(this.progTileReduce.uniforms.uTileUvSize, tileUvX, tileUvY);
    gl.uniform1i(this.progTileReduce.uniforms.uInputMode, 0);
    this._drawFullscreen(this.rtTileFlowA);

    // Pass 2 & 3: Neighbor tile propagation (stride 2 jumps static HUD overlays, stride 1 refines)
    gl.useProgram(this.progTileRefine.program);
    const ur = this.progTileRefine.uniforms;
    this._bindTex(1, this.texPrev, ur.uPrev);
    this._bindTex(2, this.texCurr, ur.uCurr);
    gl.uniform2f(ur.uResolution, this.width, this.height);
    gl.uniform2f(ur.uTileUvSize, tileUvX, tileUvY);
    gl.uniform1f(ur.uAlpha, alpha);

    gl.uniform1i(ur.uPass, 0);
    gl.uniform1f(ur.uStride, 2.0);
    this._bindTex(0, this.rtTileFlowA.tex, ur.uTileFlow);
    this._drawFullscreen(this.rtTileFlowB);

    gl.uniform1f(ur.uStride, 1.0);
    this._bindTex(0, this.rtTileFlowB.tex, ur.uTileFlow);
    this._drawFullscreen(this.rtTileFlowA);

    // Pass 4: Coarse-to-fine velocity diamond snap (+-4, 2, 1, 0.5, 0.25 full-res px)
    gl.uniform1i(ur.uPass, 1);
    gl.uniform1f(ur.uStride, 1.0);
    this._bindTex(0, this.rtTileFlowA.tex, ur.uTileFlow);
    this._drawFullscreen(this.rtTileFlowB);

    this.hasNeuralFlow = true;
    this.hasRifeTexture = false;
    this.rifePairId = pairId;
    this.rifeAlpha = alpha;
  }

  clearRifeFrame() {
    this.hasRifeTexture = false;
    this.hasNeuralFlow = false;
    this.rifePairId = -1;
    this.rifeAlpha = -1;
  }

  _destroySizedResources() {
    const gl = this.gl;
    if (this.texPrev) gl.deleteTexture(this.texPrev);
    if (this.texCurr) gl.deleteTexture(this.texCurr);

    const groups = [
      this.pyrPrev,
      this.pyrCurr,
      this.flowFwdLevels,
      this.flowBwdLevels,
      this.flowScratchLevels,
    ];
    for (const grp of groups) {
      if (grp) grp.forEach((rt) => this._destroyRenderTarget(rt));
    }

    this._destroyRenderTarget(this.rtMaskPrev);
    this._destroyRenderTarget(this.rtMaskCurr);
    this._destroyRenderTarget(this.rtFlowFwdFiltered);
    this._destroyRenderTarget(this.rtFlowBwdFiltered);
    this._destroyRenderTarget(this.rtFlowDenseFwd);
    this._destroyRenderTarget(this.rtFlowDenseBwd);
    this._destroyRenderTarget(this.rtOcclusion);
    this._destroyRenderTarget(this.rtMidSplat);
    this._destroyRenderTarget(this.rtMidTemp);
    this._destroyRenderTarget(this.rtMidFlow);
    this._destroyRenderTarget(this.rtQFlowFwdFiltered);
    this._destroyRenderTarget(this.rtQFlowBwdFiltered);
    this._destroyRenderTarget(this.rtQOcclusion);
    this._destroyRenderTarget(this.rtQMidSplat);
    this._destroyRenderTarget(this.rtQMidTemp);
    this._destroyRenderTarget(this.rtQMidFlow);
    this._destroyRenderTarget(this.rtTileFlowA);
    this._destroyRenderTarget(this.rtTileFlowB);
    this._destroyRenderTarget(this.rtMemcTileA);
    this._destroyRenderTarget(this.rtMemcTileB);
  }

  _createSourceTexture(w, h) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  resize(width, height) {
    const w = Math.max(64, Math.round(width));
    const h = Math.max(64, Math.round(height));
    if (w === this.width && h === this.height) return;

    this._destroySizedResources();
    this.width = w;
    this.height = h;
    this.canvas.width = w;
    this.canvas.height = h;

    this.texPrev = this._createSourceTexture(w, h);
    this.texCurr = this._createSourceTexture(w, h);

    // 4-level image pyramid: 1/2, 1/4, 1/8, 1/16
    this.pyrDims = [];
    let pw = w;
    let ph = h;
    for (let i = 0; i < 4; i++) {
      pw = Math.max(16, Math.round(pw / 2));
      ph = Math.max(16, Math.round(ph / 2));
      this.pyrDims.push([pw, ph]);
    }

    this.pyrPrev = this.pyrDims.map(([lw, lh]) => this._createRenderTarget(lw, lh, false));
    this.pyrCurr = this.pyrDims.map(([lw, lh]) => this._createRenderTarget(lw, lh, false));

    this.flowFwdLevels = this.pyrDims.map(([lw, lh]) => this._createRenderTarget(lw, lh, true));
    this.flowBwdLevels = this.pyrDims.map(([lw, lh]) => this._createRenderTarget(lw, lh, true));
    this.flowScratchLevels = this.pyrDims.map(([lw, lh]) => this._createRenderTarget(lw, lh, true));

    const [f1w, f1h] = this.pyrDims[0]; // 1/2 resolution (Balanced M5 / Wide M0)
    this.rtFlowFwdFiltered = this._createRenderTarget(f1w, f1h, true);
    this.rtFlowBwdFiltered = this._createRenderTarget(f1w, f1h, true);
    this.rtFlowDenseFwd = this._createRenderTarget(f1w, f1h, true);
    this.rtFlowDenseBwd = this._createRenderTarget(f1w, f1h, true);
    this.rtOcclusion = this._createRenderTarget(f1w, f1h, false);
    this.rtMidSplat = this._createRenderTarget(f1w, f1h, true, false, true);
    this.rtMidTemp = this._createRenderTarget(f1w, f1h, true);
    this.rtMidFlow = this._createRenderTarget(f1w, f1h, true);

    const [qW, qH] = this.pyrDims[1]; // 1/4 resolution (Fast M3 = 18x fewer fetches -> ~1.5ms Pixel!)
    this.rtQFlowFwdFiltered = this._createRenderTarget(qW, qH, true);
    this.rtQFlowBwdFiltered = this._createRenderTarget(qW, qH, true);
    this.rtQOcclusion = this._createRenderTarget(qW, qH, false);
    this.rtQMidSplat = this._createRenderTarget(qW, qH, true, false, true);
    this.rtQMidTemp = this._createRenderTarget(qW, qH, true);
    this.rtQMidFlow = this._createRenderTarget(qW, qH, true);

    // 24px Tile-Coherent Rigid-Block ping-pong FBOs (~53x30 at 720p, NEAREST for crisp tile boundaries)
    const tileW = Math.max(8, Math.round(w / 24));
    const tileH = Math.max(6, Math.round(h / 24));
    this.rtTileFlowA = this._createRenderTarget(tileW, tileH, true, true);
    this.rtTileFlowB = this._createRenderTarget(tileW, tileH, true, true);
    this.rtMemcTileA = this._createRenderTarget(tileW, tileH, true, true);
    this.rtMemcTileB = this._createRenderTarget(tileW, tileH, true, true);

    // Full-res static HUD mask ping-pong buffers
    this.rtMaskPrev = this._createRenderTarget(w, h, false);
    this.rtMaskCurr = this._createRenderTarget(w, h, false);

    this.activeFlowScale = 2.0;
    this.resetTemporalState();
  }

  resetTemporalState() {
    this.hasPrevFrame = false;
    this.hasCurrFrame = false;
    this.framePairCount = 0;
    this.flowPairId = -1;
    this._splatPairId = -1;
    this._splatAlphaKey = -1;
    this.hasMidFlow = false;
    this.clearRifeFrame();
    this.telemetry.isSceneCut = false;
    this.telemetry.sceneMAD = 0;
    this.telemetry.meanMotionPx = 0;
    this.telemetry.hudCoveragePct = 0;
    this.telemetry.occlusionPct = 0;

    const gl = this.gl;
    for (const rt of [this.rtMaskPrev, this.rtMaskCurr, this.rtOcclusion, this.rtQOcclusion, this.rtMidFlow, this.rtQMidFlow]) {
      if (!rt) continue;
      gl.bindFramebuffer(gl.FRAMEBUFFER, rt.fbo);
      gl.viewport(0, 0, rt.width, rt.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    const zeroFlow = this.useFloatFlow ? 0.0 : 0.5;
    for (const rt of [
      this.rtFlowFwdFiltered,
      this.rtFlowBwdFiltered,
      this.rtQFlowFwdFiltered,
      this.rtQFlowBwdFiltered,
      this.rtMemcTileA,
      this.rtMemcTileB,
    ]) {
      if (!rt) continue;
      gl.bindFramebuffer(gl.FRAMEBUFFER, rt.fbo);
      gl.viewport(0, 0, rt.width, rt.height);
      gl.clearColor(zeroFlow, zeroFlow, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  _bindTex(unit, tex, loc) {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (loc !== undefined && loc !== null) gl.uniform1i(loc, unit);
  }

  _drawFullscreen(targetRt) {
    const gl = this.gl;
    if (targetRt) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, targetRt.fbo);
      gl.viewport(0, 0, targetRt.width, targetRt.height);
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.width, this.height);
    }
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _buildPyramid(srcTex, pyrTargets) {
    const gl = this.gl;
    gl.useProgram(this.progPyramid.program);
    const u = this.progPyramid.uniforms;

    let inTex = srcTex;
    let inW = this.width;
    let inH = this.height;

    for (let i = 0; i < pyrTargets.length; i++) {
      const dst = pyrTargets[i];
      this._bindTex(0, inTex, u.uSrc);
      gl.uniform2f(u.uSrcTexelSize, 1.0 / inW, 1.0 / inH);
      this._drawFullscreen(dst);
      inTex = dst.tex;
      inW = dst.width;
      inH = dst.height;
    }
  }

  _runFlowFilter(inFlowRt, guideRt, outRt, edgeAware, staticLockStrength, tightBilateral = true) {
    const gl = this.gl;
    gl.useProgram(this.progFlowFilter.program);
    const u = this.progFlowFilter.uniforms;

    this._bindTex(0, inFlowRt.tex, u.uFlow);
    this._bindTex(1, guideRt.tex, u.uGuideImg);
    this._bindTex(2, this.rtMaskCurr.tex, u.uStaticMask);
    gl.uniform2f(u.uTexelSize, 1.0 / inFlowRt.width, 1.0 / inFlowRt.height);
    gl.uniform1f(u.uEdgeAware, edgeAware ? 1.0 : 0.0);
    gl.uniform1i(u.uTightBilateral, tightBilateral ? 1 : 0);
    gl.uniform1f(u.uStaticLockStrength, staticLockStrength);

    this._drawFullscreen(outRt);
  }

  /**
   * Un-collapsible Asymmetric PatchMatch Coarse-to-Fine Directional Flow (Hoisted-A 9-tap):
   *  - Fast (sr=1):     stops at lvl 1 (1/4 res, 320x180) — 18x fewer fetches (~1.5ms Pixel, +3.08 VeloScore!)
   *  - Balanced (sr=2): M5 Lean lvl 0 (640x360) — 4.3x fewer fetches (~3.5-5ms Pixel, +3.82 VeloScore!)
   *  - Wide (sr=3):     M0 Full 7x7 + 2-pass 8-dir @ all levels (+3.88 Hard-3 / +4.76 All-8 VeloScore!)
   */
  _runDirectionalFlow(pyrA, pyrB, flowLevels, outFilteredRt, staticLockStrength, minLvl = 0) {
    const gl = this.gl;
    const uSearch = this.progFlowSearch.uniforms;
    const uProp = this.progFlowProp.uniforms;
    const sr = this.params.searchRadius;

    let coarseRt = null;
    let rawFineRt = flowLevels[minLvl];

    for (let lvl = pyrA.length - 1; lvl >= minLvl; lvl--) {
      const srcA = pyrA[lvl];
      const srcB = pyrB[lvl];
      let curRt = flowLevels[lvl];
      let altRt = this.flowScratchLevels[lvl];
      const hasCoarse = coarseRt ? 1 : 0;
      const isFinest = lvl === minLvl;
      const leanFine = lvl === 0 && sr === 2 ? 1 : 0;

      // Step 1: Coarse-to-fine asymmetric search + parabolic sub-pixel polish
      gl.useProgram(this.progFlowSearch.program);
      this._bindTex(0, srcA.tex, uSearch.uSrcA);
      this._bindTex(1, srcB.tex, uSearch.uSrcB);
      this._bindTex(2, hasCoarse ? coarseRt.tex : srcA.tex, uSearch.uCoarseFlow);
      this._bindTex(3, this.rtMaskCurr.tex, uSearch.uStaticMask);
      gl.uniform2f(uSearch.uTexelSize, 1.0 / srcA.width, 1.0 / srcA.height);
      if (hasCoarse) {
        gl.uniform2f(uSearch.uCoarseTexelSize, 1.0 / coarseRt.width, 1.0 / coarseRt.height);
      } else {
        gl.uniform2f(uSearch.uCoarseTexelSize, 1.0 / srcA.width, 1.0 / srcA.height);
      }
      gl.uniform1i(uSearch.uHasCoarse, hasCoarse);
      gl.uniform1i(uSearch.uSearchRadius, sr);
      gl.uniform1i(uSearch.uIsFineLevel, isFinest ? 1 : 0);
      gl.uniform1i(uSearch.uLeanMode, leanFine);
      gl.uniform1f(uSearch.uStaticLockStrength, staticLockStrength);
      this._drawFullscreen(curRt);

      // Step 2: HUD-Guarded PatchMatch spatial propagation
      const strides = leanFine ? [2.0] : [3.0, 1.0];
      const numDirs = leanFine ? 4 : 8;

      gl.useProgram(this.progFlowProp.program);
      this._bindTex(0, srcA.tex, uProp.uSrcA);
      this._bindTex(1, srcB.tex, uProp.uSrcB);
      this._bindTex(3, this.rtMaskCurr.tex, uProp.uStaticMask);
      gl.uniform2f(uProp.uTexelSize, 1.0 / srcA.width, 1.0 / srcA.height);
      gl.uniform1i(uProp.uNumDirs, numDirs);
      gl.uniform1f(uProp.uStaticLockStrength, staticLockStrength);

      for (let p = 0; p < strides.length; p++) {
        this._bindTex(2, curRt.tex, uProp.uFlowIn);
        gl.uniform1f(uProp.uStride, strides[p]);
        this._drawFullscreen(altRt);
        const tmp = curRt;
        curRt = altRt;
        altRt = tmp;
      }

      // Step 3: Per-level outlier suppression (median for coarse, tight bilateral for finest)
      if (!isFinest) {
        this._runFlowFilter(curRt, srcA, altRt, true, staticLockStrength, false);
        coarseRt = altRt;
      } else {
        rawFineRt = curRt;
        this._runFlowFilter(curRt, srcA, outFilteredRt, true, staticLockStrength, true);
      }
    }

    return rawFineRt;
  }

  /**
   * Hardware Z-Buffered Edge-Prioritized Forward+Backward Midpoint Splat (gl.POINTS)
   * + 3-Pass Disoccluded Hole-Fill + Stride-2 Vector Median + 24px 5x5 Tile-Coherent Refiner!
   */
  _runMidpointSplatAndTiles(alpha) {
    if (!this.hasCurrFrame || this.telemetry.isSceneCut || this.flowPairId !== this.framePairCount) {
      return;
    }

    const isQuarter = this.activeFlowScale > 3.0;
    const splatAlpha = isQuarter ? 0.5 : Math.max(0.02, Math.min(0.98, alpha));
    const alphaKey = Math.round(splatAlpha * 200);
    if (this._splatPairId === this.framePairCount && this._splatAlphaKey === alphaKey && this.hasMidFlow) {
      return;
    }

    const gl = this.gl;
    const rtFwd = isQuarter ? this.rtQFlowFwdFiltered : this.rtFlowFwdFiltered;
    const rtBwd = isQuarter ? this.rtQFlowBwdFiltered : this.rtFlowBwdFiltered;
    const rtOcc = isQuarter ? this.rtQOcclusion : this.rtOcclusion;
    const rtSplat = isQuarter ? this.rtQMidSplat : this.rtMidSplat;
    const rtTemp = isQuarter ? this.rtQMidTemp : this.rtMidTemp;
    const rtMidOut = isQuarter ? this.rtQMidFlow : this.rtMidFlow;
    const pyrIdx = isQuarter ? 1 : 0;

    const fW = rtSplat.width;
    const fH = rtSplat.height;

    // 1. Hardware Z-Buffered 2x2 Forward + Backward Point Splat (gl.POINTS + DEPTH_TEST)
    gl.bindFramebuffer(gl.FRAMEBUFFER, rtSplat.fbo);
    gl.viewport(0, 0, fW, fH);
    gl.clearColor(0, 0, 0, 0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.depthMask(true);

    gl.useProgram(this.progSplatMid.program);
    const us = this.progSplatMid.uniforms;
    gl.uniform2i(us.uFlowDim, fW, fH);
    gl.uniform1f(us.uAlpha, splatAlpha);
    this._bindTex(1, rtOcc.tex, us.uOcclusion);
    gl.bindVertexArray(this.vao);

    // Forward splat: I0 -> t = alpha
    gl.uniform1i(us.uDir, 0);
    this._bindTex(0, rtFwd.tex, us.uFlow);
    this._bindTex(2, this.pyrPrev[pyrIdx].tex, us.uGuideImg);
    gl.drawArrays(gl.POINTS, 0, fW * fH);

    // Backward splat: I1 -> t = alpha
    gl.uniform1i(us.uDir, 1);
    this._bindTex(0, rtBwd.tex, us.uFlow);
    this._bindTex(2, this.pyrCurr[pyrIdx].tex, us.uGuideImg);
    gl.drawArrays(gl.POINTS, 0, fW * fH);

    gl.disable(gl.DEPTH_TEST);

    // 2. 3-Pass Disoccluded Hole-Fill (smallest-magnitude valid neighbor = true background!)
    gl.useProgram(this.progSplatHfill.program);
    const uh = this.progSplatHfill.uniforms;
    this._bindTex(1, rtFwd.tex, uh.uFlowFwd);
    this._bindTex(2, rtBwd.tex, uh.uFlowBwd);
    gl.uniform2f(uh.uTexelSize, 1.0 / fW, 1.0 / fH);

    this._bindTex(0, rtSplat.tex, uh.uSplatIn);
    gl.uniform1f(uh.uStride, 2.0);
    gl.uniform1i(uh.uIsLastPass, 0);
    this._drawFullscreen(rtTemp);

    this._bindTex(0, rtTemp.tex, uh.uSplatIn);
    gl.uniform1f(uh.uStride, 1.0);
    gl.uniform1i(uh.uIsLastPass, 0);
    this._drawFullscreen(rtSplat);

    this._bindTex(0, rtSplat.tex, uh.uSplatIn);
    gl.uniform1f(uh.uStride, 1.0);
    gl.uniform1i(uh.uIsLastPass, 1);
    this._drawFullscreen(rtTemp);

    // 3. Stride-2 3x3 Vector Median (removes single-pixel splat speckles without blurring edges)
    this._runFlowFilter(
      rtTemp,
      this.pyrPrev[pyrIdx],
      rtMidOut,
      true,
      this.params.staticLockStrength,
      false
    );

    // 4. 24px Tile-Coherent Rigid-Block Refiner (~53x30 tile FBOs, <0.15ms!)
    const tileUvX = 1.0 / this.rtMemcTileA.width;
    const tileUvY = 1.0 / this.rtMemcTileA.height;

    gl.useProgram(this.progTileReduce.program);
    this._bindTex(0, rtMidOut.tex, this.progTileReduce.uniforms.uFlowSrc);
    gl.uniform2f(this.progTileReduce.uniforms.uTileUvSize, tileUvX, tileUvY);
    gl.uniform1i(this.progTileReduce.uniforms.uInputMode, 1);
    gl.uniform1f(this.progTileReduce.uniforms.uFlowScale, this.activeFlowScale);
    this._drawFullscreen(this.rtMemcTileA);

    gl.useProgram(this.progTileRefine.program);
    const ur = this.progTileRefine.uniforms;
    this._bindTex(1, this.texPrev, ur.uPrev);
    this._bindTex(2, this.texCurr, ur.uCurr);
    gl.uniform2f(ur.uResolution, this.width, this.height);
    gl.uniform2f(ur.uTileUvSize, tileUvX, tileUvY);
    gl.uniform1f(ur.uAlpha, splatAlpha);

    // 3-pass neighbor propagation: stride 2 (HUD-jump) -> stride 1 -> stride 1
    gl.uniform1i(ur.uPass, 0);
    gl.uniform1f(ur.uStride, 2.0);
    this._bindTex(0, this.rtMemcTileA.tex, ur.uTileFlow);
    this._drawFullscreen(this.rtMemcTileB);

    gl.uniform1f(ur.uStride, 1.0);
    this._bindTex(0, this.rtMemcTileB.tex, ur.uTileFlow);
    this._drawFullscreen(this.rtMemcTileA);

    this._bindTex(0, this.rtMemcTileA.tex, ur.uTileFlow);
    this._drawFullscreen(this.rtMemcTileB);

    // Coarse-to-fine velocity snap (+-4, 2, 1, 0.5, 0.25 full-res px) -> final result in rtMemcTileA!
    gl.uniform1i(ur.uPass, 1);
    gl.uniform1f(ur.uStride, 1.0);
    this._bindTex(0, this.rtMemcTileB.tex, ur.uTileFlow);
    this._drawFullscreen(this.rtMemcTileA);

    this._splatPairId = this.framePairCount;
    this._splatAlphaKey = alphaKey;
    this.hasMidFlow = true;
  }

  /**
   * Push a new unique source frame and compute motion fields, HUD mask, occlusion, & scene-cut state.
   * @param {HTMLCanvasElement | HTMLVideoElement | ImageBitmap} source
   */
  pushSourceFrame(source, opts = {}) {
    const srcW = source.videoWidth || source.width;
    const srcH = source.videoHeight || source.height;
    if (!srcW || !srcH) return;

    if (srcW !== this.width || srcH !== this.height) {
      this.resize(srcW, srcH);
    }

    const t0 = performance.now();
    const gl = this.gl;

    // Zero-copy swap previous <- current
    const tmpTex = this.texPrev;
    this.texPrev = this.texCurr;
    this.texCurr = tmpTex;

    const tmpPyr = this.pyrPrev;
    this.pyrPrev = this.pyrCurr;
    this.pyrCurr = tmpPyr;

    const skipFlow = Boolean(opts.skipFlow);
    const hasCpuSceneDiff = Boolean(opts.sceneDiff);
    const needPyramid = !skipFlow || !hasCpuSceneDiff;

    // Upload latest frame into texCurr (flip Y so UV (0,0) = bottom-left consistently)
    gl.bindTexture(gl.TEXTURE_2D, this.texCurr);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);

    if (needPyramid) {
      if (this._pyrStale && this.hasPrevFrame) {
        this._buildPyramid(this.texPrev, this.pyrPrev);
        this._pyrStale = false;
      }
      this._buildPyramid(this.texCurr, this.pyrCurr);
    } else {
      this._pyrStale = true;
    }

    if (!this.hasCurrFrame) {
      // Seed texPrev & pyrPrev on very first frame
      gl.bindTexture(gl.TEXTURE_2D, this.texPrev);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);
      if (needPyramid) this._buildPyramid(this.texPrev, this.pyrPrev);
      this.hasCurrFrame = true;
      this.hasPrevFrame = true;
      this.telemetry.gpuFlowMs = performance.now() - t0;
      return;
    }

    this.framePairCount++;
    this.hasMidFlow = false;
    this._splatPairId = -1;

    // Pass 1: Coarse Scene-Cut Grid Diff (16x9) — zero GPU stall when VeloFlow supplies CPU diff!
    if (skipFlow && hasCpuSceneDiff) {
      const { mad, blockRatio } = opts.sceneDiff;
      this.telemetry.sceneMAD = mad;
      this.telemetry.changedBlockRatio = blockRatio;
      const cutNow = mad > this.params.sceneCutThreshold || blockRatio > 0.38;
      if (cutNow && !this.telemetry.isSceneCut) {
        this.telemetry.sceneCutCount++;
      }
      this.telemetry.isSceneCut = cutNow;
    } else {
      gl.useProgram(this.progSceneDiff.program);
      const u = this.progSceneDiff.uniforms;
      const coarsePrev = this.pyrPrev[this.pyrPrev.length - 1];
      const coarseCurr = this.pyrCurr[this.pyrCurr.length - 1];
      this._bindTex(0, coarsePrev.tex, u.uPrevCoarse);
      this._bindTex(1, coarseCurr.tex, u.uCurrCoarse);
      gl.uniform2f(u.uCoarseTexelSize, 1.0 / coarsePrev.width, 1.0 / coarsePrev.height);
      this._drawFullscreen(this.rtSceneDiff);

      gl.readPixels(0, 0, 16, 9, gl.RGBA, gl.UNSIGNED_BYTE, this._sceneReadBuf);
      let sumMad = 0;
      let changedBlocks = 0;
      const total = 16 * 9;
      for (let i = 0; i < total; i++) {
        sumMad += this._sceneReadBuf[i * 4] / 255;
        if (this._sceneReadBuf[i * 4 + 1] > 128) changedBlocks++;
      }
      const mad = sumMad / total;
      const blockRatio = changedBlocks / total;
      this.telemetry.sceneMAD = mad;
      this.telemetry.changedBlockRatio = blockRatio;

      const cutNow = mad > this.params.sceneCutThreshold || blockRatio > 0.38;
      if (cutNow && !this.telemetry.isSceneCut) {
        this.telemetry.sceneCutCount++;
      }
      this.telemetry.isSceneCut = cutNow;
    }

    // Pass 2: Static UI / HUD Mask + Temporal Persistence
    {
      const tmpMask = this.rtMaskPrev;
      this.rtMaskPrev = this.rtMaskCurr;
      this.rtMaskCurr = tmpMask;

      gl.useProgram(this.progStaticMask.program);
      const u = this.progStaticMask.uniforms;
      this._bindTex(0, this.texPrev, u.uPrev);
      this._bindTex(1, this.texCurr, u.uCurr);
      this._bindTex(2, this.rtMaskPrev.tex, u.uPrevMask);
      gl.uniform2f(u.uTexelSize, 1.0 / this.width, 1.0 / this.height);
      gl.uniform1f(u.uStaticThresh, this.params.staticThresh);
      gl.uniform1f(u.uResetMask, this.telemetry.isSceneCut || this.framePairCount <= 1 ? 1.0 : 0.0);
      this._drawFullscreen(this.rtMaskCurr);
    }

    const isQuarter = this.params.searchRadius <= 1;
    const minLvl = isQuarter ? 1 : 0;
    this.activeFlowScale = isQuarter ? 4.0 : 2.0;
    const activeFwdRt = isQuarter ? this.rtQFlowFwdFiltered : this.rtFlowFwdFiltered;
    const activeBwdRt = isQuarter ? this.rtQFlowBwdFiltered : this.rtFlowBwdFiltered;
    const activeOccRt = isQuarter ? this.rtQOcclusion : this.rtOcclusion;

    // Skip heavy flow search on hard UI scene cuts or when pure RIFE mode needs zero optical flow
    if (!this.telemetry.isSceneCut && !skipFlow) {
      // Pass 3: Asymmetric PatchMatch Bidirectional Flow + HUD-Guarded Propagation + Tight Bilateral Filter
      const rawFwdRt = this._runDirectionalFlow(
        this.pyrPrev,
        this.pyrCurr,
        this.flowFwdLevels,
        activeFwdRt,
        this.params.staticLockStrength,
        minLvl
      );
      const rawBwdRt = this._runDirectionalFlow(
        this.pyrCurr,
        this.pyrPrev,
        this.flowBwdLevels,
        activeBwdRt,
        this.params.staticLockStrength,
        minLvl
      );

      // Optional Smooth Unmasked Flow (only when user selects Dense Flow comparison)
      const needsDense =
        this.params.leftMode === INTERP_MODES.dense ||
        this.params.rightMode === INTERP_MODES.dense ||
        this.params.computeDenseBaseline;
      if (needsDense) {
        this._runFlowFilter(rawFwdRt, this.pyrPrev[minLvl], this.rtFlowDenseFwd, false, 0.0, true);
        this._runFlowFilter(rawBwdRt, this.pyrCurr[minLvl], this.rtFlowDenseBwd, false, 0.0, true);
      }

      // Pass 4: Forward-Backward Consistency & Occlusion / Disocclusion Map
      {
        gl.useProgram(this.progOcclusion.program);
        const u = this.progOcclusion.uniforms;
        this._bindTex(0, activeFwdRt.tex, u.uFlowFwd);
        this._bindTex(1, activeBwdRt.tex, u.uFlowBwd);
        this._bindTex(2, this.rtMaskCurr.tex, u.uStaticMask);
        gl.uniform2f(u.uFlowSize, activeFwdRt.width, activeFwdRt.height);
        this._drawFullscreen(activeOccRt);
      }
      this.flowPairId = this.framePairCount;

      // In Fast (1/4-res) mode, pre-compute the single t=0.5 midpoint splat & tiles once per pair!
      if (isQuarter) {
        this._runMidpointSplatAndTiles(0.5);
      }
    }

    // Pass 5: Tiny 16x9 Telemetry Summary Readback (runs on first flow frame after reset, then throttled every 6 frames!)
    if (
      !this.telemetry.isSceneCut &&
      !skipFlow &&
      (this.telemetry.hudCoveragePct === 0 || this.framePairCount % 6 === 1)
    ) {
      gl.useProgram(this.progTelemetry.program);
      const u = this.progTelemetry.uniforms;
      this._bindTex(0, activeFwdRt.tex, u.uFlowFwd);
      this._bindTex(1, activeOccRt.tex, u.uOcclusion);
      this._bindTex(2, this.rtMaskCurr.tex, u.uStaticMask);
      this._drawFullscreen(this.rtTelemetry);

      gl.readPixels(0, 0, 16, 9, gl.RGBA, gl.UNSIGNED_BYTE, this._statsReadBuf);
      let sumSpeed = 0;
      let sumHud = 0;
      let sumOcc = 0;
      const total = 16 * 9;
      for (let i = 0; i < total; i++) {
        sumSpeed += (this._statsReadBuf[i * 4] / 255) * 64.0 * (isQuarter ? 2.0 : 1.0);
        sumHud += this._statsReadBuf[i * 4 + 1] / 255;
        sumOcc += this._statsReadBuf[i * 4 + 2] / 255;
      }
      if (!skipFlow) {
        this.telemetry.meanMotionPx = sumSpeed / total;
        this.telemetry.occlusionPct = (sumOcc / total) * 100;
      }
      this.telemetry.hudCoveragePct = (sumHud / total) * 100;
    }

    this.telemetry.gpuFlowMs = performance.now() - t0;
  }

  /**
   * Render an interpolated display frame at phase alpha in [0, 1].
   * Runs the cached Z-buffered midpoint splat (if phase changed) + single native synthesis pass.
   * @param {number} alpha
   * @param {{ cleanExport?: boolean }} [opts]
   */
  renderInterpolatedFrame(alpha, opts = {}) {
    if (!this.hasCurrFrame) return;
    const t0 = performance.now();
    const gl = this.gl;
    const p = this.params;
    const clampedAlpha = Math.max(0, Math.min(1, alpha));

    const rifeSynced = this.hasRifeTexture && this.rifePairId === this.framePairCount;
    const neuralFlowSynced = this.hasNeuralFlow && this.rifePairId === this.framePairCount;

    const usesMemc =
      p.leftMode === INTERP_MODES.uiAware ||
      p.rightMode === INTERP_MODES.uiAware ||
      ((p.leftMode === INTERP_MODES.rife || p.rightMode === INTERP_MODES.rife) &&
        !rifeSynced &&
        !neuralFlowSynced);

    if (usesMemc && clampedAlpha > 0.005 && clampedAlpha < 0.995) {
      this._runMidpointSplatAndTiles(clampedAlpha);
    }

    const isQuarter = this.activeFlowScale > 3.0;
    const activeFwdRt = isQuarter ? this.rtQFlowFwdFiltered : this.rtFlowFwdFiltered;
    const activeBwdRt = isQuarter ? this.rtQFlowBwdFiltered : this.rtFlowBwdFiltered;
    const activeOccRt = isQuarter ? this.rtQOcclusion : this.rtOcclusion;
    const activeMidRt = isQuarter ? this.rtQMidFlow : this.rtMidFlow;

    gl.useProgram(this.progSynthesize.program);
    const u = this.progSynthesize.uniforms;

    this._bindTex(0, this.texPrev, u.uPrev);
    this._bindTex(1, this.texCurr, u.uCurr);
    this._bindTex(2, activeFwdRt.tex, u.uFlowFwd);
    this._bindTex(3, activeBwdRt.tex, u.uFlowBwd);
    this._bindTex(4, this.rtFlowDenseFwd.tex, u.uFlowDenseFwd);
    this._bindTex(5, this.rtFlowDenseBwd.tex, u.uFlowDenseBwd);
    this._bindTex(6, activeOccRt.tex, u.uOcclusion);
    this._bindTex(7, this.rtMaskCurr.tex, u.uStaticMask);
    this._bindTex(8, this.texRife, u.uRifeTex);
    gl.uniform1i(u.uHasRife, rifeSynced ? 1 : 0);

    this._bindTex(9, this.texNeuralFlow, u.uNeuralFlow);
    this._bindTex(10, this.texNeuralMask, u.uNeuralMask);
    this._bindTex(11, this.rtTileFlowB.tex, u.uTileFlow);
    gl.uniform1i(u.uHasNeuralFlow, neuralFlowSynced ? 1 : 0);

    this._bindTex(12, activeMidRt.tex, u.uMidFlow);
    this._bindTex(13, this.rtMemcTileA.tex, u.uMemcTileFlow);
    const midFlowSynced = this.hasMidFlow && this._splatPairId === this.framePairCount;
    gl.uniform1i(u.uHasMidFlow, midFlowSynced ? 1 : 0);
    gl.uniform1f(u.uMidFlowScale, this.activeFlowScale);
    gl.uniform2f(u.uTileUvSize, 1.0 / this.rtMemcTileA.width, 1.0 / this.rtMemcTileA.height);

    gl.uniform2f(u.uResolution, this.width, this.height);
    gl.uniform1f(u.uAlpha, clampedAlpha);
    gl.uniform1f(u.uIsSceneCut, this.telemetry.isSceneCut ? 1.0 : 0.0);
    gl.uniform1i(u.uLeftMode, p.leftMode);
    gl.uniform1i(u.uRightMode, p.rightMode);
    gl.uniform1i(u.uViewLayout, p.viewLayout);
    gl.uniform1f(u.uSplitPos, p.splitPos);
    gl.uniform1i(u.uOverlayMode, p.overlayMode);
    gl.uniform1f(u.uSharpness, p.sharpness);
    gl.uniform1f(u.uStaticLockStrength, p.staticLockStrength);
    gl.uniform1i(u.uLoupeEnabled, p.loupeEnabled ? 1 : 0);
    gl.uniform2f(u.uLoupePos, p.loupePos[0], 1.0 - p.loupePos[1]); // flip Y for WebGL UV
    gl.uniform1i(u.uCleanExport, opts.cleanExport ? 1 : 0);

    this._drawFullscreen(null);
    this.telemetry.gpuSynthMs = performance.now() - t0;
  }

  destroy() {
    this._destroySizedResources();
    this._destroyRenderTarget(this.rtSceneDiff);
    this._destroyRenderTarget(this.rtTelemetry);
    const gl = this.gl;
    if (this.vao) gl.deleteVertexArray(this.vao);
  }
}
