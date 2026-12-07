/**
 * WebGL2 GLSL ES 3.00 Shader Library for VeloFrame
 * UI-Aware Real-Time Video Frame Rate Upscaler
 *
 * Pipeline:
 *   1. Pyramid Downsample (4 scales: 1/2, 1/4, 1/8, 1/16)
 *   2. Static UI / HUD Mask + Temporal Persistence
 *   3. Coarse Scene-Cut Grid Diff (16x9)
 *   4. Coarse-to-Fine Bidirectional Hierarchical Block Matching (PatchMatch + Gradient SAD + Sub-pixel)
 *   5. Edge-Aware Joint Bilateral Flow Filter (Static-Mask & Color-Edge Stopping)
 *   6. Forward-Backward Consistency & Occlusion / Disocclusion Analysis
 *   7. Sharp Catmull-Rom Bidirectional Synthesis + Iterative Midpoint Lookup + Split-Screen & Diagnostic Overlays
 */

export const FULLSCREEN_VERT = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

export function makeFlowCodecHeader(useFloatFlow) {
  return `#version 300 es
precision highp float;
#define USE_FLOAT_FLOW ${useFloatFlow ? 1 : 0}
const float FLOW_ENCODE_MAX = 96.0;

vec4 encodeFlow(vec2 v, float cost, float mask) {
#if USE_FLOAT_FLOW
  return vec4(v.x, v.y, cost, mask);
#else
  vec2 n = clamp(v / (2.0 * FLOW_ENCODE_MAX) + 0.5, 0.0, 1.0);
  return vec4(n.x, n.y, clamp(cost, 0.0, 1.0), clamp(mask, 0.0, 1.0));
#endif
}

vec2 decodeFlow(vec4 t) {
#if USE_FLOAT_FLOW
  return t.xy;
#else
  return (t.xy - 0.5) * (2.0 * FLOW_ENCODE_MAX);
#endif
}
`;
}

export const PYRAMID_DOWN_FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uSrc;
uniform vec2 uSrcTexelSize;
out vec4 fragColor;

void main() {
  vec2 d = uSrcTexelSize * 0.5;
  vec3 c0 = texture(uSrc, vUv + vec2(-d.x, -d.y)).rgb;
  vec3 c1 = texture(uSrc, vUv + vec2( d.x, -d.y)).rgb;
  vec3 c2 = texture(uSrc, vUv + vec2(-d.x,  d.y)).rgb;
  vec3 c3 = texture(uSrc, vUv + vec2( d.x,  d.y)).rgb;
  vec3 avg = 0.25 * (c0 + c1 + c2 + c3);
  float luma = dot(avg, vec3(0.299, 0.587, 0.114));
  fragColor = vec4(avg, luma);
}
`;

export const STATIC_MASK_FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uCurr;
uniform sampler2D uPrevMask;
uniform vec2 uTexelSize;
uniform float uStaticThresh;
uniform float uResetMask;
out vec4 fragColor;

float maxDiff(vec3 a, vec3 b) {
  vec3 d = abs(a - b);
  return max(d.r, max(d.g, d.b));
}

void main() {
  vec3 c0 = texture(uPrev, vUv).rgb;
  vec3 c1 = texture(uCurr, vUv).rgb;
  float diffC = maxDiff(c0, c1);

  // Check 1px and 2px neighborhoods so moving edges immediately unlock adjacent pixels
  vec2 o1 = uTexelSize;
  vec2 o2 = uTexelSize * 2.0;

  vec3 l0 = texture(uPrev, vUv - vec2(o1.x, 0.0)).rgb;
  vec3 r0 = texture(uPrev, vUv + vec2(o1.x, 0.0)).rgb;
  vec3 u0 = texture(uPrev, vUv + vec2(0.0, o1.y)).rgb;
  vec3 d0 = texture(uPrev, vUv - vec2(0.0, o1.y)).rgb;

  vec3 l1 = texture(uCurr, vUv - vec2(o1.x, 0.0)).rgb;
  vec3 r1 = texture(uCurr, vUv + vec2(o1.x, 0.0)).rgb;
  vec3 u1 = texture(uCurr, vUv + vec2(0.0, o1.y)).rgb;
  vec3 d1 = texture(uCurr, vUv - vec2(0.0, o1.y)).rgb;

  float diff1 = max(
    max(maxDiff(l0, l1), maxDiff(r0, r1)),
    max(maxDiff(u0, u1), maxDiff(d0, d1))
  );

  float diff2 = max(
    max(
      maxDiff(texture(uPrev, vUv + vec2( o2.x,  o2.y)).rgb, texture(uCurr, vUv + vec2( o2.x,  o2.y)).rgb),
      maxDiff(texture(uPrev, vUv + vec2(-o2.x,  o2.y)).rgb, texture(uCurr, vUv + vec2(-o2.x,  o2.y)).rgb)
    ),
    max(
      maxDiff(texture(uPrev, vUv + vec2( o2.x, -o2.y)).rgb, texture(uCurr, vUv + vec2( o2.x, -o2.y)).rgb),
      maxDiff(texture(uPrev, vUv + vec2(-o2.x, -o2.y)).rgb, texture(uCurr, vUv + vec2(-o2.x, -o2.y)).rgb)
    )
  );
  float localDiff = max(diffC, max(diff1 * 0.9, diff2 * 0.75));

  // Multi-scale local structure (1px strokes + 4px nearby text/icon/card borders).
  // Featureless flat areas (asphalt, sky, route interior) have near-zero structure and MUST NOT lock!
  float contrast1 = max(
    max(maxDiff(c1, l1), maxDiff(c1, r1)),
    max(maxDiff(c1, u1), maxDiff(c1, d1))
  );
  vec2 o4 = uTexelSize * 4.0;
  float contrast4 = max(
    max(
      maxDiff(c1, texture(uCurr, vUv + vec2( o4.x, 0.0)).rgb),
      maxDiff(c1, texture(uCurr, vUv - vec2( o4.x, 0.0)).rgb)
    ),
    max(
      maxDiff(c1, texture(uCurr, vUv + vec2(0.0,  o4.y)).rgb),
      maxDiff(c1, texture(uCurr, vUv - vec2(0.0,  o4.y)).rgb)
    )
  );
  float structure = max(contrast1, contrast4 * 0.75);

  float instantStatic = 1.0 - smoothstep(uStaticThresh * 0.35, uStaticThresh * 0.85, localDiff);

  float prevPersist = texture(uPrevMask, vUv).g;
  float persist;
  if (uResetMask > 0.5) {
    persist = instantStatic * 0.35;
  } else if (instantStatic > 0.72) {
    persist = min(1.0, prevPersist + 0.22);
  } else {
    persist = max(0.0, prevPersist - 0.90);
  }

  // Only lock persistent structured static UI elements (text, icons, borders, card edges) — NEVER slow distant map labels!
  float structTerm = smoothstep(0.04, 0.12, structure);
  float persistGate = smoothstep(0.62, 0.88, persist);
  float hudLock = instantStatic * structTerm * persistGate;

  fragColor = vec4(hudLock, persist, contrast1, diffC);
}
`;

export const SCENE_DIFF_FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uPrevCoarse;
uniform sampler2D uCurrCoarse;
uniform vec2 uCoarseTexelSize;
out vec4 fragColor;

void main() {
  vec2 o = uCoarseTexelSize * 1.5;
  float mad = 0.0;
  float lumaShift = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 uv = clamp(vUv + vec2(float(x), float(y)) * o, 0.0, 1.0);
      vec4 a = texture(uPrevCoarse, uv);
      vec4 b = texture(uCurrCoarse, uv);
      vec3 d = abs(a.rgb - b.rgb);
      mad += (d.r + d.g + d.b) / 3.0;
      lumaShift += abs(a.a - b.a);
    }
  }
  mad /= 9.0;
  lumaShift /= 9.0;
  float changed = step(0.11, mad);
  fragColor = vec4(mad, changed, lumaShift, 1.0);
}
`;

export function makeFlowSearchFrag(useFloatFlow) {
  return `${makeFlowCodecHeader(useFloatFlow)}
in vec2 vUv;
uniform sampler2D uSrcA;
uniform sampler2D uSrcB;
uniform sampler2D uCoarseFlow;
uniform sampler2D uStaticMask;
uniform vec2 uTexelSize;
uniform vec2 uCoarseTexelSize;
uniform int uHasCoarse;
uniform int uSearchRadius;
uniform float uStaticLockStrength;
out vec4 fragColor;

float patchCost(vec2 uvA, vec2 dispPx) {
  vec2 uvB = uvA + dispPx * uTexelSize;
  float oob = (uvB.x < 0.0 || uvB.x > 1.0 || uvB.y < 0.0 || uvB.y > 1.0) ? 0.40 : 0.0;
  uvB = clamp(uvB, vec2(0.0), vec2(1.0));

  // Wider rigid-block 9-tap aperture (spans +/-2px at current pyramid level = 8-64px full-res)
  // Locks onto entire street-label pills & UI cards instead of individual font strokes
  vec2 s1 = uTexelSize * 1.5;
  vec2 s2 = uTexelSize * 3.0;

  vec3 aC  = texture(uSrcA, uvA).rgb;
  vec3 aL1 = texture(uSrcA, uvA + vec2(-s1.x, 0.0)).rgb;
  vec3 aR1 = texture(uSrcA, uvA + vec2( s1.x, 0.0)).rgb;
  vec3 aD1 = texture(uSrcA, uvA + vec2(0.0, -s1.y)).rgb;
  vec3 aU1 = texture(uSrcA, uvA + vec2(0.0,  s1.y)).rgb;

  vec3 bC  = texture(uSrcB, uvB).rgb;
  vec3 bL1 = texture(uSrcB, uvB + vec2(-s1.x, 0.0)).rgb;
  vec3 bR1 = texture(uSrcB, uvB + vec2( s1.x, 0.0)).rgb;
  vec3 bD1 = texture(uSrcB, uvB + vec2(0.0, -s1.y)).rgb;
  vec3 bU1 = texture(uSrcB, uvB + vec2(0.0,  s1.y)).rgb;

  // Outer diagonal ring for rigid word/card lock
  vec3 sad = abs(aC - bC) * 2.0
           + abs(aL1 - bL1) + abs(aR1 - bR1)
           + abs(aD1 - bD1) + abs(aU1 - bU1)
           + (abs(texture(uSrcA, uvA + vec2(-s2.x, -s2.y)).rgb - texture(uSrcB, uvB + vec2(-s2.x, -s2.y)).rgb)
            + abs(texture(uSrcA, uvA + vec2( s2.x, -s2.y)).rgb - texture(uSrcB, uvB + vec2( s2.x, -s2.y)).rgb)
            + abs(texture(uSrcA, uvA + vec2(-s2.x,  s2.y)).rgb - texture(uSrcB, uvB + vec2(-s2.x,  s2.y)).rgb)
            + abs(texture(uSrcA, uvA + vec2( s2.x,  s2.y)).rgb - texture(uSrcB, uvB + vec2( s2.x,  s2.y)).rgb)) * 0.75;

  float colorCost = (sad.r + sad.g + sad.b) / 27.0;

  // Structural gradient match keeps text & vector lines aligned
  vec3 gDiff = abs((aR1 - aL1) - (bR1 - bL1)) + abs((aU1 - aD1) - (bU1 - bD1));
  float gradCost = (gDiff.r + gDiff.g + gDiff.b) / 6.0;

  // Gentle zero-motion regularization prevents drift on flat solid fills
  float reg = 0.0018 * length(dispPx);

  return colorCost * 0.74 + gradCost * 0.40 + reg + oob;
}

void main() {
  float hudLock = texture(uStaticMask, vUv).r;
  vec2 bestFlow = vec2(0.0);
  float bestCost = patchCost(vUv, bestFlow);

  // Fast exit for strongly locked static HUD chrome
  if (hudLock * uStaticLockStrength > 0.85 && bestCost < 0.03) {
    fragColor = encodeFlow(vec2(0.0), bestCost, hudLock);
    return;
  }

  // Multi-candidate initialization (PatchMatch neighbor propagation + coarse parent)
  if (uHasCoarse == 1) {
    vec2 cands[5];
    cands[0] = decodeFlow(texture(uCoarseFlow, vUv)) * 2.0;
    cands[1] = decodeFlow(texture(uCoarseFlow, vUv + vec2(-uCoarseTexelSize.x, 0.0))) * 2.0;
    cands[2] = decodeFlow(texture(uCoarseFlow, vUv + vec2( uCoarseTexelSize.x, 0.0))) * 2.0;
    cands[3] = decodeFlow(texture(uCoarseFlow, vUv + vec2(0.0, -uCoarseTexelSize.y))) * 2.0;
    cands[4] = decodeFlow(texture(uCoarseFlow, vUv + vec2(0.0,  uCoarseTexelSize.y))) * 2.0;

    for (int i = 0; i < 5; i++) {
      float c = patchCost(vUv, cands[i]);
      if (c < bestCost) {
        bestCost = c;
        bestFlow = cands[i];
      }
    }
  }

  const vec2 DIAMOND[4] = vec2[4](
    vec2(-1.0,  0.0), vec2( 1.0,  0.0),
    vec2( 0.0, -1.0), vec2( 0.0,  1.0)
  );

  // Coarse diamond step (radius 4 at coarsest level for large fast-panning displacements)
  if (uSearchRadius >= 3) {
    vec2 base = bestFlow;
    for (int i = 0; i < 4; i++) {
      vec2 f = base + DIAMOND[i] * 4.0;
      float c = patchCost(vUv, f);
      if (c < bestCost) { bestCost = c; bestFlow = f; }
    }
  }

  // Medium diamond step (2px)
  if (uSearchRadius >= 2) {
    vec2 base = bestFlow;
    for (int i = 0; i < 4; i++) {
      vec2 f = base + DIAMOND[i] * 2.0;
      float c = patchCost(vUv, f);
      if (c < bestCost) { bestCost = c; bestFlow = f; }
    }
  }

  // Fine 1px diamond step + reuse exact cardinal costs for parabolic sub-pixel refinement
  vec2 base1 = bestFlow;
  float cL = patchCost(vUv, base1 + vec2(-1.0, 0.0));
  float cR = patchCost(vUv, base1 + vec2( 1.0, 0.0));
  float cD = patchCost(vUv, base1 + vec2(0.0, -1.0));
  float cU = patchCost(vUv, base1 + vec2(0.0,  1.0));

  float cC = bestCost;
  bool moved = false;
  if (cL < bestCost) { bestCost = cL; bestFlow = base1 + vec2(-1.0, 0.0); moved = true; }
  if (cR < bestCost) { bestCost = cR; bestFlow = base1 + vec2( 1.0, 0.0); moved = true; }
  if (cD < bestCost) { bestCost = cD; bestFlow = base1 + vec2(0.0, -1.0); moved = true; }
  if (cU < bestCost) { bestCost = cU; bestFlow = base1 + vec2(0.0,  1.0); moved = true; }

  if (!moved) {
    float denomX = (cL + cR - 2.0 * cC);
    float subX = (denomX > 1e-4) ? clamp(0.5 * (cL - cR) / denomX, -0.5, 0.5) : 0.0;
    float denomY = (cD + cU - 2.0 * cC);
    float subY = (denomY > 1e-4) ? clamp(0.5 * (cD - cU) / denomY, -0.5, 0.5) : 0.0;
    bestFlow += vec2(subX, subY);
  }

  float lockWeight = clamp(hudLock * uStaticLockStrength, 0.0, 1.0);
  bestFlow *= (1.0 - smoothstep(0.45, 0.85, lockWeight));

  fragColor = encodeFlow(bestFlow, bestCost, hudLock);
}
`;
}

export function makeFlowFilterFrag(useFloatFlow) {
  return `${makeFlowCodecHeader(useFloatFlow)}
in vec2 vUv;
uniform sampler2D uFlow;
uniform sampler2D uGuideImg;
uniform sampler2D uStaticMask;
uniform vec2 uTexelSize;
uniform float uEdgeAware;
uniform float uStaticLockStrength;
out vec4 fragColor;

void main() {
  vec4 centerRaw = texture(uFlow, vUv);
  float centerCost = centerRaw.z;
  float centerMask = texture(uStaticMask, vUv).r * uStaticLockStrength;

  // Hard lock for pure static HUD pixels in UI-aware mode
  if (uEdgeAware > 0.5 && centerMask > 0.82) {
    fragColor = encodeFlow(vec2(0.0), centerCost, centerMask);
    return;
  }

  // Stage 1: 3x3 Vector Median Filter (stride 2px = 4px full-res)
  // Snaps outlier stroke vectors inside words/cards to the rigid block velocity without blurring boundaries!
  vec2 samples[9];
  float costs[9];
  int k = 0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 qUv = clamp(vUv + vec2(float(x), float(y)) * uTexelSize * 2.0, vec2(0.0), vec2(1.0));
      vec4 raw = texture(uFlow, qUv);
      samples[k] = decodeFlow(raw);
      costs[k] = raw.z;
      k++;
    }
  }

  vec2 medianFlow = samples[4];
  float bestDist = 1e9;
  for (int i = 0; i < 9; i++) {
    float dSum = costs[i] * 8.0; // bias toward lower-cost confident matches
    for (int j = 0; j < 9; j++) {
      vec2 dv = samples[i] - samples[j];
      dSum += abs(dv.x) + abs(dv.y);
    }
    if (dSum < bestDist) {
      bestDist = dSum;
      medianFlow = samples[i];
    }
  }

  // Stage 2: Smooth Rigid-Object Coherence Filter (stops at static HUD boundaries & large flow seams,
  // but DOES smooth across text-stroke color edges so every letter of a moving label gets ONE uniform vector!)
  vec2 sumFlow = vec2(0.0);
  float sumCost = 0.0;
  float sumW = 0.0;

  const vec2 OFFSETS[9] = vec2[9](
    vec2( 0.0,  0.0),
    vec2(-2.0,  0.0), vec2( 2.0,  0.0), vec2( 0.0, -2.0), vec2( 0.0,  2.0),
    vec2(-4.0,  0.0), vec2( 4.0,  0.0), vec2( 0.0, -4.0), vec2( 0.0,  4.0)
  );

  for (int i = 0; i < 9; i++) {
    vec2 o = OFFSETS[i];
    vec2 qUv = clamp(vUv + o * uTexelSize, vec2(0.0), vec2(1.0));
    vec4 qRaw = texture(uFlow, qUv);
    vec2 qFlow = (i == 0) ? medianFlow : decodeFlow(qRaw);
    float qCost = qRaw.z;

    float spatialW = exp(-dot(o, o) / 14.0);
    float confW = exp(-qCost * 6.0);
    float guideW = 1.0;

    if (uEdgeAware > 0.5) {
      float qMask = texture(uStaticMask, qUv).r * uStaticLockStrength;
      float maskW = exp(-abs(centerMask - qMask) * 16.0);
      vec2 df = medianFlow - qFlow;
      float flowW = exp(-dot(df, df) / 10.0);
      guideW = maskW * (0.15 + 0.85 * flowW);
    }

    float w = spatialW * confW * guideW + 1e-5;
    sumFlow += qFlow * w;
    sumCost += qCost * w;
    sumW += w;
  }

  vec2 outFlow = sumFlow / sumW;
  if (uEdgeAware > 0.5) {
    outFlow *= (1.0 - smoothstep(0.45, 0.85, centerMask));
  }
  fragColor = encodeFlow(outFlow, sumCost / sumW, centerMask);
}
`;
}

export function makeOcclusionFrag(useFloatFlow) {
  return `${makeFlowCodecHeader(useFloatFlow)}
in vec2 vUv;
uniform sampler2D uFlowFwd;
uniform sampler2D uFlowBwd;
uniform sampler2D uStaticMask;
uniform vec2 uFlowSize;
out vec4 fragColor;

void main() {
  vec2 vFwd = decodeFlow(texture(uFlowFwd, vUv));
  vec2 vBwd = decodeFlow(texture(uFlowBwd, vUv));

  vec2 uvFwdDest = clamp(vUv + vFwd / uFlowSize, vec2(0.0), vec2(1.0));
  vec2 uvBwdDest = clamp(vUv + vBwd / uFlowSize, vec2(0.0), vec2(1.0));

  vec2 vBwdAtDest = decodeFlow(texture(uFlowBwd, uvFwdDest));
  vec2 vFwdAtDest = decodeFlow(texture(uFlowFwd, uvBwdDest));

  float err0 = length(vFwd + vBwdAtDest);
  float err1 = length(vBwd + vFwdAtDest);

  float thresh0 = 0.9 + 0.14 * length(vFwd);
  float thresh1 = 0.9 + 0.14 * length(vBwd);

  float occ0 = smoothstep(thresh0, thresh0 * 2.8, err0);
  float occ1 = smoothstep(thresh1, thresh1 * 2.8, err1);

  float speedNorm = clamp(length(vFwd) / 28.0, 0.0, 1.0);
  float hudLock = texture(uStaticMask, vUv).r;

  fragColor = vec4(occ0, occ1, speedNorm, hudLock);
}
`;
}

export function makeTelemetryGridFrag(useFloatFlow) {
  return `${makeFlowCodecHeader(useFloatFlow)}
in vec2 vUv;
uniform sampler2D uFlowFwd;
uniform sampler2D uOcclusion;
uniform sampler2D uStaticMask;
out vec4 fragColor;

void main() {
  vec2 v = decodeFlow(texture(uFlowFwd, vUv));
  float speed = clamp(length(v) * 2.0 / 64.0, 0.0, 1.0);
  vec4 occ = texture(uOcclusion, vUv);
  float hud = texture(uStaticMask, vUv).r;
  fragColor = vec4(speed, hud, max(occ.r, occ.g), 1.0);
}
`;
}

export const NEURAL_TILE_REDUCE_FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uNeuralFlow;
uniform vec2 uTileUvSize;
out vec4 fragColor;

// Fast 9-sample vector median (L1 distance) over a 24x24 tile -> robust against HUD border drag
void main() {
  vec2 samples[9];
  int idx = 0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 suv = clamp(vUv + vec2(float(x), float(y)) * uTileUvSize * 0.30, vec2(0.0), vec2(1.0));
      vec4 f = texture(uNeuralFlow, suv);
      // Unified velocity v = f1 - f0 in full-res WebGL pixel units
      samples[idx++] = f.zw - f.xy;
    }
  }
  vec2 med = samples[4];
  float bestD = 1e9;
  for (int i = 0; i < 9; i++) {
    float d = 0.0;
    for (int j = 0; j < 9; j++) {
      vec2 diff = samples[i] - samples[j];
      d += abs(diff.x) + abs(diff.y);
    }
    if (d < bestD) {
      bestD = d;
      med = samples[i];
    }
  }
  // Store (currentVx, currentVy, origMedianVx, origMedianVy)
  fragColor = vec4(med, med);
}
`;

export const NEURAL_TILE_REFINE_FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTileFlow;
uniform sampler2D uPrev;
uniform sampler2D uCurr;
uniform vec2 uResolution;
uniform vec2 uTileUvSize;
uniform float uAlpha;
uniform int uPass; // 0 = neighbor propagation, 1 = coarse-to-fine diamond snap
out vec4 fragColor;

float evalTileSad(vec2 v) {
  vec2 invRes = 1.0 / uResolution;
  vec2 off0 = -uAlpha * v * invRes;
  vec2 off1 = (1.0 - uAlpha) * v * invRes;
  float sad = 0.0;
  // 4x4 stratified native-res samples across the 24x24 tile (16 taps total)
  for (int y = 0; y < 4; y++) {
    float oy = (float(y) - 1.5) * 0.24 * uTileUvSize.y;
    for (int x = 0; x < 4; x++) {
      float ox = (float(x) - 1.5) * 0.24 * uTileUvSize.x;
      vec2 suv = clamp(vUv + vec2(ox, oy), vec2(0.0), vec2(1.0));
      vec3 c0 = texture(uPrev, clamp(suv + off0, vec2(0.0), vec2(1.0))).rgb;
      vec3 c1 = texture(uCurr, clamp(suv + off1, vec2(0.0), vec2(1.0))).rgb;
      vec3 d = abs(c0 - c1);
      sad += d.r + d.g + d.b;
    }
  }
  return sad * (1.0 / 16.0);
}

void main() {
  vec4 cur = texture(uTileFlow, vUv);
  vec2 bestV = cur.xy;
  vec2 origV = cur.zw;
  float bestCost = evalTileSad(bestV);

  if (uPass == 0) {
    // Neighbor tile propagation with Anti-Thin-Object-Erasure Guard
    float tileMag = length(origV);
    vec2 dirs[4] = vec2[4](
      vec2(-uTileUvSize.x, 0.0),
      vec2( uTileUvSize.x, 0.0),
      vec2(0.0, -uTileUvSize.y),
      vec2(0.0,  uTileUvSize.y)
    );
    for (int i = 0; i < 4; i++) {
      vec2 cv = texture(uTileFlow, clamp(vUv + dirs[i], vec2(0.0), vec2(1.0))).xy;
      bool allowed = (length(cv) > 1.0) || (tileMag < 1.5);
      if (allowed) {
        float c = evalTileSad(cv);
        if (c + 0.006 < bestCost) {
          bestCost = c;
          bestV = cv;
        }
      }
    }
  } else {
    // Coarse-to-fine velocity snap (+-4, 2, 1, 0.5, 0.25 full-res px)
    float steps[5] = float[5](4.0, 2.0, 1.0, 0.5, 0.25);
    vec2 dirs[4] = vec2[4](
      vec2( 1.0,  0.0),
      vec2(-1.0,  0.0),
      vec2( 0.0,  1.0),
      vec2( 0.0, -1.0)
    );
    for (int s = 0; s < 5; s++) {
      float st = steps[s];
      vec2 iterV = bestV;
      for (int i = 0; i < 4; i++) {
        vec2 cv = iterV + dirs[i] * st;
        vec2 dv = cv - origV;
        float reg = 0.0001 * dot(dv, dv);
        float c = evalTileSad(cv) + reg;
        if (c + 0.0004 < bestCost) {
          bestCost = c;
          bestV = cv;
        }
      }
    }
  }

  fragColor = vec4(bestV, origV);
}
`;

export function makeSynthesizeFrag(useFloatFlow) {
  return `${makeFlowCodecHeader(useFloatFlow)}
in vec2 vUv;
uniform sampler2D uPrev;
uniform sampler2D uCurr;
uniform sampler2D uFlowFwd;
uniform sampler2D uFlowBwd;
uniform sampler2D uFlowDenseFwd;
uniform sampler2D uFlowDenseBwd;
uniform sampler2D uOcclusion;
uniform sampler2D uStaticMask;
uniform sampler2D uRifeTex;
uniform int uHasRife;
uniform sampler2D uNeuralFlow;
uniform sampler2D uNeuralMask;
uniform sampler2D uTileFlow;
uniform int uHasNeuralFlow;
uniform vec2 uTileUvSize;

uniform vec2 uResolution;
uniform float uAlpha;
uniform float uIsSceneCut;
uniform int uLeftMode;
uniform int uRightMode;
uniform int uViewLayout;
uniform float uSplitPos;
uniform int uOverlayMode;
uniform float uSharpness;
uniform float uStaticLockStrength;
uniform int uLoupeEnabled;
uniform vec2 uLoupePos;
uniform int uCleanExport;

out vec4 fragColor;

vec3 sampleSharp(sampler2D tex, vec2 uv) {
  vec2 clampedUv = clamp(uv, vec2(0.0), vec2(1.0));
  vec3 bil = texture(tex, clampedUv).rgb;
  if (uSharpness < 0.02) return bil;

  vec2 texSize = max(vec2(1.0), vec2(textureSize(tex, 0)));
  vec2 texPos = clampedUv * texSize - 0.5;
  vec2 f = fract(texPos);
  vec2 base = floor(texPos) + 0.5;

  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  vec2 w3 = f * f * (-0.5 + 0.5 * f);

  vec2 w12 = w1 + w2;
  vec2 off12 = w2 / max(w12, vec2(1e-5));

  vec2 tc0  = (base - 1.0) / texSize;
  vec2 tc12 = (base + off12) / texSize;
  vec2 tc3  = (base + 2.0) / texSize;

  vec3 s0 = texture(tex, clamp(vec2(tc12.x, tc0.y), 0.0, 1.0)).rgb;
  vec3 s1 = texture(tex, clamp(vec2(tc0.x, tc12.y), 0.0, 1.0)).rgb;
  vec3 s2 = texture(tex, clamp(vec2(tc12.x, tc12.y), 0.0, 1.0)).rgb;
  vec3 s3 = texture(tex, clamp(vec2(tc3.x, tc12.y), 0.0, 1.0)).rgb;
  vec3 s4 = texture(tex, clamp(vec2(tc12.x, tc3.y), 0.0, 1.0)).rgb;

  float cw0 = w12.x * w0.y;
  float cw1 = w0.x  * w12.y;
  float cw2 = w12.x * w12.y;
  float cw3 = w3.x  * w12.y;
  float cw4 = w12.x * w3.y;

  vec3 catmull = (s0 * cw0 + s1 * cw1 + s2 * cw2 + s3 * cw3 + s4 * cw4)
               / (cw0 + cw1 + cw2 + cw3 + cw4);

  vec2 px = 1.0 / texSize;
  vec3 n0 = texture(tex, clamp(clampedUv + vec2(-0.5, -0.5) * px, 0.0, 1.0)).rgb;
  vec3 n1 = texture(tex, clamp(clampedUv + vec2( 0.5, -0.5) * px, 0.0, 1.0)).rgb;
  vec3 n2 = texture(tex, clamp(clampedUv + vec2(-0.5,  0.5) * px, 0.0, 1.0)).rgb;
  vec3 n3 = texture(tex, clamp(clampedUv + vec2( 0.5,  0.5) * px, 0.0, 1.0)).rgb;
  vec3 minC = min(min(n0, n1), min(n2, n3));
  vec3 maxC = max(max(n0, n1), max(n2, n3));
  catmull = clamp(catmull, minC, maxC);

  return mix(bil, catmull, uSharpness);
}

float l1Diff(vec3 a, vec3 b) {
  vec3 d = abs(a - b);
  return d.r + d.g + d.b;
}

vec3 synthUIAware(vec2 uv, float alpha) {
  if (uIsSceneCut > 0.5) {
    return (alpha < 0.5) ? texture(uPrev, uv).rgb : texture(uCurr, uv).rgb;
  }

  vec3 raw0 = texture(uPrev, uv).rgb;
  vec3 raw1 = texture(uCurr, uv).rgb;
  vec4 maskInfo = texture(uStaticMask, uv);
  float hudLock = maskInfo.r * uStaticLockStrength;
  float localContrast = maskInfo.b;
  float hudBlend = smoothstep(0.45, 0.82, hudLock);

  if (hudBlend > 0.98) {
    return mix(raw0, raw1, alpha);
  }

  // Smooth symmetric midpoint flow (NO hard per-pixel binary switching that tears letters apart!)
  vec2 vFwd0 = decodeFlow(texture(uFlowFwd, uv)) * 2.0;
  vec2 vBwd0 = decodeFlow(texture(uFlowBwd, uv)) * 2.0;
  vec2 vSym0 = 0.5 * (vFwd0 - vBwd0);

  // Single coherent midpoint refinement step
  vec2 vA = decodeFlow(texture(uFlowFwd, clamp(uv - alpha * vSym0 / uResolution, 0.0, 1.0))) * 2.0;
  vec2 vB = -decodeFlow(texture(uFlowBwd, clamp(uv + (1.0 - alpha) * vSym0 / uResolution, 0.0, 1.0))) * 2.0;

  // Weight smoothly by temporal proximity + forward/backward agreement
  float agree = exp(-length(vA - vB) * 0.35);
  vec2 vBest = mix((alpha < 0.5 ? vA : vB), 0.5 * (vA + vB), agree);

  vec2 uv0 = uv - alpha * vBest / uResolution;
  vec2 uv1 = uv + (1.0 - alpha) * vBest / uResolution;

  vec3 s0 = sampleSharp(uPrev, uv0);
  vec3 s1 = sampleSharp(uCurr, uv1);

  // Occlusion-aware visibility weighting
  float occ0 = texture(uOcclusion, clamp(uv0, 0.0, 1.0)).r;
  float occ1 = texture(uOcclusion, clamp(uv1, 0.0, 1.0)).g;

  float w0 = (1.0 - alpha) * (1.0 - 0.85 * occ1) + 0.04;
  float w1 = alpha         * (1.0 - 0.85 * occ0) + 0.04;

  if (uv0.x < 0.0 || uv0.x > 1.0 || uv0.y < 0.0 || uv0.y > 1.0) w0 = 0.001;
  if (uv1.x < 0.0 || uv1.x > 1.0 || uv1.y < 0.0 || uv1.y > 1.0) w1 = 0.001;

  // Crisp Text Confidence Guard:
  // If warped samples strongly disagree on high-contrast UI/text edges (scaling/occlusion mismatch),
  // prefer the closer clean sample instead of double-vision ghosting or melted letters!
  float warpErr = l1Diff(s0, s1);
  float mismatch = smoothstep(0.14, 0.36, warpErr) * smoothstep(0.05, 0.16, localContrast + warpErr * 0.3);
  vec3 closerWarped = (alpha < 0.5) ? s0 : s1;
  vec3 blended = (w0 * s0 + w1 * s1) / (w0 + w1);
  vec3 warped = mix(blended, closerWarped, mismatch * 0.85);

  return mix(warped, mix(raw0, raw1, alpha), hudBlend);
}

vec3 synthDenseFlow(vec2 uv, float alpha) {
  // Standard smooth optical flow without static HUD protection or bicubic sharpening
  // (Great comparison baseline: shows classic HUD haloing on CarPlay/Android Auto!)
  vec2 vFwd = decodeFlow(texture(uFlowDenseFwd, uv)) * 2.0;
  vec2 vBwd = decodeFlow(texture(uFlowDenseBwd, uv)) * 2.0;
  vec2 v = 0.5 * (vFwd - vBwd);
  vec3 s0 = texture(uPrev, clamp(uv - alpha * v / uResolution, 0.0, 1.0)).rgb;
  vec3 s1 = texture(uCurr, clamp(uv + (1.0 - alpha) * v / uResolution, 0.0, 1.0)).rgb;
  return mix(s0, s1, alpha);
}

vec3 sampleRifeCrisp(vec2 uv) {
  vec3 base = sampleSharp(uRifeTex, uv);
  vec2 rSize = max(vec2(1.0), vec2(textureSize(uRifeTex, 0)));
  // Apply gentle clamped Contrast-Adaptive Sharpening (CAS) only when upscaling lower-res RIFE
  float upscaleFactor = clamp((uResolution.y / rSize.y - 1.0) * 0.85, 0.0, 1.0);
  if (upscaleFactor < 0.05 || uSharpness < 0.05) return base;

  vec2 px = 1.0 / rSize;
  vec3 n = texture(uRifeTex, clamp(uv + vec2(0.0,  px.y), 0.0, 1.0)).rgb;
  vec3 s = texture(uRifeTex, clamp(uv + vec2(0.0, -px.y), 0.0, 1.0)).rgb;
  vec3 e = texture(uRifeTex, clamp(uv + vec2( px.x, 0.0), 0.0, 1.0)).rgb;
  vec3 w = texture(uRifeTex, clamp(uv + vec2(-px.x, 0.0), 0.0, 1.0)).rgb;

  vec3 mn = min(base, min(min(n, s), min(e, w)));
  vec3 mx = max(base, max(max(n, s), max(e, w)));
  vec3 blur = 0.25 * (n + s + e + w);
  float amt = 0.38 * upscaleFactor * uSharpness;
  return clamp(base + (base - blur) * amt, mn, mx);
}

// Wide 9-tap rigid-block aperture (covers 7x7px = full character width) — immune to 1px barcode & hyphen aliasing!
float patchSadRigid(vec2 uv, vec2 d0, vec2 d1) {
  vec2 invRes = 1.0 / uResolution;
  vec2 uv0 = uv + d0 * invRes;
  vec2 uv1 = uv + d1 * invRes;
  float s = 2.0 * l1Diff(texture(uPrev, clamp(uv0, 0.0, 1.0)).rgb, texture(uCurr, clamp(uv1, 0.0, 1.0)).rgb);
  vec2 offs[8] = vec2[8](
    vec2( 2.0,  0.0), vec2(-2.0,  0.0), vec2( 0.0,  2.0), vec2( 0.0, -2.0),
    vec2( 3.0,  3.0), vec2(-3.0,  3.0), vec2( 3.0, -3.0), vec2(-3.0, -3.0)
  );
  for (int i = 0; i < 8; i++) {
    vec2 o = offs[i] * invRes;
    s += l1Diff(texture(uPrev, clamp(uv0 + o, 0.0, 1.0)).rgb, texture(uCurr, clamp(uv1 + o, 0.0, 1.0)).rgb);
  }
  return s * (1.0 / 10.0);
}

vec3 synthNeuralFlow(vec2 uv, float alpha) {
  vec3 raw0 = texture(uPrev, uv).rgb;
  vec3 raw1 = texture(uCurr, uv).rgb;
  if (alpha <= 0.01) return raw0;
  if (alpha >= 0.99) return raw1;

  // 1. Read native-pixel-scaled single-pass neural velocity & occlusion mask (1 pass powers 2x/3x/4x/120fps!)
  vec4 nf = texture(uNeuralFlow, uv);
  vec2 rifeV = nf.zw - nf.xy;
  vec2 bestD0 = -alpha * rifeV;
  vec2 bestD1 = (1.0 - alpha) * rifeV;
  float rifeMag = length(rifeV);
  float M = clamp(texture(uNeuralMask, uv).r, 0.0, 1.0);
  float staticEdge = texture(uStaticMask, uv).r * uStaticLockStrength;

  // Lock stationary static UI interiors (e.g. solid white navigation puck center & HUD panels)
  float rawDiff = l1Diff(raw0, raw1);
  if (rifeMag < 0.75 && rawDiff < 0.02) {
    return mix(raw0, raw1, alpha);
  }

  float bestSad = patchSadRigid(uv, bestD0, bestD1);

  // 1b. Edge-Guided 5-Tap Low-Res Flow Upsampling (JBU):
  //     At half-res flow discontinuities (spread > 1.25px), snap cleanly onto native 720p/1080p pixel edges!
  vec2 nfPx = 1.0 / max(vec2(1.0), vec2(textureSize(uNeuralFlow, 0)));
  vec4 nfL = texture(uNeuralFlow, clamp(uv + vec2(-nfPx.x, 0.0), vec2(0.0), vec2(1.0)));
  vec4 nfR = texture(uNeuralFlow, clamp(uv + vec2( nfPx.x, 0.0), vec2(0.0), vec2(1.0)));
  vec4 nfD = texture(uNeuralFlow, clamp(uv + vec2(0.0, -nfPx.y), vec2(0.0), vec2(1.0)));
  vec4 nfU = texture(uNeuralFlow, clamp(uv + vec2(0.0,  nfPx.y), vec2(0.0), vec2(1.0)));
  vec2 vL = nfL.zw - nfL.xy;
  vec2 vR = nfR.zw - nfR.xy;
  vec2 vD = nfD.zw - nfD.xy;
  vec2 vU = nfU.zw - nfU.xy;
  vec2 vMin = min(rifeV, min(min(vL, vR), min(vD, vU)));
  vec2 vMax = max(rifeV, max(max(vL, vR), max(vD, vU)));
  if (length(vMax - vMin) > 1.25) {
    vec2 jbuCands[4] = vec2[4](vL, vR, vD, vU);
    for (int j = 0; j < 4; j++) {
      vec2 jv = jbuCands[j];
      vec2 jd0 = -alpha * jv;
      vec2 jd1 = (1.0 - alpha) * jv;
      float jsad = patchSadRigid(uv, jd0, jd1);
      if (jsad + 0.015 < bestSad) {
        bestSad = jsad;
        bestD0 = jd0;
        bestD1 = jd1;
        rifeV = jv;
        rifeMag = length(jv);
      }
    }
  }

  // 2. Trust-region tile-coherent rigid-flow refinement (fixes RIFE's 0.5-3.5px UI text bias
  //    while NEVER letting an unrelated distant tile teleport pixels or tear 1px barcodes/letters!)
  vec2 tileOffs[5] = vec2[5](
    vec2(0.0, 0.0),
    vec2(-uTileUvSize.x, 0.0),
    vec2( uTileUvSize.x, 0.0),
    vec2(0.0, -uTileUvSize.y),
    vec2(0.0,  uTileUvSize.y)
  );
  for (int i = 0; i < 5; i++) {
    vec2 tv = texture(uTileFlow, clamp(uv + tileOffs[i], vec2(0.0), vec2(1.0))).xy;
    // Trust region (<= 4.5 px from RIFE's neural flow) + Anti-Thin-Object-Erasure Guard
    bool inTrust = length(tv - rifeV) <= 4.5;
    bool allowed = inTrust && ((length(tv) > 1.0) || (rifeMag < 1.5) || (staticEdge > 0.65));
    if (allowed) {
      vec2 cd0 = -alpha * tv;
      vec2 cd1 = (1.0 - alpha) * tv;
      float csad = patchSadRigid(uv, cd0, cd1);
      if (csad + 0.022 < bestSad) {
        bestSad = csad;
        bestD0 = cd0;
        bestD1 = cd1;
      }
    }
  }

  // 3. Strict Static HUD Zero-Flow Lock (lossless static CarPlay/Android Auto chrome!)
  if (staticEdge > 0.55) {
    float zSad = patchSadRigid(uv, vec2(0.0), vec2(0.0));
    if (zSad - 0.08 * staticEdge < bestSad) {
      bestD0 = vec2(0.0);
      bestD1 = vec2(0.0);
    }
  }

  // 4. Full native-resolution clamped Catmull-Rom warping of source frames!
  vec2 invRes = 1.0 / uResolution;
  vec2 uv0 = uv + bestD0 * invRes;
  vec2 uv1 = uv + bestD1 * invRes;
  vec3 w0 = sampleSharp(uPrev, uv0);
  vec3 w1 = sampleSharp(uCurr, uv1);

  // 5. Symmetric Photometric Agreement Blending
  float wdiff = l1Diff(w0, w1) * (1.0 / 3.0);
  float agree = exp(-wdiff * 22.0);
  float Meff = mix(M, 1.0 - alpha, agree);

  // 6. Static-HUD Occlusion Visibility Gating (only against strong static HUD edges > 0.50!)
  float occ0 = smoothstep(0.45, 0.85, texture(uStaticMask, clamp(uv0, 0.0, 1.0)).r * uStaticLockStrength);
  float occ1 = smoothstep(0.45, 0.85, texture(uStaticMask, clamp(uv1, 0.0, 1.0)).r * uStaticLockStrength);
  float nonHud = 1.0 - smoothstep(0.30, 0.70, staticEdge);
  float wv0 = clamp(Meff, 0.02, 0.98) * (1.0 - 0.94 * occ0);
  float wv1 = clamp(1.0 - Meff, 0.02, 0.98) * (1.0 - 0.94 * occ1);
  float Mocc = wv0 / max(1e-4, wv0 + wv1);
  Meff = mix(Meff, Mocc, nonHud);

  // Guard out-of-bounds warps
  if (uv0.x < 0.0 || uv0.x > 1.0 || uv0.y < 0.0 || uv0.y > 1.0) Meff = 0.0;
  if (uv1.x < 0.0 || uv1.x > 1.0 || uv1.y < 0.0 || uv1.y > 1.0) Meff = 1.0;

  return mix(w1, w0, Meff);
}

vec3 synthRife(vec2 uv, float alpha) {
  if (uIsSceneCut > 0.5) {
    return (alpha < 0.5) ? texture(uPrev, uv).rgb : texture(uCurr, uv).rgb;
  }
  if (uHasNeuralFlow == 1) return synthNeuralFlow(uv, alpha);
  if (uHasRife == 0) return synthUIAware(uv, alpha);

  vec3 raw0 = texture(uPrev, uv).rgb;
  vec3 raw1 = texture(uCurr, uv).rgb;
  if (alpha <= 0.01) return raw0;
  if (alpha >= 0.99) return raw1;

  vec3 rifeCol = sampleRifeCrisp(uv);

  vec4 maskInfo = texture(uStaticMask, uv);
  float hudLock = maskInfo.r * uStaticLockStrength;
  float localContrast = maskInfo.b;
  float rifeVsStatic = min(l1Diff(rifeCol, raw0), l1Diff(rifeCol, raw1));
  float flatMovingGuard = 1.0 - (1.0 - smoothstep(0.02, 0.06, localContrast)) * smoothstep(0.04, 0.14, rifeVsStatic);
  float hudBlend = smoothstep(0.45, 0.80, hudLock) * flatMovingGuard;

  vec3 outCol = mix(rifeCol, mix(raw0, raw1, alpha), hudBlend);
  float edgeIn = smoothstep(0.01, 0.06, alpha);
  float edgeOut = smoothstep(0.99, 0.94, alpha);
  outCol = mix(raw0, outCol, edgeIn);
  outCol = mix(raw1, outCol, edgeOut);
  return outCol;
}

vec3 renderMode(int mode, vec2 uv, float alpha) {
  if (mode == 0) {
    return texture(uPrev, uv).rgb;
  } else if (mode == 1) {
    return mix(texture(uPrev, uv).rgb, texture(uCurr, uv).rgb, alpha);
  } else if (mode == 2) {
    return synthDenseFlow(uv, alpha);
  } else if (mode == 4) {
    return synthRife(uv, alpha);
  } else {
    return synthUIAware(uv, alpha);
  }
}

vec3 hsv2rgb(vec3 c) {
  vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
  vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
  return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}

float sdSegment(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a, ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-5), 0.0, 1.0);
  return length(pa - ba * h);
}

vec3 applyOverlay(vec3 baseCol, vec2 uv) {
  if (uOverlayMode == 0) return baseCol;

  if (uOverlayMode == 1) {
    // Crisp procedural GPU Motion-Vector Quiver Field
    vec2 grid = vec2(32.0, 18.0);
    vec2 cell = floor(uv * grid);
    vec2 cellCenterUv = (cell + 0.5) / grid;
    vec2 localPx = (uv * grid - (cell + 0.5)) * (uResolution / grid);

    vec2 v = decodeFlow(texture(uFlowFwd, cellCenterUv)) * 2.0;
    float mag = length(v);
    if (mag > 0.65) {
      vec2 dir = v / mag;
      float len = min(mag * 1.15, (uResolution.x / grid.x) * 0.44);
      vec2 a = -dir * len * 0.35;
      vec2 b =  dir * len * 0.65;
      vec2 perp = vec2(-dir.y, dir.x);
      vec2 h1 = b - dir * 4.5 + perp * 3.0;
      vec2 h2 = b - dir * 4.5 - perp * 3.0;

      float dShaft = sdSegment(localPx, a, b);
      float dHead = min(sdSegment(localPx, b, h1), sdSegment(localPx, b, h2));
      float d = min(dShaft, dHead);

      // Speed color: cyan (slow) -> emerald (medium) -> amber (fast)
      float t = clamp(mag / 26.0, 0.0, 1.0);
      vec3 arrowCol = mix(vec3(0.22, 0.74, 0.97), vec3(0.13, 0.85, 0.55), clamp(t * 1.8, 0.0, 1.0));
      arrowCol = mix(arrowCol, vec3(0.98, 0.68, 0.16), smoothstep(0.55, 1.0, t));

      float halo = 1.0 - smoothstep(1.2, 2.8, d);
      float core = 1.0 - smoothstep(0.65, 1.45, d);
      vec3 c = mix(baseCol, vec3(0.03, 0.05, 0.07), halo * 0.65);
      return mix(c, arrowCol, core * 0.95);
    }
    return baseCol;
  }

  if (uOverlayMode == 2) {
    // Optical Flow HSV Color Wheel Heatmap
    vec2 v = decodeFlow(texture(uFlowFwd, uv)) * 2.0;
    float mag = length(v);
    float angle = atan(v.y, v.x) / (2.0 * 3.14159265) + 0.5;
    vec3 heat = hsv2rgb(vec3(angle, 0.88, clamp(mag / 18.0, 0.0, 1.0)));
    return mix(baseCol * 0.38, heat, 0.72);
  }

  if (uOverlayMode == 3) {
    // Static HUD Protection Mask
    float hud = texture(uStaticMask, uv).r * uStaticLockStrength;
    vec3 tint = vec3(0.10, 0.82, 0.58);
    return mix(baseCol, tint, smoothstep(0.35, 0.85, hud) * 0.52);
  }

  if (uOverlayMode == 4) {
    // Occlusion / Disocclusion Diagnostic Map
    vec4 occ = texture(uOcclusion, uv);
    vec3 c = baseCol * 0.55;
    c = mix(c, vec3(0.96, 0.58, 0.12), occ.r * 0.85); // Occluded (amber)
    c = mix(c, vec3(0.94, 0.27, 0.38), occ.g * 0.85); // Disoccluded (coral)
    return c;
  }

  return baseCol;
}

vec3 evalComposite(vec2 uv, out bool onDivider) {
  onDivider = false;
  if (uCleanExport == 1 || uViewLayout == 1) {
    vec3 c = renderMode(uRightMode, uv, uAlpha);
    return (uCleanExport == 1) ? c : applyOverlay(c, uv);
  }

  if (uViewLayout == 2) {
    // Side-by-side dual view
    bool isLeft = uv.x < 0.5;
    vec2 subUv = vec2(isLeft ? uv.x * 2.0 : (uv.x - 0.5) * 2.0, uv.y);
    float distDiv = abs(uv.x - 0.5) * uResolution.x;
    onDivider = distDiv < 1.25;
    vec3 c = renderMode(isLeft ? uLeftMode : uRightMode, subUv, uAlpha);
    return isLeft ? c : applyOverlay(c, subUv);
  }

  // Split-Screen A/B Wipe
  bool isLeft = uv.x < uSplitPos;
  float distDiv = abs(uv.x - uSplitPos) * uResolution.x;
  onDivider = distDiv < 1.25;
  vec3 c = renderMode(isLeft ? uLeftMode : uRightMode, uv, uAlpha);
  return isLeft ? c : applyOverlay(c, uv);
}

void main() {
  bool onDivider = false;
  vec3 col = evalComposite(vUv, onDivider);

  if (onDivider && uCleanExport == 0) {
    col = mix(col, vec3(0.92, 0.95, 0.98), 0.92);
  }

  // Optional 3x Pixel Magnifier Loupe (retains split boundary inside zoom!)
  if (uLoupeEnabled == 1 && uCleanExport == 0) {
    vec2 pxPos = vUv * uResolution;
    vec2 centerPx = uLoupePos * uResolution;
    float radius = min(uResolution.x, uResolution.y) * 0.175;
    float d = length(pxPos - centerPx);

    if (d < radius + 2.5) {
      if (d < radius) {
        vec2 zoomUv = clamp(uLoupePos + (vUv - uLoupePos) / 3.0, vec2(0.0), vec2(1.0));
        bool loupeDiv = false;
        vec3 zCol = evalComposite(zoomUv, loupeDiv);
        if (loupeDiv) zCol = vec3(0.22, 0.85, 0.62);
        // Subtle center crosshair
        vec2 dp = abs(pxPos - centerPx);
        if ((dp.x < 0.7 && dp.y < 6.0) || (dp.y < 0.7 && dp.x < 6.0)) {
          zCol = mix(zCol, vec3(1.0), 0.45);
        }
        col = zCol;
      } else {
        col = vec3(0.85, 0.90, 0.95);
      }
    }
  }

  fragColor = vec4(col, 1.0);
}
`;
}
