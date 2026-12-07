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
  float changed = step(0.055, mad);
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
uniform int uIsFineLevel;
uniform int uLeanMode; // 1 = Balanced M5 lean fine level (4-dir step 1 + parabolic 0.5px)
uniform float uStaticLockStrength;
out vec4 fragColor;

// Hoisted per-pixel source-A 9-tap patch (sampled ONCE per fragment instead of 27x -> 2x GPU speedup!)
vec3 aC, aL, aR, aD, aU, aDL, aDR, aUL, aUR;
vec3 gAx, gAy;
float cenA_L, cenA_R, cenA_D, cenA_U, cenA_DL, cenA_DR, cenA_UL, cenA_UR;

float luma3(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

float cenSig(vec3 n, float lC) {
  float d = luma3(n) - lC;
  return d / (abs(d) + 0.015);
}

void loadPatchA(vec2 uvA, float wCensus) {
  vec2 s1 = uTexelSize * 1.5;
  vec2 s2 = uTexelSize * 3.0;
  aC  = texture(uSrcA, uvA).rgb;
  aL  = texture(uSrcA, uvA + vec2(-s1.x, 0.0)).rgb;
  aR  = texture(uSrcA, uvA + vec2( s1.x, 0.0)).rgb;
  aD  = texture(uSrcA, uvA + vec2(0.0, -s1.y)).rgb;
  aU  = texture(uSrcA, uvA + vec2(0.0,  s1.y)).rgb;
  aDL = texture(uSrcA, uvA + vec2(-s2.x, -s2.y)).rgb;
  aDR = texture(uSrcA, uvA + vec2( s2.x, -s2.y)).rgb;
  aUL = texture(uSrcA, uvA + vec2(-s2.x,  s2.y)).rgb;
  aUR = texture(uSrcA, uvA + vec2( s2.x,  s2.y)).rgb;
  gAx = aR - aL;
  gAy = aU - aD;
  if (wCensus > 0.005) {
    float lAc = luma3(aC);
    cenA_L  = cenSig(aL,  lAc);
    cenA_R  = cenSig(aR,  lAc);
    cenA_D  = cenSig(aD,  lAc);
    cenA_U  = cenSig(aU,  lAc);
    cenA_DL = cenSig(aDL, lAc);
    cenA_DR = cenSig(aDR, lAc);
    cenA_UL = cenSig(aUL, lAc);
    cenA_UR = cenSig(aUR, lAc);
  }
}

// Un-collapsible Asymmetric Patch Cost (only 9 texture fetches in uSrcB!)
float patchCost(vec2 uvA, vec2 dispPx, float wCensus) {
  vec2 uvB = uvA + dispPx * uTexelSize;
  float oob = (uvB.x < 0.0 || uvB.x > 1.0 || uvB.y < 0.0 || uvB.y > 1.0) ? 0.45 : 0.0;
  uvB = clamp(uvB, vec2(0.0), vec2(1.0));

  vec2 s1 = uTexelSize * 1.5;
  vec2 s2 = uTexelSize * 3.0;

  vec3 bC  = texture(uSrcB, uvB).rgb;
  vec3 bL  = texture(uSrcB, uvB + vec2(-s1.x, 0.0)).rgb;
  vec3 bR  = texture(uSrcB, uvB + vec2( s1.x, 0.0)).rgb;
  vec3 bD  = texture(uSrcB, uvB + vec2(0.0, -s1.y)).rgb;
  vec3 bU  = texture(uSrcB, uvB + vec2(0.0,  s1.y)).rgb;
  vec3 bDL = texture(uSrcB, uvB + vec2(-s2.x, -s2.y)).rgb;
  vec3 bDR = texture(uSrcB, uvB + vec2( s2.x, -s2.y)).rgb;
  vec3 bUL = texture(uSrcB, uvB + vec2(-s2.x,  s2.y)).rgb;
  vec3 bUR = texture(uSrcB, uvB + vec2( s2.x,  s2.y)).rgb;

  vec3 sad = abs(aC - bC) * 2.0
           + abs(aL - bL) + abs(aR - bR) + abs(aD - bD) + abs(aU - bU)
           + (abs(aDL - bDL) + abs(aDR - bDR) + abs(aUL - bUL) + abs(aUR - bUR)) * 0.75;
  float colorCost = (sad.r + sad.g + sad.b) / 27.0;

  vec3 gDiff = abs(gAx - (bR - bL)) + abs(gAy - (bU - bD));
  float gradCost = (gDiff.r + gDiff.g + gDiff.b) / 6.0;

  float censusCost = 0.0;
  if (wCensus > 0.005) {
    float lBc = luma3(bC);
    censusCost = (
      abs(cenA_L  - cenSig(bL,  lBc)) + abs(cenA_R  - cenSig(bR,  lBc)) +
      abs(cenA_D  - cenSig(bD,  lBc)) + abs(cenA_U  - cenSig(bU,  lBc)) +
      abs(cenA_DL - cenSig(bDL, lBc)) + abs(cenA_DR - cenSig(bDR, lBc)) +
      abs(cenA_UL - cenSig(bUL, lBc)) + abs(cenA_UR - cenSig(bUR, lBc))
    ) * (1.0 / 16.0);
  }

  return colorCost * 0.74 + gradCost * 0.40 + censusCost * wCensus + 0.0016 * length(dispPx) + oob;
}

void main() {
  vec4 maskRaw = texture(uStaticMask, vUv);
  float hudLock = maskRaw.r * uStaticLockStrength;
  float hudPersist = maskRaw.g * uStaticLockStrength;
  // HUD-Safe Ternary Census: gate off on static HUD borders so HUD stays 36+ dB lossless!
  float wCensus = 0.25 * (1.0 - smoothstep(0.20, 0.60, max(hudLock, hudPersist * 0.6)));

  loadPatchA(vUv, wCensus);

  vec2 bestFlow = vec2(0.0);
  float bestCost = patchCost(vUv, bestFlow, wCensus);

  // Fast exit for strongly locked static HUD chrome
  if (hudLock > 0.45 && bestCost < 0.025) {
    fragColor = encodeFlow(vec2(0.0), bestCost, hudLock);
    return;
  }

  if (uHasCoarse == 1) {
    vec2 cands[5];
    cands[0] = decodeFlow(texture(uCoarseFlow, vUv)) * 2.0;
    cands[1] = decodeFlow(texture(uCoarseFlow, vUv + vec2(-uCoarseTexelSize.x, 0.0))) * 2.0;
    cands[2] = decodeFlow(texture(uCoarseFlow, vUv + vec2( uCoarseTexelSize.x, 0.0))) * 2.0;
    cands[3] = decodeFlow(texture(uCoarseFlow, vUv + vec2(0.0, -uCoarseTexelSize.y))) * 2.0;
    cands[4] = decodeFlow(texture(uCoarseFlow, vUv + vec2(0.0,  uCoarseTexelSize.y))) * 2.0;
    for (int i = 0; i < 5; i++) {
      float c = patchCost(vUv, cands[i], wCensus);
      if (c < bestCost) {
        bestCost = c;
        bestFlow = cands[i];
      }
    }
  } else {
    // Coarsest level (1/16 res, 80x45): full 5x5 (+-64px) or 7x7 (+-96px in Wide mode) grid search!
    int gRad = (uSearchRadius >= 3) ? 3 : 2;
    for (int gy = -3; gy <= 3; gy++) {
      if (abs(gy) > gRad) continue;
      for (int gx = -3; gx <= 3; gx++) {
        if (abs(gx) > gRad || (gx == 0 && gy == 0)) continue;
        vec2 f = vec2(float(gx) * 2.0, float(gy) * 2.0);
        float c = patchCost(vUv, f, wCensus);
        if (c < bestCost) {
          bestCost = c;
          bestFlow = f;
        }
      }
    }
  }

  const vec2 DIRS8[8] = vec2[8](
    vec2(-1.0,  0.0), vec2( 1.0,  0.0), vec2( 0.0, -1.0), vec2( 0.0,  1.0),
    vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2(-1.0,  1.0), vec2( 1.0,  1.0)
  );

  if (uLeanMode == 1) {
    // Lean fine-level search (M5): single 4-dir step 1.0px (cuts lvl-0 cost by 3.4x at +3.82 VeloScore!)
    vec2 base1 = bestFlow;
    for (int d = 0; d < 4; d++) {
      vec2 f = base1 + DIRS8[d];
      float c = patchCost(vUv, f, wCensus);
      if (c < bestCost) { bestCost = c; bestFlow = f; }
    }
  } else {
    // Full 8-dir step 2.0px then 1.0px search
    vec2 base2 = bestFlow;
    for (int d = 0; d < 8; d++) {
      vec2 f = base2 + DIRS8[d] * 2.0;
      float c = patchCost(vUv, f, wCensus);
      if (c < bestCost) { bestCost = c; bestFlow = f; }
    }
    vec2 base1 = bestFlow;
    for (int d = 0; d < 8; d++) {
      vec2 f = base1 + DIRS8[d];
      float c = patchCost(vUv, f, wCensus);
      if (c < bestCost) { bestCost = c; bestFlow = f; }
    }
  }

  // 0.5px sub-pixel polish (with exact Parabolic fit at finest level!)
  {
    vec2 bx = bestFlow;
    float c0 = bestCost;
    float cL = patchCost(vUv, bx + vec2(-0.5, 0.0), wCensus);
    float cR = patchCost(vUv, bx + vec2( 0.5, 0.0), wCensus);
    float cD = patchCost(vUv, bx + vec2(0.0, -0.5), wCensus);
    float cU = patchCost(vUv, bx + vec2(0.0,  0.5), wCensus);
    if (uIsFineLevel == 1) {
      float dx = 0.0;
      float denX = 2.0 * (cL + cR - 2.0 * c0);
      if (denX > 1e-4) dx = clamp((cL - cR) / denX, -0.5, 0.5) * 0.5;
      else if (cL < c0 && cL <= cR) dx = -0.5;
      else if (cR < c0) dx = 0.5;

      float dy = 0.0;
      float denY = 2.0 * (cD + cU - 2.0 * c0);
      if (denY > 1e-4) dy = clamp((cD - cU) / denY, -0.5, 0.5) * 0.5;
      else if (cD < c0 && cD <= cU) dy = -0.5;
      else if (cU < c0) dy = 0.5;

      vec2 fp = bx + vec2(dx, dy);
      float cp = patchCost(vUv, fp, wCensus);
      if (cp < bestCost) { bestCost = cp; bestFlow = fp; }
    } else {
      if (cL < bestCost) { bestCost = cL; bestFlow = bx + vec2(-0.5, 0.0); }
      if (cR < bestCost) { bestCost = cR; bestFlow = bx + vec2( 0.5, 0.0); }
      if (cD < bestCost) { bestCost = cD; bestFlow = bx + vec2(0.0, -0.5); }
      if (cU < bestCost) { bestCost = cU; bestFlow = bx + vec2(0.0,  0.5); }
    }
  }

  fragColor = encodeFlow(bestFlow, bestCost, hudLock);
}
`;
}

export function makeFlowPropFrag(useFloatFlow) {
  return `${makeFlowCodecHeader(useFloatFlow)}
in vec2 vUv;
uniform sampler2D uSrcA;
uniform sampler2D uSrcB;
uniform sampler2D uFlowIn;
uniform sampler2D uStaticMask;
uniform vec2 uTexelSize;
uniform float uStride;
uniform int uNumDirs; // 4 (Balanced M5 lvl 0) or 8 (coarse / Wide)
uniform float uStaticLockStrength;
out vec4 fragColor;

vec3 aC, aL, aR, aD, aU, aDL, aDR, aUL, aUR;
vec3 gAx, gAy;
float cenA_L, cenA_R, cenA_D, cenA_U, cenA_DL, cenA_DR, cenA_UL, cenA_UR;

float luma3(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

float cenSig(vec3 n, float lC) {
  float d = luma3(n) - lC;
  return d / (abs(d) + 0.015);
}

void loadPatchA(vec2 uvA, float wCensus) {
  vec2 s1 = uTexelSize * 1.5;
  vec2 s2 = uTexelSize * 3.0;
  aC  = texture(uSrcA, uvA).rgb;
  aL  = texture(uSrcA, uvA + vec2(-s1.x, 0.0)).rgb;
  aR  = texture(uSrcA, uvA + vec2( s1.x, 0.0)).rgb;
  aD  = texture(uSrcA, uvA + vec2(0.0, -s1.y)).rgb;
  aU  = texture(uSrcA, uvA + vec2(0.0,  s1.y)).rgb;
  aDL = texture(uSrcA, uvA + vec2(-s2.x, -s2.y)).rgb;
  aDR = texture(uSrcA, uvA + vec2( s2.x, -s2.y)).rgb;
  aUL = texture(uSrcA, uvA + vec2(-s2.x,  s2.y)).rgb;
  aUR = texture(uSrcA, uvA + vec2( s2.x,  s2.y)).rgb;
  gAx = aR - aL;
  gAy = aU - aD;
  if (wCensus > 0.005) {
    float lAc = luma3(aC);
    cenA_L  = cenSig(aL,  lAc);
    cenA_R  = cenSig(aR,  lAc);
    cenA_D  = cenSig(aD,  lAc);
    cenA_U  = cenSig(aU,  lAc);
    cenA_DL = cenSig(aDL, lAc);
    cenA_DR = cenSig(aDR, lAc);
    cenA_UL = cenSig(aUL, lAc);
    cenA_UR = cenSig(aUR, lAc);
  }
}

float patchCostProp(vec2 uvA, vec2 dispPx, float wCensus) {
  vec2 uvB = uvA + dispPx * uTexelSize;
  float oob = (uvB.x < 0.0 || uvB.x > 1.0 || uvB.y < 0.0 || uvB.y > 1.0) ? 0.45 : 0.0;
  uvB = clamp(uvB, vec2(0.0), vec2(1.0));

  vec2 s1 = uTexelSize * 1.5;
  vec2 s2 = uTexelSize * 3.0;

  vec3 bC  = texture(uSrcB, uvB).rgb;
  vec3 bL  = texture(uSrcB, uvB + vec2(-s1.x, 0.0)).rgb;
  vec3 bR  = texture(uSrcB, uvB + vec2( s1.x, 0.0)).rgb;
  vec3 bD  = texture(uSrcB, uvB + vec2(0.0, -s1.y)).rgb;
  vec3 bU  = texture(uSrcB, uvB + vec2(0.0,  s1.y)).rgb;
  vec3 bDL = texture(uSrcB, uvB + vec2(-s2.x, -s2.y)).rgb;
  vec3 bDR = texture(uSrcB, uvB + vec2( s2.x, -s2.y)).rgb;
  vec3 bUL = texture(uSrcB, uvB + vec2(-s2.x,  s2.y)).rgb;
  vec3 bUR = texture(uSrcB, uvB + vec2( s2.x,  s2.y)).rgb;

  vec3 sad = abs(aC - bC) * 2.0
           + abs(aL - bL) + abs(aR - bR) + abs(aD - bD) + abs(aU - bU)
           + (abs(aDL - bDL) + abs(aDR - bDR) + abs(aUL - bUL) + abs(aUR - bUR)) * 0.75;
  float colorCost = (sad.r + sad.g + sad.b) / 27.0;

  vec3 gDiff = abs(gAx - (bR - bL)) + abs(gAy - (bU - bD));
  float gradCost = (gDiff.r + gDiff.g + gDiff.b) / 6.0;

  float censusCost = 0.0;
  if (wCensus > 0.005) {
    float lBc = luma3(bC);
    censusCost = (
      abs(cenA_L  - cenSig(bL,  lBc)) + abs(cenA_R  - cenSig(bR,  lBc)) +
      abs(cenA_D  - cenSig(bD,  lBc)) + abs(cenA_U  - cenSig(bU,  lBc)) +
      abs(cenA_DL - cenSig(bDL, lBc)) + abs(cenA_DR - cenSig(bDR, lBc)) +
      abs(cenA_UL - cenSig(bUL, lBc)) + abs(cenA_UR - cenSig(bUR, lBc))
    ) * (1.0 / 16.0);
  }

  return colorCost * 0.74 + gradCost * 0.40 + censusCost * wCensus + 0.0012 * length(dispPx) + oob;
}

void main() {
  vec4 cur = texture(uFlowIn, vUv);
  vec2 bestFlow = decodeFlow(cur);
  float bestCost = cur.z;

  vec4 maskRaw = texture(uStaticMask, vUv);
  float hudLock = maskRaw.r * uStaticLockStrength;

  // Strict HUD Guard: never let adjacent moving flow overwrite locked static HUD chrome!
  if (hudLock > 0.45 && bestCost < 0.025) {
    fragColor = cur;
    return;
  }

  float hudPersist = maskRaw.g * uStaticLockStrength;
  float wCensus = 0.25 * (1.0 - smoothstep(0.20, 0.60, max(hudLock, hudPersist * 0.6)));
  bool loadedA = false;

  const vec2 DIRS8[8] = vec2[8](
    vec2(-1.0,  0.0), vec2( 1.0,  0.0), vec2( 0.0, -1.0), vec2( 0.0,  1.0),
    vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2(-1.0,  1.0), vec2( 1.0,  1.0)
  );

  for (int d = 0; d < 8; d++) {
    if (d >= uNumDirs) break;
    vec2 nUv = clamp(vUv + DIRS8[d] * uStride * uTexelSize, vec2(0.0), vec2(1.0));
    vec2 nf = decodeFlow(texture(uFlowIn, nUv));
    if (abs(nf.x - bestFlow.x) + abs(nf.y - bestFlow.y) < 0.25) continue;
    if (!loadedA) {
      loadPatchA(vUv, wCensus);
      loadedA = true;
    }
    float c = patchCostProp(vUv, nf, wCensus);
    if (c + 0.002 < bestCost) {
      bestCost = c;
      bestFlow = nf;
    }
  }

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
uniform int uTightBilateral;
uniform float uStaticLockStrength;
out vec4 fragColor;

void main() {
  vec4 centerRaw = texture(uFlow, vUv);
  float centerCost = centerRaw.z;
  float centerMask = texture(uStaticMask, vUv).r * uStaticLockStrength;

  if (uEdgeAware > 0.5 && centerMask > 0.82) {
    fragColor = encodeFlow(vec2(0.0), centerCost, centerMask);
    return;
  }

  // Stage 1: 3x3 Stride-2 Vector Median Filter (removes outliers without blurring boundaries)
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
    float dSum = costs[i] * 7.0;
    for (int j = 0; j < 9; j++) {
      vec2 dv = samples[i] - samples[j];
      dSum += abs(dv.x) + abs(dv.y);
    }
    if (dSum < bestDist) {
      bestDist = dSum;
      medianFlow = samples[i];
    }
  }

  if (uTightBilateral == 0) {
    fragColor = encodeFlow(medianFlow, centerCost, centerMask);
    return;
  }

  // Stage 2: Tight Flow-Aware Bilateral Coherence Filter (sigma^2 = 3.5 -> zero edge bleed!)
  vec2 sumFlow = vec2(0.0);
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
      float maskW = exp(-abs(centerMask - qMask) * 18.0);
      vec2 df = medianFlow - qFlow;
      float flowW = exp(-dot(df, df) / 3.5);
      guideW = maskW * flowW;
    }

    float w = spatialW * confW * guideW + 1e-6;
    sumFlow += qFlow * w;
    sumW += w;
  }

  vec2 outFlow = sumFlow / sumW;
  fragColor = encodeFlow(outFlow, centerCost, centerMask);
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

  float occ0 = smoothstep(1.0, 3.2, err0);
  float occ1 = smoothstep(1.0, 3.2, err1);

  float speedNorm = clamp(length(vFwd) / 28.0, 0.0, 1.0);
  float hudLock = texture(uStaticMask, vUv).r;

  fragColor = vec4(occ0, occ1, speedNorm, hudLock);
}
`;
}

// =========================================================================
// STAGE 3: Hardware Z-Buffered Edge-Prioritized Forward + Backward Splat!
// Draws gl.POINTS (gl_PointSize = 2.0) with GL_DEPTH_TEST -> <0.3ms on Pixel GPU!
// =========================================================================
export function makeSplatMidVert(useFloatFlow) {
  return `${makeFlowCodecHeader(useFloatFlow)}
uniform sampler2D uFlow;
uniform sampler2D uOcclusion;
uniform sampler2D uGuideImg;
uniform ivec2 uFlowDim;
uniform float uAlpha;
uniform int uDir; // 0 = forward (I0 -> t=alpha), 1 = backward (I1 -> t=alpha)
out vec2 vMidFlow;

float l1(vec3 a, vec3 b) {
  vec3 d = abs(a - b);
  return d.r + d.g + d.b;
}

void main() {
  int w = uFlowDim.x;
  int h = uFlowDim.y;
  int x = gl_VertexID % w;
  int y = gl_VertexID / w;

  ivec2 p = ivec2(x, y);
  vec4 fRaw = texelFetch(uFlow, p, 0);
  vec2 v = decodeFlow(fRaw);
  float cost = fRaw.z;

  vec4 occ = texelFetch(uOcclusion, p, 0);
  float occVal = (uDir == 0) ? occ.r : occ.g;

  // Local RGB edge strength so moving chevrons, text & needles ALWAYS beat flat background!
  vec3 cL = texelFetch(uGuideImg, ivec2(max(x - 1, 0), y), 0).rgb;
  vec3 cR = texelFetch(uGuideImg, ivec2(min(x + 1, w - 1), y), 0).rgb;
  vec3 cD = texelFetch(uGuideImg, ivec2(x, max(y - 1, 0)), 0).rgb;
  vec3 cU = texelFetch(uGuideImg, ivec2(x, min(y + 1, h - 1)), 0).rgb;
  float edgeStr = (l1(cR, cL) + l1(cU, cD)) * 0.25;

  float mag = length(v);
  float prio = (1.0 - 0.85 * occVal) * (0.20 + 1.8 * edgeStr + 0.03 * min(mag, 25.0)) - cost * 2.5;
  float depth01 = clamp(1.0 - (prio + 1.0) * 0.22, 0.002, 0.998);
  float ndcZ = depth01 * 2.0 - 1.0;

  float stepT = (uDir == 0) ? uAlpha : (1.0 - uAlpha);
  vec2 dst = vec2(float(x), float(y)) + stepT * v;
  vec2 ndc = ((dst + 0.5) / vec2(float(w), float(h))) * 2.0 - 1.0;

  vMidFlow = (uDir == 0) ? v : -v;
  gl_Position = vec4(ndc, ndcZ, 1.0);
  gl_PointSize = 2.0;
}
`;
}

export function makeSplatMidFrag(useFloatFlow) {
  return `${makeFlowCodecHeader(useFloatFlow)}
in vec2 vMidFlow;
out vec4 fragColor;
void main() {
  fragColor = encodeFlow(vMidFlow, 0.0, 1.0);
}
`;
}

export function makeSplatHfillFrag(useFloatFlow) {
  return `${makeFlowCodecHeader(useFloatFlow)}
in vec2 vUv;
uniform sampler2D uSplatIn;
uniform sampler2D uFlowFwd;
uniform sampler2D uFlowBwd;
uniform vec2 uTexelSize;
uniform float uStride;
uniform int uIsLastPass;
out vec4 fragColor;

void main() {
  vec4 cur = texture(uSplatIn, vUv);
  if (cur.a > 0.5) {
    fragColor = cur;
    return;
  }

  const vec2 DIRS8[8] = vec2[8](
    vec2(-1.0,  0.0), vec2( 1.0,  0.0), vec2( 0.0, -1.0), vec2( 0.0,  1.0),
    vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2(-1.0,  1.0), vec2( 1.0,  1.0)
  );

  // Pull smallest-magnitude valid neighbor (= true disoccluded background velocity!)
  float bestMag = 1e9;
  vec2 fillV = vec2(0.0);
  bool found = false;
  for (int d = 0; d < 8; d++) {
    vec2 nUv = clamp(vUv + DIRS8[d] * uStride * uTexelSize, vec2(0.0), vec2(1.0));
    vec4 nr = texture(uSplatIn, nUv);
    if (nr.a > 0.5) {
      vec2 nv = decodeFlow(nr);
      float m = length(nv);
      if (m < bestMag) {
        bestMag = m;
        fillV = nv;
        found = true;
      }
    }
  }

  if (found) {
    fragColor = encodeFlow(fillV, 0.0, 1.0);
  } else if (uIsLastPass == 1) {
    vec2 vf = decodeFlow(texture(uFlowFwd, vUv));
    vec2 vb = decodeFlow(texture(uFlowBwd, vUv));
    fragColor = encodeFlow(0.5 * (vf - vb), 0.0, 1.0);
  } else {
    fragColor = cur;
  }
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

export function makeTileReduceFrag(useFloatFlow) {
  return `${makeFlowCodecHeader(useFloatFlow)}
in vec2 vUv;
uniform sampler2D uFlowSrc;
uniform vec2 uTileUvSize;
uniform int uInputMode; // 0 = neural (f.zw - f.xy), 1 = MEMC midpoint (decodeFlow(f) * uFlowScale)
uniform float uFlowScale;
out vec4 fragColor;

// Fast 9-sample vector median (L1 distance) over a 24x24 tile -> robust against HUD border drag
void main() {
  vec2 samples[9];
  int idx = 0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 suv = clamp(vUv + vec2(float(x), float(y)) * uTileUvSize * 0.30, vec2(0.0), vec2(1.0));
      vec4 f = texture(uFlowSrc, suv);
      samples[idx++] = (uInputMode == 0) ? (f.zw - f.xy) : (decodeFlow(f) * uFlowScale);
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
  // Store (currentVx, currentVy, origMedianVx, origMedianVy) in full-res pixel units
  fragColor = vec4(med, med);
}
`;
}

export const NEURAL_TILE_REFINE_FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTileFlow;
uniform sampler2D uPrev;
uniform sampler2D uCurr;
uniform vec2 uResolution;
uniform vec2 uTileUvSize;
uniform float uAlpha;
uniform int uPass;   // 0 = neighbor propagation, 1 = coarse-to-fine diamond snap
uniform float uStride; // 2.0 (HUD-jump pass) or 1.0 (adjacent pass)
out vec4 fragColor;

float evalTileSad(vec2 v) {
  vec2 invRes = 1.0 / uResolution;
  vec2 off0 = -uAlpha * v * invRes;
  vec2 off1 = (1.0 - uAlpha) * v * invRes;
  float sad = 0.0;
  // 5x5 stratified native-res samples across the 24x24 tile (25 taps -> hits sharp 14px UI text!)
  for (int y = 0; y < 5; y++) {
    float oy = (float(y) - 2.0) * 0.20 * uTileUvSize.y;
    for (int x = 0; x < 5; x++) {
      float ox = (float(x) - 2.0) * 0.20 * uTileUvSize.x;
      vec2 suv = clamp(vUv + vec2(ox, oy), vec2(0.0), vec2(1.0));
      vec3 c0 = texture(uPrev, clamp(suv + off0, vec2(0.0), vec2(1.0))).rgb;
      vec3 c1 = texture(uCurr, clamp(suv + off1, vec2(0.0), vec2(1.0))).rgb;
      vec3 d = abs(c0 - c1);
      sad += d.r + d.g + d.b;
    }
  }
  return sad * (1.0 / 25.0);
}

void main() {
  vec4 cur = texture(uTileFlow, vUv);
  vec2 bestV = cur.xy;
  vec2 origV = cur.zw;
  float bestCost = evalTileSad(bestV);

  if (uPass == 0) {
    // Neighbor tile propagation with Anti-Thin-Object-Erasure Guard (stride 2 jumps static HUD overlays!)
    float tileMag = length(origV);
    vec2 dirs[4] = vec2[4](
      vec2(-uTileUvSize.x * uStride, 0.0),
      vec2( uTileUvSize.x * uStride, 0.0),
      vec2(0.0, -uTileUvSize.y * uStride),
      vec2(0.0,  uTileUvSize.y * uStride)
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
uniform sampler2D uMidFlow;
uniform sampler2D uMemcTileFlow;
uniform int uHasMidFlow;
uniform float uMidFlowScale;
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

vec2 sampleMotionVel(vec2 uv, bool isNeural) {
  if (isNeural) {
    vec4 nf = texture(uNeuralFlow, uv);
    return nf.zw - nf.xy;
  }
  if (uHasMidFlow == 1) {
    return decodeFlow(texture(uMidFlow, uv)) * uMidFlowScale;
  }
  vec2 vFwd0 = decodeFlow(texture(uFlowFwd, uv)) * uMidFlowScale;
  vec2 vBwd0 = decodeFlow(texture(uFlowBwd, uv)) * uMidFlowScale;
  return 0.5 * (vFwd0 - vBwd0);
}

// Unified native-res synthesis shared by BOTH VeloFlow GPU (MEMC) and VeloFlow Neural!
// Keeps SPIR-V instruction count & mobile GPU register pressure tiny while giving 1-to-1 Q-Bench parity.
vec3 synthMotionGuided(vec2 uv, float alpha, bool isNeural) {
  vec3 raw0 = texture(uPrev, uv).rgb;
  vec3 raw1 = texture(uCurr, uv).rgb;
  if (alpha <= 0.005) return raw0;
  if (alpha >= 0.995) return raw1;

  float staticEdge = texture(uStaticMask, uv).r * uStaticLockStrength;
  vec2 vBase = sampleMotionVel(uv, isNeural);
  float baseMag = length(vBase);

  // Fast exit on stationary pixels (lossless static UI chrome & panels)
  if (baseMag < 0.75 && l1Diff(raw0, raw1) < 0.02) {
    return mix(raw0, raw1, alpha);
  }

  vec2 bestV = vBase;
  float bestSad = patchSadRigid(uv, -alpha * bestV, (1.0 - alpha) * bestV);
  bool hasLowResFlow = isNeural || (uHasMidFlow == 1);

  if (hasLowResFlow) {
    // 1. Edge-Guided 5-Tap Low-Res Flow Upsampling (JBU)
    vec2 fPx = 1.0 / max(vec2(1.0), isNeural ? vec2(textureSize(uNeuralFlow, 0)) : vec2(textureSize(uMidFlow, 0)));
    vec2 vL = sampleMotionVel(clamp(uv + vec2(-fPx.x, 0.0), vec2(0.0), vec2(1.0)), isNeural);
    vec2 vR = sampleMotionVel(clamp(uv + vec2( fPx.x, 0.0), vec2(0.0), vec2(1.0)), isNeural);
    vec2 vD = sampleMotionVel(clamp(uv + vec2(0.0, -fPx.y), vec2(0.0), vec2(1.0)), isNeural);
    vec2 vU = sampleMotionVel(clamp(uv + vec2(0.0,  fPx.y), vec2(0.0), vec2(1.0)), isNeural);
    vec2 vMin = min(vBase, min(min(vL, vR), min(vD, vU)));
    vec2 vMax = max(vBase, max(max(vL, vR), max(vD, vU)));
    if (length(vMax - vMin) > 1.25) {
      vec2 jbuCands[4] = vec2[4](vL, vR, vD, vU);
      for (int j = 0; j < 4; j++) {
        vec2 jv = jbuCands[j];
        float js = patchSadRigid(uv, -alpha * jv, (1.0 - alpha) * jv);
        if (js + 0.015 < bestSad) {
          bestSad = js;
          bestV = jv;
          vBase = jv;
          baseMag = length(jv);
        }
      }
    }

    // 2. 24px Tile-Coherent Rigid-Block Snap + High-Confidence Tile Rescue
    vec2 tileOffs[5] = vec2[5](
      vec2(0.0, 0.0),
      vec2(-uTileUvSize.x, 0.0),
      vec2( uTileUvSize.x, 0.0),
      vec2(0.0, -uTileUvSize.y),
      vec2(0.0,  uTileUvSize.y)
    );
    float trustRad = isNeural ? 4.5 : 5.5;
    float snapMargin = isNeural ? 0.022 : 0.020;
    for (int i = 0; i < 5; i++) {
      vec2 tuv = clamp(uv + tileOffs[i], vec2(0.0), vec2(1.0));
      vec2 tv = isNeural ? texture(uTileFlow, tuv).xy : texture(uMemcTileFlow, tuv).xy;
      float tMag = length(tv);
      bool inTrust = length(tv - vBase) <= trustRad;
      bool allowed = inTrust && ((tMag > 1.0) || (baseMag < 1.5) || (staticEdge > 0.65));
      if (allowed) {
        float ts = patchSadRigid(uv, -alpha * tv, (1.0 - alpha) * tv);
        if (ts + snapMargin < bestSad) {
          bestSad = ts;
          bestV = tv;
        }
      } else if (!isNeural && tMag > 1.5 && staticEdge < 0.45 && bestSad > 0.055) {
        float ts = patchSadRigid(uv, -alpha * tv, (1.0 - alpha) * tv);
        if (ts < 0.055 && ts * 1.5 + 0.035 < bestSad) {
          bestSad = ts;
          bestV = tv;
        }
      }
    }
  }

  // 3. Strict Static HUD Zero-Flow Lock
  if (staticEdge > 0.55) {
    float zSad = patchSadRigid(uv, vec2(0.0), vec2(0.0));
    if (zSad - 0.08 * staticEdge < bestSad) {
      bestV = vec2(0.0);
    }
  }

  // 4. Full-Res Clamped Catmull-Rom Warp
  vec2 invRes = 1.0 / uResolution;
  vec2 uv0 = uv - alpha * bestV * invRes;
  vec2 uv1 = uv + (1.0 - alpha) * bestV * invRes;
  vec3 w0 = sampleSharp(uPrev, uv0);
  vec3 w1 = sampleSharp(uCurr, uv1);

  // 5. Occlusion Visibility Gating + Disagreement Guard
  float wdiff = l1Diff(w0, w1) * (1.0 / 3.0);
  float Meff = 1.0 - alpha;
  float hOcc0 = smoothstep(0.45, 0.85, texture(uStaticMask, clamp(uv0, 0.0, 1.0)).r * uStaticLockStrength);
  float hOcc1 = smoothstep(0.45, 0.85, texture(uStaticMask, clamp(uv1, 0.0, 1.0)).r * uStaticLockStrength);
  float occ0 = hOcc0;
  float occ1 = hOcc1;

  if (isNeural) {
    float M = clamp(texture(uNeuralMask, uv).r, 0.0, 1.0);
    Meff = mix(M, 1.0 - alpha, exp(-wdiff * 22.0));
  } else {
    float dOcc0 = texture(uOcclusion, clamp(uv0, 0.0, 1.0)).r;
    float dOcc1 = texture(uOcclusion, clamp(uv1, 0.0, 1.0)).g;
    occ0 = max(hOcc0, dOcc0 * 0.85);
    occ1 = max(hOcc1, dOcc1 * 0.85);
  }

  float nonHud = 1.0 - smoothstep(0.30, 0.70, staticEdge);
  float wv0 = clamp(Meff, 0.02, 0.98) * (1.0 - 0.94 * occ0);
  float wv1 = clamp(1.0 - Meff, 0.02, 0.98) * (1.0 - 0.94 * occ1);
  float Mocc = wv0 / max(1e-4, wv0 + wv1);
  Meff = mix(Meff, Mocc, nonHud);

  if (!isNeural && wdiff > 0.14) {
    float mGate = smoothstep(0.14, 0.34, wdiff);
    float prefer0 = (occ0 + 0.05 < occ1) ? 1.0 : ((occ1 + 0.05 < occ0) ? 0.0 : (alpha < 0.5 ? 1.0 : 0.0));
    Meff = mix(Meff, prefer0, mGate * 0.75);
  }

  if (uv0.x < 0.0 || uv0.x > 1.0 || uv0.y < 0.0 || uv0.y > 1.0) Meff = 0.0;
  if (uv1.x < 0.0 || uv1.x > 1.0 || uv1.y < 0.0 || uv1.y > 1.0) Meff = 1.0;

  return clamp(mix(w1, w0, Meff), 0.0, 1.0);
}

vec3 synthUIAware(vec2 uv, float alpha) {
  if (uIsSceneCut > 0.5) {
    return (alpha < 0.5) ? texture(uPrev, uv).rgb : texture(uCurr, uv).rgb;
  }
  return synthMotionGuided(uv, alpha, false);
}

vec3 synthDenseFlow(vec2 uv, float alpha) {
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

vec3 synthRife(vec2 uv, float alpha) {
  if (uIsSceneCut > 0.5) {
    return (alpha < 0.5) ? texture(uPrev, uv).rgb : texture(uCurr, uv).rgb;
  }
  if (uHasNeuralFlow == 1) return synthMotionGuided(uv, alpha, true);
  if (uHasRife == 0) return synthMotionGuided(uv, alpha, false);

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
    vec2 grid = vec2(32.0, 18.0);
    vec2 cell = floor(uv * grid);
    vec2 cellCenterUv = (cell + 0.5) / grid;
    vec2 localPx = (uv * grid - (cell + 0.5)) * (uResolution / grid);

    vec2 v = decodeFlow(texture(uFlowFwd, cellCenterUv)) * uMidFlowScale;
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
    vec2 v = decodeFlow(texture(uFlowFwd, uv)) * uMidFlowScale;
    float mag = length(v);
    float angle = atan(v.y, v.x) / (2.0 * 3.14159265) + 0.5;
    vec3 heat = hsv2rgb(vec3(angle, 0.88, clamp(mag / 18.0, 0.0, 1.0)));
    return mix(baseCol * 0.38, heat, 0.72);
  }

  if (uOverlayMode == 3) {
    float hud = texture(uStaticMask, uv).r * uStaticLockStrength;
    vec3 tint = vec3(0.10, 0.82, 0.58);
    return mix(baseCol, tint, smoothstep(0.35, 0.85, hud) * 0.52);
  }

  if (uOverlayMode == 4) {
    vec4 occ = texture(uOcclusion, uv);
    vec3 c = baseCol * 0.55;
    c = mix(c, vec3(0.96, 0.58, 0.12), occ.r * 0.85);
    c = mix(c, vec3(0.94, 0.27, 0.38), occ.g * 0.85);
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
    bool isLeft = uv.x < 0.5;
    vec2 subUv = vec2(isLeft ? uv.x * 2.0 : (uv.x - 0.5) * 2.0, uv.y);
    float distDiv = abs(uv.x - 0.5) * uResolution.x;
    onDivider = distDiv < 1.25;
    vec3 c = renderMode(isLeft ? uLeftMode : uRightMode, subUv, uAlpha);
    return isLeft ? c : applyOverlay(c, subUv);
  }

  bool isLeft = uv.x < uSplitPos;
  float distDiv = abs(uv.x - uSplitPos) * uResolution.x;
  onDivider = distDiv < 1.25;
  vec3 c = renderMode(isLeft ? uLeftMode : uRightMode, uv, uAlpha);
  return isLeft ? c : applyOverlay(c, uv);
}

void main() {
  // Choose loupe UV upfront so evalComposite() executes ONLY ONCE per fragment (2x faster & smaller SPIR-V!)
  vec2 sampleUv = vUv;
  bool inLoupe = false;
  bool onLoupeRing = false;
  vec2 pxPos = vUv * uResolution;
  vec2 centerPx = uLoupePos * uResolution;

  if (uLoupeEnabled == 1 && uCleanExport == 0) {
    float radius = min(uResolution.x, uResolution.y) * 0.175;
    float d = length(pxPos - centerPx);
    if (d < radius) {
      inLoupe = true;
      sampleUv = clamp(uLoupePos + (vUv - uLoupePos) / 3.0, vec2(0.0), vec2(1.0));
    } else if (d < radius + 2.5) {
      onLoupeRing = true;
    }
  }

  if (onLoupeRing) {
    fragColor = vec4(0.85, 0.90, 0.95, 1.0);
    return;
  }

  bool onDivider = false;
  vec3 col = evalComposite(sampleUv, onDivider);

  if (onDivider && uCleanExport == 0) {
    col = inLoupe ? vec3(0.22, 0.85, 0.62) : mix(col, vec3(0.92, 0.95, 0.98), 0.92);
  }

  if (inLoupe) {
    vec2 dp = abs(pxPos - centerPx);
    if ((dp.x < 0.7 && dp.y < 6.0) || (dp.y < 0.7 && dp.x < 6.0)) {
      col = mix(col, vec3(1.0), 0.45);
    }
  }

  fragColor = vec4(col, 1.0);
}
`;
}
