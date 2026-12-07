/**
 * Procedural Automotive & UI Synthetic Video Generators (1280x720)
 * Tailored specifically for testing real-time frame rate upscaling on:
 *   1. CarPlay Navigation Map (scrolling/panning dark vector map + static HUD chrome)
 *   2. Android Auto Split Dashboard (live map + kinetic scrolling list + periodic UI screen switches)
 *   3. High-Contrast UI Motion Stress Test (crisp typography feed, horizontal cards, rotating gauge)
 */

const STREET_NAMES_H = [
  'Market St', 'Mission St', 'Howard St', 'Folsom St', 'Harrison St',
  'Bryant St', 'Brannan St', 'Townsend St', 'King St', 'Berry St',
];

const STREET_NAMES_V = [
  '1st St', '2nd St', '3rd St', '4th St', '5th St',
  'Beale St', 'Main St', 'Spear St', 'Steuart St', 'Embarcadero',
];

const POIS = [
  { gx: 1.4, gy: 1.3, name: 'EV Supercharger', color: '#22c55e', tag: 'EV' },
  { gx: 2.6, gy: 2.4, name: 'Ferry Building', color: '#38bdf8', tag: 'P' },
  { gx: 0.7, gy: 3.2, name: 'Blue Bottle', color: '#f59e0b', tag: 'C' },
  { gx: 3.5, gy: 0.8, name: 'Salesforce Park', color: '#10b981', tag: 'G' },
  { gx: 4.3, gy: 2.7, name: 'Pier 14', color: '#38bdf8', tag: 'W' },
  { gx: 2.1, gy: 4.1, name: 'Oracle Park', color: '#f97316', tag: 'S' },
];

const AA_CARDS = [
  { title: 'Whole Foods Market', sub: '0.6 mi • Open until 10 PM', eta: '+3 min', badge: 'G', col: '#10b981' },
  { title: 'ChargePoint Fast DC', sub: '1.1 mi • 4 of 6 stalls free', eta: '+5 min', badge: '⚡', col: '#38bdf8' },
  { title: 'Sutter Stockton Garage', sub: '1.4 mi • $4/hr • 128 spaces', eta: '+6 min', badge: 'P', col: '#60a5fa' },
  { title: 'Sightglass Coffee', sub: '1.8 mi • 4.7 ★ (1.2k)', eta: '+8 min', badge: '☕', col: '#f59e0b' },
  { title: 'Shell Station — 4th St', sub: '2.2 mi • $4.89 Regular', eta: '+9 min', badge: 'F', col: '#ef4444' },
  { title: 'Embarcadero Center', sub: '2.5 mi • Parking + Dining', eta: '+11 min', badge: 'E', col: '#14b8a6' },
  { title: 'San Francisco Ferry', sub: '2.9 mi • Next boat 3:15 PM', eta: '+12 min', badge: '⛴', col: '#0ea5e9' },
  { title: 'Mission Bay Commons', sub: '3.4 mi • Quick stop', eta: '+14 min', badge: 'M', col: '#22c55e' },
];

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

/**
 * 3D Perspective Over-the-Shoulder (Chase-Cam) Navigation Map Renderer
 * True Apple Maps CarPlay / Google Maps Android Auto 3D driving view:
 *   - Tilted forward perspective with night-sky horizon atmospheric fog
 *   - Curving multi-lane boulevard with glowing blue route ribbon & animated chevrons
 *   - Perspective cross-streets, crosswalks, parks, and waterfront bay
 *   - Extruded 3D city buildings (shaded walls + rooftops) sorted back-to-front
 *   - 3D-anchored street labels, POI pins, and foreground navigation chevron puck
 */
function roadCenterX(z) {
  return Math.sin(z * 0.085) * 3.8 + Math.cos(z * 0.041) * 1.9;
}

function drawVectorMap(ctx, x, y, w, h, timeSec, opts = {}) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();

  const speedZ = opts.speedZ ?? 6.8; // world units/sec forward driving speed
  const camZ = timeSec * speedZ;
  const camX = roadCenterX(camZ + 1.2);
  const lookAheadX = roadCenterX(camZ + 7.5);
  const yawSlope = (lookAheadX - camX) * 0.075; // subtle steering turn anticipation

  const camH = 2.75;
  const cx = x + w * 0.52;
  const horizonY = y + h * 0.21;
  const focalX = w * 0.58;
  const focalY = h * 0.54;

  const project = (wx, wy, wz) => {
    const dz = wz - camZ;
    if (dz <= 0.25) return null;
    const dx = (wx - camX) - dz * yawSlope;
    const dy = camH - wy;
    const invZ = 1.0 / dz;
    return {
      x: cx + dx * focalX * invZ,
      y: horizonY + dy * focalY * invZ,
      dz,
      scale: invZ,
    };
  };

  // 1. Night Sky & Distant City Horizon Gradient
  const skyGrad = ctx.createLinearGradient(0, y, 0, horizonY + 18);
  skyGrad.addColorStop(0, '#09101c');
  skyGrad.addColorStop(0.65, '#101a2a');
  skyGrad.addColorStop(1, '#182436');
  ctx.fillStyle = skyGrad;
  ctx.fillRect(x, y, w, horizonY - y + 18);

  // Subtle distant skyline silhouette along horizon
  ctx.fillStyle = '#0e1624';
  for (let i = 0; i < 26; i++) {
    const bx = x + ((i * 67 - camX * 14) % (w + 120) + (w + 120)) % (w + 120) - 60;
    const bh = 8 + ((i * 29) % 24);
    const bw = 18 + ((i * 17) % 28);
    ctx.fillRect(bx, horizonY - bh + 2, bw, bh + 4);
  }

  // 2. Ground Plane with Horizon Depth Fog
  const groundGrad = ctx.createLinearGradient(0, horizonY, 0, y + h);
  groundGrad.addColorStop(0, '#182436');
  groundGrad.addColorStop(0.18, '#141c27');
  groundGrad.addColorStop(1, '#11161f');
  ctx.fillStyle = groundGrad;
  ctx.fillRect(x, horizonY, w, y + h - horizonY);

  // Waterfront Bay on far right side of the city
  const zFar = camZ + 46;
  const zNear = camZ + 0.55;
  const bayPts = [];
  for (let s = 0; s <= 22; s++) {
    const wz = zFar - (s / 22) * (zFar - zNear);
    const p = project(roadCenterX(wz) + 8.8, 0, wz);
    if (p) bayPts.push(p);
  }
  if (bayPts.length > 1) {
    ctx.fillStyle = '#0d2238';
    ctx.beginPath();
    ctx.moveTo(bayPts[0].x, bayPts[0].y);
    for (let i = 1; i < bayPts.length; i++) ctx.lineTo(bayPts[i].x, bayPts[i].y);
    ctx.lineTo(x + w + 40, y + h + 20);
    ctx.lineTo(x + w + 40, horizonY);
    ctx.closePath();
    ctx.fill();
  }

  // 3. Perspective Side-Streets & Park Plazas (back-to-front by cross-street index)
  const crossSpacing = 8.5;
  const minCross = Math.floor((camZ + 0.5) / crossSpacing);
  const maxCross = Math.ceil((camZ + 46) / crossSpacing);

  // Subtle green park patches between cross streets
  for (let ci = maxCross; ci >= minCross; ci--) {
    const z0 = ci * crossSpacing + 1.4;
    const z1 = (ci + 1) * crossSpacing - 1.4;
    if (z1 < camZ + 0.5) continue;
    const side = (ci % 3 === 0) ? -1 : (ci % 5 === 0 ? 1 : 0);
    if (side === 0) continue;
    const r0 = roadCenterX(z0);
    const r1 = roadCenterX(z1);
    const offIn = side * 3.0;
    const offOut = side * 7.8;
    const p00 = project(r0 + offIn, 0, Math.max(camZ + 0.4, z0));
    const p01 = project(r0 + offOut, 0, Math.max(camZ + 0.4, z0));
    const p11 = project(r1 + offOut, 0, z1);
    const p10 = project(r1 + offIn, 0, z1);
    if (p00 && p01 && p11 && p10) {
      const fog = Math.max(0.15, 1 - (z0 - camZ) / 48);
      ctx.fillStyle = `rgba(21, 52, 42, ${0.85 * fog})`;
      ctx.beginPath();
      ctx.moveTo(p00.x, p00.y);
      ctx.lineTo(p01.x, p01.y);
      ctx.lineTo(p11.x, p11.y);
      ctx.lineTo(p10.x, p10.y);
      ctx.closePath();
      ctx.fill();
    }
  }

  // Cross-streets intersecting the boulevard
  for (let ci = maxCross; ci >= minCross; ci--) {
    const cz = ci * crossSpacing;
    if (cz < camZ + 0.6 || cz > camZ + 45) continue;
    const halfW = 0.85;
    const rCenter = roadCenterX(cz);
    const zA = Math.max(camZ + 0.35, cz - halfW);
    const zB = cz + halfW;
    const pL0 = project(rCenter - 18, 0, zA);
    const pR0 = project(rCenter + 16, 0, zA);
    const pR1 = project(rCenter + 16, 0, zB);
    const pL1 = project(rCenter - 18, 0, zB);
    if (!pL0 || !pR0 || !pR1 || !pL1) continue;

    const fog = Math.max(0.12, 1 - (cz - camZ) / 46);
    ctx.fillStyle = `rgba(38, 49, 64, ${0.95 * fog})`;
    ctx.beginPath();
    ctx.moveTo(pL0.x, pL0.y);
    ctx.lineTo(pR0.x, pR0.y);
    ctx.lineTo(pR1.x, pR1.y);
    ctx.lineTo(pL1.x, pL1.y);
    ctx.closePath();
    ctx.fill();

    // Subtle center dashed line on cross-street
    const pCL = project(rCenter - 15, 0, cz);
    const pCR = project(rCenter + 13, 0, cz);
    if (pCL && pCR && fog > 0.25) {
      ctx.strokeStyle = `rgba(148, 163, 184, ${0.24 * fog})`;
      ctx.lineWidth = Math.max(1, 2.2 * pCL.scale);
      ctx.beginPath();
      ctx.moveTo(pCL.x, pCL.y);
      ctx.lineTo(pCR.x, pCR.y);
      ctx.stroke();
    }
  }

  // 4. Main Curving Multi-Lane Boulevard + Glowing Blue Navigation Route Ribbon
  const segCount = 38;
  const roadHalfW = 1.95;
  const routeHalfW = 0.52;

  for (let i = segCount - 1; i >= 0; i--) {
    const t0 = i / segCount;
    const t1 = (i + 1) / segCount;
    // Exponential Z spacing gives high geometric smoothness near camera & far horizon
    const z0 = camZ + 0.42 * Math.pow(108, t0);
    const z1 = camZ + 0.42 * Math.pow(108, t1);
    const rx0 = roadCenterX(z0);
    const rx1 = roadCenterX(z1);

    const aL0 = project(rx0 - roadHalfW, 0, z0);
    const aR0 = project(rx0 + roadHalfW, 0, z0);
    const aR1 = project(rx1 + roadHalfW, 0, z1);
    const aL1 = project(rx1 - roadHalfW, 0, z1);
    if (!aL0 || !aR0 || !aR1 || !aL1) continue;

    const fog = Math.max(0.08, 1 - (z0 - camZ) / 46);

    // Road asphalt surface (0.9px near-edge overlap prevents Canvas2D AA horizontal seams)
    ctx.fillStyle = `rgba(45, 58, 76, ${0.98 * fog + 0.02})`;
    ctx.beginPath();
    ctx.moveTo(aL0.x, aL0.y + 0.9);
    ctx.lineTo(aR0.x, aR0.y + 0.9);
    ctx.lineTo(aR1.x, aR1.y);
    ctx.lineTo(aL1.x, aL1.y);
    ctx.closePath();
    ctx.fill();

    // Crisp road shoulders / curbs
    ctx.strokeStyle = `rgba(100, 116, 139, ${0.75 * fog})`;
    ctx.lineWidth = Math.max(1, 3.2 * aL0.scale);
    ctx.beginPath();
    ctx.moveTo(aL0.x, aL0.y);
    ctx.lineTo(aL1.x, aL1.y);
    ctx.moveTo(aR0.x, aR0.y);
    ctx.lineTo(aR1.x, aR1.y);
    ctx.stroke();

    // Traffic indicator line along right curb
    const isAmberTraffic = Math.floor(z0 / 16) % 4 === 2;
    ctx.strokeStyle = isAmberTraffic
      ? `rgba(245, 158, 11, ${0.8 * fog})`
      : `rgba(34, 197, 94, ${0.65 * fog})`;
    ctx.lineWidth = Math.max(1, 4.0 * aR0.scale);
    ctx.beginPath();
    ctx.moveTo(aR0.x - 2 * aR0.scale, aR0.y);
    ctx.lineTo(aR1.x - 2 * aR1.scale, aR1.y);
    ctx.stroke();

    // Dashed lane divider lines (left & right lanes)
    if (Math.floor(z0 * 0.85) % 2 === 0) {
      for (const laneOff of [-0.95, 0.95]) {
        const l0 = project(rx0 + laneOff, 0, z0);
        const l1 = project(rx1 + laneOff, 0, z1);
        if (l0 && l1) {
          ctx.strokeStyle = `rgba(203, 213, 225, ${0.38 * fog})`;
          ctx.lineWidth = Math.max(0.8, 2.5 * l0.scale);
          ctx.beginPath();
          ctx.moveTo(l0.x, l0.y);
          ctx.lineTo(l1.x, l1.y);
          ctx.stroke();
        }
      }
    }

    // Active glowing blue navigation route ribbon (center lane, 0.9px overlap prevents seams)
    const rL0 = project(rx0 - routeHalfW, 0.01, z0);
    const rR0 = project(rx0 + routeHalfW, 0.01, z0);
    const rR1 = project(rx1 + routeHalfW, 0.01, z1);
    const rL1 = project(rx1 - routeHalfW, 0.01, z1);
    if (rL0 && rR0 && rR1 && rL1) {
      ctx.fillStyle = `rgba(56, 189, 248, ${0.88 * fog})`;
      ctx.beginPath();
      ctx.moveTo(rL0.x, rL0.y + 0.9);
      ctx.lineTo(rR0.x, rR0.y + 0.9);
      ctx.lineTo(rR1.x, rR1.y);
      ctx.lineTo(rL1.x, rL1.y);
      ctx.closePath();
      ctx.fill();

      // Crisp bright route edge borders
      ctx.strokeStyle = `rgba(186, 230, 253, ${0.65 * fog})`;
      ctx.lineWidth = Math.max(0.8, 2.2 * rL0.scale);
      ctx.beginPath();
      ctx.moveTo(rL0.x, rL0.y);
      ctx.lineTo(rL1.x, rL1.y);
      ctx.moveTo(rR0.x, rR0.y);
      ctx.lineTo(rR1.x, rR1.y);
      ctx.stroke();
    }
  }

  // Forward directional chevrons painted along the blue route ribbon
  const chevSpacing = 2.6;
  const minCh = Math.floor((camZ + 1.2) / chevSpacing);
  const maxCh = Math.ceil((camZ + 30) / chevSpacing);
  for (let ch = maxCh; ch >= minCh; ch--) {
    const cz = ch * chevSpacing;
    const rx = roadCenterX(cz);
    const tip = project(rx, 0.02, cz + 0.55);
    const left = project(rx - 0.34, 0.02, cz - 0.15);
    const right = project(rx + 0.34, 0.02, cz - 0.15);
    if (!tip || !left || !right) continue;
    const fog = Math.max(0.08, 1 - (cz - camZ) / 32);
    ctx.strokeStyle = `rgba(240, 249, 255, ${0.85 * fog})`;
    ctx.lineWidth = Math.max(1.2, 4.2 * tip.scale);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(left.x, left.y);
    ctx.lineTo(tip.x, tip.y);
    ctx.lineTo(right.x, right.y);
    ctx.stroke();
  }

  // Crosswalk zebra stripes at upcoming intersections
  for (let ci = maxCross; ci >= minCross; ci--) {
    const cz = ci * crossSpacing;
    if (cz < camZ + 1.0 || cz > camZ + 28) continue;
    const rC = roadCenterX(cz - 1.15);
    const fog = Math.max(0.1, 1 - (cz - camZ) / 30);
    ctx.fillStyle = `rgba(226, 232, 240, ${0.42 * fog})`;
    for (let s = -3; s <= 3; s++) {
      const sx = rC + s * 0.52;
      const p0 = project(sx - 0.14, 0.01, cz - 1.35);
      const p1 = project(sx + 0.14, 0.01, cz - 1.35);
      const p2 = project(sx + 0.14, 0.01, cz - 0.92);
      const p3 = project(sx - 0.14, 0.01, cz - 0.92);
      if (p0 && p1 && p2 && p3) {
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.lineTo(p3.x, p3.y);
        ctx.closePath();
        ctx.fill();
      }
    }
  }

  // 5. Extruded 3D City Buildings flanking both sides of the road (sorted back-to-front!)
  const bSpacing = 3.8;
  const minB = Math.floor((camZ + 0.9) / bSpacing);
  const maxB = Math.ceil((camZ + 44) / bSpacing);

  for (let bi = maxB; bi >= minB; bi--) {
    const bz = bi * bSpacing;
    // Leave clear gap around cross-streets
    const crossDist = Math.abs(((bz % crossSpacing) + crossSpacing) % crossSpacing);
    if (crossDist < 1.55 || crossDist > crossSpacing - 1.55) continue;

    const rCenter = roadCenterX(bz);
    const fog = Math.max(0.08, 1 - (bz - camZ) / 45);

    // Draw outer row then inner row on both left (-1) and right (+1) sides
    const placements = [
      { side: -1, dist: 7.4, salt: 11 },
      { side: 1, dist: 6.9, salt: 23 },
      { side: -1, dist: 4.1, salt: 37 },
      { side: 1, dist: 4.1, salt: 53 },
    ];

    for (const pl of placements) {
      const hHash = Math.abs((bi * 2654435761) ^ (pl.salt * 374761393)) % 100;
      if (hHash < 18) continue; // natural architectural gaps / plazas

      const bw = 1.6 + (hHash % 14) * 0.11;
      const bd = 1.7 + ((hHash * 7) % 12) * 0.11;
      const bh = 0.85 + ((hHash * 13) % 32) * 0.095; // varied 3D heights (low-rise & towers)

      const cxW = rCenter + pl.side * (pl.dist + bw * 0.25);
      const x0 = cxW - bw * 0.5;
      const x1 = cxW + bw * 0.5;
      const zFront = bz - bd * 0.5;
      const zBack = bz + bd * 0.5;
      if (zFront < camZ + 0.45) continue;

      // Project 8 box corners
      const bFL = project(x0, 0, zFront);
      const bFR = project(x1, 0, zFront);
      const bBL = project(x0, 0, zBack);
      const bBR = project(x1, 0, zBack);
      const tFL = project(x0, bh, zFront);
      const tFR = project(x1, bh, zFront);
      const tBL = project(x0, bh, zBack);
      const tBR = project(x1, bh, zBack);
      if (!bFL || !bFR || !bBL || !bBR || !tFL || !tFR || !tBL || !tBR) continue;

      // Side face facing the road (right wall for left-side buildings, left wall for right-side buildings)
      ctx.fillStyle = pl.side < 0
        ? `rgba(34, 46, 63, ${0.95 * fog})`
        : `rgba(27, 37, 51, ${0.95 * fog})`;
      ctx.beginPath();
      if (pl.side < 0) {
        ctx.moveTo(bFR.x, bFR.y);
        ctx.lineTo(bBR.x, bBR.y);
        ctx.lineTo(tBR.x, tBR.y);
        ctx.lineTo(tFR.x, tFR.y);
      } else {
        ctx.moveTo(bFL.x, bFL.y);
        ctx.lineTo(bBL.x, bBL.y);
        ctx.lineTo(tBL.x, tBL.y);
        ctx.lineTo(tFL.x, tFL.y);
      }
      ctx.closePath();
      ctx.fill();

      // Front face (facing camera)
      ctx.fillStyle = `rgba(30, 41, 56, ${0.96 * fog})`;
      ctx.beginPath();
      ctx.moveTo(bFL.x, bFL.y);
      ctx.lineTo(bFR.x, bFR.y);
      ctx.lineTo(tFR.x, tFR.y);
      ctx.lineTo(tFL.x, tFL.y);
      ctx.closePath();
      ctx.fill();

      // Subtle architectural floor band on taller towers
      if (bh > 2.2 && fog > 0.35) {
        const mFL = project(x0, bh * 0.55, zFront);
        const mFR = project(x1, bh * 0.55, zFront);
        if (mFL && mFR) {
          ctx.strokeStyle = `rgba(148, 163, 184, ${0.14 * fog})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(mFL.x, mFL.y);
          ctx.lineTo(mFR.x, mFR.y);
          ctx.stroke();
        }
      }

      // Rooftop polygon with crisp architectural edge
      ctx.fillStyle = `rgba(43, 56, 75, ${0.95 * fog})`;
      ctx.beginPath();
      ctx.moveTo(tFL.x, tFL.y);
      ctx.lineTo(tFR.x, tFR.y);
      ctx.lineTo(tBR.x, tBR.y);
      ctx.lineTo(tBL.x, tBL.y);
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = `rgba(148, 163, 184, ${0.16 * fog})`;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  // 6. 3D-Anchored Cross-Street Labels & Floating POI Pins (sorted back-to-front)
  for (let ci = maxCross; ci >= minCross; ci--) {
    const cz = ci * crossSpacing;
    if (cz < camZ + 2.2 || cz > camZ + 32) continue;
    const rC = roadCenterX(cz);
    const side = ci % 2 === 0 ? -1 : 1;
    const anchor = project(rC + side * 3.1, 0.35, cz);
    if (!anchor || anchor.x < x + 40 || anchor.x > x + w - 40) continue;

    const fog = Math.max(0.2, 1 - (cz - camZ) / 34);
    const name = STREET_NAMES_H[((ci % STREET_NAMES_H.length) + STREET_NAMES_H.length) % STREET_NAMES_H.length];
    const fontSize = Math.max(10, Math.min(14, Math.round(10 + 18 * anchor.scale)));

    ctx.save();
    ctx.globalAlpha = fog;
    ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    const tw = ctx.measureText(name).width;
    const pw = tw + 14;
    const ph = fontSize + 8;

    ctx.fillStyle = 'rgba(13, 19, 30, 0.88)';
    roundRect(ctx, anchor.x - pw * 0.5, anchor.y - ph * 0.5, pw, ph, 5);
    ctx.fill();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText(name, anchor.x, anchor.y + 0.5);
    ctx.restore();

    // Floating POI Pin every second block
    const poi = POIS[((ci % POIS.length) + POIS.length) % POIS.length];
    const poiSide = -side;
    const pinBase = project(rC + poiSide * 3.8, 0.4, cz + 3.2);
    const pinTop = project(rC + poiSide * 3.8, 1.9, cz + 3.2);
    if (pinBase && pinTop && pinTop.x > x + 60 && pinTop.x < x + w - 120 && cz + 3.2 < camZ + 28) {
      const pFog = Math.max(0.2, 1 - (cz + 3.2 - camZ) / 30);
      const rPin = Math.max(8, Math.min(13, 8 + 16 * pinTop.scale));
      ctx.save();
      ctx.globalAlpha = pFog;

      // Tether stem
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.35)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(pinBase.x, pinBase.y);
      ctx.lineTo(pinTop.x, pinTop.y + rPin);
      ctx.stroke();

      // Pin circle
      ctx.fillStyle = poi.color;
      ctx.beginPath();
      ctx.arc(pinTop.x, pinTop.y, rPin, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = '#081018';
      ctx.font = `800 ${Math.round(rPin * 0.85)}px -apple-system, sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(poi.tag, pinTop.x, pinTop.y + 0.5);

      // POI Name label
      const lblSize = Math.max(10, Math.min(13, Math.round(9.5 + 14 * pinTop.scale)));
      ctx.font = `600 ${lblSize}px -apple-system, sans-serif`;
      ctx.textAlign = 'left';
      const nw = ctx.measureText(poi.name).width;
      ctx.fillStyle = 'rgba(10, 14, 22, 0.86)';
      roundRect(ctx, pinTop.x + rPin + 5, pinTop.y - (lblSize + 6) * 0.5, nw + 12, lblSize + 6, 5);
      ctx.fill();
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(poi.name, pinTop.x + rPin + 11, pinTop.y + 0.5);
      ctx.restore();
    }
  }

  // 7. Foreground 3D Navigation Chevron Puck (perspectively foreshortened on road)
  const puckWorldZ = camZ + 2.15;
  const puckProj = project(roadCenterX(puckWorldZ), 0.06, puckWorldZ);
  const puckX = puckProj ? Math.max(x + 120, Math.min(x + w - 120, puckProj.x)) : cx;
  const puckY = puckProj ? Math.max(y + h * 0.65, Math.min(y + h * 0.84, puckProj.y)) : y + h * 0.78;

  ctx.save();
  ctx.translate(puckX, puckY);
  ctx.scale(1.0, 0.72); // 3D road-plane foreshortening!

  // Soft outer GPS halo
  ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
  ctx.beginPath();
  ctx.arc(0, 0, 42, 0, Math.PI * 2);
  ctx.fill();

  // Drop shadow
  ctx.fillStyle = 'rgba(0, 0, 0, 0.45)';
  ctx.beginPath();
  ctx.arc(0, 6, 25, 0, Math.PI * 2);
  ctx.fill();

  // Crisp white Apple/Google Maps 3D puck ring
  ctx.fillStyle = '#ffffff';
  ctx.beginPath();
  ctx.arc(0, 0, 24, 0, Math.PI * 2);
  ctx.fill();

  // Bold 3D forward chevron arrow
  ctx.fillStyle = '#0284c7';
  ctx.beginPath();
  ctx.moveTo(0, -16);
  ctx.lineTo(13, 11);
  ctx.lineTo(0, 4.5);
  ctx.lineTo(-13, 11);
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  ctx.restore();
}

/**
 * Scene 1: CarPlay Navigation Map (1280x720)
 * Moving vector map underneath razor-sharp static CarPlay dock, turn banner, ETA card, and speed limit sign.
 */
function renderCarPlayNav(ctx, w, h, t) {
  drawVectorMap(ctx, 88, 0, w - 88, h, t, { speedZ: 7.4 });

  // --- STATIC CARPLAY LEFT DOCK (0..88px) ---
  ctx.fillStyle = '#12151b';
  ctx.fillRect(0, 0, 88, h);
  ctx.fillStyle = 'rgba(255,255,255,0.09)';
  ctx.fillRect(87, 0, 1, h);

  // Clock & 5G signal (static HUD text!)
  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 22px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('2:48', 44, 38);

  // Signal bars
  for (let i = 0; i < 4; i++) {
    ctx.fillStyle = i < 3 ? '#f8fafc' : 'rgba(255,255,255,0.28)';
    const bh = 5 + i * 3;
    roundRect(ctx, 20 + i * 6, 70 - bh, 4, bh, 1.5);
    ctx.fill();
  }
  ctx.fillStyle = '#94a3b8';
  ctx.font = '700 11px -apple-system, sans-serif';
  ctx.fillText('5G', 60, 65);

  // Battery pill
  ctx.strokeStyle = 'rgba(255,255,255,0.55)';
  ctx.lineWidth = 1.5;
  roundRect(ctx, 27, 84, 30, 14, 3);
  ctx.stroke();
  ctx.fillStyle = '#22c55e';
  roundRect(ctx, 29.5, 86.5, 21, 9, 1.5);
  ctx.fill();

  // Dock App Icons
  const apps = [
    { y: 175, bg: '#0284c7', label: 'NAV', active: true },
    { y: 265, bg: '#16a34a', label: '♫', active: false },
    { y: 355, bg: '#2563eb', label: '☎', active: false },
    { y: 445, bg: '#334155', label: '🎙', active: false },
  ];
  for (const app of apps) {
    if (app.active) {
      ctx.fillStyle = 'rgba(255,255,255,0.12)';
      roundRect(ctx, 10, app.y - 34, 68, 68, 18);
      ctx.fill();
    }
    ctx.fillStyle = app.bg;
    roundRect(ctx, 16, app.y - 28, 56, 56, 14);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.font = app.label.length > 1 ? '800 15px -apple-system, sans-serif' : '700 24px -apple-system, sans-serif';
    ctx.fillText(app.label, 44, app.y + 1);
  }

  // Home button grid at bottom of dock
  ctx.fillStyle = '#cbd5e1';
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 3; c++) {
      roundRect(ctx, 26 + c * 14, h - 68 + r * 14, 9, 9, 2.5);
      ctx.fill();
    }
  }

  // --- STATIC TURN-BY-TURN BANNER (top-left over moving map!) ---
  ctx.save();
  ctx.shadowColor = 'rgba(0,0,0,0.45)';
  ctx.shadowBlur = 18;
  ctx.shadowOffsetY = 6;
  ctx.fillStyle = '#0f6a46';
  roundRect(ctx, 112, 22, 430, 108, 18);
  ctx.fill();
  ctx.restore();

  ctx.strokeStyle = 'rgba(255,255,255,0.16)';
  ctx.lineWidth = 1;
  roundRect(ctx, 112, 22, 430, 108, 18);
  ctx.stroke();

  // Turn right arrow icon
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 6;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(148, 102);
  ctx.lineTo(148, 62);
  ctx.quadraticCurveTo(148, 52, 158, 52);
  ctx.lineTo(186, 52);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(174, 40);
  ctx.lineTo(188, 52);
  ctx.lineTo(174, 64);
  ctx.stroke();

  // Crisp static white banner typography
  ctx.textAlign = 'left';
  ctx.fillStyle = '#ffffff';
  ctx.font = '800 32px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.fillText('0.4 mi', 210, 56);
  ctx.fillStyle = '#d1fae5';
  ctx.font = '600 20px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.fillText('Turn right onto Embarcadero', 210, 96);

  // Secondary lane-guidance pill directly beneath banner
  ctx.fillStyle = '#0a4d33';
  roundRect(ctx, 112, 134, 198, 34, 10);
  ctx.fill();
  ctx.fillStyle = '#a7f3d0';
  ctx.font = '700 13px -apple-system, sans-serif';
  ctx.fillText('THEN  ↱  Bay Bridge East', 126, 152);

  // --- STATIC ETA BOTTOM CARD ---
  ctx.save();
  ctx.shadowColor = 'rgba(0,0,0,0.45)';
  ctx.shadowBlur = 16;
  ctx.fillStyle = 'rgba(20, 24, 31, 0.94)';
  roundRect(ctx, 112, h - 98, 405, 76, 18);
  ctx.fill();
  ctx.restore();
  ctx.strokeStyle = 'rgba(255,255,255,0.10)';
  ctx.lineWidth = 1;
  roundRect(ctx, 112, h - 98, 405, 76, 18);
  ctx.stroke();

  ctx.textAlign = 'left';
  ctx.fillStyle = '#22c55e';
  ctx.font = '800 26px -apple-system, sans-serif';
  ctx.fillText('14 min', 134, h - 68);
  ctx.fillStyle = '#94a3b8';
  ctx.font = '600 15px -apple-system, sans-serif';
  ctx.fillText('6.2 mi  •  3:02 PM arrival', 134, h - 40);

  // End button
  ctx.fillStyle = '#dc2626';
  roundRect(ctx, 424, h - 81, 76, 42, 21);
  ctx.fill();
  ctx.fillStyle = '#ffffff';
  ctx.textAlign = 'center';
  ctx.font = '700 16px -apple-system, sans-serif';
  ctx.fillText('End', 462, h - 59);

  // --- STATIC RIGHT MAP CONTROLS + SPEED LIMIT ---
  // Speed limit sign
  ctx.fillStyle = '#f8fafc';
  roundRect(ctx, w - 92, 24, 68, 86, 10);
  ctx.fill();
  ctx.strokeStyle = '#0f172a';
  ctx.lineWidth = 3;
  roundRect(ctx, w - 87, 29, 58, 76, 7);
  ctx.stroke();
  ctx.fillStyle = '#0f172a';
  ctx.textAlign = 'center';
  ctx.font = '800 10px -apple-system, sans-serif';
  ctx.fillText('SPEED', w - 58, 43);
  ctx.fillText('LIMIT', w - 58, 54);
  ctx.font = '800 32px -apple-system, sans-serif';
  ctx.fillText('35', w - 58, 84);

  // Floating map buttons (+ / - / 3D)
  ctx.fillStyle = 'rgba(20, 24, 31, 0.92)';
  roundRect(ctx, w - 76, h - 186, 52, 162, 16);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.10)';
  ctx.lineWidth = 1;
  roundRect(ctx, w - 76, h - 186, 52, 162, 16);
  ctx.stroke();

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '700 22px -apple-system, sans-serif';
  ctx.fillText('+', w - 50, h - 156);
  ctx.fillStyle = 'rgba(255,255,255,0.12)';
  ctx.fillRect(w - 66, h - 132, 32, 1);
  ctx.fillStyle = '#e2e8f0';
  ctx.fillText('−', w - 50, h - 104);
  ctx.fillStyle = 'rgba(255,255,255,0.12)';
  ctx.fillRect(w - 66, h - 78, 32, 1);
  ctx.fillStyle = '#38bdf8';
  ctx.font = '800 14px -apple-system, sans-serif';
  ctx.fillText('3D', w - 50, h - 50);
}

/**
 * Scene 2: Android Auto Split Dashboard (Coolwalk)
 * Left: Live scrolling vector map. Right: Media player + Kinetic scrolling list.
 * Every 7.5 seconds, triggers a clean full-UI screen view switch to demonstrate Scene-Cut Detection!
 */
function renderAndroidAuto(ctx, w, h, t) {
  ctx.fillStyle = '#0c0f14';
  ctx.fillRect(0, 0, w, h);

  const cycle = t % 9.0;
  const isMediaModal = cycle > 6.8 && cycle < 8.4;

  const dockH = 68;
  const contentH = h - dockH - 24;

  if (isMediaModal) {
    // Full-screen UI view switch (triggers Scene-Cut Detection cleanly!)
    ctx.fillStyle = '#131820';
    roundRect(ctx, 16, 16, w - 32, contentH, 22);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Album art panel
    ctx.fillStyle = '#1e3a5f';
    roundRect(ctx, 64, 72, 360, 360, 24);
    ctx.fill();
    ctx.fillStyle = '#38bdf8';
    ctx.beginPath();
    ctx.arc(244, 252, 108, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#0c1929';
    ctx.beginPath();
    ctx.arc(244, 252, 38, 0, Math.PI * 2);
    ctx.fill();

    // Media metadata
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#38bdf8';
    ctx.font = '700 16px -apple-system, sans-serif';
    ctx.fillText('NOW PLAYING  •  ANDROID AUTO MEDIA', 474, 128);
    ctx.fillStyle = '#f8fafc';
    ctx.font = '800 44px -apple-system, sans-serif';
    ctx.fillText('Pacific Coast Drive', 474, 188);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '500 24px -apple-system, sans-serif';
    ctx.fillText('FM-84  •  Atlas (Remastered)', 474, 240);

    // Smooth moving progress bar
    const prog = ((t * 0.08) % 1);
    ctx.fillStyle = 'rgba(255,255,255,0.14)';
    roundRect(ctx, 474, 306, 700, 10, 5);
    ctx.fill();
    ctx.fillStyle = '#22c55e';
    roundRect(ctx, 474, 306, 700 * prog, 10, 5);
    ctx.fill();

    // Controls
    const labels = ['⏮', '⏸', '⏭', '♡'];
    labels.forEach((lbl, i) => {
      ctx.fillStyle = i === 1 ? '#f8fafc' : 'rgba(255,255,255,0.10)';
      ctx.beginPath();
      ctx.arc(520 + i * 110, 392, i === 1 ? 38 : 30, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = i === 1 ? '#0f172a' : '#f8fafc';
      ctx.textAlign = 'center';
      ctx.font = '700 24px -apple-system, sans-serif';
      ctx.fillText(lbl, 520 + i * 110, 394);
    });

    ctx.textAlign = 'left';
    ctx.fillStyle = '#f59e0b';
    ctx.font = '700 15px -apple-system, sans-serif';
    ctx.fillText('VIEW SWITCH EVENT — Scene-Cut Detector snaps cleanly without morphing', 474, 492);
  } else {
    // --- SPLIT VIEW: Left Map Card (760px) + Right Kinetic Scrolling List Card (476px) ---
    const mapX = 16;
    const mapY = 16;
    const mapW = Math.round((w - 48) * 0.61);
    const mapH = contentH;

    ctx.save();
    roundRect(ctx, mapX, mapY, mapW, mapH, 22);
    ctx.clip();
    drawVectorMap(ctx, mapX, mapY, mapW, mapH, t, { speedZ: 6.4 });

    // Top-left Android Auto green nav pill inside map
    ctx.fillStyle = '#0e6245';
    roundRect(ctx, mapX + 18, mapY + 18, Math.min(354, mapW - 36), 86, 16);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.font = '800 26px -apple-system, sans-serif';
    ctx.fillText('↑  0.8 mi', mapX + 38, mapY + 46);
    ctx.fillStyle = '#bbf7d0';
    ctx.font = '600 17px -apple-system, sans-serif';
    ctx.fillText('Continue on I-80 East', mapX + 38, mapY + 80);

    // Bottom ETA pill inside map
    ctx.fillStyle = 'rgba(18, 22, 29, 0.94)';
    roundRect(ctx, mapX + 18, mapY + mapH - 68, Math.min(240, mapW - 36), 50, 14);
    ctx.fill();
    ctx.fillStyle = '#22c55e';
    ctx.font = '800 20px -apple-system, sans-serif';
    ctx.fillText('18 min', mapX + 36, mapY + mapH - 43);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 14px -apple-system, sans-serif';
    ctx.fillText('8.4 mi • 3:06', mapX + 114, mapY + mapH - 43);
    ctx.restore();

    // Right panel: Top compact Now Playing + Bottom kinetic scrolling Stops list
    const rx = mapX + mapW + 16;
    const rw = w - rx - 16;

    // Top media card (158px)
    ctx.fillStyle = '#171c24';
    roundRect(ctx, rx, 16, rw, 152, 22);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = '#0ea5e9';
    roundRect(ctx, rx + 18, 34, 86, 86, 14);
    ctx.fill();
    ctx.fillStyle = '#082f49';
    ctx.font = '800 32px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('♫', rx + 61, 78);

    ctx.textAlign = 'left';
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 20px -apple-system, sans-serif';
    ctx.fillText('Pacific Coast Drive', rx + 120, 58);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '500 15px -apple-system, sans-serif';
    ctx.fillText('FM-84 • Highway Radio', rx + 120, 84);

    // Progress bar
    const pRatio = (t * 0.12) % 1;
    ctx.fillStyle = 'rgba(255,255,255,0.14)';
    roundRect(ctx, rx + 120, 108, rw - 142, 6, 3);
    ctx.fill();
    ctx.fillStyle = '#38bdf8';
    roundRect(ctx, rx + 120, 108, (rw - 142) * pRatio, 6, 3);
    ctx.fill();

    // Bottom Kinetic Scrolling List Card (independent vertical motion vs map!)
    const listY = 184;
    const listH = contentH - 168;
    ctx.save();
    roundRect(ctx, rx, listY, rw, listH, 22);
    ctx.fillStyle = '#151a22';
    ctx.fill();
    ctx.clip();

    // Scrolling items container (below static header)
    const headerH = 54;
    ctx.save();
    ctx.beginPath();
    ctx.rect(rx, listY + headerH, rw, listH - headerH);
    ctx.clip();

    const rowH = 88;
    const totalH = AA_CARDS.length * rowH;
    const scrollPx = (t * 142) % totalH;

    for (let rep = -1; rep <= 1; rep++) {
      for (let i = 0; i < AA_CARDS.length; i++) {
        const item = AA_CARDS[i];
        const iy = listY + headerH + 8 + i * rowH + rep * totalH - scrollPx;
        if (iy + rowH < listY + headerH || iy > listY + listH) continue;

        ctx.fillStyle = '#1e2530';
        roundRect(ctx, rx + 14, iy, rw - 28, rowH - 10, 14);
        ctx.fill();

        ctx.fillStyle = item.col;
        ctx.beginPath();
        ctx.arc(rx + 46, iy + (rowH - 10) / 2, 19, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#081018';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.font = '800 15px -apple-system, sans-serif';
        ctx.fillText(item.badge, rx + 46, iy + (rowH - 10) / 2 + 0.5);

        ctx.textAlign = 'left';
        ctx.fillStyle = '#f1f5f9';
        ctx.font = '700 17px -apple-system, sans-serif';
        ctx.fillText(item.title, rx + 78, iy + 27);
        ctx.fillStyle = '#94a3b8';
        ctx.font = '500 13px -apple-system, sans-serif';
        ctx.fillText(item.sub, rx + 78, iy + 52);

        ctx.textAlign = 'right';
        ctx.fillStyle = '#22c55e';
        ctx.font = '700 14px -apple-system, sans-serif';
        ctx.fillText(item.eta, rx + rw - 28, iy + 39);
      }
    }
    ctx.restore();

    // Static header over scrolling list (tests sharp HUD boundary right above moving text!)
    ctx.fillStyle = '#19202a';
    ctx.fillRect(rx, listY, rw, headerH);
    ctx.fillStyle = 'rgba(255,255,255,0.08)';
    ctx.fillRect(rx, listY + headerH - 1, rw, 1);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '700 15px -apple-system, sans-serif';
    ctx.fillText('ALONG YOUR ROUTE', rx + 20, listY + 28);
    ctx.textAlign = 'right';
    ctx.fillStyle = '#38bdf8';
    ctx.font = '600 13px -apple-system, sans-serif';
    ctx.fillText('8 stops', rx + rw - 20, listY + 28);

    ctx.restore();
  }

  // --- STATIC ANDROID AUTO BOTTOM DOCK ---
  const dy = h - dockH;
  ctx.fillStyle = '#0e1116';
  ctx.fillRect(0, dy, w, dockH);
  ctx.fillStyle = 'rgba(255,255,255,0.08)';
  ctx.fillRect(0, dy, w, 1);

  // App drawer dots
  ctx.fillStyle = '#e2e8f0';
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      ctx.beginPath();
      ctx.arc(36 + c * 9, dy + 25 + r * 9, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Center dock icons
  const dockIcons = [
    { x: w / 2 - 150, bg: '#0284c7', t: 'NAV' },
    { x: w / 2 - 50, bg: '#16a34a', t: '♫' },
    { x: w / 2 + 50, bg: '#2563eb', t: '☎' },
    { x: w / 2 + 150, bg: '#475569', t: '⚙' },
  ];
  for (const di of dockIcons) {
    ctx.fillStyle = di.bg;
    roundRect(ctx, di.x - 24, dy + 11, 48, 46, 13);
    ctx.fill();
    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = di.t.length > 1 ? '800 13px -apple-system, sans-serif' : '700 20px -apple-system, sans-serif';
    ctx.fillText(di.t, di.x, dy + 35);
  }

  // Right status clock
  ctx.textAlign = 'right';
  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 18px -apple-system, sans-serif';
  ctx.fillText('2:48 PM   •   5G   84%', w - 28, dy + 35);
}

/**
 * Scene 3: High-Contrast UI & Automotive Cluster Motion Stress Test
 * Crisp 1px vector grid, high-speed horizontal carousel, vertical text feed, and live rotating digital speedometer.
 */
function renderUIStressTest(ctx, w, h, t) {
  ctx.fillStyle = '#0e1116';
  ctx.fillRect(0, 0, w, h);

  // Top static header bar (0..64)
  ctx.fillStyle = '#151921';
  ctx.fillRect(0, 0, w, 64);
  ctx.fillStyle = 'rgba(255,255,255,0.09)';
  ctx.fillRect(0, 63, w, 1);

  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 18px -apple-system, sans-serif';
  ctx.fillText('UI MOTION STRESS BENCHMARK', 28, 33);
  ctx.fillStyle = '#94a3b8';
  ctx.font = '500 14px -apple-system, sans-serif';
  ctx.fillText('1px Vector Lines  •  Multi-Axis Kinetic Scroll  •  Static HUD Overlays', 330, 33);

  // Section 1: High-speed horizontal ticker + cards (y = 82..276)
  ctx.save();
  ctx.beginPath();
  ctx.rect(24, 82, w - 48, 194);
  ctx.clip();

  // Subtle moving 1px grid
  const gridShift = (t * 210) % 40;
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
  ctx.lineWidth = 1;
  for (let gx = 24 - gridShift; gx < w - 24; gx += 40) {
    ctx.beginPath();
    ctx.moveTo(gx, 82);
    ctx.lineTo(gx, 276);
    ctx.stroke();
  }
  for (let gy = 82; gy <= 276; gy += 32) {
    ctx.beginPath();
    ctx.moveTo(24, gy);
    ctx.lineTo(w - 24, gy);
    ctx.stroke();
  }

  // Sliding horizontal cards
  const cardW = 310;
  const gap = 24;
  const stride = cardW + gap;
  const labels = [
    ['ROUTE A-12', 'Embarcadero Express', '#38bdf8', '64 MPH'],
    ['TYPOGRAPHY', 'Aa Bb Cc 0123456789', '#22c55e', '14px CRISP'],
    ['CONTRAST', 'Sharp Edge Preservation', '#f59e0b', 'ZERO HALO'],
    ['VECTOR MAP', 'Sub-Pixel Street Lock', '#14b8a6', '1px LINES'],
    ['TELEMETRY', 'Bidirectional Warping', '#60a5fa', 'OCCLUSION'],
  ];
  const scrollX = (t * 260) % (stride * labels.length);
  for (let rep = -1; rep <= 1; rep++) {
    for (let i = 0; i < labels.length; i++) {
      const cx = 24 + i * stride + rep * (stride * labels.length) - scrollX;
      if (cx + cardW < 0 || cx > w) continue;
      const [kicker, title, col, badge] = labels[i];
      ctx.fillStyle = '#181e28';
      roundRect(ctx, cx, 102, cardW, 154, 16);
      ctx.fill();
      ctx.strokeStyle = 'rgba(255,255,255,0.12)';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.fillStyle = col;
      ctx.fillRect(cx + 20, 124, 34, 4);
      ctx.font = '700 12px -apple-system, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(kicker, cx + 20, 146);
      ctx.fillStyle = '#f8fafc';
      ctx.font = '700 22px -apple-system, sans-serif';
      ctx.fillText(title, cx + 20, 182);

      // Sharp hairline test bars inside card
      for (let b = 0; b < 8; b++) {
        ctx.fillStyle = b % 2 === 0 ? '#e2e8f0' : '#475569';
        ctx.fillRect(cx + 20 + b * 6, 212, 2, 20);
      }
      ctx.fillStyle = col;
      ctx.font = '700 13px monospace';
      ctx.fillText(badge, cx + 82, 224);
    }
  }

  // Static translucent HUD badge floating RIGHT OVER the moving cards!
  ctx.fillStyle = 'rgba(14, 17, 22, 0.94)';
  roundRect(ctx, w / 2 - 125, 148, 250, 56, 12);
  ctx.fill();
  ctx.strokeStyle = 'rgba(34, 197, 94, 0.7)';
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = '#f8fafc';
  ctx.textAlign = 'center';
  ctx.font = '700 15px -apple-system, sans-serif';
  ctx.fillText('STATIC FLOATING HUD', w / 2, 170);
  ctx.fillStyle = '#22c55e';
  ctx.font = '600 12px monospace';
  ctx.fillText('LOCKED AT (0, 0) FLOW', w / 2, 190);
  ctx.restore();

  // Section 2 Left: Digital Automotive Speedometer Gauge (rotational motion)
  const sec2H = Math.max(260, h - 322);
  const gaugeW = Math.min(520, Math.round((w - 72) * 0.41));
  const gx = 24 + gaugeW * 0.5;
  const gy = 298 + sec2H * 0.52;
  const gr = Math.min(165, Math.min(gaugeW, sec2H) * 0.41);
  ctx.fillStyle = '#141820';
  roundRect(ctx, 24, 298, gaugeW, sec2H, 20);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.lineWidth = 1;
  ctx.stroke();

  const startA = Math.PI * 0.75;
  const endA = Math.PI * 2.25;
  ctx.strokeStyle = '#252d3a';
  ctx.lineWidth = 16;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.arc(gx, gy, gr, startA, endA);
  ctx.stroke();

  const speedNorm = 0.5 + 0.42 * Math.sin(t * 1.45);
  const mph = Math.round(15 + speedNorm * 95);
  const curA = startA + (endA - startA) * speedNorm;

  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 16;
  ctx.beginPath();
  ctx.arc(gx, gy, gr, startA, curA);
  ctx.stroke();

  // Tick marks
  for (let i = 0; i <= 24; i++) {
    const a = startA + (endA - startA) * (i / 24);
    const major = i % 4 === 0;
    const r0 = gr - (major ? 26 : 18);
    const r1 = gr - 10;
    ctx.strokeStyle = major ? '#cbd5e1' : '#475569';
    ctx.lineWidth = major ? 2.5 : 1.5;
    ctx.beginPath();
    ctx.moveTo(gx + Math.cos(a) * r0, gy + Math.sin(a) * r0);
    ctx.lineTo(gx + Math.cos(a) * r1, gy + Math.sin(a) * r1);
    ctx.stroke();
  }

  // Moving needle
  ctx.strokeStyle = '#ef4444';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(gx, gy);
  ctx.lineTo(gx + Math.cos(curA) * (gr - 32), gy + Math.sin(curA) * (gr - 32));
  ctx.stroke();

  ctx.fillStyle = '#1e2530';
  ctx.beginPath();
  ctx.arc(gx, gy, Math.min(54, gr * 0.34), 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#f8fafc';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = '800 36px monospace';
  ctx.fillText(String(mph), gx, gy - 6);
  ctx.fillStyle = '#94a3b8';
  ctx.font = '700 13px -apple-system, sans-serif';
  ctx.fillText('MPH', gx, gy + 22);

  // Section 2 Right: Smooth Vertical Crisp Text List (vertical motion)
  const lx = 24 + gaugeW + 24;
  const lw = w - lx - 24;
  ctx.save();
  roundRect(ctx, lx, 298, lw, sec2H, 20);
  ctx.fillStyle = '#141820';
  ctx.fill();
  ctx.clip();

  const rowH = 62;
  const rows = [
    ['01', 'Turn-by-Turn Vector Street Labels', 'Sharp 14px Sans'],
    ['02', 'CarPlay & Android Auto Projection', '15–30 FPS → 60–120 FPS'],
    ['03', 'Static HUD Edge Protection', 'Zero Haloing'],
    ['04', 'Forward-Backward Occlusion Mask', 'Clean Disocclusion'],
    ['05', 'Catmull-Rom Clamped Sharpening', 'Zero Text Ringing'],
    ['06', 'Scene-Cut Screen Switch Guard', 'Instant Clean Snap'],
    ['07', 'Hierarchical Bidirectional Flow', '4-Level Pyramid'],
    ['08', 'Sub-Pixel Parabolic Refinement', 'Smooth Panning'],
  ];
  const totalListH = rows.length * rowH;
  const scrollY = (t * 155) % totalListH;

  for (let rep = -1; rep <= 1; rep++) {
    for (let i = 0; i < rows.length; i++) {
      const ry = 304 + i * rowH + rep * totalListH - scrollY;
      if (ry + rowH < 298 || ry > 298 + sec2H) continue;
      const [num, heading, tag] = rows[i];

      ctx.fillStyle = i % 2 === 0 ? '#19202b' : '#161b24';
      roundRect(ctx, lx + 14, ry + 4, lw - 28, rowH - 8, 10);
      ctx.fill();

      ctx.fillStyle = '#38bdf8';
      ctx.font = '700 14px monospace';
      ctx.textAlign = 'left';
      ctx.fillText(num, lx + 30, ry + rowH / 2);

      ctx.fillStyle = '#f1f5f9';
      ctx.font = '600 17px -apple-system, sans-serif';
      ctx.fillText(heading, lx + 68, ry + rowH / 2);

      ctx.fillStyle = '#94a3b8';
      ctx.textAlign = 'right';
      ctx.font = '600 13px monospace';
      ctx.fillText(tag, lx + lw - 30, ry + rowH / 2);
    }
  }
  ctx.restore();
}

export class SyntheticSceneSource {
  constructor(width = 1280, height = 720) {
    this.canvas = document.createElement('canvas');
    this.canvas.width = width;
    this.canvas.height = height;
    this.ctx = this.canvas.getContext('2d');
    this.sceneId = 'carplay-nav';
    this.simTime = 0;
  }

  setSize(width, height) {
    const w = Math.max(480, Math.round(width));
    const h = Math.max(320, Math.round(height));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  setScene(sceneId) {
    this.sceneId = sceneId;
  }

  reset() {
    this.simTime = 0;
  }

  renderAt(timeSec) {
    this.simTime = timeSec;
    const { ctx, canvas } = this;
    const w = canvas.width;
    const h = canvas.height;

    if (this.sceneId === 'android-auto') {
      renderAndroidAuto(ctx, w, h, timeSec);
    } else if (this.sceneId === 'ui-stress') {
      renderUIStressTest(ctx, w, h, timeSec);
    } else {
      renderCarPlayNav(ctx, w, h, timeSec);
    }
    return canvas;
  }
}
