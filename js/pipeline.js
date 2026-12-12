// AnonFace pipeline for the browser - a port of the Android app's Pipeline.java (keep the constants in sync).
//
// photo -> YuNet eyes -> head-and-shoulders crop -> MODNet cut-out (rim shrunk 2 px) on a flat backdrop
// -> (hidden) ROUNDS x [random neighbour pixel swaps -> RestoreFormer++ -> crop back to the original outline]
// -> blend back -> ZipDepth (body pass + zoomed face pass) -> textures for the viewer.
// Everything runs on the device; nothing is uploaded.

export const P_W = 768, P_H = 1024;            // portrait crop
export const DEPTH_W = 384, DEPTH_H = 512;
const WIDTH_E_MIN = 4.4, WIDTH_E_MAX = 6.4;    // portrait width in eye distances (zooms in for close-ups)
const FFHQ_EX = 255.94, FFHQ_EY = 240.07, FFHQ_E = 125.92;
const ROUNDS = 3;                              // swap -> restore -> crop, repeated
const SWAP_WORK = 128;                         // swaps happen on the 512 face shrunk to this size
const SWAP_FRAC = 0.60;                        // share of the person's pixels that swap each round
const SWAP_DIST = 2;                           // max swap distance (px at SWAP_WORK)
const SWAP_MAX_DV = 0.25 * 255;                // a swap may change a pixel's HSV value by at most 25%
const SWAP_TRIES = 5;                          // neighbours tried per pixel before giving up
const ERODE = 2;                               // shrink the cut-out rim so no background fringe survives
const BG = [34, 36, 42];                       // flat backdrop the anonymizer sees instead of the real background
const MATTE_W = 480, MATTE_H = 640;
const FACE_WIN_E = 4.2, FACE_WIN_EYE_Y = 0.40, FACE_DETAIL = 0.9;
const F_PASSES = 0.82, F_DEPTH = 0.97;         // progress: where the passes / depth stages end

const clamp01 = v => (v < 0 ? 0 : v > 1 ? 1 : v);
const smooth = t => { t = clamp01(t); return t * t * (3 - 2 * t); };
/** Let the browser paint (progress, face card) before the next heavy step. */
export const nextFrame = () => new Promise(r => requestAnimationFrame(() => setTimeout(r, 0)));

// ------------------------------------------------------------------ images: {w, h, d: Uint8ClampedArray RGBA}

function newImg(w, h) {
  const d = new Uint8ClampedArray(w * h * 4);
  for (let i = 3; i < d.length; i += 4) d[i] = 255;
  return { w, h, d };
}

const copyImg = im => ({ w: im.w, h: im.h, d: im.d.slice() });

export function canvasOf(im) {
  const c = document.createElement('canvas');
  c.width = im.w;
  c.height = im.h;
  c.getContext('2d').putImageData(new ImageData(im.d, im.w, im.h), 0, 0);
  return c;
}

/** Draw any canvas/image scaled to w x h with the browser's filtering and read it back. */
function scaled(src, w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = 'high';
  g.drawImage(src, 0, 0, w, h);
  return { w, h, d: g.getImageData(0, 0, w, h).data };
}

/** Bilinear RGB sample (pixel-centre convention) into out[o..o+2]; clamp-to-edge, or black when off-image if asked. */
function sampleRGB(d, w, h, x, y, out, o, blackOutside) {
  if (blackOutside && (x < -0.5 || y < -0.5 || x > w - 0.5 || y > h - 0.5)) {
    out[o] = out[o + 1] = out[o + 2] = 0;
    return;
  }
  x = x < 0 ? 0 : x > w - 1 ? w - 1 : x;
  y = y < 0 ? 0 : y > h - 1 ? h - 1 : y;
  const x0 = x | 0, y0 = y | 0;
  const x1 = x0 + 1 < w ? x0 + 1 : w - 1, y1 = y0 + 1 < h ? y0 + 1 : h - 1;
  const fx = x - x0, fy = y - y0;
  const a = (y0 * w + x0) * 4, b = (y0 * w + x1) * 4, c = (y1 * w + x0) * 4, e = (y1 * w + x1) * 4;
  for (let k = 0; k < 3; k++) {
    const top = d[a + k] * (1 - fx) + d[b + k] * fx;
    const bot = d[c + k] * (1 - fx) + d[e + k] * fx;
    out[o + k] = top * (1 - fy) + bot * fy;
  }
}

function resizeImg(im, nw, nh) {
  const out = newImg(nw, nh), sx = im.w / nw, sy = im.h / nh;
  for (let y = 0; y < nh; y++) {
    const fy = (y + 0.5) * sy - 0.5;
    for (let x = 0; x < nw; x++) sampleRGB(im.d, im.w, im.h, (x + 0.5) * sx - 0.5, fy, out.d, (y * nw + x) * 4, false);
  }
  return out;
}

/** RGBA -> planar RGB floats, value = px/255 * mul + add. */
function toPlanar(im, mul, add) {
  const n = im.w * im.h, out = new Float32Array(3 * n), k = mul / 255, d = im.d;
  for (let i = 0; i < n; i++) {
    out[i] = d[i * 4] * k + add;
    out[n + i] = d[i * 4 + 1] * k + add;
    out[2 * n + i] = d[i * 4 + 2] * k + add;
  }
  return out;
}

// ------------------------------------------------------------------ float maps

function sampleF(a, w, h, x, y, outside) {
  if (x < -0.5 || y < -0.5 || x > w - 0.5 || y > h - 0.5) return outside;
  x = x < 0 ? 0 : x > w - 1 ? w - 1 : x;
  y = y < 0 ? 0 : y > h - 1 ? h - 1 : y;
  const x0 = x | 0, y0 = y | 0;
  const x1 = x0 + 1 < w ? x0 + 1 : w - 1, y1 = y0 + 1 < h ? y0 + 1 : h - 1;
  const fx = x - x0, fy = y - y0;
  const top = a[y0 * w + x0] * (1 - fx) + a[y0 * w + x1] * fx;
  const bot = a[y1 * w + x0] * (1 - fx) + a[y1 * w + x1] * fx;
  return top * (1 - fy) + bot * fy;
}

function resizeF(a, w, h, nw, nh) {
  const out = new Float32Array(nw * nh), sx = w / nw, sy = h / nh;
  for (let y = 0; y < nh; y++) {
    const fy = (y + 0.5) * sy - 0.5;
    for (let x = 0; x < nw; x++) out[y * nw + x] = sampleF(a, w, h, (x + 0.5) * sx - 0.5, fy, 0);
  }
  return out;
}

/** Grey erosion (min filter) over a disk of radius r, clamped edges. */
function erode(a, w, h, r) {
  const off = [];
  for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) if (dx * dx + dy * dy <= r * r) off.push([dx, dy]);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = Infinity;
      for (const [dx, dy] of off) {
        const yy = Math.min(h - 1, Math.max(0, y + dy)), xx = Math.min(w - 1, Math.max(0, x + dx));
        const v = a[yy * w + xx];
        if (v < m) m = v;
      }
      out[y * w + x] = m;
    }
  }
  return out;
}

/** Exact separable gaussian, clamped edges. */
function gaussian(a, w, h, sigma) {
  const r = Math.max(1, Math.ceil(sigma * 3)), k = new Float32Array(2 * r + 1);
  let sum = 0;
  for (let i = -r; i <= r; i++) sum += (k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)));
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += a[row + Math.min(w - 1, Math.max(0, x + i))] * k[i + r];
      tmp[row + x] = s;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) s += tmp[Math.min(h - 1, Math.max(0, y + i)) * w + x] * k[i + r];
      out[y * w + x] = s;
    }
  }
  return out;
}

/** Gaussian approximated by three box blurs. */
function gaussianFast(a, w, h, sigma) {
  const n = 3;
  let wl = Math.floor(Math.sqrt((12 * sigma * sigma) / n + 1));
  if (wl % 2 === 0) wl--;
  const wu = wl + 2;
  const m = Math.round((12 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4));
  let cur = a.slice();
  const tmp = new Float32Array(w * h);
  for (let i = 0; i < n; i++) {
    const r = ((i < m ? wl : wu) - 1) / 2, inv = 1 / (2 * r + 1);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let acc = 0;
      for (let j = -r - 1; j < r; j++) acc += cur[row + Math.min(w - 1, Math.max(0, j))];
      for (let x = 0; x < w; x++) {
        acc += cur[row + Math.min(w - 1, x + r)] - cur[row + Math.max(0, x - r - 1)];
        tmp[row + x] = acc * inv;
      }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let j = -r - 1; j < r; j++) acc += tmp[Math.min(h - 1, Math.max(0, j)) * w + x];
      for (let y = 0; y < h; y++) {
        acc += tmp[Math.min(h - 1, y + r) * w + x] - tmp[Math.max(0, y - r - 1) * w + x];
        cur[y * w + x] = acc * inv;
      }
    }
  }
  return cur;
}

function maxFilter(a, w, h, r) {
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = -Infinity;
      for (let i = Math.max(0, x - r); i <= Math.min(w - 1, x + r); i++) m = Math.max(m, a[y * w + i]);
      tmp[y * w + x] = m;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = -Infinity;
      for (let i = Math.max(0, y - r); i <= Math.min(h - 1, y + r); i++) m = Math.max(m, tmp[i * w + x]);
      out[y * w + x] = m;
    }
  }
  return out;
}

/** Maps values to 0..1 by the 2nd / 99.5th percentile over the foreground pixels. */
function normFg(d, fg) {
  const v = [];
  for (let i = 0; i < d.length; i++) if (fg[i]) v.push(d[i]);
  const s = Float32Array.from(v).sort(), n = s.length;
  const lo = s[Math.floor(0.02 * (n - 1))], hi = s[Math.floor(0.995 * (n - 1))];
  const inv = 1 / Math.max(hi - lo, 1e-9), out = new Float32Array(d.length);
  for (let i = 0; i < d.length; i++) out[i] = clamp01((d[i] - lo) * inv);
  return out;
}

function threshold(a, t) {
  const out = new Uint8Array(a.length);
  let n = 0;
  for (let i = 0; i < a.length; i++) if ((out[i] = a[i] > t ? 1 : 0)) n++;
  if (n < a.length / 100) out.fill(1);   // matte failed: treat everything as subject
  return out;
}

/** Small seedable PRNG (mulberry32). */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------------ models

async function run(sess, data, dims) {
  const out = await sess.run({ [sess.inputNames[0]]: new ort.Tensor('float32', data, dims) });
  return out[sess.outputNames[0]].data;
}

/** YuNet (OpenCV Zoo): eye midpoint + eye distance of the biggest confident face, in photo pixels, or null. */
async function detectEyes(sess, photo) {
  const W = photo.width, H = photo.height, k = 640 / Math.max(W, H);
  const c = document.createElement('canvas');
  c.width = c.height = 640;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#000';
  g.fillRect(0, 0, 640, 640);
  g.drawImage(photo, 0, 0, Math.round(W * k), Math.round(H * k));
  const d = g.getImageData(0, 0, 640, 640).data, n = 640 * 640, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {     // BGR, 0..255
    x[i] = d[i * 4 + 2];
    x[n + i] = d[i * 4 + 1];
    x[2 * n + i] = d[i * 4];
  }
  const out = await sess.run({ [sess.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, 640, 640]) });
  let best = null;
  for (const st of [8, 16, 32]) {
    const cols = 640 / st, cls = out['cls_' + st].data, obj = out['obj_' + st].data;
    const bb = out['bbox_' + st].data, kp = out['kps_' + st].data;
    for (let i = 0; i < cls.length; i++) {
      const score = Math.sqrt(clamp01(cls[i]) * clamp01(obj[i]));
      if (score <= 0.6) continue;
      const w = Math.exp(bb[i * 4 + 2]) * st;
      if (best && w <= best.w) continue;
      const r = Math.floor(i / cols), cc = i % cols;
      const ex1 = (kp[i * 10] + cc) * st, ey1 = (kp[i * 10 + 1] + r) * st;
      const ex2 = (kp[i * 10 + 2] + cc) * st, ey2 = (kp[i * 10 + 3] + r) * st;
      best = { w, mx: (ex1 + ex2) / 2 / k, my: (ey1 + ey2) / 2 / k, e: Math.hypot(ex2 - ex1, ey2 - ey1) / k };
    }
  }
  return best;
}

// ================================================================== prepare (once per photo)

export async function prepare(photo, models, cb) {
  cb.stage('detect', 'Finding your face', 0, 0.35);
  await nextFrame();
  const W = photo.width, H = photo.height;
  let eyes = await detectEyes(models.yunet, photo);
  const faceFound = !!eyes;
  if (!eyes) eyes = { mx: W * 0.5, my: H * 0.42, e: W * 0.16 };
  const { mx, my, e } = eyes;
  const below = (H - my) / e;
  const we = Math.max(WIDTH_E_MIN, Math.min(WIDTH_E_MAX, ((below + 0.4) / (1 - 0.36)) * P_W / P_H));
  const ey = 0.36 + 0.02 * (WIDTH_E_MAX - we);
  const s = P_W / we / e, cx = P_W / 2, cy = ey * P_H;

  // portrait: clamp-to-edge sampling from a pre-shrunk copy (bilinear never minifies more than 2x)
  const f = Math.min(1, 2 * s);
  const sw = Math.max(1, Math.round(W * f)), sh = Math.max(1, Math.round(H * f));
  const src = scaled(photo, sw, sh), kx = sw / W, ky = sh / H;
  const portrait = newImg(P_W, P_H), valid = new Float32Array(P_W * P_H);
  for (let y = 0; y < P_H; y++) {
    const py = (y - cy) / s + my;
    for (let x = 0; x < P_W; x++) {
      const px = (x - cx) / s + mx, i = y * P_W + x;
      sampleRGB(src.d, sw, sh, (px + 0.5) * kx - 0.5, (py + 0.5) * ky - 0.5, portrait.d, i * 4, false);
      // where the crop left the photo: short feather on top/sides, long fade at the bottom (bust)
      const side = (Math.min(px, py, W - 1 - px) * s) / 24;
      const bottom = ((H - 1 - py) * s) / (0.15 * P_H);
      valid[i] = smooth(side) * smooth(bottom);
    }
  }

  // cut the person out FIRST, so background detail can't turn into face or hair features
  cb.stage('matte', 'Removing background', 0.35, 1);
  await nextFrame();
  const mIn = scaled(canvasOf(portrait), MATTE_W, MATTE_H);
  const m = await run(models.matte, toPlanar(mIn, 2, -1), [1, 3, MATTE_H, MATTE_W]);
  const person0 = resizeF(m, MATTE_W, MATTE_H, P_W, P_H);
  for (let i = 0; i < person0.length; i++) person0[i] = clamp01(person0[i]) * valid[i];
  const person = erode(person0, P_W, P_H, ERODE);
  const flat = newImg(P_W, P_H);
  for (let i = 0; i < P_W * P_H; i++) {
    const k = person[i], q = 1 - k;
    for (let c = 0; c < 3; c++) flat.d[i * 4 + c] = portrait.d[i * 4 + c] * k + BG[c] * q;
  }

  // FFHQ-aligned 512 face from the background-free portrait, and the outline in face coordinates
  const t = P_W / we / FFHQ_E;
  const face = newImg(512, 512), faceMask = new Float32Array(512 * 512);
  for (let v = 0; v < 512; v++) {
    for (let u = 0; u < 512; u++) {
      const x = cx + (u - FFHQ_EX) * t, y = cy + (v - FFHQ_EY) * t, i = v * 512 + u;
      sampleRGB(flat.d, P_W, P_H, x, y, face.d, i * 4, false);
      faceMask[i] = sampleF(person, P_W, P_H, x, y, 0);
    }
  }
  const N = SWAP_WORK, fb = 512 / N, inside = new Uint8Array(N * N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      let sum = 0;
      for (let by = 0; by < fb; by++) for (let bx = 0; bx < fb; bx++) sum += faceMask[(y * fb + by) * 512 + x * fb + bx];
      inside[y * N + x] = sum / (fb * fb) > 0.5 ? 1 : 0;
    }
  }
  cb.face(face);
  return { portrait, valid, person, flat, face, faceMask, inside, faceFound, widthE: we, eyeY: ey };
}

// ================================================================== anonymize (every re-roll)

/**
 * The hidden part: shrink the face to SWAP_WORK, then SWAP_FRAC of the person's pixels each trade places with a
 * random neighbour up to SWAP_DIST away - only inside the outline, and only if that changes the pixel's
 * brightness (HSV value) by at most 25%. Returns the result scaled back up to 512.
 */
function swap(face, inside, rnd, frac = SWAP_FRAC) {
  const N = SWAP_WORK, f = 512 / N, n = N * N, ch = new Float32Array(n * 3), v = new Float32Array(n);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      let r = 0, g = 0, b = 0;
      for (let by = 0; by < f; by++) {
        for (let bx = 0; bx < f; bx++) {
          const o = ((y * f + by) * 512 + x * f + bx) * 4;
          r += face.d[o];
          g += face.d[o + 1];
          b += face.d[o + 2];
        }
      }
      const i = y * N + x;
      ch[i * 3] = r / (f * f);
      ch[i * 3 + 1] = g / (f * f);
      ch[i * 3 + 2] = b / (f * f);
      v[i] = Math.max(ch[i * 3], ch[i * 3 + 1], ch[i * 3 + 2]);
    }
  }
  const idx = new Int32Array(n);
  let cnt = 0;
  for (let i = 0; i < n; i++) if (inside[i]) idx[cnt++] = i;
  const m = Math.floor(frac * cnt), span = 2 * SWAP_DIST + 1;
  for (let t = 0; t < m; t++) {
    const j = t + Math.floor(rnd() * (cnt - t));   // partial Fisher-Yates: random pixel order
    const i = idx[j];
    idx[j] = idx[t];
    idx[t] = i;
    const y = (i / N) | 0, x = i % N;
    for (let tr = 0; tr < SWAP_TRIES; tr++) {
      const dy = Math.floor(rnd() * span) - SWAP_DIST, dx = Math.floor(rnd() * span) - SWAP_DIST;
      const y2 = y + dy, x2 = x + dx;
      if ((dy === 0 && dx === 0) || y2 < 0 || y2 >= N || x2 < 0 || x2 >= N) continue;
      const i2 = y2 * N + x2;
      if (!inside[i2] || Math.abs(v[i] - v[i2]) > SWAP_MAX_DV) continue;
      for (let c = 0; c < 3; c++) {
        const tmp = ch[i * 3 + c];
        ch[i * 3 + c] = ch[i2 * 3 + c];
        ch[i2 * 3 + c] = tmp;
      }
      const tv = v[i];
      v[i] = v[i2];
      v[i2] = tv;
      break;
    }
  }
  const small = newImg(N, N);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) small.d[i * 4 + c] = ch[i * 3 + c];
  return resizeImg(small, 512, 512);
}

/** Everything outside the original outline -> flat backdrop (in place). */
function crop(im, m) {
  for (let i = 0; i < m.length; i++) {
    const k = m[i], q = 1 - k;
    for (let c = 0; c < 3; c++) im.d[i * 4 + c] = im.d[i * 4 + c] * k + BG[c] * q;
  }
}

async function restore(sess, im) {
  const out = await run(sess, toPlanar(im, 2, -1), [1, 3, 512, 512]);
  const n = 512 * 512, r = newImg(512, 512);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) r.d[i * 4 + c] = (Math.max(-1, Math.min(1, out[c * n + i])) + 1) * 127.5;
  }
  return r;
}

let featherMask = null;
/** 512x512 feathered square used to blend the restored face back in. */
function feather() {
  if (!featherMask) {
    const m = 40, f = new Float32Array(512 * 512);
    for (let y = m; y < 512 - m; y++) for (let x = m; x < 512 - m; x++) f[y * 512 + x] = 1;
    featherMask = gaussian(f, 512, 512, m / 2.5);
  }
  return featherMask;
}

/**
 * models.pre (optional, models C / D): face models run in order on the clean face crop, each output cropped to the
 * outline; the last one is the passes' starting face. Then models.rounds (default ROUNDS) passes of
 * [swap models.swapFrac (default SWAP_FRAC) of the pixels -> models.restore -> crop].
 */
export async function anonymize(p, seed, models, cb) {
  const rnd = mulberry32(seed);
  let face = copyImg(p.face);
  const pre = models.pre || [], rounds = models.rounds || ROUNDS, frac = models.swapFrac ?? SWAP_FRAC;
  const steps = pre.length + rounds;
  for (let k = 0; k < pre.length; k++) {
    const label = pre.length > 1 ? `GFPGAN pre-pass ${k + 1} of ${pre.length}` : 'GFPGAN pre-pass';
    cb.stage('prepass', label, (F_PASSES * k) / steps, (F_PASSES * (k + 1)) / steps);
    await nextFrame();
    face = await restore(pre[k], face);
    crop(face, p.faceMask);
    cb.face(copyImg(face));
  }
  for (let k = 0; k < rounds; k++) {
    const at = k + pre.length;
    const label = rounds > 1 ? `Anonymizing · pass ${k + 1} of ${rounds}` : 'Anonymizing';
    cb.stage('restore', label, (F_PASSES * at) / steps, (F_PASSES * (at + 1)) / steps);
    await nextFrame();
    if (k > 0) crop(face, p.faceMask);
    face = await restore(models.restore, swap(face, p.inside, rnd, frac));
    const shown = copyImg(face);
    crop(shown, p.faceMask);
    cb.face(shown);
  }
  crop(face, p.faceMask);

  // restored face with a feathered square alpha, drawn back over the background-free portrait
  const fm = feather(), p2 = copyImg(p.flat), px = new Float32Array(3);
  const cx = P_W / 2, cy = p.eyeY * P_H, t = P_W / p.widthE / FFHQ_E;
  for (let y = 0; y < P_H; y++) {
    const v = (y - cy) / t + FFHQ_EY;
    if (v < -0.5 || v > 511.5) continue;
    for (let x = 0; x < P_W; x++) {
      const u = (x - cx) / t + FFHQ_EX;
      if (u < -0.5 || u > 511.5) continue;
      const a = sampleF(fm, 512, 512, u, v, 0);
      if (a <= 0.001) continue;
      sampleRGB(face.d, 512, 512, u, v, px, 0, false);
      const o = (y * P_W + x) * 4;
      for (let c = 0; c < 3; c++) p2.d[o + c] = px[c] * a + p2.d[o + c] * (1 - a);
    }
  }

  // ---- cut-out: the original outline (anything the model drew outside it was cropped away)
  const person = p.person, frame = new Float32Array(P_W * P_H);
  for (let y = 0; y < P_H; y++) {
    const fy = smooth((1 - y / (P_H - 1)) / 0.22);
    for (let x = 0; x < P_W; x++) {
      const u = x / (P_W - 1), i = y * P_W + x;
      frame[i] = fy * smooth(u / 0.05) * smooth((1 - u) / 0.05) * p.valid[i];
    }
  }

  // ---- depth: whole portrait for the body + a zoomed face window whose relief is added on top
  cb.stage('depth', 'Estimating depth', F_PASSES, F_DEPTH);
  await nextFrame();
  const runDepth = im => run(models.depth, toPlanar(im, 1, 0), [1, 3, DEPTH_H, DEPTH_W]);
  const dp = await runDepth(scaled(canvasOf(p2), DEPTH_W, DEPTH_H));
  const a = resizeF(person, P_W, P_H, DEPTH_W, DEPTH_H);
  const fr = resizeF(frame, P_W, P_H, DEPTH_W, DEPTH_H);
  const fg = threshold(a, 0.5);
  const base = normFg(dp, fg);

  const eP = P_W / p.widthE, ww = FACE_WIN_E * eP, wh = (ww * DEPTH_H) / DEPTH_W;
  const x0 = P_W / 2 - ww / 2, y0 = p.eyeY * P_H - FACE_WIN_EYE_Y * wh, wt = ww / DEPTH_W;
  const win = newImg(DEPTH_W, DEPTH_H), dn = DEPTH_W * DEPTH_H, aw = new Float32Array(dn);
  for (let v = 0; v < DEPTH_H; v++) {
    for (let u = 0; u < DEPTH_W; u++) {
      const sx = x0 + (u + 0.5) * wt - 0.5, sy = y0 + (v + 0.5) * wt - 0.5, i = v * DEPTH_W + u;
      sampleRGB(p2.d, P_W, P_H, sx, sy, win.d, i * 4, true);
      aw[i] = sampleF(person, P_W, P_H, sx, sy, 0);
    }
  }
  const df = await runDepth(win);
  const fgw = threshold(aw, 0.5), dfn = normFg(df, fgw);
  const sigma = (0.9 * DEPTH_W) / FACE_WIN_E;
  const fgf = new Float32Array(dn), dm = new Float32Array(dn);
  for (let i = 0; i < dn; i++) {
    fgf[i] = fgw[i];
    dm[i] = dfn[i] * fgf[i];
  }
  const num = gaussianFast(dm, DEPTH_W, DEPTH_H, sigma), den = gaussianFast(fgf, DEPTH_W, DEPTH_H, sigma);
  const relief = new Float32Array(dn);
  for (let i = 0; i < dn; i++) relief[i] = fgw[i] ? dfn[i] - num[i] / Math.max(den[i], 1e-4) : 0;

  const sc = DEPTH_W / P_W, eD = DEPTH_W / p.widthE, fcx = DEPTH_W / 2, fcy = p.eyeY * DEPTH_H + 0.5 * eD;
  let dd = new Float32Array(dn);
  for (let y = 0; y < DEPTH_H; y++) {
    for (let x = 0; x < DEPTH_W; x++) {
      const i = y * DEPTH_W + x;
      const rel = sampleF(relief, DEPTH_W, DEPTH_H, (x / sc - x0) / wt, (y / sc - y0) / wt, 0);
      const ex = (x - fcx) / (1.5 * eD), ey = (y - fcy) / (2.1 * eD);
      const fmask = 1 - clamp01((Math.sqrt(ex * ex + ey * ey) - 0.75) / 0.3);
      dd[i] = base[i] + FACE_DETAIL * rel * fmask;
    }
  }
  const dn2 = normFg(dd, fg);
  for (let i = 0; i < dn; i++) dd[i] = fg[i] ? (0.08 + 0.92 * dn2[i]) * Math.pow(fr[i], 0.6) : 0;
  const dil = maxFilter(dd, DEPTH_W, DEPTH_H, 3);
  for (let i = 0; i < dn; i++) if (!fg[i]) dd[i] = dil[i];
  dd = gaussian(dd, DEPTH_W, DEPTH_H, 1);
  const afr = new Float32Array(dn);
  for (let i = 0; i < dn; i++) afr[i] = a[i] * fr[i];
  const shadow = gaussianFast(afr, DEPTH_W, DEPTH_H, 8);
  let sum = 0, cnt = 0;
  for (let y = 0; y < DEPTH_H; y++) {
    for (let x = 0; x < DEPTH_W; x++) {
      const i = y * DEPTH_W + x, ex = x - fcx, ey = y - fcy;
      if (fg[i] && ex * ex + ey * ey < 0.64 * eD * eD) {
        sum += dd[i];
        cnt++;
      }
    }
  }

  // ---- pack outputs
  cb.stage('pack', 'Finishing up', F_DEPTH, 1);
  await nextFrame();
  const pn = P_W * P_H, color = new Uint8ClampedArray(pn * 4), cutout = new Uint8ClampedArray(pn * 4);
  for (let i = 0; i < pn; i++) {
    const al = clamp01(person[i]) * frame[i], o = i * 4;
    for (let c = 0; c < 3; c++) {
      color[o + c] = p2.d[o + c] * al;
      cutout[o + c] = p2.d[o + c];
    }
    color[o + 3] = cutout[o + 3] = al * 255;
  }
  const depth = new Uint8ClampedArray(dn * 4);
  for (let i = 0; i < dn; i++) {
    depth[i * 4] = dd[i] * 255;
    depth[i * 4 + 3] = shadow[i] * 255;
  }
  return { color, depth, focus: cnt > 0 ? sum / cnt : 0.5, cutout: { w: P_W, h: P_H, d: cutout } };
}
