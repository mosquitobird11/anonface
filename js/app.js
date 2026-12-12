import { prepare, anonymize, canvasOf } from './pipeline.js?v=3e381271a1';
import { Viewer } from './viewer.js?v=3e381271a1';

const ORT_VERSION = '1.31.1';
ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
ort.env.logLevel = 'error';

const $ = id => document.getElementById(id);
const mb = n => (n / 1048576).toFixed(0);
const FORCE_EP = new URLSearchParams(location.search).get('ep');   // ?ep=wasm forces the CPU path
const isTouch = matchMedia('(pointer: coarse)').matches;

let viewer = null;
let prepared = null, result = null, photoUrl = null, tiltAsked = false;
let flat = false;   // flat view: the cut-out as a PNG + Download instead of the 3D view
let results = {};   // this photo's latest result per model ('A' / 'B')

function show(name) {
  for (const s of ['home', 'busy', 'viewer']) $(s).hidden = s !== name;
  if (!viewer) return;
  if (name === 'viewer' && !flat) viewer.start();
  else viewer.stop();
  if (name === 'viewer') applyView();
}

let toastTimer = 0;
function hideToast() {
  clearTimeout(toastTimer);
  $('toast').hidden = true;
}
function toast(msg, ms = 4500) {
  const t = $('toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), ms);
}

// ================================================================== models (downloaded once, kept in Cache Storage)

/** Face models behind each choice. `pre`: models run in order on the clean crop before the passes; `restore`: the
 * passes' model; `rounds` / `swapFrac` override the pipeline's 3 passes / 60% swaps.
 *  A = RestoreFormer++   B = GFPGAN 1.4   C = GFPGAN, then A's passes
 *  D = GFPGAN -> GFPGAN, then ONE RestoreFormer++ pass with gentler (50%) swaps   F = D with 95% swaps */
const CHOICES = {
  A: { restore: 'restoreA' },
  B: { restore: 'restoreB' },
  C: { pre: ['restoreB'], restore: 'restoreA' },
  D: { pre: ['restoreB', 'restoreB'], restore: 'restoreA', rounds: 1, swapFrac: 0.5 },
  F: { pre: ['restoreB', 'restoreB'], restore: 'restoreA', rounds: 1, swapFrac: 0.95 },
};
const RESTORE_KEYS = ['restoreA', 'restoreB'];
let choice = CHOICES[localStorage.getItem('anonface-model')] ? localStorage.getItem('anonface-model') : 'A';
const neededKeys = () => {
  const c = CHOICES[choice];
  return [...new Set(['yunet', 'matte', 'depth', c.restore, ...(c.pre || [])])];
};

const dl = { loaded: 0, total: 0, phase: 'download', listeners: new Set() };
const sessions = {};
let backend = '', manifestP = null, cacheP = null, gpuP = null, queue = Promise.resolve();
const notify = () => dl.listeners.forEach(f => f());
const ready = () => neededKeys().every(k => sessions[k]);
const sessionsFor = () => {
  const c = CHOICES[choice];
  return {
    yunet: sessions.yunet, matte: sessions.matte, depth: sessions.depth, restore: sessions[c.restore],
    pre: (c.pre || []).map(k => sessions[k]), rounds: c.rounds, swapFrac: c.swapFrac,
  };
};
const partUrl = p => `models/${p.file}?v=${p.hash}`;

function manifest() {
  manifestP = manifestP || fetch('models/manifest.json', { cache: 'no-cache' }).then(r => r.json()).catch(e => {
    manifestP = null;
    throw e;
  });
  return manifestP;
}

/** One cache for every model part, keyed by content hash; parts no longer in the manifest are dropped. */
function modelCache(man) {
  cacheP = cacheP || (async () => {
    try {
      for (const k of await caches.keys()) if (k.startsWith('anonface-models-')) caches.delete(k);   // old layout
      const cache = await caches.open('anonface-models');
      const live = new Set();
      for (const m of Object.values(man.models)) for (const p of m.parts) live.add(new URL(partUrl(p), location.href).href);
      for (const req of await cache.keys()) if (!live.has(req.url)) cache.delete(req);
      return cache;
    } catch {
      return null;   // no Cache Storage (private mode etc.): rely on the HTTP cache
    }
  })();
  return cacheP;
}

function useGpu() {
  gpuP = gpuP || (async () => {
    try {
      return FORCE_EP !== 'wasm' && !!(navigator.gpu && (await navigator.gpu.requestAdapter()));
    } catch {
      return false;
    }
  })();
  return gpuP;
}

async function fetchPart(p, cache) {
  const url = partUrl(p);
  const bump = n => {
    dl.loaded += n;
    notify();
  };
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const b = new Uint8Array(await hit.arrayBuffer());
      if (b.length === p.size) {
        bump(b.length);
        return b;
      }
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Download failed (${resp.status}) for ${p.file}`);
  const reader = resp.body.getReader(), buf = new Uint8Array(p.size);
  let off = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (off + value.length > p.size) throw new Error('Unexpected model size: ' + p.file);
    buf.set(value, off);
    off += value.length;
    bump(value.length);
  }
  if (off !== p.size) throw new Error('Download interrupted: ' + p.file);
  if (cache) cache.put(url, new Response(buf)).catch(() => {});
  return buf;
}

async function loadKeys(keys) {
  const man = await manifest();
  // keep only the face models this choice uses in memory (phones): drop the others
  for (const k of RESTORE_KEYS) {
    if (sessions[k] && !keys.includes(k)) {
      const s = sessions[k];
      delete sessions[k];
      await s.release().catch(() => {});
    }
  }
  const need = keys.filter(k => !sessions[k]);
  if (!need.length) return;
  dl.total = need.reduce((sum, k) => sum + man.models[k].size, 0);
  dl.loaded = 0;
  dl.phase = 'download';
  notify();
  const cache = await modelCache(man);
  const bytes = {};
  await Promise.all(need.map(async k => {
    const m = man.models[k], parts = await Promise.all(m.parts.map(p => fetchPart(p, cache)));
    if (parts.length === 1) {
      bytes[k] = parts[0];
      return;
    }
    const all = new Uint8Array(m.size);
    let o = 0;
    for (const p of parts) {
      all.set(p, o);
      o += p.length;
    }
    bytes[k] = all;
  }));
  dl.phase = 'startup';
  notify();
  const gpu = await useGpu();
  for (const k of need) {
    sessions[k] = await createSession(bytes[k], gpu);
    bytes[k] = null;
  }
}

/** Load whatever the current model choice needs (queued, so a prefetch and a run never load twice). */
function loadModels() {
  const keys = neededKeys();
  const run = queue.catch(() => {}).then(() => loadKeys(keys));
  queue = run;
  return run;
}

async function createSession(bytes, gpu) {
  const opts = { graphOptimizationLevel: 'all' };
  if (gpu) {
    try {
      const s = await ort.InferenceSession.create(bytes, { ...opts, executionProviders: ['webgpu'] });
      backend = backend || 'WebGPU';
      return s;
    } catch (e) {
      console.warn('WebGPU session failed, using WebAssembly', e);
    }
  }
  backend = 'WebAssembly (slower)';
  return ort.InferenceSession.create(bytes, { ...opts, executionProviders: ['wasm'] });
}

// ================================================================== busy screen

const DEFAULT_MS = { detect: 800, matte: 1500, startup: 8000, prepass: 3000, restore: 12000, depth: 4000, pack: 600 };

const busy = {
  t0: 0,
  key: null,
  keyT: 0,
  timer: 0,
  flip: false,
  learned: (() => {
    try {
      return JSON.parse(localStorage.getItem('anonface-stage-ms') || '{}');
    } catch {
      return {};
    }
  })(),

  reset(bg) {
    this.t0 = performance.now();
    this.key = null;
    this.bar(0, 0);
    $('busyLabel').textContent = 'Getting ready';
    $('busyNote').textContent = '';
    $('busyBg').style.backgroundImage = bg ? `url("${bg}")` : 'none';
    for (const im of $('card').querySelectorAll('img')) im.classList.remove('on');
    clearInterval(this.timer);
    this.timer = setInterval(() => this.tick(), 200);
    this.tick();
  },

  tick() {
    $('busyTime').textContent = Math.floor((performance.now() - this.t0) / 1000) + ' s';
    const m = getComputedStyle($('fill')).transform.match(/matrix\(([-\d.e]+)/);
    $('busyPct').textContent = Math.round((m ? parseFloat(m[1]) : 0) * 100) + '%';
  },

  /** Move the bar to v (0..1) over ms. */
  bar(v, ms) {
    const f = $('fill');
    if (!ms) {
      f.style.transition = 'none';
      f.style.transform = `scaleX(${v})`;
      void f.offsetWidth;
      return;
    }
    f.style.transition = `transform ${ms}ms cubic-bezier(0.25, 0.75, 0.35, 1)`;
    f.style.transform = `scaleX(${v})`;
  },

  endStage() {
    if (this.key) {
      this.learned[this.key] = performance.now() - this.keyT;
      try {
        localStorage.setItem('anonface-stage-ms', JSON.stringify(this.learned));
      } catch { /* ignore */ }
    }
    this.key = null;
  },

  /** A stage that takes about as long as last time: glide toward (not past) its end meanwhile. */
  stage(key, label, start, end) {
    this.endStage();
    this.key = key;
    this.keyT = performance.now();
    $('busyLabel').textContent = label;
    const expect = this.learned[key] || DEFAULT_MS[key] || 1000;
    this.bar(start, 0);
    requestAnimationFrame(() => this.bar(start + (end - start) * 0.94, Math.max(250, expect)));
  },

  /** Byte-accurate progress (downloads). */
  set(v, label) {
    this.endStage();
    $('busyLabel').textContent = label;
    this.bar(v, 120);
  },

  face(im) {
    const c = canvasOf(im);
    c.toBlob(b => {
      const imgs = $('card').querySelectorAll('img');
      const next = imgs[this.flip ? 0 : 1], cur = imgs[this.flip ? 1 : 0];
      this.flip = !this.flip;
      if (next.dataset.url) URL.revokeObjectURL(next.dataset.url);
      next.dataset.url = next.src = URL.createObjectURL(b);
      next.onload = () => {
        next.classList.add('on');
        cur.classList.remove('on');
      };
    }, 'image/jpeg', 0.9);
  },

  end() {
    this.endStage();
    clearInterval(this.timer);
    this.bar(1, 150);
  },
};

function mapped(lo, hi) {
  return {
    stage: (k, label, s, e) => busy.stage(k, label, lo + (hi - lo) * s, lo + (hi - lo) * e),
    face: im => busy.face(im),
  };
}

// ================================================================== flow

async function loadPhoto(url) {
  const im = new Image();
  im.src = url;
  await im.decode();   // browsers apply the EXIF orientation
  const k = Math.min(1, 2400 / Math.max(im.naturalWidth, im.naturalHeight));
  const c = document.createElement('canvas');
  c.width = Math.round(im.naturalWidth * k);
  c.height = Math.round(im.naturalHeight * k);
  const g = c.getContext('2d');
  g.imageSmoothingQuality = 'high';
  g.drawImage(im, 0, 0, c.width, c.height);
  return c;
}

/** Make sure the chosen models are loaded, showing download / start-up progress in [lo, hi]. Returns false if
 * nothing had to be loaded (then the caller can use the whole bar). */
async function withModels(lo, hi) {
  if (ready()) return false;
  const split = lo + (hi - lo) * 0.83;
  const render = () => {
    if (dl.phase === 'startup') {
      if (busy.key !== 'startup') busy.stage('startup', 'Starting up the models', split, hi);
    } else if (dl.total) {
      busy.set(lo + (split - lo) * (dl.loaded / dl.total), `Downloading models · ${mb(dl.loaded)} of ${mb(dl.total)} MB`);
    }
  };
  dl.listeners.add(render);
  render();
  try {
    await loadModels();
  } finally {
    dl.listeners.delete(render);
  }
  return true;
}

const note = () => ($('busyNote').textContent = `Model ${choice} on ${backend} · nothing leaves your device`);

async function handleFile(file) {
  if (!file) return;
  show('busy');
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = URL.createObjectURL(file);
  busy.reset(photoUrl);
  try {
    const photo = await loadPhoto(photoUrl);
    const [p0, p1] = (await withModels(0, 0.6)) ? [0.6, 0.66] : [0, 0.12];
    note();
    Object.values(results).forEach(drop);
    results = {};
    prepared = await prepare(photo, sessionsFor(), mapped(p0, p1));
    if (!prepared.faceFound) toast("Couldn't find a face, so it used the middle of the photo");
    await runAnonymize(mapped(p1, 1), newSeed());
  } catch (e) {
    fail(e);
  }
}

let seed = 0;
const newSeed = () => (seed = (Math.random() * 4294967296) >>> 0);

async function runAnonymize(progress, s) {
  const t = performance.now();
  const r = await anonymize(prepared, s, sessionsFor(), progress);
  console.log(`[anonface] model ${choice}, ${backend}: anonymize ${((performance.now() - t) / 1000).toFixed(1)} s`);
  busy.end();
  drop(results[choice]);
  results[choice] = r;
  showResult(r);
}

function showResult(r) {
  hideToast();
  result = r;
  viewer.setResult(r);
  show('viewer');
  maybeAskTilt();
}

/** Regen: anonymize the same photo again with the chosen model. A new random seed - except the first time this
 * model runs on this photo, which reuses the seed of the result on screen, for a fair A/B. */
async function regen() {
  const sameSeed = !results[choice];
  if (!prepared) return;
  show('busy');
  busy.reset(photoUrl);
  busy.face(prepared.face);
  try {
    const lo = (await withModels(0, 0.5)) ? 0.5 : 0;
    note();
    await runAnonymize(mapped(lo, 1), sameSeed ? seed : newSeed());
  } catch (e) {
    fail(e);
  }
}

function setChoice(c) {
  choice = c;
  try {
    localStorage.setItem('anonface-model', c);
  } catch { /* ignore */ }
  for (const b of document.querySelectorAll('.seg button[data-model]')) b.setAttribute('aria-checked', String(b.dataset.model === c));
}

function fail(e) {
  console.error(e);
  busy.end();
  toast('Something went wrong: ' + (e && e.message ? e.message : e), 8000);
  show(result ? 'viewer' : 'home');
}

/** The current result's cut-out (transparent PNG) as a blob URL, made once per result. */
function flatImage() {
  const r = result;
  if (!r.png) r.png = new Promise(done => canvasOf(r.cutout).toBlob(b => done(URL.createObjectURL(b)), 'image/png'));
  return r.png;
}

/** Forget a result that can't be shown again (frees its PNG). */
function drop(r) {
  if (r && r.png) r.png.then(u => URL.revokeObjectURL(u));
}

/** Show the 3D view or the flat picture (+ Download) for the current result. */
async function applyView() {
  for (const b of document.querySelectorAll('.seg button[data-view]')) b.setAttribute('aria-checked', String((b.dataset.view === 'flat') === flat));
  $('gl').hidden = flat;
  $('hint').hidden = flat;
  $('dlBtn').hidden = !flat;
  if (!flat) $('flatImg').hidden = true;
  if (flat) {
    $('tiltBtn').hidden = true;
    viewer && viewer.stop();
    const r = result, url = r && (await flatImage());
    if (url && r === result && flat) {
      $('flatImg').src = url;
      $('flatImg').hidden = false;
    }
  } else {
    maybeAskTilt();
    if (viewer && !$('viewer').hidden) viewer.start();
  }
}

async function download() {
  if (!result) return;
  const a = document.createElement('a');
  a.href = await flatImage();
  a.download = `anonface-${new Date().toISOString().slice(0, 19).replace(/[-:T]/g, '')}.png`;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

/** iOS only lets a page read the tilt sensor after a tap and a yes. */
function maybeAskTilt() {
  const needs = !flat && isTouch && typeof DeviceOrientationEvent !== 'undefined' && typeof DeviceOrientationEvent.requestPermission === 'function';
  $('tiltBtn').hidden = !needs || tiltAsked;
}

// ================================================================== wiring

function init() {
  // flat view picture: made here so the page never ships an <img> without a source
  $('gl').after(Object.assign(document.createElement('img'), { id: 'flatImg', alt: 'Your anonymized portrait', hidden: true }));
  for (let i = 0; i < 2; i++) $('card').appendChild(Object.assign(document.createElement('img'), { alt: '' }));
  try {
    viewer = new Viewer($('gl'));
    viewer.init().catch(e => toast('3D view failed: ' + e.message, 8000));
  } catch (e) {
    toast(e.message, 8000);
  }
  $('hint').textContent = isTouch ? 'Tilt your phone · drag to peek' : 'Drag to look around';
  for (const id of ['shoot', 'pick']) {
    const input = $(id);
    // start fetching the models while the camera / picker is open
    input.closest('label').addEventListener('click', () => loadModels().catch(() => {}));
    input.addEventListener('change', () => {
      const f = input.files && input.files[0];
      input.value = '';
      handleFile(f);
    });
  }
  $('newBtn').onclick = () => show('home');
  $('rerollBtn').onclick = regen;
  setChoice(choice);
  for (const b of document.querySelectorAll('.seg button[data-model]')) {
    b.onclick = () => {
      if (b.dataset.model === choice) return;
      setChoice(b.dataset.model);
      if ($('viewer').hidden) return;
      // in the viewer: never generate here - show this model's result for the photo if there is one
      if (results[choice]) showResult(results[choice]);
      else toast(`Tap Regen to make a model ${choice} version`);
    };
  }
  $('dlBtn').onclick = download;
  for (const b of document.querySelectorAll('.seg button[data-view]')) {
    b.onclick = () => {
      flat = b.dataset.view === 'flat';
      applyView();
    };
  }
  $('tiltBtn').onclick = async () => {
    tiltAsked = true;
    $('tiltBtn').hidden = true;
    try {
      if ((await DeviceOrientationEvent.requestPermission()) !== 'granted') toast('No tilt access, so drag the picture instead');
    } catch {
      toast('No tilt access, so drag the picture instead');
    }
  };
  if (!('WebAssembly' in window)) toast('This browser is too old to run AnonFace', 10000);
}

init();
