// WebGL viewer: the same parallax shader as the Android app; the view direction follows device tilt (and drags).
import { P_W, P_H, DEPTH_W, DEPTH_H } from './pipeline.js?v=c08452dccf';

const GAIN = 0.22, MAX_TILT = 0.5, RECENTER_SECONDS = 3;
const D2R = Math.PI / 180;
const clampT = v => Math.max(-MAX_TILT, Math.min(MAX_TILT, v));

/** W3C deviceorientation Euler (Z-X'-Y'') -> quaternion [x, y, z, w], device -> world. */
function quatFromEuler(alpha, beta, gamma) {
  const x = (beta || 0) * D2R / 2, y = (gamma || 0) * D2R / 2, z = (alpha || 0) * D2R / 2;
  const cX = Math.cos(x), cY = Math.cos(y), cZ = Math.cos(z), sX = Math.sin(x), sY = Math.sin(y), sZ = Math.sin(z);
  return [sX * cY * cZ - cX * sY * sZ, cX * sY * cZ + sX * cY * sZ, cX * cY * sZ + sX * sY * cZ, cX * cY * cZ - sX * sY * sZ];
}

function rotate(q, v) {
  const [x, y, z, w] = q;
  const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

export class Viewer {
  constructor(canvas) {
    this.c = canvas;
    this.gl = canvas.getContext('webgl', { alpha: false, antialias: false, premultipliedAlpha: false });
    if (!this.gl) throw new Error('This browser has no WebGL');
    this.sensX = this.sensY = this.touchX = this.touchY = 0;
    this.q0 = null;
    this.lastOri = 0;
    this.auto = 0;
    this.result = null;
    this.running = false;
    this.onOri = this.onOri.bind(this);
    this.frame = this.frame.bind(this);
    this.bindPointer();
  }

  async init() {
    const gl = this.gl;
    const [vs, fs] = await Promise.all(['shaders/parallax.vert?v=c08452dccf', 'shaders/parallax.frag?v=c08452dccf'].map(u => fetch(u).then(r => r.text())));
    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('shader: ' + gl.getShaderInfoLog(s));
      return s;
    };
    const p = (this.prog = gl.createProgram());
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('link: ' + gl.getProgramInfoLog(p));
    this.u = {};
    for (const n of ['uColor', 'uDepth', 'uOffset', 'uFocus', 'uZoom', 'uLight', 'uShade', 'uTexel', 'uScale']) {
      this.u[n] = gl.getUniformLocation(p, n);
    }
    this.aPos = gl.getAttribLocation(p, 'aPos');
    this.buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    this.tex = [gl.createTexture(), gl.createTexture()];
  }

  setResult(r) {
    const gl = this.gl;
    this.result = r;
    const up = (tex, data, w, h) => {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(data.buffer));
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    };
    up(this.tex[0], r.color, P_W, P_H);
    up(this.tex[1], r.depth, DEPTH_W, DEPTH_H);
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.q0 = null;
    window.addEventListener('deviceorientation', this.onOri);
    requestAnimationFrame(this.frame);
  }

  stop() {
    this.running = false;
    window.removeEventListener('deviceorientation', this.onOri);
  }

  /** True once real tilt data has arrived recently. */
  get hasTilt() {
    return performance.now() - this.lastOri < 1500;
  }

  // ------------------------------------------------------------------ input

  onOri(e) {
    if (e.beta == null && e.gamma == null) return;
    const now = performance.now();
    const q = quatFromEuler(e.alpha, e.beta, e.gamma);
    if (!this.q0 || now - this.lastOri > 1000) this.q0 = q.slice();
    const dt = Math.min(0.1, Math.max(0, (now - (this.lastOri || now)) / 1000));
    this.lastOri = now;
    // slowly re-centre on however the phone is being held
    const a = 1 - Math.exp(-dt / RECENTER_SECONDS), q0 = this.q0;
    const sgn = q0[0] * q[0] + q0[1] * q[1] + q0[2] * q[2] + q0[3] * q[3] < 0 ? -1 : 1;
    let len = 0;
    for (let i = 0; i < 4; i++) {
      q0[i] = q0[i] * (1 - a) + sgn * q[i] * a;
      len += q0[i] * q0[i];
    }
    len = Math.sqrt(len);
    for (let i = 0; i < 4; i++) q0[i] /= len;
    // the viewer sits along the baseline screen normal; express that direction in current device coords
    const w = rotate(q0, [0, 0, 1]);
    let dx = dot(rotate(q, [1, 0, 0]), w), dy = dot(rotate(q, [0, 1, 0]), w);
    const ang = ((screen.orientation && screen.orientation.angle) || window.orientation || 0) * D2R;
    [dx, dy] = [dx * Math.cos(ang) + dy * Math.sin(ang), -dx * Math.sin(ang) + dy * Math.cos(ang)];
    const m = Math.hypot(dx, dy);
    if (m > MAX_TILT) {
      dx *= MAX_TILT / m;
      dy *= MAX_TILT / m;
    }
    this.sensX += (dx - this.sensX) * 0.35;
    this.sensY += (dy - this.sensY) * 0.35;
  }

  bindPointer() {
    const c = this.c;
    let downX = 0, downY = 0;
    this.dragging = false;
    c.addEventListener('pointerdown', e => {
      downX = e.clientX;
      downY = e.clientY;
      this.dragging = true;
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener('pointermove', e => {
      if (!this.dragging) return;
      this.touchX = clampT((-(e.clientX - downX) / c.clientWidth) * 1.2);
      this.touchY = clampT(((e.clientY - downY) / c.clientHeight) * 1.6);
    });
    const end = () => (this.dragging = false);
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
  }

  // ------------------------------------------------------------------ draw

  frame(ts) {
    if (!this.running) return;
    requestAnimationFrame(this.frame);
    const gl = this.gl, c = this.c;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.035, 0.035, 0.045, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!this.result || !this.prog) return;

    if (!this.dragging) {          // let a drag spring back
      this.touchX *= 0.9;
      this.touchY *= 0.9;
    }
    // no tilt sensor (desktop, or permission not given yet): a slow orbit so the depth still shows
    this.auto += ((this.hasTilt || this.dragging ? 0 : 1) - this.auto) * 0.03;
    const t = ts / 1000;
    const sx = this.sensX * (1 - this.auto) + this.auto * 0.3 * Math.sin((t * 2 * Math.PI) / 5);
    const sy = this.sensY * (1 - this.auto) + this.auto * 0.22 * Math.cos((t * 2 * Math.PI) / 5);
    const vx = clampT(sx + this.touchX), vy = clampT(sy + this.touchY);

    const portrait = P_W / P_H, view = w / h;
    const scaleX = view < portrait ? 1 : portrait / view, scaleY = view < portrait ? view / portrait : 1;
    gl.useProgram(this.prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex[0]);
    gl.uniform1i(this.u.uColor, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.tex[1]);
    gl.uniform1i(this.u.uDepth, 1);
    gl.uniform2f(this.u.uOffset, -vx * GAIN, (vy * GAIN * P_W) / P_H);
    gl.uniform1f(this.u.uFocus, this.result.focus);
    gl.uniform1f(this.u.uZoom, 0.94);
    gl.uniform2f(this.u.uLight, -0.35 + 0.8 * vx, 0.45 + 0.8 * vy);
    gl.uniform1f(this.u.uShade, 0.8);
    gl.uniform2f(this.u.uTexel, 1 / DEPTH_W, 1 / DEPTH_H);
    gl.uniform2f(this.u.uScale, scaleX, scaleY);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.vertexAttribPointer(this.aPos, 2, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(this.aPos);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
}
