/* On-device receipt reader. Runs off the main thread; photos never leave the phone.
   PaddleOCR PP-OCRv5: det.onnx finds lines of text, rec.onnx reads each one. */
importScripts('ort.wasm.min.js');
ort.env.wasm.wasmPaths = new URL('./', self.location.href).href;
ort.env.wasm.numThreads = 1; // more threads need special headers that free hosting cannot send

const DET_SHORT = 960, TILE = 1280, OVERLAP = 192, REC_H = 48;
let models;
const load = () =>
  (models ??= Promise.all([
    ort.InferenceSession.create('det.onnx', { executionProviders: ['wasm'] }),
    ort.InferenceSession.create('rec.onnx', { executionProviders: ['wasm'] }),
    fetch('chars.json').then((r) => r.json()),
  ]).then(([det, rec, chars]) => ({ det, rec, chars: ['', ...chars, ' '] })).catch((e) => { models = undefined; throw e; }));

const canvas = (w, h) => {
  const c = new OffscreenCanvas(w, h);
  const g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  return [c, g];
};

/** Finds text in one region of the photo. Boxes come back in photo pixels. */
async function detect(m, img, r) {
  const scale = Math.min(DET_SHORT / Math.min(r.w, r.h), 2);
  const tall = r.h >= r.w;
  const span = TILE / scale, step = (TILE - OVERLAP) / scale, long = tall ? r.h : r.w;
  const count = long <= span ? 1 : Math.ceil((long - span) / step) + 1;
  const boxes = [];
  for (let i = 0; i < count; i++) {
    const at = count === 1 ? 0 : Math.round((i * (long - span)) / (count - 1));
    const sw = tall ? r.w : Math.min(span, r.w), sh = tall ? Math.min(span, r.h) : r.h;
    const sx = r.x + (tall ? 0 : at), sy = r.y + (tall ? at : 0);
    const w = Math.max(32, Math.round((sw * scale) / 32) * 32), h = Math.max(32, Math.round((sh * scale) / 32) * 32);
    const [, g] = canvas(w, h);
    g.drawImage(img, sx, sy, sw, sh, 0, 0, w, h);
    const px = g.getImageData(0, 0, w, h).data, n = w * h, x = new Float32Array(n * 3);
    for (let p = 0; p < n; p++) {
      x[p] = (px[p * 4 + 2] / 255 - 0.485) / 0.229;
      x[n + p] = (px[p * 4 + 1] / 255 - 0.456) / 0.224;
      x[2 * n + p] = (px[p * 4] / 255 - 0.406) / 0.225;
    }
    const out = await m.det.run({ [m.det.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, h, w]) });
    for (const b of blobs(out[m.det.outputNames[0]].data, w, h)) {
      const fx = sw / w, fy = sh / h;
      // Lines cut by a tile edge are read whole from the neighbouring tile.
      const lo = tall ? b.minY : b.minX, hi = tall ? b.maxY : b.maxX, end = tall ? h : w;
      if ((i > 0 && lo < 4) || (i < count - 1 && hi > end - 5)) continue;
      const box = { cx: sx + b.cx * fx, cy: sy + b.cy * fy, w: b.w * fx, h: b.h * fy, a: b.a, edge: b.edge.map((v, k) => (k % 2 ? sy + v * fy : sx + v * fx)) };
      const twin = boxes.findIndex((o) => Math.hypot(o.cx - box.cx, o.cy - box.cy) < Math.min(o.h, box.h) * 0.6 + Math.abs(o.w - box.w) / 2 + 1 && Math.abs(perp(o, box)) < Math.min(o.h, box.h) * 0.6);
      if (twin < 0) boxes.push(box);
      else if (box.w > boxes[twin].w) boxes[twin] = box;
    }
  }
  return boxes;
}
const perp = (a, b) => -(b.cx - a.cx) * Math.sin(a.a) + (b.cy - a.cy) * Math.cos(a.a);

/** The box around a shape at angle `a`, grown because the text map marks only the core of each line. */
function boxAt(edge, a) {
  const c = Math.cos(a), d = Math.sin(a);
  let u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
  for (let i = 0; i < edge.length; i += 2) {
    const u = edge[i] * c + edge[i + 1] * d, v = -edge[i] * d + edge[i + 1] * c;
    u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v);
  }
  const w = u1 - u0 + 1, h = v1 - v0 + 1, grow = (w * h * 1.5) / (2 * (w + h)), u = (u0 + u1) / 2, v = (v0 + v1) / 2;
  return { cx: u * c - v * d, cy: u * d + v * c, w: w + 2 * grow, h: h + 2 * grow, a };
}

/** Connected areas of the text map, as rotated boxes. */
function blobs(map, w, h) {
  const seen = new Uint8Array(w * h), stack = new Int32Array(w * h), out = [];
  for (let s = 0; s < map.length; s++) {
    if (seen[s] || map[s] < 0.3) continue;
    let top = 0, n = 0, sum = 0, mx = 0, my = 0;
    const pts = [];
    stack[top++] = s; seen[s] = 1;
    while (top) {
      const p = stack[--top], x = p % w, y = (p - x) / w;
      pts.push(x, y); n++; sum += map[p]; mx += x; my += y;
      for (const q of [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, p - w, p + w]) {
        if (q >= 0 && q < map.length && !seen[q] && map[q] >= 0.3) { seen[q] = 1; stack[top++] = q; }
      }
    }
    if (n < 20 || sum / n < 0.55) continue;
    mx /= n; my /= n;
    let xx = 0, yy = 0, xy = 0, minX = w, maxX = 0, minY = h, maxY = 0;
    for (let i = 0; i < pts.length; i += 2) {
      const dx = pts[i] - mx, dy = pts[i + 1] - my;
      xx += dx * dx; yy += dy * dy; xy += dx * dy;
      minX = Math.min(minX, pts[i]); maxX = Math.max(maxX, pts[i]); minY = Math.min(minY, pts[i + 1]); maxY = Math.max(maxY, pts[i + 1]);
    }
    // The leftmost and rightmost point of each row are enough to box the shape at any angle.
    const rows = new Map();
    for (let i = 0; i < pts.length; i += 2) {
      const r = rows.get(pts[i + 1]);
      if (!r) rows.set(pts[i + 1], [pts[i], pts[i]]);
      else { r[0] = Math.min(r[0], pts[i]); r[1] = Math.max(r[1], pts[i]); }
    }
    const edge = [...rows].flatMap(([y, [l, r]]) => [l, y, r, y]);
    out.push({ ...boxAt(edge, 0.5 * Math.atan2(2 * xy, xx - yy)), edge, minX, maxX, minY, maxY });
  }
  return out;
}

async function read(m, img, b, flip) {
  const w = Math.min(3200, Math.max(48, Math.ceil((b.w / b.h) * REC_H / 8) * 8));
  const [, g] = canvas(w, REC_H);
  g.fillStyle = '#fff'; g.fillRect(0, 0, w, REC_H);
  g.translate(w / 2, REC_H / 2); g.scale(w / b.w, REC_H / b.h); g.rotate(-(b.a + (flip ? Math.PI : 0)));
  const r = Math.hypot(b.w, b.h) / 2 + 2; // draw only the part of the photo around this line
  const x0 = Math.max(0, b.cx - r), y0 = Math.max(0, b.cy - r), x1 = Math.min(img.width, b.cx + r), y1 = Math.min(img.height, b.cy + r);
  g.drawImage(img, x0, y0, x1 - x0, y1 - y0, x0 - b.cx, y0 - b.cy, x1 - x0, y1 - y0);
  const px = g.getImageData(0, 0, w, REC_H).data, n = w * REC_H, x = new Float32Array(n * 3);
  for (let p = 0; p < n; p++) for (let c = 0; c < 3; c++) x[c * n + p] = px[p * 4 + 2 - c] / 127.5 - 1;
  const o = (await m.rec.run({ [m.rec.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, REC_H, w]) }))[m.rec.outputNames[0]];
  const [, steps, k] = o.dims;
  let text = '', prev = 0, conf = 0, chars = 0;
  for (let t = 0; t < steps; t++) {
    let best = 0;
    for (let c = 1; c < k; c++) if (o.data[t * k + c] > o.data[t * k + best]) best = c;
    if (best && best !== prev) { text += m.chars[best] ?? ''; conf += o.data[t * k + best]; chars++; }
    prev = best;
  }
  return { text: text.trim(), conf: chars ? conf / chars : 0 };
}

const median = (v) => v.sort((a, b) => a - b)[v.length >> 1];

async function readPage(blob) {
  const m = await load();
  const img = await createImageBitmap(blob);
  try {
    return await readImage(m, img, true);
  } finally {
    img.close();
  }
}

async function readImage(m, img, mayTurn) {
  let boxes = await detect(m, img, { x: 0, y: 0, w: img.width, h: img.height });
  if (!boxes.length) return [];
  // A small or long receipt fills little of the photo: zoom in on the text and look again.
  let x0 = 1e9, y0 = 1e9, x1 = 0, y1 = 0;
  for (const b of boxes) {
    const ex = (Math.abs(Math.cos(b.a)) * b.w + Math.abs(Math.sin(b.a)) * b.h) / 2, ey = (Math.abs(Math.sin(b.a)) * b.w + Math.abs(Math.cos(b.a)) * b.h) / 2;
    x0 = Math.min(x0, b.cx - ex); x1 = Math.max(x1, b.cx + ex); y0 = Math.min(y0, b.cy - ey); y1 = Math.max(y1, b.cy + ey);
  }
  const pad = 0.04 * Math.max(x1 - x0, y1 - y0);
  x0 = Math.max(0, x0 - pad); y0 = Math.max(0, y0 - pad); x1 = Math.min(img.width, x1 + pad); y1 = Math.min(img.height, y1 + pad);
  if (Math.min(x1 - x0, y1 - y0) < 0.75 * Math.min(img.width, img.height)) {
    const closer = await detect(m, img, { x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
    if (closer.length >= boxes.length) boxes = closer;
  }

  // Page direction comes from the long lines; short blobs have no reliable angle of their own.
  const long = boxes.filter((b) => b.w > 3 * b.h).sort((a, b) => b.w - a.w);
  const lines = long.length ? long : boxes;
  const ref = lines[0].a;
  const near = (a) => { while (a - ref > Math.PI / 2) a -= Math.PI; while (a - ref < -Math.PI / 2) a += Math.PI; return a; };
  let page = median(lines.map((b) => near(b.a)));
  // The detector is weaker on sideways text and can miss short prices, so turn the photo and look again.
  if (mayTurn && Math.abs(Math.sin(page)) > 0.71) {
    const [turned, g] = canvas(img.height, img.width);
    g.translate(0, img.width); g.rotate(-Math.PI / 2); g.drawImage(img, 0, 0);
    return readImage(m, turned, false);
  }
  for (const b of boxes) {
    const a = near(b.a);
    if (b.w > 3 * b.h && Math.abs(a - page) < 0.35) { b.a = a; continue; }
    Object.assign(b, boxAt(b.edge, page));
  }
  // Upside down? Read a few lines both ways and keep the direction that makes sense.
  let up = 0, down = 0;
  for (const b of lines.slice(0, 6)) { up += (await read(m, img, b, false)).conf; down += (await read(m, img, b, true)).conf; }
  const flip = down > up;
  if (flip) page += Math.PI;

  const c = Math.cos(page), s = Math.sin(page), out = [];
  for (const b of boxes) {
    const { text, conf } = await read(m, img, b, flip);
    if (text && conf > 0.5) out.push({ text, conf, x: b.cx * c + b.cy * s - b.w / 2, y: -b.cx * s + b.cy * c, w: b.w, h: b.h });
  }
  return out;
}

self.onmessage = async ({ data }) => {
  try {
    self.postMessage({ id: data.id, items: data.blob ? await readPage(data.blob) : (await load(), []) });
  } catch (e) {
    self.postMessage({ id: data.id, error: String(e?.message ?? e) });
  }
};
