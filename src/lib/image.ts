/** Plain RGBA image that works the same in a browser worker and in Node. */
export interface Img {
  width: number;
  height: number;
  data: Uint8ClampedArray; // RGBA, 4 bytes per pixel
}

export function createImg(width: number, height: number): Img {
  return { width, height, data: new Uint8ClampedArray(width * height * 4) };
}

export function cloneImg(img: Img): Img {
  return { width: img.width, height: img.height, data: new Uint8ClampedArray(img.data) };
}

/** 2x3 affine matrix [a, b, c, d, e, f]: x' = a*x + b*y + c, y' = d*x + e*y + f */
export type Affine = [number, number, number, number, number, number];

export function invertAffine(m: Affine): Affine {
  const [a, b, c, d, e, f] = m;
  const det = a * e - b * d;
  const ia = e / det;
  const ib = -b / det;
  const id = -d / det;
  const ie = a / det;
  return [ia, ib, -(ia * c + ib * f), id, ie, -(id * c + ie * f)];
}

/** Bilinear sample of one RGB pixel; returns false when outside the image. */
function sample(src: Img, x: number, y: number, out: Float32Array): boolean {
  if (x < -0.5 || y < -0.5 || x > src.width - 0.5 || y > src.height - 0.5) return false;
  const w = src.width;
  const h = src.height;
  const fx = Math.min(Math.max(x, 0), w - 1);
  const fy = Math.min(Math.max(y, 0), h - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(x0 + 1, w - 1);
  const y1 = Math.min(y0 + 1, h - 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const d = src.data;
  const i00 = (y0 * w + x0) * 4;
  const i01 = (y0 * w + x1) * 4;
  const i10 = (y1 * w + x0) * 4;
  const i11 = (y1 * w + x1) * 4;
  for (let c = 0; c < 3; c++) {
    const top = d[i00 + c] * (1 - tx) + d[i01 + c] * tx;
    const bot = d[i10 + c] * (1 - tx) + d[i11 + c] * tx;
    out[c] = top * (1 - ty) + bot * ty;
  }
  return true;
}

/**
 * Warp `src` into a new image of size outW x outH, where `m` maps source
 * coordinates to output coordinates. Pixels outside the source get `fill`.
 */
export function warpAffine(src: Img, m: Affine, outW: number, outH: number, fill: [number, number, number]): Img {
  const inv = invertAffine(m);
  const dst = createImg(outW, outH);
  const px = new Float32Array(3);
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const sx = inv[0] * x + inv[1] * y + inv[2];
      const sy = inv[3] * x + inv[4] * y + inv[5];
      const o = (y * outW + x) * 4;
      if (sample(src, sx, sy, px)) {
        dst.data[o] = px[0];
        dst.data[o + 1] = px[1];
        dst.data[o + 2] = px[2];
      } else {
        dst.data[o] = fill[0];
        dst.data[o + 1] = fill[1];
        dst.data[o + 2] = fill[2];
      }
      dst.data[o + 3] = 255;
    }
  }
  return dst;
}

/** Bilinear resize (area-averaged when shrinking a lot, to avoid jagged edges). */
export function resize(src: Img, outW: number, outH: number): Img {
  if (outW === src.width && outH === src.height) return cloneImg(src);
  let cur = src;
  // Halve repeatedly first when shrinking by more than 2x.
  while (cur.width >= outW * 2 && cur.height >= outH * 2) cur = halve(cur);
  const dst = createImg(outW, outH);
  const sx = cur.width / outW;
  const sy = cur.height / outH;
  const px = new Float32Array(3);
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      sample(cur, (x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5, px);
      const o = (y * outW + x) * 4;
      dst.data[o] = px[0];
      dst.data[o + 1] = px[1];
      dst.data[o + 2] = px[2];
      dst.data[o + 3] = 255;
    }
  }
  return dst;
}

function halve(src: Img): Img {
  const w = Math.floor(src.width / 2);
  const h = Math.floor(src.height / 2);
  const dst = createImg(w, h);
  const s = src.data;
  const sw = src.width;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const a = ((2 * y) * sw + 2 * x) * 4;
      const b = a + 4;
      const c = a + sw * 4;
      const d = c + 4;
      const o = (y * w + x) * 4;
      for (let k = 0; k < 3; k++) dst.data[o + k] = (s[a + k] + s[b + k] + s[c + k] + s[d + k]) / 4;
      dst.data[o + 3] = 255;
    }
  }
  return dst;
}

/** Copy a rectangle out of an image (clamped to its edges). */
export function crop(src: Img, x: number, y: number, w: number, h: number): Img {
  const dst = createImg(w, h);
  for (let j = 0; j < h; j++) {
    const sy = Math.min(Math.max(y + j, 0), src.height - 1);
    for (let i = 0; i < w; i++) {
      const sx = Math.min(Math.max(x + i, 0), src.width - 1);
      const si = (sy * src.width + sx) * 4;
      const di = (j * w + i) * 4;
      dst.data[di] = src.data[si];
      dst.data[di + 1] = src.data[si + 1];
      dst.data[di + 2] = src.data[si + 2];
      dst.data[di + 3] = 255;
    }
  }
  return dst;
}

/** Image to planar float tensor data, [1, 3, h, w]. Each value is v * scale + offset. */
export function toCHW(img: Img, order: 'rgb' | 'bgr', scale: number, offset: number): Float32Array {
  const n = img.width * img.height;
  const out = new Float32Array(3 * n);
  const map = order === 'rgb' ? [0, 1, 2] : [2, 1, 0];
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) out[c * n + i] = img.data[i * 4 + map[c]] * scale + offset;
  }
  return out;
}

/** Planar RGB floats back to an image. Each value is (v - offset) / scale, clamped. */
export function fromCHW(chw: Float32Array, width: number, height: number, scale: number, offset: number): Img {
  const n = width * height;
  const img = createImg(width, height);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) img.data[i * 4 + c] = Math.round((chw[c * n + i] - offset) / scale);
    img.data[i * 4 + 3] = 255;
  }
  return img;
}

/** True when the photo has (almost) no colour, like a black and white print. */
export function isGrayscale(img: Img): boolean {
  const n = img.width * img.height;
  const step = Math.max(1, Math.floor(n / 20000));
  let sum = 0;
  let count = 0;
  for (let i = 0; i < n; i += step) {
    const r = img.data[i * 4];
    const g = img.data[i * 4 + 1];
    const b = img.data[i * 4 + 2];
    sum += Math.max(r, g, b) - Math.min(r, g, b);
    count++;
  }
  return sum / count < 12;
}

// ---- CIE Lab (D65), matching OpenCV's float RGB<->Lab ----

function srgbToLinear(v: number): number {
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}
function linearToSrgb(v: number): number {
  return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
}
const XN = 0.950456;
const ZN = 1.088754;
function fLabInv(t: number): number {
  const t3 = t * t * t;
  return t3 > 0.008856 ? t3 : (t - 16 / 116) / 7.787;
}

// Lookup table: 8-bit sRGB value to linear.
const LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) LIN[i] = srgbToLinear(i / 255);

/** Lightness (L, 0..100) of every pixel. */
export function lightness(img: Img): Float32Array {
  const n = img.width * img.height;
  const L = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = LIN[img.data[i * 4]];
    const g = LIN[img.data[i * 4 + 1]];
    const b = LIN[img.data[i * 4 + 2]];
    const y = 0.212671 * r + 0.71516 * g + 0.072169 * b;
    L[i] = y > 0.008856 ? 116 * Math.cbrt(y) - 16 : 903.3 * y;
  }
  return L;
}

/** Build an sRGB image from L, a, b planes. */
export function labToImg(L: Float32Array, A: Float32Array, B: Float32Array, width: number, height: number): Img {
  const img = createImg(width, height);
  const n = width * height;
  for (let i = 0; i < n; i++) {
    const fy = (L[i] + 16) / 116;
    const fx = fy + A[i] / 500;
    const fz = fy - B[i] / 200;
    const x = fLabInv(fx) * XN;
    const y = fLabInv(fy);
    const z = fLabInv(fz) * ZN;
    const r = 3.240479 * x - 1.53715 * y - 0.498535 * z;
    const g = -0.969256 * x + 1.875991 * y + 0.041556 * z;
    const b = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    img.data[i * 4] = Math.round(linearToSrgb(Math.min(Math.max(r, 0), 1)) * 255);
    img.data[i * 4 + 1] = Math.round(linearToSrgb(Math.min(Math.max(g, 0), 1)) * 255);
    img.data[i * 4 + 2] = Math.round(linearToSrgb(Math.min(Math.max(b, 0), 1)) * 255);
    img.data[i * 4 + 3] = 255;
  }
  return img;
}

/** A gray image whose pixels have the given lightness and no colour. */
export function grayFromLightness(L: Float32Array, width: number, height: number): Img {
  const zero = new Float32Array(L.length);
  return labToImg(L, zero, zero, width, height);
}

/** Bilinear resize of one float plane. */
export function resizePlane(src: Float32Array, sw: number, sh: number, dw: number, dh: number): Float32Array {
  const out = new Float32Array(dw * dh);
  const sx = sw / dw;
  const sy = sh / dh;
  for (let y = 0; y < dh; y++) {
    const fy = Math.min(Math.max((y + 0.5) * sy - 0.5, 0), sh - 1);
    const y0 = Math.floor(fy);
    const y1 = Math.min(y0 + 1, sh - 1);
    const ty = fy - y0;
    for (let x = 0; x < dw; x++) {
      const fx = Math.min(Math.max((x + 0.5) * sx - 0.5, 0), sw - 1);
      const x0 = Math.floor(fx);
      const x1 = Math.min(x0 + 1, sw - 1);
      const tx = fx - x0;
      const top = src[y0 * sw + x0] * (1 - tx) + src[y0 * sw + x1] * tx;
      const bot = src[y1 * sw + x0] * (1 - tx) + src[y1 * sw + x1] * tx;
      out[y * dw + x] = top * (1 - ty) + bot * ty;
    }
  }
  return out;
}

/** Make sure the longest side is at most `max` pixels. */
export function limitSize(img: Img, max: number): Img {
  const long = Math.max(img.width, img.height);
  if (long <= max) return img;
  const s = max / long;
  return resize(img, Math.round(img.width * s), Math.round(img.height * s));
}
