import { type Img, cloneImg, createImg, crop, resize, resizePlane, toCHW } from './image';
import type { Runner } from './runner';

/**
 * Crack, scratch and tear repair.
 * 1. The scratch finder (Microsoft's "Bringing Old Photos Back to Life" detector) marks damaged pixels.
 * 2. MI-GAN fills the marked pixels, one 512 x 512 tile at a time, at the photo's own resolution.
 */

/** Longest side the scratch finder looks at. Bigger photos are checked on a smaller copy. */
const DETECT_MAX = 1024;
/** A pixel counts as damage when the finder is at least this sure. */
const DETECT_THRESHOLD = 0.4;
/** Below this share of damaged pixels the photo is treated as undamaged. */
const MIN_DAMAGE = 0.0005;
const FILL = 512;
const FILL_STEP = 448;

export interface DamageMask {
  width: number;
  height: number;
  /** 1 where the photo is damaged. */
  data: Uint8Array;
  /** Share of the photo that is damaged, 0..1. */
  share: number;
}

export async function findDamage(runner: Runner, photo: Img): Promise<DamageMask> {
  const s = Math.min(1, DETECT_MAX / Math.max(photo.width, photo.height));
  const w = Math.max(16, Math.round((photo.width * s) / 16) * 16);
  const h = Math.max(16, Math.round((photo.height * s) / 16) * 16);
  const small = resize(photo, w, h);
  const gray = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const v = 0.299 * small.data[i * 4] + 0.587 * small.data[i * 4 + 1] + 0.114 * small.data[i * 4 + 2];
    gray[i] = (v / 255 - 0.5) / 0.5;
  }
  const out = await runner.run('scratch', { input: { data: gray, dims: [1, 1, h, w] } });
  const prob = resizePlane(out.output.data, w, h, photo.width, photo.height);
  let mask: Uint8Array = new Uint8Array(photo.width * photo.height);
  let count = 0;
  for (let i = 0; i < mask.length; i++) {
    if (prob[i] >= DETECT_THRESHOLD) {
      mask[i] = 1;
      count++;
    }
  }
  // Grow the marks a little so the edges of each crack get filled too.
  const grow = Math.max(1, Math.round(Math.max(photo.width, photo.height) / 800));
  mask = dilate(mask, photo.width, photo.height, grow);
  return { width: photo.width, height: photo.height, data: mask, share: count / mask.length };
}

export function hasDamage(m: DamageMask): boolean {
  return m.share >= MIN_DAMAGE;
}

function dilate(mask: Uint8Array, w: number, h: number, r: number): Uint8Array {
  // Separable max filter: rows, then columns.
  const tmp = new Uint8Array(mask.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let k = Math.max(0, x - r); k <= Math.min(w - 1, x + r) && !v; k++) v = mask[y * w + k];
      tmp[y * w + x] = v;
    }
  }
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let k = Math.max(0, y - r); k <= Math.min(h - 1, y + r) && !v; k++) v = tmp[k * w + x];
      out[y * w + x] = v;
    }
  }
  return out;
}

/** Soft version of the mask (0..1) so filled areas blend into the photo. */
function featherMask(mask: Uint8Array, w: number, h: number): Float32Array {
  const grown = dilate(mask, w, h, 1);
  const r = 2;
  const tmp = new Float32Array(mask.length);
  const out = new Float32Array(mask.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0, n = 0;
      for (let k = Math.max(0, x - r); k <= Math.min(w - 1, x + r); k++) { s += grown[y * w + k]; n++; }
      tmp[y * w + x] = s / n;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0, n = 0;
      for (let k = Math.max(0, y - r); k <= Math.min(h - 1, y + r); k++) { s += tmp[k * w + x]; n++; }
      // Damaged pixels themselves are always fully replaced.
      out[y * w + x] = mask[y * w + x] ? 1 : s / n;
    }
  }
  return out;
}

function tileStarts(size: number): number[] {
  if (size <= FILL) return [0];
  const starts: number[] = [];
  for (let p = 0; p + FILL < size; p += FILL_STEP) starts.push(p);
  starts.push(size - FILL);
  return starts;
}

/** Fill the damaged pixels with MI-GAN. */
export async function repairDamage(
  runner: Runner,
  photo: Img,
  damage: DamageMask,
  onProgress?: (done: number, total: number) => void,
): Promise<Img> {
  const out = cloneImg(photo);
  const W = photo.width;
  const H = photo.height;
  const tiles: [number, number][] = [];
  for (const ty of tileStarts(H)) {
    for (const tx of tileStarts(W)) {
      const tw = Math.min(FILL, W);
      const th = Math.min(FILL, H);
      let any = false;
      for (let y = ty; y < ty + th && !any; y++) {
        for (let x = tx; x < tx + tw; x++) if (damage.data[y * W + x]) { any = true; break; }
      }
      if (any) tiles.push([tx, ty]);
    }
  }
  const alpha = featherMask(damage.data, W, H);
  for (let t = 0; t < tiles.length; t++) {
    onProgress?.(t, tiles.length);
    const [tx, ty] = tiles[t];
    const tw = Math.min(FILL, W);
    const th = Math.min(FILL, H);
    // Use the already-repaired pixels, so overlapping tiles agree.
    let tile = crop(out, tx, ty, tw, th);
    let tmask: Float32Array = new Float32Array(tw * th);
    for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) tmask[y * tw + x] = damage.data[(ty + y) * W + tx + x];
    // Small photos are stretched to the model's 512 x 512.
    if (tw !== FILL || th !== FILL) {
      tile = resize(tile, FILL, FILL);
      tmask = resizePlane(tmask, tw, th, FILL, FILL);
    }
    const n = FILL * FILL;
    const rgb = toCHW(tile, 'rgb', 2 / 255, -1);
    const input = new Float32Array(4 * n);
    for (let i = 0; i < n; i++) {
      const known = tmask[i] > 0 ? 0 : 1;
      input[i] = known - 0.5;
      input[n + i] = rgb[i] * known;
      input[2 * n + i] = rgb[n + i] * known;
      input[3 * n + i] = rgb[2 * n + i] * known;
    }
    const res = await runner.run('migan', { input: { data: input, dims: [1, 4, FILL, FILL] } });
    let filled = createImg(FILL, FILL);
    const d = res.output.data;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) filled.data[i * 4 + c] = (d[c * n + i] * 0.5 + 0.5) * 255;
      filled.data[i * 4 + 3] = 255;
    }
    if (tw !== FILL || th !== FILL) filled = resize(filled, tw, th);
    for (let y = 0; y < th; y++) {
      for (let x = 0; x < tw; x++) {
        const gi = (ty + y) * W + tx + x;
        const a = alpha[gi];
        if (a <= 0) continue;
        const o = gi * 4;
        const f = (y * tw + x) * 4;
        for (let c = 0; c < 3; c++) out.data[o + c] = out.data[o + c] * (1 - a) + filled.data[f + c] * a;
      }
    }
  }
  onProgress?.(tiles.length, tiles.length);
  return out;
}
