import { type Img, cloneImg, createImg, crop, resize, resizePlane, toCHW } from './image';
import type { Runner } from './runner';

/**
 * Crack, scratch and tear repair.
 * 1. The scratch finder (Microsoft's "Bringing Old Photos Back to Life" detector) marks damaged pixels.
 * 2. MI-GAN fills the marked pixels, one 512 x 512 tile at a time, at the photo's own resolution.
 */

export interface DamageTuning {
  /** Longest side the scratch finder looks at. Bigger photos are checked on a smaller copy. */
  detectMax: number;
  /** A pixel counts as damage when the finder is at least this sure. */
  threshold: number;
  /** Below this share of damaged pixels the photo is treated as undamaged. */
  minDamage: number;
  /** How far each mark is grown, in pixels per 1000 px of the photo's longest side (at least 1 px). */
  growPer1000: number;
}

export const DAMAGE_TUNING: DamageTuning = {
  detectMax: 1024,
  threshold: 0.4,
  minDamage: 0.0005,
  growPer1000: 1.25,
};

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

export async function findDamage(runner: Runner, photo: Img, tune: DamageTuning = DAMAGE_TUNING, lowMemory = false): Promise<DamageMask> {
  const s = Math.min(1, tune.detectMax / Math.max(photo.width, photo.height));
  const w = Math.max(16, Math.round((photo.width * s) / 16) * 16);
  const h = Math.max(16, Math.round((photo.height * s) / 16) * 16);
  const small = resize(photo, w, h);
  const gray = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const v = 0.299 * small.data[i * 4] + 0.587 * small.data[i * 4 + 1] + 0.114 * small.data[i * 4 + 2];
    gray[i] = (v / 255 - 0.5) / 0.5;
  }
  const chance = lowMemory
    ? await detectInTiles(runner, gray, w, h)
    : (await runner.run('scratch', { input: { data: gray, dims: [1, 1, h, w] } })).output.data;
  return damageFromChance(chance, w, h, photo.width, photo.height, tune);
}

/** Side of the square the scratch finder sees at once, and how much of each tile's edge is thrown away. */
const DETECT_TILE = 512;
const DETECT_MARGIN = 64;

/**
 * Run the scratch finder over overlapping tiles instead of the whole picture. On a 1024 px photo
 * the whole-picture run needed about 1.7 GB, enough for phones to kill the tab; tiles need about
 * 0.5 GB and find the same damage (98-99.7% overlap on the test photos), but take about twice as
 * long, so only low-memory devices use them. Each tile keeps only its middle, away from edges the
 * network can't see past.
 */
export async function detectInTiles(runner: Runner, gray: Float32Array, w: number, h: number): Promise<Float32Array> {
  if (w <= DETECT_TILE && h <= DETECT_TILE) {
    return (await runner.run('scratch', { input: { data: gray, dims: [1, 1, h, w] } })).output.data;
  }
  const chance = new Float32Array(w * h);
  const tw = Math.min(DETECT_TILE, w);
  const th = Math.min(DETECT_TILE, h);
  const starts = (size: number, tile: number) => {
    if (size <= tile) return [0];
    const out: number[] = [];
    for (let p = 0; p + tile < size; p += tile - 2 * DETECT_MARGIN) out.push(p);
    out.push(size - tile);
    return out;
  };
  const tile = new Float32Array(tw * th);
  for (const ty of starts(h, th)) {
    for (const tx of starts(w, tw)) {
      for (let y = 0; y < th; y++) tile.set(gray.subarray((ty + y) * w + tx, (ty + y) * w + tx + tw), y * tw);
      const out = (await runner.run('scratch', { input: { data: tile, dims: [1, 1, th, tw] } })).output.data;
      // Keep the middle of the tile; at the photo's own edges keep everything up to the edge.
      const x0 = tx === 0 ? 0 : DETECT_MARGIN;
      const y0 = ty === 0 ? 0 : DETECT_MARGIN;
      const x1 = tx + tw >= w ? tw : tw - DETECT_MARGIN;
      const y1 = ty + th >= h ? th : th - DETECT_MARGIN;
      for (let y = y0; y < y1; y++) chance.set(out.subarray(y * tw + x0, y * tw + x1), (ty + y) * w + tx + x0);
    }
  }
  return chance;
}

/** Turn the finder's chance-of-damage map (w x h) into a mask at the photo's size (W x H). */
export function damageFromChance(chance: Float32Array, w: number, h: number, W: number, H: number, tune: DamageTuning = DAMAGE_TUNING): DamageMask {
  const prob = resizePlane(chance, w, h, W, H);
  let mask: Uint8Array = new Uint8Array(W * H);
  let count = 0;
  for (let i = 0; i < mask.length; i++) {
    if (prob[i] >= tune.threshold) {
      mask[i] = 1;
      count++;
    }
  }
  // Grow the marks so the light edges of each crack get filled too.
  const grow = Math.max(1, Math.round((Math.max(W, H) * tune.growPer1000) / 1000));
  mask = dilate(mask, W, H, grow);
  return { width: W, height: H, data: mask, share: count / mask.length };
}

export function hasDamage(m: DamageMask, tune: DamageTuning = DAMAGE_TUNING): boolean {
  return m.share >= tune.minDamage;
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
  const xs = tileStarts(W);
  const ys = tileStarts(H);
  // Tile position plus how much it overlaps the tile before it, left and above.
  const tiles: [number, number, number, number][] = [];
  for (let yi = 0; yi < ys.length; yi++) {
    for (let xi = 0; xi < xs.length; xi++) {
      const tx = xs[xi];
      const ty = ys[yi];
      const tw = Math.min(FILL, W);
      const th = Math.min(FILL, H);
      let any = false;
      for (let y = ty; y < ty + th && !any; y++) {
        for (let x = tx; x < tx + tw; x++) if (damage.data[y * W + x]) { any = true; break; }
      }
      if (any) tiles.push([tx, ty, xi > 0 ? xs[xi - 1] + FILL - tx : 0, yi > 0 ? ys[yi - 1] + FILL - ty : 0]);
    }
  }
  for (let t = 0; t < tiles.length; t++) {
    onProgress?.(t, tiles.length);
    const [tx, ty, overlapX, overlapY] = tiles[t];
    const tw = Math.min(FILL, W);
    const th = Math.min(FILL, H);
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
    // Only damaged pixels are replaced, with a hard edge: MI-GAN's output for the good pixels around
    // a hole is slightly off, so blending any of it in leaves a light outline around every repair.
    // Where this tile overlaps one already filled, fade from the earlier tile's guess to this one,
    // so there's no hard seam where one tile's guess ends and the next one's starts.
    for (let y = 0; y < th; y++) {
      const fadeY = y < overlapY ? (y + 0.5) / overlapY : 1;
      for (let x = 0; x < tw; x++) {
        const gi = (ty + y) * W + tx + x;
        if (!damage.data[gi]) continue;
        const a = fadeY * (x < overlapX ? (x + 0.5) / overlapX : 1);
        const o = gi * 4;
        const f = (y * tw + x) * 4;
        for (let c = 0; c < 3; c++) out.data[o + c] = out.data[o + c] * (1 - a) + filled.data[f + c] * a;
      }
    }
  }
  onProgress?.(tiles.length, tiles.length);
  return out;
}
