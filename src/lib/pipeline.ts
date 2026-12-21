import { detectFaces, FFHQ_512, similarityTransform, type Face } from './faces';
import {
  type Affine, type Img, createImg, cloneImg, crop, fromCHW, grayFromLightness, invertAffine, labToImg,
  lightness, resize, resizePlane, toCHW, warpAffine,
} from './image';
import type { Runner } from './runner';
import { findDamage, hasDamage, repairDamage } from './damage';

export type Stage = 'damage' | 'faces' | 'enlarge' | 'colour';

export interface Progress {
  stage: Stage;
  done: number;
  total: number;
}

export interface RestoreOptions {
  scale: 1 | 2 | 4;
  /** Find cracks, scratches and tears and fill them in before anything else. */
  repair: boolean;
  fixFaces: boolean;
  /** Use less memory at some cost in speed: phones kill a tab that uses too much. */
  lowMemory?: boolean;
  onProgress?: (p: Progress) => void;
}

export interface RestoreResult {
  /** The whole photo enlarged, faces untouched. */
  base: Img;
  /** The same photo with every face restored at full strength. Blend with `base` for the strength slider. */
  restored: Img;
  faces: Face[];
  /** Share of the photo that was repaired, 0..1. */
  repaired: number;
}

/** Faces smaller than this many pixels across are left alone. */
const MIN_FACE = 14;
/** Grey used around the face crop, the same as GFPGAN's own tools. */
const CROP_FILL: [number, number, number] = [132, 133, 135];

export async function restorePhoto(runner: Runner, input: Img, opts: RestoreOptions): Promise<RestoreResult> {
  let photo = input;
  let repaired = 0;
  if (opts.repair) {
    opts.onProgress?.({ stage: 'damage', done: 0, total: 0 });
    const damage = await findDamage(runner, photo, undefined, opts.lowMemory);
    if (hasDamage(damage)) {
      photo = await repairDamage(runner, photo, damage, (done, total) => opts.onProgress?.({ stage: 'damage', done, total }));
      repaired = damage.share;
    }
  }
  const faces = opts.fixFaces ? (await detectFaces(runner, photo)).filter((f) => Math.min(f.box[2], f.box[3]) >= MIN_FACE) : [];

  const base = opts.scale === 1 ? cloneImg(photo) : await enlarge(runner, photo, opts.scale, opts.onProgress);
  const restored = cloneImg(base);
  const s = base.width / photo.width;

  for (let i = 0; i < faces.length; i++) {
    opts.onProgress?.({ stage: 'faces', done: i, total: faces.length });
    const toCrop = similarityTransform(faces[i].landmarks, FFHQ_512);
    const faceIn = warpAffine(photo, toCrop, 512, 512, CROP_FILL);
    const out = await runner.run('gfpgan', { input: { data: toCHW(faceIn, 'rgb', 2 / 255, -1), dims: [1, 3, 512, 512] } });
    const faceOut = fromCHW(clampSigned(out.output.data), 512, 512, 2 / 255, -1);
    // Crop space -> photo space -> enlarged photo space.
    const back = invertAffine(toCrop);
    const toBase: Affine = [back[0] * s, back[1] * s, back[2] * s, back[3] * s, back[4] * s, back[5] * s];
    pasteFace(restored, faceOut, toBase);
  }
  opts.onProgress?.({ stage: 'faces', done: faces.length, total: faces.length });
  return { base, restored, faces, repaired };
}

function clampSigned(d: Float32Array): Float32Array {
  for (let i = 0; i < d.length; i++) d[i] = d[i] < -1 ? -1 : d[i] > 1 ? 1 : d[i];
  return d;
}

/** Soft-edged mask for a 512 face: 1 in the middle, fading to 0 near the crop's edges. */
let faceMask: Float32Array | null = null;
function getFaceMask(): Float32Array {
  if (faceMask) return faceMask;
  const m = new Float32Array(512 * 512);
  const edge = 40; // pixels of fade
  const margin = 8;
  for (let y = 0; y < 512; y++) {
    for (let x = 0; x < 512; x++) {
      const d = Math.min(x, y, 511 - x, 511 - y) - margin;
      const t = Math.min(Math.max(d / edge, 0), 1);
      m[y * 512 + x] = t * t * (3 - 2 * t);
    }
  }
  faceMask = m;
  return m;
}

/** Blend a restored 512 face into `target`, where `m` maps face-crop pixels to target pixels. */
function pasteFace(target: Img, face: Img, m: Affine): void {
  const inv = invertAffine(m);
  const mask = getFaceMask();
  // Bounding box of the crop in the target.
  const corners = [[0, 0], [512, 0], [0, 512], [512, 512]].map(([x, y]) => [m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]]);
  const x0 = Math.max(0, Math.floor(Math.min(...corners.map((c) => c[0]))));
  const y0 = Math.max(0, Math.floor(Math.min(...corners.map((c) => c[1]))));
  const x1 = Math.min(target.width - 1, Math.ceil(Math.max(...corners.map((c) => c[0]))));
  const y1 = Math.min(target.height - 1, Math.ceil(Math.max(...corners.map((c) => c[1]))));
  // When the face is shrunk a lot, smooth it first so it doesn't alias.
  const scale = Math.hypot(m[0], m[3]);
  let src = face;
  let srcScale = 1;
  if (scale < 0.5) {
    const size = Math.max(32, Math.round(512 * scale * 2));
    src = resize(face, size, size);
    srcScale = size / 512;
  }
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const fx = inv[0] * x + inv[1] * y + inv[2];
      const fy = inv[3] * x + inv[4] * y + inv[5];
      if (fx < 0 || fy < 0 || fx > 511 || fy > 511) continue;
      const a = mask[Math.round(fy) * 512 + Math.round(fx)];
      if (a <= 0) continue;
      const sx = Math.min(fx * srcScale, src.width - 1);
      const sy = Math.min(fy * srcScale, src.height - 1);
      const ix = Math.floor(sx);
      const iy = Math.floor(sy);
      const jx = Math.min(ix + 1, src.width - 1);
      const jy = Math.min(iy + 1, src.height - 1);
      const tx = sx - ix;
      const ty = sy - iy;
      const o = (y * target.width + x) * 4;
      for (let c = 0; c < 3; c++) {
        const v = (src.data[(iy * src.width + ix) * 4 + c] * (1 - tx) + src.data[(iy * src.width + jx) * 4 + c] * tx) * (1 - ty) +
          (src.data[(jy * src.width + ix) * 4 + c] * (1 - tx) + src.data[(jy * src.width + jx) * 4 + c] * tx) * ty;
        target.data[o + c] = target.data[o + c] * (1 - a) + v * a;
      }
    }
  }
}

const TILE = 192;
const PAD = 12;

/** Enlarge with Real-ESRGAN (general x4v3), tile by tile so memory stays low. */
export async function enlarge(runner: Runner, photo: Img, scale: 2 | 4, onProgress?: (p: Progress) => void): Promise<Img> {
  const S = 4;
  const out4 = createImg(photo.width * S, photo.height * S);
  const tilesX = Math.ceil(photo.width / TILE);
  const tilesY = Math.ceil(photo.height / TILE);
  const total = tilesX * tilesY;
  let done = 0;
  for (let ty = 0; ty < tilesY; ty++) {
    for (let tx = 0; tx < tilesX; tx++) {
      onProgress?.({ stage: 'enlarge', done, total });
      const x = tx * TILE;
      const y = ty * TILE;
      const w = Math.min(TILE, photo.width - x);
      const h = Math.min(TILE, photo.height - y);
      const px0 = Math.max(0, x - PAD);
      const py0 = Math.max(0, y - PAD);
      const px1 = Math.min(photo.width, x + w + PAD);
      const py1 = Math.min(photo.height, y + h + PAD);
      const tile = crop(photo, px0, py0, px1 - px0, py1 - py0);
      const res = await runner.run('realesrgan', { input: { data: toCHW(tile, 'rgb', 1 / 255, 0), dims: [1, 3, tile.height, tile.width] } });
      const ow = tile.width * S;
      const oh = tile.height * S;
      const d = res.output.data;
      const n = ow * oh;
      // Copy the tile's own area (without padding) into the output.
      const offX = (x - px0) * S;
      const offY = (y - py0) * S;
      for (let j = 0; j < h * S; j++) {
        for (let i = 0; i < w * S; i++) {
          const si = (offY + j) * ow + offX + i;
          const di = ((y * S + j) * out4.width + x * S + i) * 4;
          out4.data[di] = d[si] * 255 + 0.5;
          out4.data[di + 1] = d[n + si] * 255 + 0.5;
          out4.data[di + 2] = d[2 * n + si] * 255 + 0.5;
          out4.data[di + 3] = 255;
        }
      }
      done++;
    }
  }
  onProgress?.({ stage: 'enlarge', done: total, total });
  return scale === 4 ? out4 : resize(out4, photo.width * 2, photo.height * 2);
}

const COLOUR_SIZE = 512;

/**
 * Colourise with DDColor: the model guesses the colour (a, b in Lab) from a small gray copy,
 * and the guess is laid over the full-size photo's own lightness, so no detail is lost.
 * The same colour is applied to every image in `targets` (they must be the same size).
 */
export async function colourise(runner: Runner, source: Img, targets: Img[]): Promise<Img[]> {
  const L = lightness(source);
  const gray = grayFromLightness(L, source.width, source.height);
  const small = resize(gray, COLOUR_SIZE, COLOUR_SIZE);
  const out = await runner.run('ddcolor', { input: { data: toCHW(small, 'rgb', 1 / 255, 0), dims: [1, 3, COLOUR_SIZE, COLOUR_SIZE] } });
  const n = COLOUR_SIZE * COLOUR_SIZE;
  const ab = removeMagentaCast(out.output.data, n);
  const a = resizePlane(ab.subarray(0, n), COLOUR_SIZE, COLOUR_SIZE, source.width, source.height);
  const b = resizePlane(ab.subarray(n, 2 * n), COLOUR_SIZE, COLOUR_SIZE, source.width, source.height);
  return targets.map((t) => labToImg(lightness(t), a, b, t.width, t.height));
}

/** Share of the photo's excess magenta that is taken out (see removeMagentaCast). */
const CAST_REMOVAL = 0.5;

/**
 * DDColor often lays a pink or magenta tint over a whole old photo. Natural colour in a photo
 * averages out warm (Lab b, yellow, at least as strong as a, red-magenta), so only the part of
 * the average a that goes beyond b, and any average blue (b below 0), counts as a cast. Half of
 * it is taken out of every pixel: removing all of it overshoots into teal, because the model
 * keeps clothes red while the background swings the other way. Well-coloured photos are untouched.
 */
function removeMagentaCast(ab: Float32Array, n: number): Float32Array {
  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < n; i++) {
    meanA += ab[i];
    meanB += ab[n + i];
  }
  meanA /= n;
  meanB /= n;
  const shiftA = CAST_REMOVAL * Math.max(0, meanA - Math.max(meanB, 0));
  const shiftB = CAST_REMOVAL * Math.min(0, meanB);
  const out = new Float32Array(2 * n);
  for (let i = 0; i < n; i++) {
    out[i] = ab[i] - shiftA;
    out[n + i] = ab[n + i] - shiftB;
  }
  return out;
}
