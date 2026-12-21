import { type Affine, type Img, createImg, resize, toCHW } from './image';
import type { Runner } from './runner';

export interface Face {
  box: [number, number, number, number]; // x, y, width, height in photo pixels
  score: number;
  landmarks: [number, number][]; // right eye, left eye, nose, right mouth corner, left mouth corner
}

const YUNET_SIZE = 640;

/** Find faces with YuNet (OpenCV Zoo, MIT licence). */
export async function detectFaces(runner: Runner, img: Img, minScore = 0.6): Promise<Face[]> {
  const scale = YUNET_SIZE / Math.max(img.width, img.height);
  const w = Math.max(1, Math.round(img.width * scale));
  const h = Math.max(1, Math.round(img.height * scale));
  const small = resize(img, w, h);
  const boxed = createImg(YUNET_SIZE, YUNET_SIZE);
  for (let y = 0; y < h; y++) {
    boxed.data.set(small.data.subarray(y * w * 4, (y + 1) * w * 4), y * YUNET_SIZE * 4);
  }
  // YuNet takes BGR pixel values 0..255.
  const input = toCHW(boxed, 'bgr', 1, 0);
  const out = await runner.run('yunet', { input: { data: input, dims: [1, 3, YUNET_SIZE, YUNET_SIZE] } });
  const faces: Face[] = [];
  [8, 16, 32].forEach((stride, i) => {
    const cls = out[String(i)].data;
    const obj = out[String(i + 3)].data;
    const bbox = out[String(i + 6)].data;
    const kps = out[String(i + 9)].data;
    const cols = YUNET_SIZE / stride;
    const rows = YUNET_SIZE / stride;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const k = r * cols + c;
        const s = Math.sqrt(clamp01(cls[k]) * clamp01(obj[k]));
        if (s < minScore) continue;
        const cx = (c + bbox[k * 4]) * stride;
        const cy = (r + bbox[k * 4 + 1]) * stride;
        const bw = Math.exp(bbox[k * 4 + 2]) * stride;
        const bh = Math.exp(bbox[k * 4 + 3]) * stride;
        const lm: [number, number][] = [];
        for (let p = 0; p < 5; p++) {
          lm.push([((kps[k * 10 + 2 * p] + c) * stride) / scale, ((kps[k * 10 + 2 * p + 1] + r) * stride) / scale]);
        }
        faces.push({
          box: [(cx - bw / 2) / scale, (cy - bh / 2) / scale, bw / scale, bh / scale],
          score: s,
          landmarks: lm,
        });
      }
    }
  });
  return nms(faces, 0.3);
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function iou(a: Face['box'], b: Face['box']): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]);
  const y2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a[2] * a[3] + b[2] * b[3] - inter);
}

function nms(faces: Face[], threshold: number): Face[] {
  const sorted = [...faces].sort((a, b) => b.score - a.score);
  const keep: Face[] = [];
  for (const f of sorted) {
    if (keep.every((k) => iou(k.box, f.box) < threshold)) keep.push(f);
  }
  return keep;
}

/** Where the five landmarks sit in a 512 x 512 FFHQ face, as GFPGAN expects. */
export const FFHQ_512: [number, number][] = [
  [192.98138, 239.94708],
  [318.90277, 240.1936],
  [256.63416, 314.01935],
  [201.26117, 371.41043],
  [313.08905, 371.15118],
];

/** Least-squares similarity transform (rotation, uniform scale, shift) from `src` points to `dst` points. */
export function similarityTransform(src: [number, number][], dst: [number, number][]): Affine {
  const n = src.length;
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1];
  }
  sx /= n; sy /= n; dx /= n; dy /= n;
  let a = 0, b = 0, norm = 0;
  for (let i = 0; i < n; i++) {
    const px = src[i][0] - sx;
    const py = src[i][1] - sy;
    const qx = dst[i][0] - dx;
    const qy = dst[i][1] - dy;
    a += px * qx + py * qy;
    b += px * qy - py * qx;
    norm += px * px + py * py;
  }
  a /= norm;
  b /= norm;
  // x' = a*x - b*y + tx ; y' = b*x + a*y + ty
  return [a, -b, dx - (a * sx - b * sy), b, a, dy - (b * sx + a * sy)];
}
