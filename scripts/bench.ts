/**
 * Runs the same restore pipeline the browser uses, in Node with ONNX Runtime Web's
 * WebAssembly backend (the processor-only path), and writes the results to disk.
 *
 * Usage: npm run bench -- <photo> [more photos] [--out dir] [--scale 1|2|4] [--colour] [--no-repair] [--threads n]
 */
import { readFileSync, mkdirSync } from 'node:fs';
import { basename, join } from 'node:path';
import * as ort from 'onnxruntime-web';
import sharp from 'sharp';
import type { Img } from '../src/lib/image';
import { limitSize } from '../src/lib/image';
import { colourise, restorePhoto } from '../src/lib/pipeline';
import type { ModelName, Runner, Tensor } from '../src/lib/runner';
import { MODELS } from '../src/lib/models';

const args = process.argv.slice(2);
const opt = (name: string, def: string) => {
  const i = args.indexOf(name);
  if (i < 0) return def;
  const v = args[i + 1];
  args.splice(i, 2);
  return v;
};
const outDir = opt('--out', 'bench-out');
const scale = Number(opt('--scale', '2')) as 1 | 2 | 4;
const threads = Number(opt('--threads', '4'));
const wantColour = args.includes('--colour');
const repair = !args.includes('--no-repair');
const photos = args.filter((a) => !a.startsWith('--'));

ort.env.wasm.numThreads = threads;

const sessions = new Map<ModelName, ort.InferenceSession>();
const loadTimes: Record<string, number> = {};
const runner: Runner = {
  async run(model, feeds) {
    let s = sessions.get(model);
    if (!s) {
      const t = performance.now();
      const bytes = readFileSync(join('public', MODELS[model].file));
      s = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      loadTimes[model] = performance.now() - t;
      sessions.set(model, s);
    }
    const f: Record<string, ort.Tensor> = {};
    for (const [k, v] of Object.entries(feeds)) f[k] = new ort.Tensor('float32', v.data, v.dims);
    const out = await s.run(f);
    const r: Record<string, Tensor> = {};
    for (const [k, v] of Object.entries(out)) r[k] = { data: v.data as Float32Array, dims: [...v.dims] };
    return r;
  },
};

async function readImg(path: string): Promise<Img> {
  const { data, info } = await sharp(path).rotate().ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return { width: info.width, height: info.height, data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.length) };
}
async function writeImg(img: Img, path: string) {
  await sharp(Buffer.from(img.data.buffer, img.data.byteOffset, img.data.length), { raw: { width: img.width, height: img.height, channels: 4 } })
    .jpeg({ quality: 92 })
    .toFile(path);
}

mkdirSync(outDir, { recursive: true });
for (const p of photos) {
  const name = basename(p).replace(/\.[^.]+$/, '').slice(0, 40);
  let img = await readImg(p);
  img = limitSize(img, scale === 1 ? 4096 : scale === 2 ? 1600 : 1000);
  const t0 = performance.now();
  const stageStart: Record<string, number> = {};
  const stageTime: Record<string, number> = {};
  const res = await restorePhoto(runner, img, {
    scale,
    fixFaces: true,
    repair,
    onProgress: (pr) => {
      // A stage can report done 0 more than once (crack repair: finding, then filling), so keep the first start.
      if (pr.done === 0 && !(pr.stage in stageStart)) stageStart[pr.stage] = performance.now();
      if (pr.done === pr.total) stageTime[pr.stage] = performance.now() - (stageStart[pr.stage] ?? performance.now());
    },
  });
  const t1 = performance.now();
  await writeImg(res.base, join(outDir, `${name}.base.jpg`));
  await writeImg(res.restored, join(outDir, `${name}.restored.jpg`));
  let colourMs = 0;
  if (wantColour) {
    const tc = performance.now();
    const [coloured] = await colourise(runner, res.restored, [res.restored]);
    colourMs = performance.now() - tc;
    await writeImg(coloured, join(outDir, `${name}.colour.jpg`));
  }
  console.log(JSON.stringify({
    photo: name, input: `${img.width}x${img.height}`, output: `${res.base.width}x${res.base.height}`, faces: res.faces.length,
    repairedPct: +(res.repaired * 100).toFixed(2), repairSec: +((stageTime.damage ?? 0) / 1000).toFixed(1),
    totalSec: +((t1 - t0) / 1000).toFixed(1),
    enlargeSec: +((stageTime.enlarge ?? 0) / 1000).toFixed(1),
    colourSec: +(colourMs / 1000).toFixed(1),
  }));
}
console.log('model load ms', loadTimes);
