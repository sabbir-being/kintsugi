/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web/webgpu';
import type { Img } from '../lib/image';
import { MODELS } from '../lib/models';
import { colourise, restorePhoto } from '../lib/pipeline';
import type { ModelName, Runner, Tensor } from '../lib/runner';
import type { FromWorker, ToWorker } from './protocol';

declare const self: DedicatedWorkerGlobalScope;

// The page's address, sent with 'init'. Model files and the runtime are relative to it.
let ROOT = '';
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 4, 8) : 1;

const CACHE = 'kintsugi-models-v1';
let backend: 'webgpu' | 'wasm' = 'wasm';
const sessions = new Map<ModelName, Promise<ort.InferenceSession>>();

function post(msg: FromWorker, transfer: Transferable[] = []) {
  self.postMessage(msg, transfer);
}

async function detectBackend(): Promise<'webgpu' | 'wasm'> {
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
    if (gpu && (await gpu.requestAdapter())) return 'webgpu';
  } catch {
    /* no WebGPU */
  }
  return 'wasm';
}

/** Download a model once, showing progress, and keep it in the browser's cache for next time. */
async function fetchModel(name: ModelName): Promise<Uint8Array> {
  const info = MODELS[name];
  const url = `${ROOT}${info.file}`;
  const cache = await caches.open(CACHE);
  const hit = await cache.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const res = await fetch(url);
  if (!res.ok || !res.body || isPage(res)) throw new Error(`${info.label} isn't installed. Run npm run models, then reload.`);
  const total = Number(res.headers.get('content-length')) || info.bytes;
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    post({ type: 'download', model: name, loaded, total });
  }
  const bytes = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    bytes.set(c, off);
    off += c.length;
  }
  await cache.put(url, new Response(bytes, { headers: { 'content-type': 'application/octet-stream' } }));
  return bytes;
}

/** A dev server answers a missing file with the app's own page, so check what came back. */
function isPage(res: Response): boolean {
  return (res.headers.get('content-type') ?? '').includes('text/html');
}

/** Whether a model file is on the site, without downloading it. */
async function isAvailable(name: ModelName): Promise<boolean> {
  try {
    const res = await fetch(`${ROOT}${MODELS[name].file}`, { method: 'HEAD' });
    return res.ok && !isPage(res);
  } catch {
    return false;
  }
}

function getSession(name: ModelName): Promise<ort.InferenceSession> {
  let s = sessions.get(name);
  if (!s) {
    s = (async () => {
      const bytes = await fetchModel(name);
      post({ type: 'status', text: `Getting ${MODELS[name].label} ready` });
      // The face finder is tiny and runs fine on the processor everywhere.
      const providers = backend === 'webgpu' && name !== 'yunet' ? ['webgpu', 'wasm'] : ['wasm'];
      return ort.InferenceSession.create(bytes, { executionProviders: providers, graphOptimizationLevel: 'all' });
    })();
    s.catch(() => sessions.delete(name));
    sessions.set(name, s);
  }
  return s;
}

const runner: Runner = {
  async run(model, feeds) {
    const session = await getSession(model);
    const f: Record<string, ort.Tensor> = {};
    for (const [k, v] of Object.entries(feeds)) f[k] = new ort.Tensor('float32', v.data, v.dims);
    const out = await session.run(f);
    const r: Record<string, Tensor> = {};
    for (const [k, v] of Object.entries(out)) {
      r[k] = { data: (await v.getData()) as Float32Array, dims: [...v.dims] };
      v.dispose();
    }
    return r;
  },
};

function toImageData(img: Img): ImageData {
  return new ImageData(img.data as Uint8ClampedArray<ArrayBuffer>, img.width, img.height);
}
function fromImageData(d: ImageData): Img {
  return { width: d.width, height: d.height, data: d.data };
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      ROOT = msg.root;
      // The runtime and its helper threads load from public/ort (see scripts/copy-ort.mjs).
      ort.env.wasm.wasmPaths = `${ROOT}ort/`;
      backend = await detectBackend();
      const cache = await caches.open(CACHE);
      const cached: ModelName[] = [];
      const available: ModelName[] = [];
      for (const name of Object.keys(MODELS) as ModelName[]) {
        if (await cache.match(`${ROOT}${MODELS[name].file}`)) cached.push(name);
        if (cached.includes(name) || (await isAvailable(name))) available.push(name);
      }
      post({ type: 'ready', backend, cached, available, threads: ort.env.wasm.numThreads ?? 1 });
    } else if (msg.type === 'restore') {
      const start = performance.now();
      const res = await restorePhoto(runner, fromImageData(msg.image), {
        scale: msg.scale,
        fixFaces: msg.fixFaces,
        repair: msg.repair,
        onProgress: (p) => post({ type: 'progress', ...p, elapsedMs: performance.now() - start }),
      });
      const base = toImageData(res.base);
      const restored = toImageData(res.restored);
      post({ type: 'restored', base, restored, faces: res.faces.length, repaired: res.repaired, ms: performance.now() - start }, [base.data.buffer, restored.data.buffer]);
    } else if (msg.type === 'colour') {
      const start = performance.now();
      post({ type: 'progress', stage: 'colour', done: 0, total: 1, elapsedMs: 0 });
      const [base, restored] = (await colourise(runner, fromImageData(msg.restored), [fromImageData(msg.base), fromImageData(msg.restored)])).map(toImageData);
      post({ type: 'coloured', base, restored, ms: performance.now() - start }, [base.data.buffer, restored.data.buffer]);
    }
  } catch (err) {
    post({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};
