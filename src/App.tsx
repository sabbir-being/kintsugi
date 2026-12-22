import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { GitHubIcon, HomeSections, REPO_URL } from './components/HomeSections';
import { Logo } from './components/Logo';
import { SampleCompare } from './components/SampleCompare';
import { SeamCompare } from './components/SeamCompare';
import { MODELS } from './lib/models';
import type { ModelName } from './lib/runner';
import type { FromWorker, ToWorker } from './worker/protocol';

const MAX_INPUT = 4096; // longest side we accept, larger photos are scaled down first
const MAX_OUTPUT = 6000; // longest side after enlarging
// Rough speed on a processor alone (4 threads), measured with the bench script.
const CPU_SEC_PER_MP_ENLARGE = 38;
const CPU_SEC_PER_FACE = 6;

type Phase = 'empty' | 'loaded' | 'working' | 'done';

interface Photo {
  name: string;
  bitmap: ImageBitmap;
  data: ImageData;
  gray: boolean;
}

interface Result {
  base: ImageData;
  restored: ImageData;
  faces: number;
  repaired: number;
  ms: number;
  coloured: boolean;
}

/** Where the step of an unfinished job is kept, to explain a reload (see lastCrash). */
const CRUMB = 'kintsugi-last-step';

function mb(bytes: number) {
  return `${Math.round(bytes / 1e6)} MB`;
}

/** "A", "A and B", "A, B and C" */
function listOf(items: string[]) {
  return items.length < 2 ? items.join('') : `${items.slice(0, -1).join(', ')} and ${items[items.length - 1]}`;
}

function seconds(s: number) {
  if (s < 60) return `${Math.max(1, Math.round(s))} seconds`;
  const m = Math.round(s / 60);
  return m === 1 ? 'about a minute' : `about ${m} minutes`;
}

async function loadPhoto(file: File): Promise<Photo> {
  let bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const long = Math.max(bitmap.width, bitmap.height);
  if (long > MAX_INPUT) {
    const s = MAX_INPUT / long;
    bitmap = await createImageBitmap(bitmap, {
      resizeWidth: Math.round(bitmap.width * s),
      resizeHeight: Math.round(bitmap.height * s),
      resizeQuality: 'high',
    });
  }
  const c = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = c.getContext('2d')!;
  ctx.drawImage(bitmap, 0, 0);
  const data = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
  // Black and white check on a sample of pixels.
  let sum = 0;
  let n = 0;
  const step = Math.max(1, Math.floor((data.width * data.height) / 20000)) * 4;
  for (let i = 0; i < data.data.length; i += step) {
    const r = data.data[i], g = data.data[i + 1], b = data.data[i + 2];
    sum += Math.max(r, g, b) - Math.min(r, g, b);
    n++;
  }
  return { name: file.name, bitmap, data, gray: sum / n < 12 };
}

export default function App() {
  const worker = useRef<Worker | null>(null);
  const [backend, setBackend] = useState<'webgpu' | 'wasm' | null>(null);
  const [cached, setCached] = useState<Set<ModelName>>(new Set());
  const [available, setAvailable] = useState<Set<ModelName> | null>(null);
  const [phase, setPhase] = useState<Phase>('empty');
  const [photo, setPhoto] = useState<Photo | null>(null);
  const [scale, setScale] = useState<1 | 2 | 4>(2);
  const [fixFaces, setFixFaces] = useState(true);
  const [repair, setRepair] = useState(true);
  const [strength, setStrength] = useState(0.8);
  const [result, setResult] = useState<Result | null>(null);
  const [status, setStatus] = useState('');
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState('');
  // If the page reloads in the middle of a job (on a phone that usually means the browser ran out
  // of memory), say where it stopped, so the visitor knows what happened and can tell us.
  const [lastCrash, setLastCrash] = useState<string | null>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(CRUMB) ?? 'null') as { step: string; at: number } | null;
      localStorage.removeItem(CRUMB);
      return saved && Date.now() - saved.at < 30 * 60 * 1000 ? saved.step : null;
    } catch {
      return null;
    }
  });
  const lastCrumb = useRef('');
  const setStep = (text: string) => {
    setStatus(text);
    // Save the step without its changing numbers, so a download doesn't write on every chunk.
    const key = text.replace(/[\d.]+/g, '#');
    if (key === lastCrumb.current) return;
    lastCrumb.current = key;
    try {
      localStorage.setItem(CRUMB, JSON.stringify({ step: text.replace(/, [\d.]+ MB of [\d.]+ MB/, ''), at: Date.now() }));
    } catch {
      /* private mode or storage full: nothing to remember */
    }
  };
  const jobEnded = () => {
    lastCrumb.current = '';
    try {
      localStorage.removeItem(CRUMB);
    } catch {
      /* ignore */
    }
  };
  const [ask, setAsk] = useState<{ models: ModelName[]; then: () => void } | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [format, setFormat] = useState<'jpeg' | 'png'>('jpeg');
  const fileInput = useRef<HTMLInputElement>(null);
  const cameraInput = useRef<HTMLInputElement>(null);
  const hasResult = useRef(false);
  hasResult.current = result != null;

  // On phones the AI worker is shut down after every job (see freeMemory) and started again
  // for the next one, so it's created here rather than once.
  const lowMemory = useRef(false);
  // Shown in the interface: phones can't run the colour model (see the Add colour button).
  const [isPhone, setIsPhone] = useState(false);
  const startWorker = () => {
    const w = new Worker(new URL('./worker/restore.worker.ts', import.meta.url), { type: 'module' });
    worker.current = w;
    w.onmessage = onWorkerMessage;
    w.postMessage({ type: 'init', root: new URL('./', document.baseURI).href } satisfies ToWorker);
    return w;
  };
  const send = (msg: ToWorker, transfer: Transferable[] = []) => (worker.current ?? startWorker()).postMessage(msg, transfer);
  // The models stay loaded between jobs, which makes the next photo fast. On a phone that's about
  // 1 GB held for as long as the tab is open, and Android slows every other app to make room, so
  // there the worker is stopped after each job, which gives all of it back. The next job reloads
  // the models from the browser's storage in a few seconds; nothing is downloaded again.
  const freeMemory = () => {
    if (!lowMemory.current || !worker.current) return;
    worker.current.terminate();
    worker.current = null;
  };

  function onWorkerMessage(e: MessageEvent<FromWorker>) {
    const m = e.data;
    switch (m.type) {
      case 'ready':
        lowMemory.current = m.lowMemory;
        setIsPhone(m.lowMemory);
        setBackend(m.backend);
        setCached(new Set(m.cached));
        setAvailable(new Set(m.available));
        if (!m.available.includes('scratch') || !m.available.includes('migan')) setRepair(false);
        break;
      case 'download':
        setStep(`Downloading ${MODELS[m.model].label}, ${mb(m.loaded)} of ${mb(m.total)}. This happens only once.`);
        setProgress(m.loaded / m.total);
        if (m.loaded >= m.total) setCached((c) => new Set(c).add(m.model));
        break;
      case 'status':
        setStep(m.text);
        setProgress(null);
        break;
      case 'progress': {
        if (m.stage === 'damage') {
          setStep(m.total === 0 ? 'Looking for cracks and scratches' : `Repairing cracks and scratches, part ${Math.min(m.done + 1, m.total)} of ${m.total}`);
        } else if (m.stage === 'enlarge') {
          const left = m.done > 0 ? ((m.elapsedMs / m.done) * (m.total - m.done)) / 1000 : null;
          setStep(`Enlarging the photo${left != null ? `, ${seconds(left)} left` : ''}`);
        } else if (m.stage === 'faces') {
          setStep(m.total === 0 ? 'Looking for faces' : `Restoring face ${Math.min(m.done + 1, m.total)} of ${m.total}`);
        } else {
          setStep('Adding colour');
        }
        setProgress(m.total ? m.done / m.total : null);
        break;
      }
      case 'restored':
        jobEnded();
        setResult({ base: m.base, restored: m.restored, faces: m.faces, repaired: m.repaired, ms: m.ms, coloured: false });
        setPhase('done');
        setStatus('');
        setProgress(null);
        freeMemory();
        break;
      case 'coloured':
        jobEnded();
        setResult((r) => (r ? { ...r, base: m.base, restored: m.restored, coloured: true } : r));
        setPhase('done');
        setStatus('');
        setProgress(null);
        freeMemory();
        break;
      case 'error':
        jobEnded();
        setError(m.message);
        setPhase((p) => (p === 'working' ? (hasResult.current ? 'done' : 'loaded') : p));
        setStatus('');
        setProgress(null);
        freeMemory();
        break;
    }
  }

  useEffect(() => {
    const w = startWorker();
    return () => {
      w.terminate();
      if (worker.current === w) worker.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const openFile = useCallback(async (file: File | undefined) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setError('That file isn’t a photo. Try a JPG, PNG or WebP.');
      return;
    }
    setError('');
    try {
      const p = await loadPhoto(file);
      setPhoto(p);
      setResult(null);
      const long = Math.max(p.data.width, p.data.height);
      // Enlarging is the heaviest step for memory; phones start with it off (it can still be turned on).
      setScale(long <= 1400 && !lowMemory.current ? 2 : 1);
      setPhase('loaded');
      // The home page is long; start the workspace at the top.
      window.scrollTo({ top: 0 });
    } catch {
      setError('This photo couldn’t be opened. Try saving it as a JPG first.');
    }
  }, []);

  // A public domain photo (Wikimedia Commons) for visitors without an old photo to hand.
  const trySample = useCallback(async () => {
    try {
      const blob = await (await fetch('./samples/group-before.jpg')).blob();
      await openFile(new File([blob], 'sample-group-photo.jpg', { type: 'image/jpeg' }));
    } catch {
      setError('The sample photo couldn’t be loaded. Check your connection and try again.');
    }
  }, [openFile]);

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const item = [...(e.clipboardData?.items ?? [])].find((i) => i.type.startsWith('image/'));
      if (item) openFile(item.getAsFile() ?? undefined);
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [openFile]);

  const canRepair = !available || (available.has('scratch') && available.has('migan'));
  const long = photo ? Math.max(photo.data.width, photo.data.height) : 0;
  const scaleOk = (s: number) => long * s <= MAX_OUTPUT;

  const estimate = useMemo(() => {
    if (!photo || backend !== 'wasm') return null;
    const mp = (photo.data.width * photo.data.height) / 1e6;
    return (scale > 1 ? mp * CPU_SEC_PER_MP_ENLARGE : 0) + (fixFaces ? 2 * CPU_SEC_PER_FACE : 0);
  }, [photo, backend, scale, fixFaces]);

  /** Ask before a large first-time download, then run. */
  const withModels = (models: ModelName[], then: () => void) => {
    const missing = models.filter((m) => !cached.has(m) && MODELS[m].bytes > 10e6);
    if (missing.length) setAsk({ models: missing, then });
    else then();
  };

  const restore = () => {
    if (!photo) return;
    const needed: ModelName[] = [];
    if (repair && canRepair) needed.push('scratch', 'migan');
    if (fixFaces) needed.push('yunet', 'gfpgan');
    if (scale > 1) needed.push('realesrgan');
    if (!needed.length) {
      setError('Pick at least one: repair cracks, fix faces or enlarge.');
      return;
    }
    withModels(needed, () => {
      setError('');
      setPhase('working');
      setStep('Starting');
      const copy = new ImageData(new Uint8ClampedArray(photo.data.data), photo.data.width, photo.data.height);
      send({ type: 'restore', image: copy, scale, fixFaces, repair: repair && canRepair }, [copy.data.buffer]);
    });
  };

  const addColour = () => {
    if (!result) return;
    withModels(['ddcolor'], () => {
      setError('');
      setPhase('working');
      setStep('Adding colour');
      const base = new ImageData(new Uint8ClampedArray(result.base.data), result.base.width, result.base.height);
      const restored = new ImageData(new Uint8ClampedArray(result.restored.data), result.restored.width, result.restored.height);
      send({ type: 'colour', base, restored }, [base.data.buffer, restored.data.buffer]);
    });
  };

  const save = async () => {
    if (!result || !photo) return;
    const { width, height } = result.base;
    const c = new OffscreenCanvas(width, height);
    const ctx = c.getContext('2d')!;
    ctx.putImageData(result.base, 0, 0);
    const top = new OffscreenCanvas(width, height);
    top.getContext('2d')!.putImageData(result.restored, 0, 0);
    ctx.globalAlpha = strength;
    ctx.drawImage(top, 0, 0);
    const blob = await c.convertToBlob({ type: `image/${format}`, quality: 0.95 });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    const stem = photo.name.replace(/\.[^.]+$/, '');
    a.download = `${stem}-ai-restored.${format === 'jpeg' ? 'jpg' : 'png'}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
  };

  const reset = () => {
    setPhoto(null);
    setResult(null);
    setPhase('empty');
    setError('');
  };

  return (
    <div className="app">
      <header className="top">
        <div className="brand">
          <Logo />
          <span className="wordmark">Kintsugi</span>
        </div>
        <div className="top-right">
          <span className="privacy-pill">
            <svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path d="M12 2l8 4v6c0 5-3.5 9-8 10-4.5-1-8-5-8-10V6z" fill="none" stroke="currentColor" strokeWidth="2" /></svg>
            Your photos never leave this device
          </span>
          <a className="gh-link" href={REPO_URL} target="_blank" rel="noreferrer" aria-label="Kintsugi on GitHub">
            <GitHubIcon size={18} />
            <span>GitHub</span>
          </a>
        </div>
      </header>

      <main>
        {phase === 'empty' && (
          <>
          <section className="hero">
            <div className="hero-copy">
            <h1>Bring old photos back, gently.</h1>
            <p className="lede">Repair cracks and scratches, sharpen faded faces, enlarge small prints and add colour to black and white photos. It's free, and everything happens in your browser.</p>
            {lastCrash && (
              <div className="crash-note" role="status">
                <p>
                  <strong>The page reloaded last time</strong> while it was at: “{lastCrash}”. On a phone this usually means the browser ran out of
                  memory.{' '}
                  {/colou?r/i.test(lastCrash)
                    ? 'Adding colour needs more memory than a phone can give one page, so it’s only offered on computers now.'
                    : 'Try again with Enlarge off, or with a smaller photo.'}
                </p>
                <button className="btn link" onClick={() => setLastCrash(null)}>Dismiss</button>
              </div>
            )}
            <div
              className={`drop ${dragOver ? 'over' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                openFile(e.dataTransfer.files[0]);
              }}
              onClick={() => fileInput.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && fileInput.current?.click()}
            >
              <div className="drop-inner">
                <strong className="on-pointer">Drop an old photo here</strong>
                <span className="on-pointer">or click to choose one. You can also paste it.</span>
                <strong className="on-touch">Choose an old photo</strong>
                <span className="on-touch">Tap to pick one from your phone.</span>
              </div>
            </div>
            <div className="row hero-actions">
              <button className="btn ghost" onClick={() => cameraInput.current?.click()}>
                <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M4 8h3l2-3h6l2 3h3v11H4z M12 17a4 4 0 1 0 0-8 4 4 0 0 0 0 8z" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" /></svg>
                Take a picture of a print
              </button>
              <button className="btn ghost" onClick={trySample}>
                <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M4 5h16v14H4z M4 15l4-4 4 4 3-3 5 5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" /></svg>
                Try a sample photo
              </button>
            </div>
            {error && <p className="error" role="alert">{error}</p>}
            </div>
            <figure className="hero-sample">
              <SampleCompare before="./samples/group-before.jpg" after="./samples/group-after.jpg" width={1312} height={1200} alt="A badly flaked group photo" />
              <figcaption>A badly flaked group photo, repaired with Kintsugi. Drag the seam. Photo: public domain, Wikimedia Commons.</figcaption>
            </figure>
          </section>
          <HomeSections />
          </>
        )}

        {photo && phase !== 'empty' && (
          <section className="workspace">
            <div className="stage">
              {result ? (
                <SeamCompare before={photo.bitmap} base={result.base} restored={result.restored} strength={strength} />
              ) : (
                <div className="compare" style={{ aspectRatio: `${photo.data.width} / ${photo.data.height}` }}>
                  <canvas
                    className="layer"
                    ref={(c) => {
                      if (c && photo) {
                        c.width = photo.bitmap.width;
                        c.height = photo.bitmap.height;
                        c.getContext('2d')!.drawImage(photo.bitmap, 0, 0);
                      }
                    }}
                    aria-label="Your photo"
                  />
                  {phase === 'working' && <div className="scan" aria-hidden="true" />}
                </div>
              )}
            </div>

            <aside className="panel">
              {phase === 'working' ? (
                <div className="working" aria-live="polite">
                  <p className="status">{status}</p>
                  <div className="bar">
                    <div className={`bar-fill ${progress == null ? 'indeterminate' : ''}`} style={{ width: progress == null ? undefined : `${Math.round(progress * 100)}%` }} />
                  </div>
                  <p className="hint">You can keep this tab open in the background.</p>
                </div>
              ) : result ? (
                <>
                  <h2>Restored</h2>
                  <p className="meta">
                    {result.repaired > 0 ? 'Cracks repaired, ' : ''}
                    {result.faces === 1 ? '1 face fixed' : `${result.faces} faces fixed`}
                    {result.base.width !== photo.data.width ? `, enlarged to ${result.base.width} × ${result.base.height}` : ''}
                    {`, in ${seconds(result.ms / 1000)}`}
                  </p>
                  {result.faces > 0 && (
                    <label className="field">
                      <span className="field-label">
                        Face strength <b>{Math.round(strength * 100)}%</b>
                      </span>
                      <input type="range" min={0} max={1} step={0.01} value={strength} onChange={(e) => setStrength(Number(e.target.value))} />
                      <span className="hint">Lower it if a face looks less like the person.</span>
                    </label>
                  )}
                  {!result.coloured && !isPhone && (
                    <button className={`btn ${photo.gray ? 'gold' : 'ghost'}`} onClick={addColour}>
                      Add colour{photo.gray ? '' : ' (for black and white photos)'}
                    </button>
                  )}
                  {!result.coloured && isPhone && (
                    // The colour model needs well over 1 GB of memory at once; on an Android phone it
                    // made Chrome stop responding and crash the tab.
                    <p className="hint colour-note">
                      Adding colour needs more memory than a phone can give one page. Save this photo and open it on a
                      computer to add colour.
                    </p>
                  )}
                  <div className="row">
                    <select value={format} onChange={(e) => setFormat(e.target.value as 'jpeg' | 'png')} aria-label="File type">
                      <option value="jpeg">JPG</option>
                      <option value="png">PNG</option>
                    </select>
                    <button className="btn primary grow" onClick={save}>Save photo</button>
                  </div>
                  <button className="btn link" onClick={reset}>Restore another photo</button>
                </>
              ) : (
                <>
                  <h2>Ready to restore</h2>
                  <p className="meta">
                    {photo.data.width} × {photo.data.height}
                    {photo.gray ? ', black and white' : ''}
                  </p>
                  <label className="check">
                    <input type="checkbox" checked={repair && canRepair} disabled={!canRepair} onChange={(e) => setRepair(e.target.checked)} />
                    <span>Repair cracks and scratches</span>
                  </label>
                  {!canRepair && <p className="hint">Crack repair isn't installed. Run npm run models to add it.</p>}
                  <label className="check">
                    <input type="checkbox" checked={fixFaces} onChange={(e) => setFixFaces(e.target.checked)} />
                    <span>Fix faces</span>
                  </label>
                  <div className="field">
                    <span className="field-label">Enlarge</span>
                    <div className="seg" role="radiogroup" aria-label="Enlarge">
                      {([1, 2, 4] as const).map((s) => (
                        <button key={s} role="radio" aria-checked={scale === s} className={scale === s ? 'on' : ''} disabled={!scaleOk(s)} onClick={() => setScale(s)}>
                          {s === 1 ? 'Off' : `${s}×`}
                        </button>
                      ))}
                    </div>
                  </div>
                  {estimate != null && estimate > 15 && (
                    <p className="hint">This device has no graphics chip the browser can use, so it may take {seconds(estimate)}.</p>
                  )}
                  <button className="btn primary" onClick={restore} disabled={!backend}>
                    {backend ? 'Restore photo' : 'Getting ready…'}
                  </button>
                  <button className="btn link" onClick={reset}>Choose a different photo</button>
                </>
              )}
              {error && <p className="error" role="alert">{error}</p>}
            </aside>
          </section>
        )}

        {ask && (
          <div className="dialog-backdrop" role="dialog" aria-modal="true" aria-labelledby="dl-title">
            <div className="dialog">
              <h3 id="dl-title">One-time download</h3>
              <p>
                {listOf(ask.models.map((m) => MODELS[m].label))} {ask.models.length === 1 ? 'needs' : 'need'}{' '}
                {mb(ask.models.reduce((s, m) => s + MODELS[m].bytes, 0))} the first time. After that{' '}
                {ask.models.length === 1 ? "it's saved in your browser and works offline." : "they're saved in your browser and work offline."}
              </p>
              <p className="hint">On mobile data, you may want to wait for Wi-Fi.</p>
              <div className="row">
                <button className="btn ghost grow" onClick={() => setAsk(null)}>Not now</button>
                <button
                  className="btn primary grow"
                  onClick={() => {
                    const then = ask.then;
                    setAsk(null);
                    then();
                  }}
                >
                  Download
                </button>
              </div>
            </div>
          </div>
        )}

        <input ref={fileInput} type="file" accept="image/*" hidden onChange={(e) => openFile(e.target.files?.[0])} />
        <input ref={cameraInput} type="file" accept="image/*" capture="environment" hidden onChange={(e) => openFile(e.target.files?.[0])} />
      </main>

      <footer className="foot">
        <p>
          {backend === 'webgpu' ? 'Running on your graphics chip.' : backend === 'wasm' ? 'Running on your processor.' : ''} Faces are rebuilt by AI, so a restored face is a
          close guess, not a record.
        </p>
        <details>
          <summary>Open source models and licences</summary>
          <ul>
            {(Object.keys(MODELS) as ModelName[]).map((m) => (
              <li key={m}>
                <a href={MODELS[m].source} target="_blank" rel="noreferrer">{MODELS[m].label}</a>: {MODELS[m].licence}
              </li>
            ))}
          </ul>
          <p>The Kintsugi app is MIT licensed. Code from other projects, libraries and fonts are listed in <a href={`${REPO_URL}/blob/main/THIRD_PARTY_NOTICES.md`} target="_blank" rel="noreferrer">THIRD_PARTY_NOTICES.md</a>.</p>
        </details>
        <p className="credit">
          Made by <a href="https://realsabbir.dev" target="_blank" rel="noreferrer">Md. Sabbir Howlader</a>
          <span aria-hidden="true"> · </span>
          <a href={REPO_URL} target="_blank" rel="noreferrer">Source on GitHub</a>
        </p>
      </footer>
    </div>
  );
}
