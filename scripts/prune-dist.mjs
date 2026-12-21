// After `vite build`: when the models come from a separate file host (VITE_ASSET_BASE), leave
// the model files and the runtime's big WebAssembly file out of dist, since the site doesn't serve them.
import { existsSync, readdirSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { loadEnv } from 'vite';

const base = loadEnv('production', process.cwd(), 'VITE_').VITE_ASSET_BASE;
if (!base) {
  console.log('Models and runtime are served by the site itself (no VITE_ASSET_BASE).');
} else {
  const removed = [];
  for (const dir of ['dist/models', 'dist/ort']) {
    if (!existsSync(dir)) continue;
    for (const f of readdirSync(dir)) {
      if (f.endsWith('.onnx') || f.endsWith('.wasm')) {
        rmSync(join(dir, f));
        removed.push(`${dir}/${f}`);
      }
    }
  }
  console.log(`Models and runtime come from ${base}. Left out of dist: ${removed.join(', ') || 'nothing'}`);
}
