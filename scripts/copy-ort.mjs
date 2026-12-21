// Copies ONNX Runtime Web's WebAssembly runtime into public/ort, so the app serves it
// itself and the runtime's helper threads load from their own file.
import { copyFileSync, mkdirSync } from 'node:fs';
const src = 'node_modules/onnxruntime-web/dist';
mkdirSync('public/ort', { recursive: true });
for (const f of ['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm']) {
  copyFileSync(`${src}/${f}`, `public/ort/${f}`);
}
