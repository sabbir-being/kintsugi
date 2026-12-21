import type { Stage } from '../lib/pipeline';
import type { ModelName } from '../lib/runner';

export type ToWorker =
  | { type: 'init'; root: string }
  | { type: 'restore'; image: ImageData; scale: 1 | 2 | 4; fixFaces: boolean; repair: boolean }
  | { type: 'colour'; base: ImageData; restored: ImageData };

export type FromWorker =
  | { type: 'ready'; backend: 'webgpu' | 'wasm'; cached: ModelName[]; available: ModelName[]; threads: number; lowMemory: boolean }
  | { type: 'download'; model: ModelName; loaded: number; total: number }
  | { type: 'status'; text: string }
  | { type: 'progress'; stage: Stage; done: number; total: number; elapsedMs: number }
  | { type: 'restored'; base: ImageData; restored: ImageData; faces: number; repaired: number; ms: number }
  | { type: 'coloured'; base: ImageData; restored: ImageData; ms: number }
  | { type: 'error'; message: string };
