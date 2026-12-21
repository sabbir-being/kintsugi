/** A tensor going into or out of a model. */
export interface Tensor {
  data: Float32Array;
  dims: number[];
}

export type ModelName = 'yunet' | 'gfpgan' | 'realesrgan' | 'ddcolor' | 'scratch' | 'migan';

/** Runs a model by name. The browser and the Node test both provide one. */
export interface Runner {
  run(model: ModelName, feeds: Record<string, Tensor>): Promise<Record<string, Tensor>>;
}
