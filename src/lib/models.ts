import type { ModelName } from './runner';

export interface ModelInfo {
  file: string; // path under the site root
  bytes: number; // download size (from npm run models), for the warning before downloading and the progress bar
  label: string;
  licence: string;
  source: string;
}

/** Model files. Run `npm run models` to create them in public/models. */
export const MODELS: Record<ModelName, ModelInfo> = {
  yunet: {
    file: 'models/yunet-2023mar.onnx',
    bytes: 232_475,
    label: 'Face finder (YuNet)',
    licence: 'MIT',
    source: 'https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet',
  },
  gfpgan: {
    file: 'models/gfpgan-1.4.onnx',
    bytes: 170_299_535,
    label: 'Face restorer (GFPGAN v1.4)',
    licence: 'Apache 2.0, with parts under NVIDIA and DFDNet licences (non-commercial)',
    source: 'https://github.com/TencentARC/GFPGAN',
  },
  realesrgan: {
    file: 'models/realesrgan-general-x4v3.onnx',
    bytes: 4_860_365,
    label: 'Enlarger (Real-ESRGAN general x4v3)',
    licence: 'BSD 3-Clause',
    source: 'https://github.com/xinntao/Real-ESRGAN',
  },
  ddcolor: {
    file: 'models/ddcolor.onnx',
    bytes: 490_987_166,
    label: 'Colouriser (DDColor)',
    licence: 'Apache 2.0',
    source: 'https://github.com/piddnad/DDColor',
  },
  scratch: {
    file: 'models/scratch-detect.onnx',
    bytes: 75_356_778,
    label: 'Scratch finder (Bringing Old Photos Back to Life)',
    licence: 'MIT',
    source: 'https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life',
  },
  migan: {
    file: 'models/migan-512.onnx',
    bytes: 14_123_793,
    label: 'Gap filler (MI-GAN)',
    licence: 'MIT',
    source: 'https://github.com/Picsart-AI-Research/MI-GAN',
  },
};
