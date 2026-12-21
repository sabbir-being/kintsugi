<p align="center"><img src="public/icon.svg" width="88" alt="Kintsugi logo"></p>

<h1 align="center">Kintsugi</h1>

<p align="center"><b>Restore old photos for free. Runs in your browser. Your photos never leave your device.</b></p>

<p align="center">
  <img src="docs/demo-repair.gif" height="300" alt="A badly flaked old group photo, before and after Kintsugi repairs the flaking and restores the faces">
  <img src="docs/demo-colour.gif" height="300" alt="A creased black and white portrait, before and after Kintsugi adds colour">
</p>
<p align="center"><sub>Left: crack repair and faces. Right: colour. Photos are public domain, from Wikimedia Commons.</sub></p>

Kintsugi repairs cracks and scratches, sharpens faded faces, enlarges small prints and adds colour to black and white photos. The AI runs on your own device, inside the browser, so there's no upload, no account, no watermark and no weekly charge.

It's named after the Japanese craft of mending broken pottery with gold, so the repair becomes part of the piece.

> Status: first version (0.1). It works end to end and has been timed on a processor and on a laptop graphics chip, but not yet on phones.

## What it does

1. **Open a photo:** drag it in, choose a file, paste it, or take a picture of a printed photo with your phone camera.
2. **Repair cracks:** finds cracks, scratches, creases and flaking and fills them in before anything else. It works best on light marks. Dark specks, dark scratches and torn-off corners are left as they are. You can turn it off.
3. **Restore:** finds every face and rebuilds it with GFPGAN, then (optionally) enlarges the whole photo 2× or 4× with Real-ESRGAN.
4. **Compare:** drag the gold seam across the photo to see before and after. A face strength slider blends the AI face with the original, so a grandparent's face doesn't drift into someone else's.
5. **Add colour:** one button colourises black and white photos with DDColor. Only the colour comes from the AI. Every bit of detail comes from your photo. The colour is a guess: clothes and walls can come out in colours they never were, most often red or purple. Colour needs a computer: the colour model needs more memory than phones give one page.
6. **Save:** download as JPG or PNG at full size. The file name ends in `-ai-restored`, and your original is never changed.

## Run it on your computer

You need [Node.js](https://nodejs.org) 20 or newer and Python 3. On Windows, run the model step from Git Bash. It finds `python3`, `python` or `py`, whichever you have.

```bash
npm install
npm run models   # downloads about 2.2 GB once and builds the model files in public/models
npm run dev      # then open http://localhost:5173
```

The crack repair models are converted with PyTorch, which `npm run models` installs (the CPU version, about 200 MB) if it's missing. If PyTorch can't be installed, crack repair is skipped and the rest of the app still works.

To try the production build: `npm run build && npm run preview`, then open http://localhost:4173.

Use Chrome or Edge for the fastest results. They can use your graphics chip through WebGPU. Other browsers use the processor, which works but is slower.

## Speed

On a laptop graphics chip (Intel Iris Xe) in the browser, after the models have downloaded:

| Step | Time |
| --- | --- |
| Find cracks | 3 to 11 seconds, depending on the photo's size (it looks at up to 1024 px) |
| Fill cracks | 0.5 to 0.7 seconds for each 512 × 512 part that has damage |
| Fix one face | 2 to 2.5 seconds |
| Enlarge 2× or 4× | about 19 seconds per megapixel of the original photo |

For example, a cracked 655 × 793 portrait took 22 seconds in all (cracks, one face, enlarged 2×), and a heavily damaged 1920 × 1338 group photo took 41 seconds (cracks in 15 parts, nine faces, not enlarged).

On a processor only, through WebAssembly (the slowest path the app has), measured with `npm run bench` on a 4-core cloud computer:

| Step | 4 threads | 1 thread (like an older phone) |
| --- | --- | --- |
| Fix one face | about 4 seconds | about 15 seconds |
| Add colour | 6 to 10 seconds | about 22 seconds |
| Enlarge 2× or 4× | 27 to 39 seconds per megapixel of the original photo | not measured |

On a desktop processor, finding cracks in a photo 1024 px or larger took 7 to 11 seconds, and filling took about half a second per part.

The first time each model is used, the browser downloads it once and keeps it:

| Model | Download |
| --- | --- |
| Scratch finder | 75 MB |
| Gap filler | 14 MB |
| Face finder | 0.2 MB |
| Face restorer | 170 MB |
| Enlarger | 5 MB |
| Colouriser | 491 MB |

The app asks before any big download.

## How it works

```
photo ─► scratch finder marks cracks and tears ─► MI-GAN fills them, 512×512 at a time
      ─► YuNet finds faces ─► each face is lined up to a 512×512 crop ─► GFPGAN rebuilds it
      └► Real-ESRGAN enlarges the photo in tiles ─────────────────────────► face pasted back with a soft edge
                                                                            └► DDColor adds colour (optional)
```

- **Interface:** React, TypeScript and Vite (`src/App.tsx`, `src/components`).
- **AI:** [ONNX Runtime Web](https://onnxruntime.ai) runs the models in a background worker (`src/worker`), on WebGPU when the browser has it and on the processor otherwise. The page never freezes.
- **Pipeline:** `src/lib/pipeline.ts`. It's plain TypeScript with no browser APIs, so the same code runs in the browser and in `scripts/bench.ts`.
- **Models:** `scripts/fetch-models.sh` downloads them and checks their checksums. `tools/convert_models.py` stores the big models' weights at half size (they still run at full precision) and rebuilds Real-ESRGAN's model as ONNX without needing PyTorch.
- **Offline:** models are kept in the browser's cache after the first download, and the app can be installed from the browser.

## Test it on your own photos

```bash
npm run bench -- path/to/photo.jpg --scale 2 --colour --out bench-out
```

This runs the same pipeline on your processor and writes the base, restored and coloured versions to `bench-out`.

## Models and licences

The app's own code is MIT licensed. Code copied from other projects, and the libraries and fonts bundled into the app, are listed with their licences in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The models are downloaded separately and keep their own licences:

| Job | Model | Licence |
| --- | --- | --- |
| Find cracks and scratches | [Bringing Old Photos Back to Life, scratch detection](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life) | MIT |
| Fill cracks and tears | [MI-GAN 512](https://github.com/Picsart-AI-Research/MI-GAN) | MIT (code and weights) |
| Find faces | [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| Restore faces | [GFPGAN v1.4](https://github.com/TencentARC/GFPGAN) | Apache 2.0, with parts under NVIDIA StyleGAN2 and DFDNet licences that don't allow commercial use |
| Enlarge | [Real-ESRGAN general x4v3](https://github.com/xinntao/Real-ESRGAN) | BSD 3-Clause |
| Colourise | [DDColor](https://github.com/piddnad/DDColor) | Apache 2.0 |

GFPGAN, DDColor and YuNet are downloaded as ONNX files from the [FaceFusion assets](https://github.com/facefusion/facefusion-assets) releases. Real-ESRGAN comes from its own release. The scratch finder is read straight out of Microsoft's checkpoint release, without downloading the rest of it. MI-GAN's weights come from the [IOPaint model mirror](https://github.com/Sanster/models/releases/tag/migan), and `tools/export_damage_models.py` rebuilds both networks from their published source code to export them.

## Deploying

The app is a static site, but its model files (about 750 MB) and the 29 MB runtime file are too big for most static hosts (Cloudflare Pages, for example, allows 25 MB a file). So they live in a separate file host, such as Cloudflare R2, and the site itself stays under 1 MB.

1. **Make an R2 bucket** with public access, through a custom domain such as `models.example.com` (the `r2.dev` address is rate-limited and meant for testing).
2. **Allow the app to read it:** paste [`docs/r2-cors.json`](docs/r2-cors.json) into the bucket's CORS policy, with your own site's address in `AllowedOrigins`.
3. **Upload the files** with [rclone](https://rclone.org) set up for R2 (Wrangler can't upload files over 315 MB):
   ```bash
   bash scripts/upload-r2.sh r2:your-bucket/v1
   ```
4. **Build** with the bucket's address and the same folder, then put `dist` on any static host:
   ```bash
   VITE_ASSET_BASE=https://models.example.com/v1/ npm run build
   ```
   The build leaves the model and runtime files out of `dist`. Without `VITE_ASSET_BASE`, the site serves them itself, as in `npm run dev`.
5. **Send two headers** with every page, so the AI can use several threads: `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` (already in `public/_headers`, which Cloudflare reads).
6. **On Cloudflare Workers** (`wrangler.jsonc`, change its `name` and `routes` to your own): `npx wrangler deploy` after the build. Or let GitHub do it on every push to `main` with [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml): add the secret `CLOUDFLARE_API_TOKEN` and the variables `CLOUDFLARE_ACCOUNT_ID`, `ASSET_BASE` (the address from step 4) and `SITE_URL` to the repo. After deploying, it runs [`scripts/check-live.sh`](scripts/check-live.sh) to check the page, its headers and the model host.

The browser downloads each file once and keeps it, so the app works offline afterwards. Files are uploaded with a one-year cache time: when a model changes, upload under a new folder (`v2`) and point `VITE_ASSET_BASE` at it.

## Planned

- Speed test on a laptop without a graphics card, a mid-range Android phone and an iPhone
- Restoring a whole folder at once
- Smaller, compressed models for phones on mobile data
- Crack repair that also finds dark specks and dark scratches, and fills torn-off corners

## A note on faces

Face models guess missing detail, so a restored face is a close guess, not a record. Use the strength slider and the before and after view, and keep the original.
