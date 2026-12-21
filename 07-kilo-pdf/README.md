# 07-kilo-pdf

**Trained PyTorch neural networks compiled directly into standard ISO 32000-1 PDF `/ShadingType 1` + `/FunctionType 4` PostScript calculator streams. Zero JavaScript, zero embedded raster images, zero plugins - executed per pixel natively by Apple CoreGraphics (Preview), Chrome PDFium, Poppler, and Ghostscript.**

[![Repo](https://img.shields.io/badge/repo-weird--silicon-38bdf8?style=flat-square)](../README.md)
[![3D SDF PDF](https://img.shields.io/badge/3D%20SDF%20PDF-6.98%20KB%20(37.98%20dB)-4ade80?style=flat-square)](#1-kilo_3d_sdfpdf-698-kb-neural-3d-sdf-raymarcher)
[![SIREN PDF](https://img.shields.io/badge/SIREN%20PDF-48.93%20KB%20(1024%20experts)-a78bfa?style=flat-square)](#2-kilo_siren_imagepdf-4893-kb-1024-expert-siren-portrait)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-ef4444?style=flat-square)](../LICENSE)

---

## How It Works

Standard PDFs store images as embedded raster bitmaps (JPEG/PNG) or vector paths. **KILO-PDF** stores neither. Instead, trained PyTorch weights are compiled straight into ISO 32000-1 `/ShadingType 1` functional shadings backed by `/FunctionType 4` PostScript stack calculator programs (`add`, `mul`, `sin`, `cos`, `sqrt`, `ifelse`).

When you open the file in macOS Preview, Chrome, `pdftoppm`, or Ghostscript, the PDF renderer evaluates the neural network live for every screen pixel. Zoom to `800%` or `3200%` and the pixels never turn into blocky squares: the viewer simply re-evaluates the continuous neural field on a denser coordinate grid.

Two self-contained PDFs are included in [`dist/`](dist/):

1. **[`dist/kilo_3d_sdf.pdf`](dist/kilo_3d_sdf.pdf) (`6.98 KB` / `7,144 B`)** - Neural 3D SDF raymarcher rendering an asymmetric 18-part Stanford-style sculpted bunny figurine. One shared `/FunctionType 4` stream runs two trained networks back-to-back: a 2D Depth Oracle (`2 -> 8 -> 5 -> 1`, `75` params) to warm-start every ray and a 3D Residual SIREN SDF (`||p|| - 0.45 + MLP(3 -> 10 -> 6 -> 1)`, `113` params) with 5 bidirectional sphere-tracing steps, analytic reverse-mode backprop surface normals, and three-point Blinn-Phong + Fresnel studio lighting.
2. **[`dist/kilo_siren_image.pdf`](dist/kilo_siren_image.pdf) (`48.93 KB` / `50,101 B`)** - Continuous neural portrait of the NASA astronaut (`skimage.data.astronaut`, `512x512`, Public Domain). Four `/FunctionType 4` streams encode a `32x32` grid of **1,024 adaptive YCbCr SIREN experts** (`19,208` params total) routed by a depth-8 binary `ifelse` quadtree with a shared `BT.601 YCbCr -> RGB` epilogue.

---

## Instant Verification (Mac / Linux, No GPU Required)

Open either PDF directly in macOS Preview, Chrome, Firefox, or any ISO 32000 PDF viewer and zoom in to `3200%`:

```bash
# Open directly in macOS Preview (or xdg-open on Linux / drag into Chrome)
open 07-kilo-pdf/dist/kilo_3d_sdf.pdf 07-kilo-pdf/dist/kilo_siren_image.pdf

# Render with Poppler (zero GPU, works on Mac & Linux)
pdftoppm -png -r 144 -singlefile 07-kilo-pdf/dist/kilo_3d_sdf.pdf /tmp/kilo_3d_sdf
pdftoppm -png -r 144 -singlefile 07-kilo-pdf/dist/kilo_siren_image.pdf /tmp/kilo_siren_image

# Verify 0 embedded raster images via Poppler pdfimages
pdfimages -list 07-kilo-pdf/dist/kilo_3d_sdf.pdf
pdfimages -list 07-kilo-pdf/dist/kilo_siren_image.pdf

# Run the full static ISO 32000 security, raster, operator, and stack-depth auditor (requires pypdf)
PYTHONPATH=07-kilo-pdf/src python3 07-kilo-pdf/src/audit_pdf.py \
  07-kilo-pdf/dist/kilo_3d_sdf.pdf 07-kilo-pdf/dist/kilo_siren_image.pdf
```

To retrain, recompile, and run the full 4-engine benchmark suite (`torch`, `numpy`, `pillow`, `scipy`, `scikit-image`, `pypdf`, `pypdfium2`, `swiftc`, `pdftoppm`, `pdfimages`, `gs`):

```bash
cd 07-kilo-pdf
PYTHONPATH=src python3 src/train_3d_sdf.py       # ~55s -> dist/kilo_3d_sdf.pdf
PYTHONPATH=src python3 src/train_siren_image.py  # ~3m  -> dist/kilo_siren_image.pdf
PYTHONPATH=src python3 src/verify_all.py         # 4-engine benchmark + zoom plates + metrics/results.json
```

---

## Visual Infinite-Zoom Proof

### 1. `kilo_3d_sdf.pdf` (`6.98 KB`) vs Same-Byte-Budget JPEG & PNG (`1x`, `8x`, `32x`)

![3D SDF zoom comparison](artifacts/comparison_3d_sdf_zoom.png)

### 2. `kilo_siren_image.pdf` (`48.93 KB`) vs Same-Byte-Budget JPEG & PNG (`1x`, `4x`, `16x`)

![SIREN portrait zoom comparison](artifacts/comparison_siren_zoom.png)

---

## Static ISO 32000 Audit ([`src/audit_pdf.py`](src/audit_pdf.py))

Scans both raw PDF bytes and decompressed `FlateDecode` streams, walks the object graph via `pypdf`, runs external `pdfimages -list`, and executes every `/FunctionType 4` stream through the instrumented VM [`src/ps_vm.py`](src/ps_vm.py) (enforcing ISO 32000-1 Table 42 operators, stack high-water mark `<= 100`, and no scientific notation literals rejected by CoreGraphics).

| Metric | `dist/kilo_3d_sdf.pdf` | `dist/kilo_siren_image.pdf` |
|---|---:|---:|
| File size on disk | **`7,144 B` (`6.98 KB`)** | **`50,101 B` (`48.93 KB`)** |
| Uncompressed `/FunctionType 4` bytes | `21,462 B` | `338,948 B` |
| Flate-compressed `/FunctionType 4` bytes | `2,299 B` (`9.34x`) | `48,241 B` (`7.03x`) |
| `/ShadingType 1` / `/FunctionType 4` count | `23` / `2` | `4` / `4` |
| Total Type-4 tokens (max per stream) | `5,083` (`5,035`) | `89,049` (`30,247`) |
| Peak operand stack depth (ISO limit `100`) | **`38 / 100`** | **`9 / 100`** |
| Invalid operators outside Table 42 | `0` | `0` |
| `/JavaScript`, `/JS`, `/AA`, `/OpenAction`, `/Launch` | **`0`** | **`0`** |
| `/Subtype /Image`, `/DCTDecode`, `/JPXDecode`, `/JBIG2Decode` | **`0`** | **`0`** |
| `pdfimages -list` embedded rasters | **`0`** | **`0`** |

SHA-256 checksums:
- `dist/kilo_3d_sdf.pdf`: `92bc28ed6a7d5aa0fe67b8b904b09c6fcb2c6ccd713a57ddedb6264090542612`
- `dist/kilo_siren_image.pdf`: `62486073928b2677ec138a9b7629d63bf6c5145ae2bca180e06e170ec459cb4a`

---

## 4-Engine Cross-Renderer Benchmark (Apple M5 Pro)

All CoreGraphics timings in [`src/render_coregraphics.swift`](src/render_coregraphics.swift) are cold runs: a fresh `PDFDocument` instance is instantiated on every repeat to bypass `PDFKit` internal raster caching (host load average during final verification: `2.60 / 2.92 / 3.57`).

### 1. `kilo_3d_sdf.pdf` (`6.98 KB` Neural 3D SDF Raymarcher)

| Engine | Resolution | Median (Min-Max) | PSNR vs PyTorch | SSIM vs PyTorch | PSNR vs CoreGraphics |
|---|---|---:|---:|---:|---:|
| **Apple CoreGraphics (`PDFKit`)** | `1024x1024` | **`2,505.9 ms`** (`2460.5-2517.0`) | **`37.98 dB`** | **`0.99323`** | n/a |
| **Chrome PDFium (`pypdfium2`)** | `1024x1024` | **`2,321.3 ms`** (`2309.5-2389.0`) | `35.47 dB` | n/a | `35.05 dB` |
| **Poppler (`pdftoppm -r 144`)** | `1024x1024` | **`4,845.5 ms`** (`4616.2-4845.5`) | `35.57 dB` | n/a | `35.09 dB` |
| **Ghostscript (`gs -r 72`)** | `512x512` | **`7,360.1 ms`** | `36.96 dB` | n/a | n/a |
| Apple CoreGraphics (`8x` ear crop) | `512x512` crop | `4,735.2 ms` | n/a | n/a | n/a |
| Apple CoreGraphics (`32x` ear edge crop) | `512x512` crop | `18,641.2 ms` | n/a | n/a | n/a |

`Type4VM` parity vs PyTorch float32 on a `16x16` probe grid: `MAE = 0.0117 / 255`, `max_diff = 1 / 255`. Full `1024x1024` CoreGraphics vs PyTorch: `MAE = 0.358 / 255`.

#### 3D Geometry Non-Triviality vs Analytical Ellipsoid Baselines

The target figurine in [`src/sdf_scene.py`](src/sdf_scene.py) has 18 asymmetric sculpted parts (head, muzzle, cheeks, two asymmetric ears with carved inner concavity, neck crease, arched back, front paws, tail, flat base). Adam-optimized smooth-union ellipsoid baselines fit on the same `20,000` points:

| Model | Params | Volumetric IoU | Near-Surface MAE | Overall SDF MAE |
|---|---:|---:|---:|---:|
| 1 analytical ellipsoid | `6` | `0.5103` | `0.08100` | `0.06796` |
| 2 analytical ellipsoids (`smin`) | `13` | `0.7235` | `0.03798` | `0.03364` |
| 4 analytical ellipsoids (`smin`) | `25` | `0.7652` | `0.03132` | `0.02730` |
| **KILO-PDF Residual SIREN (`3->10->6->1`, quantized)** | **`113`** | **`0.9088`** | **`0.00847`** | **`0.02662`** |

Surface normal mean error is `21.11 deg` (`cos = 0.9329`), with only `6` false hits across `100,000` empty-space rays (`0.006%`).

#### Same-Byte-Budget Controls (`~7 KB`)

| Format | Size | Native Resolution | PSNR (`1x`) | SSIM (`1x`) | `32x` Edge Sharpness (top-5% Sobel) |
|---|---:|---:|---:|---:|---:|
| **KILO-PDF (CoreGraphics)** | **`7,144 B` (`6.98 KB`)** | **Continuous math** | **`37.98 dB`** (vs PyTorch) | **`0.99323`** | **`6.47`** (crisp curve) |
| JPEG control (`q=10`) | `6,823 B` (`6.66 KB`) | `800x800` | `31.83 dB` | `0.94904` | `3.77` (`8x8` DCT blocking) |
| PNG control (lossless) | `7,131 B` (`6.96 KB`) | `82x82` | `29.88 dB` | `0.95233` | `1.09` (`6` giant blocks) |

---

### 2. `kilo_siren_image.pdf` (`48.93 KB` 1,024-Expert SIREN Portrait)

| Engine | Resolution | Median (Min-Max) | PSNR vs PyTorch | SSIM vs PyTorch | PSNR vs CoreGraphics |
|---|---|---:|---:|---:|---:|
| **Apple CoreGraphics (`PDFKit`)** | `1024x1024` | **`333.3 ms`** (`332.0-335.0`) | **`52.59 dB`** | **`0.99709`** | n/a |
| **Apple CoreGraphics (`PDFKit`)** | `512x512` | **`89.7 ms`** (`89.6-89.8`) | `36.49 dB` | n/a | n/a |
| **Chrome PDFium (`pypdfium2`)** | `1024x1024` | **`369.2 ms`** (`365.7-369.8`) | `38.13 dB` | n/a | `38.04 dB` |
| **Poppler (`pdftoppm -r 144`)** | `1024x1024` | **`1,803.7 ms`** (`1794.1-1803.7`) | `38.20 dB` | n/a | `38.09 dB` |
| **Ghostscript (`gs -r 144`)** | `1024x1024` | **`6,561.1 ms`** | **`48.88 dB`** | n/a | **`49.16 dB`** |
| Apple CoreGraphics (`4x` face crop) | `512x512` crop | `593.4 ms` | n/a | n/a | n/a |
| Apple CoreGraphics (`16x` eye crop) | `512x512` crop | `4,794.9 ms` | n/a | n/a | n/a |

Reconstruction quality vs original `skimage.data.astronaut` (`512x512`):
- **Apple CoreGraphics (`512x512`)**: **`25.35 dB` PSNR**, **`0.78125` SSIM**, `MAE = 8.048 / 255`.
- **PyTorch float32 reference (`512x512`)**: `25.72 dB` PSNR, `0.78787` SSIM, `MAE = 7.779 / 255`.
- **`Type4VM` 256-point cross-quadrant parity**: `max_err = 0.51 / 255`.

#### Same-Byte-Budget Controls (`~49 KB`)

| Format | Size | Native Resolution | PSNR (`1x`, `512px`) | SSIM (`1x`, `512px`) | Zoom Behavior (`400%` / `1600%`) |
|---|---:|---:|---:|---:|---|
| **KILO-PDF (CoreGraphics)** | **`50,101 B` (`48.93 KB`)** | **Continuous (`1,024` SIRENs)** | `25.35 dB` | `0.78125` | No pixel grid, smooth sinusoidal shading; faint `16x16` tile seams visible |
| JPEG control (`q=83`) | `50,081 B` (`48.91 KB`) | `512x512` | **`35.15 dB`** | **`0.94968`** | Sharper at `1x`, hard pixel grid at `1600%` |
| PNG control (lossless) | `49,666 B` (`48.50 KB`) | `163x163` | `27.14 dB` | `0.88349` | Coarse pixel mosaic by `400%`; eye is a grid of squares at `1600%` |

---

## Key Engineering Findings

1. **Full-domain shading evaluation in Apple CoreGraphics:** CoreGraphics evaluates `/ShadingType 1` across the entire `/Domain` rectangle before applying clip paths (`re W n`). Splitting the bunny's bounding region into 22 tight horizontal `/ShadingType 1` strips sharing **one** `/FunctionType 4` object culled `68.1%` of empty background space, cutting CoreGraphics time from `~24.5 s` to `2.51 s` with zero seams at any zoom level.
2. **In-stream 2D Depth Oracle:** Plain 5-step sphere tracing from an outer bounding sphere missed the occluded far-ear root behind the forehead. Placing a tiny `75`-parameter 2D Depth Oracle (`2 -> 8 -> 5 -> 1`) at the start of the same Type-4 stream warm-starts each ray at median distance `0.030` from the surface (`0.01%` overshoot), converging cleanly in 5 bidirectional steps.
3. **No scientific notation in CoreGraphics:** Under `CG_PDF_VERBOSE=1`, CoreGraphics rejects `1e-6` as a Type-4 syntax error (per ISO 32000-1 §7.3.3). Both compilers and `ps_vm.py` strictly forbid exponent literals and emit plain decimals like `.000001`.
4. **Quadtree `ifelse` + shared `YCbCr -> RGB` epilogue:** Packing 64 separate PDF tile objects wasted `~22 KB` on object overhead and hurt `FlateDecode` (`4.09x`). Four quadrants with a balanced `16x16` binary `ifelse` tree and a single `BT.601` epilogue raised Flate compression to `7.03x`, fitting `1,024` SIREN experts into `48.93 KB` and rendering `1024x1024` in `0.33 s`.

---

## Honest Limits

- **JPEG still wins `1x` photographic PSNR by ~10 dB:** At `~49 KB` for a `512x512` photo, binary entropy-coded JPEG (`q=83`) scores `35.15 dB` vs `25.35 dB` for `kilo_siren_image.pdf`, which has to store weights as ASCII PostScript stack instructions. KILO-PDF demonstrates PDF's built-in numeric VM and continuous 3D/implicit fields, not a replacement for JPEG on ordinary photos.
- **Faint `16x16` expert seams at extreme zoom:** Overlap training and `L_seam` remove seams at `100%` (and `0.5 pt` bleed hides quadrant joins), but faint boundaries between adjacent `32x32` SIREN experts remain visible at `400%` and `1600%`, and fine eye detail (`Hy = 7`) is softened.
- **Extreme-zoom render latency in CoreGraphics & Ghostscript:** Because CoreGraphics rasterizes the full `/Domain` of every touched shading at screen zoom, `32x` zoom on `kilo_3d_sdf.pdf` takes `18.6 s` and `16x` zoom on `kilo_siren_image.pdf` takes `4.8 s`. Ghostscript takes `7.36 s` for `kilo_3d_sdf.pdf` at `512x512` and `6.56 s` for `kilo_siren_image.pdf` at `1024x1024`.
- **CPU load sensitivity:** Under heavy background CPU load (`load average > 12-28`), `kilo_3d_sdf.pdf` CoreGraphics wall time rises from `2.5 s` to `3.5-4.0 s`; at normal load (`2.6-3.5`), it stays in `2.46-2.52 s`.

---

## Files

- [`dist/kilo_3d_sdf.pdf`](dist/kilo_3d_sdf.pdf) - `6.98 KB` neural 3D SDF raymarcher PDF
- [`dist/kilo_siren_image.pdf`](dist/kilo_siren_image.pdf) - `48.93 KB` 1,024-expert SIREN NASA astronaut portrait PDF
- [`artifacts/comparison_3d_sdf_zoom.png`](artifacts/comparison_3d_sdf_zoom.png) & [`artifacts/comparison_siren_zoom.png`](artifacts/comparison_siren_zoom.png) - `1x`..`32x` zoom comparison plates vs same-byte-budget JPEG and PNG
- [`metrics/`](metrics/) - verified benchmark metrics (`results.json`), training metadata (`sdf_train_meta.json`, `siren_train_meta.json`), and quantized SDF weights (`sdf_weights.npz`)
- [`src/`](src/) - ISO 32000 Type-4 VM (`ps_vm.py`), minimal PDF 1.4 writer (`pdf_builder.py`), static auditor (`audit_pdf.py`), native CoreGraphics Swift renderer (`render_coregraphics.swift`), 3D SDF & SIREN trainers/compilers, and end-to-end verifier (`verify_all.py`)

## License

License: **MITNC-1.0** (MIT + NO CLAUDE License). See the repository root [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE). The reference target portrait used during training (`skimage.data.astronaut`) is NASA Public Domain (CC0).
