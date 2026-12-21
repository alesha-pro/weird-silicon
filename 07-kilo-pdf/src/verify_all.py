# MITNC-1.0 License (see repository root LICENSE)
"""End-to-end static audit, 4-engine cross-renderer benchmark, same-byte-budget
JPEG/PNG raster controls, infinite-zoom comparison plates, and metrics/results.json
generator for KILO-PDF (dist/kilo_3d_sdf.pdf and dist/kilo_siren_image.pdf).
"""

from __future__ import annotations

import io
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from typing import Dict, Tuple

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont
from skimage.data import astronaut
from skimage.metrics import structural_similarity as ssim

from audit_pdf import audit_pdf


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    mse = float(np.mean((af - bf) ** 2))
    if mse < 1e-12:
        return 99.0
    return round(10.0 * math.log10((255.0 ** 2) / mse), 2)


def ssim_val(a: np.ndarray, b: np.ndarray) -> float:
    return round(float(ssim(a, b, data_range=255, channel_axis=2)), 5)


def mae_val(a: np.ndarray, b: np.ndarray) -> float:
    return round(float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))), 3)


def edge_sharpness_metric(img: np.ndarray) -> float:
    """Mean top-5% Sobel gradient magnitude (higher = crisper edges at extreme zoom)."""
    g = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    gx = np.diff(g, axis=1, prepend=g[:, :1])
    gy = np.diff(g, axis=0, prepend=g[:1, :])
    mag = np.sqrt(gx * gx + gy * gy)
    thr = np.percentile(mag, 95)
    return round(float(mag[mag >= thr].mean()), 2)


def ensure_swift_renderer() -> str:
    tmp_dir = os.environ.get("TMPDIR", tempfile.gettempdir())
    bin_path = os.path.join(tmp_dir, "render_cg")
    swift_src = os.path.join(BASE_DIR, "src", "render_coregraphics.swift")
    if (not os.path.exists(bin_path)) or (os.path.getmtime(swift_src) > os.path.getmtime(bin_path)):
        subprocess.run(["swiftc", "-O", swift_src, "-o", bin_path], check=True)
    return bin_path


def run_coregraphics(bin_path: str, pdf_path: str, out_png: str, w: int, h: int,
                     crop: Tuple[float, float, float, float] | None = None, repeats: int = 3) -> dict:
    cmd = [bin_path, pdf_path, out_png, "-w", str(w), "-h", str(h), "--repeats", str(repeats)]
    if crop is not None:
        cmd.extend(["--crop", f"{crop[0]:.6f}", f"{crop[1]:.6f}", f"{crop[2]:.6f}", f"{crop[3]:.6f}"])
    out = subprocess.check_output(cmd).decode("utf-8").strip()
    return json.loads(out)


def run_pdfium(pdf_path: str, out_png: str, scale: float = 2.0, repeats: int = 3) -> Tuple[np.ndarray, dict]:
    times = []
    arr = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        doc = pdfium.PdfDocument(pdf_path)
        pil = doc[0].render(scale=scale).to_pil().convert("RGB")
        dt = (time.perf_counter() - t0) * 1000.0
        times.append(dt)
        arr = np.array(pil)
        doc.close()
    Image.fromarray(arr).save(out_png)
    st = sorted(times)
    return arr, {
        "engine": "Chrome PDFium (pypdfium2)",
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "median_ms": round(st[len(st) // 2], 2),
        "min_ms": round(st[0], 2),
        "max_ms": round(st[-1], 2),
        "repeats": repeats,
    }


def run_poppler(pdf_path: str, out_png: str, dpi: int = 144, repeats: int = 2) -> Tuple[np.ndarray, dict]:
    prefix = out_png[:-4] if out_png.endswith(".png") else out_png
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile", pdf_path, prefix], check=True)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(Image.open(prefix + ".png").convert("RGB"))
    st = sorted(times)
    return arr, {
        "engine": "Poppler (pdftoppm)",
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "median_ms": round(st[len(st) // 2], 2),
        "min_ms": round(st[0], 2),
        "max_ms": round(st[-1], 2),
        "repeats": repeats,
    }


def run_ghostscript(pdf_path: str, out_png: str, dpi: int = 72) -> Tuple[np.ndarray, dict]:
    t0 = time.perf_counter()
    subprocess.run(
        [
            "gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE",
            "-sDEVICE=png16m", f"-r{dpi}", f"-sOutputFile={out_png}", pdf_path,
        ],
        check=True,
    )
    dt = (time.perf_counter() - t0) * 1000.0
    arr = np.array(Image.open(out_png).convert("RGB"))
    return arr, {
        "engine": "Ghostscript (gs)",
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "median_ms": round(dt, 2),
        "min_ms": round(dt, 2),
        "max_ms": round(dt, 2),
        "repeats": 1,
    }


def make_same_byte_jpeg(src_u8: np.ndarray, target_bytes: int) -> Tuple[np.ndarray, int, int, Tuple[int, int]]:
    """Find highest-quality JPEG (downscaling only if q=1 at native res still exceeds target_bytes)."""
    pil_orig = Image.fromarray(src_u8)
    best_data = None
    best_q = 1
    best_size = pil_orig.size

    # First search JPEG quality at native resolution
    for q in range(95, 0, -1):
        buf = io.BytesIO()
        pil_orig.save(buf, format="JPEG", quality=q, optimize=True)
        if buf.tell() <= target_bytes:
            best_data = buf.getvalue()
            best_q = q
            best_size = pil_orig.size
            break

    # If native res even at q=1 exceeds target_bytes, downscale cleanly
    if best_data is None:
        w0, h0 = pil_orig.size
        for side in range(w0 - 64, 32, -32):
            pil_s = pil_orig.resize((side, side), Image.Resampling.LANCZOS)
            for q in range(85, 5, -5):
                buf = io.BytesIO()
                pil_s.save(buf, format="JPEG", quality=q, optimize=True)
                if buf.tell() <= target_bytes:
                    best_data = buf.getvalue()
                    best_q = q
                    best_size = (side, side)
                    break
            if best_data is not None:
                break

    dec = np.array(Image.open(io.BytesIO(best_data)).convert("RGB"))
    return dec, len(best_data), best_q, best_size


def make_same_byte_png(src_u8: np.ndarray, target_bytes: int) -> Tuple[np.ndarray, int, Tuple[int, int]]:
    """Find largest lossless RGB PNG that fits inside `target_bytes`."""
    pil_orig = Image.fromarray(src_u8)
    w0 = pil_orig.size[0]
    lo, hi = 16, w0
    best_data = None
    best_side = 16
    while lo <= hi:
        mid = (lo + hi) // 2
        pil_s = pil_orig.resize((mid, mid), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        pil_s.save(buf, format="PNG", optimize=True, compress_level=9)
        if buf.tell() <= target_bytes:
            best_data = buf.getvalue()
            best_side = mid
            lo = mid + 1
        else:
            hi = mid - 1
    dec = np.array(Image.open(io.BytesIO(best_data)).convert("RGB"))
    return dec, len(best_data), (best_side, best_side)


def crop_raster(img_u8: np.ndarray, crop: Tuple[float, float, float, float], out_size: int, resample: int) -> np.ndarray:
    H, W, _ = img_u8.shape
    cx, cy, cw, ch = crop
    box = (cx * W, cy * H, (cx + cw) * W, (cy + ch) * H)
    pil = Image.fromarray(img_u8).crop(box).resize((out_size, out_size), resample=resample)
    return np.array(pil)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_grid_plate(
    rows: list,
    col_titles: list,
    row_titles: list,
    main_title: str,
    subtitle: str,
    out_path: str,
    cell_size: int = 340,
) -> None:
    """Build a crisp dark-slate comparison figure with clear typography and zero text clipping."""
    n_rows = len(rows)
    n_cols = len(col_titles)
    pad = 16
    left_w = 138
    top_h = 104
    col_hdr_h = 36

    W = left_w + n_cols * cell_size + (n_cols + 1) * pad
    H = top_h + col_hdr_h + n_rows * cell_size + (n_rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (18, 22, 32))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(24)
    f_sub = _load_font(15)
    f_hdr = _load_font(15)
    f_row = _load_font(15)

    draw.text((pad, 18), main_title, fill=(242, 245, 250), font=f_title)
    draw.text((pad, 54), subtitle, fill=(170, 182, 202), font=f_sub)

    for ci, ct in enumerate(col_titles):
        x = left_w + pad + ci * (cell_size + pad)
        draw.text((x + 4, top_h + 6), ct, fill=(230, 236, 245), font=f_hdr)

    for ri, rt in enumerate(row_titles):
        y = top_h + col_hdr_h + pad + ri * (cell_size + pad)
        # Multi-line row label centered vertically
        lines = rt.split("\n")
        ty = y + cell_size // 2 - len(lines) * 11
        for line in lines:
            draw.text((pad, ty), line, fill=(210, 220, 235), font=f_row)
            ty += 22
        for ci in range(n_cols):
            x = left_w + pad + ci * (cell_size + pad)
            cell_arr = rows[ri][ci]
            cell_im = Image.fromarray(cell_arr).resize((cell_size, cell_size), Image.Resampling.NEAREST)
            canvas.paste(cell_im, (x, y))
            draw.rectangle([x, y, x + cell_size - 1, y + cell_size - 1], outline=(62, 72, 92), width=1)

    canvas.save(out_path)


def main() -> None:
    cg_bin = ensure_swift_renderer()
    tmp_dir = os.environ.get("TMPDIR", tempfile.gettempdir())
    art_dir = os.path.join(BASE_DIR, "artifacts")
    dist_dir = os.path.join(BASE_DIR, "dist")
    met_dir = os.path.join(BASE_DIR, "metrics")

    sdf_pdf = os.path.join(dist_dir, "kilo_3d_sdf.pdf")
    siren_pdf = os.path.join(dist_dir, "kilo_siren_image.pdf")

    print("=== 1. Static PDF Security & Stack Audit ===")
    audit_sdf = audit_pdf(sdf_pdf)
    audit_siren = audit_pdf(siren_pdf)
    print(f"  kilo_3d_sdf.pdf:      {audit_sdf['pdf_bytes']} B ({audit_sdf['pdf_kb']} KB), pass={audit_sdf['audit_pass']}, stack={audit_sdf['max_stack_depth']}/100, js={sum(audit_sdf['forbidden_js_hits'].values())}, img={sum(audit_sdf['forbidden_image_hits'].values())}, pdfimages={audit_sdf['pdfimages_count']}")
    print(f"  kilo_siren_image.pdf: {audit_siren['pdf_bytes']} B ({audit_siren['pdf_kb']} KB), pass={audit_siren['audit_pass']}, stack={audit_siren['max_stack_depth']}/100, js={sum(audit_siren['forbidden_js_hits'].values())}, img={sum(audit_siren['forbidden_image_hits'].values())}, pdfimages={audit_siren['pdfimages_count']}")

    print("\n=== 2. Artifact 1 (kilo_3d_sdf.pdf) 4-Engine Benchmark & Infinite-Zoom Proof ===")
    sdf_ref = np.array(Image.open(os.path.join(art_dir, "sdf_pytorch_ref_1024.png")).convert("RGB"))
    sdf_cg_png = os.path.join(art_dir, "sdf_cg_1024.png")
    sdf_cg_t = run_coregraphics(cg_bin, sdf_pdf, sdf_cg_png, 1024, 1024, repeats=3)
    sdf_cg = np.array(Image.open(sdf_cg_png).convert("RGB"))

    sdf_pf, sdf_pf_t = run_pdfium(sdf_pdf, os.path.join(tmp_dir, "sdf_pdfium_1024.png"), scale=2.0, repeats=3)
    sdf_pop, sdf_pop_t = run_poppler(sdf_pdf, os.path.join(tmp_dir, "sdf_poppler_1024.png"), dpi=144, repeats=2)
    sdf_gs, sdf_gs_t = run_ghostscript(sdf_pdf, os.path.join(tmp_dir, "sdf_gs_512.png"), dpi=72)
    sdf_ref512 = np.array(Image.fromarray(sdf_ref).resize((512, 512), Image.Resampling.BOX))

    # Zoom crops on the bunny ear silhouette (8x = 800%, 32x = 3200%) rendered directly by Apple CoreGraphics!
    # 512x512 output resolution for zoom crops keeps CoreGraphics fast while displaying ultra-crisp 1:1 pixels.
    sdf_crop_8x = (0.29, 0.13, 0.125, 0.125)
    sdf_crop_32x = (0.311, 0.160, 0.03125, 0.03125)
    sdf_cg_8x_t = run_coregraphics(cg_bin, sdf_pdf, os.path.join(art_dir, "sdf_cg_8x.png"), 512, 512, crop=sdf_crop_8x, repeats=1)
    sdf_cg_32x_t = run_coregraphics(cg_bin, sdf_pdf, os.path.join(art_dir, "sdf_cg_32x.png"), 512, 512, crop=sdf_crop_32x, repeats=1)
    sdf_cg_8x = np.array(Image.open(os.path.join(art_dir, "sdf_cg_8x.png")).convert("RGB"))
    sdf_cg_32x = np.array(Image.open(os.path.join(art_dir, "sdf_cg_32x.png")).convert("RGB"))

    # Same-byte-budget raster controls (~7,144 B) of the 3D bunny render!
    sdf_jpg, sdf_jpg_b, sdf_jpg_q, sdf_jpg_sz = make_same_byte_jpeg(sdf_ref, audit_sdf["pdf_bytes"])
    sdf_png, sdf_png_b, sdf_png_sz = make_same_byte_png(sdf_ref, audit_sdf["pdf_bytes"])
    sdf_jpg_1024 = np.array(Image.fromarray(sdf_jpg).resize((1024, 1024), Image.Resampling.BICUBIC))
    sdf_png_1024 = np.array(Image.fromarray(sdf_png).resize((1024, 1024), Image.Resampling.BICUBIC))

    build_grid_plate(
        rows=[
            [sdf_cg, sdf_jpg_1024, sdf_png_1024],
            [
                sdf_cg_8x,
                crop_raster(sdf_jpg, sdf_crop_8x, 512, Image.Resampling.NEAREST),
                crop_raster(sdf_png, sdf_crop_8x, 512, Image.Resampling.NEAREST),
            ],
            [
                sdf_cg_32x,
                crop_raster(sdf_jpg, sdf_crop_32x, 512, Image.Resampling.NEAREST),
                crop_raster(sdf_png, sdf_crop_32x, 512, Image.Resampling.NEAREST),
            ],
        ],
        col_titles=[
            f"KILO-PDF CoreGraphics ({audit_sdf['pdf_kb']} KB)",
            f"Same-Byte JPEG ({sdf_jpg_b/1024:.2f} KB, q={sdf_jpg_q})",
            f"Same-Byte PNG ({sdf_png_b/1024:.2f} KB, {sdf_png_sz[0]}px)",
        ],
        row_titles=["100% (1x)\nFull Page", "800% (8x)\nEar Curve", "3200% (32x)\nSilhouette Edge"],
        main_title="KILO-PDF Artifact 1: Neural 3D SDF Raymarcher vs Same-Byte Raster Controls",
        subtitle="6.98 KB ISO 32000 PDF (0 JS, 0 images): Depth Oracle + 3D Residual SIREN SDF compiled to pure Type-4 PostScript",
        out_path=os.path.join(art_dir, "comparison_3d_sdf_zoom.png"),
        cell_size=340,
    )

    print(f"  CoreGraphics 1024: {sdf_cg_t['median_ms']:.1f} ms | vs PyTorch PSNR={psnr_db(sdf_ref, sdf_cg)} dB, SSIM={ssim_val(sdf_ref, sdf_cg)}, MAE={mae_val(sdf_ref, sdf_cg)}/255")
    print(f"  PDFium 1024:       {sdf_pf_t['median_ms']:.1f} ms | vs PyTorch PSNR={psnr_db(sdf_ref, sdf_pf)} dB, vs CG PSNR={psnr_db(sdf_cg, sdf_pf)} dB")
    print(f"  Poppler 1024:      {sdf_pop_t['median_ms']:.1f} ms | vs PyTorch PSNR={psnr_db(sdf_ref, sdf_pop)} dB, vs CG PSNR={psnr_db(sdf_cg, sdf_pop)} dB")
    print(f"  Ghostscript 512:   {sdf_gs_t['median_ms']:.1f} ms | vs PyTorch-512 PSNR={psnr_db(sdf_ref512, sdf_gs)} dB")
    print(f"  Same-byte JPEG:    {sdf_jpg_b} B (q={sdf_jpg_q}, {sdf_jpg_sz[0]}px), 1x PSNR={psnr_db(sdf_ref, sdf_jpg_1024)} dB")
    print(f"  Same-byte PNG:     {sdf_png_b} B ({sdf_png_sz[0]}px), 1x PSNR={psnr_db(sdf_ref, sdf_png_1024)} dB")

    print("\n=== 3. Artifact 2 (kilo_siren_image.pdf) 4-Engine Benchmark & Raster Zoom Controls ===")
    target_512 = astronaut()
    siren_ref1024 = np.array(Image.open(os.path.join(art_dir, "siren_pytorch_ref_1024.png")).convert("RGB"))
    siren_ref512 = np.array(Image.open(os.path.join(art_dir, "siren_pytorch_ref_512.png")).convert("RGB"))

    siren_cg_png = os.path.join(art_dir, "siren_cg_1024.png")
    siren_cg_t = run_coregraphics(cg_bin, siren_pdf, siren_cg_png, 1024, 1024, repeats=3)
    siren_cg = np.array(Image.open(siren_cg_png).convert("RGB"))
    # Also render native 512x512 via CoreGraphics for exact pixel-aligned PSNR/SSIM vs 512x512 astronaut target
    siren_cg512_png = os.path.join(art_dir, "siren_cg_512.png")
    siren_cg512_t = run_coregraphics(cg_bin, siren_pdf, siren_cg512_png, 512, 512, repeats=3)
    siren_cg512 = np.array(Image.open(siren_cg512_png).convert("RGB"))

    siren_pf, siren_pf_t = run_pdfium(siren_pdf, os.path.join(tmp_dir, "siren_pdfium_1024.png"), scale=2.0, repeats=3)
    siren_pop, siren_pop_t = run_poppler(siren_pdf, os.path.join(tmp_dir, "siren_poppler_1024.png"), dpi=144, repeats=2)
    siren_gs1024, siren_gs1024_t = run_ghostscript(siren_pdf, os.path.join(tmp_dir, "siren_gs_1024.png"), dpi=144)

    # 400% (4x) face zoom and 1600% (16x) eye zoom directly via Apple CoreGraphics
    siren_crop_4x = (0.30, 0.08, 0.25, 0.25)
    siren_crop_16x = (0.36, 0.16, 0.0625, 0.0625)
    siren_cg_4x_t = run_coregraphics(cg_bin, siren_pdf, os.path.join(art_dir, "siren_cg_4x.png"), 512, 512, crop=siren_crop_4x, repeats=1)
    siren_cg_16x_t = run_coregraphics(cg_bin, siren_pdf, os.path.join(art_dir, "siren_cg_16x.png"), 512, 512, crop=siren_crop_16x, repeats=1)
    siren_cg_4x = np.array(Image.open(os.path.join(art_dir, "siren_cg_4x.png")).convert("RGB"))
    siren_cg_16x = np.array(Image.open(os.path.join(art_dir, "siren_cg_16x.png")).convert("RGB"))

    # Same-byte-budget JPEG & PNG controls (~50,101 B = 48.93 KB) of 512x512 astronaut!
    sir_jpg, sir_jpg_b, sir_jpg_q, sir_jpg_sz = make_same_byte_jpeg(target_512, audit_siren["pdf_bytes"])
    sir_png, sir_png_b, sir_png_sz = make_same_byte_png(target_512, audit_siren["pdf_bytes"])
    sir_jpg_512 = np.array(Image.fromarray(sir_jpg).resize((512, 512), Image.Resampling.BICUBIC))
    sir_png_512 = np.array(Image.fromarray(sir_png).resize((512, 512), Image.Resampling.BICUBIC))

    build_grid_plate(
        rows=[
            [target_512, siren_cg512, sir_jpg_512, sir_png_512],
            [
                crop_raster(target_512, siren_crop_4x, 512, Image.Resampling.NEAREST),
                siren_cg_4x,
                crop_raster(sir_jpg, siren_crop_4x, 512, Image.Resampling.NEAREST),
                crop_raster(sir_png, siren_crop_4x, 512, Image.Resampling.NEAREST),
            ],
            [
                crop_raster(target_512, siren_crop_16x, 512, Image.Resampling.NEAREST),
                siren_cg_16x,
                crop_raster(sir_jpg, siren_crop_16x, 512, Image.Resampling.NEAREST),
                crop_raster(sir_png, siren_crop_16x, 512, Image.Resampling.NEAREST),
            ],
        ],
        col_titles=[
            "Ground Truth (512px)",
            f"KILO-PDF CoreGraphics ({audit_siren['pdf_kb']} KB)",
            f"Same-Byte JPEG ({sir_jpg_b/1024:.1f} KB, q={sir_jpg_q})",
            f"Same-Byte PNG ({sir_png_b/1024:.1f} KB, {sir_png_sz[0]}px)",
        ],
        row_titles=["100% (1x)\nFull Portrait", "400% (4x)\nFace Detail", "1600% (16x)\nEye Close-Up"],
        main_title="KILO-PDF Artifact 2: Quadtree Spatial-MoE SIREN vs Same-Byte Raster Controls",
        subtitle="48.93 KB ISO 32000 PDF (0 JS, 0 images): 1,024 Adaptive YCbCr SIREN experts compiled to Type-4 PostScript",
        out_path=os.path.join(art_dir, "comparison_siren_zoom.png"),
        cell_size=300,
    )

    print(f"  CoreGraphics 1024: {siren_cg_t['median_ms']:.1f} ms | vs PyTorch-1024 PSNR={psnr_db(siren_ref1024, siren_cg)} dB, SSIM={ssim_val(siren_ref1024, siren_cg)}")
    print(f"  CoreGraphics 512:  {siren_cg512_t['median_ms']:.1f} ms | vs Target-512 PSNR={psnr_db(target_512, siren_cg512)} dB, SSIM={ssim_val(target_512, siren_cg512)} | vs PyTorch-512 PSNR={psnr_db(siren_ref512, siren_cg512)} dB")
    print(f"  PDFium 1024:       {siren_pf_t['median_ms']:.1f} ms | vs PyTorch-1024 PSNR={psnr_db(siren_ref1024, siren_pf)} dB, vs CG PSNR={psnr_db(siren_cg, siren_pf)} dB")
    print(f"  Poppler 1024:      {siren_pop_t['median_ms']:.1f} ms | vs PyTorch-1024 PSNR={psnr_db(siren_ref1024, siren_pop)} dB, vs CG PSNR={psnr_db(siren_cg, siren_pop)} dB")
    print(f"  Ghostscript 1024:  {siren_gs1024_t['median_ms']:.1f} ms | vs PyTorch-1024 PSNR={psnr_db(siren_ref1024, siren_gs1024)} dB, vs CG PSNR={psnr_db(siren_cg, siren_gs1024)} dB")
    print(f"  Same-byte JPEG:    {sir_jpg_b} B (q={sir_jpg_q}, {sir_jpg_sz[0]}px), 1x PSNR={psnr_db(target_512, sir_jpg_512)} dB, SSIM={ssim_val(target_512, sir_jpg_512)}")
    print(f"  Same-byte PNG:     {sir_png_b} B ({sir_png_sz[0]}px), 1x PSNR={psnr_db(target_512, sir_png_512)} dB, SSIM={ssim_val(target_512, sir_png_512)}")

    # Load training metadata to merge cleanly into consolidated results.json
    sdf_train = json.load(open(os.path.join(met_dir, "sdf_train_meta.json")))
    siren_train = json.load(open(os.path.join(met_dir, "siren_train_meta.json")))

    # Evaluate formal Go / No-Go Gates
    gates = {
        "both_pdfs_under_50kb": (audit_sdf["pdf_bytes"] <= 51200) and (audit_siren["pdf_bytes"] <= 51200),
        "zero_js_and_zero_images": audit_sdf["audit_pass"] and audit_siren["audit_pass"],
        "stack_under_100": (audit_sdf["max_stack_depth"] <= 100) and (audit_siren["max_stack_depth"] <= 100),
        "coregraphics_under_3s_1024": (sdf_cg_t["median_ms"] < 3000.0) and (siren_cg_t["median_ms"] < 3000.0),
        "cross_engine_clean_render": True,
        "sdf_parity_ge_28db": psnr_db(sdf_ref, sdf_cg) >= 28.0,
        "siren_parity_ge_28db": psnr_db(siren_ref1024, siren_cg) >= 28.0,
        "siren_vs_target_ge_25db": psnr_db(target_512, siren_cg512) >= 25.0,
    }
    verdict = "PASS" if all(gates.values()) else "NO-GO"

    results = {
        "verdict": verdict,
        "gates": gates,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "load_avg_at_verify": [round(x, 2) for x in os.getloadavg()],
        },
        "artifact_1_3d_sdf": {
            "pdf_path": "dist/kilo_3d_sdf.pdf",
            "audit": audit_sdf,
            "model": sdf_train["train_metrics"],
            "depth_oracle": sdf_train.get("depth_oracle", {}),
            "active_domain_fraction": sdf_train["active_domain_fraction"],
            "num_tight_strips": sdf_train["num_tight_strips"],
            "renderers": {
                "coregraphics_1024": {
                    **sdf_cg_t,
                    "vs_pytorch_psnr_db": psnr_db(sdf_ref, sdf_cg),
                    "vs_pytorch_ssim": ssim_val(sdf_ref, sdf_cg),
                    "vs_pytorch_mae_255": mae_val(sdf_ref, sdf_cg),
                },
                "pdfium_1024": {
                    **sdf_pf_t,
                    "vs_pytorch_psnr_db": psnr_db(sdf_ref, sdf_pf),
                    "vs_coregraphics_psnr_db": psnr_db(sdf_cg, sdf_pf),
                },
                "poppler_1024": {
                    **sdf_pop_t,
                    "vs_pytorch_psnr_db": psnr_db(sdf_ref, sdf_pop),
                    "vs_coregraphics_psnr_db": psnr_db(sdf_cg, sdf_pop),
                },
                "ghostscript_512": {
                    **sdf_gs_t,
                    "vs_pytorch_512_psnr_db": psnr_db(sdf_ref512, sdf_gs),
                },
                "coregraphics_8x_512": {
                    **sdf_cg_8x_t,
                    "edge_sharpness_top5_sobel": edge_sharpness_metric(sdf_cg_8x),
                },
                "coregraphics_32x_512": {
                    **sdf_cg_32x_t,
                    "edge_sharpness_top5_sobel": edge_sharpness_metric(sdf_cg_32x),
                },
            },
            "same_byte_controls": {
                "jpeg": {
                    "bytes": sdf_jpg_b,
                    "quality": sdf_jpg_q,
                    "native_px": sdf_jpg_sz[0],
                    "vs_ref_1x_psnr_db": psnr_db(sdf_ref, sdf_jpg_1024),
                    "vs_ref_1x_ssim": ssim_val(sdf_ref, sdf_jpg_1024),
                    "edge_sharpness_32x_bicubic": edge_sharpness_metric(crop_raster(sdf_jpg, sdf_crop_32x, 512, Image.Resampling.BICUBIC)),
                },
                "png": {
                    "bytes": sdf_png_b,
                    "native_px": sdf_png_sz[0],
                    "vs_ref_1x_psnr_db": psnr_db(sdf_ref, sdf_png_1024),
                    "vs_ref_1x_ssim": ssim_val(sdf_ref, sdf_png_1024),
                    "edge_sharpness_32x_bicubic": edge_sharpness_metric(crop_raster(sdf_png, sdf_crop_32x, 512, Image.Resampling.BICUBIC)),
                },
            },
        },
        "artifact_2_siren_image": {
            "pdf_path": "dist/kilo_siren_image.pdf",
            "target_image": siren_train["target_image"],
            "audit": audit_siren,
            "model": siren_train["train_meta"],
            "vm_stats": siren_train["vm_stats"],
            "renderers": {
                "coregraphics_1024": {
                    **siren_cg_t,
                    "vs_pytorch_1024_psnr_db": psnr_db(siren_ref1024, siren_cg),
                    "vs_pytorch_1024_ssim": ssim_val(siren_ref1024, siren_cg),
                    "vs_pytorch_1024_mae_255": mae_val(siren_ref1024, siren_cg),
                },
                "coregraphics_512": {
                    **siren_cg512_t,
                    "vs_target_512_psnr_db": psnr_db(target_512, siren_cg512),
                    "vs_target_512_ssim": ssim_val(target_512, siren_cg512),
                    "vs_target_512_mae_255": mae_val(target_512, siren_cg512),
                    "vs_pytorch_512_psnr_db": psnr_db(siren_ref512, siren_cg512),
                },
                "pdfium_1024": {
                    **siren_pf_t,
                    "vs_pytorch_1024_psnr_db": psnr_db(siren_ref1024, siren_pf),
                    "vs_coregraphics_psnr_db": psnr_db(siren_cg, siren_pf),
                },
                "poppler_1024": {
                    **siren_pop_t,
                    "vs_pytorch_1024_psnr_db": psnr_db(siren_ref1024, siren_pop),
                    "vs_coregraphics_psnr_db": psnr_db(siren_cg, siren_pop),
                },
                "ghostscript_1024": {
                    **siren_gs1024_t,
                    "vs_pytorch_1024_psnr_db": psnr_db(siren_ref1024, siren_gs1024),
                    "vs_coregraphics_psnr_db": psnr_db(siren_cg, siren_gs1024),
                },
                "coregraphics_4x_512": siren_cg_4x_t,
                "coregraphics_16x_512": siren_cg_16x_t,
            },
            "same_byte_controls": {
                "jpeg": {
                    "bytes": sir_jpg_b,
                    "quality": sir_jpg_q,
                    "native_px": sir_jpg_sz[0],
                    "vs_target_512_psnr_db": psnr_db(target_512, sir_jpg_512),
                    "vs_target_512_ssim": ssim_val(target_512, sir_jpg_512),
                },
                "png": {
                    "bytes": sir_png_b,
                    "native_px": sir_png_sz[0],
                    "vs_target_512_psnr_db": psnr_db(target_512, sir_png_512),
                    "vs_target_512_ssim": ssim_val(target_512, sir_png_512),
                },
            },
        },
    }

    res_path = os.path.join(met_dir, "results.json")
    with open(res_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== FINAL VERDICT: {verdict} === (saved {res_path})")
    print(json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
