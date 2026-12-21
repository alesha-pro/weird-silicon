# MITNC-1.0 License (see repository root LICENSE)
"""Compiler for Adaptive Quadtree Spatial-MoE YCbCr SIREN neural networks to
pure ISO 32000-1 PDF /ShadingType 1 + /FunctionType 4 PostScript streams.

Each outer /ShadingType 1 quadrant hosts a balanced binary-tree `ifelse` Spatial-MoE
router that dispatches (u, v) in O(log N) comparisons (8 nested `ifelse` ops for 16x16
sub-tiles per quadrant -> 32x32 = 1,024 total experts) directly to a single fused
per-tile YCbCr SIREN leaf:
    h_i(u, v) = sin(W1_i * [u, v]^T + b1_i)    (integer degrees)
    Y  = by  + sum_{i=0}^{Hy-1} Wy_i  * h_i    (high-frequency luminance)
    Cb = bcb + sum_{i=0}^{Hc-1} Wcb_i * h_i    (low-frequency chroma)
    Cr = bcr + sum_{i=0}^{Hc-1} Wcr_i * h_i
followed by ONE hoisted BT.601 YCbCr -> RGB conversion at the end of each quadrant
stream (avoiding 1,024x code duplication).

Peak operand stack depth across the entire compiled PDF is <= 10 / 100.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

M_RGB2YCC = np.array(
    [
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.500],
        [0.500, -0.418688, -0.081312],
    ],
    dtype=np.float32,
)

M_YCC2RGB = np.array(
    [
        [1.0, 0.0, 1.402],
        [1.0, -0.344136, -0.714136],
        [1.0, 1.772, 0.0],
    ],
    dtype=np.float32,
)


def _f(v: float, decimals: int = 2) -> str:
    """Compact ISO 32000 decimal literal (never scientific notation)."""
    if abs(v) < 0.5 * (10 ** (-decimals)):
        return "0"
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    s = f"{v:.{decimals}f}".rstrip("0").rstrip(".")
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return "0" if s in ("", "-", "-0") else s


def _mul_tok(ws: str) -> str:
    if ws == "1":
        return ""
    if ws == "-1":
        return "neg"
    return f"{ws} mul"


def emit_ycc_siren_leaf_ps(
    W1_deg: np.ndarray,
    b1_deg: np.ndarray,
    Wy: np.ndarray,
    by: float,
    Wcb: np.ndarray,
    bcb: float,
    Wcr: np.ndarray,
    bcr: float,
    deg_dec: int = 0,
    out_dec: int = 2,
    bias_dec: int = 3,
) -> str:
    """Emit a fused 2 -> Hy -> (Y:Hy, Cb:Hc, Cr:Hc) SIREN leaf.

    Input stack: [u, v] in [-1, 1]^2.
    Output stack: [Y, Cb, Cr].
    Peak stack depth: Hc + 5 (<= 10 for Hc <= 4).
    """
    H = int(W1_deg.shape[0])
    Hc = int(Wcb.shape[0])
    toks: List[str] = []

    # 1) Push shared low-frequency neurons h_0 .. h_{Hc-1}
    for i in range(Hc):
        terms = []
        for dim, base_idx in enumerate((1, 0)):
            ws = _f(float(W1_deg[i, dim]), deg_dec)
            if ws == "0":
                continue
            idx = base_idx + i + (1 if terms else 0)
            mt = _mul_tok(ws)
            term = f"{idx} index {mt}".strip()
            if terms:
                term += " add"
            terms.append(term)
        bs = _f(float(b1_deg[i]), deg_dec)
        if not terms:
            terms = [bs]
        elif bs != "0":
            terms.append(f"{bs} add")
        terms.append("sin")
        toks.append(" ".join(terms))

    # Stack: [u, v, h_0 .. h_{Hc-1}]
    # 2) Compute Y = by + sum_{i<Hc} Wy_i h_i + fused sum_{i>=Hc} Wy_i sin(W1_i*[u,v] + b1_i)
    y_terms = [_f(float(by), bias_dec)]
    for i in range(Hc):
        ws = _f(float(Wy[i]), out_dec)
        if ws == "0":
            continue
        idx = (Hc - 1 - i) + 1  # +1 for Y accumulator on top
        mt = _mul_tok(ws)
        y_terms.append(f"{idx} index {mt} add".strip())
    for i in range(Hc, H):
        wyo = _f(float(Wy[i]), out_dec)
        if wyo == "0":
            continue
        sub = []
        for dim, base_idx in enumerate((Hc + 2, Hc + 1)):  # u, v shifted by +1 for Y acc
            ws = _f(float(W1_deg[i, dim]), deg_dec)
            if ws == "0":
                continue
            idx = base_idx + (1 if sub else 0)
            mt = _mul_tok(ws)
            t = f"{idx} index {mt}".strip()
            if sub:
                t += " add"
            sub.append(t)
        bs = _f(float(b1_deg[i]), deg_dec)
        if not sub:
            val = float(Wy[i]) * math.sin(math.radians(float(b1_deg[i])))
            vs = _f(val, out_dec)
            if vs != "0":
                y_terms.append(f"{vs} add")
        else:
            if bs != "0":
                sub.append(f"{bs} add")
            sub.append("sin")
            mt_y = _mul_tok(wyo)
            if mt_y:
                sub.append(mt_y)
            sub.append("add")
            y_terms.append(" ".join(sub))
    toks.append(" ".join(y_terms))

    # Stack: [u, v, h_0 .. h_{Hc-1}, Y]
    # 3) Push Cb and Cr from shared low-frequency neurons h_0 .. h_{Hc-1}
    for c_off, (Wc, bc) in enumerate([(Wcb, bcb), (Wcr, bcr)]):
        terms = []
        for i in range(Hc):
            ws = _f(float(Wc[i]), out_dec)
            if ws == "0":
                continue
            idx = (Hc - 1 - i) + 1 + c_off + (1 if terms else 0)
            mt = _mul_tok(ws)
            t = f"{idx} index {mt}".strip()
            if terms:
                t += " add"
            terms.append(t)
        bs = _f(float(bc), bias_dec)
        if not terms:
            terms = [bs]
        elif bs != "0":
            terms.append(f"{bs} add")
        toks.append(" ".join(terms))

    # Move [Y, Cb, Cr] below (u, v, h_0..h_{Hc-1}) and pop (Hc + 2) items -> [Y, Cb, Cr]
    n_drop = Hc + 2
    toks.append(f"{n_drop + 3} 3 roll " + " ".join(["pop"] * n_drop))
    return " ".join(toks)


def compile_quadtree_ycc_quadrant_to_ps(leaf_grid: List[List[str]]) -> str:
    """Wrap an R x C power-of-2 grid of YCbCr SIREN leaf bodies into ONE Type-4 stream.

    row 0 = TOP (v near +1), col 0 = LEFT (u near -1).
    Input stack: [u, v] in [-1, 1]^2. Output stack: [R, G, B] (clamped by /Range).
    """
    R = len(leaf_grid)
    C = len(leaf_grid[0])

    def rec(r0: int, r1: int, c0: int, c1: int) -> str:
        if r1 - r0 == 1 and c1 - c0 == 1:
            return leaf_grid[r0][c0]
        if (c1 - c0) >= (r1 - r0):
            cm = (c0 + c1) // 2
            left = rec(r0, r1, c0, cm)
            right = rec(r0, r1, cm, c1)
            return f"1 index 0 lt {{exch 2 mul 1 add exch {left}}} {{exch 2 mul 1 sub exch {right}}} ifelse"
        rm = (r0 + r1) // 2
        bot = rec(rm, r1, c0, c1)
        top = rec(r0, rm, c0, c1)
        return f"dup 0 lt {{2 mul 1 add {bot}}} {{2 mul 1 sub {top}}} ifelse"

    body = rec(0, R, 0, C)
    # Single hoisted BT.601 YCbCr -> RGB conversion at stream epilogue
    ycc2rgb = (
        "2 index 1 index 1.402 mul add "
        "3 index 3 index .344 mul sub 2 index .714 mul sub "
        "4 index 4 index 1.772 mul add "
        "6 3 roll pop pop pop"
    )
    return "{" + body + " " + ycc2rgb + "}"


def render_quadtree_ycc_reference(
    tiles: Sequence[dict],
    grid: int = 32,
    width: int = 1024,
    height: int = 1024,
    crop: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    deg_dec: int = 0,
    out_dec: int = 2,
    bias_dec: int = 3,
) -> np.ndarray:
    """Bit-matching float32 reference renderer for the compiled Quadtree Spatial-MoE YCbCr PDF."""
    DEG2RAD = math.pi / 180.0
    cx, cy, cw, ch = crop
    xs = cx + (np.arange(width, dtype=np.float32) + 0.5) / width * cw
    ys = cy + (np.arange(height, dtype=np.float32) + 0.5) / height * ch
    gx, gy = np.meshgrid(xs, ys, indexing="xy")

    out = np.zeros((height, width, 3), dtype=np.float32)
    tile_map = {(t["row"], t["col"]): t for t in tiles}

    for r in range(grid):
        y0, y1 = r / grid, (r + 1) / grid
        row_mask = (gy >= y0) & (gy < y1 if r < grid - 1 else gy <= y1)
        if not row_mask.any():
            continue
        for c in range(grid):
            x0, x1 = c / grid, (c + 1) / grid
            mask = row_mask & (gx >= x0) & (gx < x1 if c < grid - 1 else gx <= x1)
            if not mask.any():
                continue
            t = tile_map[(r, c)]
            u = ((gx[mask] - x0) / (x1 - x0)) * 2.0 - 1.0
            v = ((y1 - gy[mask]) / (y1 - y0)) * 2.0 - 1.0
            uv = np.stack([u, v], axis=-1)

            W1 = np.round(t["W1_deg"], deg_dec).astype(np.float32)
            b1 = np.round(t["b1_deg"], deg_dec).astype(np.float32)
            Wy = np.round(t["Wy"], out_dec).astype(np.float32)
            by = float(np.round(t["by"], bias_dec))
            Wcb = np.round(t["Wcb"], out_dec).astype(np.float32)
            bcb = float(np.round(t["bcb"], bias_dec))
            Wcr = np.round(t["Wcr"], out_dec).astype(np.float32)
            bcr = float(np.round(t["bcr"], bias_dec))
            Hc = Wcb.shape[0]

            h = np.sin((uv @ W1.T + b1) * DEG2RAD)
            Y = h @ Wy + by
            Cb = (h[:, :Hc] @ Wcb + bcb) if Hc > 0 else np.full_like(Y, bcb)
            Cr = (h[:, :Hc] @ Wcr + bcr) if Hc > 0 else np.full_like(Y, bcr)

            # Match exact 3-decimal PostScript YCbCr -> RGB coefficients
            R = Y + 1.402 * Cr
            G = Y - 0.344 * Cb - 0.714 * Cr
            B = Y + 1.772 * Cb
            out[mask] = np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0)

    return (out * 255.0 + 0.5).astype(np.uint8)
