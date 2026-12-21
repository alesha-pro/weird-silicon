# MITNC-1.0 License (see repository root LICENSE)
"""Minimal, strictly compliant ISO 32000-1 PDF 1.4 writer for KILO-PDF.

Emits ONLY standard vector /ShadingType 1 + /FunctionType 4 (FlateDecode) objects.
Contains zero JavaScript, zero Actions, and zero /Image XObjects.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class ShadingTile:
    """One clipped /ShadingType 1 region (single rect or multi-rect clip path) on a PDF page."""
    clip_x: float
    clip_y: float
    clip_w: float
    clip_h: float
    # Affine matrix maps domain [xmin, xmax] x [ymin, ymax] -> page rect [mat_x, mat_x+mat_w] x [mat_y, mat_y+mat_h]
    mat_x: float
    mat_y: float
    mat_w: float
    mat_h: float
    domain: Tuple[float, float, float, float]
    ps_code: str
    clip_rects: Optional[List[Tuple[float, float, float, float]]] = None


def _fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def build_kilo_pdf(
    tiles: List[ShadingTile],
    page_width: float = 512.0,
    page_height: float = 512.0,
    title: str = "KILO-PDF",
    compress_level: int = 9,
) -> Tuple[bytes, dict]:
    """Build a valid ISO 32000-1 PDF 1.4 byte buffer from one or more ShadingTiles."""
    objs: List[bytes] = []
    # 1: Catalog, 2: Pages, 3: Page, 4: Contents
    objs.append(b"<</Type/Catalog/Pages 2 0 R>>")
    objs.append(b"<</Type/Pages/Kids[3 0 R]/Count 1>>")

    sh_refs: List[str] = []
    content_lines: List[str] = []
    extra_objs: List[bytes] = []
    next_id = 5

    total_raw_ps = 0
    total_flate_ps = 0

    for idx, tile in enumerate(tiles):
        sh_id = next_id
        fn_id = next_id + 1
        next_id += 2
        sh_name = f"/S{idx}"
        sh_refs.append(f"{sh_name} {sh_id} 0 R")

        if tile.clip_rects is not None:
            rect_ops = " ".join(
                f"{_fmt_num(rx)} {_fmt_num(ry)} {_fmt_num(rw)} {_fmt_num(rh)} re"
                for (rx, ry, rw, rh) in tile.clip_rects
            )
            content_lines.append(f"q {rect_ops} W n {sh_name} sh Q")
        elif (len(tiles) == 1 and abs(tile.clip_x) < 1e-6 and abs(tile.clip_y) < 1e-6
              and abs(tile.clip_w - page_width) < 1e-6 and abs(tile.clip_h - page_height) < 1e-6):
            content_lines.append(f"{sh_name} sh")
        else:
            content_lines.append(
                f"q {_fmt_num(tile.clip_x)} {_fmt_num(tile.clip_y)} "
                f"{_fmt_num(tile.clip_w)} {_fmt_num(tile.clip_h)} re W n {sh_name} sh Q"
            )

        xmin, xmax, ymin, ymax = tile.domain
        sx = tile.mat_w / (xmax - xmin)
        sy = tile.mat_h / (ymax - ymin)
        tx = tile.mat_x - xmin * sx
        ty = tile.mat_y - ymin * sy
        dom_str = f"[{_fmt_num(xmin)} {_fmt_num(xmax)} {_fmt_num(ymin)} {_fmt_num(ymax)}]"
        mat_str = f"[{_fmt_num(sx)} 0 0 {_fmt_num(sy)} {_fmt_num(tx)} {_fmt_num(ty)}]"

        extra_objs.append(
            f"<</ShadingType 1/ColorSpace/DeviceRGB/Domain{dom_str}"
            f"/Matrix{mat_str}/Function {fn_id} 0 R>>".encode("ascii")
        )

        raw_bytes = tile.ps_code.encode("ascii")
        comp_bytes = zlib.compress(raw_bytes, compress_level)
        total_raw_ps += len(raw_bytes)
        total_flate_ps += len(comp_bytes)

        extra_objs.append(
            f"<</FunctionType 4/Domain{dom_str}/Range[0 1 0 1 0 1]"
            f"/Filter/FlateDecode/Length {len(comp_bytes)}>>\nstream\n".encode("ascii")
            + comp_bytes
            + b"\nendstream"
        )

    objs.append(
        f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 {_fmt_num(page_width)} {_fmt_num(page_height)}]"
        f"/Resources<</Shading<<{''.join(sh_refs)}>>>>/Contents 4 0 R>>".encode("ascii")
    )

    content_raw = ("\n".join(content_lines) + "\n").encode("ascii")
    content_comp = zlib.compress(content_raw, compress_level)
    objs.append(
        f"<</Filter/FlateDecode/Length {len(content_comp)}>>\nstream\n".encode("ascii")
        + content_comp
        + b"\nendstream"
    )
    objs.extend(extra_objs)

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for obj_id, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<</Size {len(objs) + 1}/Root 1 0 R>>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )

    stats = {
        "pdf_bytes": len(out),
        "num_tiles": len(tiles),
        "num_objects": len(objs),
        "raw_type4_bytes": total_raw_ps,
        "flate_type4_bytes": total_flate_ps,
        "compression_ratio": round(total_raw_ps / max(1, total_flate_ps), 2),
    }
    return bytes(out), stats
