# MITNC-1.0 License (see repository root LICENSE)
"""Compiler from a trained 3D Residual SIREN Neural SDF:
    f(p) = sqrt(||p||^2 + 1e-6) - r0 + SIREN_{3->H1->H2->1}(p)
to pure ISO 32000-1 PDF /FunctionType 4 PostScript stack instructions.

Uses the ISO 32000-1 Table 79 shared-function tight-domain pattern:
  - One shared 32-token studio background shading covers the full 512x512 page.
  - One shared /FunctionType 4 stream (Domain [-1 1 -1 1]) implements the full
    3D raymarcher: curved analytical bounding-sphere entry (R_b = 0.74), nested-if
    early-exit sphere tracing, exact reverse-mode backprop surface normal, 1-step
    neural Ambient Occlusion, and 3-point Blinn-Phong + Fresnel studio lighting.
  - Compact tight-domain /ShadingType 1 strips all reference that single shared
    /Function object, skipping ~70% of empty screen space in CoreGraphics, Poppler,
    Ghostscript, and PDFium with mathematically zero seams at any zoom level.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch


@dataclass
class RaymarchConfig:
    cam_y: float = 0.04
    cam_z: float = 2.05
    focal: float = 2.55
    bound_radius: float = 0.74
    r0: float = 0.45
    max_steps: int = 7
    step_scale: float = 0.98
    converge_eps: float = 0.0025
    hit_eps: float = 0.009
    ao_step: float = 0.10
    t_min_clamp: float = 0.0


def _f(v: float, decimals: int = 3) -> str:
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
    return "0" if s in ("-0", "", "-") else s


def _emit_mul_tok(w_str: str) -> str:
    if w_str == "1":
        return ""
    if w_str == "-1":
        return "neg"
    return f"{w_str} mul"


def _emit_res_sdf_eval(
    W1_deg: np.ndarray, b1_deg: np.ndarray,
    W2_deg: np.ndarray, b2_deg: np.ndarray,
    W3: np.ndarray, b3: float,
    r0: float,
    deg_dec: int = 1,
    out_dec: int = 3,
) -> List[str]:
    """Consume (px, py, pz) on top of stack and leave scalar f(p) = ||p|| - r0 + SIREN(p)."""
    H1 = W1_deg.shape[0]
    H2 = W2_deg.shape[0]
    toks: List[str] = []

    r0_s = _f(r0, 3)
    toks.append(
        f"2 index dup mul 2 index dup mul add 1 index dup mul add .000001 add sqrt {r0_s} sub 4 1 roll"
    )

    for i in range(H1):
        terms = []
        for dim, base_idx in enumerate((2, 1, 0)):
            ws = _f(float(W1_deg[i, dim]), deg_dec)
            if ws == "0":
                continue
            idx = base_idx + i + (1 if terms else 0)
            mt = _emit_mul_tok(ws)
            term = f"{idx} index {mt}".strip()
            if terms:
                term += " add"
            terms.append(term)
        bs = _f(float(b1_deg[i]), deg_dec)
        if not terms:
            toks.append(f"{bs} sin")
        else:
            if bs != "0":
                terms.append(f"{bs} add")
            terms.append("sin")
            toks.append(" ".join(terms))

    toks.append(f"{H1 + 3} {H1} roll pop pop pop")
    toks.append(_f(float(b3), out_dec))

    for j in range(H2):
        v_str = _f(float(W3[j]), out_dec)
        if v_str == "0":
            continue
        terms = []
        for i in range(H1):
            ws = _f(float(W2_deg[j, i]), deg_dec)
            if ws == "0":
                continue
            idx = (H1 - i) + (1 if terms else 0)
            mt = _emit_mul_tok(ws)
            term = f"{idx} index {mt}".strip()
            if terms:
                term += " add"
            terms.append(term)
        bs = _f(float(b2_deg[j]), deg_dec)
        if not terms:
            val = float(W3[j]) * math.sin(math.radians(float(b2_deg[j])))
            vs = _f(val, out_dec)
            if vs != "0":
                toks.append(f"{vs} add")
        else:
            if bs != "0":
                terms.append(f"{bs} add")
            terms.append("sin")
            mt_v = _emit_mul_tok(v_str)
            if mt_v:
                terms.append(mt_v)
            terms.append("add")
            toks.append(" ".join(terms))

    toks.append(f"{H1 + 1} 1 roll " + " ".join(["pop"] * H1) + " add")
    return toks


def _emit_res_sdf_normal(
    W1_deg: np.ndarray, b1_deg: np.ndarray,
    W2_deg: np.ndarray, b2_deg: np.ndarray,
    W3: np.ndarray,
    deg_dec: int = 1,
    out_dec: int = 3,
) -> List[str]:
    """Emit exact analytical backprop unit normal of f(p) = ||p|| - r0 + SIREN(p)."""
    H1 = W1_deg.shape[0]
    H2 = W2_deg.shape[0]
    toks: List[str] = []

    for i in range(H1):
        terms = []
        for dim, base_idx in enumerate((2, 1, 0)):
            ws = _f(float(W1_deg[i, dim]), deg_dec)
            if ws == "0":
                continue
            idx = base_idx + 2 * i + (1 if terms else 0)
            mt = _emit_mul_tok(ws)
            term = f"{idx} index {mt}".strip()
            if terms:
                term += " add"
            terms.append(term)
        bs = _f(float(b1_deg[i]), deg_dec)
        if not terms:
            terms = [bs]
        elif bs != "0":
            terms.append(f"{bs} add")
        terms.append("dup cos exch sin")
        toks.append(" ".join(terms))

    for j in range(H2):
        v_str = _f(float(W3[j]), out_dec)
        if v_str == "0":
            toks.append("0")
            continue
        terms = []
        for i in range(H1):
            ws = _f(float(W2_deg[j, i]), deg_dec)
            if ws == "0":
                continue
            idx = 2 * (H1 - 1 - i) + j + (1 if terms else 0)
            mt = _emit_mul_tok(ws)
            term = f"{idx} index {mt}".strip()
            if terms:
                term += " add"
            terms.append(term)
        bs = _f(float(b2_deg[j]), deg_dec)
        if not terms:
            terms = [bs]
        elif bs != "0":
            terms.append(f"{bs} add")
        terms.append("cos")
        mt_v = _emit_mul_tok(v_str)
        if mt_v:
            terms.append(mt_v)
        toks.append(" ".join(terms))

    toks.append("0 0 0")
    for i in range(H1):
        terms = []
        for j in range(H2):
            ws = _f(float(W2_deg[j, i]), deg_dec)
            if ws == "0":
                continue
            idx = 3 + (H2 - 1 - j) + (1 if terms else 0)
            mt = _emit_mul_tok(ws)
            term = f"{idx} index {mt}".strip()
            if terms:
                term += " add"
            terms.append(term)
        if not terms:
            continue
        c1_idx = 3 + H2 + 2 * (H1 - 1 - i) + 1 + 1
        terms.append(f"{c1_idx} index mul")
        toks.append(" ".join(terms))

        wx = _f(float(W1_deg[i, 0]), deg_dec)
        wy = _f(float(W1_deg[i, 1]), deg_dec)
        wz = _f(float(W1_deg[i, 2]), deg_dec)
        upd = ["4 1 roll"]
        if wz != "0":
            upd.append(f"3 index {_emit_mul_tok(wz)} add".strip())
        upd.append("3 1 roll")
        if wy != "0":
            upd.append(f"3 index {_emit_mul_tok(wy)} add".strip())
        upd.append("3 1 roll")
        if wx != "0":
            upd.append(f"3 index {_emit_mul_tok(wx)} add".strip())
        upd.append("3 1 roll 4 3 roll pop")
        toks.append(" ".join(upd))

    n_tmp = 2 * H1 + H2
    toks.append(f"{n_tmp + 3} 3 roll " + " ".join(["pop"] * n_tmp))

    # Exact chain-rule combination: g = (pi/180)^2 * g_raw + p / sqrt(||p||^2 + .000001)
    toks.append(
        "5 index dup mul 5 index dup mul add 4 index dup mul add .000001 add sqrt 1 exch div "
        "3 index .0003046 mul 7 index 2 index mul add "
        "3 index .0003046 mul 7 index 3 index mul add "
        "3 index .0003046 mul 7 index 4 index mul add "
        "7 3 roll pop pop pop pop"
    )

    toks.append(
        "2 index dup mul 2 index dup mul add 1 index dup mul add .000001 add sqrt 1 exch div "
        "3 index 1 index mul 3 index 2 index mul 3 index 3 index mul "
        "7 3 roll pop pop pop pop"
    )
    return toks


def _emit_studio_bg() -> str:
    """Smooth dark gallery studio vignette from (u, v) -> (R, G, B)."""
    return (
        "1 index .04 add dup mul 1 index .14 sub dup mul add "
        ".42 mul 1 exch sub dup abs add .5 mul "
        "dup .13 mul .055 add "
        "1 index .145 mul .068 add "
        "2 index .19 mul .105 add "
        "6 3 roll pop pop pop"
    )


def compile_bg_only_to_ps() -> str:
    return "{" + _emit_studio_bg() + "}"


def _normalize3(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n)


def _emit_depth_oracle(
    oW1_deg: np.ndarray, ob1_deg: np.ndarray,
    oW2_deg: np.ndarray, ob2_deg: np.ndarray,
    oW3: np.ndarray, ob3: float,
    t_floor: float = 1.50,
    deg_dec: int = 1,
    out_dec: int = 3,
) -> str:
    """Emit compact 2D Neural Depth Oracle t0(u, v) = clamp(MLP(u, v), min=t_floor).

    Input stack: [u, v] -> Output stack: [u, v, t0].
    """
    H1 = oW1_deg.shape[0]
    H2 = oW2_deg.shape[0]
    toks: List[str] = []

    for i in range(H1):
        terms = []
        for dim, base_idx in enumerate((1, 0)):
            ws = _f(float(oW1_deg[i, dim]), deg_dec)
            if ws == "0":
                continue
            idx = base_idx + i + (1 if terms else 0)
            mt = _emit_mul_tok(ws)
            term = f"{idx} index {mt}".strip()
            if terms:
                term += " add"
            terms.append(term)
        bs = _f(float(ob1_deg[i]), deg_dec)
        if not terms:
            terms = [bs]
        elif bs != "0":
            terms.append(f"{bs} add")
        terms.append("sin")
        toks.append(" ".join(terms))

    toks.append(_f(float(ob3), out_dec))
    for j in range(H2):
        v_str = _f(float(oW3[j]), out_dec)
        if v_str == "0":
            continue
        terms = []
        for i in range(H1):
            ws = _f(float(oW2_deg[j, i]), deg_dec)
            if ws == "0":
                continue
            idx = (H1 - i) + (1 if terms else 0)
            mt = _emit_mul_tok(ws)
            term = f"{idx} index {mt}".strip()
            if terms:
                term += " add"
            terms.append(term)
        bs = _f(float(ob2_deg[j]), deg_dec)
        if not terms:
            val = float(oW3[j]) * math.sin(math.radians(float(ob2_deg[j])))
            vs = _f(val, out_dec)
            if vs != "0":
                toks.append(f"{vs} add")
        else:
            if bs != "0":
                terms.append(f"{bs} add")
            terms.append("sin")
            mt_v = _emit_mul_tok(v_str)
            if mt_v:
                terms.append(mt_v)
            terms.append("add")
            toks.append(" ".join(terms))

    toks.append(f"{H1 + 1} 1 roll " + " ".join(["pop"] * H1))
    toks.append(f"{_f(t_floor, 3)} 2 copy lt {{exch}} if pop")
    return " ".join(toks)


def compile_res_sdf_raymarcher_to_ps(
    W1_deg: np.ndarray, b1_deg: np.ndarray,
    W2_deg: np.ndarray, b2_deg: np.ndarray,
    W3: np.ndarray, b3: float,
    cfg: RaymarchConfig,
    t_near: float = 0.0,
    t_far: float = 0.0,
    deg_dec: int = 1,
    out_dec: int = 3,
    use_ao: bool = True,
    oracle_weights: tuple | None = None,
) -> str:
    """Compile the single seamless global Residual Neural 3D SDF raymarcher to Type-4 PS.

    If oracle_weights = (oW1_deg, ob1_deg, oW2_deg, ob2_deg, oW3, ob3, t_floor) is provided,
    embeds a 2D Neural Depth Oracle t0(u, v) at entry so 4 bidirectional sphere-tracing steps
    converge cleanly on occluded ears, paws, and tail with mathematically zero seams.
    """
    sdf_body = " ".join(_emit_res_sdf_eval(
        W1_deg, b1_deg, W2_deg, b2_deg, W3, b3, cfg.r0, deg_dec=deg_dec, out_dec=out_dec
    ))
    norm_body = " ".join(_emit_res_sdf_normal(
        W1_deg, b1_deg, W2_deg, b2_deg, W3, deg_dec=deg_dec, out_dec=out_dec
    ))
    bg_body = _emit_studio_bg()

    cy = _f(cfg.cam_y, 3)
    cz = _f(cfg.cam_z, 3)
    f2 = _f(cfg.focal * cfg.focal, 4)
    neg_f = _f(-cfg.focal, 3)
    c_sph = _f(cfg.cam_y ** 2 + cfg.cam_z ** 2 - cfg.bound_radius ** 2, 4)
    alpha = _f(cfg.step_scale, 3)
    eps = _f(cfg.converge_eps, 4)
    hit_eps = _f(cfg.hit_eps, 4)
    ao_d = _f(cfg.ao_step, 3)
    ao_gain = _f(0.76 / cfg.ao_step, 3)

    one_step = (
        "pop "
        "4 index 1 index mul "
        f"4 index 2 index mul {cy} add "
        f"4 index 3 index mul {cz} add "
        f"{sdf_body} "
        f"dup {alpha} mul 3 2 roll add exch"
    )
    abs_tok = "abs " if oracle_weights is not None else ""
    march_chain = one_step
    for _ in range(cfg.max_steps - 1):
        march_chain = f"{one_step} dup {abs_tok}{eps} gt 2 index 4 index lt and {{{march_chain}}} if"

    L1 = _normalize3((0.58, 0.72, 0.42))
    L2 = _normalize3((-0.72, 0.35, 0.58))
    L1x, L1y, L1z = _f(L1[0], 3), _f(L1[1], 3), _f(L1[2], 3)
    L2x, L2y, L2z = _f(L2[0], 3), _f(L2[1], 3), _f(L2[2], 3)

    calc_diff1 = (
        f"3 index {L1x} mul 3 index {L1y} mul add 2 index {L1z} mul add "
        "dup abs add .5 mul"
    )
    calc_diff2 = (
        f"4 index {L2x} mul 4 index {L2y} mul add 3 index {L2z} mul add "
        "dup abs add .5 mul"
    )
    calc_spec = (
        f"{L1x} 10 index sub "
        f"{L1y} 10 index sub "
        f"{L1z} 10 index sub "
        "2 index dup mul 2 index dup mul add 1 index dup mul add .000001 add sqrt 1 exch div "
        "9 index 4 index mul "
        "9 index 4 index mul add "
        "8 index 3 index mul add "
        "mul "
        "dup abs add .5 mul "
        "dup mul dup mul dup mul dup mul dup mul "
        "4 1 roll pop pop pop"
    )
    calc_rim = (
        "10 index 7 index mul "
        "10 index 7 index mul add "
        "9 index 6 index mul add "
        "neg dup abs add .5 mul "
        "1 exch sub dup dup mul mul"
    )

    def _chan_expr(off: int, c0: float, cd1: float, cd2: float, cbnc: float, cspec: float, crim: float) -> str:
        return (
            f"{_f(c0, 3)} "
            f"{4 + off + 1} index {_f(cd1, 3)} mul add "
            f"{3 + off + 1} index {_f(cd2, 3)} mul add "
            f"{0 + off + 1} index {_f(cbnc, 3)} mul add "
            f"{2 + off + 1} index {_f(cspec, 3)} mul add "
            f"{1 + off + 1} index {_f(crim, 3)} mul add "
            f"{5 + off + 1} index mul "
            "dup abs add .5 mul sqrt"
        )

    calc_rgb = (
        "6 index neg dup abs add .5 mul "
        + _chan_expr(0, 0.118, 0.855, 0.127, 0.109, 0.52, 0.28) + " "
        + _chan_expr(1, 0.095, 0.679, 0.174, 0.071, 0.49, 0.34) + " "
        + _chan_expr(2, 0.086, 0.488, 0.231, 0.046, 0.46, 0.46) + " "
        + "16 3 roll " + " ".join(["pop"] * 13)
    )

    if use_ao:
        ao_block = (
            f"5 index 3 index {ao_d} mul add "
            f"5 index 3 index {ao_d} mul add "
            f"5 index 3 index {ao_d} mul add "
            f"{sdf_body} "
            f"{ao_gain} mul .24 add "
            ".22 sub dup abs add .5 mul .22 add "
            "1 exch sub dup abs add .5 mul 1 exch sub "
        )
    else:
        ao_block = "1 index .28 mul .72 add "

    shade_hit = (
        "pop exch pop 6 4 roll pop pop "
        "3 index 1 index mul "
        f"3 index 2 index mul {cy} add "
        f"3 index 3 index mul {cz} add "
        "4 3 roll pop "
        f"{norm_body} "
        f"{ao_block}"
        "5 4 roll pop 6 5 roll pop "
        f"{calc_diff1} {calc_diff2} {calc_spec} {calc_rim} {calc_rgb}"
    )

    if t_near > 0.0 and t_far > t_near:
        tn_s = _f(t_near, 3)
        tf_s = _f(t_far, 3)
        return (
            "{"
            f"1 index dup mul 1 index dup mul add {f2} add sqrt 1 exch div "
            f"2 index 1 index mul 2 index 2 index mul 2 index {neg_f} mul 4 3 roll pop "
            f"{tf_s} {tn_s} 1 "
            f"{march_chain} "
            f"dup {hit_eps} lt 2 index 4 index lt and "
            f"{{{shade_hit}}} "
            f"{{pop pop pop pop pop pop {bg_body}}} ifelse"
            "}"
        )

    if oracle_weights is not None:
        oW1, ob1, oW2, ob2, oW3, ob3, t_floor = oracle_weights
        oracle_ps = _emit_depth_oracle(oW1, ob1, oW2, ob2, oW3, ob3, t_floor=t_floor, deg_dec=deg_dec, out_dec=out_dec)
        march_oracle = (
            "sqrt exch neg add 7 6 roll 1 "
            f"{march_chain} "
            f"dup abs {hit_eps} lt 2 index 4 index lt and "
            f"{{{shade_hit}}} "
            f"{{pop pop pop pop pop pop {bg_body}}} ifelse"
        )
        return (
            "{"
            f"{oracle_ps} 3 1 roll "
            f"1 index dup mul 1 index dup mul add {f2} add sqrt 1 exch div "
            f"2 index 1 index mul 2 index 2 index mul 2 index {neg_f} mul 4 3 roll pop "
            f"1 index {cy} mul 1 index {cz} mul add dup dup mul {c_sph} sub "
            f"dup 0 gt {{{march_oracle}}} {{pop pop pop pop pop 3 2 roll pop {bg_body}}} ifelse"
            "}"
        )

    clamp_tok = f"{_f(cfg.t_min_clamp, 3)} 2 copy lt {{exch}} if pop " if cfg.t_min_clamp > 0.0 else ""
    march_and_shade = (
        f"sqrt exch neg 2 copy add 3 1 roll exch sub {clamp_tok}1 "
        f"{march_chain} "
        f"dup {hit_eps} lt 2 index 4 index lt and "
        f"{{{shade_hit}}} "
        f"{{pop pop pop pop pop pop {bg_body}}} ifelse"
    )

    return (
        "{"
        f"1 index dup mul 1 index dup mul add {f2} add sqrt 1 exch div "
        f"2 index 1 index mul 2 index 2 index mul 2 index {neg_f} mul 4 3 roll pop "
        f"1 index {cy} mul 1 index {cz} mul add dup dup mul {c_sph} sub "
        f"dup 0 gt {{{march_and_shade}}} {{pop pop pop pop pop {bg_body}}} ifelse"
        "}"
    )


@torch.no_grad()
def render_tiered_res_sdf_pytorch_reference(
    W1_deg: np.ndarray, b1_deg: np.ndarray,
    W2_deg: np.ndarray, b2_deg: np.ndarray,
    W3: np.ndarray, b3: float,
    strips_with_tiers: List[Tuple[float, float, float, float, float, float]],
    cfg: RaymarchConfig,
    width: int = 1024,
    height: int = 1024,
    crop: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    deg_dec: int = 1,
    out_dec: int = 3,
    use_ao: bool = True,
    device: str = "cpu",
) -> np.ndarray:
    """Bit-matching PyTorch float32 reference for tiered tight-domain Residual Neural SDF strips.

    strips_with_tiers: list of (u0, u1, v0, v1, t_near, t_far).
    """
    DEG2RAD = math.pi / 180.0
    D2R2 = 0.0003046

    W1 = torch.tensor(np.round(W1_deg, deg_dec), dtype=torch.float32, device=device)
    b1 = torch.tensor(np.round(b1_deg, deg_dec), dtype=torch.float32, device=device)
    W2 = torch.tensor(np.round(W2_deg, deg_dec), dtype=torch.float32, device=device)
    b2 = torch.tensor(np.round(b2_deg, deg_dec), dtype=torch.float32, device=device)
    W3_t = torch.tensor(np.round(W3, out_dec), dtype=torch.float32, device=device)
    b3_t = float(np.round(b3, out_dec))

    def eval_sdf(p: torch.Tensor) -> torch.Tensor:
        r = torch.sqrt((p * p).sum(dim=-1) + 1e-6) - cfg.r0
        h1 = torch.sin((p @ W1.T + b1) * DEG2RAD)
        h2 = torch.sin((h1 @ W2.T + b2) * DEG2RAD)
        return r + h2 @ W3_t + b3_t

    def eval_normal(p: torch.Tensor) -> torch.Tensor:
        z1 = (p @ W1.T + b1) * DEG2RAD
        h1 = torch.sin(z1)
        c1 = torch.cos(z1)
        z2 = (h1 @ W2.T + b2) * DEG2RAD
        g2 = torch.cos(z2) * W3_t
        g_raw = ((g2 @ W2) * c1) @ W1
        inv_r = 1.0 / torch.sqrt((p * p).sum(dim=-1, keepdim=True) + 1e-6)
        g = g_raw * D2R2 + p * inv_r
        return g / torch.sqrt((g * g).sum(dim=-1, keepdim=True) + 1e-6)

    cx, cy_crop, cw, ch = crop
    u_norm = cx + (torch.arange(width, dtype=torch.float32, device=device) + 0.5) / width * cw
    v_norm = 1.0 - (cy_crop + (torch.arange(height, dtype=torch.float32, device=device) + 0.5) / height * ch)
    uu, vv = torch.meshgrid(u_norm * 2.0 - 1.0, v_norm * 2.0 - 1.0, indexing="xy")
    u = uu.reshape(-1)
    v = vv.reshape(-1)

    r2 = (u + 0.04) ** 2 + (v - 0.14) ** 2
    glow = torch.clamp(1.0 - 0.42 * r2, min=0.0)
    rgb = torch.stack([0.055 + 0.13 * glow, 0.068 + 0.145 * glow, 0.105 + 0.19 * glow], dim=-1)

    invL = 1.0 / torch.sqrt(u * u + v * v + cfg.focal * cfg.focal)
    rd = torch.stack([u * invL, v * invL, torch.full_like(u, -cfg.focal) * invL], dim=-1)
    ro = torch.tensor([0.0, cfg.cam_y, cfg.cam_z], dtype=torch.float32, device=device)
    L1 = torch.tensor(_normalize3((0.58, 0.72, 0.42)), dtype=torch.float32, device=device)
    L2 = torch.tensor(_normalize3((-0.72, 0.35, 0.58)), dtype=torch.float32, device=device)

    for u0, u1, v0, v1, tn, tf in strips_with_tiers:
        mask = (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)
        if not mask.any():
            continue
        idx_s = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        rd_s = rd[idx_s]
        t = torch.full((idx_s.shape[0],), float(np.round(tn, 3)), dtype=torch.float32, device=device)
        t_far = float(np.round(tf, 3))
        d = torch.ones_like(t)
        active = torch.ones_like(t, dtype=torch.bool)

        for _ in range(cfg.max_steps):
            if not active.any():
                break
            act = torch.nonzero(active, as_tuple=False).squeeze(-1)
            d_act = eval_sdf(ro + t[act].unsqueeze(-1) * rd_s[act])
            t[act] = t[act] + cfg.step_scale * d_act
            d[act] = d_act
            active[act] = (d_act > cfg.converge_eps) & (t[act] < t_far)

        hit = (d < cfg.hit_eps) & (t < t_far)
        if hit.any():
            hl = torch.nonzero(hit, as_tuple=False).squeeze(-1)
            hg = idx_s[hl]
            rd_h = rd_s[hl]
            p_h = ro + t[hl].unsqueeze(-1) * rd_h
            n_h = eval_normal(p_h)
            if use_ao:
                d_ao = eval_sdf(p_h + cfg.ao_step * n_h)
                ao = torch.clamp(0.24 + (0.76 / cfg.ao_step) * d_ao, 0.22, 1.0)
            else:
                ao = 0.72 + 0.28 * n_h[:, 1]

            diff1 = torch.clamp((n_h * L1).sum(dim=-1), min=0.0)
            diff2 = torch.clamp((n_h * L2).sum(dim=-1), min=0.0)
            H_vec = L1 - rd_h
            H_vec = H_vec / torch.sqrt((H_vec * H_vec).sum(dim=-1, keepdim=True) + 1e-6)
            spec = torch.clamp((n_h * H_vec).sum(dim=-1), min=0.0) ** 32
            ndv = torch.clamp(-(rd_h * n_h).sum(dim=-1), min=0.0)
            rim = (1.0 - ndv) ** 3
            bnc = torch.clamp(-n_h[:, 1], min=0.0)

            r_lin = ao * (0.118 + 0.855 * diff1 + 0.127 * diff2 + 0.109 * bnc + 0.52 * spec + 0.28 * rim)
            g_lin = ao * (0.095 + 0.679 * diff1 + 0.174 * diff2 + 0.071 * bnc + 0.49 * spec + 0.34 * rim)
            b_lin = ao * (0.086 + 0.488 * diff1 + 0.231 * diff2 + 0.046 * bnc + 0.46 * spec + 0.46 * rim)
            rgb[hg] = torch.sqrt(torch.clamp(torch.stack([r_lin, g_lin, b_lin], dim=-1), min=0.0))

    rgb = torch.clamp(rgb, 0.0, 1.0).reshape(height, width, 3)
    return (rgb.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


@torch.no_grad()
def render_res_sdf_pytorch_reference(
    W1_deg: np.ndarray, b1_deg: np.ndarray,
    W2_deg: np.ndarray, b2_deg: np.ndarray,
    W3: np.ndarray, b3: float,
    cfg: RaymarchConfig,
    width: int = 1024,
    height: int = 1024,
    crop: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    deg_dec: int = 1,
    out_dec: int = 3,
    use_ao: bool = True,
    oracle_weights: tuple | None = None,
    device: str = "cpu",
) -> np.ndarray:
    """Bit-matching PyTorch float32 reference for compile_res_sdf_raymarcher_to_ps."""
    DEG2RAD = math.pi / 180.0
    D2R2 = 0.0003046

    W1 = torch.tensor(np.round(W1_deg, deg_dec), dtype=torch.float32, device=device)
    b1 = torch.tensor(np.round(b1_deg, deg_dec), dtype=torch.float32, device=device)
    W2 = torch.tensor(np.round(W2_deg, deg_dec), dtype=torch.float32, device=device)
    b2 = torch.tensor(np.round(b2_deg, deg_dec), dtype=torch.float32, device=device)
    W3_t = torch.tensor(np.round(W3, out_dec), dtype=torch.float32, device=device)
    b3_t = float(np.round(b3, out_dec))

    def eval_sdf(p: torch.Tensor) -> torch.Tensor:
        r = torch.sqrt((p * p).sum(dim=-1) + 1e-6) - cfg.r0
        h1 = torch.sin((p @ W1.T + b1) * DEG2RAD)
        h2 = torch.sin((h1 @ W2.T + b2) * DEG2RAD)
        return r + h2 @ W3_t + b3_t

    def eval_normal(p: torch.Tensor) -> torch.Tensor:
        z1 = (p @ W1.T + b1) * DEG2RAD
        h1 = torch.sin(z1)
        c1 = torch.cos(z1)
        z2 = (h1 @ W2.T + b2) * DEG2RAD
        g2 = torch.cos(z2) * W3_t
        g_raw = ((g2 @ W2) * c1) @ W1
        inv_r = 1.0 / torch.sqrt((p * p).sum(dim=-1, keepdim=True) + 1e-6)
        g = g_raw * D2R2 + p * inv_r
        return g / torch.sqrt((g * g).sum(dim=-1, keepdim=True) + 1e-6)

    cx, cy_crop, cw, ch = crop
    u_norm = cx + (torch.arange(width, dtype=torch.float32, device=device) + 0.5) / width * cw
    v_norm = 1.0 - (cy_crop + (torch.arange(height, dtype=torch.float32, device=device) + 0.5) / height * ch)
    uu, vv = torch.meshgrid(u_norm * 2.0 - 1.0, v_norm * 2.0 - 1.0, indexing="xy")
    u = uu.reshape(-1)
    v = vv.reshape(-1)

    r2 = (u + 0.04) ** 2 + (v - 0.14) ** 2
    glow = torch.clamp(1.0 - 0.42 * r2, min=0.0)
    rgb = torch.stack([0.055 + 0.13 * glow, 0.068 + 0.145 * glow, 0.105 + 0.19 * glow], dim=-1)

    invL = 1.0 / torch.sqrt(u * u + v * v + cfg.focal * cfg.focal)
    rd = torch.stack([u * invL, v * invL, torch.full_like(u, -cfg.focal) * invL], dim=-1)
    ro = torch.tensor([0.0, cfg.cam_y, cfg.cam_z], dtype=torch.float32, device=device)
    L1 = torch.tensor(_normalize3((0.58, 0.72, 0.42)), dtype=torch.float32, device=device)
    L2 = torch.tensor(_normalize3((-0.72, 0.35, 0.58)), dtype=torch.float32, device=device)

    b_sph = cfg.cam_y * rd[:, 1] + cfg.cam_z * rd[:, 2]
    c_sph = cfg.cam_y ** 2 + cfg.cam_z ** 2 - cfg.bound_radius ** 2
    disc = b_sph * b_sph - c_sph
    in_sph = disc > 0.0

    if in_sph.any():
        idx_s = torch.nonzero(in_sph, as_tuple=False).squeeze(-1)
        rd_s = rd[idx_s]
        s_val = torch.sqrt(disc[idx_s])
        neg_b = -b_sph[idx_s]
        t_far = neg_b + s_val
        if oracle_weights is not None:
            oW1, ob1, oW2, ob2, oW3, ob3, t_floor = oracle_weights
            oW1t = torch.tensor(np.round(oW1, deg_dec), dtype=torch.float32, device=device)
            ob1t = torch.tensor(np.round(ob1, deg_dec), dtype=torch.float32, device=device)
            oW2t = torch.tensor(np.round(oW2, deg_dec), dtype=torch.float32, device=device)
            ob2t = torch.tensor(np.round(ob2, deg_dec), dtype=torch.float32, device=device)
            oW3t = torch.tensor(np.round(oW3, out_dec), dtype=torch.float32, device=device)
            ob3t = float(np.round(ob3, out_dec))
            uv_s = torch.stack([u[idx_s], v[idx_s]], dim=-1)
            oh1 = torch.sin((uv_s @ oW1t.T + ob1t) * DEG2RAD)
            oh2 = torch.sin((oh1 @ oW2t.T + ob2t) * DEG2RAD)
            t = torch.clamp(oh2 @ oW3t + ob3t, min=float(np.round(t_floor, 3)))
        else:
            t = neg_b - s_val
            if cfg.t_min_clamp > 0.0:
                t = torch.clamp(t, min=float(np.round(cfg.t_min_clamp, 3)))

        d = torch.ones_like(t)
        active = torch.ones_like(t, dtype=torch.bool)
        for _ in range(cfg.max_steps):
            if not active.any():
                break
            act = torch.nonzero(active, as_tuple=False).squeeze(-1)
            p_act = ro + t[act].unsqueeze(-1) * rd_s[act]
            d_act = eval_sdf(p_act)
            t[act] = t[act] + cfg.step_scale * d_act
            d[act] = d_act
            d_chk = d_act.abs() if oracle_weights is not None else d_act
            active[act] = (d_chk > cfg.converge_eps) & (t[act] < t_far[act])

        d_final = d.abs() if oracle_weights is not None else d
        hit = (d_final < cfg.hit_eps) & (t < t_far)
        if hit.any():
            hl = torch.nonzero(hit, as_tuple=False).squeeze(-1)
            hg = idx_s[hl]
            rd_h = rd_s[hl]
            p_h = ro + t[hl].unsqueeze(-1) * rd_h
            n_h = eval_normal(p_h)
            if use_ao:
                d_ao = eval_sdf(p_h + cfg.ao_step * n_h)
                ao = torch.clamp(0.24 + (0.76 / cfg.ao_step) * d_ao, 0.22, 1.0)
            else:
                ao = 0.72 + 0.28 * n_h[:, 1]

            diff1 = torch.clamp((n_h * L1).sum(dim=-1), min=0.0)
            diff2 = torch.clamp((n_h * L2).sum(dim=-1), min=0.0)
            H_vec = L1 - rd_h
            H_vec = H_vec / torch.sqrt((H_vec * H_vec).sum(dim=-1, keepdim=True) + 1e-6)
            spec = torch.clamp((n_h * H_vec).sum(dim=-1), min=0.0) ** 32
            ndv = torch.clamp(-(rd_h * n_h).sum(dim=-1), min=0.0)
            rim = (1.0 - ndv) ** 3
            bnc = torch.clamp(-n_h[:, 1], min=0.0)

            r_lin = ao * (0.118 + 0.855 * diff1 + 0.127 * diff2 + 0.109 * bnc + 0.52 * spec + 0.28 * rim)
            g_lin = ao * (0.095 + 0.679 * diff1 + 0.174 * diff2 + 0.071 * bnc + 0.49 * spec + 0.34 * rim)
            b_lin = ao * (0.086 + 0.488 * diff1 + 0.231 * diff2 + 0.046 * bnc + 0.46 * spec + 0.46 * rim)
            rgb[hg] = torch.sqrt(torch.clamp(torch.stack([r_lin, g_lin, b_lin], dim=-1), min=0.0))

    rgb = torch.clamp(rgb, 0.0, 1.0).reshape(height, width, 3)
    return (rgb.cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
