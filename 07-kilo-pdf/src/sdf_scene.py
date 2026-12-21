# MITNC-1.0 License (see repository root LICENSE)
"""Target 3D sculpted figurine SDF and analytical baseline complexity benchmark.

Defines an iconic, asymmetric 18-part sculpted bunny figurine inspired by the
classic Stanford Bunny silhouette: plump seated torso, arched back, tucked chest
& front paws, curved haunches, prominent fluffy tail, sculpted neck fold, angled
head with snout & cheeks, subtle eye sockets, and two firmly attached asymmetric
sculpted ears with carved inner-ear concavities.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch


def _smin(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    """Polynomial smooth minimum (smooth union) with blending radius k."""
    h = torch.clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _smax(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    """Smooth maximum (used for smooth subtraction: smax(base, -carve, k))."""
    return -_smin(-a, -b, k)


def _rot_y(p: torch.Tensor, deg: float) -> torch.Tensor:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return torch.stack([c * x + s * z, y, -s * x + c * z], dim=-1)


def _rot_z(p: torch.Tensor, deg: float) -> torch.Tensor:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return torch.stack([c * x - s * y, s * x + c * y, z], dim=-1)


def _rot_x(p: torch.Tensor, deg: float) -> torch.Tensor:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return torch.stack([x, c * y - s * z, s * y + c * z], dim=-1)


def _sd_ellipsoid(p: torch.Tensor, center: Tuple[float, float, float],
                  radii: Tuple[float, float, float],
                  rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> torch.Tensor:
    q = p - torch.tensor(center, dtype=p.dtype, device=p.device)
    if rx != 0.0:
        q = _rot_x(q, rx)
    if ry != 0.0:
        q = _rot_y(q, ry)
    if rz != 0.0:
        q = _rot_z(q, rz)
    r = torch.tensor(radii, dtype=p.dtype, device=p.device)
    k0 = torch.linalg.norm(q / r, dim=-1)
    k1 = torch.linalg.norm(q / (r * r), dim=-1).clamp_min(1e-6)
    return k0 * (k0 - 1.0) / k1


def _sd_capsule(p: torch.Tensor, a: Tuple[float, float, float],
                b: Tuple[float, float, float], r: float) -> torch.Tensor:
    va = torch.tensor(a, dtype=p.dtype, device=p.device)
    vb = torch.tensor(b, dtype=p.dtype, device=p.device)
    pa = p - va
    ba = vb - va
    h = torch.clamp((pa * ba).sum(dim=-1) / ((ba * ba).sum() + 1e-8), 0.0, 1.0)
    return torch.linalg.norm(pa - ba * h.unsqueeze(-1), dim=-1) - r


def _sd_tapered_capsule(p: torch.Tensor, a: Tuple[float, float, float],
                        b: Tuple[float, float, float], r1: float, r2: float) -> torch.Tensor:
    va = torch.tensor(a, dtype=p.dtype, device=p.device)
    vb = torch.tensor(b, dtype=p.dtype, device=p.device)
    pa = p - va
    ba = vb - va
    h = torch.clamp((pa * ba).sum(dim=-1) / ((ba * ba).sum() + 1e-8), 0.0, 1.0)
    r = r1 * (1.0 - h) + r2 * h
    return torch.linalg.norm(pa - ba * h.unsqueeze(-1), dim=-1) - r


def target_sculpture_sdf(p_world: torch.Tensor) -> torch.Tensor:
    """Evaluate the exact 18-part asymmetric sculpted bunny figurine SDF.

    Presented at an iconic 3/4 view angle (~32 deg Y rotation) so both ears,
    snout, cheek contours, arched back, tucked front paws, and fluffy tail are
    unmistakably visible. Fits cleanly inside bounding sphere R_b = 0.80.
    """
    p = _rot_y(p_world, 42.0)
    # Center the sculpture nicely in world space
    p = p + torch.tensor([0.02, 0.04, 0.0], dtype=p.dtype, device=p.device)

    # 1. Main seated body torso (tilted plump ovoid)
    d = _sd_ellipsoid(p, (-0.09, -0.20, 0.0), (0.34, 0.27, 0.26), rz=18.0)

    # 2. Arched upper back / shoulder hump
    d = _smin(d, _sd_ellipsoid(p, (-0.12, -0.04, 0.0), (0.24, 0.20, 0.22), rz=28.0), 0.09)

    # 3-4. Asymmetric rear haunches / thighs
    d = _smin(d, _sd_ellipsoid(p, (-0.23, -0.29, 0.14), (0.21, 0.19, 0.15), ry=-12.0, rz=12.0), 0.07)
    d = _smin(d, _sd_ellipsoid(p, (-0.22, -0.30, -0.14), (0.20, 0.18, 0.14), ry=10.0, rz=10.0), 0.07)

    # 5. Chest swell
    d = _smin(d, _sd_ellipsoid(p, (0.12, -0.18, 0.0), (0.20, 0.21, 0.19), rz=-15.0), 0.08)

    # 6-7. Front tucked paws resting forward
    d = _smin(d, _sd_tapered_capsule(p, (0.13, -0.36, 0.105), (0.32, -0.41, 0.115), 0.078, 0.062), 0.045)
    d = _smin(d, _sd_tapered_capsule(p, (0.12, -0.36, -0.105), (0.29, -0.41, -0.115), 0.075, 0.058), 0.045)

    # 8. Prominent fluffy round tail sticking clearly out the back
    d = _smin(d, _sd_ellipsoid(p, (-0.49, -0.25, 0.02), (0.125, 0.12, 0.115), rz=-15.0), 0.038)

    # 9. Neck column bridging torso and tilted head
    d = _smin(d, _sd_capsule(p, (0.04, -0.04, 0.0), (0.15, 0.12, 0.0), 0.145), 0.065)

    # 10. Sculpted cranium / head
    d = _smin(d, _sd_ellipsoid(p, (0.18, 0.17, 0.01), (0.225, 0.185, 0.18), rx=4.0, rz=-14.0), 0.055)

    # 11. Rounded snout / muzzle protruding forward
    d = _smin(d, _sd_ellipsoid(p, (0.36, 0.11, 0.01), (0.13, 0.10, 0.105), rz=-18.0), 0.05)

    # 12-13. Sculpted plump cheeks
    d = _smin(d, _sd_ellipsoid(p, (0.24, 0.10, 0.115), (0.115, 0.095, 0.095)), 0.045)
    d = _smin(d, _sd_ellipsoid(p, (0.24, 0.10, -0.105), (0.115, 0.095, 0.095)), 0.045)

    # 14. Near (left) ear - rooted into top-back of head, swept gracefully backward
    ear_l = _sd_tapered_capsule(p, (0.09, 0.24, 0.09), (-0.14, 0.57, 0.16), 0.074, 0.056)
    # 15. Far (right) ear - firmly rooted into upper crown, angled upright & slightly forward so unoccluded!
    ear_r = _sd_tapered_capsule(p, (0.14, 0.25, -0.07), (0.11, 0.61, -0.10), 0.072, 0.054)
    d = _smin(d, ear_l, 0.072)
    d = _smin(d, ear_r, 0.072)

    # 16. Carved inner-ear concavity on front-facing near ear (soft sculptural groove)
    hollow_l = _sd_tapered_capsule(p, (0.12, 0.34, 0.145), (-0.08, 0.54, 0.215), 0.042, 0.034)
    d = _smax(d, -hollow_l, 0.025)

    # 17. Carved throat/neck fold underneath chin (distinct shadow crease)
    neck_fold = _sd_ellipsoid(p, (0.25, -0.02, 0.01), (0.085, 0.048, 0.165))
    d = _smax(d, -neck_fold, 0.038)

    # 18. Flat sculpted gallery figurine base
    base_plane = -(p[..., 1] + 0.45)
    d = _smax(d, base_plane, 0.045)

    return d


def fit_analytical_primitive_baseline(
    pts: torch.Tensor,
    sdf_gt: torch.Tensor,
    num_ellipsoids: int,
    steps: int = 800,
    seed: int = 42,
) -> Dict[str, float]:
    """Optimize a smooth union of K analytical ellipsoids via Adam to benchmark shape complexity."""
    torch.manual_seed(seed)
    device = pts.device
    centers = torch.nn.Parameter(torch.randn(num_ellipsoids, 3, device=device) * 0.22)
    log_radii = torch.nn.Parameter(torch.full((num_ellipsoids, 3), math.log(0.22), device=device))
    log_k = torch.nn.Parameter(torch.tensor(math.log(0.06), device=device))
    opt = torch.optim.Adam([centers, log_radii, log_k], lr=0.025)

    for _ in range(steps):
        opt.zero_grad()
        radii = torch.exp(log_radii).clamp(0.04, 0.9)
        k_val = torch.exp(log_k).clamp(0.01, 0.2)
        d_all = None
        for i in range(num_ellipsoids):
            q = pts - centers[i]
            r = radii[i]
            k0 = torch.linalg.norm(q / r, dim=-1)
            k1 = torch.linalg.norm(q / (r * r), dim=-1).clamp_min(1e-6)
            di = k0 * (k0 - 1.0) / k1
            if d_all is None:
                d_all = di
            else:
                h = torch.clamp(0.5 + 0.5 * (di - d_all) / k_val, 0.0, 1.0)
                d_all = di * (1.0 - h) + d_all * h - k_val * h * (1.0 - h)
        w = torch.where(sdf_gt.abs() < 0.08, 4.0, 1.0)
        loss = (w * (d_all - sdf_gt).abs()).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        radii = torch.exp(log_radii).clamp(0.04, 0.9)
        k_val = torch.exp(log_k).clamp(0.01, 0.2)
        d_all = None
        for i in range(num_ellipsoids):
            q = pts - centers[i]
            r = radii[i]
            k0 = torch.linalg.norm(q / r, dim=-1)
            k1 = torch.linalg.norm(q / (r * r), dim=-1).clamp_min(1e-6)
            di = k0 * (k0 - 1.0) / k1
            if d_all is None:
                d_all = di
            else:
                h = torch.clamp(0.5 + 0.5 * (di - d_all) / k_val, 0.0, 1.0)
                d_all = di * (1.0 - h) + d_all * h - k_val * h * (1.0 - h)
        occ_gt = sdf_gt < 0
        occ_pr = d_all < 0
        iou = (occ_gt & occ_pr).sum().item() / max(1, (occ_gt | occ_pr).sum().item())
        mae = (d_all - sdf_gt).abs().mean().item()
        surf_mask = sdf_gt.abs() < 0.05
        surf_mae = (d_all[surf_mask] - sdf_gt[surf_mask]).abs().mean().item()
    return {
        "num_primitives": num_ellipsoids,
        "params": num_ellipsoids * 6 + (1 if num_ellipsoids > 1 else 0),
        "volumetric_iou": round(float(iou), 4),
        "sdf_mae": round(float(mae), 5),
        "near_surface_mae": round(float(surf_mae), 5),
    }
