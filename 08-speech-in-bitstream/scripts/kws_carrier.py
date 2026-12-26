"""Stage 3: the keyword-spotting carrier -- a differentiable, bit-exact simulator of the B-frames and their compiler.

One layer = one B-frame of W x H pixels. Every macroblock (MB) is B_Bi_16x16: it reads a 16x16 window of the
layer's L0 picture and one of its L1 picture, each at a whole-pixel motion vector of its own, and computes
(ITU-T H.264 8.4.2.3.2, explicit weighted bi-prediction, as h264_codec.sim_b_frame)

    out = Clip1(((w0 * A + w1 * B + 2**LWD) >> (LWD + 1)) + ((o0 + o1 + 1) >> 1))

with (w0, o0) the entry its ref_idx_l0 picks from its slice's L0 table and (w1, o1) likewise from L1. One slice per
MB row, 16 entries per list in every slice (PREREG-kws section 3, step 3.0b). What is learned: the entries'
weights and offsets. What is fixed by the graph, not learned: which picture each list aliases, which entry each MB
uses, and every motion vector (so the parameter count is the number of entries in use, section 5: the entries
that reach a score through the pixel maps, parameter_count).

Kept on ground the decoders were checked on: one picture per list per frame (all 16 entries of a list alias it, as
stage 1); LWD 4 and |weight| <= 48 (stage 1's range, negatives included, bit-exact everywhere); whole-pixel motion
only; B_Bi_16x16 only; max_num_ref_frames 8 with the input as long-term picture 0.

Modes of Carrier.forward:
  float  -- relaxed arithmetic (no rounding), a leaky clip for gradients; for warm-up training.
  qat    -- the exact integer result in the forward pass, gradients through the relaxed one (straight-through).
  exact  -- integers only, no gradient: what the decoder computes (checked against sim_b_frame).
  noclip -- integers, the decoder's rounding kept but the 0..255 limits removed (section 5's reported check);
            exact at any size through Carrier.scores_noclip (the outside review of 0338ca2: int64 could overflow).
"""
from __future__ import annotations

import pathlib
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import conf  # noqa: E402  (the carrier's parameters come from settings.json)
sys.path.insert(0, str(conf.codec_dir()))
sys.dont_write_bytecode = True
from h264_codec import (BSliceSpec, MMCOOp, RefEntry, encode_b_frame,  # noqa: E402
                        encode_idr_ipcm, encode_pps, encode_sps, sim_b_frame)

_C = conf.S["carrier"]
MB = _C["mb"]
N_ENTRY = _C["n_entry"]
LWD = _C["lwd"]             # luma_log2_weight_denom; bi-prediction divides by 2**(LWD+1)
SHIFT = LWD + 1
ROUND = 1 << LWD
W_MAX = _C["w_max"]         # |w| <= W_MAX per entry, so w0 + w1 stays inside the spec's [-128, 128]
MAX_REF_FRAMES = _C["max_ref_frames"]   # SPS max_num_ref_frames; the input holds one slot as long-term picture 0
O_MIN, O_MAX = -128, 127    # ITU-T H.264 7.4.3.2: luma offsets (spec limits, not parameters)
MV_MAX_X, MV_MAX_Y = 2048, 512   # ITU-T H.264 Table A-1, level 5.1 motion-vector range (spec limits)
INPUT = "X"


@dataclass
class Layer:
    """One B-frame. Arrays are per MB in raster order (n_mb = (W/16) * (H/16))."""
    name: str
    ref0: str                       # picture all L0 entries alias ("X" = the input IDR, else an earlier layer)
    ref1: str
    e0: np.ndarray                  # (n_mb,) int: entry index 0..15 in the MB's row table, list 0
    e1: np.ndarray
    mv0: np.ndarray                 # (n_mb, 2) int: whole-pixel motion (dx, dy), list 0
    mv1: np.ndarray
    active: np.ndarray              # (n_mb,) bool: MBs some later layer or the score reads
    init: Dict[str, np.ndarray] = field(default_factory=dict)   # "w0","o0","w1","o1": (rows, 16) float


@dataclass
class Graph:
    name: str
    W: int
    H: int
    layers: List[Layer]
    in_x0: int                      # the input tile (98 x 40 map + edge replication) at this pixel corner
    in_y0: int
    pad_x: int
    pad_y: int
    regions: List[np.ndarray]       # per class: MB indices of the last frame whose pixels sum to its score
    notes: str = ""

    @property
    def mbw(self) -> int:
        return self.W // MB

    @property
    def rows(self) -> int:
        return self.H // MB

    @property
    def n_mb(self) -> int:
        return self.mbw * self.rows


# ---------------------------------------------------------------------------------------------------------- checks

def check_graph(g: Graph) -> None:
    assert g.W % MB == 0 and g.H % MB == 0
    names = {INPUT}
    for li, L in enumerate(g.layers):
        for ref in (L.ref0, L.ref1):
            assert ref in names, f"layer {li} {L.name}: reference {ref} is not decoded yet"
        for a in (L.e0, L.e1):
            assert a.shape == (g.n_mb,) and a.min() >= 0 and a.max() < N_ENTRY
        for m in (L.mv0, L.mv1):
            assert m.shape == (g.n_mb, 2)
            assert np.abs(m[:, 0]).max() < MV_MAX_X and np.abs(m[:, 1]).max() < MV_MAX_Y, "motion outside level 5.1 range"
        assert L.active.shape == (g.n_mb,)
        assert L.name not in names, f"duplicate picture name {L.name}"
        names.add(L.name)
    assert len(g.regions) == len(conf.CLASSES)
    for r in g.regions:
        assert len(r) > 0 and r.max() < g.n_mb
    # every frame but the last is a reference picture, so every one of them must be read later (an unread one
    # would hold a DPB slot until the end); and the pictures alive at once fit the DPB, by compile_plan's rule
    last = last_use(g)
    live = set()
    for li, L in enumerate(g.layers[:-1]):
        assert last.get(L.name, -1) > li, f"layer {li} {L.name} is never read"
        live -= {n for n in live if last[n] == li}
        live.add(L.name)
        assert len(live) + 1 <= MAX_REF_FRAMES, f"layer {li}: {len(live)} short-term + 1 long-term > {MAX_REF_FRAMES}"


def last_use(g: Graph) -> Dict[str, int]:
    last: Dict[str, int] = {}
    for li, L in enumerate(g.layers):
        last[L.ref0] = li
        last[L.ref1] = li
    return last


def used_entries(g: Graph) -> List[Tuple[set, set]]:
    """per layer: the (row, entry) pairs active MBs use in list 0 and list 1."""
    out = []
    for L in g.layers:
        mb = np.nonzero(L.active)[0]
        rows = mb // g.mbw
        out.append(({(int(r), int(e)) for r, e in zip(rows, L.e0[mb])},
                    {(int(r), int(e)) for r, e in zip(rows, L.e1[mb])}))
    return out


def parameter_count(g: Graph) -> int:
    """weights + offsets of every entry that reaches a score: back from the pixels of the score regions through each
    layer's pixel maps, the entries of the pixels some later layer or the score reads, in each list. Counting only
    the entries of active MBs missed those of pixels outside them that a motion vector reads (the outside review of
    0338ca2: 12,120 for v0, 12,208 by dependency); unused entries are coded but carry nothing."""
    need = {g.layers[-1].name: region_mask(g).sum(0) > 0}
    count = 0
    for L in reversed(g.layers):
        nd = need.get(L.name, np.zeros(g.H * g.W, bool))
        idx0, tab0, idx1, tab1 = pixel_maps(g, L)
        count += 2 * (len(np.unique(tab0[nd])) + len(np.unique(tab1[nd])))
        for ref, idx in ((L.ref0, idx0), (L.ref1, idx1)):
            need.setdefault(ref, np.zeros(g.H * g.W, bool))[idx[nd]] = True
    return count


# ---------------------------------------------------------------------------------------------------------- maps

def pixel_maps(g: Graph, L: Layer) -> Tuple[np.ndarray, ...]:
    """flat source index of every output pixel for both lists, and the flat table index (row * 16 + entry)."""
    ys = np.arange(g.H)[:, None].repeat(g.W, 1)
    xs = np.arange(g.W)[None, :].repeat(g.H, 0)
    mb = (ys // MB) * g.mbw + (xs // MB)
    row = ys // MB
    out = []
    for e, mv in ((L.e0, L.mv0), (L.e1, L.mv1)):
        sy = np.clip(ys + mv[mb, 1], 0, g.H - 1)
        sx = np.clip(xs + mv[mb, 0], 0, g.W - 1)
        out.append((sy * g.W + sx).reshape(-1))
        out.append((row * N_ENTRY + e[mb]).reshape(-1))
    return tuple(out)  # idx0, tab0, idx1, tab1


def region_mask(g: Graph) -> np.ndarray:
    """(classes, H*W) float mask: pixel p counts for class k when its MB is in region k."""
    m = np.zeros((len(conf.CLASSES), g.H, g.W), np.float32)
    for k, r in enumerate(g.regions):
        for mb in r:
            y, x = (mb // g.mbw) * MB, (mb % g.mbw) * MB
            m[k, y:y + MB, x:x + MB] = 1.0
    return m.reshape(len(conf.CLASSES), -1)


def input_canvas(g: Graph, feats: torch.Tensor) -> torch.Tensor:
    """(B, 40, 98) uint8 features -> (B, H*W) float canvas: the map at (in_x0+pad_x, in_y0+pad_y), its edges
    replicated over the padding (section 2.2), every other pixel 0."""
    b, h, w = feats.shape
    t = feats.float().unsqueeze(1)
    t = torch.nn.functional.pad(t, (g.pad_x, g.pad_x, g.pad_y, g.pad_y), mode="replicate").squeeze(1)
    c = torch.zeros((b, g.H, g.W), dtype=torch.float32, device=feats.device)
    c[:, g.in_y0:g.in_y0 + h + 2 * g.pad_y, g.in_x0:g.in_x0 + w + 2 * g.pad_x] = t
    return c.reshape(b, -1)


# ---------------------------------------------------------------------------------------------------------- model

class Carrier(nn.Module):
    def __init__(self, g: Graph, logit_scale: float = conf.S["train"]["logit_scale_init"]):
        super().__init__()
        check_graph(g)
        self.g = g
        n, rows = len(g.layers), g.rows
        init = {k: np.zeros((n, rows, N_ENTRY), np.float32) for k in ("w0", "o0", "w1", "o1")}
        for li, L in enumerate(g.layers):
            for k in init:
                if k in L.init:
                    init[k][li] = L.init[k]
        self.w0 = nn.Parameter(torch.from_numpy(init["w0"]))
        self.o0 = nn.Parameter(torch.from_numpy(init["o0"]))
        self.w1 = nn.Parameter(torch.from_numpy(init["w1"]))
        self.o1 = nn.Parameter(torch.from_numpy(init["o1"]))
        # used only to turn integer scores into training logits; argmax (the receiver's answer) does not see it
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(logit_scale))))
        for li, L in enumerate(g.layers):
            for nm, a in zip(("idx0", "tab0", "idx1", "tab1"), pixel_maps(g, L)):
                self.register_buffer(f"{nm}_{li}", torch.from_numpy(a.astype(np.int64)), persistent=False)
        self.register_buffer("mask", torch.from_numpy(region_mask(g)), persistent=False)
        # exact scores sum integers by gathered pixel indices: CUDA has no integer matrix product (the first GPU
        # run stopped on it); regions may differ in size, so short ones are padded with a pixel of weight 0
        rows = [np.nonzero(m)[0] for m in region_mask(g)]
        width = max(len(r) for r in rows)
        idx = np.zeros((len(rows), width), np.int64)
        valid = np.zeros((len(rows), width), np.int64)
        for k, r in enumerate(rows):
            idx[k, :len(r)], valid[k, :len(r)] = r, 1
        self.register_buffer("region_idx", torch.from_numpy(idx), persistent=False)
        self.register_buffer("region_valid", torch.from_numpy(valid), persistent=False)
        self.last = last_use(g)

    def _maps(self, li):
        return (getattr(self, f"idx0_{li}"), getattr(self, f"tab0_{li}"),
                getattr(self, f"idx1_{li}"), getattr(self, f"tab1_{li}"))

    def int_tables(self) -> Dict[str, np.ndarray]:
        with torch.no_grad():
            w0 = torch.clamp(torch.round(self.w0), -W_MAX, W_MAX)
            w1 = torch.clamp(torch.round(self.w1), -W_MAX, W_MAX)
            o0 = torch.clamp(torch.round(self.o0), O_MIN, O_MAX)
            o1 = torch.clamp(torch.round(self.o1), O_MIN, O_MAX)
        return {k: v.cpu().numpy().astype(np.int32) for k, v in (("w0", w0), ("o0", o0), ("w1", w1), ("o1", o1))}

    def forward(self, x: torch.Tensor, mode: str = "qat", leaky: float = 0.01) -> torch.Tensor:
        """x: (B, H*W) canvas of uint8 values. Returns the 12 class scores: the sum of each region's pixels
        (exact integers in modes qat/exact/noclip; in qat they carry the relaxed gradient)."""
        assert mode in ("float", "qat", "exact", "noclip")
        if mode == "exact":
            return self._forward_int(x, clip=True)
        if mode == "noclip":
            s = self.scores_noclip(x)
            if any(not -2 ** 63 <= int(v) < 2 ** 63 for v in s.flat):
                raise OverflowError("noclip scores exceed int64: use Carrier.scores_noclip, which keeps them exact")
            return torch.from_numpy(s.astype(np.int64)).to(x.device)
        pics = {INPUT: x}
        out = x
        for li, L in enumerate(self.g.layers):
            idx0, tab0, idx1, tab1 = self._maps(li)
            p0 = pics[L.ref0][:, idx0]
            p1 = pics[L.ref1][:, idx1]
            w0 = torch.clamp(self.w0[li], -W_MAX, W_MAX).reshape(-1)
            w1 = torch.clamp(self.w1[li], -W_MAX, W_MAX).reshape(-1)
            o0 = torch.clamp(self.o0[li], O_MIN, O_MAX).reshape(-1)
            o1 = torch.clamp(self.o1[li], O_MIN, O_MAX).reshape(-1)
            if mode == "qat":
                w0, w1, o0, o1 = (t + (torch.round(t) - t).detach() for t in (w0, w1, o0, o1))
            val = (p0 * w0[tab0] + p1 * w1[tab1]) / (1 << SHIFT) + (o0[tab0] + o1[tab1]) / 2.0
            relaxed = torch.where(val < 0, leaky * val, torch.where(val > 255, 255 + leaky * (val - 255), val))
            if mode == "float":
                out = relaxed
            else:
                with torch.no_grad():
                    a0, a1 = p0.round().to(torch.int32), p1.round().to(torch.int32)
                    iw0, iw1 = w0.round().to(torch.int32), w1.round().to(torch.int32)
                    io0, io1 = o0.round().to(torch.int32), o1.round().to(torch.int32)
                    acc = a0 * iw0[tab0] + a1 * iw1[tab1] + ROUND
                    exact = torch.clamp((acc >> SHIFT) + ((io0[tab0] + io1[tab1] + 1) >> 1), 0, 255).float()
                out = relaxed + (exact - relaxed).detach()
            pics[L.name] = out
            for n, u in self.last.items():
                if u == li and n != INPUT:
                    pics.pop(n, None)
        return out @ self.mask.t()

    @torch.no_grad()
    def scores_noclip(self, x: torch.Tensor) -> np.ndarray:
        """the 12 class scores without the 0..255 limits, exact at any size: (B, classes) numpy array of Python ints.
        int64 while no product, sum or region total can leave it; from the first layer where one could, the rest
        runs on Python integers (object arrays). The shift floors, as >> does on the decoder's integers."""
        t = {k: v.astype(np.int64) for k, v in self.int_tables().items()}
        safe = 2 ** 62
        pics = {INPUT: x.round().to(torch.int64).cpu()}
        big = False
        for li, L in enumerate(self.g.layers):
            idx0, tab0, idx1, tab1 = (m.cpu() for m in self._maps(li))
            w0, w1 = t["w0"][li].reshape(-1)[tab0.numpy()], t["w1"][li].reshape(-1)[tab1.numpy()]
            off = (t["o0"][li].reshape(-1)[tab0.numpy()] + t["o1"][li].reshape(-1)[tab1.numpy()] + 1) >> 1
            if not big:
                a0, a1 = int(pics[L.ref0].abs().max()), int(pics[L.ref1].abs().max())
                if a0 * int(np.abs(w0).max()) + a1 * int(np.abs(w1).max()) + ROUND + int(np.abs(off).max()) >= safe:
                    big = True
                    pics = {k: v.numpy().astype(object) for k, v in pics.items()}
            if big:
                p0, p1 = pics[L.ref0][:, idx0.numpy()], pics[L.ref1][:, idx1.numpy()]
                out = ((p0 * w0.astype(object) + p1 * w1.astype(object) + ROUND) >> SHIFT) + off.astype(object)
            else:
                p0, p1 = pics[L.ref0][:, idx0], pics[L.ref1][:, idx1]
                acc = p0 * torch.from_numpy(w0) + p1 * torch.from_numpy(w1) + ROUND
                out = (acc >> SHIFT) + torch.from_numpy(off)
            pics[L.name] = out
            for n, u in self.last.items():
                if u == li and n != INPUT:
                    pics.pop(n, None)
        ridx, rvalid = self.region_idx.cpu().numpy(), self.region_valid.cpu().numpy()
        if not big and int(out.abs().max()) * ridx.shape[1] < safe:
            return (out.numpy()[:, ridx] * rvalid).sum(-1).astype(object)
        o = out if big else out.numpy().astype(object)
        return (o[:, ridx] * rvalid.astype(object)).sum(-1)

    @torch.no_grad()
    def _forward_int(self, x: torch.Tensor, clip: bool) -> torch.Tensor:
        dt = torch.int32 if clip else torch.int64
        t = self.int_tables()
        tabs = {k: torch.from_numpy(v).to(x.device, dt) for k, v in t.items()}
        pics = {INPUT: x.round().to(dt)}
        out = pics[INPUT]
        for li, L in enumerate(self.g.layers):
            idx0, tab0, idx1, tab1 = self._maps(li)
            p0 = pics[L.ref0][:, idx0]
            p1 = pics[L.ref1][:, idx1]
            acc = p0 * tabs["w0"][li].reshape(-1)[tab0] + p1 * tabs["w1"][li].reshape(-1)[tab1] + ROUND
            out = (acc >> SHIFT) + ((tabs["o0"][li].reshape(-1)[tab0] + tabs["o1"][li].reshape(-1)[tab1] + 1) >> 1)
            if clip:
                out = torch.clamp(out, 0, 255)
            pics[L.name] = out
            for n, u in self.last.items():
                if u == li and n != INPUT:
                    pics.pop(n, None)
        o = out.to(torch.int64)
        return (o[:, self.region_idx] * self.region_valid).sum(-1)       # (B, classes), exact on CPU and CUDA

    @torch.no_grad()
    def frames_int(self, x: torch.Tensor) -> List[np.ndarray]:
        """every decoded frame (input first) of ONE canvas x (1, H*W), as uint8 (H, W): for the exactness checks."""
        t = self.int_tables()
        tabs = {k: torch.from_numpy(v).to(x.device, torch.int32) for k, v in t.items()}
        pics = {INPUT: x.round().to(torch.int32)}
        frames = [pics[INPUT]]
        for li, L in enumerate(self.g.layers):
            idx0, tab0, idx1, tab1 = self._maps(li)
            acc = (pics[L.ref0][:, idx0] * tabs["w0"][li].reshape(-1)[tab0]
                   + pics[L.ref1][:, idx1] * tabs["w1"][li].reshape(-1)[tab1] + ROUND)
            out = torch.clamp((acc >> SHIFT) + ((tabs["o0"][li].reshape(-1)[tab0]
                                                 + tabs["o1"][li].reshape(-1)[tab1] + 1) >> 1), 0, 255)
            pics[L.name] = out
            frames.append(out)
        return [f.reshape(self.g.H, self.g.W).cpu().numpy().astype(np.uint8) for f in frames]


# ---------------------------------------------------------------------------------------------------------- compile

def compile_plan(g: Graph, tables: Dict[str, np.ndarray]) -> Tuple[bytes, List[dict]]:
    """the B-frames as Annex B bytes (one slice per MB row, 16 entries per list) and the plan sim_b_frame replays."""
    check_graph(g)
    last = last_use(g)
    ref_loc: Dict[str, Tuple[bool, int]] = {INPUT: (True, 0)}
    live: Dict[str, int] = {}
    fn, poc = 1, 2
    data = bytearray()
    plan = []
    for li, L in enumerate(g.layers):
        is_last = li == len(g.layers) - 1
        lt0, id0 = ref_loc[L.ref0]
        lt1, id1 = ref_loc[L.ref1]
        slices = []
        for r in range(g.rows):
            mbs = slice(r * g.mbw, (r + 1) * g.mbw)
            l0 = [RefEntry(lt0, id0, int(tables["w0"][li, r, e]), int(tables["o0"][li, r, e])) for e in range(N_ENTRY)]
            l1 = [RefEntry(lt1, id1, int(tables["w1"][li, r, e]), int(tables["o1"][li, r, e])) for e in range(N_ENTRY)]
            slices.append(BSliceSpec(first_mb=r * g.mbw, num_mbs=g.mbw, log2_weight_denom=LWD,
                                     l0_refs=l0, l1_refs=l1, mb_modes=np.full(g.mbw, 3, np.int32),
                                     ref_idx_l0=L.e0[mbs].astype(np.int32), ref_idx_l1=L.e1[mbs].astype(np.int32),
                                     mv_l0=(L.mv0[mbs] * 4).astype(np.int32), mv_l1=(L.mv1[mbs] * 4).astype(np.int32)))
        evict = []
        if not is_last:
            # pictures read for the last time here, and this frame itself if nobody reads it later
            for n, f in list(live.items()):
                if last.get(n, -1) == li:
                    evict.append(f)
                    del live[n]
        mmco = [MMCOOp(op=1, arg1=(fn - f) - 1) for f in evict] or None
        data.extend(encode_b_frame(g.W, g.H, fn, poc, slices, is_ref=not is_last, mmco_ops=mmco))
        plan.append({"name": L.name, "frame_num": fn, "is_ref": not is_last, "slices": slices, "evict": evict})
        if not is_last:
            ref_loc[L.name] = (False, fn)
            live[L.name] = fn
            assert len(live) + 1 <= MAX_REF_FRAMES, f"DPB overflow at layer {li}"
        fn += 1
        poc += 2
    return bytes(data), plan


def stream_header(g: Graph) -> bytes:
    return encode_sps(g.W, g.H, max_num_ref_frames=MAX_REF_FRAMES) + encode_pps()


def idr_bytes(canvas_u8: np.ndarray) -> bytes:
    return encode_idr_ipcm(canvas_u8, long_term_ref=True)


def simulate_plan(g: Graph, plan: List[dict], canvas_u8: np.ndarray) -> List[np.ndarray]:
    """the reference: h264_codec.sim_b_frame over the compiled plan, every frame (input first)."""
    st: dict = {}
    lt = {0: canvas_u8.astype(np.int32)}
    frames = [canvas_u8.astype(np.uint8)]
    for p in plan:
        f = sim_b_frame(g.W, g.H, p["slices"], st, lt)
        if p["is_ref"]:
            st[p["frame_num"]] = f.astype(np.int32)
            for ef in p["evict"]:
                st.pop(ef, None)
        frames.append(f)
    return frames
