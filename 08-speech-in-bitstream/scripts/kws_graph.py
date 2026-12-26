"""Stage 3: graphs for the keyword-spotting carrier (kws_carrier). The routing is a fixed rule, never learned
from data; only the entries' weights and offsets are trained (PREREG-kws section 5).

v0 (a starting point for the design on training and validation data, not a frozen choice):

  canvas 768 x 256 (48 x 16 MBs); channel maps are tiles of 7 x 3 MBs (112 x 48 px) holding the 98 x 40 map with
  7 / 4 px of padding; 6 x 5 = 30 tiles = 30 channels; the input is one such tile at (0, 0) of the IDR.

  layers 1-24  convolution. Layer 1 (stem): channel c = w0 * X + w1 * X shifted by its own small offset.
               Layers 2-24: channel c = w0 * itself + w1 * a partner channel shifted in time (1, 2, 4, 8 frames)
               or frequency (1, 2 bands); partners cycle over the tile grid; layers 7, 13, 19 read the input
               again as their second source. A channel's three MB rows have their own tables, so its weights
               depend on the frequency band (rows = bands of 16 mel bins).
  layers 25-27 time pooling of 16 x 16 blocks: 7 -> 4 -> 2 -> 1 block columns per channel; 90 features remain
               (30 channels x 3 frequency blocks), each read later as a 16 x 16 block.
  layers 28-32 readout: word k owns MB row k (k = 0..11); its 16 MBs in columns 0..15 are 16 chains. Layer 28:
               chain j = w0[j] * F[2j] + w1[j] * F[2j+1]; layers 29-32: chain j = 1 * itself (entry 0 of L0)
               + w1[j] * one more feature. The word's score = the sum of its 16 MBs' pixels in layer 32 (the
               receiver sums them, section 2 step 4). Each word sees all 90 features with weights of its own.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

import conf
from kws_carrier import INPUT, MB, N_ENTRY, Graph, Layer

_G = conf.S["graph"]
W_MB, H_MB = _G["canvas_mb"]
TW, TH = _G["tile_mb"]             # tile in MBs
GX, GY = _G["grid"]                # tiles across and down
C = GX * GY                        # channels
PAD_X, PAD_Y = _G["pad"]           # the map plus its padding fills the tile exactly
N_CLASS = len(conf.CLASSES)
assert conf.S["features"]["n_frames"] + 2 * PAD_X == TW * MB and conf.S["features"]["n_mel"] + 2 * PAD_Y == TH * MB, \
    "settings.json: the padded map does not fill a tile"


def _tile_origin(c: int) -> Tuple[int, int]:
    """pixel (x, y) of channel c's tile."""
    return (c % GX) * TW * MB, (c // GX) * TH * MB


def _empty(n_mb: int) -> Dict[str, np.ndarray]:
    return {"e0": np.zeros(n_mb, np.int64), "e1": np.zeros(n_mb, np.int64),
            "mv0": np.zeros((n_mb, 2), np.int64), "mv1": np.zeros((n_mb, 2), np.int64),
            "active": np.zeros(n_mb, bool)}


def _init(rows: int) -> Dict[str, np.ndarray]:
    return {k: np.zeros((rows, N_ENTRY), np.float32) for k in ("w0", "o0", "w1", "o1")}


def _mb(mx: int, my: int) -> int:
    return my * W_MB + mx


def conv_layer(name, ref0, ref1, src0, src1, init_fn) -> Layer:
    """src0/src1: per channel c -> (source channel or None for the input tile, (dx, dy) pixel shift).
    Every MB of channel c's tile uses entry (c % GX) of its row, so a row's 6 channels use entries 0..5."""
    a = _empty(W_MB * H_MB)
    ini = _init(H_MB)
    for c in range(C):
        ox, oy = _tile_origin(c)
        e = c % GX
        for (s, (dx, dy)), ek, mk in ((src0[c], "e0", "mv0"), (src1[c], "e1", "mv1")):
            sx, sy = (0, 0) if s is None else _tile_origin(s)
            for j in range(TH):
                for i in range(TW):
                    m = _mb(ox // MB + i, oy // MB + j)
                    a[ek][m] = e
                    a[mk][m] = (sx - ox + dx, sy - oy + dy)
                    a["active"][m] = True
        for j in range(TH):
            row = oy // MB + j
            w0, o0, w1, o1 = init_fn(c, j)
            ini["w0"][row, e], ini["o0"][row, e], ini["w1"][row, e], ini["o1"][row, e] = w0, o0, w1, o1
    L = Layer(name=name, ref0=ref0, ref1=ref1, **a)
    L.init = ini
    return L


def pool_layer(name, ref, n_out: int, n_in: int) -> Layer:
    """block column i of every channel = w0 * column 2i + w1 * column min(2i+1, n_in-1) of the same row."""
    a = _empty(W_MB * H_MB)
    ini = _init(H_MB)
    for c in range(C):
        ox, oy = _tile_origin(c)
        e = c % GX
        for j in range(TH):
            for i in range(n_out):
                m = _mb(ox // MB + i, oy // MB + j)
                a["e0"][m] = a["e1"][m] = e
                a["mv0"][m] = ((2 * i - i) * MB, 0)
                a["mv1"][m] = ((min(2 * i + 1, n_in - 1) - i) * MB, 0)
                a["active"][m] = True
            row = oy // MB + j
            ini["w0"][row, e] = ini["w1"][row, e] = 16.0      # the mean of the two blocks
    L = Layer(name=name, ref0=ref, ref1=ref, **a)
    L.init = ini
    return L


def feature_origin(f: int) -> Tuple[int, int]:
    """pixel (x, y) of feature f = (channel f // 3, frequency block f % 3) after the last pooling layer."""
    c, b = divmod(f, TH)
    ox, oy = _tile_origin(c)
    return ox, oy + b * MB


def readout_layers(names: List[str], feat_pic: str, n_feat: int, rng) -> List[Layer]:
    """five layers of 16 chains per word (see module doc). Word k in MB row k, chain j in MB column j."""
    out = []
    plan = [[(2 * j, 2 * j + 1) for j in range(16)]]
    nxt = 32
    for t in range(4):
        plan.append([(None, (nxt + j) % n_feat) for j in range(16)])
        nxt += 16
    for t, (name, reads) in enumerate(zip(names, plan)):
        a = _empty(W_MB * H_MB)
        ini = _init(H_MB)
        for k in range(N_CLASS):
            for j in range(16):
                m = _mb(j, k)
                px, py = j * MB, k * MB
                f0, f1 = reads[j]
                if t == 0:
                    x0, y0 = feature_origin(f0)
                    a["mv0"][m] = (x0 - px, y0 - py)
                    a["e0"][m] = j
                else:
                    a["mv0"][m] = (0, 0)          # the chain itself, one layer back
                    a["e0"][m] = 0
                x1, y1 = feature_origin(f1)
                a["mv1"][m] = (x1 - px, y1 - py)
                a["e1"][m] = j
                a["active"][m] = True
            if t == 0:
                ini["w0"][k, :] = rng.normal(0, 4, 16)
                ini["w1"][k, :] = rng.normal(0, 4, 16)
                ini["o0"][k, :] = ini["o1"][k, :] = 64.0
            else:
                ini["w0"][k, 0] = 32.0            # identity: 32 / 32
                ini["w1"][k, :] = rng.normal(0, 4, 16)
        ref0 = feat_pic if t == 0 else names[t - 1]
        L = Layer(name=name, ref0=ref0, ref1=feat_pic, **a)
        L.init = ini
        out.append(L)
    return out


def conv_stack(n_conv: int, rng) -> List[Layer]:
    """stem + (n_conv - 1) residual two-input layers (see module doc)."""
    layers: List[Layer] = []
    offs = [(dx, dy) for dy in (-2, -1, 0, 1, 2) for dx in (-3, -2, -1, 0, 1, 2, 3) if (dx, dy) != (0, 0)]
    offs = sorted(offs, key=lambda d: (abs(d[0]) + abs(d[1]), d))[:C]

    def stem_init(c, j):
        if c % 2 == 0:
            return 24.0, 127.0, -24.0, 127.0      # a difference, centred on 127
        return 16.0, 0.0, 16.0, 0.0               # a two-pixel mean

    layers.append(conv_layer("c1", INPUT, INPUT, [(None, (0, 0))] * C, [(None, offs[c]) for c in range(C)],
                             stem_init))
    partner = [lambda tx, ty: ((tx + 1) % GX, ty), lambda tx, ty: (tx, (ty + 1) % GY),
               lambda tx, ty: ((tx + 3) % GX, ty), lambda tx, ty: (tx, (ty + 2) % GY)]
    for l in range(2, n_conv + 1):
        k = l - 2
        prev = layers[-1].name
        if k % 2 == 0:
            d = [1, 2, 4, 8][(k // 2) % 4]
            shift = lambda c, d=d: ((d if c % 2 == 0 else -d), 0)
        else:
            d = [1, 2][(k // 2) % 2]
            shift = lambda c, d=d: (0, (d if c % 2 == 0 else -d))
        skip = l in _G["input_skip_layers"]
        src0 = [(c, (0, 0)) for c in range(C)]
        if skip:
            src1 = [(None, offs[(c + l) % C]) for c in range(C)]
            ref1 = INPUT
        else:
            pf = partner[k % 4]
            src1 = [((lambda tx, ty: ty * GX + tx)(*pf(c % GX, c // GX)), shift(c)) for c in range(C)]
            ref1 = prev
        sign = rng.choice([-1.0, 1.0], size=(C, TH))
        layers.append(conv_layer(f"c{l}", prev, ref1, src0, src1,
                                 # identity + a small partner term; the offset cancels the partner's mean (~127)
                                 lambda c, j, sign=sign: (32.0, -4.0 * sign[c, j] * 127 / 32, 4.0 * sign[c, j],
                                                          -4.0 * sign[c, j] * 127 / 32)))
    return layers


def graph_v0(seed: int = 0) -> Graph:
    rng = np.random.default_rng(seed)
    layers = conv_stack(24, rng)
    # time pooling 7 -> 4 -> 2 -> 1 block columns
    layers.append(pool_layer("p1", layers[-1].name, 4, 7))
    layers.append(pool_layer("p2", "p1", 2, 4))
    layers.append(pool_layer("p3", "p2", 1, 2))
    names = [f"r{t}" for t in range(1, 6)]
    layers.extend(readout_layers(names, "p3", C * TH, rng))
    regions = [np.array([_mb(j, k) for j in range(16)]) for k in range(N_CLASS)]
    g = Graph(name="v0", W=W_MB * MB, H=H_MB * MB, layers=layers, in_x0=0, in_y0=0, pad_x=PAD_X, pad_y=PAD_Y,
              regions=regions, notes="kws_graph.py module docstring, v0")
    assert len(layers) == 32
    return g


def spread_readout(names: List[str], feat_pic: str, feat_xy, n_feat: int, per_word: int, rng):
    """readout whose chains fill all 16 rows: slot (row r, entry j) sits at MB (j, r); word k owns slots
    k*per_word .. (k+1)*per_word - 1 (so its chains lie in several rows, each row's table serving several words).
    Layer 0: chain i of a word reads features 2i, 2i+1; layer t >= 1: itself (L0 entry 0, identity) + feature
    2*per_word + (t-1)*per_word + i (mod n_feat)."""
    slots = [(r, j) for r in range(H_MB) for j in range(N_ENTRY)]
    assert N_CLASS * per_word <= len(slots)
    out = []
    for t, name in enumerate(names):
        a = _empty(W_MB * H_MB)
        ini = _init(H_MB)
        for k in range(N_CLASS):
            for i in range(per_word):
                r, j = slots[k * per_word + i]
                m = _mb(j, r)
                px, py = j * MB, r * MB
                if t == 0:
                    x0, y0 = feat_xy(2 * i % n_feat)
                    a["mv0"][m] = (x0 - px, y0 - py)
                    a["e0"][m] = j
                    f1 = (2 * i + 1) % n_feat
                    ini["w0"][r, j] = rng.normal(0, 4)
                    ini["o0"][r, j] = ini["o1"][r, j] = 64.0
                else:
                    a["mv0"][m] = (0, 0)
                    a["e0"][m] = 0
                    ini["w0"][r, 0] = 32.0
                    f1 = (2 * per_word + (t - 1) * per_word + i) % n_feat
                x1, y1 = feat_xy(f1)
                a["mv1"][m] = (x1 - px, y1 - py)
                a["e1"][m] = j
                ini["w1"][r, j] = rng.normal(0, 4)
                a["active"][m] = True
        L = Layer(name=name, ref0=feat_pic if t == 0 else names[t - 1], ref1=feat_pic, **a)
        L.init = ini
        out.append(L)
    regions = [np.array([_mb(slots[k * per_word + i][1], slots[k * per_word + i][0]) for i in range(per_word)])
               for k in range(N_CLASS)]
    return out, regions


def graph_v1(seed: int = 0) -> Graph:
    """v1: keeps two time positions to the readout (review 2026-12-24: v0 averages time away before it).
    22 convolution layers as v0, time pooling 7 -> 4 -> 2 block columns, so 180 features (30 channels x 2 time
    halves x 3 frequency blocks); 8 readout layers, 21 chains per word spread over all 16 rows, each chain reading
    2 + 7 features: 189 weighted reads per word (the last 9 repeat features)."""
    rng = np.random.default_rng(seed)
    layers = conv_stack(22, rng)
    layers.append(pool_layer("p1", layers[-1].name, 4, 7))
    layers.append(pool_layer("p2", "p1", 2, 4))

    def feat_xy(f):            # f = c * 6 + time block * 3 + frequency block
        c, rem = divmod(f, 2 * TH)
        tb, b = divmod(rem, TH)
        ox, oy = _tile_origin(c)
        return ox + tb * MB, oy + b * MB

    names = [f"r{t}" for t in range(1, 9)]
    ro, regions = spread_readout(names, "p2", feat_xy, C * 2 * TH, 21, rng)
    layers.extend(ro)
    g = Graph(name="v1", W=W_MB * MB, H=H_MB * MB, layers=layers, in_x0=0, in_y0=0, pad_x=PAD_X, pad_y=PAD_Y,
              regions=regions, notes="kws_graph.py graph_v1 docstring")
    assert len(layers) == 32
    return g


GRAPHS = {"v0": graph_v0, "v1": graph_v1}


if __name__ == "__main__":
    import kws_carrier as kc
    for name, fn in GRAPHS.items():
        g = fn()
        kc.check_graph(g)
        per_layer = [2 * (len(a) + len(b)) for a, b in kc.used_entries(g)]
        print(f"graph {g.name}: {len(g.layers)} B-frames, canvas {g.W}x{g.H}, parameters in use "
              f"{kc.parameter_count(g)}, region MBs per word {[len(r) for r in g.regions][:1]}")
        print("  per layer:", per_layer)
