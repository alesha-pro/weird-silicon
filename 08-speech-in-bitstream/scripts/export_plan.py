"""Export the network of 01-silicon-bframe as a plain plan (JSON) and check it against the decoder.

The plan is what each B-frame computes, per output tile: two source pictures from the DPB, a pixel shift for each
(the motion vector, which also moves between tiles) and the weights and offsets from the stream's pred_weight_table.
Weights and offsets are read from the bitstream itself; the graph (which picture, which tile, which shift) comes from
build_resnet32_graph in silicon_resnet32.py. A numpy simulator runs the plan on the decoded frame 0 and every frame it
produces must equal the software decoder's frame byte for byte, or the script exits 1.

Usage: python scripts/export_plan.py STREAM.h264 OUT.json
"""
import hashlib
import json
import pathlib
import subprocess
import sys
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent.parent / "01-silicon-bframe"
sys.path.insert(0, str(SRC))
sys.dont_write_bytecode = True

# silicon_resnet32 imports torch only for the trainer; the graph builder does not need it.
torch = types.ModuleType("torch")
torch.nn = types.ModuleType("torch.nn")
torch.nn.Module = object
torch.nn.functional = types.ModuleType("torch.nn.functional")
torch.Tensor = object
for name, mod in (("torch", torch), ("torch.nn", torch.nn), ("torch.nn.functional", torch.nn.functional)):
    sys.modules.setdefault(name, mod)

from silicon_resnet32 import C, build_resnet32_graph  # noqa: E402
from audit_zero_residual import BitReader, ebsp_to_rbsp, split_annex_b  # noqa: E402

GX, GY = 6, 2


def stream_weights(data: bytes):
    """Per B-slice: list of (w, o) for L0 and for L1, in list order. Mirrors audit_zero_residual's parse."""
    sps = pps = None
    out = []
    for nal in split_annex_b(data):
        nal_type = nal[0] & 31
        ref_idc = (nal[0] >> 5) & 3
        br = BitReader(ebsp_to_rbsp(nal[1:]))
        if nal_type == 7:
            profile = br.read_bits(8); br.read_bits(8); br.read_bits(8); br.read_ue()
            assert profile == 77, profile
            fn_bits = br.read_ue() + 4
            poc_type = br.read_ue()
            assert poc_type == 0
            poc_bits = br.read_ue() + 4
            sps = {"fn": fn_bits, "poc": poc_bits}
        elif nal_type == 8:
            br.read_ue(); br.read_ue(); br.read_bit(); br.read_bit()
            assert br.read_ue() == 0  # slice groups
            pps = {"l0": br.read_ue() + 1, "l1": br.read_ue() + 1}
        elif nal_type == 1:
            br.read_ue(); assert br.read_ue() % 5 == 1; br.read_ue()
            br.read_bits(sps["fn"]); br.read_bits(sps["poc"]); br.read_bit()
            if br.read_bit():
                n0, n1 = br.read_ue() + 1, br.read_ue() + 1
            else:
                n0, n1 = pps["l0"], pps["l1"]
            for _ in range(2):
                if br.read_bit():
                    while br.read_ue() != 3:
                        br.read_ue()
            lwd = br.read_ue(); br.read_ue()
            lists = []
            for n in (n0, n1):
                ent = []
                for _ in range(n):
                    assert br.read_bit() == 1
                    ent.append((br.read_se(), br.read_se()))
                    assert br.read_bit() == 0
                lists.append(ent)
            out.append({"lwd": lwd, "l0": lists[0], "l1": lists[1], "ref": ref_idc != 0})
    return out


def decode_gray(path: str, w: int, h: int) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         check=True, capture_output=True).stdout
    assert len(raw) % (w * h) == 0
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def build_plan(stream: bytes, w: int, h: int):
    tile_w, tile_h = w // GX, h // GY
    ops = build_resnet32_graph()
    slices = stream_weights(stream)
    assert len(slices) == len(ops) == 32, (len(slices), len(ops))
    names = {"F0": 0}
    plan = []
    for i, (op, sl) in enumerate(zip(ops, slices)):
        assert sl["lwd"] == 4 and len(sl["l0"]) == len(sl["l1"]) == C
        chans = []
        for c in range(C):
            dtx, dty = c % GX, c // GX
            s0, s1 = op.src_ch0[c], op.src_ch1[c]
            sx0 = (s0 % GX - dtx) * tile_w + op.dx0[c]; sy0 = (s0 // GX - dty) * tile_h + op.dy0[c]
            sx1 = (s1 % GX - dtx) * tile_w + op.dx1[c]; sy1 = (s1 // GX - dty) * tile_h + op.dy1[c]
            (w0, o0), (w1, o1) = sl["l0"][c], sl["l1"][c]
            chans.append([sx0, sy0, w0, o0, sx1, sy1, w1, o1])
        plan.append({"name": op.name, "r0": names[op.ref0_name], "r1": names[op.ref1_name], "ch": chans})
        names[op.name] = i + 1
    return {"W": w, "H": h, "TW": tile_w, "TH": tile_h, "GX": GX, "GY": GY, "lwd": 4, "ops": plan}


def simulate(plan, f0: np.ndarray):
    W, H, TW, TH = plan["W"], plan["H"], plan["TW"], plan["TH"]
    frames = [f0.astype(np.int32)]
    ys, xs = np.mgrid[0:TH, 0:TW]
    for op in plan["ops"]:
        out = np.zeros((H, W), np.int32)
        A, B = frames[op["r0"]], frames[op["r1"]]
        for c, (sx0, sy0, w0, o0, sx1, sy1, w1, o1) in enumerate(op["ch"]):
            ty, tx = (c // plan["GX"]) * TH, (c % plan["GX"]) * TW
            p0 = A[np.clip(ys + ty + sy0, 0, H - 1), np.clip(xs + tx + sx0, 0, W - 1)]
            p1 = B[np.clip(ys + ty + sy1, 0, H - 1), np.clip(xs + tx + sx1, 0, W - 1)]
            v = ((p0 * w0 + p1 * w1 + 16) >> 5) + ((o0 + o1 + 1) >> 1)
            out[ty:ty + TH, tx:tx + TW] = np.clip(v, 0, 255)
        frames.append(out)
    return [f.astype(np.uint8) for f in frames]


def main():
    stream_path, out_path = sys.argv[1], sys.argv[2]
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", stream_path], check=True, capture_output=True, text=True).stdout.strip()
    w, h = map(int, probe.split(","))
    data = pathlib.Path(stream_path).read_bytes()
    plan = build_plan(data, w, h)
    dec = decode_gray(stream_path, w, h)
    sim = simulate(plan, dec[0])
    bad = [k for k in range(len(dec)) if not np.array_equal(dec[k], sim[k])]
    md5 = [hashlib.md5(f.tobytes()).hexdigest() for f in sim]
    sha = [hashlib.sha256(f.tobytes()).hexdigest() for f in sim]
    plan["stream_sha256"] = hashlib.sha256(data).hexdigest()
    plan["frame_sha256"] = sha
    pathlib.Path(out_path).write_text(json.dumps(plan, separators=(",", ":")))
    print(f"frames decoded {len(dec)}, simulated {len(sim)}, differing {len(bad)} {bad[:5]}")
    print(f"frame 0 md5 {md5[0]}  frame 32 md5 {md5[-1]}")
    sys.exit(1 if bad or len(dec) != len(sim) else 0)


if __name__ == "__main__":
    main()
