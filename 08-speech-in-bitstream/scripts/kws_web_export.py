"""Stage 3, section 6, the Chrome sample: the streams and reference frame hashes for the decoder page phone_kws/.

For each checkpoint: a sample of the part's clips (every k-th clip from the first, k = clips // n, so n of them; n is
web_check.clips for the desktop and web_check.phone_clips for a phone, whose page is served from a host with a per-file
size limit), one stream built as kws_exact.py builds its streams (SPS/PPS, then per clip an I_PCM IDR
followed by the saved B-frames), and the sha256 of every frame the simulator gives (luma, H x W, uint8), clip-major,
input frame first. Before anything is written the stream is decoded with FFmpeg's software decoder and every frame
hash is compared: a reference the page uses has already matched a real decoder. No label is read; the test parts
need --open-test. Written to --out: <name>.h264 and <name>.json for each checkpoint (name = <graph>_seed<N>; two
checkpoints with one name are refused before anything is built, the outside review of 0338ca2: v0 and v1 of one seed
had overwritten each other) and streams.json, the list the page reads. The streams are large and not committed; this script rebuilds them.

Usage: python scripts/kws_web_export.py --ckpt RUN/best.pt [RUN/best.pt ...] --feats DIR --part test --open-test
         --for desktop --out phone_kws
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kws_carrier as kc  # noqa: E402
import kws_graph  # noqa: E402
import kws_exact  # noqa: E402
import conf  # noqa: E402


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def export(ckpt: str, x: np.ndarray, idx: np.ndarray):
    ck = torch.load(ckpt, map_location="cpu")
    g = kws_graph.GRAPHS[ck["graph"]](seed=ck["seed"])
    model = kc.Carrier(g)
    model.load_state_dict(ck["state"])
    tables = model.int_tables()
    for k, v in tables.items():
        assert np.array_equal(v, ck["tables"][k].cpu().numpy()), f"table {k} differs from the checkpoint"
    bframes, _ = kc.compile_plan(g, tables)
    canv = kc.input_canvas(g, torch.from_numpy(x[idx]))
    stream = bytearray(kc.stream_header(g))
    ref = []
    for j in range(len(idx)):
        c = canv[j].reshape(g.H, g.W).numpy().astype(np.uint8)
        stream += kc.idr_bytes(c) + bframes
        ref += [sha(f.tobytes()) for f in model.frames_int(canv[j:j + 1])]
    n_frames = len(g.layers) + 1
    if len(ref) != len(idx) * n_frames:
        raise SystemExit(f"refused: {len(ref)} reference frames, {len(idx)} clips x {n_frames} expected")
    dec = kws_exact.decode(bytes(stream), g.W, g.H, "sw")
    got = [sha(np.ascontiguousarray(f).tobytes()) for f in dec]
    if got != ref:
        differ = sum(a != b for a, b in zip(got, ref)) + abs(len(got) - len(ref))
        raise SystemExit(f"refused: FFmpeg software gave {len(got)} frames, {differ} differ from the simulator; "
                         "nothing was written")
    return ck["seed"], bytes(stream), {"graph": ck["graph"], "seed": ck["seed"], "W": g.W, "H": g.H,
                                       "frames_per_clip": n_frames, "clips": idx.tolist(),
                                       "stream_sha256": sha(bytes(stream)), "frame_sha256": ref}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, nargs="+")
    ap.add_argument("--feats", required=True)
    ap.add_argument("--part", required=True, choices=["val", "test", "test_full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--for", dest="target", required=True, choices=["desktop", "phone"])
    ap.add_argument("--open-test", action="store_true")
    a = ap.parse_args()
    if a.part.startswith("test") and not a.open_test:
        raise SystemExit("refused: the test part is read once, in the final step; pass --open-test")
    out = pathlib.Path(a.out)
    if (out / "streams.json").exists():
        raise SystemExit(f"refused: {out.name}/streams.json exists; an export goes into a folder without one")
    xp = pathlib.Path(a.feats) / f"{a.part}_x.npy"
    x = np.load(xp)
    n = conf.S["web_check"]["clips" if a.target == "desktop" else "phone_clips"]
    if len(x) < n:
        raise SystemExit(f"refused: {len(x)} clips in {xp.name}, the sample needs {n}")
    idx = np.arange(n) * (len(x) // n)
    print(f"{a.part}: {len(x)} clips, x array sha256 {sha(np.ascontiguousarray(x).tobytes())} (as its meta file); sample: {n} clips, every "
          f"{len(x) // n}th from 0, sha256 of the indices {sha(idx.astype(np.int64).tobytes())}", flush=True)
    names = []
    for ckpt in a.ckpt:
        ck = torch.load(ckpt, map_location="cpu")
        names.append(f"{ck['graph']}_seed{ck['seed']}")
    if len(set(names)) != len(names):
        raise SystemExit(f"refused: two checkpoints share a stream name ({', '.join(names)}); nothing was written")
    made = []
    for ckpt, name in zip(a.ckpt, names):
        seed, stream, rec = export(ckpt, x, idx)
        rec.update(part=a.part, ckpt_sha256=sha(pathlib.Path(ckpt).read_bytes()))
        made.append((name, stream, rec))
        print(f"{name}: ckpt sha256 {rec['ckpt_sha256']}, stream {len(stream)} bytes sha256 "
              f"{rec['stream_sha256']}, {len(rec['frame_sha256'])} frames, FFmpeg software equal on all", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, stream, rec in made:
        (out / f"{name}.h264").write_bytes(stream)
        (out / f"{name}.json").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    (out / "streams.json").write_text(json.dumps({"part": a.part, "for": a.target, "streams": [m[0] for m in made]}) + "\n",
                                      encoding="utf-8")
    print(f"written: {', '.join(m[0] for m in made)} and streams.json")


if __name__ == "__main__":
    main()
