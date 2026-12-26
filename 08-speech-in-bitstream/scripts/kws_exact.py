"""Stage 3, section 6: clips through the compiled stream, every frame compared with the simulator.

Many clips go into one stream: SPS/PPS, then per clip an I_PCM IDR (its input canvas) followed by the same saved
B-frames (the receiver builds the stream; a new IDR resets the DPB, team chat 69/72). Decoders:
  sw     FFmpeg's software H.264 decoder, one thread
  cuvid  NVDEC through h264_cuvid with -fps_mode passthrough
  cuda   NVDEC through -hwaccel cuda -threads 4, accepted only when the log shows it ran on the GPU (no silent
         CPU fallback, team chat 148)
The GPU decoders refuse when the card lease (local.json: card_lease) says the card is held. The test parts need --open-test.
A run that compared fewer frames than clips x frames per clip is a failure, not a pass: --chunk must be positive,
the input non-empty, and the report gives the decoder runs and the frames compared (the outside review of f06a7a9).
Every frame is compared, also after a clip's first mismatch; the report counts the differing frames too (the outside
review of 3d5a564: the comparison had stopped at a clip's first mismatch while the count went on).

Usage: python scripts/kws_exact.py --ckpt RUN/best.pt --feats DIR --part val --decoder sw [--limit N] --out FILE
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kws_carrier as kc  # noqa: E402
import kws_graph  # noqa: E402
import conf  # noqa: E402
card_holder = conf.card_holder

# sw and cuvid run with -v error and must print nothing; cuda needs the verbose log for the GPU gate
DECODERS = {"sw": (["-threads", "1"], []),
            "cuvid": (["-c:v", "h264_cuvid"], ["-fps_mode", "passthrough"]),
            "cuda": (["-hwaccel", "cuda", "-threads", str(conf.S["exact"]["nvdec_threads"])], [])}


def decode(stream: bytes, W: int, H: int, decoder: str):
    pre, post = DECODERS[decoder]
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "s.h264"
        p.write_bytes(stream)
        r = subprocess.run(["ffmpeg", "-v", "verbose" if decoder == "cuda" else "error", *pre, "-i", str(p), *post,
                            "-f", "rawvideo",
                            "-pix_fmt", "gray", "-"], capture_output=True)
    se = r.stderr.decode("utf-8", "replace")
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg {decoder} exit {r.returncode}: {se[-400:]}")
    if decoder != "cuda" and se.strip():
        raise RuntimeError(f"ffmpeg {decoder} printed errors: {se[-400:]}")
    if decoder == "cuda":
        if "Failed setup for format cuda" in se or "CUDA_ERROR" in se or not (
                "pix_fmt: cuda" in se and "NVDEC capabilities" in se):
            raise RuntimeError("-hwaccel cuda did not run on the GPU (silent CPU fallback or no NVDEC in the log)")
    buf = np.frombuffer(r.stdout, np.uint8)
    assert buf.size % (W * H) == 0
    return buf.reshape(-1, H, W)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--part", default="val", choices=["train", "val", "test", "test_full"])
    ap.add_argument("--decoder", default="sw", choices=sorted(DECODERS))
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (0 = all)")
    ap.add_argument("--chunk", type=int, default=conf.S["exact"]["clips_per_stream"], help="clips per stream")
    ap.add_argument("--out", required=True)
    ap.add_argument("--open-test", action="store_true")
    a = ap.parse_args()
    if a.chunk <= 0 or a.limit < 0:
        raise SystemExit(f"refused: --chunk must be positive and --limit not negative (got {a.chunk}, {a.limit})")
    if a.part.startswith("test") and not a.open_test:
        raise SystemExit("refused: the test part is read once, in the final step; pass --open-test")
    if a.decoder != "sw":
        holder = card_holder()
        if holder:
            raise SystemExit(f"refused: the GPU card is held ({holder}); nothing was run")

    ck = torch.load(a.ckpt, map_location="cpu")
    g = kws_graph.GRAPHS[ck["graph"]](seed=ck["seed"])
    model = kc.Carrier(g)
    model.load_state_dict(ck["state"])
    tables = model.int_tables()
    for k, v in tables.items():
        assert np.array_equal(v, ck["tables"][k].cpu().numpy()), f"table {k} differs from the checkpoint"
    bframes, _ = kc.compile_plan(g, tables)
    header = kc.stream_header(g)
    x = np.load(pathlib.Path(a.feats) / f"{a.part}_x.npy")
    if a.limit:
        x = x[:a.limit]
    if len(x) == 0:
        raise SystemExit(f"refused: no clips in {a.part}_x.npy; nothing was compared")
    n_frames = len(g.layers) + 1
    bad = []
    streams = compared = 0
    for i in range(0, len(x), a.chunk):
        xb = torch.from_numpy(x[i:i + a.chunk])
        canv = kc.input_canvas(g, xb)
        stream = bytearray(header)
        sims = []
        for j in range(len(xb)):
            c = canv[j].reshape(g.H, g.W).numpy().astype(np.uint8)
            stream += kc.idr_bytes(c) + bframes
            sims.append(model.frames_int(canv[j:j + 1]))
        dec = decode(bytes(stream), g.W, g.H, a.decoder)
        streams += 1
        if dec.shape[0] != len(xb) * n_frames:
            raise RuntimeError(f"{dec.shape[0]} frames decoded, {len(xb) * n_frames} expected")
        for j, sim in enumerate(sims):
            differ = []
            for f in range(n_frames):         # every frame is compared, also after a mismatch
                equal = np.array_equal(dec[j * n_frames + f], sim[f])
                compared += 1
                if not equal:
                    differ.append(f)
            if differ:
                bad.append({"clip": i + j, "frame": differ[0], "frames_differing": len(differ)})
        print(f"{min(i + a.chunk, len(x))}/{len(x)} clips, mismatching clips so far {len(bad)}", flush=True)
    if compared != len(x) * n_frames:
        raise SystemExit(f"refused: {compared} frames compared, {len(x)} clips x {n_frames} expected; not a check")
    res = {"ckpt": a.ckpt, "part": a.part, "decoder": a.decoder, "clips": len(x), "frames_per_clip": n_frames,
           "decoder_runs": streams, "frames_compared": compared,
           "mismatching_clips": len(bad), "mismatching_frames": sum(b["frames_differing"] for b in bad),
           "first_mismatches": bad[:20], "bframes_bytes": len(bframes)}
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"{a.decoder}: {len(x) - len(bad)}/{len(x)} clips bit-exact on all {n_frames} frames "
          f"({streams} decoder runs, {compared} frames compared)")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
