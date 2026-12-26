"""Stage 3, step 3.0: does a stock decoder honour position-dependent weights, bit-exactly?

The question (PREREG-kws.md section 3): upstream uses 1,152 parameters (one weight pair per channel tile). A
classifier needs weights that depend on position. H.264 allows it inside a slice: up to 16 entries per reference
list (frame pictures), the weight table in each slice header, and each macroblock choosing its own ref_idx. This
builds one B-frame that uses all three at once -- 16 L0 and 16 L1 entries, all aliasing the single IDR with distinct
weights, many slices per frame, and a different ref_idx per macroblock -- and checks that the decoders reproduce the
pure-Python simulator byte for byte. No training, no data.

Usage: python scripts/step30.py OUTDIR
Writes OUTDIR/step30.h264 and OUTDIR/step30_result.json; prints a one-line verdict per decoder.
"""
import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "01-silicon-bframe"))
sys.dont_write_bytecode = True
from h264_codec import (BSliceSpec, RefEntry, encode_b_frame, encode_idr_ipcm,  # noqa: E402
                        encode_pps, encode_sps, sim_b_frame)

W, H = 256, 256          # 16 x 16 macroblocks
MBW, MBH = W // 16, H // 16
N_ENTRY = 16             # entries per reference list (the frame-picture limit)
LWD = 4


def md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def decode_gray(pre, post, path, frames_expected):
    raw = subprocess.run(["ffmpeg", "-v", "error", *pre, "-i", str(path), *post, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True)
    if raw.returncode != 0:
        return None, raw.stderr.decode("utf-8", "replace")[:400]
    buf = np.frombuffer(raw.stdout, np.uint8)
    if buf.size % (W * H):
        return None, f"size {buf.size} not a multiple of {W*H}"
    return buf.reshape(-1, H, W), raw.stderr.decode("utf-8", "replace")[:400]


def main():
    out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    # IDR content: a ramp, so a wrong ref/weight shows up as a pixel difference.
    y = np.tile(np.arange(W, dtype=np.uint8), (H, 1))
    sps = encode_sps(W, H, max_num_ref_frames=16)
    pps = encode_pps()
    idr = encode_idr_ipcm(y, long_term_ref=True)

    # 16 entries in each list, all aliasing the one IDR (long-term id 0) with distinct weights and offsets.
    weights = [8 + 7 * k for k in range(N_ENTRY)]           # 8..113, all <= 127
    offsets = [(-40 + 5 * k) for k in range(N_ENTRY)]        # -40..35
    l0 = [RefEntry(True, 0, weights[k], offsets[k]) for k in range(N_ENTRY)]
    l1 = [RefEntry(True, 0, weights[(k + 8) % N_ENTRY], offsets[(k + 3) % N_ENTRY]) for k in range(N_ENTRY)]

    # One slice per macroblock row (16 slices in the frame); each macroblock picks its own ref_idx.
    slices = []
    rng = np.random.default_rng(3030)
    for row in range(MBH):
        first = row * MBW
        r0 = ((np.arange(MBW) + row) % N_ENTRY).astype(np.int32)
        r1 = rng.integers(0, N_ENTRY, size=MBW).astype(np.int32)
        slices.append(BSliceSpec(first_mb=first, num_mbs=MBW, log2_weight_denom=LWD,
                                 l0_refs=l0, l1_refs=l1,
                                 mb_modes=np.full(MBW, 3, np.int32),  # B_Bi_16x16: both lists
                                 ref_idx_l0=r0, ref_idx_l1=r1,
                                 mv_l0=np.zeros((MBW, 2), np.int32), mv_l1=np.zeros((MBW, 2), np.int32)))

    bframe = encode_b_frame(W, H, frame_num=1, poc_lsb=2, slices=slices, is_ref=False)
    stream = sps + pps + idr + bframe
    (out / "step30.h264").write_bytes(stream)

    sim = sim_b_frame(W, H, slices, short_term_dpb={}, long_term_dpb={0: y.astype(np.int32)})
    sim_md5 = md5(sim)

    decoders = {  # (pre-input args, post-input args)
        "ffmpeg_sw": ([], []),
        "nvdec_cuda": (["-hwaccel", "cuda"], []),
        "nvdec_cuvid": (["-c:v", "h264_cuvid"], ["-fps_mode", "passthrough"]),
    }
    res = {"W": W, "H": H, "entries_per_list": N_ENTRY, "slices_per_frame": MBH,
           "stream_sha256": hashlib.sha256(stream).hexdigest(), "sim_md5": sim_md5,
           "distinct_mb_outputs": int(len({md5(sim[r*16:(r+1)*16, c*16:(c+1)*16]) for r in range(MBH) for c in range(MBW)})),
           "decoders": {}}
    for name, (pre, post) in decoders.items():
        frames, err = decode_gray(pre, post, out / "step30.h264", 2)
        if frames is None:
            res["decoders"][name] = {"ok": False, "error": err}
            print(f"{name}: FAIL {err}", flush=True); continue
        # the B-frame is the last decoded picture
        bf = frames[-1]
        ok = md5(bf) == sim_md5 and frames.shape[0] == 2
        res["decoders"][name] = {"ok": bool(ok), "frames": int(frames.shape[0]), "bframe_md5": md5(bf),
                                 "warnings": err.strip()[:200]}
        print(f"{name}: {'OK' if ok else 'MISMATCH'} frames={frames.shape[0]} md5={md5(bf)[:8]} "
              f"{'warn=' + err.strip()[:80] if err.strip() else ''}", flush=True)
    (out / "step30_result.json").write_text(json.dumps(res, indent=1))
    print(f"sim: {sim_md5[:8]}, distinct 16x16 blocks: {res['distinct_mb_outputs']} of {MBW*MBH}", flush=True)


if __name__ == "__main__":
    main()
