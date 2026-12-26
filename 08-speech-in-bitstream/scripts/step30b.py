"""Stage 3, step 3.0b: the gaps the reviewers found in step 3.0 (team chat 146, 148; Mike 147 variant A).

Step 3.0 proved decoders parse 16 entries per list, 16 slices per frame and a per-macroblock ref_idx, but
(1) all 16 slices carried the SAME weight table, so it did not prove a distinct pred_weight_table per slice is
honoured -- the ×slices factor the ~32,000-parameter budget rests on; (2) its weights saturated 2/3 of the pixels,
with no negative weights and no motion; (3) its -hwaccel cuda run actually failed (CUDA_ERROR_INVALID_VALUE) and
fell back to the CPU, recorded as "ok" because only the hash was checked. This run fixes all three: a DIFFERENT
table in every slice, weights that keep most pixels off the clip, non-zero motion vectors, log2_weight_denom 5,
max_num_ref_frames 8, and a decoder check that rejects a silent CPU fallback. It does NOT add negative weights:
all 512 weights are 4..46 (team chat 168); negative weights are covered by the stage 1 streams.

Usage: python scripts/step30b.py OUTDIR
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

W, H = 256, 256
MBW, MBH = W // 16, H // 16
N_ENTRY, LWD = 16, 5           # denom 2^5 = 32; B_Bi scales by >> (LWD+1) = >> 6, so w0+w1 ~ 64 is unit gain


def md5(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def run_ffmpeg(pre, post, path):
    r = subprocess.run(["ffmpeg", "-v", "verbose", *pre, "-i", str(path), *post,
                        "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True)
    return r.returncode, r.stdout, r.stderr.decode("utf-8", "replace")


def main():
    out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3031)
    y = np.tile(np.arange(W, dtype=np.uint8), (H, 1))
    sps = encode_sps(W, H, max_num_ref_frames=8)
    pps = encode_pps()
    idr = encode_idr_ipcm(y, long_term_ref=True)

    # A DIFFERENT 16-entry weight table in every slice. Weights sum near 64 (unit gain at LWD 5), with spread
    # (all non-negative: 4..46, no weight below zero; team chat 168), so outputs vary without saturating; offsets small; one list's entries alias the IDR 16  times.
    def table(row):
        l0, l1 = [], []
        for k in range(N_ENTRY):
            base = 32 + ((row * 5 + k * 3) % 21) - 10          # 22..42
            w0 = int(base + (-18 if (k + row) % 4 == 0 else (k % 7) - 3))  # L0: 4..45, never negative
            w1 = int(64 - base + ((row * 2 + k) % 9) - 4)            # L1: 21..46 (team chat 172)
            w0 = max(-48, min(48, w0)); w1 = max(-48, min(48, w1))
            o = int(((row * 3 + k * 7) % 21) - 10)             # -10..10
            l0.append(RefEntry(True, 0, w0, o)); l1.append(RefEntry(True, 0, w1, -o))
        return l0, l1

    slices = []
    for row in range(MBH):
        l0, l1 = table(row)
        r0 = ((np.arange(MBW) + row) % N_ENTRY).astype(np.int32)
        r1 = ((np.arange(MBW) * 3 + 2 * row) % N_ENTRY).astype(np.int32)
        # non-zero integer-pel motion (mv units are quarter-pel; multiples of 4 = whole pixels)
        mv0 = np.stack([(((np.arange(MBW) + row) % 3) - 1) * 4, np.zeros(MBW, int)], 1).astype(np.int32)
        mv1 = np.stack([np.zeros(MBW, int), (((np.arange(MBW) * 2 + row) % 3) - 1) * 4], 1).astype(np.int32)
        slices.append(BSliceSpec(first_mb=row * MBW, num_mbs=MBW, log2_weight_denom=LWD,
                                 l0_refs=l0, l1_refs=l1, mb_modes=np.full(MBW, 3, np.int32),
                                 ref_idx_l0=r0, ref_idx_l1=r1, mv_l0=mv0, mv_l1=mv1))

    bframe = encode_b_frame(W, H, frame_num=1, poc_lsb=2, slices=slices, is_ref=False)
    stream = sps + pps + idr + bframe
    (out / "step30b.h264").write_bytes(stream)
    sim = sim_b_frame(W, H, slices, {}, {0: y.astype(np.int32)})
    sim_md5 = md5(sim); sim_sha = hashlib.sha256(np.ascontiguousarray(sim).tobytes()).hexdigest()
    sat = int((sim == 0).sum() + (sim == 255).sum())
    tables_distinct = len({tuple((e.weight, e.offset) for e in table(r)[0]) for r in range(MBH)})

    res = {"W": W, "H": H, "entries": N_ENTRY, "slices": MBH, "lwd": LWD,
           "stream_sha256": hashlib.sha256(stream).hexdigest(), "sim_md5": sim_md5, "sim_bframe_sha256": sim_sha,
           "distinct_slice_tables": tables_distinct, "saturated_pixels_pct": round(100 * sat / (W * H), 1),
           "distinct_16x16_blocks": len({md5(sim[r*16:(r+1)*16, c*16:(c+1)*16]) for r in range(MBH) for c in range(MBW)}),
           "decoders": {}}

    def decode(pre, post):
        rc, so, se = run_ffmpeg(pre, post, out / "step30b.h264")
        if rc != 0:
            return {"ok": False, "reason": "ffmpeg exit " + str(rc), "stderr": se[-300:], "_se": se}
        buf = np.frombuffer(so, np.uint8)
        if buf.size % (W * H):
            return {"ok": False, "reason": f"size {buf.size}", "stderr": se[-200:]}
        frames = buf.reshape(-1, H, W)
        bf = frames[-1]; match = md5(bf) == sim_md5 and frames.shape[0] == 2
        return {"frames": int(frames.shape[0]), "bframe_md5": md5(bf), "match": bool(match), "stderr_tail": se[-220:], "_se": se}

    # software
    res["decoders"]["ffmpeg_sw"] = decode([], []); res["decoders"]["ffmpeg_sw"].pop("_se",None)
    # cuvid (its own decoder, explicit)
    res["decoders"]["nvdec_cuvid"] = decode(["-c:v", "h264_cuvid"], ["-fps_mode", "passthrough"]); res["decoders"]["nvdec_cuvid"].pop("_se",None)
    # hwaccel cuda -- must actually run on the GPU (no silent CPU fallback): -threads capped per Zcode team chat 148
    d = decode(["-hwaccel", "cuda", "-threads", "4"], [])
    se = d.pop("_se", "")
    bad = ("Failed setup for format cuda" in se) or ("CUDA_ERROR" in se)
    gpu = ("pix_fmt: cuda" in se) and ("NVDEC capabilities" in se)
    d["gpu_confirmed"] = bool(gpu and not bad); d["silent_cpu_fallback"] = bool(bad)
    d["ok"] = bool(d.get("match") and d["gpu_confirmed"])
    res["decoders"]["nvdec_cuda"] = d

    for name, dd in res["decoders"].items():
        tag = "OK" if dd.get("match") else "MISMATCH/FAIL"
        extra = ""
        if name == "nvdec_cuda":
            extra = f" gpu_confirmed={dd.get('gpu_confirmed')} silent_cpu_fallback={dd.get('silent_cpu_fallback')}"
        print(f"{name}: {tag} frames={dd.get('frames')} md5={str(dd.get('bframe_md5'))[:8]}{extra}", flush=True)
    print(f"sim sha256 {sim_sha[:12]}  distinct slice tables {tables_distinct}/{MBH}  "
          f"saturated {res['saturated_pixels_pct']}%  distinct blocks {res['distinct_16x16_blocks']}/{MBW*MBH}", flush=True)
    # gate: software is required; each NVDEC path is PASS, FAIL or (with --gpu-optional, when the path could not
    # run at all) SKIP. Any FAIL exits 1, so a failed check can never pass as a successful process.
    gpu_optional = "--gpu-optional" in sys.argv
    status = {}
    for name, dd in res["decoders"].items():
        ok = bool(dd.get("ok", dd.get("match")))
        ran = dd.get("frames") is not None
        status[name] = "PASS" if ok else ("SKIP" if (name != "ffmpeg_sw" and gpu_optional and not ran) else "FAIL")
    res["status"] = status
    (out / "step30b_result.json").write_text(json.dumps(res, indent=1))
    print("status:", status, flush=True)
    if any(v == "FAIL" for v in status.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
