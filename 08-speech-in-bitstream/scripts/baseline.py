#!/usr/bin/env python3
"""Step 1.1: reproduce the 01-silicon-bframe baseline and record frame hashes.

Never writes into 01-silicon-bframe/. All paths are relative to the worktree root.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import conf  # noqa: E402
SRC = Path(conf.S["upstream"]["codec_dir"])                              # relative to the repository root
RAW = conf.results_dir("raw").relative_to(ROOT)                          # found from this file, no folder name
EXPECTED_FRAMES = 33
GPU_TIMEOUT_S = 110
# Colleague's reference: MD5 of single gray planes, software h264 decoder.
REFERENCE_MD5 = {0: "74f8d89ef17ddf04594314d793e1847e", 32: "69250d1537f430a6b477a84008484332"}

commands = []


def run(cmd, timeout=None, text=True):
    """Run cmd from the worktree root and log it."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    shown = ["python" if c == sys.executable else str(c) for c in cmd]
    entry = {"cmd": " ".join(shown)}
    commands.append(entry)
    try:
        res = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env, timeout=timeout,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.TimeoutExpired:
        entry["exit_code"] = "TIMEOUT"
        return "TIMEOUT", b"" if not text else "", f"timeout after {timeout}s"
    entry["exit_code"] = res.returncode
    err = res.stderr.decode(errors="replace")
    out = res.stdout.decode(errors="replace") if text else res.stdout
    return res.returncode, out, err


def sha256_file(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def probe_size(stream):
    rc, out, err = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,pix_fmt", "-of", "json", stream])
    assert rc == 0, err
    return json.loads(out)["streams"][0]


def decode(stream, width, height, pre_input, timeout=None, post_input=()):
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", *pre_input, "-i", stream, *post_input,
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    rc, out, err = run(cmd, timeout=timeout, text=False)
    size = width * height
    result = {"exit_code": rc, "stderr": err.strip(), "bytes": len(out),
              "frame_count": len(out) // size, "trailing_bytes": len(out) % size}
    result["frames"] = [
        {"frame": i,
         "md5": hashlib.md5(out[i * size:(i + 1) * size]).hexdigest(),
         "sha256": hashlib.sha256(out[i * size:(i + 1) * size]).hexdigest()}
        for i in range(len(out) // size)
    ]
    return result


def run_demo(tag, hwaccel, extra, timeout=None):
    stream = RAW / f"nn_demo_{tag}.h264"
    png = RAW / f"denoised_{tag}.png"
    rc, out, err = run([sys.executable, "-B", SRC / "run_demo.py", "--hwaccel", hwaccel,
                        "--keep-stream", stream, "--output", png, *extra], timeout=timeout)
    rec = {"exit_code": rc, "stdout": out, "stderr": err,
           "verify_lines": [l for l in out.splitlines() if l.startswith("[verify]")]}
    if rc == 0:
        rec.update(stream=stream.as_posix(), stream_sha256=sha256_file(stream),
                   stream_bytes=(ROOT / stream).stat().st_size,
                   output_png=png.as_posix(), output_png_sha256=sha256_file(png))
    return rec, stream


def main():
    (ROOT / RAW).mkdir(parents=True, exist_ok=True)
    report = {"inputs": {
        "sample_noisy.png": sha256_file(SRC / "sample_noisy.png"),
        "static_nn.h264": sha256_file(SRC / "static_nn.h264"),
    }}

    demo, stream = run_demo("cpu", "none", ["--verify-bit-exact"])
    report["run_demo_cpu_verify_flag"] = demo
    assert demo["exit_code"] == 0, demo["stderr"]

    info = probe_size(stream)
    report["stream_info"] = info
    width, height = info["width"], info["height"]
    sw = decode(stream, width, height, [])
    assert sw["exit_code"] == 0, sw["stderr"]
    assert sw["frame_count"] == EXPECTED_FRAMES and sw["trailing_bytes"] == 0, sw["frame_count"]
    report["decode_software"] = sw

    report["reference_check"] = {
        str(k): {"expected_md5": v, "got_md5": sw["frames"][k]["md5"],
                 "result": "MATCH" if sw["frames"][k]["md5"] == v else "MISMATCH"}
        for k, v in REFERENCE_MD5.items()
    }

    rc, out, err = run([sys.executable, "-B", SRC / "audit_zero_residual.py",
                        (SRC / "static_nn.h264").as_posix()])
    report["audit_zero_residual"] = {"exit_code": rc, "stdout": out, "stderr": err}

    gpu = {}
    for name, pre in (("cuda", ["-hwaccel", "cuda"]), ("h264_cuvid", ["-c:v", "h264_cuvid"])):
        res = decode(stream, width, height, pre, timeout=GPU_TIMEOUT_S)
        differing = [a["frame"] for a, b in zip(res["frames"], sw["frames"])
                     if a["sha256"] != b["sha256"]]
        res["differing_frames_vs_software"] = differing
        res["all_frames_equal_software"] = (
            res["exit_code"] == 0 and res["frame_count"] == sw["frame_count"]
            and res["trailing_bytes"] == 0 and not differing)
        sw_index = {f["sha256"]: f["frame"] for f in sw["frames"]}
        res["software_index_of_each_frame"] = [sw_index.get(f["sha256"]) for f in res["frames"]]
        gpu[name] = res
        if res["exit_code"] == 0 and res["frame_count"] != sw["frame_count"]:
            # Diagnostic: is the count changed by the decoder or by ffmpeg's frame-rate sync?
            again = decode(stream, width, height, pre, timeout=GPU_TIMEOUT_S,
                           post_input=["-fps_mode", "passthrough"])
            again["all_frames_equal_software"] = (
                [f["sha256"] for f in again["frames"]] == [f["sha256"] for f in sw["frames"]])
            res["passthrough_diagnostic"] = again
    report["decode_gpu"] = gpu

    report["run_demo_cuda"], _ = run_demo("cuda", "cuda", ["--verify-bit-exact"],
                                          timeout=GPU_TIMEOUT_S)

    report["commands"] = commands
    path = ROOT / RAW / "baseline.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("inputs:", json.dumps(report["inputs"]))
    print("stream:", demo["stream_sha256"], demo["stream_bytes"], info)
    print("software frames:", sw["frame_count"])
    for k, v in report["reference_check"].items():
        print(f"frame {k}: md5={v['got_md5']} {v['result']}")
    for name, res in gpu.items():
        print(f"{name}: rc={res['exit_code']} frames={res['frame_count']} "
              f"all_equal={res['all_frames_equal_software']} differing={res['differing_frames_vs_software']} "
              f"stderr={res['stderr'][:500]!r}")
        print(f"{name}: software index of each frame: {res['software_index_of_each_frame']}")
        d = res.get("passthrough_diagnostic")
        if d:
            print(f"{name} -fps_mode passthrough: rc={d['exit_code']} frames={d['frame_count']} "
                  f"all_equal={d['all_frames_equal_software']}")
    for key in ("run_demo_cpu_verify_flag", "run_demo_cuda"):
        r = report[key]
        print(f"--- {key} rc={r['exit_code']}\n{r['stdout']}{r['stderr']}")
    print("--- audit rc=", rc)
    print(out + err)
    failed = [f"frame {k}" for k, v in report["reference_check"].items() if v["result"] != "MATCH"]
    if rc != 0:
        failed.append(f"audit_zero_residual exit {rc}")
    print("gate:", "FAIL " + ", ".join(failed) if failed else "PASS", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
