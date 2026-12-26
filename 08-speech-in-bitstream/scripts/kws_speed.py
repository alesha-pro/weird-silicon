"""Stage 3 speed check (PREREG-kws dated note 4): for each batch of settings.json speed_check.batches, in the float
and in the QAT forward, the time per training step, the clips per second, the peak GPU memory and the mean GPU load,
with --deterministic as the full runs will use. Real training features, the trainer's sampling and optimizer.
The rule of dated note 4 is applied at the end and printed; nothing is changed by this script.

Refuses a held card (local.json card_lease) and caps its memory like the trainer. Usage:
  python scripts/kws_speed.py --feats DIR --out FILE [--graph v0] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import threading
import time

import os

# deterministic algorithms on CUDA need a fixed cuBLAS workspace, set before torch is imported (the first
# speed check stopped on it); the same setting as kws_judge_b.py
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import conf  # noqa: E402
import kws_carrier as kc  # noqa: E402
import kws_graph  # noqa: E402

SC, T = conf.S["speed_check"], conf.S["train"]


def smi(query: str) -> str:
    r = subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"], capture_output=True,
                       text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


class LoadSampler(threading.Thread):
    """GPU load samples from nvidia-smi while the timed steps run."""
    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.is_set():
            s = smi("gpu=utilization.gpu")
            if s:
                self.samples.append(float(s.splitlines()[0]))
            self.stop.wait(0.25)


def measure(g, tx, ty, batch, mode, dev, cap_gb):
    torch.manual_seed(0)
    model = kc.Carrier(g).to(dev)
    opt = torch.optim.Adam([{"params": [model.w0, model.o0, model.w1, model.o1], "lr": T["lr_float"]},
                            {"params": [model.log_scale], "lr": T["lr_scale"]}])
    n_pix = float(model.mask.sum(1).max())
    counts = torch.bincount(ty, minlength=len(conf.CLASSES))
    order = torch.argsort(ty)
    start = torch.cumsum(counts, 0) - counts

    def step():
        cls = torch.randint(0, len(conf.CLASSES), (batch,), device=dev)
        pick = order[start[cls] + (torch.rand(batch, device=dev) * counts[cls]).long()]
        scores = model(kc.input_canvas(g, tx[pick]), mode=mode)
        logits = (scores - scores.mean(1, keepdim=True)) / (255.0 * n_pix) * torch.exp(model.log_scale)
        loss = F.cross_entropy(logits, ty[pick])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(SC["warmup_steps"]):
            step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        sampler = LoadSampler() if dev.type == "cuda" else None
        if sampler:
            sampler.start()
        t0 = time.perf_counter()
        for _ in range(SC["timed_steps"]):
            step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / SC["timed_steps"]
        if sampler:
            sampler.stop.set()
            sampler.join()
        peak = torch.cuda.max_memory_allocated() / conf.GIB if dev.type == "cuda" else None
        load = float(np.mean(sampler.samples)) if sampler and sampler.samples else None
        return {"batch": batch, "mode": mode, "sec_per_step": dt, "clips_per_sec": batch / dt, "peak_gb": peak,
                "within_cap": peak is None or peak <= cap_gb, "gpu_load_mean_pct": load, "error": None}
    except torch.cuda.OutOfMemoryError as e:
        return {"batch": batch, "mode": mode, "error": f"out of memory: {str(e).splitlines()[0][:120]}",
                "within_cap": False}
    finally:
        del model, opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def decide(rows):
    """dated note 4: the big batch only if it is at least min_speedup times faster in clips per second in both
    forwards and stays within the memory cap."""
    get = {(r["batch"], r["mode"]): r for r in rows}
    small, big = SC["batches"][0], SC["big_batch"]
    out = {"rule": f"batch {big} with {SC['big_batch_steps_float']} + {SC['big_batch_steps_qat']} steps only if "
                   f"clips/s at {big} >= {SC['min_speedup']} x clips/s at {small} in float and QAT and within the cap"}
    ok = True
    for mode in ("float", "qat"):
        a, b = get.get((small, mode)), get.get((big, mode))
        if not a or not b or a.get("error") or b.get("error"):
            ok = False
            out[f"speedup_{mode}"] = None
            continue
        s = b["clips_per_sec"] / a["clips_per_sec"]
        out[f"speedup_{mode}"] = s
        ok = ok and s >= SC["min_speedup"] and b["within_cap"]
    out["choice"] = (f"batch {big}, {SC['big_batch_steps_float']} + {SC['big_batch_steps_qat']} steps" if ok else
                     f"batch {small}, {T['steps_float']} + {T['steps_qat']} steps (unchanged)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--graph", default="v0", choices=sorted(kws_graph.GRAPHS))
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--limit-batches", type=int, nargs="*", help="measure only these batches (a CPU smoke test)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    cap_gb = None
    before = {}
    if dev.type == "cuda":
        holder = conf.card_holder()
        if holder:
            raise SystemExit(f"refused: the GPU card is held ({holder}); nothing was run")
        torch.cuda.set_per_process_memory_fraction(T["gpu_frac"], 0)
        cap_gb = T["gpu_frac"] * torch.cuda.get_device_properties(0).total_memory / conf.GIB
        before = {"processes_on_card": smi("compute-apps=pid,process_name,used_memory").splitlines(),
                  "gpu_load_pct": smi("gpu=utilization.gpu"), "memory_used_mb": smi("gpu=memory.used")}
        print(f"card before the check: {before}", flush=True)
    torch.use_deterministic_algorithms(True)
    fd = pathlib.Path(a.feats)
    tx = torch.from_numpy(np.load(fd / "train_x.npy")).to(dev)
    ty = torch.from_numpy(np.load(fd / "train_y.npy")).to(dev)
    g = kws_graph.GRAPHS[a.graph](seed=0)
    rows = []
    for batch in (a.limit_batches or SC["batches"]):
        for mode in ("float", "qat"):
            r = measure(g, tx, ty, batch, mode, dev, cap_gb if cap_gb is not None else float("inf"))
            rows.append(r)
            print(json.dumps(r), flush=True)
    res = {"graph": a.graph, "device": a.device, "deterministic": True, "cap_gb": cap_gb, "card_before": before,
           "warmup_steps": SC["warmup_steps"], "timed_steps": SC["timed_steps"], "rows": rows, "decision": decide(rows)}
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print("decision:", json.dumps(res["decision"]), flush=True)


if __name__ == "__main__":
    main()
