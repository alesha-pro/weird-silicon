"""Stage 3: train a keyword-spotting graph for the carrier (PREREG-kws section 5), on training data, judged on the
balanced validation subset. The test part is never touched here.

Float warm-up, then QAT through the exact integer arithmetic (straight-through), cross-entropy on the 12 word
scores. Classes are drawn with equal probability (section 4). Validation uses the exact integer path (what the
decoder computes) with the plan's tie rule: a tie at the top counts as a wrong answer (section 7).

The card is shared: the script refuses to start when the card lease (local.json: card_lease) says it is held, checks
again at every evaluation and, if somebody took the card, saves a checkpoint and exits with code 3 (resume with
--resume). GPU memory is capped with --gpu-frac.

The arrays are read through kws_arrays.load_checked(): x must be the one its meta file records, built from the
committed manifest, and y the file the label audit checked against it (the outside reviews of f06a7a9 and 3d5a564;
kws_features.py checks the source clips, with --hashes required for train).

Usage: python scripts/kws_train.py --feats DIR --out DIR --graph v0 --seed 0
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import os

# deterministic algorithms on CUDA need a fixed cuBLAS workspace, set before torch is imported (the first
# speed check stopped on it); the same setting as kws_judge_b.py
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kws_arrays  # noqa: E402
import kws_carrier as kc  # noqa: E402
import kws_graph  # noqa: E402

import conf  # noqa: E402  (defaults and constants come from settings.json; the lease path from local.json)

CLASSES = conf.CLASSES
T = conf.S["train"]
card_holder = conf.card_holder


def accuracy_exact(model, g, x_u8, y, batch, mode="exact"):
    """balanced-subset accuracy with ties wrong; also the tie share and per-class accuracy."""
    preds, ties = [], []
    for i in range(0, len(y), batch):
        if mode == "noclip":     # exact Python integers: int64 could overflow without the limits (review of 0338ca2)
            s = model.scores_noclip(kc.input_canvas(g, x_u8[i:i + batch]))
            preds.append(torch.tensor([int(np.argmax(r)) for r in s], device=y.device))
            ties.append(torch.tensor([sum(v == max(r) for v in r) > 1 for r in s], device=y.device))
            continue
        s = model(kc.input_canvas(g, x_u8[i:i + batch]), mode=mode)
        top = s.max(1, keepdim=True).values
        n_top = (s == top).sum(1)
        preds.append(s.argmax(1))
        ties.append(n_top > 1)
    p, t = torch.cat(preds), torch.cat(ties)
    right = (p == y) & ~t
    per = [float(right[y == c].float().mean()) if (y == c).any() else None for c in range(len(CLASSES))]
    return {"acc": float(right.float().mean()), "tie_share": float(t.float().mean()),
            "acc_ties_by_class_order": float((p == y).float().mean()), "per_class": per}


def shift_time(x, k):
    """random shift of each example by -k..k frames along time, edges replicated (an option, off by default)."""
    if k == 0:
        return x
    n, h, w = x.shape
    s = torch.randint(-k, k + 1, (n, 1), device=x.device)
    idx = torch.clamp(torch.arange(w, device=x.device)[None, :] - s, 0, w - 1)
    return torch.gather(x, 2, idx[:, None, :].expand(n, h, w))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", required=True, help="directory with train_x.npy, train_y.npy, val_x.npy, val_y.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--graph", default="v0", choices=sorted(kws_graph.GRAPHS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps-float", type=int, default=T["steps_float"])
    ap.add_argument("--steps-qat", type=int, default=T["steps_qat"])
    ap.add_argument("--batch", type=int, default=T["batch"])
    ap.add_argument("--lr-float", type=float, default=T["lr_float"])
    ap.add_argument("--lr-qat", type=float, default=T["lr_qat"])
    ap.add_argument("--eval-every", type=int, default=T["eval_every"])
    ap.add_argument("--eval-batch", type=int, default=T["eval_batch"])
    ap.add_argument("--aug-shift", type=int, default=0, help="random time shift in frames (0 = off)")
    ap.add_argument("--lr-scale", type=float, default=T["lr_scale"], help="learning rate of the logit scale (own group)")
    ap.add_argument("--subset", type=int, default=0,
                    help="overfit check: train on N class-balanced training clips and report accuracy on them")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--gpu-frac", type=float, default=T["gpu_frac"])
    ap.add_argument("--deterministic", action="store_true", help="deterministic CUDA index backward (slower)")
    ap.add_argument("--card-may-be-held", action="store_true", help="skip the card-lease refusal")
    ap.add_argument("--resume", help="checkpoint.pt to continue from")
    ap.add_argument("--manifest", default=str(conf.results_dir("kws", "manifest.json")),
                    help="the committed manifest the arrays must have been built from")
    a = ap.parse_args()

    if a.device == "cuda":
        holder = card_holder()
        if holder and not a.card_may_be_held:
            raise SystemExit(f"refused: the GPU card is held ({holder}); nothing was run")
        torch.cuda.set_per_process_memory_fraction(a.gpu_frac, 0)
    if a.deterministic:
        torch.use_deterministic_algorithms(True)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = pathlib.Path(a.out) / f"{a.graph}_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)

    arrays = {part: kws_arrays.load_checked(a.feats, part, a.manifest, what="nothing was trained")
              for part in ("train", "val")}       # x as its meta records, y as the label audit checked it
    tx, ty = (torch.from_numpy(v).to(dev) for v in arrays["train"])
    vx, vy = (torch.from_numpy(v).to(dev) for v in arrays["val"])
    assert tx.dtype == torch.uint8 and tx.shape[1:] == (conf.S["features"]["n_mel"], conf.S["features"]["n_frames"]), tx.shape
    if a.subset:
        gen = np.random.default_rng(a.seed)
        yy = ty.cpu().numpy()
        keep = np.concatenate([gen.choice(np.nonzero(yy == c)[0], size=a.subset // len(CLASSES), replace=False)
                               for c in range(len(CLASSES))])
        keep = torch.from_numpy(np.sort(keep)).to(dev)
        tx, ty = tx[keep], ty[keep]
    counts = torch.bincount(ty, minlength=len(CLASSES))
    assert (counts > 0).all(), f"a class has no training clip: {counts.tolist()}"
    order = torch.argsort(ty)
    start = torch.cumsum(counts, 0) - counts

    g = kws_graph.GRAPHS[a.graph](seed=a.seed)
    model = kc.Carrier(g).to(dev)
    n_pix = float(model.mask.sum(1).max())
    params = kc.parameter_count(g)
    step0 = 0
    best = {"acc": -1.0}
    best_float = {"acc": -1.0}
    resumed = None
    if a.resume:
        # a resumed run continues the saved one: weights, both best records, Adam's state and the random state
        # (Anti #205, Zcode #206: best_float and the optimizer were lost before); the log says it resumed
        resumed = torch.load(a.resume, map_location=dev)
        model.load_state_dict(resumed["state"])
        step0 = resumed["step"]
        best = resumed.get("best", best)
        best_float = resumed.get("best_float", best_float)
        if "rng" in resumed:
            torch.set_rng_state(resumed["rng"].cpu())
        if dev.type == "cuda" and resumed.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in resumed["cuda_rng"]])
    print(f"graph {g.name}: {len(g.layers)} frames, {params} parameters in use; train {len(ty)} clips "
          f"{counts.tolist()}; val {len(vy)}; device {dev}", flush=True)

    total = a.steps_float + a.steps_qat

    def evaluate(step, ph, loss_v):
        """exact integer validation (what the decoder computes) and the float relaxation beside it; the best exact
        result over ALL evaluations, step 0 included, is kept (review 2026-12-24: the initial model is a candidate)."""
        nonlocal best
        model.eval()
        with torch.no_grad():
            ev = accuracy_exact(model, g, vx, vy, a.eval_batch)
            evf = accuracy_exact(model, g, vx, vy, a.eval_batch, mode="float")
            evs = accuracy_exact(model, g, tx, ty, a.eval_batch) if a.subset else None
        model.train()
        rec = {"step": step, "phase": ph, "loss": loss_v, "val": ev, "val_float": evf,
               "sec_per_step": (time.time() - t0) / max(1, step - step0),
               "logit_scale": float(torch.exp(model.log_scale.detach())),
               "peak_vram_gb": (torch.cuda.max_memory_allocated() / conf.GIB) if dev.type == "cuda" else None}
        if evs is not None:
            rec["train_subset"] = evs
            print(f"  train subset ({len(ty)} clips) int acc {evs['acc']:.4f}", flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"step {step} {ph} loss {loss_v} val int {ev['acc']:.4f} float {evf['acc']:.4f} "
              f"ties {ev['tie_share']:.4f} scale {rec['logit_scale']:.2f} {rec['sec_per_step']:.3f} s/step", flush=True)
        new_best = ev["acc"] > best["acc"]
        if new_best:
            best = dict(ev, step=step, phase=ph)
        if ph in ("init", "float") and evf["acc"] > best_float["acc"]:
            best_float.update(acc=evf["acc"], step=step)
            torch.save({"state": model.state_dict(), "step": step}, out / "best_float.pt")
        ck = {"state": model.state_dict(), "step": step, "graph": a.graph, "seed": a.seed, "best": best,
              "best_float": dict(best_float),
              "tables": {k: torch.from_numpy(v).to(torch.int32) for k, v in model.int_tables().items()},
              "opt": opt.state_dict() if opt is not None else None, "opt_phase": phase,
              "rng": torch.get_rng_state(),
              "cuda_rng": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None,
              "args": vars(a)}
        torch.save(ck, out / "checkpoint.pt")
        if new_best:
            torch.save(ck, out / "best.pt")
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    t0 = time.time()
    opt = None
    phase = None
    if resumed is not None:
        log.write(json.dumps({"resumed_from_step": step0, "from": str(a.resume), "best_float": best_float,
                              "optimizer_saved_for_phase": resumed.get("opt_phase")}) + "\n")
        log.flush()
        print(f"resumed at step {step0} (best float {best_float.get('acc')}, optimizer of phase "
              f"{resumed.get('opt_phase')})", flush=True)
    if step0 == 0:
        evaluate(0, "init", None)
    for step in range(step0, total):
        ph = "float" if step < a.steps_float else "qat"
        if ph != phase:
            phase = ph
            base = a.lr_float if ph == "float" else a.lr_qat
            n_ph = max(1, a.steps_float if ph == "float" else a.steps_qat)
            s_ph = 0 if ph == "float" else a.steps_float
            if ph == "qat" and (out / "best_float.pt").exists() and step == a.steps_float:
                # QAT starts from the best float state on validation, not from the last float step (Anti #181)
                model.load_state_dict(torch.load(out / "best_float.pt", map_location=dev)["state"])
                print(f"qat starts from the best float state (step {best_float.get('step')})", flush=True)
            tables = [model.w0, model.o0, model.w1, model.o1]
            # the logit scale has its own small rate: at the tables' rate it would blow the logits up (Anti #181)
            opt = torch.optim.Adam([{"params": tables, "lr": base}, {"params": [model.log_scale], "lr": a.lr_scale}])
            if resumed is not None and resumed.get("opt") is not None and resumed.get("opt_phase") == ph:
                opt.load_state_dict(resumed["opt"])            # Adam's moments of the interrupted phase
                resumed["opt"] = None
        gr = opt.param_groups[0]                                     # cosine decay of the tables' rate
        gr["lr"] = float(base * 0.5 * (1 + np.cos(np.pi * (step - s_ph) / n_ph)))   # a float: the checkpoint keeps it
        cls = torch.randint(0, len(CLASSES), (a.batch,), device=dev)
        pick = order[start[cls] + (torch.rand(a.batch, device=dev) * counts[cls]).long()]
        xb = shift_time(tx[pick], a.aug_shift)
        scores = model(kc.input_canvas(g, xb), mode=ph)
        logits = (scores - scores.mean(1, keepdim=True)) / (255.0 * n_pix) * torch.exp(model.log_scale)
        loss = F.cross_entropy(logits, ty[pick])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"])
        opt.step()
        with torch.no_grad():
            model.log_scale.clamp_(0.0, float(np.log(T["logit_scale_max"])))

        last = step == total - 1
        if (step + 1) % a.eval_every == 0 or last:
            evaluate(step + 1, ph, loss.item())
            if a.device == "cuda" and not last:
                holder = card_holder()
                if holder and not a.card_may_be_held:
                    print(f"stopped: the card was taken ({holder}); checkpoint saved at step {step + 1}", flush=True)
                    raise SystemExit(3)

    # section 5's reported check on validation: the best network with only the 0..255 limits removed
    ck = torch.load(out / "best.pt", map_location=dev)
    model.load_state_dict(ck["state"])
    model.eval()
    with torch.no_grad():
        noclip = accuracy_exact(model, g, vx, vy, a.eval_batch, mode="noclip")
    res = {"graph": a.graph, "seed": a.seed, "parameters_in_use": params, "best_val": best, "best_float": best_float,
           "val_noclip_at_best": noclip, "args": vars(a), "minutes": (time.time() - t0) / 60}
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"best val acc {best['acc']:.4f} at step {best.get('step')}; without the 0..255 limits "
          f"{noclip['acc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
