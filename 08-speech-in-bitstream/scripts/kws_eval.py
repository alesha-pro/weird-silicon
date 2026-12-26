"""Stage 3, the final step: the one reading of the test part (PREREG-kws sections 7 and 8). Refuses without
--open-test. Written and reviewed before any data is read.

Primary test (section 7): unit = speaker, on the balanced test subset without "silence" (11 speech classes x n).
Per speaker s: d_s = mean over the seeds of the network's accuracy on s's clips - (B)'s accuracy on them. Mean d =
the unweighted mean over the speakers with at least one clip. Sign-flip permutation over those speakers,
100,000 patterns, p = (1 + count) / (N + 1), p_better (count of permuted means >= observed) and p_worse (<=).
The network's answer is the highest exact integer score; a tie at the top is a wrong answer. Should (B) tie, the
class order decides (the first of the tied classes).

Outcome (section 8, decided before the data): Success if mean d >= +0.05 and p_better <= 0.05; Worse if mean d <=
-0.05 and p_worse <= 0.05; otherwise No difference / inconclusive ("Worse" is read with the network's tie share).

Reported beside it, not tested: balanced 12-class accuracy (with "silence": ~40 independent noise seconds, not
396), the unbalanced accuracy over the full testing list (11 classes), per-word accuracy, confusion matrices with
a "tie" column, tie share and the accuracy with ties broken by class order, (B)'s ridge weight and validation
accuracy, parameter count, and each run's validation accuracy without the 0..255 limits.

Rehearsal (Zcode team chat 243, Mike 272): --part val runs the same code on the validation part, so a bug cannot
waste the one reading of the test. Its output is labelled "rehearsal, not a result"; the validation part has no
separate full list, so it stands in for the full list too. On the CPU the thread count is a property of the machine,
so it comes from local.json ("cpu_threads"; here 28 of 32, the rest left to a training run on the card, Mike 274).

Guards before anything is computed (Zcode team chat 286): an existing --out is refused and the result is written
with exclusive creation, so "read once" is held by the script and not by a flag; the three runs must be three
different seeds of one graph; every array read is checked against the committed manifest (its sha256 recorded in
the arrays' meta file, the arrays' own sha256, and the class and speaker of every clip, in order). The result
records the sha256 of every input (the three best.pt, (B)'s files, the arrays, the manifest, settings.json), the
device, the thread count and the commit of the code, with whether the folder differs from it (untracked files
in results/ do not count: they are the run's own output).

Preflight (the outside review of f06a7a9): everything that can be checked without the data is checked before any
part is read, by --preflight (run_eval.sh calls it before it claims results/kws/test) and again at the start of
the reading: each checkpoint's graph, seed and tables, its sha256 against the committed train/<graph>_seed<N>_best.sha256,
the graph and seeds asked for; (B)'s three files, converged=true, its weights against the committed
judge_b_weights.sha256 and its record against the committed judge_b.json; the manifest given, byte for byte the
committed results/kws/manifest.json (the outside review of 3d5a564), and its parts; for the test,
a folder identical to its commit. Before the arrays are read the script creates <out>.started (exclusive): from then
on a run that stops without its result is a run that may have computed the statistics, and is not repeated.

Usage: python scripts/kws_eval.py --feats DIR --runs R0/best.pt R1/best.pt R2/best.pt --judge DIR --out FILE --open-test
       python scripts/kws_eval.py --preflight ... (the same arguments; reads no data, writes nothing)
       python scripts/kws_eval.py --part val --device cpu --feats DIR --runs ... --judge DIR --out FILE   (rehearsal)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kws_arrays  # noqa: E402
import kws_carrier as kc  # noqa: E402
import kws_graph  # noqa: E402

import conf  # noqa: E402  (registered numbers come from settings.json; the lease path from local.json)

CLASSES = conf.CLASSES
SILENCE = conf.SILENCE
_T = conf.S["test"]
N_PERM = _T["n_perm"]
PERM_SEED = _T["perm_seed"]
SUCCESS_D, ALPHA = _T["success_d"], _T["alpha"]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_state():
    """the commit of this code and whether the experiment folder differs from it (None outside a git checkout).
    Differs: a tracked file changed anywhere in the folder, or an untracked file outside results/. Untracked files
    in results/ are this run's own output (run_eval.sh opens its log before this script starts), not code."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=conf.EXP, capture_output=True, text=True, env=env, check=True)
        head = run("rev-parse", "HEAD").stdout.strip()
        tracked = run("status", "--porcelain", "--untracked-files=no", "--", ".").stdout.strip()
        untracked = run("ls-files", "--others", "--exclude-standard", "--", ".", ":(exclude)results").stdout.strip()
        dirty = bool(tracked or untracked)
        return {"commit": head, "experiment_folder_differs_from_commit": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "experiment_folder_differs_from_commit": None}


def started_marker(out) -> pathlib.Path:
    """created before the arrays are read: its presence without the result means the statistics may exist"""
    out = pathlib.Path(out)
    return out.with_name(out.name + ".started")


def committed_sha(path) -> dict:
    """{file name: sha256} from a committed sha256sum file ("<hex> *<path>" per line)"""
    got = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, f = line.split(maxsplit=1)
            got[pathlib.PurePosixPath(f.lstrip("*")).name] = h
    return got


def preflight(a, rehearsal):
    """every check that needs no data; returns the loaded checkpoints, or refuses with every reason at once"""
    bad = []
    for p in (pathlib.Path(a.out), started_marker(a.out)):
        if p.exists():
            bad.append(f"{p} exists; the reading is written once and never overwritten")
    cks = []
    for r in a.runs:
        try:
            cks.append(torch.load(r, map_location="cpu"))
        except Exception as e:  # noqa: BLE001  (a missing or broken file is a refusal, not a traceback)
            bad.append(f"{r}: {type(e).__name__}")
    if len(cks) == len(a.runs):
        graphs, seeds = {ck["graph"] for ck in cks}, [ck["seed"] for ck in cks]
        if len(graphs) != 1 or len(set(seeds)) != len(seeds):
            bad.append(f"the runs must be different seeds of one graph (graphs {sorted(graphs)}, seeds {seeds})")
        if a.graph is not None and (graphs != {a.graph} or seeds != a.seeds):
            bad.append(f"asked for graph {a.graph} seeds {a.seeds}, the checkpoints hold {sorted(graphs)} {seeds}")
        for r, ck in zip(a.runs, cks):
            rec = conf.results_dir("kws", "train", f"{ck['graph']}_seed{ck['seed']}_best.sha256")
            if not rec.exists():
                bad.append(f"{r}: no committed sha256 for {ck['graph']} seed {ck['seed']}")
            elif sha256_file(r) not in committed_sha(rec).values():
                bad.append(f"{r}: its sha256 is not the committed one of {ck['graph']} seed {ck['seed']}")
            try:
                model = kc.Carrier(kws_graph.GRAPHS[ck["graph"]](seed=ck["seed"]))
                model.load_state_dict(ck["state"])
                if any(not np.array_equal(v, ck["tables"][k].cpu().numpy()) for k, v in model.int_tables().items()):
                    bad.append(f"{r}: its tables differ from its weights")
            except Exception as e:  # noqa: BLE001
                bad.append(f"{r}: does not load as its graph ({type(e).__name__})")
    jd = pathlib.Path(a.judge)
    jfiles = [jd / n for n in ("judge_b_W.npy", "judge_b_b.npy", "judge_b.json")]
    missing = [f.name for f in jfiles if not f.exists()]
    if missing:
        bad.append(f"(B): missing {', '.join(missing)}")
    else:
        jmeta = json.loads(jfiles[2].read_text(encoding="utf-8"))
        if jmeta.get("converged") is not True:
            bad.append("(B) did not converge (judge_b.json: converged is not true): not a usable judge")
        rec = conf.results_dir("kws", "judge_b_weights.sha256")
        want = committed_sha(rec) if rec.exists() else {}
        for f in jfiles[:2]:
            if want.get(f.name) != sha256_file(f):
                bad.append(f"(B): {f.name} is not the committed one (judge_b_weights.sha256)")
        rec = conf.results_dir("kws", "judge_b.json")
        if not rec.exists() or json.loads(rec.read_text(encoding="utf-8")) != jmeta:
            bad.append("(B): judge_b.json differs from the committed record")
    try:
        if sha256_file(a.manifest) != sha256_file(conf.results_dir("kws", "manifest.json")):
            bad.append("--manifest is not the committed manifest (results/kws/manifest.json)")
        man = json.loads(pathlib.Path(a.manifest).read_bytes())
        need = ["val"] if rehearsal else ["test", "test_full"]
        if [p for p in need if p not in man.get("parts", {})]:
            bad.append(f"the manifest lacks the parts {need}")
    except (OSError, ValueError) as e:
        bad.append(f"the manifest does not read ({type(e).__name__})")
    if not rehearsal:
        cs = code_state()
        if cs["commit"] is None:
            bad.append("not a git checkout: the reading names its commit")
        elif cs["experiment_folder_differs_from_commit"]:
            bad.append("the experiment folder differs from its commit: commit first")
    if bad:
        raise SystemExit("refused before reading any data: " + "; ".join(bad) + "; nothing was computed")
    return cks


def load_part(fd, name, man, man_sha):
    """the arrays of one part, refused unless they are the ones the committed manifest lists, clip by clip"""
    x, y = np.load(fd / f"{name}_x.npy"), np.load(fd / f"{name}_y.npy")
    spk = np.load(fd / f"{name}_spk.npy", allow_pickle=False)
    meta = json.loads((fd / f"{name}_meta.json").read_text(encoding="utf-8"))
    entries = man["parts"][name]["entries"] + man["parts"][name].get("silence", [])
    x_sha = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
    bad = []
    if meta.get("manifest_sha256") != man_sha:
        bad.append("the arrays were built from another manifest")
    if meta.get("x_sha256") != x_sha:
        bad.append("x differs from the one its meta file records")
    if len(x) != len(entries) or len(y) != len(entries) or len(spk) != len(entries):
        bad.append(f"{len(x)} clips, the manifest lists {len(entries)}")
    else:
        if kws_arrays.int_labels(y):          # bool or float labels equal the manifest's after a cast to their type
            bad.append(kws_arrays.int_labels(y))
        elif not np.array_equal(y.astype(np.int64), np.array([e["class"] for e in entries], dtype=np.int64)):
            bad.append("the classes differ from the manifest's")
        if [str(s) for s in spk] != [e["speaker"] for e in entries]:
            bad.append("the speakers differ from the manifest's")
    if bad:
        raise SystemExit(f"refused: {name} arrays: " + "; ".join(bad) + "; nothing was computed")
    return x, y, spk, {"x_sha256": x_sha, "clips": len(entries),
                       "speakers": len({e["speaker"] for e in entries if e["speaker"]})}


def net_scores(ck, x_u8, dev, batch=128):
    g = kws_graph.GRAPHS[ck["graph"]](seed=ck["seed"])
    model = kc.Carrier(g).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    for k, v in model.int_tables().items():      # the tables evaluated are the ones the run saved
        assert np.array_equal(v, ck["tables"][k].cpu().numpy()), f"seed {ck['seed']}: table {k} differs from the checkpoint"
    out = []
    with torch.no_grad():
        for i in range(0, len(x_u8), batch):
            xb = torch.from_numpy(x_u8[i:i + batch]).to(dev)
            out.append(model(kc.input_canvas(g, xb), mode="exact").cpu())
    return torch.cat(out).numpy(), kc.parameter_count(g)


def answers(scores):
    """(prediction by class order, tie flag): the first maximal class, and whether the maximum is shared."""
    top = scores.max(1, keepdims=True)
    return scores.argmax(1), (scores == top).sum(1) > 1


def confusion(y, pred, tie, n=len(CLASSES)):
    m = np.zeros((n, n + 1), np.int64)          # last column: ties
    for t, p, ti in zip(y, pred, tie):
        m[t, n if ti else p] += 1
    return m


def sign_flip(d, n_perm=N_PERM, seed=PERM_SEED, chunk=10_000):
    rng = np.random.default_rng(seed)
    obs = float(d.mean())
    ge = le = 0
    done = 0
    while done < n_perm:
        k = min(chunk, n_perm - done)
        s = rng.choice([-1.0, 1.0], size=(k, len(d)))
        m = (s * d[None, :]).mean(1)
        ge += int((m >= obs - 1e-12).sum())
        le += int((m <= obs + 1e-12).sum())
        done += k
    return obs, (1 + ge) / (n_perm + 1), (1 + le) / (n_perm + 1)


def outcome(mean_d, p_better, p_worse):
    if mean_d >= SUCCESS_D and p_better <= ALPHA:
        return "Success"
    if mean_d <= -SUCCESS_D and p_worse <= ALPHA:
        return "Worse"
    return "No difference / inconclusive"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", required=True, help="test_* and test_full_* arrays from kws_features.py (val_* for "
                                                    "the rehearsal)")
    ap.add_argument("--part", default="test", choices=["test", "val"], help="val: the rehearsal, not a result")
    ap.add_argument("--runs", nargs=3, required=True, help="the three seeds' best.pt")
    ap.add_argument("--judge", required=True, help="directory with judge_b_W.npy, judge_b_b.npy, judge_b.json")
    ap.add_argument("--manifest", default=str(conf.results_dir("kws", "manifest.json")),
                    help="the committed manifest the arrays were built from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--open-test", action="store_true")
    ap.add_argument("--threads", type=int, help="CPU threads with --device cpu (default: local.json cpu_threads)")
    ap.add_argument("--preflight", action="store_true", help="only the checks that need no data; reads none")
    ap.add_argument("--graph", help="the graph asked for: the checkpoints must hold it")
    ap.add_argument("--seeds", type=int, nargs=3, help="the seeds asked for, in the order of --runs")
    a = ap.parse_args()
    rehearsal = a.part == "val"
    if rehearsal and a.open_test:
        raise SystemExit("refused: --open-test with --part val; the rehearsal never reads the test part")
    if not rehearsal and not a.open_test:
        raise SystemExit("refused: this reads the test part, once, in the final step; pass --open-test")
    if (a.graph is None) != (a.seeds is None):
        raise SystemExit("refused: --graph and --seeds go together")
    cks = preflight(a, rehearsal)
    if a.preflight:
        print(f"PREFLIGHT_OK: {cks[0]['graph']} seeds {[ck['seed'] for ck in cks]}, (B) converged, inputs as "
              f"committed; no data was read")
        return
    if a.device == "cpu":
        torch.set_num_threads(a.threads or int(conf.local("cpu_threads")))
    if a.device == "cuda":
        holder = conf.card_holder()
        if holder:
            raise SystemExit(f"refused: the GPU card is held ({holder}); nothing was run")
        torch.cuda.set_per_process_memory_fraction(conf.S["train"]["gpu_frac"], 0)
    dev = torch.device(a.device)
    with open(started_marker(a.out), "x", encoding="utf-8") as f:   # from here on the statistics may exist
        f.write(json.dumps({"part": a.part, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
    fd = pathlib.Path(a.feats)
    part, full = (a.part, a.part) if rehearsal else ("test", "test_full")
    man_raw = pathlib.Path(a.manifest).read_bytes()
    man, man_sha = json.loads(man_raw), hashlib.sha256(man_raw).hexdigest()
    x, y, spk, part_info = load_part(fd, part, man, man_sha)
    xf, yf, _, full_info = load_part(fd, full, man, man_sha)

    jd = pathlib.Path(a.judge)
    W, b = np.load(jd / "judge_b_W.npy"), np.load(jd / "judge_b_b.npy")
    jmeta = json.loads((jd / "judge_b.json").read_text(encoding="utf-8"))

    def judge(xx):
        return (xx.reshape(len(xx), -1).astype(np.float64) / 255.0) @ W.T.astype(np.float64) + b

    sb = judge(x)
    pb, tb = answers(sb)            # (B): ties broken by class order
    right_b = pb == y
    sbf = judge(xf)
    pbf, _ = answers(sbf)

    runs = []
    for r, ck in zip(a.runs, cks):
        s, params = net_scores(ck, x, dev)
        sf, _ = net_scores(ck, xf, dev)
        p, t = answers(s)
        pf, tf = answers(sf)
        res_path = pathlib.Path(r).parent / "result.json"
        noclip = json.loads(res_path.read_text(encoding="utf-8")).get("val_noclip_at_best") if res_path.exists() else None
        runs.append({"path": r, "sha256": sha256_file(r), "graph": ck["graph"], "seed": ck["seed"],
                     "step": ck.get("step"), "pred": p, "tie": t, "right": (p == y) & ~t, "params": params,
                     "full_right": (pf == yf) & ~tf, "full_tie": tf, "full_pred": pf, "noclip_val": noclip})

    speech = y != SILENCE
    speakers = sorted(set(spk[speech].tolist()))
    d = []
    for sp in speakers:
        m = speech & (spk == sp)
        net = np.mean([r["right"][m].mean() for r in runs])
        d.append(net - right_b[m].mean())
    d = np.array(d)
    mean_d, p_better, p_worse = sign_flip(d)

    res = {
        "part": part,
        "rehearsal": ("validation part: a rehearsal of the code, not a result (the checkpoints were chosen on it; "
                      "the full list is the same part)") if rehearsal else None,
        "primary": {"speakers": len(speakers), "clips": int(speech.sum()), "mean_d": mean_d,
                    "p_better": p_better, "p_worse": p_worse, "n_perm": N_PERM, "perm_seed": PERM_SEED,
                    "outcome": outcome(mean_d, p_better, p_worse)},
        "network": [{
            "run": r["path"], "parameters_in_use": r["params"],
            "speech11_acc": float(r["right"][speech].mean()),
            "balanced12_acc": float(r["right"].mean()),
            "tie_share": float(r["tie"].mean()),
            "balanced12_acc_ties_by_class_order": float((r["pred"] == y).mean()),
            "full_list11_acc": float(r["full_right"].mean()),
            "full_list11_tie_share": float(r["full_tie"].mean()),
            "per_word": [float(r["right"][y == c].mean()) for c in range(len(CLASSES))],
            "confusion_with_tie_column": confusion(y, r["pred"], r["tie"]).tolist(),
            "val_without_0_255_limits": r["noclip_val"],
        } for r in runs],
        "judge_B": {"ridge_weight": jmeta.get("chosen_lambda", jmeta.get("lambda")),
                    "val_acc": jmeta.get("val_acc_chosen", jmeta.get("val_accuracy")),
                    "speech11_acc": float(right_b[speech].mean()), "balanced12_acc": float(right_b.mean()),
                    "full_list11_acc": float((pbf == yf).mean()), "ties": int(tb.sum()),
                    "per_word": [float(right_b[y == c].mean()) for c in range(len(CLASSES))],
                    "confusion": confusion(y, pb, np.zeros_like(tb)).tolist(), "parameters": int(W.size + b.size)},
        "labels": {"silence": "the test silence clips come from 39.9 s of noise, about 40 independent samples",
                   "ties": "a tie at the top is a wrong answer for the network; Worse is read with the tie share"},
        "classes": CLASSES,
        "inputs": {
            "runs": [{"run": r["path"], "sha256": r["sha256"], "graph": r["graph"], "seed": r["seed"],
                      "step": r["step"]} for r in runs],
            "judge_B": {f.name: sha256_file(f) for f in (jd / "judge_b_W.npy", jd / "judge_b_b.npy", jd / "judge_b.json")},
            "arrays": {part: part_info, **({} if full == part else {full: full_info})},
            "manifest_sha256": man_sha,
            "settings_json_sha256": sha256_file(conf.EXP / "settings.json"),
            "code": code_state(),
            "device": a.device, "threads": torch.get_num_threads(), "torch": torch.__version__,
        },
    }
    with open(a.out, "x", encoding="utf-8") as f:     # exclusive creation: never over an existing reading
        f.write(json.dumps(res, indent=1) + "\n")
    pr = res["primary"]
    if rehearsal:
        print("REHEARSAL on the validation part, not a result")
    print(f"speakers {pr['speakers']}, mean d {mean_d:+.4f}, p_better {p_better:.5f}, p_worse {p_worse:.5f} "
          f"-> {pr['outcome']}")
    for r in res["network"]:
        print(f"  net {r['run']}: speech {r['speech11_acc']:.4f}, 12-class {r['balanced12_acc']:.4f}, "
              f"ties {r['tie_share']:.4f}, full list {r['full_list11_acc']:.4f}")
    jb = res["judge_B"]
    print(f"  (B): speech {jb['speech11_acc']:.4f}, 12-class {jb['balanced12_acc']:.4f}, full list "
          f"{jb['full_list11_acc']:.4f}, ridge {jb['ridge_weight']}, val {jb['val_acc']}")


if __name__ == "__main__":
    main()
