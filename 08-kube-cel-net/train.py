"""Deterministic split, validation selection, quantized MLP training, and held-out evaluation."""
import os
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import collections
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from corpus import digest, CHECKS, HOST, IDENTITY, CONTAIN, SUPPLY, LINTER, sha
from features import vector, CEL

SCALE = 128
SPLIT_SALT = "kcn24"  # deterministic group hash salt for reproducing the published 585/126/186 split
CS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1., 3., 10., 30., 100., 300., 1000., 10000.]
GRID = [[a, seed] for a in [0.03, 0.3, 1., 3.] for seed in [24, 32, 73, 2026, 1729]]


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    Path(p).write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def family(r):
    if r["group"].startswith("chart/"):
        return r["group"]
    if r["path"].startswith("hack/helm-rendering/"):
        return "chart/" + r["path"].split("/")[2]
    if r["repo"] == "kyverno/policies":
        a = r["path"].split("/")
        return "policy/" + ("pod-security" if a[0].startswith("pod-security") else a[1])
    return r["repo"]


def partition(group):
    if group == "istio/istio":
        return "test"
    if group == "argoproj/argo-cd":
        return "validation"
    if group == "policy/pod-security" or not group.startswith(("policy/", "chart/")):
        return "train"
    n = int(digest([SPLIT_SALT, group])[:8], 16) % 100
    return "test" if n < 22 else "validation" if n < 42 else "train"


def split(root):
    pf = read(root / "preflight.json")
    assert pf["clean"] and not pf["default_effect"]
    rows = read(root / "corpus.json")
    out = {k: [] for k in ("train", "validation", "test")}
    seen = set()
    # Prefer non-fixture rows then lowest content hash; never consult labels.
    for r in sorted(rows, key=lambda x: (x["repo"].startswith("kyverno/"), x["id"])):
        v = tuple(vector(r["spec"]))
        if r["id"] in pf["excluded"] or v in seen:
            continue
        seen.add(v)
        group = family(r)
        out[partition(group)].append(dict(id=r["id"], group=group, x_sha256=digest(v)))
    return out


def protocol(root):
    ids = split(root)
    write(root / "split.json", ids)
    spec = dict(
        license="MITNC-1.0",
        label="KubeLinter priority (HOST & IDENTITY & CONTAIN) | (SUPPLY & run-as-non-root & no-read-only-root-fs)",
        groups={k: sorted(v) for k, v in zip(["HOST", "IDENTITY", "CONTAIN", "SUPPLY"], [HOST, IDENTITY, CONTAIN, SUPPLY])},
        checks=CHECKS,
        scanner=LINTER,
        input="normalized PodSpec, regular + init containers",
        feature_order=list(CEL),
        cel=CEL,
        corpus_sha256=sha(root / "corpus.json"),
        exclusion_ids=sorted(read(root / "preflight.json")["excluded"]),
        partitions={k: dict(n=len(v), groups=len({r["group"] for r in v})) for k, v in ids.items()},
        model=dict(layers=[len(CEL), 12, 1], activation="ReLU", solver="lbfgs", max_iter=1200,
                   grid_alpha_seed=GRID, quantization="round W1,b1,W2 x128; b2 x16384, signed int64", scale=SCALE),
        lr=dict(l2_C=CS, solver="lbfgs", max_iter=3000),
        random_control_seed=24032,
        software=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__),
    )
    write(root / "protocol.json", spec)
    print(spec["partitions"], sha(root / "protocol.json"))


def dataset(root, stage):
    ids = read(root / "split.json")[stage]
    rows = {x["id"]: x for x in read(root / "corpus.json")}
    data = [rows[x["id"]] for x in ids]
    x = np.array([vector(r["spec"]) for r in data], dtype=np.int64)
    assert all(digest(v.tolist()) == k["x_sha256"] for k, v in zip(ids, x))
    return data, x, np.array([r["y"] for r in data], dtype=np.int64)


def macro(tn, fp, fn, tp):
    return tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)


def assess(y, s, t):
    tn, fp, fn, tp = np.bincount(2 * y + (s >= t), minlength=4).tolist()
    f, h, _ = roc_curve(y, s)
    return dict(macro_f1=macro(tn, fp, fn, tp), auroc=float(roc_auc_score(y, s)), fpr=fp / (tn + fp),
                tpr=tp / (fn + tp), tpr_at_fpr05=float(h[f <= .05].max()), tn=tn, fp=fp, fn=fn, tp=tp)


def cutoff(y, scores, integer):
    v = np.unique(scores)
    mids = (v[1:] + v[:-1]) / 2
    thresholds = np.r_[v[0], mids, v[-1] + 1]
    if integer:
        thresholds = np.ceil(thresholds).astype(int)

    def quality(t):
        return macro(*np.bincount(2 * y + (scores >= t), minlength=4))

    return max(thresholds, key=lambda t: (quality(t), t)).item()


def train_mlp(x, y, a, seed):
    m = MLPClassifier(hidden_layer_sizes=(12,), solver="lbfgs", alpha=a, max_iter=1200,
                      activation="relu", random_state=seed).fit(x, y)

    def q(w, k=SCALE):
        return np.rint(w * k).astype(np.int64).tolist()

    return dict(w=q(m.coefs_[0].T), b=q(m.intercepts_[0]), out=q(m.coefs_[1][:, 0]),
                bias=q(m.intercepts_[1], SCALE ** 2)[0])


def infer(m, x):
    return np.maximum(0, x @ np.array(m["w"]).T + m["b"]) @ m["out"] + m["bias"]


def lr(x, y, z, c):
    return LogisticRegression(C=c, solver="lbfgs", max_iter=3000, tol=1e-9).fit(x, y).decision_function(z)


def select(root):
    _, x, y = dataset(root, "train")
    _, v, u = dataset(root, "validation")
    trials = {"lr": [], "net": [], "bit": []}

    def trial(name, p, s):
        t = cutoff(u, s, name != "lr") if name != "bit" else 1
        trials[name].append(dict(params=p, threshold=t, **assess(u, s, t)))

    for c in CS:
        trial("lr", c, lr(x, y, v, c))
    for a, seed in GRID:
        m = train_mlp(x, y, a, seed)
        trial("net", [a, seed], infer(m, v))
        trials["net"][-1]["weights_sha256"] = digest(m)
    for j, k in enumerate(CEL):
        for inv in (False, True):
            trial("bit", [j, k, inv], 1 - v[:, j] if inv else v[:, j])
    best = {k: max(r, key=lambda z: (z["macro_f1"], z["auroc"])) for k, r in trials.items()}
    write(root / "selection.json", trials)
    write(root / "selected.json", dict(**read(root / "protocol.json"), selected=best))
    print(json.dumps(best, indent=2))


def final(root):
    start = time.perf_counter()
    spec = read(root / "selected.json")
    best = spec["selected"]
    _, x, y = dataset(root, "train")
    m = train_mlp(x, y, *best["net"]["params"])
    assert digest(m) == best["net"]["weights_sha256"]
    m["threshold"] = t = best["net"]["threshold"]
    write("weights.json", m)
    fit = time.perf_counter() - start
    rows, v, u = dataset(root, "test")
    rng = np.random.default_rng(spec["random_control_seed"])
    scrambled = dict(m, w=rng.permutation(np.array(m["w"]).flatten()).reshape(np.shape(m["w"])),
                     out=rng.permutation(m["out"]))
    idx, _, inv = best["bit"]["params"]
    hand = v[:, list(CEL).index("privilegedTrue")] | v[:, list(CEL).index("hostPID")]
    s = infer(m, v)
    baseline = lr(x, y, v, best["lr"]["params"])
    scores = {
        "net": assess(u, s, t),
        "lr": assess(u, baseline, best["lr"]["threshold"]),
        "shuffled": assess(u, infer(m, v[:, rng.permutation(v.shape[1])]), t),
        "scrambled": assess(u, infer(scrambled, v), t),
        "best_bit": assess(u, 1 - v[:, idx] if inv else v[:, idx], 1),
        "hand": assess(u, hand, 1),
    }
    ids = read(root / "split.json")["test"]
    groups = np.unique([r["group"] for r in ids], return_inverse=True)[1]
    k = groups.max() + 1
    draws = rng.integers(k, size=(2000, k))

    def bootstrap(pred):
        cm = np.bincount(4 * groups + 2 * u + pred, minlength=4 * k).reshape(k, 4)
        with np.errstate(invalid="ignore"):
            return macro(*cm[draws].sum(axis=1).T)

    diff = bootstrap(s >= t) - bootstrap(baseline >= best["lr"]["threshold"])
    stats = dict(
        scores=scores,
        selected=best,
        partitions=spec["partitions"],
        class_counts={},
        group_bootstrap_f1_delta_95=np.nanpercentile(diff, [2.5, 97.5]).tolist(),
        cpu_fit_s=fit,
        local_eval_s=time.perf_counter() - start - fit,
        peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        rss_platform=sys.platform,
        software=spec["software"],
    )
    for part in spec["partitions"]:
        data, _, labels = dataset(root, part)
        stats["class_counts"][part] = dict(positives=int(labels.sum()), repos=collections.Counter(r["repo"] for r in data))
    write(root / "eval-metrics.json", stats)
    write(root / "test.json", [dict(id=r["id"], spec=r["spec"], label=int(l), score=int(z), lr=float(b))
                               for r, l, z, b in zip(rows, u, s, baseline)])
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        {"protocol": protocol, "select": select, "final": final}[sys.argv[1]](Path(sys.argv[2]))
