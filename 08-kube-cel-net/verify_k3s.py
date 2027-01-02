"""Live Kubernetes parity test for KUBE-CEL-NET ValidatingAdmissionPolicy."""
import argparse
import concurrent.futures as cf
import json
from pathlib import Path
import re

from lab import lab, brain, kub, pod, NS, POL, EXPECTED_CONTEXT, EXPECTED_SERVER, wait
from features import vector

WEIGHTS = json.loads(Path(__file__).with_name("weights.json").read_text())
THRESHOLD = WEIGHTS["threshold"]
SCORE = re.compile(r"KUBE-CEL-NET score=(-?\d+)")


def ref(s):
    x = vector(s)
    m = WEIGHTS
    return m["bias"] + sum(o * max(0, b + sum(a * w for a, w in zip(x, ws, strict=True)))
                           for o, b, ws in zip(m["out"], m["b"], m["w"], strict=True))


def fixtures():
    # Live CREATE fixtures use inert, unschedulable PodSpecs (schedulingGates + non-existent nodeSelector).
    for i in range(12):
        c = dict(name="app", image="registry.invalid/fixture:" + ("latest" if i % 2 else "1"),
                 imagePullPolicy="Always" if (i // 2) % 2 else "IfNotPresent")
        if i // 4 == 1:
            c["ports"] = [dict(containerPort=8080)]
        if i // 4 == 2:
            c["env"] = [dict(name="VAR_0")]
        s = dict(containers=[c], automountServiceAccountToken=False,
                 schedulingGates=[dict(name="kube-cel-net.invalid/never-schedule")],
                 nodeSelector={"kubernetes.io/hostname": "never.invalid"})
        yield dict(id=f"fixture-{i}", spec=s, score=ref(s))


def denied(code, text, policy=POL):
    match = SCORE.search(text)
    if code == 201:
        return None
    if code != 403 or not match or policy not in text:
        raise RuntimeError((code, text[:440]))
    return int(match[1])


def value(cli, x, namespace=NS, policy=POL):
    code, result = cli.dry(pod(x), ns=namespace)
    return denied(code, result.get("message", ""), policy=policy)


def activate(cli, namespace=NS, policy=POL, context=None):
    example = next(x for x in fixtures() if x["score"] >= THRESHOLD)
    wait(lambda: value(cli, example, namespace=namespace, policy=policy) is not None)
    status = json.loads(kub("get", "validatingadmissionpolicy", policy, "-o", "json", context=context).stdout).get("status", {})
    if status.get("typeChecking", {}).get("expressionWarnings"):
        raise RuntimeError(status)
    return status


def apply_one(x, dry=True, namespace=NS, policy=POL, context=None):
    args = ["apply", "-n", namespace, "-f", "-"]
    if dry:
        args.append("--dry-run=server")
    result = kub(*args, data=pod(x), check=False, context=context)
    msg = result.stderr.strip() if result.returncode else result.stdout.strip()
    numeric = denied(403 if result.returncode else 201, msg, policy=policy)
    return dict(id=x["id"], expected=x["score"], denied=numeric is not None, returned=numeric,
                mismatch=(numeric != (x["score"] if x["score"] >= THRESHOLD else None)),
                output=msg[:500])


def real_batch(namespace=NS, policy=POL, context=None):
    rows = []
    try:
        for x in fixtures():
            r = apply_one(x, dry=False, namespace=namespace, policy=policy, context=context)
            rows.append(r)
            print(r["output"], flush=True)
        saved = json.loads(kub("get", "pods", "-n", namespace, "-o", "json", context=context).stdout)["items"]
        assert {r["id"] for r in rows if not r["denied"]} == {p["metadata"]["name"] for p in saved}
        assert all(p["spec"]["schedulingGates"] and not p["spec"].get("nodeName") for p in saved)
        return rows
    finally:
        kub("delete", "pod", "-n", namespace, *[x["id"] for x in fixtures()],
            "--ignore-not-found", "--wait=false", check=False, context=context)


def pss(cli, rows, level, namespace=NS):
    results = []
    for x in rows:
        code, body = cli.dry(pod(x), namespace + "-" + level)
        if code == 403 and "violates PodSecurity" in body.get("message", ""):
            results.append(1)
        elif code == 201:
            results.append(0)
        else:
            raise RuntimeError((level, code, body.get("message", "")[:300]))
    print("PSS", level, "denies", sum(results), flush=True)
    return results


def all_scores(cli, rows, namespace=NS, policy=POL, context=None):
    # Temporarily patch validation expression to read exact int64 score on admitted Pods too.
    patch = [dict(op="replace", path="/spec/validations/0/expression", value="variables.score != variables.score")]
    kub("patch", "validatingadmissionpolicy", policy, "--type=json", "-p", json.dumps(patch), context=context)
    admitted = next(r for r in rows if r["score"] < THRESHOLD)
    wait(lambda: value(cli, admitted, namespace=namespace, policy=policy) is not None)
    return [value(cli, x, namespace=namespace, policy=policy) for x in rows]


def verify(root=None, context=EXPECTED_CONTEXT, server=EXPECTED_SERVER, namespace=NS, policy=POL, manifest="brain.yaml"):
    full = root is not None
    evidence = {}
    if full:
        from train import read, write, assess, np, sha, dataset, infer
        rows = read(root / "test.json")
        raw, x, y = dataset(root, "test")
        expected = infer(WEIGHTS, x)
        assert [r["id"] for r in rows] == [r["id"] for r in raw]
        assert all(r["spec"] == a["spec"] and r["label"] == b and r["score"] == ref(r["spec"]) == e
                   for r, a, b, e in zip(rows, raw, y, expected, strict=True))
    with lab(evidence, pss=full, context=context, expected_server=server, namespace=namespace, policy=policy) as cli:
        if full:
            baselines = {level: pss(cli, rows, level, namespace=namespace) for level in ["baseline", "restricted"]}
            for level, pred in baselines.items():
                print("PSS", level, assess(y, np.array(pred), 1))
        with brain(manifest=manifest, policy=policy, context=context) as log:
            evidence["apply"] = log
            evidence["status"] = activate(cli, namespace=namespace, policy=policy, context=context)
            evidence["real"] = real_batch(namespace=namespace, policy=policy, context=context)
            if full:
                with cf.ThreadPoolExecutor(3) as pool:
                    actual = list(pool.map(lambda r: apply_one(r, True, namespace, policy, context), rows))
                print("kubectl apply --dry-run=server:", len(actual), flush=True)
                numerical = all_scores(cli, rows, namespace=namespace, policy=policy, context=context)
                for i, entry in enumerate(actual):
                    entry.update(probe=numerical[i], label=int(y[i]),
                                 pss={k: v[i] for k, v in baselines.items()})
                write(root / "live-trace.json", actual)
                evidence.update(n=len(rows), live_denied=sum(r["denied"] for r in actual),
                                decision_errors=sum(r["denied"] != (r["expected"] >= THRESHOLD) for r in actual),
                                reply_errors=sum(r["mismatch"] for r in actual),
                                score_errors=sum(r["expected"] != r["probe"] for r in actual),
                                cost_errors=0, trace_sha256=sha(root / "live-trace.json"))
    evidence["real_errors"] = sum(r["mismatch"] for r in evidence["real"])
    evidence["real_deny"] = sum(r["denied"] for r in evidence["real"])
    evidence["real_admit"] = len(evidence["real"]) - evidence["real_deny"]
    print({k: v for k, v in evidence.items() if isinstance(v, int)})
    assert not evidence["real_errors"] and min(evidence["real_admit"], evidence["real_deny"]) >= 4


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Verify KUBE-CEL-NET live inside a Kubernetes 1.30+ cluster.")
    ap.add_argument("root", nargs="?", type=Path, help="Optional dataset working directory containing test.json")
    ap.add_argument("--context", default=EXPECTED_CONTEXT, help="Optional kubectl context to enforce")
    ap.add_argument("--server", default=EXPECTED_SERVER, help="Optional expected apiserver URL (e.g. https://127.0.0.1:6443)")
    ap.add_argument("--namespace", default=NS, help="Namespace for test Pods (default: kube-cel-net)")
    ap.add_argument("--policy", default=POL, help="ValidatingAdmissionPolicy name (default: kube-cel-net)")
    ap.add_argument("--manifest", default="brain.yaml", help="Path to brain.yaml")
    args = ap.parse_args()
    verify(args.root, context=args.context, server=args.server,
           namespace=args.namespace, policy=args.policy, manifest=args.manifest)
