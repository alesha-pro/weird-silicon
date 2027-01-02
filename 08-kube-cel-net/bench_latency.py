"""Paired interleaved A/B admission latency benchmark using kube-apiserver /metrics histograms."""
import argparse
import contextlib
import gzip
from pathlib import Path
import time

import numpy as np

from lab import lab, brain, wait, pod, NS, POL, EXPECTED_CONTEXT, EXPECTED_SERVER
from verify_k3s import value, activate, fixtures, THRESHOLD
from train import read, write, sha


def counters(cli):
    cli.request("GET", "/metrics", headers={"Accept-Encoding": "gzip"})
    response = cli.getresponse()
    raw = response.read()
    if response.status != 200:
        raise RuntimeError(response.status)
    if response.getheader("content-encoding") == "gzip":
        raw = gzip.decompress(raw)
    result = {}
    for key, metric, prefix, phase in [
        ("vap", "controller", 'name="ValidatingAdmissionPolicy",', "validate"),
        ("mutate", "step", "", "admit"),
        ("validate", "step", "", "validate"),
    ]:
        for suffix in ("sum", "count"):
            name = "apiserver_admission_" + metric + "_admission_duration_seconds_" + suffix
            name += '{' + prefix + 'operation="CREATE",rejected="false",type="' + phase + '"} '
            pos = raw.index(b"\n" + name.encode()) + 1 + len(name)
            result[key + "_" + suffix] = float(raw[pos:raw.index(b"\n", pos)])
    return result


def block(cli, arm, batch, index, namespace=NS, policy=POL, context=None, manifest="brain.yaml"):
    enabled = arm == "B"
    example = next(x for x in fixtures() if x["score"] >= THRESHOLD)
    with brain(manifest=manifest, policy=policy, context=context) if enabled else contextlib.nullcontext():
        if enabled:
            activate(cli, namespace=namespace, policy=policy, context=context)
        else:
            wait(lambda: value(cli, example, namespace=namespace, policy=policy) is None)
        for x in batch[:5]:
            assert value(cli, x, namespace=namespace, policy=policy) is None
        prev = counters(cli)
        data = []
        for x in batch:
            body = pod(x)
            start = time.perf_counter_ns()
            code, _ = cli.dry(body, ns=namespace)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            if code != 201:
                raise RuntimeError((code, x["id"]))
            new = counters(cli)
            d = {k: new[k] - v for k, v in prev.items()}
            prev = new
            ok = all(v == 1 for k, v in d.items() if k.endswith("_count"))
            sample = dict(arm=arm, block=index, id=x["id"], rtt_ms=elapsed, isolated=ok, counters=d)
            if ok:
                sample.update(vap_ms=1000 * d["vap_sum"], validate_ms=1000 * d["validate_sum"],
                              admission_ms=1000 * (d["mutate_sum"] + d["validate_sum"]))
            data.append(sample)
        assert (value(cli, example, namespace=namespace, policy=policy) is not None) == enabled
    print(index, arm, "isolated", sum(d["isolated"] for d in data), flush=True)
    return data


def summary(rows):
    out = {}
    for k in ("vap_ms", "validate_ms", "admission_ms", "rtt_ms"):
        a = [r[k] for r in rows if k in r]
        out[k] = dict(n=len(a), mean=float(np.mean(a)),
                      **dict(zip(["p50", "p95", "p99"], np.percentile(a, [50, 95, 99]).tolist())))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Benchmark kube-apiserver admission latency with and without KUBE-CEL-NET.")
    ap.add_argument("root", type=Path, help="Working directory containing test.json")
    ap.add_argument("--context", default=EXPECTED_CONTEXT, help="Optional kubectl context to enforce")
    ap.add_argument("--server", default=EXPECTED_SERVER, help="Optional expected apiserver URL (e.g. https://127.0.0.1:6443)")
    ap.add_argument("--namespace", default=NS, help="Namespace for dry-run Pods (default: kube-cel-net)")
    ap.add_argument("--policy", default=POL, help="ValidatingAdmissionPolicy name (default: kube-cel-net)")
    ap.add_argument("--manifest", default="brain.yaml", help="Path to brain.yaml")
    args = ap.parse_args()

    inputs = [x for x in read(args.root / "test.json") if x["score"] < THRESHOLD]
    assert len(inputs) >= 64
    schedule = ["A", "B", "B", "A", "A", "B", "B", "A"]
    evidence = dict(
        blocks_count=len(schedule),
        requests_per_block=64,
        description="64 matched accepted dry-run CREATE requests per block (5 warmups excluded); server histogram deltas recorded when each count increments by 1.",
    )
    trace = []
    with lab(evidence, context=args.context, expected_server=args.server,
             namespace=args.namespace, policy=args.policy) as cli:
        for i, arm in enumerate(schedule):
            idx = (np.arange(64) + (i // 2) * 31) % len(inputs)
            trace.extend(block(cli, arm, [inputs[j] for j in idx], i,
                               namespace=args.namespace, policy=args.policy,
                               context=args.context, manifest=args.manifest))
    for arm in ("A", "B"):
        evidence[arm] = summary([d for d in trace if d["arm"] == arm])
    write(args.root / "latency-trace.json", trace)
    evidence["trace_sha256"] = sha(args.root / "latency-trace.json")
    write(args.root / "latency-summary.json", evidence)
    print(evidence["A"], evidence["B"])
