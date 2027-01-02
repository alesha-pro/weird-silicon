"""Fetch only pinned public data. No checkout, no code or chart hooks executed."""
import concurrent.futures as cf
import hashlib
import json
import subprocess
import sys
from pathlib import Path

PINS = {
    "helm/charts": "390ee6614b4bb0da96b397f9b382e3ddca9f59a4",
    "kyverno/policies": "39ad3cebdfcd9da4cd8129f36ae9b0f4016d5d27",
    "kubernetes/examples": "22934a040acbb0c0aa103023ccbd871507bf17f6",
    "istio/istio": "989872b699475d0eece8a8de7b2e9dcfce0b9d55",
    "prometheus-community/helm-charts": "79b0dfcf08a99fc24e748ec7c7dc08af1c387aaf",
    "bitnami/charts": "1cadd10cd52ce1632757576bd206901daa566e74",
    "grafana/helm-charts": "85103f9fd6886396af7e4f99ef6ea7fd63bcedc6",
    "kyverno/kyverno": "60ac871cf701a1008419d1ebe90d4e2df064575b",
    "argoproj/argo-cd": "500184078f4d96a3daefea722d1eeaa62927f42f",
    "GoogleContainerTools/skaffold": "49887556a799369da5721cb7e2149de6a7f1cfb3",
    "kubernetes-sigs/kustomize": "452b07df167e933434cf359b606946076f2b8746",
    "open-telemetry/opentelemetry-helm-charts": "b2726b0c28ac97e6bb9ceb5fa3a31133428c4652",
}
LINTER = dict(url="https://github.com/stackrox/kube-linter/releases/download/v0.8.3/kube-linter-darwin_arm64",
              sha256="662277a6a267ba2cb1371b56539a371872ef142b196fa0d87195e4213773cdf8",
              license="Apache-2.0")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(folder, repo):
    return folder / (repo.replace("/", "_") + ".tar.gz")


def fetch(repo):
    ref = PINS[repo]
    route = f"repos/{repo}/tarball/{ref}"
    dest = archive(root, repo)
    if not dest.exists():
        part = dest.with_suffix(".part")
        for attempt in range(3):
            with part.open("wb") as out:
                if not subprocess.call(["gh", "api", route], stdout=out, timeout=240):
                    break
        else:
            raise RuntimeError(repo)
        part.rename(dest)
    row = dict(url="https://api.github.com/" + route, commit=ref, bytes=dest.stat().st_size,
               license="Apache-2.0", sha256=sha(dest), tree=f"https://github.com/{repo}/tree/{ref}")
    if known and row != known[repo]:
        raise ValueError(f"Archive mismatch: {repo}")
    print(repo, row["sha256"], row["bytes"], flush=True)
    return row


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir(exist_ok=True, parents=True)
    lock = Path("sources.lock.json")
    known = json.loads(lock.read_text()) if lock.exists() else {}
    with cf.ThreadPoolExecutor(4) as pool:
        data = dict(zip(PINS, pool.map(fetch, PINS)))
    if not known:
        lock.write_text(json.dumps(data, indent=2) + "\n")
