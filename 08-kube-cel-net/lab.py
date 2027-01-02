"""Guarded Kubernetes cluster helper for live ValidatingAdmissionPolicy tests."""
import contextlib
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time

NS = os.environ.get("KUBE_CEL_NET_NAMESPACE", "kube-cel-net")
POL = os.environ.get("KUBE_CEL_NET_POLICY", "kube-cel-net")
EXPECTED_CONTEXT = os.environ.get("KUBE_CEL_NET_CONTEXT", "")
EXPECTED_SERVER = os.environ.get("KUBE_CEL_NET_SERVER", "")
TYPES = "validatingadmissionpolicy,validatingadmissionpolicybinding,ns"


def kubectl_cmd(context=None):
    cmd = ["kubectl", "--request-timeout=20s"]
    kubeconfig = os.environ.get("KUBECONFIG")
    if kubeconfig:
        cmd.extend(["--kubeconfig", kubeconfig])
    ctx = context if context is not None else EXPECTED_CONTEXT
    if ctx:
        cmd.extend(["--context", ctx])
    return cmd


def kub(*args, data=None, check=True, context=None):
    p = subprocess.run(kubectl_cmd(context) + list(args),
                       input=json.dumps(data) if data is not None else None,
                       capture_output=True, text=True, timeout=55)
    if check and p.returncode:
        raise RuntimeError(p.stderr[:550])
    return p


def snapshot(context=None):
    return sorted(kub("get", TYPES, "-o", "name", context=context).stdout.split())


class Client(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=20)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(20)
        self.sock.connect(self.path)

    def call(self, uri, data=None):
        b = json.dumps(data).encode() if data is not None else None
        self.request("POST" if b is not None else "GET", uri, body=b,
                     headers={"Content-Type": "application/json"})
        r = self.getresponse()
        return r.status, r.read()

    def dry(self, pod_obj, ns=None):
        target_ns = ns or NS
        code, out = self.call(f"/api/v1/namespaces/{target_ns}/pods?dryRun=All", pod_obj)
        return code, json.loads(out)


def wait(fn, sec=25):
    start = time.monotonic()
    while time.monotonic() - start < sec:
        if fn():
            return
        time.sleep(.2)
    raise TimeoutError("apiserver not ready")


def pod(row):
    return dict(apiVersion="v1", kind="Pod", metadata={"name": row["id"]}, spec=row["spec"])


@contextlib.contextmanager
def lab(evidence, pss=False, context=None, expected_server=None, namespace=None, policy=None):
    ns_base = namespace or NS
    pol_name = policy or POL
    ctx = context if context is not None else EXPECTED_CONTEXT
    srv = expected_server if expected_server is not None else EXPECTED_SERVER
    if ctx:
        actual_ctx = kub("config", "current-context", context=ctx).stdout.strip()
        if actual_ctx != ctx:
            raise RuntimeError(f"expected context {ctx!r}, got {actual_ctx!r}")
    if srv:
        actual_srv = kub("config", "view", "--minify", "-o",
                         "jsonpath={.clusters[0].cluster.server}", context=ctx).stdout.strip()
        if actual_srv != srv:
            raise RuntimeError(f"expected server {srv!r}, got {actual_srv!r}")
    before = evidence["before"] = snapshot(context=ctx)
    print("before:", before, flush=True)
    if any(x.endswith("/" + pol_name) or x.startswith("namespace/" + ns_base) for x in before):
        raise RuntimeError(f"resource names not free ({ns_base}, {pol_name})")
    version_info = json.loads(kub("version", "-o", "json", context=ctx).stdout)["serverVersion"]
    evidence["version"] = version_info["gitVersion"]
    minor = int(str(version_info.get("minor", "30")).rstrip("+"))
    pss_ver = f"v1.{minor}"
    owned = []
    prev = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        with tempfile.TemporaryDirectory(prefix="kc-") as d:
            path = d + "/p"
            proc = subprocess.Popen(kubectl_cmd(ctx) + ["proxy", "--unix-socket", path],
                                    stdout=subprocess.DEVNULL)
            client = Client(path)
            try:
                wait(lambda: Path(path).is_socket() and client.call("/version")[0] == 200)
                for level in (["privileged", "baseline", "restricted"] if pss else ["privileged"]):
                    ns = ns_base if level == "privileged" else ns_base + "-" + level
                    labels = {"pod-security.kubernetes.io/enforce": level,
                              "pod-security.kubernetes.io/enforce-version": pss_ver}
                    kub("create", "-f", "-", data=dict(kind="Namespace", apiVersion="v1",
                                                      metadata=dict(name=ns, labels=labels)),
                        context=ctx)
                    owned.append(ns)
                    kub("create", "serviceaccount", "named", "-n", ns, context=ctx)
                    wait(lambda: client.call(f"/api/v1/namespaces/{ns}/serviceaccounts/default")[0] == 200)
                yield client
            finally:
                client.close()
                proc.terminate()
                proc.wait(timeout=10)
    finally:
        signal.signal(signal.SIGTERM, prev)
        for ns in owned:
            kub("delete", "ns", ns, "--wait=false", "--ignore-not-found", check=False, context=ctx)
        wait(lambda: not set("namespace/" + x for x in owned).intersection(snapshot(context=ctx)), sec=100)
        evidence["after"] = snapshot(context=ctx)
        evidence["clean"] = evidence["after"] == before
        print("after:", evidence["after"], flush=True)
        if not evidence["clean"]:
            raise RuntimeError("resource inventory differs")


@contextlib.contextmanager
def brain(manifest="brain.yaml", policy=None, context=None):
    pol_name = policy or POL
    if any(x.endswith("/" + pol_name) for x in snapshot(context=context)):
        raise RuntimeError("policy name collision: " + pol_name)
    try:
        p = kub("apply", "-f", str(manifest), context=context)
        print(p.stdout.strip(), flush=True)
        yield p.stdout
    finally:
        for typ in ("validatingadmissionpolicybinding", "validatingadmissionpolicy"):
            kub("delete", typ, pol_name, "--ignore-not-found", check=False, context=context)


if __name__ == "__main__":
    import argparse
    from features import vector
    ap = argparse.ArgumentParser(description="Validate projected corpus against a live Kubernetes apiserver.")
    ap.add_argument("root", type=Path, help="Working directory containing corpus.json")
    ap.add_argument("--context", default=EXPECTED_CONTEXT, help="kubectl context to enforce")
    ap.add_argument("--server", default=EXPECTED_SERVER, help="Expected cluster server URL (e.g. https://127.0.0.1:6443)")
    args = ap.parse_args()
    evidence = {"excluded": {}, "default_effect": []}
    rows = json.loads((args.root / "corpus.json").read_text())
    with lab(evidence, context=args.context, expected_server=args.server) as cli:
        for x in rows:
            code, result = cli.dry(pod(x))
            if code == 422:
                evidence["excluded"][x["id"]] = result["message"][:220]
            elif code != 201:
                raise RuntimeError((code, result.get("message", "")[:250]))
            elif vector(x["spec"]) != vector(result["spec"]):
                evidence["default_effect"].append(x["id"])
    print(len(evidence["excluded"]), "invalid;", len(evidence["default_effect"]), "changed")
    (args.root / "preflight.json").write_text(json.dumps(evidence, indent=2) + "\n")
