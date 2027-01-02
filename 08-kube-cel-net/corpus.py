"""Project public templates onto inert, schema-limited Pod inputs. No cluster access."""
import collections
import concurrent.futures as cf
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml
from sources import sha, archive, LINTER

CHARTS = {
    "helm/charts": ["stable", "incubator"], "bitnami/charts": ["bitnami"],
    "prometheus-community/helm-charts": ["charts"], "grafana/helm-charts": ["charts"],
    "open-telemetry/opentelemetry-helm-charts": ["charts"],
}
HOST = {"host-network", "host-pid", "host-ipc", "sensitive-host-mounts",
        "docker-sock", "writable-host-mount", "privileged-container"}
IDENTITY = {"run-as-non-root", "privilege-escalation-container"}
CONTAIN = {"no-read-only-root-fs", "drop-net-raw-capability"}
SUPPLY = {"latest-tag", "read-secret-from-env-var"}
CHECKS = sorted(HOST | IDENTITY | CONTAIN | SUPPLY)


def priority(flags):
    # Local triage rubric over an external scanner; not a maliciousness label.
    host = bool(flags & HOST and flags & IDENTITY and flags & CONTAIN)
    app = bool(flags & SUPPLY and "run-as-non-root" in flags and "no-read-only-root-fs" in flags)
    return int(host or app)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def docs(blob):
    if b"containers:" not in blob:
        return
    for doc in re.split(rb"(?m)^---(?:\s*#.*)?[ \t]*$", blob):
        if not re.search(rb"(?m)^kind:\s*(Pod|Deployment|DaemonSet|StatefulSet|Job|CronJob|ReplicaSet)\b", doc):
            continue
        try:
            x = yaml.load(doc, Loader=yaml.CSafeLoader)
            kind = x["kind"]
            s = x["spec"]
            if kind == "CronJob":
                s = s["jobTemplate"]["spec"]
            if kind != "Pod":
                s = s["template"]["spec"]
            if s.get("os", {}).get("name") != "windows" and s.get("containers"):
                yield kind, s
        except (yaml.YAMLError, KeyError, ValueError, TypeError, AttributeError, RecursionError):
            continue


def render(path):
    # Local template only, no deps fetched, post-renderers, hooks or cluster lookups.
    try:
        p = subprocess.run([HELM, "template", "demo", str(path), "--no-hooks",
                            "--kube-version", "1.30.0"], cwd=ROOT, env=ENV,
                           capture_output=True, timeout=20)
        if p.returncode == 0:
            return p.stdout
    except subprocess.TimeoutExpired:
        pass
    return None


def manifests(repo, pin):
    tar = archive(ROOT / "raw", repo)
    assert sha(tar) == pin["sha256"]
    base = ROOT / "charts" / repo
    with tarfile.open(tar, mode="r|gz") as tf:
        for m in tf:
            if not m.isfile() or m.size > 2_000_000:
                continue
            name = m.name.partition("/")[2]
            parts = Path(name).parts
            if not parts or ".." in parts or name.startswith("/") or "vendor" in parts:
                continue
            if repo in CHARTS:
                if parts[0] in CHARTS[repo] and len(parts) > 2 and name.endswith((".yaml", ".yml", ".tpl", ".txt", ".json", ".toml", ".conf", ".xml", ".properties", ".ini")):
                    dest = base / name
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    dest.write_bytes(tf.extractfile(m).read())
            elif name.endswith((".yaml", ".yml")) and "templates" not in parts:
                # A static test/example subtree is indivisible.
                group = repo + "/" + "/".join(parts[:-1][:2])
                yield name, group, tf.extractfile(m).read()
    if repo not in CHARTS:
        return
    dirs = sorted(f.parent for f in base.glob("*/*/Chart.yaml") if f.parent.name != "common")
    if repo == "bitnami/charts":
        for d in dirs:
            shutil.copytree(base / "bitnami/common", d / "charts/common", dirs_exist_ok=True)
    with cf.ThreadPoolExecutor(3) as pool:
        for d, out in zip(dirs, pool.map(render, dirs)):
            count[repo]["charts_attempted"] += 1
            if out is not None:
                count[repo]["charts_rendered"] += 1
                yield str(d.relative_to(base)), "chart/" + d.name, out


def context(sc, pod=False):
    sc = sc or {}
    r = {k: sc[k] for k in (["runAsNonRoot"] if pod else
         ["runAsNonRoot", "privileged", "allowPrivilegeEscalation", "readOnlyRootFilesystem"])
         if type(sc.get(k)) is bool}
    if type(sc.get("runAsUser")) is int:
        r["runAsUser"] = 0 if sc["runAsUser"] == 0 else 1000
    for key in ("seccompProfile", "appArmorProfile"):
        kind = (sc.get(key) or {}).get("type")
        if kind in ("Unconfined", "RuntimeDefault", "Localhost"):
            r[key] = {"type": kind}
            if kind == "Localhost":
                r[key]["localhostProfile"] = "fixture"
    if not pod:
        for key in ("add", "drop"):
            caps = [x for x in (sc.get("capabilities") or {}).get(key, []) if
                    isinstance(x, str) and re.fullmatch("[A-Z_0-9]+", x)]
            if caps:
                r.setdefault("capabilities", {})[key] = sorted(set(caps))
    return r


def project(s):
    spec = {"schedulingGates": [{"name": "lab.invalid/never-schedule"}],
            "securityContext": context(s.get("securityContext"), True)}
    for k in ("hostNetwork", "hostPID", "hostIPC", "automountServiceAccountToken"):
        if type(s.get(k)) is bool:
            spec[k] = s[k]
    spec["serviceAccountName"] = "named" if (s.get("serviceAccountName") or s.get("serviceAccount")) not in (None, "", "default") else "default"
    vols = {}
    for v in (s.get("volumes") or [])[:32]:
        if "hostPath" in v:
            p = v["hostPath"].get("path", "")
            if p not in ("/", "/boot", "/dev", "/etc", "/lib", "/proc", "/sys", "/usr",
                         "/var/run/docker.sock", "/run/docker.sock"):
                p = "/fixture"
            item = {"hostPath": {"path": p}}
        elif "secret" in v:
            item = {"secret": {"secretName": "fixture"}}
        elif "persistentVolumeClaim" in v:
            item = {"persistentVolumeClaim": {"claimName": "fixture"}}
        elif "configMap" in v:
            item = {"configMap": {"name": "fixture"}}
        else:
            item = {"emptyDir": {}}
        name = "v" + str(len(vols))
        vols[v["name"]] = name
        spec.setdefault("volumes", []).append(dict(name=name, **item))
    used = set()
    if sum(len(s.get(k) or []) for k in ("containers", "initContainers")) > 12:
        raise ValueError("oversize")
    for key in ("containers", "initContainers"):
        for i, c in enumerate(s.get(key) or []):
            im = c["image"]
            if not isinstance(im, str) or not im or any(x in im for x in ("{", "$", " ")):
                raise ValueError("image")
            tag = im.split("@")[0].split("/")[-1].partition(":")[2]
            image = ("registry.invalid/" if "/" in im else "") + "fixture"
            image += (":latest" if tag == "latest" else ":1" if tag else "")
            if "@sha256:" in im:
                image += "@sha256:" + "a" * 64
            pull = c.get("imagePullPolicy")
            if pull not in ("Always", "Never", "IfNotPresent"):
                pull = "Always" if (tag == "latest" or (not tag and "@" not in image)) else "IfNotPresent"
            a = {"name": key.lower() + str(i), "image": image, "imagePullPolicy": pull,
                 "securityContext": context(c.get("securityContext"))}
            for j, port in enumerate((c.get("ports") or [])[:16]):
                num = port.get("containerPort")
                if type(num) is int and 0 < num < 65536:
                    q = {"containerPort": num}
                    if (port.get("hostPort") or spec.get("hostNetwork")) and num not in used:
                        q["hostPort"] = num
                        used.add(num)
                    a.setdefault("ports", []).append(q)
            for j, e in enumerate((c.get("env") or [])[:96]):
                z = {"name": "VAR_" + str(j)}
                if (e.get("valueFrom") or {}).get("secretKeyRef"):
                    z["valueFrom"] = {"secretKeyRef": {"name": "fixture", "key": "key"}}
                a.setdefault("env", []).append(z)
            if any(x.get("secretRef") for x in c.get("envFrom") or []):
                a["envFrom"] = [{"secretRef": {"name": "fixture"}}]
            for j, v in enumerate((c.get("volumeMounts") or [])[:32]):
                if v.get("name") in vols:
                    a.setdefault("volumeMounts", []).append({"name": vols[v["name"]],
                        "mountPath": f"/fixture/{j}", "readOnly": v.get("readOnly") is True})
            for k in ("limits", "requests"):
                for resource, val in [("cpu", "50m"), ("memory", "48Mi")]:
                    if ((c.get("resources") or {}).get(k) or {}).get(resource) is not None:
                        a.setdefault("resources", {}).setdefault(k, {})[resource] = val
            if "limits" in a.get("resources", {}):
                for res, v in a["resources"]["limits"].items():
                    a["resources"].setdefault("requests", {}).setdefault(res, v)
            spec.setdefault(key, []).append(a)
    return spec


def lint(rows):
    for j in range(0, len(rows), 120):
        batch = rows[j:j+120]
        pods = [dict(apiVersion="v1", kind="Pod", metadata=dict(name=x["id"]), spec=x["spec"]) for x in batch]
        p = subprocess.run([LINT, "lint", "--format", "json", "--do-not-auto-add-defaults",
                            "--include", ",".join(CHECKS), "-"], cwd=ROOT, env=ENV,
                           input="\n---\n".join(map(json.dumps, pods)), text=True, capture_output=True)
        if p.returncode not in (0, 1):
            raise ValueError(p.stderr[:150])
        result = json.loads(p.stdout)
        assert sorted(c["name"] for c in result["Checks"]) == CHECKS
        assert not result.get("Diagnostics"), result.get("Diagnostics")
        flags = {x["id"]: set() for x in batch}
        for r in result["Reports"] or []:
            flags[r["Object"]["K8sObject"]["Name"]].add(r["Check"])
        for x in batch:
            x.update(flags=sorted(flags[x["id"]]), y=priority(flags[x["id"]]))


if __name__ == "__main__":
    ROOT, HELM, LINT = map(lambda x: Path(x).resolve(), sys.argv[1:])
    ENV = dict(PATH="/usr/bin:/bin", HOME=str(ROOT), TMPDIR=str(ROOT), GOMAXPROCS="1",
               KUBECONFIG="/dev/null", HELM_NO_PLUGINS="1")
    assert sha(LINT) == LINTER["sha256"]
    count = collections.defaultdict(collections.Counter)
    rows = {}
    for repo, pin in json.loads(Path("sources.lock.json").read_text()).items():
        for path, group, blob in manifests(repo, pin):
            for i, (kind, spec) in enumerate(docs(blob)):
                count[repo]["templates"] += 1
                try:
                    redacted = project(spec)
                    key = digest(redacted)
                except (KeyError, AttributeError, ValueError, TypeError, RecursionError):
                    count[repo]["excluded"] += 1
                    continue
                if key not in rows:
                    count[repo]["unique"] += 1
                    rows[key] = dict(id="p"+key[:18], repo=repo, path=path, index=i,
                                     group=group, kind=kind, spec=redacted)
        print(repo, dict(count[repo]), flush=True)
    data = list(rows.values())
    lint(data)
    (ROOT / "corpus.json").write_text(json.dumps(data, sort_keys=True))
    (ROOT / "counts.json").write_text(json.dumps(count, sort_keys=True))
    print("unique projected pods", len(data))
