"""Independent Python predicates beside their CEL lowering. Only PodSpec is read."""
import re


def extract(s):
    c = s["containers"] + s.get("initContainers", [])
    sc = [a.get("securityContext", {}) for a in c]
    pod = s.get("securityContext", {})
    volumes = s.get("volumes", [])
    ports = [p for a in c for p in a.get("ports", [])]
    images = [a["image"] for a in c]
    r = {}

    def add(k, b, expr):
        r[k] = (int(bool(b)), f"({expr}) ? 1 : 0")

    def exists(k, b, expr):
        add(k, b, "variables.cs.exists(c, " + expr + ")")

    for k in ("hostNetwork", "hostPID", "hostIPC"):
        add(k, s.get(k), f"has(object.spec.{k}) && object.spec.{k}")
    add("namedSA", s.get("serviceAccountName", "") not in ("", "default"),
        "has(object.spec.serviceAccountName) && !(object.spec.serviceAccountName in ['', 'default'])")
    add("tokenOff", s.get("automountServiceAccountToken") is False,
        "has(object.spec.automountServiceAccountToken) && !object.spec.automountServiceAccountToken")
    add("multi", len(s["containers"]) > 1, "size(object.spec.containers) > 1")
    add("init", s.get("initContainers"), "has(object.spec.initContainers) && size(object.spec.initContainers) > 0")
    for k, val in (("privileged", True), ("allowPrivilegeEscalation", True),
                   ("allowPrivilegeEscalation", False), ("runAsNonRoot", True),
                   ("runAsNonRoot", False), ("readOnlyRootFilesystem", True)):
        exists(k + str(val), any(x.get(k) is val for x in sc),
               f"has(c.securityContext) && has(c.securityContext.{k}) && c.securityContext.{k} == {str(val).lower()}")
    for k in ("runAsNonRoot", "readOnlyRootFilesystem", "allowPrivilegeEscalation"):
        exists(k + "Missing", any(k not in x for x in sc),
               f"!has(c.securityContext) || !has(c.securityContext.{k})")
    add("podNonRoot", pod.get("runAsNonRoot"),
        "has(object.spec.securityContext) && has(object.spec.securityContext.runAsNonRoot) && object.spec.securityContext.runAsNonRoot")
    for name, op in [("Root", "=="), ("Nonzero", "!=")]:
        def matches(x):
            return "runAsUser" in x and ((x["runAsUser"] == 0) == (op == "=="))
        add("pod" + name, matches(pod),
            f"has(object.spec.securityContext) && has(object.spec.securityContext.runAsUser) && object.spec.securityContext.runAsUser {op} 0")
        exists("uid" + name, any(map(matches, sc)),
               f"has(c.securityContext) && has(c.securityContext.runAsUser) && c.securityContext.runAsUser {op} 0")
    for k in ("appArmorProfile", "seccompProfile"):
        add(k, k in pod or any(k in x for x in sc),
            f"(has(object.spec.securityContext) && has(object.spec.securityContext.{k})) || variables.cs.exists(c, has(c.securityContext) && has(c.securityContext.{k}))")
    for k, name in (("add", "SYS_ADMIN"), ("add", "NET_ADMIN"), ("add", "NET_RAW"),
                    ("drop", "ALL"), ("drop", "NET_RAW")):
        exists(k + name, any(name in x.get("capabilities", {}).get(k, []) for x in sc),
               f"has(c.securityContext) && has(c.securityContext.capabilities) && has(c.securityContext.capabilities.{k}) && '{name}' in c.securityContext.capabilities.{k}")
    exists("capAdd", any(x.get("capabilities", {}).get("add") for x in sc),
           "has(c.securityContext) && has(c.securityContext.capabilities) && has(c.securityContext.capabilities.add) && size(c.securityContext.capabilities.add) > 0")
    for k in ("hostPath", "secret", "persistentVolumeClaim", "emptyDir", "configMap"):
        add(k, any(k in v for v in volumes), f"has(object.spec.volumes) && object.spec.volumes.exists(v, has(v.{k}))")
    add("socket", any(v.get("hostPath", {}).get("path", "").endswith("/docker.sock") for v in volumes),
        "has(object.spec.volumes) && object.spec.volumes.exists(v, has(v.hostPath) && v.hostPath.path.endsWith('/docker.sock'))")
    exists("writeMount", any(not v.get("readOnly") for a in c for v in a.get("volumeMounts", [])),
           "has(c.volumeMounts) && c.volumeMounts.exists(m, !has(m.readOnly) || !m.readOnly)")
    exists("env", any(a.get("env") for a in c), "has(c.env) && size(c.env) > 0")
    exists("envKey", any("secretKeyRef" in e.get("valueFrom", {}) for a in c for e in a.get("env", [])),
           "has(c.env) && c.env.exists(e, has(e.valueFrom) && has(e.valueFrom.secretKeyRef))")
    exists("envRef", any("secretRef" in e for a in c for e in a.get("envFrom", [])),
           "has(c.envFrom) && c.envFrom.exists(e, has(e.secretRef))")
    exists("port", ports, "has(c.ports) && size(c.ports) > 0")
    exists("hostPort", any(p.get("hostPort") for p in ports),
           "has(c.ports) && c.ports.exists(p, has(p.hostPort) && p.hostPort > 0)")
    exists("lowPort", any(p["containerPort"] < 1024 for p in ports),
           "has(c.ports) && c.ports.exists(p, p.containerPort < 1024)")
    for kind in ("limits", "requests"):
        for k in ("cpu", "memory"):
            exists(kind + k, any(k in a.get("resources", {}).get(kind, {}) for a in c),
                   f"has(c.resources) && has(c.resources.{kind}) && '{k}' in c.resources.{kind}")
    exists("qualified", any("/" in i for i in images), "c.image.contains('/')")
    exists("digest", any("@" in i for i in images), "c.image.contains('@')")
    exists("latest", any(i.endswith(":latest") for i in images), "c.image.endsWith(':latest')")
    exists("untagged", any(re.search("(^|/)[^/:@]+$", i) for i in images), "c.image.matches('(^|/)[^/:@]+$')")
    exists("always", any(a.get("imagePullPolicy") == "Always" for a in c),
           "has(c.imagePullPolicy) && c.imagePullPolicy == 'Always'")
    return r


def vector(s):
    return [v for v, e in extract(s).values()]


CEL = {k: e for k, (v, e) in extract({"containers": [{"image": "sample:1"}]}).items()}
