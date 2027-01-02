"""Compile quantized int64 MLP weights and PodSpec predicates into one native Kubernetes ValidatingAdmissionPolicy YAML."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import yaml

from features import CEL
from lab import POL, NS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compile_model(m, namespace=NS, policy_name=POL):
    variables = []

    def define(name, expr):
        variables.append({"name": name, "expression": expr})

    define("cs", "object.spec.containers + (has(object.spec.initContainers) ? object.spec.initContainers : [])")
    for i, expr in enumerate(CEL.values()):
        define(f"f{i}", expr)
    for i, (w, b) in enumerate(zip(m["w"], m["b"], strict=True)):
        assert len(w) == len(CEL)
        terms = [f"variables.f{j} * ({a})" for j, a in enumerate(w) if a]
        define(f"z{i}", " + ".join([str(b)] + terms))
    terms = [f"(variables.z{i} > 0 ? variables.z{i} * ({a}) : 0)" for i, a in enumerate(m["out"]) if a]
    define("score", " + ".join([str(m["bias"])] + terms))
    api = "admissionregistration.k8s.io/v1"
    rules = dict(apiGroups=[""], apiVersions=["v1"], operations=["CREATE"], resources=["pods"], scope="Namespaced")
    constraints = dict(namespaceSelector=dict(matchLabels={"kubernetes.io/metadata.name": namespace}),
                       resourceRules=[rules], matchPolicy="Exact")
    check = dict(expression=f"variables.score < {m['threshold']}",
                 messageExpression="'KUBE-CEL-NET score=' + string(variables.score)", reason="Forbidden")
    policy = dict(apiVersion=api, kind="ValidatingAdmissionPolicy", metadata=dict(name=policy_name),
                  spec=dict(failurePolicy="Fail", matchConstraints=constraints,
                            variables=variables, validations=[check]))
    binding = dict(apiVersion=api, kind="ValidatingAdmissionPolicyBinding", metadata=dict(name=policy_name),
                   spec=dict(policyName=policy_name, validationActions=["Deny"]))
    return policy, binding


def load(name):
    return json.loads(Path(name).read_text())


def main():
    ap = argparse.ArgumentParser(description="Compile weights.json into native Kubernetes ValidatingAdmissionPolicy YAML.")
    ap.add_argument("--weights", default="weights.json", help="Path to quantized integer weights JSON")
    ap.add_argument("--output", default="brain.yaml", help="Output YAML path")
    ap.add_argument("--namespace", default=NS, help="Target namespace label for namespaceSelector")
    ap.add_argument("--policy-name", default=POL, help="Metadata name for ValidatingAdmissionPolicy and Binding")
    ap.add_argument("--cel-input", type=Path, help="Emit JSON payload for offline cost.go evaluation from a directory containing test.json")
    args = ap.parse_args()

    if args.cel_input is not None:
        policy, _ = yaml.safe_load_all(Path(args.output).read_text())
        print(json.dumps(dict(Policy=policy["spec"], Rows=load(args.cel_input / "test.json"))))
        return

    start = time.perf_counter()
    m = load(args.weights)
    docs = compile_model(m, namespace=args.namespace, policy_name=args.policy_name)
    text = yaml.safe_dump_all(docs, sort_keys=False, width=112)
    assert list(yaml.safe_load_all(text)) == list(docs)
    out_path = Path(args.output)
    out_path.write_text(text)
    s = docs[0]["spec"]
    summary = dict(bytes=len(text.encode()), variables=len(s["variables"]),
                   validations=len(s["validations"]), sha256=sha(out_path),
                   compile_s=round(time.perf_counter() - start, 6), documents=len(docs))
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
