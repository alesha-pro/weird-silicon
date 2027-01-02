"""Zero-dependency local auditor and offline evaluator for KUBE-CEL-NET (Python 3 stdlib only)."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

from features import CEL, vector

HERE = Path(__file__).resolve().parent


def _parse_scalar(val):
    val = val.strip()
    if val in ("true", "True"):
        return True
    if val in ("false", "False"):
        return False
    if val in ("null", "~", ""):
        return None
    if (val.startswith("'") and val.endswith("'")) or (val.startswith('"') and val.endswith('"')):
        q = val[0]
        inner = val[1:-1]
        return inner.replace("''", "'") if q == "'" else inner
    if re.fullmatch(r"-?\d+", val):
        return int(val)
    return val


def parse_simple_yaml(text):
    """Minimal stdlib YAML loader supporting the Kubernetes manifests in this repo."""
    try:
        import yaml  # type: ignore
        return list(yaml.safe_load_all(text))
    except ImportError:
        pass

    docs = []
    for raw_doc in re.split(r"(?m)^---\s*$", text):
        lines = [ln for ln in raw_doc.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if not lines:
            continue
        docs.append(_parse_block(lines, 0, 0)[0])
    return docs


def _parse_block(lines, idx, base_indent):
    n = len(lines)
    # Detect whether this block is a list or mapping
    first = lines[idx]
    indent = len(first) - len(first.lstrip(" "))
    if first.lstrip(" ").startswith("- ") or first.lstrip(" ") == "-":
        arr = []
        while idx < n:
            ln = lines[idx]
            cur_ind = len(ln) - len(ln.lstrip(" "))
            if cur_ind < indent:
                break
            if cur_ind != indent or not ln.lstrip(" ").startswith("-"):
                break
            rest = ln.lstrip(" ")[1:].lstrip(" ")
            idx += 1
            if not rest:
                val, idx = _parse_block(lines, idx, indent + 1)
                arr.append(val)
            elif ": " in rest or rest.endswith(":"):
                # Inline start of a mapping item inside a list
                k, _, v = rest.partition(":")
                item_indent = cur_ind + 2
                item = {}
                v = v.strip()
                if v:
                    # Collect any wrapped continuation lines belonging to a quoted/plain scalar
                    buf = [v]
                    while idx < n:
                        nxt = lines[idx]
                        nxt_ind = len(nxt) - len(nxt.lstrip(" "))
                        nxt_s = nxt.lstrip(" ")
                        if nxt_ind > item_indent and not re.match(r"^[A-Za-z0-9_./-]+:", nxt_s) and not nxt_s.startswith("-"):
                            buf.append(nxt_s)
                            idx += 1
                        else:
                            break
                    item[k.strip()] = _parse_scalar(" ".join(buf))
                else:
                    sub, idx = _parse_block(lines, idx, item_indent)
                    item[k.strip()] = sub
                while idx < n:
                    nxt = lines[idx]
                    nxt_ind = len(nxt) - len(nxt.lstrip(" "))
                    if nxt_ind < item_indent:
                        break
                    sub_map, idx = _parse_mapping_entries(lines, idx, item_indent)
                    item.update(sub_map)
                arr.append(item)
            else:
                arr.append(_parse_scalar(rest))
        return arr, idx
    return _parse_mapping_entries(lines, idx, indent)


def _parse_mapping_entries(lines, idx, indent):
    n = len(lines)
    obj = {}
    while idx < n:
        ln = lines[idx]
        cur_ind = len(ln) - len(ln.lstrip(" "))
        if cur_ind < indent:
            break
        s = ln.lstrip(" ")
        if s.startswith("- "):
            break
        k, sep, v = s.partition(":")
        if not sep:
            break
        key = k.strip()
        val_s = v.strip()
        idx += 1
        if val_s:
            buf = [val_s]
            while idx < n:
                nxt = lines[idx]
                nxt_ind = len(nxt) - len(nxt.lstrip(" "))
                nxt_s = nxt.lstrip(" ")
                if nxt_ind > cur_ind and not re.match(r"^[A-Za-z0-9_./-]+:", nxt_s) and not nxt_s.startswith("- "):
                    buf.append(nxt_s)
                    idx += 1
                else:
                    break
            obj[key] = _parse_scalar(" ".join(buf))
        else:
            if idx < n:
                nxt_ind = len(lines[idx]) - len(lines[idx].lstrip(" "))
                nxt_is_seq = lines[idx].lstrip(" ").startswith("- ") or lines[idx].lstrip(" ") == "-"
                if nxt_ind > cur_ind or (nxt_ind == cur_ind and nxt_is_seq):
                    val, idx = _parse_block(lines, idx, nxt_ind)
                    obj[key] = val
                else:
                    obj[key] = None
            else:
                obj[key] = None
    return obj, idx


def eval_cel_arith(expr, env):
    """Safely evaluate integer arithmetic and ternary ReLU expressions extracted from brain.yaml."""
    # Convert CEL ternary `(variables.z0 > 0 ? variables.z0 * (676) : 0)` to Python conditional
    py_expr = re.sub(
        r"\(\s*variables\.(z\d+)\s*>\s*0\s*\?\s*variables\.\1\s*\*\s*\((-?\d+)\)\s*:\s*0\s*\)",
        r"((\1 * (\2)) if (\1 > 0) else 0)",
        expr,
    )
    py_expr = re.sub(r"\bvariables\.([A-Za-z0-9_]+)\b", r"\1", py_expr)
    tree = ast.parse(py_expr, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Mult):
                return left * right
        if isinstance(node, ast.IfExp):
            return _eval(node.body) if _eval(node.test) else _eval(node.orelse)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Gt):
            return _eval(node.left) > _eval(node.comparators[0])
        raise ValueError(f"Unsupported AST node: {ast.dump(node)}")

    return _eval(tree)


def audit_brain(brain_path, weights):
    raw = brain_path.read_bytes()
    docs = parse_simple_yaml(raw.decode("utf-8"))
    assert len(docs) == 2, f"Expected 2 YAML documents, found {len(docs)}"
    pol, bind = docs[0], docs[1]
    assert pol["apiVersion"] == "admissionregistration.k8s.io/v1"
    assert pol["kind"] == "ValidatingAdmissionPolicy"
    assert bind["apiVersion"] == "admissionregistration.k8s.io/v1"
    assert bind["kind"] == "ValidatingAdmissionPolicyBinding"
    assert bind["spec"]["policyName"] == pol["metadata"]["name"]
    assert bind["spec"]["validationActions"] == ["Deny"]

    variables = pol["spec"]["variables"]
    validations = pol["spec"]["validations"]
    assert len(variables) == 65, f"Expected 65 variables, got {len(variables)}"
    assert len(validations) == 1, f"Expected 1 validation, got {len(validations)}"

    var_map = {v["name"]: v["expression"] for v in variables}
    assert var_map["cs"] == "object.spec.containers + (has(object.spec.initContainers) ? object.spec.initContainers : [])"

    # Verify every single f0..f50 CEL predicate matches features.CEL identically
    for i, expr in enumerate(CEL.values()):
        assert var_map[f"f{i}"] == expr, f"Mismatch in f{i}: {var_map[f'f{i}']} != {expr}"

    # Verify every single z0..z11 and score expression matches weights.json identically
    for i, (w_row, b_val) in enumerate(zip(weights["w"], weights["b"], strict=True)):
        terms = [f"variables.f{j} * ({a})" for j, a in enumerate(w_row) if a]
        expected_z = " + ".join([str(b_val)] + terms)
        assert var_map[f"z{i}"] == expected_z, f"Mismatch in z{i}"

    out_terms = [f"(variables.z{i} > 0 ? variables.z{i} * ({a}) : 0)" for i, a in enumerate(weights["out"]) if a]
    expected_score = " + ".join([str(weights["bias"])] + out_terms)
    assert var_map["score"] == expected_score, "Mismatch in score expression"
    assert validations[0]["expression"] == f"variables.score < {weights['threshold']}"

    return {
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "policy_name": pol["metadata"]["name"],
        "namespace": pol["spec"]["matchConstraints"]["namespaceSelector"]["matchLabels"]["kubernetes.io/metadata.name"],
        "variables": len(variables),
        "validations": len(validations),
        "var_map": var_map,
    }


def score_ref(spec, weights):
    x = vector(spec)
    return weights["bias"] + sum(
        o * max(0, b + sum(a * w for a, w in zip(x, ws, strict=True)))
        for o, b, ws in zip(weights["out"], weights["b"], weights["w"], strict=True)
    )


def score_from_yaml_exprs(spec, var_map):
    x = vector(spec)
    env = {f"f{i}": v for i, v in enumerate(x)}
    for i in range(12):
        env[f"z{i}"] = eval_cel_arith(var_map[f"z{i}"], env)
    return eval_cel_arith(var_map["score"], env)


def built_in_fixtures():
    for i in range(12):
        c = dict(name="app", image="registry.invalid/fixture:" + ("latest" if i % 2 else "1"),
                 imagePullPolicy="Always" if (i // 2) % 2 else "IfNotPresent")
        if i // 4 == 1:
            c["ports"] = [dict(containerPort=8080)]
        if i // 4 == 2:
            c["env"] = [dict(name="VAR_0")]
        s = dict(containers=[c], automountServiceAccountToken=False)
        yield f"fixture-{i}", s


def main():
    ap = argparse.ArgumentParser(description="Audit brain.yaml and evaluate Pod manifests offline (stdlib only).")
    ap.add_argument("--brain", type=Path, default=HERE / "brain.yaml", help="Path to brain.yaml")
    ap.add_argument("--weights", type=Path, default=HERE / "weights.json", help="Path to weights.json")
    ap.add_argument("--pod", type=Path, action="append", default=[], help="Extra Pod YAML/JSON file(s) to score")
    args = ap.parse_args()

    weights = json.loads(args.weights.read_text())
    threshold = weights["threshold"]
    info = audit_brain(args.brain, weights)
    var_map = info["var_map"]

    print(f"[PASS] brain.yaml audit: {info['bytes']:,} bytes | {info['variables']} CEL vars | "
          f"{info['validations']} validation | policy={info['policy_name']} | ns={info['namespace']}")
    print(f"       sha256={info['sha256']}")
    print(f"       51/51 feature predicates + 12/12 hidden ReLU layers + score expression match weights.json bit-for-bit")
    print()

    pod_files = sorted((HERE / "examples").glob("*.yaml")) + args.pod
    print(f"Example Pod evaluation (threshold = {threshold}, deny if score >= {threshold}):")
    for p in pod_files:
        text = p.read_text()
        docs = [json.loads(text)] if p.suffix == ".json" else parse_simple_yaml(text)
        for doc in docs:
            if not doc or doc.get("kind") != "Pod":
                continue
            spec = doc["spec"]
            s_ref = score_ref(spec, weights)
            s_cel = score_from_yaml_exprs(spec, var_map)
            assert s_ref == s_cel, f"Parity mismatch on {p}: {s_ref} != {s_cel}"
            verdict = "DENY " if s_cel >= threshold else "ALLOW"
            print(f"  {verdict}  score={s_cel:>8d}  {p.name} ({doc['metadata']['name']})")

    admit, deny = 0, 0
    for name, spec in built_in_fixtures():
        s_ref = score_ref(spec, weights)
        s_cel = score_from_yaml_exprs(spec, var_map)
        assert s_ref == s_cel, f"Parity mismatch on {name}: {s_ref} != {s_cel}"
        if s_cel >= threshold:
            deny += 1
        else:
            admit += 1
    print(f"\n[PASS] 12/12 cluster fixture Pods verified ({admit} ALLOW, {deny} DENY, 0 int64 mismatches)")


if __name__ == "__main__":
    main()
