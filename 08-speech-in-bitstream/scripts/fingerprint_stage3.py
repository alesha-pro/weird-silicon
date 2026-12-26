"""Behaviour fingerprint of the stage 3 code, to show a refactor changed nothing (team chat 198, 202): stream bytes
of graphs v0 and v1 at their init weights, parameter counts, region sizes, the whole validation part rebuilt from
the WAVs through kws_features.build_part compared byte for byte with the saved array, and the judge's settings.

Usage (from scripts/): python fingerprint_stage3.py FEATS_DIR DATA_ROOT MANIFEST > out.json
Run it on two revisions (e.g. git worktree) and diff the outputs."""
import hashlib, json, sys, pathlib, os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, ".")
import numpy as np, torch
import kws_carrier as kc, kws_graph, kws_features as kf, kws_judge_b as kj
out = {}
for name in ("v0", "v1"):
    g = kws_graph.GRAPHS[name](seed=0); m = kc.Carrier(g)
    data, _ = kc.compile_plan(g, m.int_tables())
    out[name] = {"stream_sha": hashlib.sha256(kc.stream_header(g) + data).hexdigest(), "params": kc.parameter_count(g),
                 "regions": [len(r) for r in g.regions]}
feats, root, manp = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
import tempfile
man = json.loads(manp.read_text())
with tempfile.TemporaryDirectory() as d:                     # removed afterwards (Zcode 221)
    tmp = pathlib.Path(d)
    kf.build_part(root, man, "val", tmp)
    out["val_x_rebuilt_equal_saved"] = (tmp / "val_x.npy").read_bytes() == (feats / "val_x.npy").read_bytes()
out["judge_lambdas"] = [float(v) for v in kj.LAMBDAS]; out["judge_solver"] = kj.SOLVER
print(json.dumps(out, indent=1))
