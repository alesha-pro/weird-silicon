"""Regression tests for the fixes after the outside review (Mike team chat 177, 183).

Mike's acceptance rule (team chat 183): each test must first CATCH the error on the old code and then PASS on the
fixed code. So every check runs twice, on the scripts as they were at an old revision and at the new one, each
extracted with `git archive` into its own temporary tree, each in its own process, on synthetic data, on the CPU.

A check exits 0 when the property holds, 10 when it is violated, anything else when the check itself broke.
Expected: old -> 10 (caught), new -> 0 (holds).

  qat_train22b       train22b.py trains through the integer arithmetic (a training forward with quantize=True)
  init_train22b      train22b.py keeps the untrained network when no trained epoch beats it
  init_kws_train     kws_train.py keeps step 0 when no later evaluation beats it
  exit_step30b       step30b.py exits non-zero when a required decoder check fails
  exit_baseline      baseline.py exits non-zero when the reference hashes or the audit fail
  exit_kws_exact     kws_exact.py exits non-zero when a clip is not bit-exact
  exit_judge_b       kws_judge_b.py exits non-zero when its chosen lambda did not converge
  check_catches_planted  the tree's own conf.py check flags every planted violation that a static check can see
                     (machine places written six ways, a marker abused, a file that does not parse, class lists over
                     several lines and in .json, a copied setting string, seed, count; Zcode team chat 206)
  resume_keeps_best_float  an interrupted run resumed with --resume keeps the best float state (Anti team chat 205)
  hook_refuses_bad_commit  the tree's hooks refuse a commit that adds a machine place (Mike team chat 208)
  check_catches_planted_2  new kinds (Zcode team chat 213): cwd, the interpreter prefix, location variables, system folders,
                     parameters by name, code inside results/ and phone/
  check_requires_hooks     the check reports hooks that are not enabled where it runs
  hook_refuses_nonascii_path  pre-commit sees a machine place in a file whose name is not ASCII
  prepush_scans_outgoing   pre-push refuses a push whose outgoing commit (made with --no-verify on another branch)
                     adds a machine place
  resume_continues_exactly an interrupted and resumed run ends with the same weights as an uninterrupted one
  commitmsg_accepts_merge  commit-msg lets git's own merge message through
  check_scans_recorded_text  a committed log or result file with a machine place is a finding, and conf.py
                     scrub removes this machine's places from a traceback
  prepush_history_range  pre-push over a range of several commits: an old literal and a path in recorded text in
                     the middle of the history pass (Mike team chat 222), a machine place in code there is refused
  check_catches_escaped_unc  a UNC share written escaped (repr, JSON) is a finding in code and in recorded text
  cublas_set_before_torch  kws_train.py and kws_speed.py set CUBLAS_WORKSPACE_CONFIG before importing torch, so
                     --deterministic runs on CUDA (the first speed check stopped without it)
  harness_ignores_git_dir  run under a hook's GIT_DIR, the harness's checks leave that repository alone (a pre-push
                     run had reinitialised the real repository as bare)
  prepush_skips_upstream_commits  a push of a merge of upstream is not refused for upstream's own published
                     commits (an own commit with a machine place is still refused: prepush_scans_outgoing)
  check_allows_std_devices  a shell line redirecting to the null device or a std stream is no finding; a device
                     of one machine still is (Zcode team chat 269)
  hash_same_on_crlf_clone  on a clone with core.autocrlf=true settings.json has the sha256 of its committed bytes,
                     the one the dated notes record (Zcode team chat 286)
  eval_refuses_repeated_seed  kws_eval.py refuses three runs that are not three different seeds of one graph
  eval_keeps_existing_out  kws_eval.py does not overwrite an existing result file
  eval_checks_arrays   kws_eval.py refuses arrays whose classes differ from the committed manifest's
  eval_records_inputs  kws_eval.py writes the sha256 of every input, the seeds and the code state into its result
  eval_code_state_own_output  the "folder differs from the commit" flag stays false for untracked files in
                     results/ (the run's own log) and turns true for a changed tracked script or a new untracked one
  run_eval_val_keeps_record  run_eval.sh val names the commit in its record and, run again on that commit, refuses
                     before its log is touched (Zcode team chat 293)
  run_eval_seeds_checked_first  run_eval.sh test with a repeated seed refuses before results/kws/test is made or a
                     feature is built
  run_eval_failure_says_next  a failed step of run_eval.sh test says no statistics were computed and how to try again
  The outside review of f06a7a9 (team chat 320) and Zcode's additions (323):
  run_eval_claims_atomically  two run_eval.sh test runs started together: only one builds features, the other is
                     refused
  run_eval_preflight_before_reading  one checkpoint under two seeds' names is refused before results/kws/test is
                     made or a feature is built; with the right checkpoint the run goes on (control)
  eval_refuses_unconverged_judge  kws_eval.py refuses a (B) whose judge_b.json says converged is false
  judge_b_no_weights_unconverged  kws_judge_b.py writes no weights when its chosen lambda did not converge
  eval_marks_statistics_start  kws_eval.py leaves <out>.started behind when it stops before its result is written
  run_eval_started_not_retried  a run_eval.sh test that stopped after the statistics started says do not run again
  eval_test_refuses_dirty_tree  kws_eval.py --part test refuses a folder that differs from its commit before it
                     reads anything; on a clean one it writes its result (control)
  exact_refuses_empty_run  kws_exact.py refuses --chunk -1 and an empty input instead of reporting bit-exact;
                     with a faithful decoder it passes and records every frame compared (control)
  features_train_needs_hashes  kws_features.py refuses to build the training part without --hashes; the check
                     passes only on that refusal (a no-op build fails it) and the part builds with the hash list
  train_checks_array_meta  kws_train.py refuses arrays that differ from their meta file; matching ones train
  The second outside review, of 3d5a564 (team chat 335), and Zcode's correction (338):
  exact_compares_every_frame  kws_exact.py compares every frame of a clip after its first mismatch: clips x frames
                     comparisons made, as many as the report says, and a non-zero exit
  train_checks_labels  kws_train.py refuses train or val labels other than the audited ones (two swapped, every
                     class still there); the audited ones train
  judge_b_checks_labels  kws_judge_b.py refuses the same; the audited ones are fitted
  judge_b_new_folder  kws_judge_b.py refuses a folder that already holds a judge and leaves its files as they were
  eval_refuses_other_manifest  kws_eval.py refuses a --manifest other than the committed one before it reads
                     anything, even when the arrays name that other manifest
  The third outside review, of a276486, its two non-blocking findings (fixed after the test, Mike team chat 351):
  loader_checks_label_dtype  kws_arrays.load_checked refuses bool, float and out-of-range labels; integer class
                     indices load
  loader_checks_committed_x  load_checked refuses x whose rows were swapped together with a rewritten meta file
                     beside it: x is checked against the committed copy of the meta file too
  eval_checks_label_dtype  kws_eval.py refuses val or test labels stored as bool or float (equal to the
                     manifest's classes after a cast to their type, Zcode team chat 389); integer ones are evaluated
  label_audit_refuses_bool  the label audit refuses training labels stored as bool, which equal classes 0 and 1
                     after a cast; as integers they are audited
  The outside review of the pull request, at 0338ca2:
  params_count_dependencies  parameter_count equals the count by dependency, back from the score pixels through the
                     pixel maps (v0 12,208, v1 13,480); the scores' gradient reaches entries outside the active MBs
  noclip_exact_at_any_size  without the 0..255 limits, scores at the tables' limits equal a Python-integer reference
                     (int64 wrapped); forward(mode="noclip") beyond int64 raises instead of returning a wrapped number
  web_export_distinct_names  v0 and v1 of one seed are exported as two streams; two checkpoints with one name are
                     refused before anything is written
  no_hardcoding      the committed code names no machine place, no folder of the experiment and copies no
                     registered parameter outside settings.json (the CURRENT conf.py check, applied to each tree)
plus checks of the new code only (no old error to catch there, said so in the table):
  qat_kws_train      kws_train.py trains through the integer arithmetic
  label_audit_catches_swap  kws_arrays.py, on arrays built by kws_features.py from a small dataset, writes its record;
                     with two training labels swapped it refuses and writes none

Usage: python scripts/test_regressions.py [--new HEAD] [--only NAME ...]
"""
from __future__ import annotations

import argparse
import io
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[2]
PY = sys.executable
OLD_STAGE2 = "123a95a"      # the pushed state the outside review read
OLD_STAGE3 = "5d52f9d"      # stage 3 code before the review fixes
OLD_JUDGE = "7b1601a"       # kws_judge_b.py before the convergence gate (Zcode #187)
OLD_CONF = "dac5ce7"        # before settings.json / local.json (Mike team chat 198)
OLD_REVIEW2 = "80cbb9f"     # before the fixes of the reviews in team chat 205-206 and the hooks of team chat 208
OLD_REVIEW3 = "8ec7823"     # before the fixes of the reviews in team chat 212-213 (hook holes, broader check)
OLD_TEXT = "3a68d4f"        # before recorded text (logs, results) was checked for machine places
OLD_REVIEW4 = "cb9037a"     # before the fixes of the reviews in team chat 220-221 and Mike 222
OLD_CUBLAS = "7d7e18c"       # before the cuBLAS workspace was set for deterministic CUDA (the speed check stopped)
OLD_GITDIR = "edd118e"       # before the checks stopped inheriting GIT_DIR from a hook (the pre-push run made the repo bare)
OLD_UPSTREAM = "c8f3a6a"     # before pre-push skipped commits already on a remote (the upstream merge was refused)
OLD_DEVNULL = "4b04756"      # before the standard devices (null, std streams) stopped counting as machine places
OLD_EOL = "23c0a08"          # before .gitattributes kept this folder's text files LF on every checkout
OLD_EVAL = "983fa5e"         # kws_eval.py before the guards of Zcode team chat 286
OLD_CODESTATE = "a891771"    # before the code state stopped counting the run's own output as a change
OLD_RUNEVAL = "3d1a92c"      # run_eval.sh before the fixes of Zcode team chat 293
OLD_GUARDS = "f06a7a9"       # the state the outside review of team chat 320 read (one-time test guards)
OLD_REVIEW5 = "3d5a564"      # the state the second outside review of team chat 335 read
OLD_REVIEW6 = "a276486"      # the state the third outside review read (its two non-blocking findings)
OLD_REVIEW7 = "0338ca2"      # the state the outside review of the pull request read
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import conf  # noqa: E402

PRELUDE = r'''
import os, sys, json, copy, pathlib, tempfile, types
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # an empty value does not hide the card here (Zcode #187)
import numpy as np, torch
scripts_dir, codec = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])   # found by the harness, not named
sys.path.insert(0, str(scripts_dir))
sys.path.insert(1, str(codec))
sys.dont_write_bytecode = True
torch.manual_seed(0)
HOLDS, VIOLATED = 0, 10
import atexit, shutil as _sh
_made = []
_mk = tempfile.mkdtemp
def _mkdtemp(*a, **k):
    d = _mk(*a, **k); _made.append(d); return d
tempfile.mkdtemp = _mkdtemp
atexit.register(lambda: [_sh.rmtree(d, ignore_errors=True) for d in _made])
def verdict(ok, why):
    print(("HOLDS: " if ok else "VIOLATED: ") + why, flush=True)
    sys.exit(HOLDS if ok else VIOLATED)
def write_meta(feats):
    """meta files for synthetic train/val arrays, as kws_features.py writes them, the tree's label audit record for
    their labels, as kws_arrays.py writes it, and the tree's committed copies of the meta files next to it, as
    run_cpu_chain.sh commits them (kws_train.py and kws_judge_b.py check all three)"""
    import hashlib as _h
    man = scripts_dir.parent / "results" / "kws" / "manifest.json"
    msha = _h.sha256(man.read_bytes()).hexdigest() if man.exists() else None
    pin = {"manifest_sha256": msha, "files": {}}
    for part in ("train", "val"):
        xa = np.load(pathlib.Path(feats) / f"{part}_x.npy")
        (pathlib.Path(feats) / f"{part}_meta.json").write_text(json.dumps(
            {"x_sha256": _h.sha256(np.ascontiguousarray(xa).tobytes()).hexdigest(), "manifest_sha256": msha}))
        pin["files"][f"{part}_y.npy"] = _h.sha256((pathlib.Path(feats) / f"{part}_y.npy").read_bytes()).hexdigest()
    if man.exists():
        (man.parent / "labels.json").write_text(json.dumps(pin))
        for part in ("train", "val"):
            (man.parent / f"{part}_meta.json").write_text((pathlib.Path(feats) / f"{part}_meta.json").read_text())
'''

TRAIN22B_FAKES = r'''
import train22b as T
args = types.SimpleNamespace(device="cpu", seed=0, gpu_frac=0.28, cache="unused", target="logmag",
                             epochs1=1, epochs2=1, lr1=0.1, lr2=0.05, pool=2, repool=5, batch=2, val_stride=4,
                             freq_channel=False, ridge=[1e-6])
work = pathlib.Path(tempfile.mkdtemp())
(work / "m.json").write_text("{}")
args.manifest, args.out = str(work / "m.json"), str(work / "out")
rng = np.random.default_rng(0)
T.Store = lambda path: None
T.train_pool = lambda sp, nz, n, seed, target: (rng.integers(0, 256, (2, T.TILE, T.TILE)).astype(np.uint8),
                                                 rng.integers(0, 256, (2, T.BINS, T.BLOCK)).astype(np.uint8))
T.val_blocks = lambda man, sp, nz, stride: ([], rng.integers(0, 256, (2, T.TILE, T.TILE)).astype(np.uint8))
'''

EVAL_FAKES = r'''
import hashlib, kws_graph, kws_carrier as kc, conf as tree_conf
exp = scripts_dir.parent
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
speech = [c for c in range(len(tree_conf.CLASSES)) if c != tree_conf.SILENCE]
entries = [{"path": f"w{i}.wav", "sha256": "-", "class": c, "speaker": f"s{i % 3}"}
           for i, c in enumerate(speech * 2)]
silence = [{"path": "n.wav", "sha256": "-", "start": 0, "class": tree_conf.SILENCE, "speaker": ""} for _ in range(2)]
raw = json.dumps({"parts": {"val": {"entries": entries, "silence": silence},
                            "test": {"entries": entries, "silence": silence}, "test_full": {"entries": entries}}}).encode()
(exp / "results" / "kws").mkdir(parents=True, exist_ok=True)
(exp / "results" / "kws" / "manifest.json").write_bytes(raw)          # the default the new code reads
items = entries + silence
F = tree_conf.S["features"]
x = rng.integers(0, 256, (len(items), F["n_mel"], F["n_frames"])).astype(np.uint8)
y = np.array([e["class"] for e in items], dtype=np.int64)
spk = np.array([e["speaker"] for e in items], dtype=np.str_)
feats = work / "feats"; feats.mkdir()
def save_arrays(y=y, part="val"):
    n = len(entries) if part == "test_full" else len(items)          # the full list has no silence
    np.save(feats / f"{part}_x.npy", x[:n]); np.save(feats / f"{part}_y.npy", y[:n])
    np.save(feats / f"{part}_spk.npy", spk[:n])
    (feats / f"{part}_meta.json").write_text(json.dumps({"manifest_sha256": hashlib.sha256(raw).hexdigest(),
                                                         "x_sha256": hashlib.sha256(x[:n].tobytes()).hexdigest()}))
save_arrays()
graph = sorted(kws_graph.GRAPHS)[0]
runs = []
for s in range(3):
    m = kc.Carrier(kws_graph.GRAPHS[graph](seed=s))
    d = work / f"seed{s}"; d.mkdir()
    torch.save({"state": m.state_dict(), "graph": graph, "seed": s, "step": 0,
                "tables": {k: torch.from_numpy(v).to(torch.int32) for k, v in m.int_tables().items()}}, d / "best.pt")
    runs.append(str(d / "best.pt"))
jd = work / "judge"; jd.mkdir()
np.save(jd / "judge_b_W.npy", rng.normal(size=(len(tree_conf.CLASSES), x[0].size)))
np.save(jd / "judge_b_b.npy", np.zeros(len(tree_conf.CLASSES)))
def set_judge(converged=True):
    """(B)'s record in the judge folder and as committed (the preflight compares them)"""
    rec = json.dumps({"chosen_lambda": 0.5, "val_acc_chosen": 0.5, "converged": converged})
    (jd / "judge_b.json").write_text(rec)
    (exp / "results" / "kws" / "judge_b.json").write_text(rec)
set_judge()
sha_of = lambda f: hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
(exp / "results" / "kws" / "judge_b_weights.sha256").write_text(
    "".join(f"{sha_of(jd / n)} *judge/{n}\n" for n in ("judge_b_W.npy", "judge_b_b.npy")))
(exp / "results" / "kws" / "train").mkdir(parents=True, exist_ok=True)
for s, r in enumerate(runs):                       # the committed sha256 of each checkpoint
    (exp / "results" / "kws" / "train" / f"{graph}_seed{s}_best.sha256").write_text(
        f"{sha_of(r)} *train/{graph}_seed{s}/best.pt\n")
out = work / "result.json"
started = out.with_name(out.name + ".started")
def clear():
    for f in (out, started):
        if f.exists():
            f.unlink()
def run_eval(run_list, part="val", extra=()):
    """kws_eval.py's main (the rehearsal part by default); returns the SystemExit code (None when it finished)"""
    import kws_eval as E
    sys.argv = ["kws_eval.py", "--part", part, *(["--open-test"] if part == "test" else []), "--device", "cpu",
                "--threads", "4", "--feats", str(feats), "--runs", *run_list, "--judge", str(jd), "--out", str(out),
                *extra]
    try:
        E.main()
    except SystemExit as e:
        return e.code
    return None
'''

RUN_EVAL_FAKES = r'''
import shutil, subprocess as sp
exp = scripts_dir.parent
# this copy of the tree carries the committed reading of the test once it is made (3694aa4); run_eval.sh then
# rightly refuses with "exists", so the checks of its test mode run on a copy without it (Zcode team chat 368)
shutil.rmtree(exp / "results" / "kws" / "test", ignore_errors=True)
work = pathlib.Path(tempfile.mkdtemp())
build = work / "build"
for s in range(3):                                     # run_eval.sh only checks that the three run files exist
    (build / "kws" / "train" / f"g_seed{s}").mkdir(parents=True)
    (build / "kws" / "train" / f"g_seed{s}" / "best.pt").write_bytes(b"run")
(exp / "local.json").write_text(json.dumps({"build_dir": str(build), "cpu_threads": 3, "data_root": str(work / "data")}))
mark = work / "features_ran"
real_eval = (scripts_dir / "kws_eval.py").read_text()
# stand-ins for the steps run_eval.sh calls: what is checked here is the script around them
(scripts_dir / "kws_eval.py").write_text(
    "import os, sys\nout = sys.argv[sys.argv.index('--out') + 1]\n"
    "if '--preflight' in sys.argv:\n    print('PREFLIGHT_OK'); sys.exit(0)\n"
    "if os.environ.get('EVAL_STARTS'):\n    open(out + '.started', 'x').write('{}')\n"
    "    print('stopped after the statistics started'); sys.exit(1)\n"
    "for i in range(7):\n    print('line', i)\n"
    "try:\n    open(out, 'x').write('{}')\n"
    "except FileExistsError:\n    print('refused: exists'); sys.exit(1)\n")
(scripts_dir / "kws_features.py").write_text(
    "import os, sys, time, pathlib\nopen(os.environ['FEATURES_MARK'], 'a').write('ran\\n')\n"
    "time.sleep(float(os.environ.get('FEATURES_SLEEP', '0')))\n"
    "if not os.environ.get('FEATURES_OK'):\n    print('no data'); sys.exit(1)\n"
    "a = sys.argv\nd = pathlib.Path(a[a.index('--out') + 1]); d.mkdir(parents=True, exist_ok=True)\n"
    "(d / (a[a.index('--part') + 1] + '_meta.json')).write_text('{}')\n")
(scripts_dir / "kws_exact.py").write_text("print('all frames bit-exact (stand-in)')\n")
clean = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
if os.name == "nt":       # Git for Windows' bash: the one on PATH may be another (WSL's)
    ep = pathlib.Path(sp.run(["git", "--exec-path"], capture_output=True, text=True, check=True).stdout.strip())
    bash = str(ep.parents[2] / "bin" / "bash.exe")
else:
    bash = shutil.which("bash")
sh_env = lambda **e: dict(clean, PY=sys.executable.replace(chr(92), "/"), FEATURES_MARK=str(mark), **e)
def run_eval_sh(*args, **e):
    r = sp.run([bash, "results/kws/run_eval.sh", *args], cwd=exp, capture_output=True, text=True, env=sh_env(**e))
    return r.returncode, r.stdout + r.stderr
'''

CHECKS = {
    "qat_train22b": (OLD_STAGE2, PRELUDE + TRAIN22B_FAKES + r'''
seen = []
orig = T.SiliconResNet32.forward
def fwd(self, x, quantize=True, leaky=0.01):
    if torch.is_grad_enabled():
        seen.append(bool(quantize))
    return orig(self, x, quantize=quantize, leaky=leaky)
T.SiliconResNet32.forward = fwd
T.score = lambda vs, X, pred, target: {"delta": 0.0}
T.run(args)
verdict(any(seen), f"{len(seen)} training forwards, {sum(seen)} with quantize=True")
'''),
    "init_train22b": (OLD_STAGE2, PRELUDE + TRAIN22B_FAKES + r'''
init = {}
orig_init = T.SiliconResNet32.__init__
def init_hook(self, *a, **k):
    orig_init(self, *a, **k)
    init["state"] = copy.deepcopy(self.state_dict())
T.SiliconResNet32.__init__ = init_hook
calls = []
def score(vs, X, pred, target):     # the untrained network scores best; every trained epoch is worse
    calls.append(1)
    return {"delta": 1.0 if len(calls) == 1 else -1.0}
T.score = score
T.run(args)
best = torch.load(pathlib.Path(args.out) / "best_seed0.pt", map_location="cpu")
same = all(torch.equal(best[k], init["state"][k]) for k in init["state"])
verdict(same, "best_seed0.pt " + ("is" if same else "is not") + " the untrained network")
'''),
    "init_kws_train": (OLD_STAGE3, PRELUDE + r'''
import kws_train as K
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
for p, n in (("train", 24), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, 40, 98)).astype(np.uint8))
    np.save(work / f"{p}_y.npy", np.arange(n) % 12)
write_meta(work)
calls = []
def acc(model, g, x, y, batch, mode="exact"):
    if mode == "exact":
        calls.append(1)
    a = 0.9 if (mode == "exact" and len(calls) == 1) else 0.1     # step 0 is the best; later all worse
    return {"acc": a, "tie_share": 0.0, "acc_ties_by_class_order": a, "per_class": [a] * 12}
K.accuracy_exact = acc
sys.argv = ["kws_train.py", "--feats", str(work), "--out", str(work / "out"), "--device", "cpu",
            "--steps-float", "2", "--steps-qat", "2", "--batch", "2", "--eval-every", "2", "--eval-batch", "8"]
try:
    K.main()
except SystemExit as e:
    if e.code not in (None, 0):
        raise
ck = torch.load(work / "out" / "v0_seed0" / "best.pt", map_location="cpu")
verdict(ck["step"] == 0, f"best.pt is from step {ck['step']}")
'''),
    "qat_kws_train": (None, PRELUDE + r'''
import kws_train as K, kws_carrier as kc
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
for p, n in (("train", 24), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, 40, 98)).astype(np.uint8))
    np.save(work / f"{p}_y.npy", np.arange(n) % 12)
write_meta(work)
seen = []
orig = kc.Carrier.forward
def fwd(self, x, mode="qat", leaky=0.01):
    if torch.is_grad_enabled():
        seen.append(mode)
    return orig(self, x, mode=mode, leaky=leaky)
kc.Carrier.forward = fwd
sys.argv = ["kws_train.py", "--feats", str(work), "--out", str(work / "out"), "--device", "cpu",
            "--steps-float", "2", "--steps-qat", "2", "--batch", "2", "--eval-every", "2", "--eval-batch", "8"]
K.main()
verdict("qat" in seen, f"training forwards by mode: {sorted(set(seen))}, qat {seen.count('qat')}")
'''),
    "exit_step30b": (OLD_STAGE2, PRELUDE + r'''
import step30b as S
S.run_ffmpeg = lambda pre, post, path: (0, bytes(S.W * S.H * 2), "")    # decodes, but to the wrong pixels
sys.argv = ["step30b.py", tempfile.mkdtemp()]
code = 0
try:
    S.main()
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else 1
verdict(code != 0, f"exit code {code} with every decoder giving wrong frames")
'''),
    "exit_baseline": (OLD_STAGE2, PRELUDE + r'''
import baseline as Bl
Bl.run_demo = lambda tag, hw, extra, timeout=None: ({"exit_code": 0, "stdout": "", "stderr": "", "verify_lines": [],
                                                     "stream": "fake.h264", "stream_sha256": "0" * 64, "stream_bytes": 0},
                                                    Bl.RAW / "fake.h264")
Bl.probe_size = lambda stream: {"width": 16, "height": 16, "pix_fmt": "gray"}
def decode(stream, w, h, pre, timeout=None, post_input=()):
    return {"exit_code": 0, "stderr": "", "bytes": 33 * 256, "frame_count": 33, "trailing_bytes": 0,
            "frames": [{"frame": i, "md5": "0" * 32, "sha256": str(i)} for i in range(33)]}   # wrong hashes
Bl.decode = decode
Bl.run = lambda cmd, timeout=None, text=True: (1, "", "audit failed")                        # the audit fails too
code = 0
try:
    Bl.main()
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else 1
verdict(code != 0, f"exit code {code} with both reference hashes wrong and the audit failing")
'''),
    "exit_kws_exact": (OLD_STAGE3, PRELUDE + r'''
import kws_exact as E, kws_carrier as kc, kws_graph
work = pathlib.Path(tempfile.mkdtemp())
g = kws_graph.GRAPHS["v0"](seed=0)
m = kc.Carrier(g)
torch.save({"state": m.state_dict(), "graph": "v0", "seed": 0, "step": 0,
            "tables": {k: torch.from_numpy(v) for k, v in m.int_tables().items()}}, work / "ck.pt")
np.save(work / "val_x.npy", np.random.default_rng(0).integers(0, 256, (2, 40, 98)).astype(np.uint8))
E.decode = lambda stream, W, H, decoder: np.zeros((2 * (len(g.layers) + 1), H, W), np.uint8)   # wrong frames
sys.argv = ["kws_exact.py", "--ckpt", str(work / "ck.pt"), "--feats", str(work), "--part", "val",
            "--decoder", "sw", "--out", str(work / "r.json")]
code = 0
try:
    E.main()
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else 1
verdict(code != 0, f"exit code {code} with no clip bit-exact")
'''),
    "exit_judge_b": (OLD_JUDGE, PRELUDE + r'''
import kws_judge_b as J
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
for p, n in (("train", 48), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, 40, 98)).astype(np.uint8))
    np.save(work / f"{p}_y.npy", np.arange(n) % 12)
write_meta(work)
J.SOLVER["max_iter"] = 1          # the solver stops long before it converges
sys.argv = ["kws_judge_b.py", "--feats", str(work), "--out", str(work / "out"), "--device", "cpu"]
code = 0
try:
    J.main()
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else 1
verdict(code != 0, f"exit code {code} with the chosen lambda stopped at max_iter")
'''),
    "check_catches_planted": (OLD_REVIEW2, PRELUDE + r'''
import importlib, shutil, subprocess as sp
exp = scripts_dir.parent
# the tree's own check lists files with git: make this copy a repository (its committed files, as extracted)
sp.run(["git", "init", "-q", str(scripts_dir.parent.parent)], check=True)
sp.run(["git", "-C", str(scripts_dir.parent.parent), "add", "-A"], check=True)
for m in [m for m in sys.modules if m == "conf"]:
    del sys.modules[m]
tree_conf = importlib.import_module("conf")
S = json.loads((exp / "settings.json").read_text())
cls = json.loads((exp / "settings.json").read_text())["data"]["targets"][:3]
bs = chr(92)
drive = "C" + ":" + "/" + "Users/someone/state.json"
planted = {
  "drive":      f'p = "{drive}"',
  "env":        'h = os.environ["USER' + 'PROFILE"]',
  "expand_vars": 'h = os.path.expand' + 'vars("%LOCAL' + 'APPDATA%")',
  "getcwd":     'h = os.get' + 'cwd()',
  "home":       'p = "/ho' + 'me/someone/kws"',
  "unc":        'p = r"' + bs * 2 + 'server' + bs + 'share' + bs + 'x"',
  "marker":     f'q = "{drive}"  # check: ' + 'pattern definition',
  "seed":       f'SEED = {S["data"]["seed"]}',
  "nfft":       f'N = {S["features"]["nfft"]}',
  "n_mel":      f'M = {S["features"]["n_mel"]}',
  "count":      f'K = {len(S["data"]["targets"]) + len(S["data"]["extra_classes"])}',
  "noise_dir":  f'd = "{S["data"]["noise_dir"]}"',
  "folder":     f'x = "{exp.name}"',
}
lines = ["import os"] + list(planted.values()) + ["cls = ["] + [f'    "{c}",' for c in cls] + ["]"]
(scripts_dir / "kws_planted.py").write_text("\n".join(lines) + "\n")
(scripts_dir / "kws_broken.py").write_text("def broken(:\n    return 1\n")
(scripts_dir / "planted.json").write_text(json.dumps({"classes": cls}))
sp.run(["git", "-C", str(scripts_dir.parent.parent), "add", "-A"], check=True)   # tracked, as a commit would have them
import contextlib, io as _io
buf = _io.StringIO()
with contextlib.redirect_stdout(buf):
    tree_conf.check(exp)
out = buf.getvalue().splitlines()
hit = lambda f, ln: any(o.startswith(f"scripts/{f}:{ln}:") for o in out)
missed = [k for i, k in enumerate(planted, start=2) if not hit("kws_planted.py", i)]
if not any(o.startswith("scripts/kws_planted.py:") and "class list" in o for o in out):
    missed.append("class list over several lines")
if not any(o.startswith("scripts/kws_broken.py:") for o in out):
    missed.append("a file that does not parse")
if not any(o.startswith("scripts/planted.json:") for o in out):
    missed.append("class list in .json")
n = len(planted) + 3
verdict(not missed, f"caught {n - len(missed)} of {n}" + (f"; missed: {', '.join(missed)}" if missed else ""))
'''),
    "resume_keeps_best_float": (OLD_REVIEW2, PRELUDE + r'''
import kws_train as K
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
nm, nf = 40, 98
try:
    import conf as _c
    nm, nf = _c.S["features"]["n_mel"], _c.S["features"]["n_frames"]
except Exception:
    pass
for p, n in (("train", 24), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, nm, nf)).astype(np.uint8))
    np.save(work / f"{p}_y.npy", np.arange(n) % 12)
write_meta(work)
calls = {"exact": 0, "float": 0}
class Interrupt(Exception):
    pass
def acc(model, g, x, y, batch, mode="exact"):
    if mode in calls:
        calls[mode] += 1
    if mode == "exact" and calls["exact"] == 3:
        raise Interrupt()                      # the run stops before its third evaluation (step 4)
    a = {1: 0.2, 2: 0.9}.get(calls["float"], 0.3) if mode == "float" else 0.1   # float best at step 2
    return {"acc": a, "tie_share": 0.0, "acc_ties_by_class_order": a, "per_class": [a] * 12}
K.accuracy_exact = acc
args = ["kws_train.py", "--feats", str(work), "--out", str(work / "out"), "--device", "cpu", "--steps-float", "4",
        "--steps-qat", "2", "--batch", "2", "--eval-every", "2", "--eval-batch", "8"]
sys.argv = args
try:
    K.main()
except Interrupt:
    pass
run = work / "out" / "v0_seed0"
sys.argv = args + ["--resume", str(run / "checkpoint.pt")]
K.main()
bf = torch.load(run / "best_float.pt", map_location="cpu")
verdict(bf["step"] == 2, f"best_float.pt is from step {bf['step']} (the best float evaluation was step 2)")
'''),
    "hook_refuses_bad_commit": (OLD_REVIEW2, PRELUDE + r'''
import shutil, subprocess as sp
exp = scripts_dir.parent
repo = pathlib.Path(tempfile.mkdtemp())
shutil.copytree(exp, repo / exp.name)
shutil.copytree(codec, repo / codec.name)
g = lambda *a: sp.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                      capture_output=True, text=True)
g("init", "-q")
g("add", "-A")
g("commit", "-q", "--no-verify", "-m", "chore: base")
if (repo / exp.name / "hooks").is_dir():
    g("config", "core.hooksPath", f"{exp.name}/hooks")
bad = repo / exp.name / "scripts" / "kws_bad.py"
bad.write_text('LEASE = "' + "C" + ":" + "/" + 'Users/someone/lease.json"\n')
g("add", "-A")
r = g("commit", "-q", "-m", "feat(speech): add a file")
verdict(r.returncode != 0, ("refused: " + (r.stderr.strip().splitlines() or ["?"])[-1][:80]) if r.returncode
        else "the commit with a machine place went through")
'''),
    "check_catches_planted_2": (OLD_REVIEW3, PRELUDE + r'''
import importlib, subprocess as sp
exp = scripts_dir.parent
root = scripts_dir.parent.parent
sp.run(["git", "init", "-q", str(root)], check=True)
for m in [m for m in sys.modules if m == "conf"]:
    del sys.modules[m]
tree_conf = importlib.import_module("conf")
S = json.loads((exp / "settings.json").read_text())
sl = "/"
planted = {
  "path_cwd":    "p = pathlib.Path.c" + "wd()",
  "sys_prefix":  "p = sys.pre" + "fix",
  "conda":       'p = os.get' + 'env("CONDA_' + 'PREFIX")',
  "programs":    'p = os.envi' + 'ron["PROGRAM' + 'FILES"]',
  "etc":         'p = "' + sl + 'etc' + sl + 'hosts"',
  "usr":         'p = "' + sl + 'usr' + sl + 'lib' + sl + 'x"',
  "tmp":         'p = "' + sl + 'tmp' + sl + 'x"',
  "dev":         'p = "' + sl + 'dev' + sl + 'nvidia0"',
  "batch":       f'batch = {S["train"]["batch"]}',
  "lr_float":    f'lr_float = {S["train"]["lr_float"]}',
  "add_arg":     f'ap.add_argument("--nvdec-threads", type=int, default={S["exact"]["nvdec_threads"]})',
}
(scripts_dir / "kws_planted2.py").write_text("import os, sys, pathlib\n" + "\n".join(planted.values()) + "\n")
drive = "C" + ":" + "/" + "Users/someone/x"
(exp / "results" / "planted_run.sh").write_text(f'cd "{drive}"\n')
(exp / "phone").mkdir(exist_ok=True)
(exp / "phone" / "planted.html").write_text(f'<script>fetch("{drive}")</script>\n')
sp.run(["git", "-C", str(root), "add", "-A"], check=True)
import contextlib, io as _io
buf = _io.StringIO()
with contextlib.redirect_stdout(buf):
    tree_conf.check(exp)
out = buf.getvalue().splitlines()
missed = [k for i, k in enumerate(planted, start=2) if not any(o.startswith(f"scripts/kws_planted2.py:{i}:") for o in out)]
if not any(o.startswith("results/planted_run.sh:") for o in out):
    missed.append("a run script in results/")
if not any(o.startswith("phone/planted.html:") for o in out):
    missed.append("a page in phone/")
n = len(planted) + 2
verdict(not missed, f"caught {n - len(missed)} of {n}" + (f"; missed: {', '.join(missed)}" if missed else ""))
'''),
    "check_requires_hooks": (OLD_REVIEW3, PRELUDE + r'''
import importlib, subprocess as sp
exp = scripts_dir.parent
root = scripts_dir.parent.parent
sp.run(["git", "init", "-q", str(root)], check=True)
sp.run(["git", "-C", str(root), "add", "-A"], check=True)
for m in [m for m in sys.modules if m == "conf"]:
    del sys.modules[m]
tree_conf = importlib.import_module("conf")
import contextlib, io as _io
buf = _io.StringIO()
with contextlib.redirect_stdout(buf):
    code = tree_conf.check(exp)
said = [o for o in buf.getvalue().splitlines() if o.startswith("hooks:")]
verdict(code != 0 and bool(said), (said[0][:90] if said else f"exit {code}, nothing said about the hooks"))
'''),
    "hook_refuses_nonascii_path": (OLD_REVIEW3, PRELUDE + r'''
import shutil, subprocess as sp
exp = scripts_dir.parent
repo = pathlib.Path(tempfile.mkdtemp())
shutil.copytree(exp, repo / exp.name)
shutil.copytree(codec, repo / codec.name)
g = lambda *a: sp.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                      capture_output=True, text=True)
g("init", "-q"); g("add", "-A"); g("commit", "-q", "--no-verify", "-m", "chore: base")
if (repo / exp.name / "hooks").is_dir():
    g("config", "core.hooksPath", f"{exp.name}/hooks")
name = "".join(chr(c) for c in (0x434, 0x430, 0x43d, 0x43d, 0x44b, 0x435)) + ".py"     # a Cyrillic file name
(repo / name).write_text('p = "' + "/" + "ho" + 'me/someone/x"\n', encoding="utf-8")
g("add", "-A")
r = g("commit", "-q", "-m", "feat(speech): add a file")
verdict(r.returncode != 0, "refused" if r.returncode else "the commit with a machine place in a non-ASCII file went through")
'''),
    "prepush_scans_outgoing": (OLD_REVIEW3, PRELUDE + r'''
import shutil, subprocess as sp
exp = scripts_dir.parent
repo, remote = pathlib.Path(tempfile.mkdtemp()), pathlib.Path(tempfile.mkdtemp())
shutil.copytree(exp, repo / exp.name)
shutil.copytree(codec, repo / codec.name)
for f in ("test_kws_data.py", "test_kws_carrier.py", "test_regressions.py"):
    (repo / exp.name / "scripts" / f).write_text("print('ok')\n")      # the pre-push tests, made trivial here
(repo / exp.name / "local.json").write_text(json.dumps({"python": sys.executable}))
g = lambda *a: sp.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                      capture_output=True, text=True)
sp.run(["git", "init", "-q", "--bare", str(remote)], check=True)
g("init", "-q", "-b", "main"); g("add", "-A"); g("commit", "-q", "--no-verify", "-m", "chore: base")
g("remote", "add", "origin", str(remote))
if (repo / exp.name / "hooks").is_dir():
    g("config", "core.hooksPath", f"{exp.name}/hooks")
first = g("push", "-q", "origin", "main")
g("checkout", "-q", "-b", "side")
(repo / exp.name / "scripts" / "kws_side.py").write_text('p = "' + "C" + ":" + "/" + 'Users/someone/x"\n')
g("add", "-A"); g("commit", "-q", "--no-verify", "-m", "feat(speech): side")
g("checkout", "-q", "main")
r = g("push", "-q", "origin", "side")
pushed = sp.run(["git", "-C", str(remote), "rev-parse", "--verify", "-q", "refs/heads/side"], capture_output=True).returncode == 0
if first.returncode != 0:
    print("the clean push itself was refused: " + first.stderr.strip()[-200:])
    sys.exit(1)
verdict(not pushed, "the side branch was refused" if not pushed else "the side branch with a machine place was pushed")
'''),
    "resume_continues_exactly": (OLD_REVIEW2, PRELUDE + r'''
import kws_train as K
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
nm, nf = 40, 98
try:
    import conf as _c
    nm, nf = _c.S["features"]["n_mel"], _c.S["features"]["n_frames"]
except Exception:
    pass
for p, n in (("train", 24), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, nm, nf)).astype(np.uint8))
    np.save(work / f"{p}_y.npy", np.arange(n) % 12)
write_meta(work)
real = K.accuracy_exact
state = {"exact": 0, "stop_at": None}
class Interrupt(Exception):
    pass
def acc(model, g, x, y, batch, mode="exact"):
    if mode == "exact":
        state["exact"] += 1
        if state["stop_at"] is not None and state["exact"] == state["stop_at"]:
            raise Interrupt()
    return real(model, g, x, y, batch, mode=mode)
K.accuracy_exact = acc
def args(out):
    return ["kws_train.py", "--feats", str(work), "--out", str(out), "--device", "cpu", "--steps-float", "4",
            "--steps-qat", "4", "--batch", "2", "--eval-every", "2", "--eval-batch", "8", "--seed", "3",
            "--deterministic"]       # without it two uninterrupted CPU runs differ too (index backward)
sys.argv = args(work / "a"); K.main()                          # uninterrupted
state["exact"], state["stop_at"] = 0, 3                        # stops before the evaluation of step 4
sys.argv = args(work / "b")
try:
    K.main()
except Interrupt:
    pass
state["stop_at"] = None
run = work / "b" / "v0_seed3"
sys.argv = args(work / "b") + ["--resume", str(run / "checkpoint.pt")]
K.main()
a = torch.load(work / "a" / "v0_seed3" / "checkpoint.pt", map_location="cpu")["state"]
b = torch.load(run / "checkpoint.pt", map_location="cpu")["state"]
same = all(torch.equal(a[k], b[k]) for k in a)
diff = sum(int((a[k] != b[k]).sum()) for k in a if a[k].dtype.is_floating_point)
verdict(same, "weights equal bit for bit" if same else f"{diff} weights differ after the resume")
'''),
    "commitmsg_accepts_merge": (OLD_REVIEW3, PRELUDE + r'''
import subprocess as sp
f = pathlib.Path(tempfile.mkdtemp()) / "msg"
f.write_text("Merge branch 'side' into main\n")
r = sp.run([sys.executable, str(scripts_dir / "hook_commitmsg.py"), str(f)], capture_output=True, text=True)
verdict(r.returncode == 0, "accepted" if r.returncode == 0 else "refused: " + r.stderr.strip()[:80])
'''),
    "check_scans_recorded_text": (OLD_TEXT, PRELUDE + r'''
import importlib, subprocess as sp
exp = scripts_dir.parent
root = scripts_dir.parent.parent
sp.run(["git", "init", "-q", str(root)], check=True)
(exp / "local.json").write_text(json.dumps({"build_dir": str(root / "b" / "build")}))
for m in [m for m in sys.modules if m == "conf"]:
    del sys.modules[m]
tree_conf = importlib.import_module("conf")
place = "C" + ":" + "/" + "Users/someone/run/kws_train.py"
(exp / "results" / "planted.log").write_text(f'  File "{place}", line 3\n')
(exp / "results" / "planted_result.json").write_text(json.dumps({"feats": place}))
sp.run(["git", "-C", str(root), "add", "-A"], check=True)
import contextlib, io as _io
buf = _io.StringIO()
with contextlib.redirect_stdout(buf):
    tree_conf.check(exp)
out = buf.getvalue().splitlines()
missed = [f for f in ("results/planted.log", "results/planted_result.json") if not any(o.startswith(f + ":") for o in out)]
scrub = getattr(tree_conf, "scrub", None)
mine = str(root / "b" / "build" / "x.npy")
if scrub is None or "build" in scrub(f"loaded {mine}").replace("<build_dir>", ""):
    missed.append("scrub of this machine's places")
verdict(not missed, "flagged and scrubbed" if not missed else "missed: " + ", ".join(missed))
'''),
    "prepush_history_range": (OLD_REVIEW4, PRELUDE + r'''
import shutil, subprocess as sp
exp = scripts_dir.parent
repo, remote = pathlib.Path(tempfile.mkdtemp()), pathlib.Path(tempfile.mkdtemp())
shutil.copytree(exp, repo / exp.name)
shutil.copytree(codec, repo / codec.name)
for f in ("test_kws_data.py", "test_kws_carrier.py", "test_regressions.py"):
    (repo / exp.name / "scripts" / f).write_text("print('ok')\n")      # the pre-push tests, made trivial here
(repo / exp.name / "local.json").write_text(json.dumps({"python": sys.executable}))
g = lambda *a: sp.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                      capture_output=True, text=True)
sp.run(["git", "init", "-q", "--bare", str(remote)], check=True)
g("init", "-q", "-b", "main"); g("add", "-A"); g("commit", "-q", "--no-verify", "-m", "chore: base")
g("remote", "add", "origin", str(remote))
g("config", "core.hooksPath", f"{exp.name}/hooks")
base = g("push", "-q", "origin", "main")
def step(rel, text, msg):
    f = repo / exp.name / rel
    if text is None:
        f.unlink()
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    g("add", "-A"); g("commit", "-q", "--no-verify", "-m", msg)
home = "C" + ":" + "/" + "Users/someone/run/x.py"
step("scripts/kws_tmp.py", "K = 12\n", "chore: an old literal")
step("scripts/kws_tmp.py", None, "chore: removed")
step("results/x.log", f'  File "{home}", line 1\n', "chore: a recorded path")
step("results/x.log", None, "chore: removed")
first = g("push", "-q", "origin", "main")
step("scripts/kws_bad.py", f'p = "{home}"\n', "chore: a path in code")
step("scripts/kws_bad.py", None, "chore: removed")
second = g("push", "-q", "origin", "main")
if base.returncode != 0:
    print("the base push was refused: " + base.stderr.strip()[-200:]); sys.exit(1)
ok = first.returncode == 0 and second.returncode != 0
verdict(ok, f"history with an old literal and a recorded path: {'pushed' if first.returncode == 0 else 'refused'}; "
            f"a path in code in the history: {'refused' if second.returncode else 'pushed'}")
'''),
    "check_catches_escaped_unc": (OLD_REVIEW4, PRELUDE + r'''
import importlib, subprocess as sp
exp = scripts_dir.parent
root = scripts_dir.parent.parent
sp.run(["git", "init", "-q", str(root)], check=True)
for m in [m for m in sys.modules if m == "conf"]:
    del sys.modules[m]
tree_conf = importlib.import_module("conf")
bs = chr(92)
(scripts_dir / "kws_unc.py").write_text('p = "' + bs * 4 + "server" + bs * 2 + 'share"\n')
(exp / "results" / "unc.json").write_text(json.dumps({"p": bs * 2 + "server" + bs + "share"}))
sp.run(["git", "-C", str(root), "add", "-A"], check=True)
import contextlib, io as _io
buf = _io.StringIO()
with contextlib.redirect_stdout(buf):
    tree_conf.check(exp)
out = buf.getvalue().splitlines()
missed = [f for f in ("scripts/kws_unc.py", "results/unc.json") if not any(o.startswith(f + ":") for o in out)]
verdict(not missed, "both caught" if not missed else "missed: " + ", ".join(missed))
'''),
    "cublas_set_before_torch": (OLD_CUBLAS, PRELUDE + r'''
import ast
bad = []
for name in ("kws_train.py", "kws_speed.py"):
    f = scripts_dir / name
    if not f.exists():
        bad.append(f"{name} missing")
        continue
    tree = ast.parse(f.read_text(encoding="utf-8"))
    set_line = import_line = None
    for node in tree.body:
        if import_line is None and isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                (a.name if isinstance(node, ast.Import) else (node.module or "")).split(".")[0] == "torch"
                for a in (node.names if isinstance(node, ast.Import) else [node])):
            import_line = node.lineno
        src = ast.get_source_segment(f.read_text(encoding="utf-8"), node) or ""
        if set_line is None and "CUBLAS_WORKSPACE_CONFIG" in src and "environ" in src:
            set_line = node.lineno
    if set_line is None or import_line is None or set_line > import_line:
        bad.append(f"{name}: set at {set_line}, torch imported at {import_line}")
verdict(not bad, "set before torch in both" if not bad else "; ".join(bad))
'''),
    "harness_ignores_git_dir": (OLD_GITDIR, PRELUDE + r'''
import importlib.util, subprocess as sp
spec = importlib.util.spec_from_file_location("treg", scripts_dir / "test_regressions.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
clean = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
victim = pathlib.Path(tempfile.mkdtemp()) / "victim"          # a stand-in for the real repository
sp.run(["git", "init", "-q", str(victim)], check=True, env=clean)
before = (victim / ".git" / "config").read_text()
os.environ["GIT_DIR"] = str(victim / ".git")                  # what git hands a pre-push hook
name = "prepush_scans_outgoing"                               # a check that makes its own repositories
T.run_check(name, T.CHECKS[name][1], (scripts_dir, codec, scripts_dir.parents[1]))
del os.environ["GIT_DIR"]
after = (victim / ".git" / "config").read_text()
changed = sorted(set(after.splitlines()) ^ set(before.splitlines()))
verdict(not changed, "the repository named by GIT_DIR is untouched" if not changed
        else "the repository named by GIT_DIR was rewritten: " + "; ".join(l.strip() for l in changed))
'''),
    "prepush_skips_upstream_commits": (OLD_UPSTREAM, PRELUDE + r'''
import shutil, subprocess as sp
exp = scripts_dir.parent
repo, fork, upstream = (pathlib.Path(tempfile.mkdtemp()) for _ in range(3))
shutil.copytree(exp, repo / exp.name)
shutil.copytree(codec, repo / codec.name)
for f in ("test_kws_data.py", "test_kws_carrier.py", "test_regressions.py"):
    (repo / exp.name / "scripts" / f).write_text("print('ok')\n")      # the pre-push tests, made trivial here
(repo / exp.name / "local.json").write_text(json.dumps({"python": sys.executable}))
g = lambda *a: sp.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                      capture_output=True, text=True)
for r in (fork, upstream):
    sp.run(["git", "init", "-q", "--bare", str(r)], check=True)
g("init", "-q", "-b", "main"); g("add", "-A"); g("commit", "-q", "--no-verify", "-m", "chore: base")
g("remote", "add", "origin", str(fork)); g("remote", "add", "upstream", str(upstream))
g("config", "core.hooksPath", f"{exp.name}/hooks")
g("push", "-q", "--no-verify", "upstream", "main")
base = g("push", "-q", "origin", "main")
g("checkout", "-q", "-b", "theirs")                       # upstream's own work, outside our folder, already published
(repo / "other").mkdir()
(repo / "other" / "demo.sh").write_text("command -v x >" + "/" + "dev/null && x\n")
g("add", "-A"); g("commit", "-q", "--no-verify", "-m", "Add other")
g("push", "-q", "--no-verify", "upstream", "theirs:main"); g("fetch", "-q", "upstream")
g("checkout", "-q", "main"); g("merge", "-q", "--no-ff", "--no-edit", "upstream/main")
merged = g("push", "-q", "origin", "main")
if base.returncode != 0:
    print("the base push was refused: " + base.stderr.strip()[-200:]); sys.exit(1)
verdict(merged.returncode == 0, "the merge of a published upstream commit was pushed" if merged.returncode == 0
        else "refused for upstream's commit: " + merged.stderr.strip()[-160:])
'''),
    "check_allows_std_devices": (OLD_DEVNULL, PRELUDE + r'''
import importlib, subprocess as sp
exp = scripts_dir.parent
root = scripts_dir.parent.parent
sp.run(["git", "init", "-q", str(root)], check=True)
for m in [m for m in sys.modules if m == "conf"]:
    del sys.modules[m]
tree_conf = importlib.import_module("conf")
sl = "/"
(exp / "results" / "run_dev.sh").write_text("command -v x >" + sl + "dev" + sl + "null 2>&1 && x 2>" + sl + "dev" + sl + "stderr\n")
(scripts_dir / "kws_dev.py").write_text('p = "' + sl + "dev" + sl + 'nvidia0"\n')     # a real device of one machine
sp.run(["git", "-C", str(root), "add", "-A"], check=True)
import contextlib, io as _io
buf = _io.StringIO()
with contextlib.redirect_stdout(buf):
    tree_conf.check(exp)
out = buf.getvalue().splitlines()
false_hit = any(o.startswith("results/run_dev.sh:") for o in out)
caught = any(o.startswith("scripts/kws_dev.py:") for o in out)
verdict(caught and not false_hit, f"standard devices {'flagged' if false_hit else 'pass'}; "
                                  f"a machine's own device {'caught' if caught else 'missed'}")
'''),
    "hash_same_on_crlf_clone": (OLD_EOL, PRELUDE + r'''
import hashlib, subprocess as sp
exp = scripts_dir.parent
root = exp.parent
clean = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
g = lambda *a, cwd=root: sp.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.autocrlf=true",
                                 *a], cwd=cwd, capture_output=True, check=True, env=clean)
g("init", "-q"); g("add", "-A"); g("commit", "-q", "--no-verify", "-m", "chore: base")
clone = pathlib.Path(tempfile.mkdtemp()) / "c"
g("clone", "-q", "-c", "core.autocrlf=true", str(root), str(clone))     # a Windows clone with git's default
rel = f"{exp.name}/settings.json"
blob = hashlib.sha256(g("cat-file", "blob", f"HEAD:{rel}").stdout).hexdigest()
disk = hashlib.sha256((clone / rel).read_bytes()).hexdigest()
verdict(blob == disk, "settings.json on the clone has the committed hash" if blob == disk
        else f"settings.json on the clone hashes {disk[:8]}, committed {blob[:8]}")
'''),
    "eval_refuses_repeated_seed": (OLD_EVAL, PRELUDE + EVAL_FAKES + r'''
code = run_eval([runs[0]] * 3)
why = "seeds" in str(code)                               # refused for this reason, not for another one
verdict(why and not out.exists(), "seed 0 three times refused, nothing written" if why and not out.exists()
        else f"seed 0 three times: written {out.exists()}, exit {code!r}")
'''),
    "eval_keeps_existing_out": (OLD_EVAL, PRELUDE + EVAL_FAKES + r'''
out.write_text("the first reading\n")
code = run_eval(runs)
kept = out.read_text() == "the first reading\n"
verdict(kept and "exists" in str(code), "the existing result was kept" if kept else "the existing result was overwritten")
'''),
    "eval_checks_arrays": (OLD_EVAL, PRELUDE + EVAL_FAKES + r'''
y2 = y.copy(); y2[[0, 1]] = y2[[1, 0]]                  # two clips' classes swapped: not the manifest's arrays
save_arrays(y2)
code = run_eval(runs)
why = "classes differ" in str(code)
verdict(why and not out.exists(), "arrays that differ from the manifest refused" if why and not out.exists()
        else f"arrays that differ from the manifest: written {out.exists()}, exit {code!r}")
'''),
    "eval_checks_label_dtype": (OLD_REVIEW6, PRELUDE + EVAL_FAKES + r'''
control = run_eval(runs) in (None, 0) and out.exists()
refused = {}
for name, dt in (("bool", bool), ("float64", np.float64)):     # equal to the manifest's classes after a cast
    clear(); save_arrays(y.astype(dt))
    try:
        code = run_eval(runs)
    except Exception as e:                   # accepted, then broke further on: not a refusal
        code = f"accepted, then {type(e).__name__}"
    refused[name] = "y is " in str(code) and not out.exists()
verdict(control and all(refused.values()), f"integer labels evaluated {control}; refused: {refused}")
'''),
    "eval_records_inputs": (OLD_EVAL, PRELUDE + EVAL_FAKES + r'''
code = run_eval(runs)
if code not in (None, 0):
    print(f"the run itself failed: {code}"); sys.exit(1)
inp = json.loads(out.read_text()).get("inputs") or {}
sha = lambda f: hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
want = [{"sha256": sha(r), "seed": s} for s, r in enumerate(runs)]
got = [{"sha256": r.get("sha256"), "seed": r.get("seed")} for r in inp.get("runs", [])]
ok = (got == want and inp.get("settings_json_sha256") == sha(exp / "settings.json")
      and inp.get("manifest_sha256") == hashlib.sha256(raw).hexdigest()
      and inp.get("judge_B", {}).get("judge_b_W.npy") == sha(jd / "judge_b_W.npy")
      and inp.get("arrays", {}).get("val", {}).get("x_sha256") == hashlib.sha256(x.tobytes()).hexdigest()
      and "code" in inp and inp.get("device") == "cpu")
verdict(ok, "every input's sha256, the seeds, the device and the code state recorded" if ok
        else f"inputs recorded: {sorted(inp) or 'none'}")
'''),
    "eval_code_state_own_output": (OLD_CODESTATE, PRELUDE + EVAL_FAKES + r'''
import subprocess as sp
clean = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
g = lambda *a: sp.run(["git", "-C", str(exp), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                      check=True, capture_output=True, env=clean)
g("init", "-q"); g("add", "-A"); g("commit", "-q", "-m", "tree")
def flag():
    clear()
    code = run_eval(runs)
    if code not in (None, 0):
        print(f"the run itself failed: {code}"); sys.exit(1)
    return json.loads(out.read_text())["inputs"]["code"]["experiment_folder_differs_from_commit"]
(exp / "results" / "kws" / "rehearsal").mkdir(parents=True, exist_ok=True)
(exp / "results" / "kws" / "rehearsal" / "val_run.out").write_text("log opened by run_eval.sh\n")
own = flag()                                             # only the run's own output is untracked: not a change
(scripts_dir / "kws_new_helper.py").write_text("X = 1\n")
new_file = flag()                                        # an untracked script: a change
(scripts_dir / "kws_new_helper.py").unlink()
with open(scripts_dir / "kws_graph.py", "a") as f:
    f.write("# edited\n")
edited = flag()                                          # a tracked script changed: a change
ok = own is False and new_file is True and edited is True
verdict(ok, f"own output {own}, untracked script {new_file}, edited script {edited}")
'''),
    "run_eval_val_keeps_record": (OLD_RUNEVAL, PRELUDE + RUN_EVAL_FAKES + r'''
g = lambda *a: sp.run(["git", "-C", str(exp), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                      check=True, capture_output=True, text=True, env=clean)
g("init", "-q"); g("add", "-A"); g("commit", "-q", "-m", "tree")
rev = g("rev-parse", "--short=7", "HEAD").stdout.strip()
reh = exp / "results" / "kws" / "rehearsal"
snap = lambda: {f.name: f.read_bytes() for f in reh.glob("val_g_*")}
rc1, _ = run_eval_sh("val", "g", "0", "1", "2")
first = snap()
rc2, msg2 = run_eval_sh("val", "g", "0", "1", "2")
second = snap()
named = sorted(first) == sorted([f"val_g_seeds012_{rev}.json", f"val_g_seeds012_{rev}.out"])
ok = rc1 == 0 and named and rc2 != 0 and second == first
verdict(ok, f"record {sorted(first)}, commit {rev}; again: exit {rc2}, record "
            f"{'unchanged' if second == first else 'changed'}")
'''),
    "run_eval_seeds_checked_first": (OLD_RUNEVAL, PRELUDE + RUN_EVAL_FAKES + r'''
rc, msg = run_eval_sh("test", "--open-test", "g", "0", "0", "1")
made = (exp / "results" / "kws" / "test").exists()
ok = rc != 0 and not made and not mark.exists() and "seeds" in msg
verdict(ok, f"exit {rc}, results/kws/test made: {made}, features built: {mark.exists()}")
'''),
    "run_eval_failure_says_next": (OLD_RUNEVAL, PRELUDE + RUN_EVAL_FAKES + r'''
rc, msg = run_eval_sh("test", "--open-test", "g", "0", "1", "2")
line = next((l for l in msg.splitlines() if l.startswith("FAILED")), "")
ok = rc == 1 and mark.exists() and "No statistics were computed" in line and "move" in line
verdict(ok, f"exit {rc}, said: {line or '(no FAILED line)'}")
'''),
    "run_eval_claims_atomically": (OLD_GUARDS, PRELUDE + RUN_EVAL_FAKES + r"""
ps = [sp.Popen([bash, "results/kws/run_eval.sh", "test", "--open-test", "g", "0", "1", "2"], cwd=exp, text=True,
               stdout=sp.PIPE, stderr=sp.STDOUT, env=sh_env(FEATURES_SLEEP="3")) for _ in range(2)]
outs = [q.communicate(timeout=300)[0] for q in ps]
built = len(mark.read_text().splitlines()) if mark.exists() else 0
refused = sum(q.returncode == 2 and "refused" in o for q, o in zip(ps, outs))
verdict(built == 1 and refused == 1, f"two runs started together: {built} built features, {refused} refused")
"""),
    "run_eval_preflight_before_reading": (OLD_GUARDS, PRELUDE + EVAL_FAKES + RUN_EVAL_FAKES + r"""
(scripts_dir / "kws_eval.py").write_text(real_eval)       # the real preflight, the other steps stand-ins
kt = build / "kws"
shutil.rmtree(kt / "train")
for s in range(3):
    (kt / "train" / f"{graph}_seed{s}").mkdir(parents=True)
for s, src in enumerate([runs[0], runs[1], runs[0]]):    # seed 0's checkpoint copied under seed 2's name
    shutil.copy(src, kt / "train" / f"{graph}_seed{s}" / "best.pt")
shutil.copytree(jd, kt / "judge")
g = lambda *a: sp.run(["git", "-C", str(exp), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                      check=True, capture_output=True, text=True, env=clean)
g("init", "-q"); g("add", "-A"); g("commit", "-q", "-m", "tree")
T = exp / "results" / "kws" / "test"
rc, msg = run_eval_sh("test", "--open-test", graph, "0", "1", "2")
copy_case = (rc, T.exists(), mark.exists(), "seeds" in msg)
shutil.copy(runs[2], kt / "train" / f"{graph}_seed2" / "best.pt")
rc2, msg2 = run_eval_sh("test", "--open-test", graph, "0", "1", "2")
control = T.exists() and mark.exists() and "PREFLIGHT_OK" in msg2
ok = copy_case == (2, False, False, True) and control
verdict(ok, f"copied checkpoint: exit {rc}, results/kws/test made {copy_case[1]}, features built {copy_case[2]}, "
            f"reason named {copy_case[3]}; right checkpoint goes on: {control}")
"""),
    "eval_refuses_unconverged_judge": (OLD_GUARDS, PRELUDE + EVAL_FAKES + r"""
set_judge(converged=False)
code = run_eval(runs)
why = "converge" in str(code)
verdict(why and not out.exists(), "an unconverged (B) refused, nothing written" if why and not out.exists()
        else f"an unconverged (B): written {out.exists()}, exit {code!r}")
"""),
    "judge_b_no_weights_unconverged": (OLD_GUARDS, PRELUDE + r"""
import kws_judge_b as J
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
for p, n in (("train", 48), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, 40, 98)).astype(np.uint8))
    np.save(work / f"{p}_y.npy", np.arange(n) % 12)
write_meta(work)
J.SOLVER["max_iter"] = 1
sys.argv = ["kws_judge_b.py", "--feats", str(work), "--out", str(work / "out"), "--device", "cpu"]
try:
    J.main()
except SystemExit:
    pass
w = [f.name for f in (work / "out").glob("judge_b_*.npy")]
rec = json.loads((work / "out" / "judge_b.json").read_text())
verdict(not w and rec.get("converged") is False, f"not converged: weights written {w or 'none'}, record says "
        f"converged {rec.get('converged')}")
"""),
    "eval_marks_statistics_start": (OLD_GUARDS, PRELUDE + EVAL_FAKES + r"""
import kws_eval as E
def boom(*a, **k):
    raise RuntimeError("stopped between the statistics and the result file")
E.sign_flip = boom
try:
    run_eval(runs)
except RuntimeError:
    pass
verdict(started.exists() and not out.exists(), f"stopped before the result: marker {started.exists()}, "
        f"result {out.exists()}")
"""),
    "run_eval_started_not_retried": (OLD_GUARDS, PRELUDE + RUN_EVAL_FAKES + r"""
rc, msg = run_eval_sh("test", "--open-test", "g", "0", "1", "2", FEATURES_OK="1", EVAL_STARTS="1")
line = next((l for l in msg.splitlines() if l.startswith("FAILED")), "")
ok = rc == 1 and "Do not run again" in line and "No statistics were computed" not in line
verdict(ok, f"exit {rc}, said: {line or '(no FAILED line)'}")
"""),
    "eval_test_refuses_dirty_tree": (OLD_GUARDS, PRELUDE + EVAL_FAKES + r"""
import subprocess as sp
for part in ("test", "test_full"):
    save_arrays(part=part)
clean_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
g = lambda *a: sp.run(["git", "-C", str(exp), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                      check=True, capture_output=True, env=clean_env)
g("init", "-q"); g("add", "-A"); g("commit", "-q", "-m", "tree")
code0 = run_eval(runs, part="test")
control = code0 in (None, 0) and out.exists()
clear()
with open(scripts_dir / "kws_graph.py", "a") as f:
    f.write("# edited\n")
code = run_eval(runs, part="test")
refused = "differs from its commit" in str(code) and not out.exists() and not started.exists()
verdict(control and refused, f"clean folder: result written {control}; edited script: refused before reading "
        f"{refused} ({str(code)[:80] if code else code!r})")
"""),
    "exact_refuses_empty_run": (OLD_GUARDS, PRELUDE + r"""
import kws_exact as E, kws_carrier as kc, kws_graph
work = pathlib.Path(tempfile.mkdtemp())
g = kws_graph.GRAPHS["v0"](seed=0)
m = kc.Carrier(g)
torch.save({"state": m.state_dict(), "graph": "v0", "seed": 0, "step": 0,
            "tables": {k: torch.from_numpy(v) for k, v in m.int_tables().items()}}, work / "ck.pt")
sims = []
real_frames = kc.Carrier.frames_int
def frames_int(self, x):
    f = real_frames(self, x); sims.append(f); return f
kc.Carrier.frames_int = frames_int
def decode(stream, W, H, decoder):              # a faithful decoder: the simulator's frames of this stream
    out = np.concatenate([np.stack(f) for f in sims]).astype(np.uint8); sims.clear(); return out
E.decode = decode
def run(n, *extra):
    np.save(work / "val_x.npy", np.random.default_rng(0).integers(0, 256, (n, 40, 98)).astype(np.uint8))
    r = work / "r.json"
    if r.exists():
        r.unlink()
    sys.argv = ["kws_exact.py", "--ckpt", str(work / "ck.pt"), "--feats", str(work), "--part", "val",
                "--decoder", "sw", "--out", str(r), *extra]
    try:
        E.main()
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1, None
    return 0, json.loads(r.read_text())
n_frames = len(g.layers) + 1
c_ok, rec = run(2, "--chunk", "1")
control = c_ok == 0 and rec.get("frames_compared") == 2 * n_frames
c_neg, _ = run(2, "--chunk", "-1")
c_empty, _ = run(0)
verdict(control and c_neg != 0 and c_empty != 0, f"faithful decoder: exit {c_ok}, frames compared "
        f"{rec.get('frames_compared') if rec else None}; --chunk -1: exit {c_neg}; empty input: exit {c_empty}")
"""),
    "features_train_needs_hashes": (OLD_GUARDS, PRELUDE + r"""
import hashlib, wave, kws_features as KF, kws_manifest as M
work = pathlib.Path(tempfile.mkdtemp())
root = work / "root"                       # a dataset of one word clip, with its list files and hash list
clip = f"{M.TARGETS[0]}/a_nohash_0.wav"
(root / M.TARGETS[0]).mkdir(parents=True)
with wave.open(str(root / clip), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(M.RATE); w.writeframes(np.zeros(M.CLIP, "<i2").tobytes())
for n in (M.VAL_LIST, M.TEST_LIST):
    (root / n).write_text("")
listing = f"{M.sha_file(root / clip)}  {clip}\n".encode()
(work / "hashes.txt").write_bytes(listing)
counts = {c: 0 for c in M.CLASSES}
counts[M.CLASSES[M.class_of(clip)]] = 1
man = {"list_files_sha256": {n: M.sha_file(root / n) for n in (M.VAL_LIST, M.TEST_LIST)},
       "hash_list": {"sha256": hashlib.sha256(listing).hexdigest()},
       "parts": {"train": {"silence": [], "counts_per_class": counts}}}
def judged(build, out):
    # passes only on the expected refusal: a normal return or any other exception fails (the review of 3d5a564)
    refused, why = False, "returned normally"
    try:
        build(root, man, "train", out)
    except SystemExit as e:
        refused, why = True, str(e)
    except Exception as e:  # noqa: BLE001
        why = f"{type(e).__name__}: {e}"
    return refused and "--hashes" in why and not out.exists(), why
ok, why = judged(KF.build_part, work / "out")
noop_ok, _ = judged(lambda *a, **k: None, work / "out_noop")        # a build that does nothing must fail the check
KF.build_part(root, man, "train", work / "good", hashes_path=work / "hashes.txt")
built = (work / "good" / "train_x.npy").exists()
verdict(ok and not noop_ok and built, f"train without --hashes: {why[:90]}; a no-op build fails the check "
        f"{not noop_ok}; with the hash list it builds {built}")
"""),
    "train_checks_array_meta": (OLD_GUARDS, PRELUDE + r"""
import kws_train as K
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
for p, n in (("train", 24), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, 40, 98)).astype(np.uint8))
    np.save(work / f"{p}_y.npy", np.arange(n) % 12)
write_meta(work)
def train(out):
    sys.argv = ["kws_train.py", "--feats", str(work), "--out", str(out), "--device", "cpu", "--steps-float", "2",
                "--steps-qat", "2", "--batch", "2", "--eval-every", "2", "--eval-batch", "8"]
    try:
        K.main()
    except SystemExit as e:
        return str(e.code)
    return None
control = train(work / "a") is None and (work / "a" / "v0_seed0" / "best.pt").exists()
xt = np.load(work / "train_x.npy"); xt[0, 0, 0] ^= 1; np.save(work / "train_x.npy", xt)   # one value changed
why = train(work / "b")
refused = why is not None and "differs" in why and not (work / "b" / "v0_seed0" / "best.pt").exists()
verdict(control and refused, f"matching arrays trained {control}; a changed array refused {refused} ({why})")
"""),
    "exact_compares_every_frame": (OLD_REVIEW5, PRELUDE + r"""
import kws_exact as E, kws_carrier as kc, kws_graph
work = pathlib.Path(tempfile.mkdtemp())
g = kws_graph.GRAPHS["v0"](seed=0)
m = kc.Carrier(g)
torch.save({"state": m.state_dict(), "graph": "v0", "seed": 0, "step": 0,
            "tables": {k: torch.from_numpy(v) for k, v in m.int_tables().items()}}, work / "ck.pt")
n_frames = len(g.layers) + 1
sims = []
real_frames = kc.Carrier.frames_int
def frames_int(self, x):
    f = real_frames(self, x); sims.append(f); return f
kc.Carrier.frames_int = frames_int
counting, calls, real_eq = [False], [0], np.array_equal
def eq(*a, **k):
    calls[0] += counting[0]
    return real_eq(*a, **k)
np.array_equal = eq                              # the comparisons after the decoder ran are counted
def decode(stream, W, H, decoder):               # the simulator's frames, frame 0 of every clip changed
    out = np.concatenate([np.stack(f) for f in sims]).astype(np.uint8); sims.clear()
    out[::n_frames] ^= 1
    counting[0] = True
    return out
E.decode = decode
np.save(work / "val_x.npy", np.random.default_rng(0).integers(0, 256, (2, 40, 98)).astype(np.uint8))
sys.argv = ["kws_exact.py", "--ckpt", str(work / "ck.pt"), "--feats", str(work), "--part", "val",
            "--decoder", "sw", "--chunk", "2", "--out", str(work / "r.json")]
code = 0
try:
    E.main()
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else 1
rec = json.loads((work / "r.json").read_text()) if (work / "r.json").exists() else {}
ok = code != 0 and calls[0] == 2 * n_frames and rec.get("frames_compared") == 2 * n_frames
verdict(ok, f"frame 0 of each of 2 clips changed: exit {code}, {calls[0]} comparisons made of {2 * n_frames}, "
            f"report says {rec.get('frames_compared')} compared")
"""),
    "train_checks_labels": (OLD_REVIEW5, PRELUDE + r"""
import kws_train as K
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
for p, n in (("train", 24), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, 40, 98)).astype(np.uint8))
    np.save(work / f"{p}_y.npy", np.arange(n) % 12)
write_meta(work)
def train(out):
    sys.argv = ["kws_train.py", "--feats", str(work), "--out", str(out), "--device", "cpu", "--steps-float", "2",
                "--steps-qat", "2", "--batch", "2", "--eval-every", "2", "--eval-batch", "8"]
    try:
        K.main()
    except SystemExit as e:
        return str(e.code)
    return None
control = train(work / "a") is None and (work / "a" / "v0_seed0" / "best.pt").exists()
refused = {}
for part in ("train", "val"):
    y = np.load(work / f"{part}_y.npy"); keep = y.copy()
    y[[0, 1]] = y[[1, 0]]; np.save(work / f"{part}_y.npy", y)      # two labels swapped: every class still there
    why = train(work / f"b_{part}")
    refused[part] = why is not None and "label" in why and not (work / f"b_{part}" / "v0_seed0" / "best.pt").exists()
    np.save(work / f"{part}_y.npy", keep)
verdict(control and all(refused.values()), f"audited labels trained {control}; two labels swapped refused: {refused}")
"""),
    "judge_b_checks_labels": (OLD_REVIEW5, PRELUDE + r"""
import kws_judge_b as J
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
for p, n in (("train", 48), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, 40, 98)).astype(np.uint8))
    np.save(work / f"{p}_y.npy", np.arange(n) % 12)
write_meta(work)
J.SOLVER["max_iter"] = 1                         # quick; whether it converges is not what is checked here
def fit(out):
    sys.argv = ["kws_judge_b.py", "--feats", str(work), "--out", str(out), "--device", "cpu"]
    try:
        J.main()
    except SystemExit as e:
        return str(e.code)
    return None
fit(work / "a")
control = (work / "a" / "judge_b.json").exists()
refused = {}
for part in ("train", "val"):
    y = np.load(work / f"{part}_y.npy"); keep = y.copy()
    y[[0, 1]] = y[[1, 0]]; np.save(work / f"{part}_y.npy", y)      # two labels swapped: every class still there
    why = fit(work / f"b_{part}")
    refused[part] = "label" in str(why) and not (work / f"b_{part}" / "judge_b.json").exists()
    np.save(work / f"{part}_y.npy", keep)
verdict(control and all(refused.values()), f"audited labels fitted {control}; two labels swapped refused: {refused}")
"""),
    "judge_b_new_folder": (OLD_REVIEW5, PRELUDE + r"""
import kws_judge_b as J
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
for p, n in (("train", 48), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, 40, 98)).astype(np.uint8))
    np.save(work / f"{p}_y.npy", np.arange(n) % 12)
write_meta(work)
J.SOLVER["max_iter"] = 1                         # the new fit does not converge
out = work / "out"; out.mkdir()
for n in ("judge_b_W.npy", "judge_b_b.npy"):     # an earlier judge's files in the folder
    np.save(out / n, np.full(3, 7.0))
(out / "judge_b.json").write_text(json.dumps({"converged": True}))
before = {f.name: f.read_bytes() for f in out.iterdir()}
sys.argv = ["kws_judge_b.py", "--feats", str(work), "--out", str(out), "--device", "cpu"]
why = None
try:
    J.main()
except SystemExit as e:
    why = str(e.code)
after = {f.name: f.read_bytes() for f in out.iterdir()}
ok = after == before and "new folder" in str(why)
verdict(ok, f"a folder with an earlier judge: files unchanged {after == before}, said {str(why)[:90]}")
"""),
    "eval_refuses_other_manifest": (OLD_REVIEW5, PRELUDE + EVAL_FAKES + r"""
alt_raw = json.dumps(dict(json.loads(raw), note="another manifest")).encode()
alt = work / "other_manifest.json"
alt.write_bytes(alt_raw)
meta = json.loads((feats / "val_meta.json").read_text())
meta["manifest_sha256"] = hashlib.sha256(alt_raw).hexdigest()     # arrays that name the other manifest
(feats / "val_meta.json").write_text(json.dumps(meta))
code = run_eval(runs, extra=("--manifest", str(alt)))
refused = "committed manifest" in str(code) and not out.exists() and not started.exists()
verdict(refused, f"a manifest other than the committed one: refused before reading {refused} "
        f"({str(code)[:90] if code else code!r})")
"""),
    "label_audit_catches_swap": (None, PRELUDE + r"""
import hashlib, wave, kws_features as KF, kws_manifest as M, kws_arrays as KA
work = pathlib.Path(tempfile.mkdtemp())
root, fd = work / "root", work / "feats"
def wav(rel):
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(root / rel), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(M.RATE)
        w.writeframes(np.random.default_rng(len(rel)).integers(-99, 99, M.CLIP).astype("<i2").tobytes())
train = [f"{M.TARGETS[0]}/a_nohash_0.wav", f"{M.TARGETS[1]}/b_nohash_0.wav"]
held = f"{M.TARGETS[2]}/c_nohash_0.wav"          # a validation clip: listed, so not a training clip
for rel in train + [held]:
    wav(rel)
(root / M.VAL_LIST).write_text(held + "\n"); (root / M.TEST_LIST).write_text("")
listing = "".join(f"{M.sha_file(root / r)}  {r}\n" for r in sorted(train + [held])).encode()
(work / "hashes.txt").write_bytes(listing)
counts = {c: 0 for c in M.CLASSES}
for r in train:
    counts[M.CLASSES[M.class_of(r)]] += 1
man = {"list_files_sha256": {n: M.sha_file(root / n) for n in (M.VAL_LIST, M.TEST_LIST)},
       "hash_list": {"sha256": hashlib.sha256(listing).hexdigest()},
       "parts": {"train": {"silence": [], "counts_per_class": counts},
                 "val": {"entries": [{"path": held, "sha256": M.sha_file(root / held), "class": M.class_of(held),
                                      "speaker": M.speaker_of(held)}], "silence": []}}}
KA.MANIFEST.write_text(json.dumps(man))
msha = M.sha_file(KA.MANIFEST)
for part in ("train", "val"):
    KF.build_part(root, man, part, fd, hashes_path=work / "hashes.txt", manifest_sha=msha)
    (KA.LABELS.parent / f"{part}_meta.json").write_text((fd / f"{part}_meta.json").read_text())   # as committed
def audit():
    if KA.LABELS.exists():
        KA.LABELS.unlink()
    sys.argv = ["kws_arrays.py", "--root", str(root), "--hashes", str(work / "hashes.txt"), "--feats", str(fd)]
    try:
        KA.main()
    except SystemExit as e:
        return str(e)
    return None
control = audit() is None and KA.LABELS.exists()
y = np.load(fd / "train_y.npy"); y[[0, 1]] = y[[1, 0]]; np.save(fd / "train_y.npy", y)   # two labels swapped
why = audit()
caught = why is not None and "do not match" in why and not KA.LABELS.exists()
verdict(control and caught, f"built arrays audited, record written {control}; two train labels swapped: refused, "
        f"no record {caught}")
"""),
    "loader_checks_label_dtype": (OLD_REVIEW6, PRELUDE + r"""
import kws_arrays as KA
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
for p, n in (("train", 24), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, 40, 98)).astype(np.uint8))
def load(y):
    np.save(work / "train_y.npy", y); np.save(work / "val_y.npy", np.arange(24) % 12)
    write_meta(work)                         # the audit's pin follows y: only the loader's own checks are tested
    try:
        KA.load_checked(work, "train")
    except SystemExit as e:
        return str(e)
    return None
control = load(np.arange(24) % 12) is None
cases = {"bool": (np.arange(24) % 2).astype(bool), "float64": (np.arange(24) % 12).astype(np.float64),
         "class 12": np.full(24, 12), "class -1": np.full(24, -1)}
refused = {k: (lambda w: w is not None and ("y is " in w or "y holds" in w))(load(v)) for k, v in cases.items()}
verdict(control and all(refused.values()), f"integer labels load {control}; refused: {refused}")
"""),
    "loader_checks_committed_x": (OLD_REVIEW6, PRELUDE + r"""
import hashlib, kws_arrays as KA
work = pathlib.Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
for p, n in (("train", 24), ("val", 24)):
    np.save(work / f"{p}_x.npy", rng.integers(0, 256, (n, 40, 98)).astype(np.uint8))
    np.save(work / f"{p}_y.npy", np.arange(n) % 12)
write_meta(work)
def load():
    try:
        KA.load_checked(work, "train")
    except SystemExit as e:
        return str(e)
    return None
control = load() is None
x = np.load(work / "train_x.npy"); x[[0, 1]] = x[[1, 0]]; np.save(work / "train_x.npy", x)   # rows swapped
meta = json.loads((work / "train_meta.json").read_text())
meta["x_sha256"] = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()     # and its meta rewritten with it
(work / "train_meta.json").write_text(json.dumps(meta))
why = load()
verdict(control and why is not None and "committed" in why, f"recorded x loads {control}; x and its meta file "
        f"changed together: {why}")
"""),
    "label_audit_refuses_bool": (OLD_REVIEW6, PRELUDE + r"""
import hashlib, wave, kws_features as KF, kws_manifest as M, kws_arrays as KA
work = pathlib.Path(tempfile.mkdtemp())
root, fd = work / "root", work / "feats"
def wav(rel):
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(root / rel), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(M.RATE)
        w.writeframes(np.random.default_rng(len(rel)).integers(-99, 99, M.CLIP).astype("<i2").tobytes())
train = [f"{M.TARGETS[0]}/a_nohash_0.wav", f"{M.TARGETS[1]}/b_nohash_0.wav"]     # classes 0 and 1: True/False
held = f"{M.TARGETS[2]}/c_nohash_0.wav"
for rel in train + [held]:
    wav(rel)
(root / M.VAL_LIST).write_text(held + "\n"); (root / M.TEST_LIST).write_text("")
listing = "".join(f"{M.sha_file(root / r)}  {r}\n" for r in sorted(train + [held])).encode()
(work / "hashes.txt").write_bytes(listing)
counts = {c: 0 for c in M.CLASSES}
for r in train:
    counts[M.CLASSES[M.class_of(r)]] += 1
man = {"list_files_sha256": {n: M.sha_file(root / n) for n in (M.VAL_LIST, M.TEST_LIST)},
       "hash_list": {"sha256": hashlib.sha256(listing).hexdigest()},
       "parts": {"train": {"silence": [], "counts_per_class": counts},
                 "val": {"entries": [{"path": held, "sha256": M.sha_file(root / held), "class": M.class_of(held),
                                      "speaker": M.speaker_of(held)}], "silence": []}}}
KA.MANIFEST.write_text(json.dumps(man))
msha = M.sha_file(KA.MANIFEST)
for part in ("train", "val"):
    KF.build_part(root, man, part, fd, hashes_path=work / "hashes.txt", manifest_sha=msha)
    (KA.LABELS.parent / f"{part}_meta.json").write_text((fd / f"{part}_meta.json").read_text())   # as committed
def audit():
    if KA.LABELS.exists():
        KA.LABELS.unlink()
    sys.argv = ["kws_arrays.py", "--root", str(root), "--hashes", str(work / "hashes.txt"), "--feats", str(fd)]
    try:
        KA.main()
    except SystemExit as e:
        return str(e)
    return None
control = audit() is None and KA.LABELS.exists()
np.save(fd / "train_y.npy", np.load(fd / "train_y.npy").astype(bool))        # the same labels, stored as bool
why = audit()
caught = why is not None and "do not match" in why and not KA.LABELS.exists()
verdict(control and caught, f"integer labels audited, record written {control}; the same labels as bool: refused, "
        f"no record {caught}")
"""),
    "params_count_dependencies": (OLD_REVIEW7, PRELUDE + r"""
import kws_graph, kws_carrier as kc
def by_dependency(g):                     # the check's own count: back from the score pixels through the maps
    need = {g.layers[-1].name: kc.region_mask(g).sum(0) > 0}
    used = []
    for L in reversed(g.layers):
        nd = need.get(L.name, np.zeros(g.H * g.W, bool))
        m = kc.pixel_maps(g, L)
        used.append((L, set(np.unique(m[1][nd]).tolist()), set(np.unique(m[3][nd]).tolist())))
        for ref, idx in ((L.ref0, m[0]), (L.ref1, m[2])):
            need.setdefault(ref, np.zeros(g.H * g.W, bool))[idx[nd]] = True
    return used
counts = {}
for name in ("v0", "v1"):
    g = kws_graph.GRAPHS[name](seed=0)
    counts[name] = (kc.parameter_count(g), sum(2 * (len(a) + len(b)) for _, a, b in by_dependency(g)))
g = kws_graph.GRAPHS["v0"](seed=0)                # evidence: entries the active-MB count left out reach the scores
active = []
for L in g.layers:                                # the old mask, kept here: entries of active MBs only
    mb = np.nonzero(L.active)[0]
    active.append(({(int(r), int(e)) for r, e in zip(mb // g.mbw, L.e0[mb])},
                   {(int(r), int(e)) for r, e in zip(mb // g.mbw, L.e1[mb])}))
agree = sum(2 * (len(a) + len(b)) for a, b in kc.used_entries(g)) == kc.parameter_count(g)
missed = [(g.layers.index(L), t) for L, a, _ in by_dependency(g) for t in sorted(a)
          if (t // kc.N_ENTRY, t % kc.N_ENTRY) not in active[g.layers.index(L)][0]]
m = kc.Carrier(g)
x = kc.input_canvas(g, torch.from_numpy(np.random.default_rng(0).integers(0, 256, (1, 40, 98)).astype(np.uint8)))
m(x, mode="float").sum().backward()             # the scores' gradient reaches these offsets: they are parameters
moved = sum(bool(m.o0.grad[li, t // kc.N_ENTRY, t % kc.N_ENTRY] != 0) for li, t in missed)
ok = all(a == b for a, b in counts.values()) and moved and agree
verdict(ok, f"parameter_count against the dependency count {counts}; used_entries agrees {agree}; "
        f"{len(missed)} list-0 entries outside active MBs, "
        f"the scores' gradient reaches {moved} of them")
"""),
    "noclip_exact_at_any_size": (OLD_REVIEW7, PRELUDE + r"""
import kws_graph, kws_carrier as kc
g = kws_graph.GRAPHS["v0"](seed=0)
m = kc.Carrier(g)
with torch.no_grad():                    # allowed tables at their limits: without the 0..255 limits values grow fast
    m.w0.fill_(kc.W_MAX); m.w1.fill_(kc.W_MAX); m.o0.fill_(kc.O_MAX); m.o1.fill_(kc.O_MAX)
x = torch.full((1, g.H * g.W), 255.0)
pics = {kc.INPUT: np.full(g.H * g.W, 255, dtype=object)}   # the reference on Python integers
for L in g.layers:
    i0, t0, i1, t1 = kc.pixel_maps(g, L)
    li = g.layers.index(L)
    w0, w1 = (int(v) for v in (kc.W_MAX, kc.W_MAX))
    pics[L.name] = ((pics[L.ref0][i0] * w0 + pics[L.ref1][i1] * w1 + kc.ROUND) >> kc.SHIFT) + ((2 * kc.O_MAX + 1) >> 1)
last = pics[g.layers[-1].name]
ref = [sum(int(last[p]) for p in np.nonzero(r)[0]) for r in kc.region_mask(g)]
got = m.scores_noclip(x)[0].tolist() if hasattr(m, "scores_noclip") else m(x, mode="noclip")[0].tolist()
try:
    m(x, mode="noclip"); loud = False
except OverflowError:
    loud = True
ok = [int(v) for v in got] == ref and loud
verdict(ok, f"exact scores equal the Python-integer reference {[int(v) for v in got] == ref} (largest {max(ref):.3e}); "
        f"forward(noclip) beyond int64 raises: {loud}")
"""),
    "web_export_distinct_names": (OLD_REVIEW7, PRELUDE + r"""
import kws_graph, kws_carrier as kc, kws_web_export as KW
work = pathlib.Path(tempfile.mkdtemp())
feats = work / "feats"; feats.mkdir()
n = kc.conf.S["web_check"]["phone_clips"]
np.save(feats / "val_x.npy", np.random.default_rng(0).integers(0, 256, (n, 40, 98)).astype(np.uint8))
ck = {}
for name in ("v0", "v1"):
    mdl = kc.Carrier(kws_graph.GRAPHS[name](seed=0))
    ck[name] = work / f"{name}.pt"
    torch.save({"state": mdl.state_dict(), "graph": name, "seed": 0, "step": 0,
                "tables": {k: torch.from_numpy(v).to(torch.int32) for k, v in mdl.int_tables().items()}}, ck[name])
def export(out, *ckpts):
    sys.argv = ["kws_web_export.py", "--ckpt", *map(str, ckpts), "--feats", str(feats), "--part", "val",
                "--for", "phone", "--out", str(out)]
    try:
        KW.main()
    except SystemExit as e:
        return str(e)
    return None
export(work / "a", ck["v0"], ck["v1"])            # two graphs, one seed
lst = json.loads((work / "a" / "streams.json").read_text())["streams"] if (work / "a" / "streams.json").exists() else []
both = len(set(lst)) == 2 and all((work / "a" / f"{s}.json").exists() for s in lst)
why = export(work / "b", ck["v0"], ck["v0"])      # the same checkpoint twice: one name
refused = why is not None and "share" in why and not (work / "b" / "streams.json").exists()
verdict(both and refused, f"v0 and v1 of seed 0 exported as {lst}; the same name twice refused, nothing written: {refused}")
"""),
    "no_hardcoding": (OLD_CONF, PRELUDE + r'''
sys.path.insert(0, os.environ["HARNESS_SCRIPTS"])      # the current checker, applied to this tree
for m in [m for m in sys.modules if m == "conf"]:
    del sys.modules[m]
import conf as current
import contextlib, io as _io
buf = _io.StringIO()
with contextlib.redirect_stdout(buf):
    code = current.check(scripts_dir.parent)
n = buf.getvalue().strip().splitlines()[-1]
verdict(code == 0, n)
'''),
}


def experiment_dir(rev: str) -> str:
    """the experiment's folder at a revision, found by its plan file (no folder name in this code)."""
    names = subprocess.run(["git", "-C", str(REPO), "ls-tree", "-r", "--name-only", rev], capture_output=True,
                           text=True, check=True).stdout.splitlines()
    dirs = sorted({n.rsplit("/", 1)[0] for n in names if n.endswith("/PREREG.md") and "/" in n})
    hits = [d for d in dirs if f"{d}/scripts/train22b.py" in names]
    assert len(hits) == 1, f"{rev}: cannot tell the experiment folder: {hits}"
    return hits[0]


def extract(rev: str, dest: pathlib.Path):
    """the experiment folder and upstream's codec at a revision -> (scripts dir, codec dir)."""
    exp = experiment_dir(rev)
    codec_rel = conf.S["upstream"]["codec_dir"]
    data = subprocess.run(["git", "-C", str(REPO), "archive", rev, exp, codec_rel], capture_output=True,
                          check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        tf.extractall(dest)
    return dest / exp / "scripts", dest / codec_rel, dest


def run_check(name: str, code: str, tree) -> tuple:
    """each check gets its own fresh copy of the extracted tree: a check that writes files (planted violations, a
    test commit) must not leak them into the next check"""
    import shutil
    scripts_dir, codec, root = tree
    fresh = pathlib.Path(tempfile.mkdtemp())
    shutil.copytree(root, fresh / "t")
    scripts_dir = fresh / "t" / scripts_dir.relative_to(root)
    codec = fresh / "t" / codec.relative_to(root)
    try:
        # git hands a hook GIT_DIR (the real repository); a check that runs `git init` or commits in its own temporary
        # repository would then write to the real one (the pre-push run turned it bare), so no GIT_* reaches a check
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        r = subprocess.run([PY, "-c", code, str(scripts_dir), str(codec)], capture_output=True, text=True, timeout=900,
                           env=dict(env, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1",
                                    HARNESS_SCRIPTS=str(HERE)))
    finally:
        shutil.rmtree(fresh, ignore_errors=True)       # no copies left behind (Anti 212, Zcode 213)
    line = next((l for l in r.stdout.splitlines() if l.startswith(("HOLDS", "VIOLATED"))), "")
    return r.returncode, line or (r.stderr.strip().splitlines() or ["(no output)"])[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", default="HEAD")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="run these checks only (a reviewer with a short time "
                    "limit can run the set in parts); the hook runs them all")
    a = ap.parse_args()
    names = list(CHECKS)
    if a.only:
        unknown = [n for n in a.only if n not in CHECKS]
        if unknown:
            raise SystemExit(f"refused: no such check: {', '.join(unknown)}")
        names = a.only
    if os.name != "nt":             # the hook checks run git hooks from temporary folders (outside review: /tmp noexec)
        probe = pathlib.Path(tempfile.mkdtemp()) / "probe.sh"
        probe.write_text("#!/bin/sh\nexit 0\n")
        probe.chmod(0o755)
        try:
            subprocess.run([str(probe)], check=True)
        except (OSError, subprocess.CalledProcessError):
            print("warning: files in the temporary folder cannot be run (mounted noexec?); the git hook checks will "
                  "fail here: set TMPDIR to a folder where they can", file=sys.stderr, flush=True)
        finally:
            import shutil
            shutil.rmtree(probe.parent, ignore_errors=True)
    trees = {}
    with tempfile.TemporaryDirectory() as d:
        def tree(rev):
            if rev not in trees:
                p = pathlib.Path(d) / rev.replace("/", "_")
                p.mkdir()
                trees[rev] = extract(rev, p)
            return trees[rev]
        failed = 0
        rows = []
        for name in names:
            old, code = CHECKS[name]
            if old is not None:
                rc_old, msg_old = run_check(name, code, tree(old))
                ok_old = rc_old == 10
            else:
                rc_old, msg_old, ok_old = None, "no old error to catch (not a regression pair)", True
            rc_new, msg_new = run_check(name, code, tree(a.new))
            ok_new = rc_new == 0
            ok = ok_old and ok_new
            failed += not ok
            rows.append((name, old, rc_old, msg_old, a.new, rc_new, msg_new, ok))
            print(f"{'PASS' if ok else 'FAIL'}  {name}\n      old {old}: exit {rc_old}  {msg_old}\n"
                  f"      new {a.new}: exit {rc_new}  {msg_new}", flush=True)
        print(f"\n{len(rows) - failed}/{len(rows)} regression checks behave as required "
              f"(caught on the old code, hold on the new)")
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
