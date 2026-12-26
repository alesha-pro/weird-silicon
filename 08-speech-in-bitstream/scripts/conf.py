"""The one place that reads the stage 3 experiment's parameters and this machine's places (Mike, team chat 198;
his rule of team chat 234 on 2026-12-20: no machine paths and no scattered constants in code).

  settings.json   committed, next to scripts/: every parameter of the experiment.
  local.json      NOT committed (in .gitignore), next to settings.json: places on this machine. No defaults: a
                  missing file or key stops the script with the key's name. local.example.json lists the keys.

Paths inside the repository are found from this file's location, so no code names the experiment's folder.

  python scripts/conf.py check [DIR] [--staged]  scans the committed code of this folder for machine places, folder names and
                                 the experiment's parameters written as literals outside settings.json; exit 1
                                 on any finding.
  python scripts/conf.py get KEY prints a local.json entry (for shell scripts).
  python scripts/conf.py scrub   stdin to stdout with this machine's places replaced by placeholders; scrub-file F...
                                 does it in place (logs and results before they are committed).
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import subprocess
import sys

EXP = pathlib.Path(__file__).resolve().parents[1]      # the experiment folder, whatever it is called
REPO = EXP.parent
S = json.loads((EXP / "settings.json").read_text(encoding="utf-8"))
GIB = 2 ** 30                                     # bytes in a GiB (a unit, kept out of settings)
CLASSES = S["data"]["targets"] + S["data"]["extra_classes"]
UNKNOWN, SILENCE = CLASSES.index("unknown"), CLASSES.index("silence")


def codec_dir() -> pathlib.Path:
    """upstream's H.264 codec, imported by the carrier and the step 3.0 checks."""
    return REPO / S["upstream"]["codec_dir"]


def results_dir(*parts) -> pathlib.Path:
    return EXP.joinpath("results", *parts)


def local(key: str) -> str:
    p = EXP / "local.json"
    if not p.exists():
        raise SystemExit(f"{p.name} is missing next to settings.json: copy local.example.json and fill in '{key}'")
    d = json.loads(p.read_text(encoding="utf-8"))
    if key not in d or d[key] in (None, ""):
        raise SystemExit(f"local.json has no '{key}': add it (see local.example.json); there is no default")
    return d[key]


def card_holder():
    """None when the GPU card is free; else who holds it. Reads the lease file named in local.json."""
    path = pathlib.Path(local("card_lease"))
    if not path.exists():
        raise SystemExit(f"the card lease file named in local.json does not exist: {path.name}")
    lease = json.loads(path.read_text(encoding="utf-8"))
    if lease.get("free"):
        return None
    return str(lease.get("holder") or lease.get("holders") or "held")


# ---------------------------------------------------------------------------------------------------------- check
#
# What the check refuses (reviews: Zcode team chat 206, Anti 205):
#   machine place   a drive, a folder from the root (/home, /mnt, /Users ...), a UNC share, the home directory or a
#                   location variable read from the environment, the user's tilde, the DPC state folder
#   folder name     the experiment's folder, with or without its number
#   parameter       a number of settings.json written as a literal in stage 3 code, unless it is in GENERIC below;
#                   a count derived from settings (DERIVED); a string of settings.json (file names, the codec folder)
#   class list      a list, tuple or set with three or more class names, on one line or several; also in .json files
#   by name         a number assigned or passed under the name of a training, decoding, feature or test setting
#   hooks           this folder's git hooks are not enabled where the check runs
#   unreadable      a Python file that does not parse is a finding, never skipped
# The only exemption is the assignment of PLACE in this file (found by the parser, not by a comment marker).
# What it cannot see: values computed at run time (2026 * 10000 + 1224) and paths assembled from pieces; AGENTS.md.

PLACE = re.compile(
    r"(?<![\w$])[A-Za-z]:(?:\\\\|\\|/)(?!/)[\w.~-]+"
    r"|(?<![\w.:/}$)])/(?:home|Users|data|opt|srv|root|workspace|scratch|media|Volumes|mnt|c)/[\w.-]+"
    r"|(?:^|(?<=[\s\"'=(]))(?:\\\\){1,2}[\w.$-]+\\{1,2}"                     # a UNC share, also escaped (repr, JSON)
    r"|Path\.home\(|Path\.cwd\(|expanduser|expandvars|getcwd\(|sys\.prefix|getuserbase|getusersitepackages"
    r"|\$\{?HOME\b|\$env:\w+"
    r"|%(?:HOME|USERPROFILE|LOCALAPPDATA|APPDATA|HOMEPATH|HOMEDRIVE|TEMP|TMP|PROGRAMFILES|PROGRAMDATA|CONDA_PREFIX|VIRTUAL_ENV|SYSTEMROOT|WINDIR)%"
    r"|(?:environ|getenv)\W+(?:get\W+)?(?:HOME|USERPROFILE|LOCALAPPDATA|APPDATA|HOMEPATH|HOMEDRIVE|TEMP|TMP|PROGRAMFILES|PROGRAMDATA|CONDA_PREFIX|VIRTUAL_ENV|SYSTEMROOT|WINDIR|XDG_\w+)\b"
    r"|(?<![\w.:/}$)])/(?:(?:etc|usr|var|tmp)/|dev/(?!(?:null|zero|stdin|stdout|stderr|tty|u?random)\b))[\w.-]+"
    # the standard devices (null, zero, std streams, tty, random) are the same on every machine: no machine place
    r"|(?<![\w/])~/[\w.]|\.dpc\b")

CODE_SUFFIXES = {".py", ".sh", ".html", ".js", ".json", ".ps1", ".bat"}
DATA_DIRS = ("results/", "data/", "phone/", "phone30/")          # recorded data ... and some code (Zcode 213):
SHEBANG = "#!/" + "usr/bin/env "                                  # in two pieces, so this line is no finding
DATA_SUFFIXES = {".json"}                                         # in them only data files are skipped
# recorded text (logs, results, run outputs): no parameters to check there, but never a machine place: a log or a
# traceback carries the user's home and must be scrubbed (conf.py scrub) before it is committed
TEXT_SUFFIXES = {".json", ".jsonl", ".log", ".out", ".txt", ".csv"}
NOT_CODE_JSON = {"settings.json", "local.example.json"}           # the parameters and the place-name template
# scripts of the closed stages 1 and 2 keep their internal constants: they are the record of what ran
# (machine places, folder names and class lists are still checked in them)
STAGE3 = re.compile(r"^(kws_.*|test_kws_.*|test_regressions|fingerprint_stage3|hook_.*)\.py$")
# numbers too common to mean a copied parameter: each with the reason it cannot be told apart
GENERIC = {
    0: "zero", 1: "one", 2: "two, halves", 3: "small count", 4: "small count", 5: "small count", 6: "small count",
    7: "small count", 8: "small count, bytes", 10: "decimal", 16: "a macroblock and an entry list: the H.264 spec",
    20: "a small round number (slice lengths, 1 << 20)", 64: "a power of two", 100: "percent", 128: "the middle of uint8 and the offset limit of the spec",
    0.5: "a half", 0.1: "a tenth", 0.01: "a hundredth",
}
DERIVED = {12: "the class count, len(conf.CLASSES)"}
GENERIC_STR = {"float32", "zeros", "strong_wolfe"}
# "the same number, another meaning": an explicit exception per file, value and the code it sits in, with the reason
# (Zcode team chat 213: never change a number or hide it in arithmetic to pass the check)
EXCEPTIONS = {
    ("kws_judge_b.py", 12, "round(accs[i], 12)"): "decimal places before the tie-break, not the class count; the judge's "
                                                  "code stays as it was when (B) was computed",
    ("kws_carrier.py", 2048, "MV_MAX_X, MV_MAX_Y"): "ITU-T H.264 Table A-1, level 5.1 horizontal motion range",
    ("kws_carrier.py", 512, "MV_MAX_X, MV_MAX_Y"): "ITU-T H.264 Table A-1, level 5.1 vertical motion range, not nfft",
    ("test_kws_data.py", 40, "db[0] - db[2]"): "40 dB between tones of amplitude 1 and 0.01, not n_mel",
    ("hook_prepush.py", 40, '"0" * 40'): "git's null object name is 40 zeros, not n_mel",
    ("kws_exact.py", 400, "se[-400:]"): "the last 400 characters of a decoder's error output, not the frame length",
    ("hook_prepush.py", 1500, "[-1500:]"): "the last 1500 characters of a failed test's output, not a step count",
    ("kws_speed.py", 0.25, "self.stop.wait(0.25)"): "seconds between two GPU-load samples, not the reference power",
}
# a numeric literal assigned or passed under the name of one of these settings is a copied parameter even when its
# value is generic (batch = 64, lr_float = 0.5); "seed" is left out: graphs and tests use their own seeds
NAMED = ("train", "exact", "features", "test")


def _leaves(d, out):
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            _leaves(v, out)
        elif isinstance(v, list):
            out.extend(x for x in v if not isinstance(x, (list, dict)))
        else:
            out.append(v)
    return out


def registered_literals():
    vals = _leaves(S, [])
    nums = {float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)}
    nums -= {float(g) for g in GENERIC}
    n_in = S["features"]["n_mel"] * S["features"]["n_frames"]
    derived = dict(DERIVED)
    derived[n_in] = "n_mel * n_frames"
    derived[len(CLASSES) * n_in + len(CLASSES)] = "the parameter count of judge (B)"
    nums |= {float(k) for k in derived}
    words = set(S["hooks"]["commit_types"])                     # generic words, like the class names
    strs = {v for v in vals if isinstance(v, str) and v not in CLASSES and v not in GENERIC_STR and v not in words}
    return nums, strs


def tracked_files(target: pathlib.Path, staged: bool = False):
    """(relative path, text) of the files to check. This folder: its tracked files, read from the index when staged
    (what a commit would contain) or from the working tree; another folder (an old revision): every file."""
    if target.resolve() != EXP:
        for p in sorted(target.rglob("*")):
            if p.is_file():
                yield p.relative_to(target).as_posix(), p.read_text(encoding="utf-8", errors="replace")
        return
    # full names from the repository root, then this folder's prefix removed: inside a git hook GIT_DIR is set and
    # paths printed relative to the current folder would not be (the data folders were then checked as code)
    prefix = EXP.relative_to(REPO).as_posix() + "/"
    r = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--full-name", "--", prefix], capture_output=True,
                       check=True)
    for full in (x.decode("utf-8") for x in r.stdout.split(b"\0") if x):
        if not full.startswith(prefix):
            continue
        rel = full[len(prefix):]
        if staged:
            b = subprocess.run(["git", "-C", str(REPO), "show", f":{full}"], capture_output=True)
            if b.returncode != 0:
                continue
            yield rel, b.stdout.decode("utf-8", errors="replace")
        elif (EXP / rel).exists():
            yield rel, (EXP / rel).read_text(encoding="utf-8", errors="replace")


def _place_lines(rel, tree):
    """line numbers of the PLACE assignment in conf.py: the only exemption."""
    if pathlib.PurePosixPath(rel).name != "conf.py" or tree is None:
        return set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PLACE" for t in node.targets):
            return set(range(node.lineno, node.end_lineno + 1))
    return set()


def _class_lists_py(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            names = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            if sum(1 for n in names if n in CLASSES) >= 3:
                yield node.lineno


def _class_lists_json(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _class_lists_json(v)
    elif isinstance(obj, list):
        if sum(1 for x in obj if isinstance(x, str) and x in CLASSES) >= 3:
            yield True
        for v in obj:
            yield from _class_lists_json(v)


def scan(rel: str, text: str, names, nums, strs):
    """findings in one file: (line, kind, text)."""
    found = []
    lines = text.splitlines()
    name = pathlib.PurePosixPath(rel).name
    tree = None
    if rel.endswith(".py"):
        try:
            tree = ast.parse(text)
        except SyntaxError as e:
            found.append((e.lineno or 0, "unreadable", f"does not parse: {e.msg}"))
    exempt = _place_lines(rel, tree)
    for i, line in enumerate(lines, 1):
        if i in exempt or (i == 1 and line.startswith(SHEBANG)):   # the portable shebang, not a place
            continue
        if PLACE.search(line):
            found.append((i, "machine place", line.strip()[:100]))
        for n in names:
            if n in line:
                found.append((i, "folder name", line.strip()[:100]))
    if tree is not None:
        for ln in _class_lists_py(tree):
            found.append((ln, "class list", lines[ln - 1].strip()[:100]))
        if STAGE3.match(name):
            keynames = {k for sec in NAMED for k in S[sec] if not k.startswith("_")}

            def excepted(v, ln):
                return any(f == name and float(val) == float(v) and snip in lines[ln - 1]
                           for (f, val, snip) in EXCEPTIONS)

            def numeric(node):
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
                    node = node.operand
                return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                    and not isinstance(node.value, bool)
            for node in ast.walk(tree):
                named = None
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    named = (node.targets[0].id, node.value)
                elif isinstance(node, ast.keyword) and node.arg:
                    named = (node.arg, node.value)
                elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args \
                        and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    opt = node.args[0].value.lstrip("-").replace("-", "_")
                    for kw in node.keywords:
                        if kw.arg == "default":
                            named = (opt, kw.value)
                if named and named[0].lower() in keynames and numeric(named[1]):
                    found.append((named[1].lineno, "parameter by name", lines[named[1].lineno - 1].strip()[:100]))
                v = None
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
                    v = node.operand.value
                    v = -v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
                elif isinstance(node, ast.Constant):
                    v = node.value
                if isinstance(v, bool) or v is None:
                    continue
                if isinstance(v, (int, float)) and float(v) in nums and not excepted(v, node.lineno):
                    found.append((node.lineno, "parameter literal", lines[node.lineno - 1].strip()[:100]))
                elif isinstance(v, str) and v in strs:
                    found.append((node.lineno, "parameter literal", lines[node.lineno - 1].strip()[:100]))
    if rel.endswith(".json") and name not in NOT_CODE_JSON:
        try:
            if any(_class_lists_json(json.loads(text))):
                found.append((0, "class list", "a list of class names in a .json file"))
        except ValueError as e:
            found.append((0, "unreadable", f"not JSON: {e}"))
    return sorted(set(found))


def file_findings(rel: str, text: str, target_name: str = None):
    """the findings of one file of this folder (path relative to it), with the same rules as check: used by check and
    by pre-push for the files of each outgoing commit."""
    nums, strs = registered_literals()
    names = {n for d in (EXP.name, target_name or EXP.name) for n in (d, re.sub(r"^\d+[a-z]?-", "", d))}
    suffix = pathlib.PurePosixPath(rel).suffix
    if suffix in TEXT_SUFFIXES and (suffix not in CODE_SUFFIXES or rel.startswith(DATA_DIRS)):
        return [(i, "machine place in recorded text", line.strip()[:100])
                for i, line in enumerate(text.splitlines(), 1) if PLACE.search(line)]
    if suffix not in CODE_SUFFIXES:
        return []
    return scan(rel, text, names, nums, strs)


def check(target: pathlib.Path = EXP, staged: bool = False) -> int:
    bad = 0
    for rel, text in tracked_files(target, staged):
        for line, kind, txt in file_findings(rel, text, target.name):
            print(f"{rel}:{line}: {kind}: {txt}")
            bad += 1
    if target.resolve() == EXP:
        hp = subprocess.run(["git", "-C", str(REPO), "config", "--get", "core.hooksPath"], capture_output=True, text=True)
        want = (EXP / "hooks").resolve()
        got = (REPO / hp.stdout.strip()).resolve() if hp.stdout.strip() else None
        if got != want:
            print(f"hooks: not enabled here (core.hooksPath is {hp.stdout.strip() or 'unset'}); enable them with "
                  f"git config --worktree core.hooksPath {EXP.relative_to(REPO).as_posix()}/hooks "
                  "(or without --worktree in a plain clone)")
            bad += 1
    print(f"{bad} finding(s)")
    return 1 if bad else 0


def local_places():
    """(path, placeholder) for this machine's places: the repository and every path in local.json, plus their common
    root (the home), longest first; each in its forward, back-slash and JSON-escaped forms."""
    p = EXP / "local.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    named = [(str(REPO), "<repo>")] + [(str(v), f"<{k}>") for k, v in d.items()
                                       if isinstance(v, str) and not k.startswith("_") and ("/" in v or "\\" in v)]
    import os
    try:
        home = os.path.commonpath([str(pathlib.Path(v).resolve()) for v, _ in named])
        if len(pathlib.Path(home).parts) >= 2:
            named.append((home, "<home>"))
    except ValueError:
        pass
    out = []
    for v, tag in named:
        fwd = pathlib.Path(v).as_posix()
        for form in {fwd, fwd.replace("/", "\\"), fwd.replace("/", "\\\\")}:
            out.append((form, tag))
    return sorted(out, key=lambda x: -len(x[0]))


def scrub(text: str) -> str:
    """this machine's places replaced by placeholders, case-insensitively (Windows paths), longest first."""
    for form, tag in local_places():
        text = re.sub(re.escape(form), tag, text, flags=re.IGNORECASE)
    # any other absolute drive path (a library's build machine in a warning, another user's folder): the whole token
    return re.sub(r"(?<![\w$])[A-Za-z]:[\\/][^\s\"'()<>|]*", "<path>", text)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "scrub":
        for line in sys.stdin:                         # line by line, so a log piped through it stays live
            sys.stdout.write(scrub(line))
            sys.stdout.flush()
        sys.exit(0)
    if len(sys.argv) >= 3 and sys.argv[1] == "scrub-file":
        for f in sys.argv[2:]:
            fp = pathlib.Path(f)
            fp.write_text(scrub(fp.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
        sys.exit(0)
    if len(sys.argv) >= 2 and sys.argv[1] == "check":
        args = sys.argv[2:]
        staged = "--staged" in args
        args = [a for a in args if a != "--staged"]
        sys.exit(check(pathlib.Path(args[0]).resolve() if args else EXP, staged))
    if len(sys.argv) == 3 and sys.argv[1] == "get":
        print(local(sys.argv[2]))
        sys.exit(0)
    raise SystemExit(__doc__)
