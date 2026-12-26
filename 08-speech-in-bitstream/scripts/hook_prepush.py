"""pre-push (hooks/pre-push): nothing is pushed unless (1) no outgoing commit adds a machine place anywhere in the
repository (each pushed commit, read from git's stdin: a commit made with --no-verify on another branch is caught
too, Zcode team chat 213), and (2) the checks and the tests pass on this machine: conf.py check, the data tests,
the carrier tests and the regression set (AGENTS.md). Runs with the project's Python named in local.json
("python", no default: without it nothing is pushed)."""
import pathlib
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import conf  # noqa: E402


ZERO = "0" * 40


def outgoing_commits(stdin_text):
    """the commits a push sends that no remote has yet: for each "<local ref> <local sha> <remote ref> <remote sha>"
    line of stdin, minus every commit reachable from a remote-tracking ref (upstream's, already published)."""
    shas = []
    for line in stdin_text.splitlines():
        parts = line.split()
        if len(parts) != 4 or parts[1] == ZERO:
            continue                                   # a deletion sends nothing
        local_sha, remote_sha = parts[1], parts[3]
        # commits already on a remote-tracking ref are not ours to check: a merge of upstream would otherwise send
        # every upstream commit through our rules (an upstream shell script's null-device redirect refused the push)
        rng = ([local_sha] if remote_sha == ZERO else [f"{remote_sha}..{local_sha}"]) + ["--not", "--remotes"]
        r = subprocess.run(["git", "-C", str(conf.REPO), "rev-list", *rng], capture_output=True, text=True, check=True)
        shas += r.stdout.split()
    return list(dict.fromkeys(shas))


def _pattern_lines(sha, path):
    """lines of the check's own pattern assignment in conf.py at commit sha (named PLACE now, MACHINE before)."""
    if pathlib.PurePosixPath(path).name != "conf.py":
        return set()
    import ast
    blob = subprocess.run(["git", "-C", str(conf.REPO), "show", f"{sha}:{path}"], capture_output=True)
    try:
        tree = ast.parse(blob.stdout.decode("utf-8", "replace"))
    except SyntaxError:
        return set()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("PLACE", "MACHINE")
                                                for t in node.targets):
            out |= set(range(node.lineno, node.end_lineno + 1))
    return out


def outgoing_places(stdin_text):
    """each outgoing commit: a machine place on a line it adds to CODE (Mike team chat 222: paths in recorded text
    of the history do not matter, hard-coded paths in code do). Parameters, folder names and recorded text are
    checked on the tip by conf.py check, not commit by commit (old commits would fail rules made later)."""
    from hook_precommit import added_lines
    bad = []
    for sha in outgoing_commits(stdin_text):
        exempt = {}
        for path, n, text in added_lines(sha):
            suffix = pathlib.PurePosixPath(path).suffix
            if suffix not in conf.CODE_SUFFIXES or suffix in conf.TEXT_SUFFIXES and path.split("/", 1)[-1].startswith(conf.DATA_DIRS):
                continue
            if path not in exempt:
                exempt[path] = _pattern_lines(sha, path)
            if n in exempt[path] or (n == 1 and text.startswith(conf.SHEBANG)):
                continue
            if conf.PLACE.search(text):
                bad.append(f"{sha[:8]} {path}:{n}: machine place: {text.strip()[:100]}")
    return bad


def main():
    bad = outgoing_places(sys.stdin.read())
    if bad:
        print("\n".join(bad), file=sys.stderr)
        print("pre-push: an outgoing commit adds a machine place; nothing was pushed", file=sys.stderr)
        return 1
    py = conf.local("python")
    env_note = "CUDA hidden for the tests"
    import os
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    steps = [("conf.py check", [py, str(HERE / "conf.py"), "check"]),
             ("data tests", [py, str(HERE / "test_kws_data.py")]),
             ("carrier tests", [py, str(HERE / "test_kws_carrier.py")]),
             ("regression set", [py, str(HERE / "test_regressions.py")])]
    for name, cmd in steps:
        print(f"pre-push: {name} ...", file=sys.stderr, flush=True)
        r = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print((r.stdout + r.stderr)[-1500:], file=sys.stderr)
            print(f"pre-push: {name} failed (exit {r.returncode}); nothing was pushed ({env_note})", file=sys.stderr)
            return 1
        print(f"pre-push: {name} passed", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
