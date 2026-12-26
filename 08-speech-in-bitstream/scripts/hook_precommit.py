"""pre-commit (hooks/pre-commit): refuses a commit that would add a machine place, a folder name, a copied
parameter or a class list. Two checks: conf.py check over the STAGED version of this experiment's tracked files,
and the machine-place pattern over every line the commit adds anywhere in the repository (the upstream folders
too). Deliberate exception: git commit --no-verify, said in the commit message."""
import pathlib
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import conf  # noqa: E402


def added_lines(rev=None):
    """(path, line number, text) of every line the staged commit adds (or commit rev adds), in the whole repository.
    core.quotePath=false: a file name outside ASCII is printed as it is, not quoted and escaped (Zcode 213)."""
    cmd = ["git", "-c", "core.quotePath=false", "-C", str(conf.REPO)]
    cmd += (["show", "--format=", "-U0", "--no-color", "--no-ext-diff", rev] if rev else
            ["diff", "--cached", "-U0", "--no-color", "--no-ext-diff"])
    diff = subprocess.run(cmd, capture_output=True, check=True).stdout.decode("utf-8", errors="replace")
    path, n = None, 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("@@"):
            n = int(line.split("+", 1)[1].split(",", 1)[0].split(" ", 1)[0])
        elif line.startswith("+") and path:
            yield path, n, line[1:]
            n += 1


def main():
    bad = conf.check(conf.EXP, staged=True)
    exp_rel = conf.EXP.relative_to(conf.REPO).as_posix() + "/"
    others = []
    for path, n, text in added_lines():
        if path.startswith(exp_rel):
            continue                       # already checked above, with the exemption of conf.py's PLACE
        if pathlib.PurePosixPath(path).suffix in conf.CODE_SUFFIXES and conf.PLACE.search(text) \
                and not (n == 1 and text.startswith(conf.SHEBANG)):
            others.append(f"{path}:{n}: machine place: {text.strip()[:100]}")
    for o in others:
        print(o)
    if bad or others:
        print("pre-commit: refused. Move places to local.json and parameters to settings.json "
              "(AGENTS.md). Deliberate exception: git commit --no-verify", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
