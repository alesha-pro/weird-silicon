"""commit-msg (hooks/commit-msg): the message is English, its first line is "type(scope): subject" with a type
from settings.json, a team chat message is written "team chat N" (a bare "#N" would link an issue on GitHub), and
the body is at most hooks.body_max_lines lines (trailers such as Co-Authored-By do not count)."""
import pathlib
import re
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import conf  # noqa: E402

H = conf.S["hooks"]


def problems(msg: str):
    lines = [l for l in msg.splitlines() if not l.startswith("#")]
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return ["the message is empty"]
    out = []
    if re.match(r"^Merge (branch|remote-tracking branch|tag|commit) ", lines[0]):
        return out                         # git's own merge message (Zcode 213)
    types = "|".join(H["commit_types"])
    if not re.match(rf"^({types})(\([\w./-]+\))?!?: \S", lines[0]):
        out.append(f"first line must be 'type(scope): subject' with type in {H['commit_types']}")
    if re.search(r"[\u0400-\u04FF]", "\n".join(lines)):
        out.append("the message must be in English (Cyrillic found)")
    if re.search(r"(?<![\w/&])#\d+\b", "\n".join(lines)):
        out.append("write 'team chat N', not a bare '#N'")
    body = [l for l in lines[1:] if l.strip() and not re.match(r"^[\w-]+: .+<.+@.+>$", l)]
    if len(body) > H["body_max_lines"]:
        out.append(f"the body has {len(body)} lines, at most {H['body_max_lines']}")
    return out


def main():
    msg = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
    bad = problems(msg)
    for b in bad:
        print("commit-msg: " + b, file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
