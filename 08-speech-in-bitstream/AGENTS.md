# Rules for agents working in speech-in-bitstream

## A fix is accepted by its diff and a regression test, never by a claim

(Mike, DPC Research team chat 183 and 184, 2026-12-24.)

1. Every fix comes with **its diff** and **a regression test**.
2. The test must **first catch the error on the old code** (the commit before the fix), and **then pass on the
   fixed code**. A test that passes on both was never shown to test anything; it does not count.
3. Run both sides and keep the output: `python scripts/test_regressions.py` extracts each revision with
   `git archive` into its own temporary tree and runs the same check on both, each in its own process, on
   synthetic data. A check exits 0 when the property holds, 10 when it is violated, anything else when the check
   itself broke. Required: old → 10, new → 0. Save the run output under `results/regressions/`.
4. A check that breaks (any exit code other than 0 or 10) is a **failure of the test**, never a pass: fix the
   check, rerun, and say in the report that it broke.
5. A check with no old error to catch is allowed only if the table says so explicitly ("not a regression pair").

Properties that must stay covered (each was a real error, outside review, team chat 177):

| property | caught on |
|---|---|
| QAT really runs: some training forward uses the exact integer arithmetic | `train22b.py` at `123a95a` |
| the untrained network (epoch / step 0) is a checkpoint candidate | `train22b.py` at `123a95a`, `kws_train.py` at `5d52f9d` |
| a failed required check exits non-zero | `step30b.py`, `baseline.py` at `123a95a`; `kws_exact.py` at `5d52f9d` |
| judge (B) exits non-zero when its chosen lambda did not converge | `kws_judge_b.py` at `7b1601a` |
| no machine place, no folder name, no registered parameter as a literal in code (`conf.py check`) | the whole folder at `dac5ce7` (70 findings) |
| the check flags every planted violation it can see statically (16 kinds) | `conf.py` at `80cbb9f` (caught 3 of 16) |
| `--resume` keeps the best float state of the interrupted run | `kws_train.py` at `80cbb9f` |
| the hooks refuse a commit that adds a machine place | `80cbb9f` (no hooks) |
| the check sees new kinds: cwd, interpreter prefix, location variables, system folders, parameters by name, code in `results/` and `phone/` | `conf.py` at `8ec7823` |
| the check reports hooks that are not enabled | `conf.py` at `8ec7823` |
| pre-commit sees a machine place in a file whose name is not ASCII | `hook_precommit.py` at `8ec7823` |
| pre-push refuses an outgoing commit with a machine place made with `--no-verify` on another branch | `hook_prepush.py` at `8ec7823` |
| a resumed run ends with the weights of an uninterrupted one, bit for bit (CPU) | `kws_train.py` at `80cbb9f` |
| commit-msg lets git's merge message through | `hook_commitmsg.py` at `8ec7823` |
| a committed log or result with a machine place is a finding; `scrub` removes this machine's places | `conf.py` at `3a68d4f` |

## No machine places and no constants in code

(Mike, team chat 198; his rule of team chat 234 on 2026-12-20, "это же база".)

- Every parameter of the experiment lives in `settings.json` (committed) and is read only through `scripts/conf.py`.
- Places on this machine (data, build folder, card lease) live in `local.json`, which is never committed;
  `local.example.json` lists its keys. There are no defaults: a missing file or key stops the script by name.
- Code finds paths inside the repository from its own location; no code names the experiment's folder.
- `python scripts/conf.py check` scans the committed code for machine places, folder names and registered parameters
  copied as literals or under a setting's name, class lists, unreadable files, and hooks that are not enabled; it
  must report 0 findings before a commit. Its own pattern (the `PLACE` assignment in `conf.py`, found by the parser)
  is the only line it skips. "The same number with another meaning" goes into `EXCEPTIONS` in `conf.py` (file,
  number, the code it sits in, the reason) — never change a number or hide it in arithmetic to pass the check.
- What the check cannot see, by construction: values computed at run time (`2026 * 10000 + 1224`), paths assembled
  from pieces, and numbers in `GENERIC` (each listed there with the reason it cannot be told from ordinary
  arithmetic). Review still reads for these.
- The scripts of the closed stages 1 and 2 keep their internal constants: they are the record of what ran. Machine
  places and folder names are checked in them too.

## Hooks (Mike, team chat 208)

Enabled for this worktree only: `git config --worktree core.hooksPath <the experiment folder>/hooks` (in a plain
clone: without `--worktree`). A fresh clone has them off; `conf.py check` then reports it with the command.

- `pre-commit`: `conf.py check --staged` (what the commit contains) and the machine-place pattern over every line the
  commit adds anywhere in the repository.
- `commit-msg`: English, `type(scope): subject` with a type from `settings.json`, "team chat N" instead of a bare
  `#N`, a body of at most 15 lines.
- `pre-push`: first the added lines of every outgoing commit (also one made with `--no-verify` on another branch),
  then `conf.py check`, the data tests, the carrier tests and the regression set, with the Python named in
  `local.json` (`python`); nothing is pushed if one fails.
- `--no-verify` is a deliberate exception and is said in the commit message.

## Related rules from the same review

- **A result is named after what actually ran.** Before a number closes a step, compare the run's real command
  line (the `.sh` or argv) with the pre-registered procedure and say which registered steps did not run. A review
  of a training result reads the settings first, then the numbers.
- **Runs leave their trace in the repository.** Every run on data commits its command line, log and result JSON
  under `results/`; weights may stay outside with their sha256 recorded. Logs and results pass through
  `python scripts/conf.py scrub` (or `scrub-file`) first: a traceback or a recorded argument carries this machine's
  places, and `conf.py check` refuses recorded text (`.json .jsonl .log .out .txt .csv`) with a machine place.
- **Gates fail loudly.** Every gate script exits non-zero on a failed required check; PASS, FAIL and SKIP are
  distinct, and SKIP is only for a path that could not run at all and is optional by declaration.
- **Nothing runs on data or on the GPU without Mike's explicit word in the chat** for that step; the test part is
  read once, in the final step, by a script that refuses without `--open-test`.
