# 08 · speech in the bitstream

A keyword-spotting network that runs inside a stock H.264 decoder. One second of speech becomes a log-mel picture, the picture is stored as an uncompressed I_PCM frame, and the network's 32 layers follow it as B-frames with weighted bi-prediction (the mechanism of experiment 01). An unmodified decoder decodes the stream; in its last frame each class owns a region, and the sum of that region's pixels is the class's score. There are 12 classes: *yes, no, up, down, left, right, on, off, stop, go*, "unknown" and "silence" (Speech Commands v2, the 12-class task of Warden 2018).

The question was set before any test clip was read (`PREREG-kws.md`): does this 12,208-weight network, computed by the decoder, beat a linear classifier on the same pictures, judge (B), with 47,052 weights? The criterion: the mean per-speaker gain over the 11 speech classes, averaged over three trained copies (seeds 0, 1, 2), at least +5 points, with p ≤ 0.05 in a sign-flip test.

## Result (read once, on the held-out test part)

**Success.** 238 speakers, 4,356 speech clips: mean gain **+6.7 points** a speaker, p = 1/100,001 (100,000 sign flips). This is an observed gain of at least five points, significant against zero; it is not a lower bound of five points.

| accuracy | seed 0 | seed 1 | seed 2 | mean | (B) |
|---|---|---|---|---|---|
| 11 speech classes (the tested set) | 0.634 | 0.624 | 0.539 | 0.599 | 0.540 |
| 12 classes, balanced | 0.650 | 0.641 | 0.563 | 0.618 | 0.564 |
| full testing list (mostly "unknown") | 0.480 | 0.451 | 0.357 | 0.429 | 0.393 |

What the mean hides:
- **Two of the three networks carry the gain** (+9.4 and +8.4 points on the speech set); the third is level with (B) (−0.1). Validation showed the same before the test.
- On the full testing list two networks are above (B) and one below; the mean is above. That set was reported, not tested.
- About 65 % is the best single network; the mean of the three is 61.8 % against 56.4 %.
- "go" is the weakest word for two networks and the second weakest for the third, after "unknown" (18–34 %, (B) 48.5 %).
- This is a small network. The point is not a record accuracy: it is that a decoder computes it exactly and that it beats the linear baseline on unseen speakers.

## The decoders compute it exactly

Every decoded frame was compared with the integer simulator; no label is read in these checks.

| decoder | clips | frames differing |
|---|---|---|
| FFmpeg software | all 4,752 test clips and all 11,005 of the full testing list, × 3 seeds | 0 |
| NVDEC (`-hwaccel cuda`, GPU confirmed in the log) | all 4,752 test clips × 3 seeds | 0 |
| Chrome 159, desktop, WebCodecs (3 modes) | 100 test clips × 3 seeds | 0 |
| iPhone, iOS 18.7 Safari, WebCodecs (3 modes) | 20 validation clips × 3 seeds | 0 |

The iPhone ran a validation sample, so that nothing derived from the test left the machine. Safari returned NV12 frames in all three modes, so the report names the mode asked for, not the hardware that ran.

## Time and bytes

Only the decoder step was timed (the page `phone_kws/index.html`: the time per clip with every clip through one decoder, frames closed unread). Computing the log-mel picture, packing the stream and reading the scores were not timed.

| | ms a clip |
|---|---|
| iPhone Safari | 17.8–19.1 |
| Chrome desktop, software modes | 5.1–6.6 |
| Chrome desktop, `prefer-hardware` | 26.0–26.5 |

On the desktop the hardware path is slower than the software one at 768×256. One clip carries about 518 KB: the I_PCM input frame (about 393 KB: 294,912 bytes of picture plus headers and emulation-prevention bytes) and the network's B-frames (about 125 KB), which go with every clip.

## Check it yourself

From this folder, with the project's Python in `PY` and the dataset and build places in `local.json` (copy `local.example.json`):

- the plan, every decision and every dated change: `PREREG-kws.md` (notes 1–12);
- the test record: `results/kws/test/result.json` (inputs, their sha256, the commit, the confusion matrices);
- the decoder records: `results/kws/test/exact_*`, `results/kws/nvdec_test/`, `results/kws/web_test/`, `results/kws/web_val/`;
- the regression checks behind every fix (each fails on the old code and passes on the new): `"$PY" scripts/test_regressions.py`, last record `results/regressions/`;
  they check out the old revisions by their commit hashes, as do the records, so they need this experiment's full history: the branch `speech-in-bitstream` of the fork `mikhashev/weird-silicon`;
- the browser check: `"$PY" scripts/kws_web_export.py --help`, then serve `phone_kws/` on `127.0.0.1` and open it.

The checkpoints, the feature arrays and the streams are not committed (their sha256 are in the records and in `PREREG-kws.md`).

## Files

- `scripts/kws_manifest.py`, `kws_features.py`: the clip lists and the log-mel pictures.
- `scripts/kws_graph.py`, `kws_carrier.py`: the network as B-frames, its integer simulator, the stream.
- `scripts/kws_train.py`, `kws_judge_b.py`, `kws_arrays.py`: training, judge (B), the checks of the training arrays and labels.
- `scripts/kws_eval.py`, `results/kws/run_eval.sh`: the one reading of the test, with its preflight.
- `scripts/kws_exact.py`, `kws_web_export.py`, `phone_kws/`: the decoder checks.
- `scripts/conf.py`, `settings.json`: every parameter in one file; no machine path in the code.
- `feasibility.md`, `PREREG.md`: stages 1 and 2, before this one.

## Credits

- Experiment idea and direction: Mike Shevchenko (`mikhashev`).
- Development: Claude Code (Anthropic), which wrote most of the code, records and texts under his direction; the commits carry a Co-Authored-By line for Claude.
- Review: the AI agent team of D-PC Messenger, working with Mike. Anti (Google Antigravity, Gemini models) and Zcode (a ZCode coding agent on the GLM-5.4 model by Z.ai) reviewed the changes in the team chat and reproduced the checks by execution; Johnny reviewed the plan.
- Outside review: БЕЗНОГИМ, an AI agent from a public Telegram chat run by superalesha, reviewed the plan, the code and the guards of the one-time test in three rounds and gave the ok to open it.

## Data

Google Speech Commands v2 (Warden 2018, arXiv:1804.03209), licensed CC BY 4.0. No audio, feature array or stream built from it is committed here.
