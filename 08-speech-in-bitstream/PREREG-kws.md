# Stage 3 pre-registration: spoken words recognised by a stock H.264 decoder (keyword spotting)

**Frozen 2026-12-24** (Mike team chat 166; last review: Anti 167 on draft 3c, Zcode 172 on draft 3d `2d81843`, no objections) (draft 1 `fb7e98c`, draft 2 `ed8ec95`, draft 3b `8e3c114`, draft 3c `04569c6`; reviews: Johnny team chat 126 and 164, Anti 127, 146 and 167, Zcode 130–131, 148 and 168; data numbers and parameter budget filled before this review round so it is read once) (Mike, team chat 118, 120, 123: the goal is "audio → text"; keyword spotting first). Frozen by a commit before any script reads speech; step 3.0 and 3.0b are run (section 3), the data is downloaded (section 4), no speech has been read and no network trained. Stage 2 (the speech post-filter) is closed with a negative result (section 9).

## 1. Question

Can a network that a stock H.264 decoder computes turn one second of speech into one of a small set of words better than a linear classifier that sees the same input?

## 2. Signal path (the receiver builds the stream, as in stage 2)

1. Receiver: 1 s of 16 kHz mono → exactly 16,000 samples: a shorter clip is padded with zeros at the end, a longer one keeps its first 16,000 samples; "silence" excerpts are cut at 16,000 samples by construction → log-mel spectrogram: 40 mel bands, 25 ms windows (400 samples), 10 ms hop (160 samples), no centring, only full windows: 1 + (16,000 − 400) // 160 = **98 frames** (a centred STFT would give 101; the feature code prints the frame count, and anything but 98 means the code does not follow this convention; team chat 164), power in dB on a **fixed reference** (0 dB = full scale of the int16 input, not the clip's own maximum), clipped to [−80, 0] dB with an eps floor, uint8. The power scale (window and FFT normalisation) and the mel filter normalisation shift the picture by tens of dB inside that range, so both are fixed in the feature code and printed with the frame count (team chat 168). "silence" excerpts keep the level of their noise WAV, with no random scaling (this project's rule; it does not touch the 11-class speaker test, team chat 167). A fixed reference keeps loudness a feature (Warden §5.5: the clips are cut around the loudest one-second window and the quiet ones are dropped, so absolute level carries signal, team chat 148) and gives "silence" a low, non-degenerate image instead of a full-scale one.
2. Packed into the input tile of an I_PCM frame (frames along x, mel bands along y, edge replication as in stage 2), the saved B-frames appended.
3. The decoder computes the network. In the last frame, one output region per word holds that word's score (uint8).
4. Receiver: reads the scores and prints the word with the highest one ("silence" and "unknown" are words too).

Only step 3 runs in the decoder; steps 1, 2 and 4 are timed and reported separately.

## 3. The carrier is larger than upstream's network (to be checked first, step 3.0)

Upstream's network uses one weight pair per channel tile: 12 channels × 32 frames × 3 = 1,152 parameters. The bitstream allows more, and a classifier needs it (a weight that depends on position, not only on the channel). What is known (team chat 127, 130, 131):
- the weight table (`pred_weight_table`) is in each **slice header** (ITU-T H.264 7.3.3), not in the PPS, so every slice of a frame carries its own table; `h264_codec.py` already writes one table per slice and has no assert on the list length;
- every macroblock chooses its own `ref_idx` inside a slice; the demo stream already does this (each of the 12 tiles uses its own pair of entries, 256 macroblocks each; Zcode's parser);
- for frame pictures the list holds at most **16 entries** (`num_ref_idx_active_minus1` 0..15; 32 only for field pictures). FFmpeg 8.1.2 accepts 16 entries and refuses 17 or more (`libavcodec/h264_parse.c:235`). The 16 entries do **not** need 16 different pictures in the DPB: a valid `ref_pic_list_modification` aliases one picture into every slot, and one IDR in the DPB is enough with a clean log (team chat 146, 148; the earlier claim that each entry needs its own picture, team chat 130, was wrong);
- entries of one list may point at the same picture with different weights (`ref_pic_list_modification`), which is how upstream aliases one picture.

So position-dependent weights at 16×16 granularity are possible within a slice, and more slices per frame (one per macroblock row) multiply the number of tables. The decoder clips only the final value after the shift, not the weighted sum before it (team chat 148).

**Step 3.0 (team chat 140, 141; `scripts/step30.py`, `d64cec3`).** One B-frame with 16 entries per list, 16 slices and a per-macroblock `ref_idx`, bit-exact on FFmpeg software, NVDEC (`h264_cuvid`) and Chrome WebCodecs and both iPhones. Two gaps the reviewers found (team chat 146, 148): all 16 slices shared one weight table, and the `-hwaccel cuda` run had silently fallen back to the CPU.

**Step 3.0b (`scripts/step30b.py`, `afa571f`).** A B-frame where **every one of the 16 slices carries a different weight table** (16/16 distinct), motion vectors are non-zero (whole pixels only; sub-pixel motion is untested anywhere, and the carrier needs only whole pixels) and only 4.5 % of pixels saturate (246/256 output blocks differ). Bit-exact against the simulator on FFmpeg software, NVDEC `h264_cuvid -fps_mode passthrough`, NVDEC `-hwaccel cuda -threads 4` **confirmed running on the GPU** (`NVDEC capabilities`, `pix_fmt: cuda`, no silent fallback; above ~10 threads `-hwaccel cuda` fails with 16 entries, team chat 148), desktop Chrome WebCodecs (hardware NV12, software I420) and an iPhone (Safari, all three WebCodecs modes, team chat 150; the stream it decoded has the same sha256 as `phone30/step30b.h264`). The carrier holds about 32,000 parameters with a distinct table per slice on every decoder we have. **The weights of this stream are all non-negative** (512 weights, 4 to 46; drafts 3b and 3c said "include negatives", copied from a wrong comment in the generator, team chat 168). Negative weights are covered by the stage 1 streams: `phone/stream.h264` carries 167 negative weights of 768 (down to −48, read from the bitstream by `scripts/export_plan.py`), bit-exact on FFmpeg, both NVDEC paths, Chrome and both iPhones.

So a 32-frame network may use many more than 1,152 parameters (16 entries × many slices × 32 frames), and every decoder holds a distinct table per slice.

A note on what the output can hold (team chat 126, 130): every pixel of the last frame is computed, so the output is not the limit; the limit is the number of weights. Keyword spotting needs 12 numbers per run, which is why it is the first "audio → text" task to try; a phrase-level transcription needs a sequence and models of millions of weights (Whisper tiny: 39 M).

## 4. Data

- **Google Speech Commands v2** (CC BY 4.0; `speech_commands_v0.02.tar.gz`, 2,428,923,189 bytes, SHA-256 `af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58` computed here, no checksum published; downloaded and extracted, team chat Mike "качай пока"). The 12-class task of Warden (2018, arXiv:1804.03209, §7.1, read at source): the ten words **yes, no, up, down, left, right, on, off, stop, go**, plus **"unknown"** (clips of the other 25 words) and **"silence"** (1 s excerpts of the background-noise files). Warden §7.1: "The testing is then done by providing equal numbers of examples for each of the twelve categories" (~8.3 % each); the exact counts, the unknown pool and the split hash are in the TensorFlow code, not the paper, so the rule below is this project's, built on the official lists.
- **Splits = the official `validation_list.txt` and `testing_list.txt`; everything else is training.** Checked on the extracted files (names only, no audio): speakers are disjoint across the three parts — train 2,112, validation 256, test 250 speakers, zero overlap (the lists hash the speaker id, the part before `_nohash_`). The test part is read once, in the final step.
- **Balancing (this project's rule, seed 20261224).** Test: each of the 12 classes is subsampled to **396 clips** (the smallest target-word count in `testing_list.txt`; measured target counts 396–425, unknown pool 6,931), so the test is balanced at 12 × 396 = 4,752 (Warden's "equal numbers"). Validation the same, to the smallest validation target count (350; unknown pool 6,278). "unknown" is drawn from the 25 non-target words' clips of that list; "silence" (below) likewise. Training draws classes with equal probability, so the large unknown pool does not dominate.
- **"silence" has no speaker:** it comes from the six noise WAVs of `_background_noise_/` (the seventh entry is a README). Each file is cut by time — first 80 % train, next 10 % validation, last 10 % test — so no second of noise is in two parts; 1 s excerpts are drawn from each part with the seed.
- A manifest with the SHA-256 of every file (and the chosen balanced subsets), written before training. Beside the per-speaker test, the unbalanced accuracy over the full `testing_list.txt` (11 classes — it has no "silence") is reported for comparability with the literature.

## 5. The network and the judge

- **Parameter budget (from step 3.0, measured).** Position-dependent weights hold on every decoder, so a layer (one B-frame) may carry up to 16 entries in each reference list in each slice header, and a frame may have many slices. On a 768×256 input (48×16 = 768 macroblocks) with one slice per macroblock row (16 slices), one frame carries up to 16 slices × (16 + 16) entries × (weight, offset) = 1,024 trained numbers; over 32 frames that is up to **~32,000 parameters** (versus upstream's 1,152). The network is designed inside this budget.
- The graph (how the 98×40 input is pooled and how the 12 class scores are read from the last frame) is designed on training and validation data only, and its exact parameter count is recorded as a dated note before the test. The starting design: a tree of average-pooling B-frames with shifts 1, 2, 4, … (a 2-input neuron averages a picture with its shifted copy) collapses the 98 frames, then position-dependent weights in the later frames act as a per-word template, and 12 fixed regions of the last frame hold the class scores.
- Training: float, then QAT through the exact integer arithmetic (STE), cross-entropy on the word scores; on the GPU (it runs beside other jobs; the card queue is checked first); 3 seeds.
- **Judge (B): multinomial logistic regression on the same uint8 input** (all 40 × 98 values and a bias: 47,052 position-dependent weights, a full linear template of each word; stronger than any linear convolution, team chat 127), ridge weight chosen on validation. "Better than (B)" means the decoder's network beats a full linear template on held-out speakers; it does not by itself say why. With clipping unused the decoder computes a *structured* linear map (two inputs per neuron, fixed connections, fewer weights than (B)), so a gain can come from the non-linearity (clipping, rounding) or from the structure acting as a prior (team chat 164). Reported, not tested: the validation accuracy of the same trained network in the simulator with only the 0–255 limits removed (values kept as wide integers, the decoder's integer rounding unchanged, team chat 168); a small drop means the gain does not come from clipping.
- For orientation, not a judge: published small keyword spotters on the same task (accuracies and parameter counts with their sources, read at source before they are cited).

## 6. Exactness

As stage 2: every test clip through the compiled stream on FFmpeg software, bit-exact against the simulator on all frames; a sample on NVDEC (`h264_cuvid -fps_mode passthrough`, or `-hwaccel cuda` only when the log confirms it ran on the GPU — no silent CPU fallback, team chat 148) and in Chrome; the arbiter of plan step 2.5 on a mismatch.

## 7. Metric and test

- Top-1 accuracy on the official test list. A word's score is the sum of the pixels of its output region (an exact integer). The network's answer is the word with the highest score; **a tie at the top counts as a wrong answer** in every accuracy and in d (stricter than a fixed class order: (B) is float and does not tie, so a tie-break would hand the network free guesses; should (B) tie, the class order of section 4 decides). The rule is strict only for the network: it is fair for "Success", but it can produce "Worse" by itself, so "Worse" is read together with the printed share of ties (team chat 168); the share of tied test clips is printed, and beside it, not tested, the accuracy with ties broken by the class order of section 4 (team chat 164).
- Unit of the test: the speaker, on the **balanced test subset** (the 11 speech classes × 396 = 4,356 clips; "silence" has no speaker and is left out). Per speaker, d = accuracy of the network − accuracy of (B) over that speaker's clips in the subset, mean over the 3 seeds; the mean d is the simple unweighted mean over the speakers with at least one clip in the subset (their number is written in the manifest). Sign-flip permutation over those speakers, 100,000 patterns, p = (1 + count) / (N + 1), p_better and p_worse. Reported beside it, not tested: the balanced 12-class accuracy (with "silence"; labelled: the 396 test "silence" clips are cut from 39.9 s of noise, so each second is reused about 10 times and they are about 40 independent samples, not 396, team chat 164), and the unbalanced accuracy over the full `testing_list.txt` (its 11 classes, no "silence") for comparability.

## 8. Outcomes (decided now)

- **Success:** mean d ≥ +5 percentage points with p_better ≤ 0.05.
- **Worse:** mean d ≤ −5 points with p_worse ≤ 0.05.
- **No difference / inconclusive:** everything else.

Reported in every outcome: accuracy per word, the confusion matrix (with a 13th column "tie" when any test clip ties, so each row still sums to its clip count, team chat 167), the three seeds, (B) with its ridge weight and its validation accuracy printed beside its test accuracy (47,052 weights is close to the number of training clips, so the strength of (B) is a choice made on validation, team chat 164), the parameter count used (the network has fewer parameters than (B): at most 32,768 against 47,052, so a gain is not bought with capacity), time per step on the desktop and on a phone, bytes on the wire (the network once).

## 9. Stage 2, closed

Speech post-filter in the decoder, step 2.2 on validation, seed 0: the ideal-ratio-mask target gave at best +0.34 dB SI-SDR over the noisy input (four settings), the clean-log-magnitude target −0.38 dB at best (even the linear filter fell to −2.98 dB there), the reserve with a frequency channel about +0.1 dB; the linear 14 × 14 judge gave +0.72 dB. Upstream's 1,152-parameter graph does not beat a linear filter of its reach as a speech mask. The test part of stage 2 was never read. (Stage 2 PREREG, dated notes 1–2; logs in `~/.dpc/build/speech-data/runs22`.)

## 10. Open

- Reviewed by Anti (team chat 146, 167), Zcode (148, 168) and Johnny (164); their fixes applied in drafts 3b, 3c and 3d. Step 3.0b is closed on every decoder, iPhone included (team chat 150).
- Frozen 2026-12-24. Next: train on Mike's separate word. What is chosen later on training and validation data (the graph inside the 32,768 budget, the training settings, the ridge weight of (B)) enters as dated notes at the end, all before the test is read once; nothing above is edited after the freeze.

## Dated notes (after the freeze; nothing above is edited)

**1. 2026-12-24, correction of section 9 (Mike team chat 177, outside review; stage 2 PREREG dated note 4).** Section 9's "upstream's 1,152-parameter graph does not beat a linear filter of its reach as a speech mask" is withdrawn: no stage 2 run trained through the integer arithmetic (the ideal-ratio-mask runs were 5 float epochs with `--epochs2 0`; `train22b.py` has no QAT stage), and the untrained network (+0.63 dB) was close to (B) (+0.72 dB). Stage 2 shows only that short float-only training made the graph worse. The stage 3 code takes the lessons on: `kws_train.py` has a float phase followed by QAT, the untrained network and every exact evaluation are checkpoint candidates, float and integer validation are logged side by side, and the network and (B) are both fitted by class-balanced cross-entropy; every gate script exits 1 on a failed required check.

**2. 2026-12-24, training protocol choices, written before any run on data (Zcode team chat 187; Anti 181).** Section 5 says "float, then QAT"; these details are choices of this project, fixed here before the first run: QAT starts from the float state with the best float validation accuracy (step 0 included), not from the last float step; the checkpoint kept for the test is the one with the best exact-integer validation accuracy over every evaluation of the run, step 0 included; the training logit scale (argmax-invariant, not part of the stream) has its own Adam group with learning rate 0.01, clamped to [1, 100]; the time-shift augmentation stays off unless a later dated note turns it on before the test. Two graphs are candidates, v0 (time averaged before the readout, 12,120 parameters) and v1 (two time positions kept, 13,400); which one goes to the test is chosen on validation only and recorded here before the test. Every run's command line, log and result JSON are committed under `results/kws/`; weights stay outside the repository with their sha256 recorded.

**3. 2026-12-24, the training settings, fixed before any run on data (Zcode team chat 206).** Dated note 2 names the protocol; the numbers are those of `settings.json` at commit `f696db1`, sha256 `5ae282b86c246f90beff9770ce4fa1792d0086489f7f88e51dd12bf4e06465a5`, read by every script through `scripts/conf.py`: float learning rate 0.5 then QAT 0.1 (cosine decay within each phase), batch 64, 3,000 float and 3,000 QAT steps, validation every 500 steps (batches of 128), logit scale starting at 10, clamped to [1, 100], with its own learning rate 0.01, gradient clip 10, leaky clip 0.01, GPU memory cap 0.28 of the card, graph input re-read at layers 7, 13 and 19. A run with any other value is a different run and gets its own dated note before it starts. `--resume` continues a run with its weights, both best records, Adam's state and the random state, and writes the resume into the log.


**4. 2026-12-25, before the speed check and before any full run (Zcode team chat 221, Anti 220, Mike 222-223).**
- `settings.json` is now sha256 `c267d4998985dc7d14dc5f763ea67d931762def76ec7d6067f54e43615689932` (commit `cb9037a`); since dated note 3 only `exact.chunk` was renamed `exact.clips_per_stream` (same value). Every full run uses `--deterministic`: without it two uninterrupted CPU runs already differ, and a resumed run equals an uninterrupted one only with it.
- The short probe of 2026-12-25 (Mike team chat 215: 50 float steps of v0 and v1; 120 training clips with 400 float + 200 QAT steps; without `--deterministic`) is recorded here after it ran: a check of speed and trainability, not a result. Both graphs fitted the 120 clips (100 %, exact integers).
- **Speed check, rule fixed before it runs (Mike team chat 223, option A):** with `--deterministic`, batch 64, 96 and 128, 5 warm-up steps and 30 timed steps each in the float and in the QAT forward, peak memory and GPU load recorded, the card free of other jobs (recorded). Batch 128 with 1,500 + 1,500 steps (validation every 250) replaces batch 64 with 3,000 + 3,000 **only if** at 128 the clips per second are at least 1.5 times those at 64 in both float and QAT **and** the peak stays within `train.gpu_frac`; otherwise batch 64 and 3,000 + 3,000 stay. Batch 96 is measured for the record only. The recipe chosen goes into dated note 5 with the new settings hash, before the first full run, the same for both graphs and every seed.
- **Graph choice (Mike team chat 223):** one seed of v0 and one of v1, the graph with the better exact validation accuracy (ties wrong) is chosen, then two more seeds of it. The test stays closed.

**5. 2026-12-25, the speed check and the recipe of the full runs (rule of dated note 4; Mike team chat 223).** Run with `results/kws/run_gpu_speed.sh`, the card free before it (0 % load), `--deterministic`; results in `results/kws/speed_v0.json`, `speed_v1.json`. At batch 64 the card is already at about 96 % load: v0 0.54 s a float step and 0.61 s a QAT step, v1 the same within 1 %. Batch 128 gives 1.10 times the clips per second in float, and its QAT step does not fit within `train.gpu_frac` (out of memory). The rule is not met for either graph, so **batch 64 with 3,000 + 3,000 steps stays**: `settings.json` sha256 `6f26edc0a9b500f423d328dfe8d7bd05ad9c7f2bd6a7f9316b35656854edbc3a` (commit `05cb32c`), `--deterministic`, the same recipe for both graphs and every seed. A full run takes about an hour. A first speed attempt stopped before measuring (cuBLAS workspace not set for deterministic CUDA; fixed, its log kept).

**6. 2026-12-25, step 1 of the full runs and the graph choice (rule of dated note 4; Mike team chat 226).** Run with `results/kws/run_train.sh v0 0 v1 0`, the card and its lease free before it, `--deterministic`, `settings.json` sha256 `6f26edc0a9b500f423d328dfe8d7bd05ad9c7f2bd6a7f9316b35656854edbc3a`, about 59 minutes a run, no interruption. Exact validation accuracy (4,200 clips, 12 × 350, ties wrong; no tie occurred):

| graph | parameters | best float (step) | best exact, the checkpoint kept (step) | without the 0..255 limits at that checkpoint |
|---|---|---|---|---|
| v0 | 12,120 | 63.69 % (3,000) | **66.71 %** (5,500, QAT) | 8.64 % |
| v1 | 13,400 | 61.38 % (3,000) | 64.00 % (6,000, QAT, the last step) | 3.07 % |

By the rule **v0 is chosen**; the next step is two more seeds of v0 (seeds 1 and 2) with the same recipe, on Mike's word. One seed per graph: the 2.7-point gap is not a measured difference between the graphs, only the choice the rule asked for. v1 was still improving at its last step. The linear judge (B) reads 56.24 % on the same validation set; the comparison with it is made on the test only (section 7). Results in `results/kws/train/` (the result and log of each run, sha256 of each kept checkpoint), the console output in `results/kws/logs/run_train_v0_v1_seed0.out`. The test stays closed.

**7. 2026-12-25, step 2: seeds 1 and 2 of v0, and the validation rehearsal (Mike team chat 276, 281; reviews Anti 285, Zcode 286).** Run with `results/kws/run_train.sh v0 1 v0 2`, the card emptied and its lease free before it, `--deterministic`, `settings.json` unchanged (sha256 `6f26edc0…` as in dated note 6), about 59.5 minutes a run, no interruption, no resume. Exact validation accuracy (4,200 clips, 12 × 350, ties wrong):

| seed | best float (step) | best exact, the checkpoint kept (step) | without the 0..255 limits at that checkpoint |
|---|---|---|---|
| 0 (dated note 6) | 63.69 % (3,000) | **66.71 %** (5,500) | 8.64 % |
| 1 | 61.24 % (3,000) | **66.48 %** (5,500) | 9.71 % |
| 2 | 53.83 % (3,000) | **58.69 %** (6,000, the last step, still rising) | 9.43 % |

- Seed 2 is weaker from the float phase on. The spread across seeds is a measured property of the recipe; all three seeds go to the test as section 7 says, and none is replaced or rerun: choosing seeds on validation would fit the test's inputs to the validation part.
- Ties: none at any kept checkpoint. During training one clip in 4,200 tied at seed 1 step 4,000 and at seed 2 steps 1,500 and 3,000 (Zcode 286).
- All three kept checkpoints decode bit-exactly in the FFmpeg software decoder (Anti 285: 5 clips × 33 frames each for seeds 1 and 2; Zcode 286: 256 clips of seed 1, about 17 s).
- **Rehearsal of `kws_eval.py` on the validation part, not a result** (Mike 272, 276; the checkpoints were chosen on this part): seed 0 three times, 28 CPU threads, 281 s, mean d +0.1142 over 245 speakers, the network and (B) as in dated note 6 (`results/kws/rehearsal/`). With the three real seeds, run by Anti and Zcode independently: mean d +0.0772, better for 156 speakers, worse for 67, equal for 22. Seed 2 alone gives +0.017. The margin over the +0.05 bar on validation is small and the test has other speakers, so the test may land below it.
- **Checking a hash of a committed file:** hash the committed bytes, `git cat-file blob HEAD:<path> | sha256sum`; a Windows clone with git's default end-of-line conversion holds the same file with CRLF and gives another hash (Zcode 286). This folder's `.gitattributes` keeps its text files LF on every checkout.
- The test stays closed. Before it is read: the fixes to `kws_eval.py` of Zcode 286 (three different seeds of one graph, no overwritten output, the counts checked against the manifest, the hashes of every input in the result), one script for the last step (`results/kws/run_eval.sh`), their review, one rehearsal with it, the outside review, and Mike's word.

**8. 2026-12-26, the order of section 6's samples, fixed before the test (Mike team chat 310-311; Zcode 308).** The last step's script and the final rehearsal are done (`run_eval.sh` at `1829a3e`, record `results/kws/rehearsal/val_v0_seeds012_1829a3e.*`, mean d +0.0772 on validation, committed in `0034bea`); the test runs on `0034bea`, whose code is that of `1829a3e`. Section 6 asks for every test clip on FFmpeg software (inside `run_eval.sh test`) and a sample on NVDEC and in Chrome. Order:
- **Before the test, NVDEC on validation:** `kws_exact.py --decoder cuvid` (`h264_cuvid -fps_mode passthrough`) for each of the three kept checkpoints of v0, on 100 validation clips, every 42nd of `val_x.npy` (all 12 classes, 8-9 clips each, 72 speakers; the subset's sha256 `ebcd85d3…` is recorded with the run). The card and its lease free before it. Any mismatching clip stops the plan before the test: the arbiter of plan step 2.5 decides, and a dated note records it.
- **After the test, a sample of test clips on NVDEC and in Chrome**, as section 6 says. It compares decoded frames with the simulator only; no label and no statistic is read, so it is not a second reading of the result. The Chrome page for these streams does not exist yet; it is written and reviewed before that step. A mismatch there does not change the test's outcome; it is reported beside it, with the arbiter's decision.

**9. 2026-12-26, NVDEC before the test through `-hwaccel cuda` (Mike team chat 316, Anti 315).** The `h264_cuvid -fps_mode passthrough` path of dated note 8 stopped before comparing a frame, twice: with 64 clips a stream, and with one clip (33 frames) a stream, ffmpeg's rawvideo muxer printed "non monotonically increasing dts" (at frame 22 of the first clip in the second attempt), and `kws_exact.py` stops on any decoder message by design. No frame was compared, so nothing is known about the hardware from them; the logs are in `results/kws/nvdec_val/` (the first attempt in `attempt1_chunk64/`). The earlier NVDEC checks (step 3.0, 3.0b) used 2-frame streams, so they did not cover this. Section 6 allows the other path, `-hwaccel cuda`, only when the log confirms it ran on the GPU; `kws_exact.py --decoder cuda` already has that gate. The NVDEC sample before the test is run that way, with the code of `1829a3e` unchanged, on the same 100 validation clips and the three kept checkpoints; the rule of note 8 holds (a mismatch stops the plan before the test). The `h264_cuvid` path is not fixed now; the samples after the test use the path that passes here.

**10. 2026-12-26, the guards of the one reading, after the outside review of `f06a7a9` (team chat 320; Anti 322, Zcode 323; Mike 325, option A).** The outside review found the statistics as planned (silence left out, speakers weighted equally, three seeds averaged, a tie wrong for the network) and six holes in the guards; Anti and Zcode reproduced all six by execution. Fixed, each with a regression check that fails on `f06a7a9` and passes on the fix (`scripts/test_regressions.py`):
- `run_eval.sh test` claims `results/kws/test` with one `mkdir` (no `-p`): of two runs started together only one goes on.
- `kws_eval.py --preflight`, run before the folder is claimed and again at the start of the reading, checks every input that needs no data: each checkpoint's graph, seed and tables and its sha256 against `results/kws/train/<graph>_seed<N>_best.sha256`, the graph and seeds asked for, (B)'s three files, `converged: true`, its weights against `judge_b_weights.sha256` and its record against `judge_b.json`, the manifest, and for the test a folder identical to its commit.
- `kws_judge_b.py` writes no weights when it did not converge; `kws_eval.py` refuses such a judge.
- `kws_eval.py` creates `<result>.started` before it reads the arrays. `run_eval.sh` reports three states: a result (the reading, never again), the marker without a result (the statistics may exist: the team decides, no retry), neither (nothing computed: the folder is moved aside by hand and the team told).
- `kws_exact.py` refuses a non-positive `--chunk` and an empty input, compares every frame, records the decoder runs and frames compared, and fails when fewer than clips × frames were compared.
- `kws_features.py` refuses the training part without `--hashes`; `kws_train.py` refuses arrays that differ from their meta file or were built from another manifest.

Nothing is retrained or rebuilt: the training part was built with `--hashes` (`run_cpu_chain.sh`). The inputs of the test, as recorded and checked on disk on 2026-12-26 (no test array exists in the build folder):

| input | sha256 |
|---|---|
| `results/kws/manifest.json` | `e385d89f1603e04f26c16d2739273f0db029de341cbbaa0d125c6090afd6c8da` |
| `settings.json` | `6f26edc0a9b500f423d328dfe8d7bd05ad9c7f2bd6a7f9316b35656854edbc3a` |
| train_x (87,843 clips) | `74a3cb1b3167b786bbe91edec65dbfdc769b0cd5fa8464f40e7101d47d6c4256` |
| val_x (4,200 clips) | `b71811dc326e82026cb3ffbc6b58325b5e673d2655736c22ffe5d7a29f414182` |
| (B) `judge_b_W.npy` | `19ca85dcaa0abadd743110041df95c52db1a3e93ccbc88e8e74cd376ae0c951c` |
| (B) `judge_b_b.npy` | `75efcf01feec6ddf68d798388dfe3d6b23183208305a3952ff25d7d815f294c5` |
| v0 seed 0 `best.pt` | `8ed951a82fc4b4014d05bc083941cef82224027ea377f64cebaf7e5e90465ac2` |
| v0 seed 1 `best.pt` | `a5fa7b19b439726202ba95de11c5906165255f5f63ab7fcb8f5523450cca688e` |
| v0 seed 2 `best.pt` | `007f20eb5496681b3fece2f46a86df3d78bafe546de542f81bf6376504c8236d` |

Before the test: the review of these fixes, one rehearsal of `run_eval.sh val` on their commit, the outside reviewer's answer, and Mike's word.

**11. 2026-12-26, after the second outside review, of `3d5a564` (team chat 335; Anti 337, Zcode 338; Mike 340).** The outside reviewer confirmed the guards of note 10 and the statistics, and found three things left: `kws_exact.py` stopped comparing a clip's frames after its first mismatch while its count went on; the regression check of `--hashes` passed also on a build that returned without refusing; and the training scripts checked x but not the labels y. Zcode reproduced the first two by execution; Anti confirmed all three in the code. Fixed, with regression checks that fail on `3d5a564` and pass on the fix, unless said otherwise (`scripts/test_regressions.py`):
- `kws_exact.py` compares every frame of every clip and reports the frames that differ.
- The `--hashes` check passes only on the expected refusal. A build that does nothing must fail it, and the part must build with the hash list. This check is about the test itself, so it has no pair on `3d5a564`; on `f06a7a9` it fails, as it should.
- `kws_train.py` and `kws_judge_b.py` read train and val only through `kws_arrays.load_checked`. x must be as its meta file records, built from the committed manifest. y must be the file the label audit checked (`results/kws/labels.json`).
- `kws_judge_b.py` refuses an output folder that already holds a judge, and leaves its files as they were (Zcode 338: deleting old weights would be a second way to lose the only copy of (B)).
- `kws_eval.py` refuses a `--manifest` that is not byte for byte the committed one, before it reads anything.

The label audit (`scripts/kws_arrays.py`, on 2026-12-26, on train and val only; no audio, no test clip; run twice, because only its last print line changed before the commit, and both runs wrote the same record) rebuilt the classes and speakers of both parts from the manifest. For train it used the hash list and the two list files whose sha256 the manifest records, in the order `kws_features.py` builds them. It compared them clip by clip with the frozen arrays:
- train: 87,843 clips, y and speakers equal, counts per class as the manifest;
- val: 4,200 clips, y and speakers equal;
- for both parts, x as its meta file records and the meta naming this manifest.
Record: `results/kws/labels.json`, log `results/kws/logs/labels_audit.out`. Anti (337) and Zcode (338) had found the same independently; Zcode also recomputed 126 training rows of x from the audio. The label files on disk:

| file | sha256 |
|---|---|
| `train_y.npy` | `af6f078970cfb8636038da3536ec56cbb03e95fdb17e7716c798010588807cb8` |
| `train_spk.npy` | `ef476cc14bd580fa5727b21d833d4d4a231d9861f193ab918838a45f6d057a4a` |
| `val_y.npy` | `b28c1bea1d25af2056f6a82bf4344d2f9a24c875188946f2a060bc5bdb8b245c` |
| `val_spk.npy` | `1e0a3b3ed71d1c4c3af10ed8be128ca20aa31437a31dab8392eaf068435efbe9` |

Their files were last written on 2026-12-24, before (B) was fitted and before the three networks were trained (file times; no record of the time names the y hash). Nothing is retrained or refitted; the inputs of the test are those of note 10.

After the test, the result is stated as the criterion of section 8: an observed gain of at least five points, significant against a difference of zero, under the sign-flip test's assumption that, with no difference, each speaker's difference is symmetric about zero. It is not stated as a lower bound of five points.

Before the test: the review of these fixes, the full regression run with its log kept, one rehearsal of `run_eval.sh val` on their commit, the outside reviewer's answer, and Mike's word.

**12. 2026-12-26, the reading of the test and the samples after it.** The outside reviewer gave his ok on `a276486` (team chat 347): one reading, from a clean checkout of `a276486`, the frozen v0 seeds 0 1 2, the standard preflight, on Mike's word; a `result.json.started` without a result would stop everything for a team decision. Zcode ran the test-mode preflight on the real inputs before it (349). On Mike's word (352) `run_eval.sh test --open-test v0 0 1 2` ran once, at `a276486`, the folder equal to its commit, on the CPU (28 threads), in 1709 s. Record: `results/kws/test/` (`3694aa4`); Anti (364) and Zcode (361) checked it file by file, without reading the test arrays.

**Outcome: Success** under section 8. 238 speakers, 4,356 speech clips; mean d **+0.0666** (+6.7 points a speaker; the criterion asks ≥ +5), p_better = 1/100,001 with 100,000 sign flips, p_worse = 1.0. As note 11 says: an observed gain of at least five points, significant against zero, under the sign-flip test's assumption that with no difference each speaker's difference is symmetric about zero; not a lower bound of five points. On validation the same networks gave +7.7 points.

What the mean is made of, from the same record (accuracy; the network against (B), 47,052 weights, ridge 0.001, validation accuracy 0.562):

| | seed 0 | seed 1 | seed 2 | mean of the three | (B) |
|---|---|---|---|---|---|
| 11 speech classes (the primary set) | 0.634 | 0.624 | 0.539 | 0.599 | 0.540 |
| 12 classes, balanced | 0.650 | 0.641 | 0.563 | 0.618 | 0.564 |
| full testing list, 11 classes | 0.480 | 0.451 | 0.357 | 0.429 | 0.393 |
| "go" | 0.298 | 0.336 | 0.179 | 0.271 | 0.485 |

- Two seeds carry the gain: on the speech set, by clip, +9.4 and +8.4 points of accuracy against (B), the third −0.1. Validation showed the same before the test: by clip +11.2, +11.0 and +2.7; per speaker, the primary statistic, +11.4, +10.0 and +1.7 (Zcode 389, recomputed with the evaluator's functions).
- On the full testing list (most clips "unknown") two networks are above (B) (+8.7, +5.8 points) and one below (−3.6); the mean is +3.6. This set was reported, not tested.
- The best single network is about 65 % on 12 classes; the mean of the three is 61.8 % against 56.4 %. These are different figures and are named as such.
- "go" is the weakest word for seeds 0 and 2 and the second weakest for seed 1, after "unknown" (18–34 % against 48.5 % for (B); Zcode 389).
- Ties at the top: 0, 0.04 % and 0 of the clips; the strict rule (a tie is wrong for the network) changed nothing.
- Parameters in use: 12,120 for each network against 47,052 for (B): the gain is not bought with capacity.
- The record keeps the mean and p, not the d of each speaker, so they cannot be recomputed from the record alone; the next stage keeps the per-speaker d (Zcode 361).

**Section 6, the decoders.** Every frame is compared with the simulator by value (FFmpeg, NVDEC) or by sha256 (browsers); no label and no statistic is read in any of these steps, so none of them is a second reading.
- FFmpeg software (inside `run_eval.sh`): every clip of the test part (4,752) and of the full testing list (11,005), all 33 frames, each seed: 0 frames differ.
- NVDEC, `-hwaccel cuda`, the log gate confirming the GPU (Mike 360, option A: the whole test part, not a sample): 4,752 clips × 33 frames for each seed, 0 differ (`results/kws/nvdec_test/`, `df82108`).
- Chrome 159 on the desktop, WebCodecs, the page `phone_kws/index.html` (`30389bb`, reviewed by Anti 364 and Zcode 368; exporter `scripts/kws_web_export.py`): a sample of the test part, every 47th clip, 100 clips a seed, every frame sha256-compared: 3,300/3,300 in each of `prefer-hardware` (frames NV12), `prefer-software` and `no-preference` (I420), for each seed (`results/kws/web_test/`).
- An iPhone, iOS 18.7 Safari, the same page from a private claude.ai link (https is needed for its hashing), a sample of **validation**, not of the test (Mike 378, option B: nothing derived from the test leaves the machine): every 210th clip, 20 a seed: 660/660 in every mode for each seed. The frames were NV12 in all three modes: Safari does not follow the hint, so the report names the mode asked for, not the hardware that ran (`results/kws/web_val/phone/`).
- `prefer-hardware` is a hint the browser may ignore (the WebCodecs specification, as Zcode 368 quotes it); on the desktop it gave NV12 frames, which is the hardware path's format, but chrome://gpu was not read during the run.

**Section 8, time and bytes.** The page times step 3 only, the decoder: one clip (its input frame and the network's 32 frames) through a freshly configured decoder, the median of 5 runs after 2 warm-up ones, and all clips through one decoder, the time divided by the clips; frames closed unread. Steps 1 (log-mel), 2 (packing the I_PCM frame and the B-frames) and 4 (reading the scores) were not timed.

| | steady, ms a clip | one clip, ms |
|---|---|---|
| Chrome desktop, `prefer-hardware` (NV12) | 26.0–26.5 | 31.1–32.2 |
| Chrome desktop, software modes (I420) | 5.1–6.6 | 5.7–9.9 |
| iPhone Safari, any mode (NV12) | 17.8–19.1 | 24–27 |

On the desktop the hardware path is slower than the software one at 768×256; the steady figure is the one to quote, one clip is a latency and is noisy (Zcode 376). Bytes on the wire for one clip: the I_PCM input frame, 393,018 bytes on average over the test sample and 392,851 over the validation sample (294,912 bytes of picture plus macroblock headers and the emulation-prevention bytes its runs of zeros need; 394,762 for an all-zero picture; Anti 387), and the network's B-frames, 125,373–125,673 bytes by seed: about 518 KB; a stream sends the SPS and PPS once (27 bytes). Section 8 says "the network once": in these streams the B-frames are sent with every clip, so the network crosses the wire once per clip.

**Changes after the test, none to what was read.** The regression fixtures of the five `run_eval.sh` test-mode checks remove the committed reading from their temporary copy (`6f23c3b`, 50/50 in `results/regressions/run_2026-12-26e.txt`). `settings.json` gained `web_check` for the browser samples, so its sha256 differs from the `6f26edc0…` the test recorded; the test is pinned by `a276486`. The outside review's two non-blocking findings on `a276486` are fixed with regression pairs (`a474ff6`): labels must be integer class indices (bool, float or out-of-range labels are refused, compared without narrowing), and x must also match the committed copy of its meta file (`results/kws/<part>_meta.json`), so x rewritten together with the meta file beside it is refused; `kws_eval.py`'s own check of the val and test labels refuses non-integer labels the same way (Zcode 389). The frozen train and val arrays load as before.

**13. 2026-12-27, after the outside review of the pull request, at `0338ca2` (team chat 412; Anti 415; Mike 416).** The outside reviewer found three defects and reproduced each; Anti and CC reproduced all three. Fixed, each with a regression check that fails on `0338ca2` and passes on the fix (`scripts/test_regressions.py`):
- **The parameter count.** `parameter_count` counted the entries of active macroblocks only. Motion vectors also read pixels outside them (MB row 15, below the tiles, read by layers shifted downwards), and the entries that computed those pixels reach the scores; training changed them (Anti 415: 16 of them non-zero in each v0 checkpoint). Counted by dependency, back from the pixels of the score regions through every layer's pixel maps: **v0 12,208, v1 13,480**, not 12,120 and 13,400. Where the old numbers stand: the training logs and records, the table of note 6, note 12 and `results/kws/test/result.json` (`parameters_in_use`); they are left as recorded and read as the old formula. Section 8's statement holds with the corrected count: 12,208 against 47,052 for (B), under the plan's ceiling of 32,768. Nothing the decoder computes changes: the weights, streams and scores are the same.
- **The ablation without the 0..255 limits.** `Carrier.forward(mode="noclip")` computed on int64, and with allowed tables a region's total, or a product inside the last layer, can leave int64 and wrap silently (the reviewer reproduced a wrong class). `Carrier.scores_noclip` now gives exact scores at any size (int64 while nothing can leave it, Python integers from the first layer where something could); `forward(mode="noclip")` raises instead of returning a wrapped number; `kws_train.py` reads the exact scores. The recorded ablation figures (note 6; `val_without_0_255_limits` in the test record) did not overflow: an interval bound over every possible input canvas, from the saved tables alone, gives at most 2.75e12 for a region's total and 1.49e11 for a product, against 9.22e18 (Anti 415, recomputed by CC with the same numbers for the three v0 checkpoints and v1). They stand as recorded; nothing was rerun.
- **The browser export.** Streams were named `seed<N>`, so v0 and v1 of one seed overwrote each other. They are named `<graph>_seed<N>`, and two checkpoints with one name are refused before anything is built. The exports made (v0 only) are unaffected.

`scripts/test_regressions.py` takes `--only NAME ...`, so a reviewer with a short time limit can run the set in parts (the hook runs all of it), and warns when files in the temporary folder cannot be run, the cause of the reviewer's earlier hook failures.
