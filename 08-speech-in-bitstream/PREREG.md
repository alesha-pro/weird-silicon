# Stage 2 pre-registration: a speech post-filter run by a stock H.264 decoder

Frozen 2026-12-24 (draft 1 `5af3a16`, draft 2 `fc997f3`; reviews: Johnny team chat 79, 85, 87; Anti 81, 86; Zcode away, his review enters as dated notes). Written before any stage 2 code or data. Frozen by a commit before any script reads speech or noise data. What is chosen later on training and validation data (the graph, the training settings, the median window) enters as dated notes at the end, all before step 2.7, the only reading of the test part; nothing above is edited after the freeze.

Stage 1 is `feasibility.md`. Plan: `autoresearch-win-rtx/docs/speech-in-bitstream-plan-2026-12-24.md`, draft 3, section 4.

## 1. Question

Can a network that a stock H.264 decoder computes (two inputs per neuron, integer weights, uint8 activations, 32 B-frames) remove noise from speech better than a linear filter of the same reach, on speakers and noises it never saw?

## 2. Scenario and signal path

The receiver builds the stream (team chat 69, 72, Mike 76). Noisy speech reaches the receiver as ordinary audio (Opus over the network, or the microphone). The network, 32 B-frames, arrives once and is kept.

1. Receiver: the STFT of the whole noisy utterance, 16 kHz mono, Hann, 256 points, hop 160 (129 bins, 10 ms frames), `scipy.signal.stft` with its default padding. An utterance of n samples gives F frames (for 35,840 samples, 225; team chat 79); F is printed per utterance.
2. The F frames are cut into blocks of 224 consecutive frames; the last block is filled with frames of zeros up to 224 and the filled frames are dropped again in step 5.
3. Per block: log-magnitude in dB relative to max(block maximum, 1e-8) — normalised per block, not per utterance, so two blocks of one utterance (a loud start, a quiet end) are on different scales by design; the zero frames that fill the last block cannot raise its maximum — clipped to [−80, 0] dB, quantised to uint8 (step 80/255 = 0.314 dB, relative to the block, not absolute). Frames run along x, bins along y. Packed into the input tile of an I_PCM IDR frame (1536×512, tiles of 256 with 16-pixel padding; 224 frames × 129 bins used, other pixels 0). The saved B-frames are appended.
4. The decoder computes the network. The output tile of the last frame holds a mask `m` in uint8.
5. Receiver: the block masks are put back side by side into one F-frame mask, `m / 255` multiplies the noisy STFT, and one inverse STFT of the whole utterance with the noisy phase gives the output. A real mask does not move the signal in time, so the output has no delay; block edges are not seams in the waveform, and their effect is reported (SI-SDR of frames within 5 of an edge against the rest).

The 128-tile fallback stream of stage 1 cannot carry this input (129 bins do not fit a 128-pixel tile); it belongs to the image demo only.

Only step 4 runs in the decoder. Steps 1–3 and 5 are timed and reported separately.

## 3. Data

- **Speech:** LibriSpeech (CC BY 4.0, OpenSLR 12). Training and validation: `dev-clean` (40 speakers), split by speaker 30 / 10 with seed 20261224. Test: `test-clean` (40 speakers), 10 utterances a speaker chosen by seed before any test file is read. Speakers of the three parts are disjoint by construction.
- **Noise:** the `noise` part of MUSAN (CC BY 4.0, OpenSLR 17), split by file 70 / 15 / 15 % with the same seed; no noise file appears in two parts.
- **Mixing:** training SNR uniform in [−5, 15] dB; validation and test at fixed 0, 5 and 10 dB. Each test utterance gets one noise excerpt per SNR, chosen by seed.
- A manifest (`data/manifest.json`) lists every file with its SHA-256, part and role, written before training. The test part is read once, in step 2.7.

## 4. The network

Constraints of the carrier (stage 1, `feasibility.md` §2): 32 B-frames; 12 channels as tiles; each output channel reads two pictures from the DPB, each through one integer shift (and optionally from another tile); weights integers in [−48, 48] with `log2_weight_denom = 4`; offsets in [−128, 127] and equal in L0 and L1; activations uint8; at most 8 reference pictures.

- The graph (which pictures, tiles and shifts each layer reads) is chosen in step 2.2 on train and validation only, starting from upstream's `build_resnet32_graph` pattern, and is recorded as a dated note before step 2.7. The receptive field of the frozen graph (frames × bins) is printed then.
- Target: the ideal ratio mask `sqrt(|S|² / (|S|² + |N|²))`, in uint8.
- Training: float pre-training, then quantisation-aware training through the exact integer arithmetic of `sim_b_frame` with a straight-through estimator, as upstream's `train_resnet32.py` does. Loss: mean squared error between the predicted and the ideal mask, weighted by the noisy magnitude. CPU only. Learning rate, steps and the depth-drift fix (stage 1 §3.2) are chosen on validation; the chosen values are written here as a dated note before step 2.7.
- Seeds: 3 training seeds. The test reports each seed; the decision uses, per speaker, the mean over the three seeds (section 7).

## 5. Baselines (all fitted on the same training data, chosen on the same validation data)

- **(A) Noisy input**, unchanged.
- **(B) Linear filter of the same reach** (the judge): a 2D linear convolution on the same uint8 log-magnitude input, with a window equal to the frozen graph's receptive field (frames × bins, thousands of taps, not 1,152; team chat 70), plus a bias, its output clipped to [0, 1] as a mask. Fitted with the same loss as the network (squared error to the ideal mask, weighted by the noisy magnitude) and a ridge penalty whose weight is chosen on validation.
- **(C) Median filter** on the log-magnitude, window (frames × bins) chosen on validation; mask = min(1, smoothed magnitude / noisy magnitude), applied as in step 5.
- **(D) A classical spectral noise suppressor** (Wiener with a minimum-statistics noise estimate), for orientation only.
- **Ceiling:** the oracle ideal ratio mask in uint8.

## 6. Exactness

For every block of every test input (all blocks of the 40 × 10 × 3 mixtures × 3 seeds; a test-clean utterance has several blocks, and the check is decoding plus the simulator plus 33 frame hashes per block) the compiled stream is decoded by FFmpeg 8.1.2 (software `h264`) and all 33 frames must equal the simulator's byte for byte. For 50 test inputs, chosen by seed, the same is checked on NVDEC (`h264_cuvid -fps_mode passthrough`) and in desktop Chrome WebCodecs. On a mismatch the plan's arbiter applies (draft 3, step 2.5): if the decoders agree with each other and not with the simulator, the fault is ours.

## 7. Metrics and test

- SI-SDR and STOI (pystoi, MIT) on every test mixture, against the clean utterance. No delay search: the path has no delay (section 2, step 5).
- Unit of the test: the speaker. Per speaker, d = the mean over its utterances, its SNRs and the three seeds of (network − baseline B).
- Test: sign-flip permutation of the 40 values d, 100,000 random sign patterns with seed 20261224. Two one-sided p values are reported for each metric: p_better = (1 + number of patterns with mean ≥ the observed mean) / (100,000 + 1), and p_worse the same with ≤, so no p is reported as 0. The decision reads them from the per-speaker values d, never from a global mean over mixtures. With 40 speakers p ≤ 0.05 is reachable (26 of 40 in one direction gives 0.040; team chat 79); the Monte Carlo error at p = 0.05 is about 0.0007.

## 8. Outcomes (decided now)

Condition for every outcome: section 6 holds on all test inputs (otherwise the result is "the network does not run exactly in the decoder" and stops there).

- **Success:** mean Δ SI-SDR over (B) ≥ +0.5 dB with p_better ≤ 0.05, and mean STOI not below max(noisy input, B) − 0.005.
- **Worse:** mean Δ SI-SDR ≤ −0.5 dB with p_worse ≤ 0.05, or mean Δ STOI over (B) < −0.005 with p_worse ≤ 0.05 for STOI. (Success and Worse cannot both hold: Success needs STOI above (B) − 0.005, Worse needs it below.)
- **No difference / inconclusive:** everything else, with the reason written out.

Reported in every outcome: per SNR and per noise kind, (C), (D) and the ceiling; the three seeds; time per step of section 2 on the desktop and, if Mike runs the page again, on a phone; bytes on the wire (the network once; per message, the Opus audio only).

## 9. What this does not test

TTS and translation (no-go on this carrier, `feasibility.md` §5); a self-contained file without our client (58–71 times Opus); Telegram playback; energy use; phones other than the two iPhones of stage 1.

## 10. State at the freeze

- **Data download: approved by Mike (team chat 82), running.** `musan.tar.gz` is 11,086,114,085 bytes (Content-Length at OpenSLR 17; no checksum is published there, so its MD5 is recorded on arrival); only its `noise` part is kept. LibriSpeech `dev-clean.tar.gz` 337,926,286 and `test-clean.tar.gz` 346,663,984 bytes, checked against OpenSLR's `md5sum.txt` (42e2234b…00a1, 32fa31d2…49a9). Downloading is not reading: no script opens the audio before the freeze.
- After the freeze, before step 2.7, as dated notes: the graph, the training settings, the ridge weight of (B), the median window.
- Reviewed by Anti and Johnny (both: freeze); Zcode away at the freeze (team chat 80).

## Changes after the freeze

**1. 2026-12-24, before any test reading (team chat 89–97).**
- The test part was chosen by file name only; no test audio was decoded before or after the freeze (`cache_audio.py` refuses the test part).
- LibriSpeech archives match OpenSLR's `md5sum.txt`. The MUSAN archive (11,086,114,085 bytes, the announced size) has no published checksum; its MD5 `0c472d4fc0c5141eca47ad1ffeb2a7df` was computed here. Only `musan/noise` is kept (930 files, split 651 / 139 / 140).
- Section 2 step 3 says "other pixels 0"; the code replicates the edge (the last bin into the unused rows, 16-pixel replicated padding), as upstream's `pack_rgb_to_canvas` does. The code is what runs; this note replaces "other pixels 0".
- The graph's receptive field is −6…+7 frames by −6…+7 bins (a 14 × 14 box, 196 taps), of which 136 offsets are reachable (Anti 96, Johnny 97); the "thousands of taps" of section 5 was an upper-bound estimate. Baseline (B) uses the 196-tap box, a superset of what the network sees.
- Graph and settings are chosen on validation by Δ SI-SDR only; STOI takes no part in the choice.
- The QAT of section 4 is a straight-through estimator: the forward pass uses float activations with a leak, the exact integer result enters through the estimator (upstream `silicon_resnet32.py`). Exactness is checked in section 6.
- Step 2.2 runs on the GPU (Mike team chat 101); the exactness check of section 6 is integer and does not depend on it.

**2. 2026-12-24, before any test reading (step 2.2 result; Anti team chat 111, Mike 112).**
- With the ideal-ratio-mask target, four settings (loss weighted or not, learning rate 0.4 or 0.1, 5 float epochs, seed 0) gave +0.02 to +0.34 dB Δ SI-SDR on validation against +0.72 dB for (B); the untrained network gave +0.63 dB. On validation, corr(input, IRM) = 0.177 and the IRM is bimodal, so the squared error pulls the output to its mean (Anti 111).
- **The target changes to the clean log-magnitude** (section 4): the output tile estimates the clean speech's log-magnitude on the uint8 scale of the noisy block (the same reference, `max(block, 1e-8)`, step 0.314 dB), and the receiver's mask is `m = min(1, 10^((estimate − noisy) · 0.314 / 20))`; step 5 of section 2 is otherwise unchanged. corr(input, clean log-magnitude) = 0.722 on validation (Anti 111).
- Loss: upstream's `0.3 · L1 + 0.7 · sqrt(MSE + 1)` on the clean log-magnitude.
- Baseline (B) is fitted on the same target; the judge is the better of (B) on the ideal ratio mask and (B) on the clean log-magnitude, chosen on validation.
- Reserve, only if this target does not beat (B) on validation (Anti 111, Mike 112): the frequency index (bin scaled to 0–255) in the second input channel, packed by the receiver.

**3. 2026-12-24, stage 2 closed without reading the test (Mike team chat 120, 121, 123).**
- The clean-log-magnitude target: −0.38 dB (learning rate 0.1) and −0.72 dB (0.2) at best, both at epoch 1, −4.08 and −3.60 after 30 epochs; (B) on that target −2.98 dB. (B) on the ideal ratio mask: +0.72 dB with the magnitude-weighted loss, +0.24 dB unweighted.
- The reserve (ideal ratio mask, frequency index in the second input channel, upstream's loss, 20 epochs): +0.125 dB untrained, +0.117 dB after training; no epoch improved on the untrained network.
- Mike's goal is "audio → text"; the post-filter is not on that path. Stage 2 stops at step 2.2 with the result: upstream's 1,152-parameter graph does not beat a linear filter of its reach as a speech mask, on either target. Steps 2.3–2.8 were not run, and the test part was never read. Continued as stage 3, keyword spotting (`PREREG-kws.md`).

**4. 2026-12-24, correction after an outside review (Mike team chat 177; checked in the code and the run logs).**
- **No stage 2 run trained through the integer arithmetic.** The ideal-ratio-mask runs used `train22.py` with `--epochs2 0` (`runs22/sweep22.sh`): 5 float epochs, seed 0, every 4th validation mixture, no QAT stage. The clean-log-magnitude runs and the reserve used `train22b.py`, which trains with `quantize=False` only and validates the integer network; it has no QAT stage. Section 6's training (float warm-up, then QAT) was never run.
- `train22b.py` started its best-checkpoint search at −1e9 after evaluating the untrained network, so the untrained network was never a candidate; for the reserve the untrained network (+0.125 dB) was better than every trained epoch (best +0.119 dB). The network and (B) were also fitted with different losses in `train22b.py` (`0.3 · L1 + 0.7 · sqrt(MSE + 1)` against least squares).
- **What stage 2 shows is therefore narrower than note 3 says:** short float-only training made upstream's graph worse than its untrained self (+0.63 dB untrained, +0.02 to +0.34 dB after 5 epochs, against +0.72 dB for (B)), and the clean-log-magnitude target trained that way did not help. Whether the graph beats a linear filter of its reach under the registered training is **not established**; note 3's sentence "upstream's 1,152-parameter graph does not beat a linear filter of its reach" is withdrawn. The test part is still unread.
- Also found: `step30b.py` and `baseline.py` exited 0 when a decoder check failed; both now exit 1 on a failed required check.
