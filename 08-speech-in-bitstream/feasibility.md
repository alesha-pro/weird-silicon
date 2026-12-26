# Speech in an H.264 stream: stage 1 feasibility

Stage 1 of the plan (`autoresearch-win-rtx/docs/speech-in-bitstream-plan-2026-12-24.md`, draft 3). Upstream code: `alesha-pro/weird-silicon` at `063d4e4` (MIT), folder `01-silicon-bframe`. No network was trained in stage 1. Raw results are in `results/raw/`.

## 1. Baseline (steps 1.0-1.1)

`scripts/baseline.py` → `results/raw/baseline.json`, environment in `requirements.lock`.

- The demo stream (`sample_noisy.png` SHA-256 `486b0647…e8b0` packed into an I_PCM frame plus `static_nn.h264`) decodes to 33 frames. MD5 of the gray plane: frame 0 `74f8d89e…847e`, frame 32 `69250d15…4332`, equal to the reference.
- Software `h264` and `-hwaccel cuda` give the same 33 frames. `h264_cuvid` gives 29 frames unless `-fps_mode passthrough` is set; with it, 33 equal frames. The "1C SHAPE MISMATCH" of `phase1_gate.py` on this machine is this FFmpeg frame-rate artefact, not a decoder error.
- Known defects of upstream code, recorded and not fixed: `run_demo.py --verify-bit-exact` prints no `[verify]` line with `--hwaccel none`; `phase1_gate.py` leaves 1B out of its exit code.

## 2. Operations (step 1.2)

One B-frame is one layer. Every 16×16 macroblock uses bi-prediction with explicit weights, integer-pel motion vectors, no residual and no deblocking (`h264_codec.py` `encode_b_frame`, `sim_b_frame`).

| item | value | source |
|---|---|---|
| operation per output pixel | `clip(((A·w0 + B·w1 + 16) >> 5) + ((o0 + o1 + 1) >> 1), 0, 255)` | `sim_b_frame`, ITU-T H.264 8.4.2.3.2 |
| inputs per neuron | 2 (one from list L0, one from list L1) | B_Bi_16x16 |
| weights | integers in [−48, 48], step 1/32 (`log2_weight_denom = 4`); the encoder allows [−128, 127], the limit keeps ARM NEON FFmpeg inside int16 | `silicon_resnet32.py:351`, README |
| offset | [−128, 127]; L0 and L1 offsets equal in the upstream network, so the average is exact | `h264_codec.py:365,371` |
| activations | uint8 [0, 255]; `clip` is the only non-linearity | spec |
| addressing | per macroblock: which DPB picture (via `ref_pic_list_modification`) and a shift; a shift into another tile reads another channel | `silicon_resnet32.py` `make_mvs` |
| channel layout | 12 channels as 6×2 tiles of 256 (or 128) with 16-pixel edge padding | `run_demo.py` `pack_rgb_to_canvas` |
| reference pictures | `max_num_ref_frames = 8` in the network stream; pictures freed by MMCO | `silicon_resnet32.py:334` |
| exact identity | `w0 = 32, w1 = 0, o = 0` gives `x` for all 256 values and 65,536 pairs | team chat 38, 39, 41 |
| exact neighbour difference | `w = ±32, o0 = o1 = 127` gives `clip(a − b + 127)`, exact for −127 ≤ a − b ≤ 128 | team chat 38, 39 |
| averaging | `w = 16, 16` gives `floor((a + b + 1) / 2)`: +0.25 LSB a layer on average | §3.2 below |
| cost of one layer | 1536×512: one B-slice, 3,072 macroblocks, about 8.3 KB of slice data; 99.94 % of `static_nn.h264` is slice bytes | `audit_zero_residual.py`; team chat 39 |
| cost of one run (32 layers) | decode: desktop FFmpeg software 7.3 ms (all threads) to 13.4 ms (one thread), NVDEC 12–17 ms, all in the low-load round (medians over all rounds 7.5 / 13.4 / 17–28 ms); desktop Chrome software 20.5 ms; iPhone (two devices) 32–47 ms steady | `results/raw/`, team chat 61 |

A plan file per stream (`phone/plan.json`, `plan128.json`, from `scripts/export_plan.py`) lists, for each layer and channel, the two source pictures, the shifts, the weights and the offsets read from the stream. A numpy simulator of that plan reproduces all 33 decoded frames byte for byte; a +1 change to one weight breaks frames 11–32.

## 3. Synthetic limits (step 1.4)

`scripts/synth14.py` → `results/raw/synth14.json`. Speech: four LibriSpeech clips (CC BY 4.0) kept as fixtures in `audio.cpp` (22.3 s, two speakers). Noise: white and pink, seeded, at 0 and 5 dB SNR. STFT: 256 points, 10 ms hop (129 bins, 224 frames = 2.24 s). The mu-law coder matches CPython's `audioop` on all 65,536 inputs and all 256 codes.

### 3.1 Ceiling without a network (mean over the four clips)

| | white 0 dB | white 5 dB | pink 0 dB | pink 5 dB |
|---|---|---|---|---|
| noisy input, SI-SDR / STOI | 0.0 / 0.784 | 5.0 / 0.870 | 0.0 / 0.787 | 5.0 / 0.879 |
| (a) clean log-magnitude in uint8, noisy phase | 10.4 / 0.970 | 14.3 / 0.982 | 9.7 / 0.958 | 13.5 / 0.975 |
| (a) oracle ideal ratio mask, float | 9.97 / 0.956 | 13.49 / 0.973 | 9.49 / 0.941 | 12.92 / 0.963 |
| (a) oracle ideal ratio mask, uint8 | 9.97 / 0.956 | 13.49 / 0.973 | 9.49 / 0.941 | 12.92 / 0.963 |
| (a) clean log-magnitude in uint8, clean phase | 40.4 / 1.000 | 40.5 / 1.000 | 40.2 / 1.000 | 40.1 / 1.000 |
| (b) mirrored mu-law round trip of clean speech, SI-SDR | 37.2 | 37.3 | 37.3 | 37.3 |

Eight bits cost nothing measurable for the mask (uint8 equals float to 0.01 dB) and leave about 37–40 dB for the signal itself. With the noisy phase, the ceiling of (a) is 9.5–14 dB, 8.5–10 dB above the noisy input. **Neither candidate is stopped by the ceiling rule** (ceiling at least 0.5 dB above the noisy input).

### 3.2 Depth

On the uint8 log-magnitude pictures of the noisy clips, against the same chain in float:

| layers | identity, max error | residual average, mean / RMS error (LSB) | same with o = −1 on every 4th layer |
|---|---|---|---|
| 8 | 0 | +2.00 / 2.05 | 0.00 / 0.45 |
| 16 | 0 | +3.99 / 4.04 | −0.01 / 0.67 |
| 32 | 0 | +7.92 / 8.09 | −0.08 / 1.65 |

The identity path is exact. The averaging path drifts by +0.25 LSB a layer from round-half-up; an offset of −1 on every fourth layer removes the drift, and what is left (1.65 LSB RMS after 32 layers, about 0.5 dB on the log scale of (a)) is above the plan's 1 LSB **design flag**: training must see the integer arithmetic (as upstream's QAT does) and deep plain averaging chains should be avoided.

### 3.3 Neighbour differences outside the exact range

| | share of neighbour pairs with a − b outside −127..128 |
|---|---|
| (b) mirrored mu-law, consecutive samples | 3.39 % (12,123 of 357,356) |
| (a) uint8 log-magnitude, consecutive frames | 0.022 % |
| (a) uint8 log-magnitude, neighbouring bins | 0.007 % |

### 3.4 Cost outside the decoder for (a)

numpy on this machine, 2.24 s of audio: STFT 0.13 ms, inverse STFT 0.57 ms (`synth14.json` `timing_ms`; the numbers first written here, 0.19 and 0.92, were from an earlier run of the script, before its mu-law encoder was fixed at the clipping edge). Small against the decoder's 7–47 ms a run.

## 4. Candidates (step 1.5)

Computed from the measured numbers above; nothing here was trained.

| | (a) log|STFT| / mask + inverse STFT with the noisy phase | (b) waveform in mirrored mu-law |
|---|---|---|
| audio per run (one input tile) | 2.24 s (224 frames × 129 bins) | 3.14 s (224 × 224 samples), 2.30 s with overlap-save |
| receptive field of 32 layers with shifts ±1–2 (upper bound, if every layer shifts) | up to 0.3–0.6 s in time and 32–64 bins in frequency | up to 2–4 ms: shorter than a pitch period |
| ceiling with what the receiver has | 9.5–14 dB SI-SDR (noisy phase; the 40 dB row needs the clean phase, which the receiver does not have) | 37 dB: the mu-law quantisation of clean speech itself (int16 alone gives 79–84 dB, team chat 72) |
| exact-range misses of neighbour differences | 0.02 % | 3.4 % |
| work outside the decoder | STFT and inverse STFT, about 1 ms per 2.24 s | mu-law table, negligible |
| decode, real-time factor (decoder only, 1536×512) | desktop 0.003–0.009, iPhone 0.014–0.021 | 0.002–0.015 |
| bytes per run: input as I_PCM (1536×512, 4:2:0) | 1.18 MB per 2.24 s ≈ 527 KB/s | 1.18 MB per 3.14 s ≈ 376 KB/s |
| bytes once: the network (32 B-frames) | 267 KB (`static_nn.h264`) | same order |
| for comparison: Opus 16 kbit/s | 2 KB/s | 2 KB/s |

**Delivery depends on who builds the stream** (team chat 69, 72). If the receiver builds it, the input frame never travels: the noisy speech arrives as ordinary Opus (or comes from the microphone), the receiver packs its own I_PCM frame and appends the 32 B-frames it already has, and only the network travels, once (267 KB). Zcode checked on the decoder that a new IDR followed by the same saved B-frames, repeated, gives for each block the same frames as a separate stream. Candidate (a) needs the noisy phase at the receiver anyway, so a compressed log-magnitude picture cannot replace the audio. A self-contained file is a different case: about 51 KB of per-macroblock I_PCM (input tile only) plus 267 KB of B-frames a run, 58–71 times Opus (team chat 69, 72). As first written below:

**Delivery is the weak point of both, by two orders of magnitude.** The network costs 267 KB once, but its input frame is sent uncompressed as I_PCM. The input does not have to be I_PCM: an ordinary intra-coded frame decodes bit-exactly on every conforming decoder too, so a lossily coded log-magnitude picture could carry the input in a few kilobytes, at the price of training the network on the coded input. That is unmeasured.

## 5. Decision (step 1.6), for Mike

By the plan's rules: no candidate is stopped by the ceiling; the depth result is a design flag; the phone rule is met for the decoder side (bit-exact on two iPhones and desktop Chrome, 32–47 ms a run on the phones), while the "faster than plain code on the phone" comparison is unsettled because the same JavaScript took 1,446–2,571 ms on the phones against 45 ms in Node and Firefox and 69 ms in desktop Chrome (32–57× and 21–37×), likely without JIT; the Telegram delivery test (1.3) is still open.

Proposed after review (team chat 69, 70, 72): go to stage 2 with candidate **(a)**, scenario "the receiver builds the stream" (input exact uint8, nothing but Opus and the network on the wire), PREREG first; the intra-coded input is not needed for (a). The stage 2 PREREG must fix: the same-reach linear baseline by the graph (a 2D convolution, thousands of taps, not 1,152), and at least 6 held-out speakers, because a speaker-level permutation on 2 speakers cannot reach p ≤ 0.05 (team chat 70).

**Stage 3, text only (plan §5).** TTS and translation are no-go on this carrier: one network has 1,152 parameters and two inputs per neuron, about 1,650 times fewer parameters than the smallest pocket-tts variant (1.9M), and translation needs recognition and a language model as well. What the decoder can carry is a post-filter in front of the speaker, not the speech model.
