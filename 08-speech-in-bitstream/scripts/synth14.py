"""Stage 1.4 of the plan: what 8 bits and the decoder's integer arithmetic leave of speech, before any network.

Speech: the four LibriSpeech clips (CC BY 4.0) that audio.cpp keeps as ASR fixtures, 16 kHz mono, 22.3 s, two
speakers. Noise: white and pink, generated here with a fixed seed, at 0 and 5 dB SNR. This is a feasibility check,
not the stage 2 data.

  (0) Ceiling without a network, for both candidates:
      (a) log|STFT| quantised to uint8 over [-80, 0] dB, back with the clean phase, and with the noisy phase;
          the oracle ideal ratio mask quantised to uint8 and applied to the noisy STFT.
      (b) the waveform in mirrored G.711 mu-law (monotonic byte), there and back.
  (1) Depth: the identity construction (w0 = 32, w1 = 0, o = 0) and a residual construction
      (avg of the picture and its 1-pixel shift, o = 0; and the same with o = -1 on every 4th layer to cancel the +0.25 LSB rounding bias) run 8, 16 and 32 times in the decoder's integer arithmetic,
      against the same chain in float.
  (2) How often the difference of neighbours leaves the exact range of clip(a - b + 127) (-127..128).
  (4) Time of STFT and inverse STFT for 2.24 s of speech, numpy on this machine.

SI-SDR in dB; STOI with pystoi (MIT). Run: uv run --with numpy --with scipy --with pystoi python scripts/synth14.py OUT.json
"""
import json
import pathlib
import sys
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import istft, stft
from pystoi import stoi

FS = 16000
CLIPS = sorted((pathlib.Path(__file__).resolve().parents[3] / "audio.cpp/assets/asr_validation/librispeech").glob("*.wav"))
NFFT, HOP = 256, 160  # 129 bins, 10 ms hop: 224 frames = 2.24 s
DB_LO = -80.0


def si_sdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    a = np.dot(est, ref) / np.dot(ref, ref)
    t = a * ref
    return 10 * np.log10(np.dot(t, t) / np.dot(est - t, est - t))


# ---- G.711 mu-law (the standard segment encoder), and the mirrored byte of #36 ----
def ulaw_encode(x16):  # as CPython's audioop.lin2ulaw: 14-bit input, bias 0x21, segment ends 0x3F..0x1FFF
    v = x16.astype(np.int32) >> 2
    mask = np.where(v < 0, 0x7F, 0xFF)
    v = np.minimum(np.abs(v), 8159) + 0x21
    seg = np.searchsorted(np.array([0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF]), v)
    u = np.where(seg >= 8, 0x7F, (np.minimum(seg, 7) << 4) | ((v >> (np.minimum(seg, 7) + 1)) & 0x0F))
    return (u ^ mask).astype(np.uint8)


def ulaw_decode(u):
    u = (~u.astype(np.int32)) & 0xFF
    t = (((u & 0x0F) << 3) + 0x84) << ((u & 0x70) >> 4)
    return np.where(u & 0x80, 0x84 - t, t - 0x84).astype(np.int32)


def mirror(u):  # monotonic byte: 0 -> -32124, 127/128 -> 0, 255 -> +32124
    u = u.astype(np.int32)
    return np.where(u < 128, u, 383 - u).astype(np.uint8)


def unmirror(b):
    b = b.astype(np.int32)
    return np.where(b < 128, b, 383 - b).astype(np.uint8)


def pink(n, rng):
    f = np.fft.rfftfreq(n); f[0] = f[1]
    s = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) / np.sqrt(f)
    x = np.fft.irfft(s, n)
    return x / x.std()


def mix(clean, noise, snr_db):
    noise = noise / noise.std() * clean.std() / 10 ** (snr_db / 20)
    return clean + noise, noise


def q8_db(mag, ref):
    db = 20 * np.log10(np.maximum(mag / ref, 1e-12))
    return np.clip(np.round((db - DB_LO) / -DB_LO * 255), 0, 255).astype(np.uint8)


def dq8_db(q, ref):
    return ref * 10 ** ((q.astype(np.float64) / 255 * -DB_LO + DB_LO) / 20)


def spec(x):
    return stft(x, FS, nperseg=NFFT, noverlap=NFFT - HOP)[2]


def ispec(X, n):
    y = istft(X, FS, nperseg=NFFT, noverlap=NFFT - HOP)[1]
    return y[:n] if y.size >= n else np.pad(y, (0, n - y.size))


def layer(a, b, w0, w1, o):  # the B_Bi op at log2_weight_denom 4, L0 and L1 offsets equal
    return np.clip(((a * w0 + b * w1 + 16) >> 5) + o, 0, 255)


def depth(img):
    out = {}
    a = img.astype(np.int32)
    ident = a.copy()
    res_i, res_f, res_c = a.copy(), a.astype(np.float64), a.copy()
    for k in range(1, 33):
        ident = layer(ident, ident, 32, 0, 0)
        sh_i = np.concatenate([res_i[:, :1], res_i[:, :-1]], axis=1)
        sh_f = np.concatenate([res_f[:, :1], res_f[:, :-1]], axis=1)
        res_i = layer(res_i, sh_i, 16, 16, 0)
        sh_c = np.concatenate([res_c[:, :1], res_c[:, :-1]], axis=1)
        res_c = layer(res_c, sh_c, 16, 16, -1 if k % 4 == 0 else 0)
        res_f = np.clip((res_f + sh_f) / 2, 0, 255)
        if k in (8, 16, 32):
            d = res_i - res_f
            out[k] = {"identity_max_abs_err": int(np.abs(ident - a).max()),
                      "residual_rms_err_lsb": float(np.sqrt((d ** 2).mean())), "residual_mean_err_lsb": float(d.mean()),
                      "residual_o_minus1_every_4th_rms_err_lsb": float(np.sqrt(((res_c - res_f) ** 2).mean())),
                      "residual_o_minus1_every_4th_mean_err_lsb": float((res_c - res_f).mean())}
    return out


def main():
    rng = np.random.default_rng(20261224)
    res = {"clips": [], "conditions": [], "depth": {}, "neighbour_out_of_range": {}, "timing_ms": {}}
    ulaw_check = None
    try:
        import audioop  # noqa: PLC0415  (Python <= 3.12)
        ref = np.frombuffer(audioop.lin2ulaw(np.arange(-32768, 32768, dtype=np.int16).tobytes(), 2), np.uint8)
        dec = np.frombuffer(audioop.ulaw2lin(bytes(range(256)), 2), np.int16)
        ulaw_check = {"encode_mismatch": int((ulaw_encode(np.arange(-32768, 32768)) != ref).sum()),
                      "decode_mismatch": int((ulaw_decode(np.arange(256)) != dec).sum())}
    except ImportError:
        ulaw_check = "audioop not available"
    res["ulaw_vs_audioop"] = ulaw_check
    b = np.arange(256)
    res["mirror_monotonic"] = bool(np.all(np.diff(ulaw_decode(unmirror(b))) >= 0))

    rows = []
    for path in CLIPS:
        sr, x = wavfile.read(path)
        assert sr == FS and x.ndim == 1
        clean = x.astype(np.float64) / 32768
        res["clips"].append({"file": path.name, "seconds": round(len(x) / FS, 3)})
        for kind in ("white", "pink"):
            base = rng.standard_normal(len(clean)) if kind == "white" else pink(len(clean), rng)
            for snr in (0, 5):
                noisy, noise = mix(clean, base, snr)
                r = {"file": path.name, "noise": kind, "snr_db": snr}
                r["noisy"] = {"si_sdr": si_sdr(clean, noisy), "stoi": stoi(clean, noisy, FS)}
                # (b) mirrored mu-law round trip, clean and noisy
                pk = np.max(np.abs(noisy))
                for name, sig in (("clean", clean), ("noisy", noisy)):
                    x16 = np.clip(np.round(sig / pk * 32000), -32768, 32767)
                    rt = ulaw_decode(unmirror(mirror(ulaw_encode(x16)))) / 32000 * pk
                    r[f"b_ulaw_rt_{name}"] = {"si_sdr": si_sdr(sig, rt)}
                # (a) uint8 log-magnitude, clean phase and noisy phase; oracle IRM in uint8
                S, N, Y = spec(clean), spec(noise), spec(noisy)
                refm = np.abs(Y).max()
                magq = dq8_db(q8_db(np.abs(S), refm), refm)
                for ph_name, ph in (("clean_phase", np.angle(S)), ("noisy_phase", np.angle(Y))):
                    est = ispec(magq * np.exp(1j * ph), len(clean))
                    r[f"a_logmag8_{ph_name}"] = {"si_sdr": si_sdr(clean, est), "stoi": stoi(clean, est, FS)}
                irm = np.sqrt(np.abs(S) ** 2 / (np.abs(S) ** 2 + np.abs(N) ** 2 + 1e-20))
                for nm, m in (("float", irm), ("uint8", np.round(irm * 255) / 255)):
                    est = ispec(m * Y, len(clean))
                    r[f"a_oracle_irm_{nm}"] = {"si_sdr": si_sdr(clean, est), "stoi": stoi(clean, est, FS)}
                rows.append(r)
    res["conditions"] = rows

    # (2) neighbour differences out of the exact range, on noisy pink 5 dB of every clip, both candidates
    cnt = {"b_time": [0, 0], "a_time": [0, 0], "a_freq": [0, 0]}
    depth_imgs = []
    for path in CLIPS:
        sr, x = wavfile.read(path)
        clean = x.astype(np.float64) / 32768
        noisy, _ = mix(clean, pink(len(clean), rng), 5)
        pk = np.max(np.abs(noisy))
        bm = mirror(ulaw_encode(np.clip(np.round(noisy / pk * 32000), -32768, 32767))).astype(np.int32)
        d = np.diff(bm); cnt["b_time"][0] += int(((d < -127) | (d > 128)).sum()); cnt["b_time"][1] += d.size
        Y = spec(noisy); q = q8_db(np.abs(Y), np.abs(Y).max()).astype(np.int32)
        d = np.diff(q, axis=1); cnt["a_time"][0] += int(((d < -127) | (d > 128)).sum()); cnt["a_time"][1] += d.size
        d = np.diff(q, axis=0); cnt["a_freq"][0] += int(((d < -127) | (d > 128)).sum()); cnt["a_freq"][1] += d.size
        depth_imgs.append(q)
    res["neighbour_out_of_range"] = {k: {"count": v[0], "of": v[1], "share": v[0] / v[1]} for k, v in cnt.items()}

    # (1) depth on the uint8 log-magnitude images
    res["depth"] = depth(np.concatenate(depth_imgs, axis=1))

    # (4) STFT and inverse STFT for 2.24 s (224 hops)
    seg = np.asarray(rng.standard_normal(224 * HOP))
    for name, fn in (("stft", lambda: spec(seg)), ("istft", lambda X=spec(seg): ispec(X, seg.size))):
        fn(); ts = []
        for _ in range(20):
            t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
        res["timing_ms"][name + "_2.24s"] = float(np.median(ts))

    # summary per condition kind, mean over clips
    keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    summ = {}
    for noise in ("white", "pink"):
        for snr in (0, 5):
            sel = [r for r in rows if r["noise"] == noise and r["snr_db"] == snr]
            summ[f"{noise}_{snr}dB"] = {k: {m: round(float(np.mean([r[k][m] for r in sel])), 3) for m in sel[0][k]} for k in keys}
    res["summary_mean_over_clips"] = summ
    pathlib.Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
    print(json.dumps({"ulaw_vs_audioop": ulaw_check, "mirror_monotonic": res["mirror_monotonic"], "summary": summ,
                      "neighbour_out_of_range": res["neighbour_out_of_range"], "depth": res["depth"], "timing_ms": res["timing_ms"]}, indent=1))


if __name__ == "__main__":
    main()
