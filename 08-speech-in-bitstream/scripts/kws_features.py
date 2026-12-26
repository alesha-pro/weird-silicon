"""Stage 3 keyword spotting: the log-mel input of PREREG-kws section 2.1. Every constant is fixed here.

Usage:
  python scripts/kws_features.py --root DATASET_DIR --manifest results/kws/manifest.json \
      --part {train,val,test,test_full} --out DIR [--hashes PATH] [--open-test]

Writes DIR/<part>_x.npy (N, 40, 98) uint8 (axis 1 = mel band, row 0 lowest; axis 2 = frame), <part>_y.npy (int64),
<part>_spk.npy (speaker ids, "" for silence) and <part>_meta.json. The test and test_full parts need --open-test.
"""
import argparse
import hashlib
import io
import json
import pathlib
import sys
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import conf  # noqa: E402  (every constant below comes from settings.json)

_F, _D = conf.S["features"], conf.S["data"]
RATE, CLIP = _D["rate"], _D["clip"]
FRAME, HOP, NFFT = _F["frame"], _F["hop"], _F["nfft"]
NBINS = NFFT // 2 + 1
NMEL = _F["n_mel"]
FMIN, FMAX = _F["fmin"], _F["fmax"]
INT16_SCALE = _F["int16_scale"]
REF_POWER, EPS = _F["ref_power"], _F["eps"]
DB_MIN, DB_MAX = _F["db_min"], _F["db_max"]
NFRAMES = 1 + (CLIP - FRAME) // HOP
assert NFRAMES == _F["n_frames"], "settings.json: n_frames disagrees with clip, frame and hop"

WINDOW = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME) / FRAME)  # periodic Hann
WINDOW_SUM = float(WINDOW.sum())
POWER_SCALE = 1.0 / WINDOW_SUM ** 2


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


MEL_EDGES_HZ = mel_to_hz(np.linspace(hz_to_mel(FMIN), hz_to_mel(FMAX), NMEL + 2))
BIN_HZ = np.arange(NBINS) * RATE / NFFT


def mel_filterbank():
    """(40, 257): triangles with straight sides in Hz between the mel-spaced edges, peak 1.0, no area norm."""
    lo, mid, hi = MEL_EDGES_HZ[:-2, None], MEL_EDGES_HZ[1:-1, None], MEL_EDGES_HZ[2:, None]
    up = (BIN_HZ[None, :] - lo) / (mid - lo)
    down = (hi - BIN_HZ[None, :]) / (hi - mid)
    return np.maximum(0.0, np.minimum(up, down))


MEL_FB = mel_filterbank()

CONSTANTS = {
    "rate_hz": RATE,
    "clip_samples": CLIP,
    "sample_scale": "int16 / 32768.0 (float64)",
    "frame_length": FRAME,
    "hop": HOP,
    "centring": "none, full windows only",
    "n_frames": NFRAMES,
    "window": "periodic Hann 0.5 - 0.5*cos(2*pi*n/400)",
    "window_sum": WINDOW_SUM,
    "n_fft": NFFT,
    "n_bins": NBINS,
    "power_scale": "|X_k|^2 / window_sum^2",
    "power_scale_value": POWER_SCALE,
    "n_mel": NMEL,
    "mel_scale": "HTK: 2595*log10(1 + f/700)",
    "fmin_hz": FMIN,
    "fmax_hz": FMAX,
    "mel_edges_hz": [round(float(v), 4) for v in MEL_EDGES_HZ],
    "mel_normalisation": "none: triangle peak 1.0, sides linear in Hz, evaluated at bin frequencies",
    "ref_power": REF_POWER,
    "eps": EPS,
    "db_formula": "10*log10(max(mel_power, eps) / ref_power)",
    "db_range": [DB_MIN, DB_MAX],
    "quantisation": "uint8 = rint((dB + 80) * 255 / 80)",
    "layout": "(mel band, frame); row 0 = lowest band",
}


def describe():
    print("log-mel constants:")
    for k, v in CONSTANTS.items():
        print(f"  {k}: {v}")
    cover = (MEL_FB > 0).sum(axis=1)
    print(f"  bins per filter (nonzero weight): {cover.tolist()}")
    print(f"  largest weight per filter over bins: {[round(float(v), 3) for v in MEL_FB.max(axis=1)]}")


def parse_wav(data: bytes, name="wav") -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as w:
        fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype())
        if fmt != (RATE, 1, 2, "NONE"):
            raise ValueError(f"{name}: need 16 kHz mono 16-bit PCM, got (rate, channels, width, comp) = {fmt}")
        n = w.getnframes()
        raw = w.readframes(n)
    if len(raw) != 2 * n:
        raise ValueError(f"{name}: truncated, header says {n} samples, got {len(raw) / 2}")
    return np.frombuffer(raw, dtype="<i2").astype(np.int16)


def load_wav(path) -> np.ndarray:
    return parse_wav(pathlib.Path(path).read_bytes(), str(path))


def fix_length(x: np.ndarray) -> np.ndarray:
    out = np.zeros(CLIP, dtype=x.dtype)
    n = min(len(x), CLIP)
    out[:n] = x[:n]
    return out


def mel_power_batch(X: np.ndarray) -> np.ndarray:
    """(N, 16000) int16 -> (N, 40, 98) float64 mel power."""
    X = np.asarray(X)
    if X.dtype != np.int16 or X.ndim != 2 or X.shape[1] != CLIP:
        raise ValueError(f"need (N, {CLIP}) int16, got {X.shape} {X.dtype}")
    x = X.astype(np.float64) / INT16_SCALE
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME, axis=1)[:, ::HOP]
    assert frames.shape[1] == NFRAMES
    spec = np.fft.rfft(frames * WINDOW, n=NFFT, axis=2)
    power = (spec.real ** 2 + spec.imag ** 2) * POWER_SCALE
    return np.matmul(power, MEL_FB.T).transpose(0, 2, 1)


def quantise(mel_power: np.ndarray) -> np.ndarray:
    db = 10.0 * np.log10(np.maximum(mel_power, EPS) / REF_POWER)
    db = np.clip(db, DB_MIN, DB_MAX)
    return np.rint((db - DB_MIN) * 255.0 / (DB_MAX - DB_MIN)).astype(np.uint8)


def features_batch(X: np.ndarray, chunk: int = 256) -> np.ndarray:
    """(N, 16000) int16 -> (N, 40, 98) uint8."""
    out = np.empty((len(X), NMEL, NFRAMES), dtype=np.uint8)
    for a in range(0, len(X), chunk):
        out[a:a + chunk] = quantise(mel_power_batch(X[a:a + chunk]))
    return out


def features(x_int16: np.ndarray) -> np.ndarray:
    return features_batch(fix_length(x_int16)[None])[0]


def _read_checked(root: pathlib.Path, rel: str, want_sha) -> np.ndarray:
    data = (root / rel).read_bytes()
    if want_sha is not None and hashlib.sha256(data).hexdigest() != want_sha:
        raise SystemExit(f"sha256 mismatch with the manifest: {rel}")
    return parse_wav(data, rel)


def part_items(root: pathlib.Path, man: dict, part: str, hashes_path=None):
    """List of (kind, relative path, sha256 or None, start or None, class index, speaker)."""
    if part == "train":
        import kws_manifest as M
        for name, want in man["list_files_sha256"].items():
            if M.sha_file(root / name) != want:
                raise SystemExit(f"{name} differs from the one the manifest was built from")
        hashes = {}
        if hashes_path:
            data = pathlib.Path(hashes_path).read_bytes()
            if hashlib.sha256(data).hexdigest() != man["hash_list"]["sha256"]:
                raise SystemExit("--hashes is not the hash list of this manifest")
            hashes = {line[66:]: line[:64] for line in data.decode("utf-8").splitlines()}
        clips = M.scan_words(root)
        val, test = M.read_list(root / M.VAL_LIST), M.read_list(root / M.TEST_LIST)
        train = [p for p in clips if p not in val and p not in test]
        counts = [0] * len(M.CLASSES)
        items = []
        for p in train:
            c = M.class_of(p)
            counts[c] += 1
            items.append(("word", p, hashes[p] if hashes_path else None, None, c, M.speaker_of(p)))
        counts[M.SILENCE] = len(man["parts"]["train"]["silence"])
        if dict(zip(M.CLASSES, counts)) != man["parts"]["train"]["counts_per_class"]:
            raise SystemExit("training clip counts differ from the manifest")
        silence = man["parts"]["train"]["silence"]
    else:
        items = [("word", e["path"], e["sha256"], None, e["class"], e["speaker"]) for e in man["parts"][part]["entries"]]
        silence = man["parts"][part].get("silence", [])  # test_full has none
    items += [("silence", e["path"], e["sha256"], e["start"], e["class"], e["speaker"]) for e in silence]
    return items


def build_part(root, man, part, out, hashes_path=None, open_test=False, manifest_sha=None, chunk=1024):
    if part in ("test", "test_full") and not open_test:
        raise SystemExit(f"refusing the {part} part: the test list is read once, in the final step (PREREG-kws section 4). "
                         "Pass --open-test only then.")
    if part == "train" and not hashes_path:
        raise SystemExit("refused: the training part needs --hashes (the hash list of kws_manifest.py), so every "
                         "word clip is checked against it; nothing was read")
    root, out = pathlib.Path(root), pathlib.Path(out)
    items = part_items(root, man, part, hashes_path)
    noise = {}
    for kind, rel, sha, *_ in items:
        if kind == "silence" and rel not in noise:
            noise[rel] = _read_checked(root, rel, sha)

    def clip(item):
        kind, rel, sha, start = item[:4]
        if kind == "word":
            return fix_length(_read_checked(root, rel, sha))
        x = noise[rel][start:start + CLIP]
        if start < 0 or len(x) != CLIP:
            raise SystemExit(f"silence excerpt outside its file: {rel} @ {start}")
        return x

    x = np.empty((len(items), NMEL, NFRAMES), dtype=np.uint8)
    with ThreadPoolExecutor(16) as pool:
        for a in range(0, len(items), chunk):
            x[a:a + chunk] = features_batch(np.stack(list(pool.map(clip, items[a:a + chunk]))))
    y = np.array([it[4] for it in items], dtype=np.int64)
    spk = np.array([it[5] for it in items], dtype=np.str_)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{part}_x.npy", x)
    np.save(out / f"{part}_y.npy", y)
    np.save(out / f"{part}_spk.npy", spk)
    meta = {"part": part, "count": len(items), "x_shape": list(x.shape),
            "x_sha256": hashlib.sha256(x.tobytes()).hexdigest(), "manifest_sha256": manifest_sha,
            "constants": CONSTANTS}
    (out / f"{part}_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def main():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="extracted speech_commands directory")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--part", required=True, choices=["train", "val", "test", "test_full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--hashes", help="hash list written by kws_manifest.py; verifies the training word clips "
                                     "(required for --part train)")
    ap.add_argument("--open-test", action="store_true")
    a = ap.parse_args()
    raw = pathlib.Path(a.manifest).read_bytes()
    describe()
    meta = build_part(a.root, json.loads(raw), a.part, a.out, a.hashes, a.open_test,
                      hashlib.sha256(raw).hexdigest())
    print(f"{a.part}: {meta['count']} clips, {NFRAMES} frames, x sha256 {meta['x_sha256']}")


if __name__ == "__main__":
    main()
