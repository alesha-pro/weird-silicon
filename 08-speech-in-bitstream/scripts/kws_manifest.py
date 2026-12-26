"""Stage 3 keyword spotting: splits, balanced subsets and hashes (PREREG-kws section 4).

Reads file names, WAV headers of the noise files and file bytes for sha256; never decodes audio.

Usage: python scripts/kws_manifest.py --root DATASET_DIR --out results/kws/manifest.json --hashes-out PATH
(PATH lies outside the repository, in the data build directory.)

Seed rule: np.random.default_rng([20261224, part_code]), part_code 0 = train, 1 = val, 2 = test; one generator per
part; the classes are drawn in class order, then silence.
"""
import argparse
import hashlib
import json
import pathlib
import sys
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import conf  # noqa: E402  (every constant below comes from settings.json)

_D = conf.S["data"]
SEED = _D["seed"]
PART_CODE = _D["part_code"]
SEED_RULE = (f"np.random.default_rng([{SEED}, part_code]); " + ", ".join(f"{k}={v}" for k, v in PART_CODE.items())
             + "; classes in order, then silence")
TARGETS = _D["targets"]
CLASSES = conf.CLASSES
UNKNOWN, SILENCE = conf.UNKNOWN, conf.SILENCE
NOISE_DIR = _D["noise_dir"]
N_NOISE = _D["n_noise"]
VAL_LIST, TEST_LIST = _D["val_list"], _D["test_list"]
RATE = _D["rate"]
CLIP = _D["clip"]
TRAIN_SILENCE = _D["train_silence"]
TARBALL_SHA256 = _D["tarball_sha256"]
REPO = pathlib.Path(__file__).resolve().parents[1]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def speaker_of(rel: str) -> str:
    name = rel.rsplit("/", 1)[-1]
    if "_nohash_" not in name:
        raise ValueError(f"no _nohash_ in {rel}")
    return name.split("_nohash_")[0]


def class_of(rel: str) -> int:
    word = rel.split("/", 1)[0]
    return TARGETS.index(word) if word in TARGETS else UNKNOWN


def scan_words(root: pathlib.Path):
    """Sorted relative paths of every WAV in every word folder."""
    return sorted(f"{d.name}/{f.name}" for d in root.iterdir() if d.is_dir() and d.name != NOISE_DIR
                  for f in d.iterdir() if f.suffix == ".wav")


def read_list(path: pathlib.Path):
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def noise_files(root: pathlib.Path):
    files = sorted(f.name for f in (root / NOISE_DIR).iterdir() if f.suffix == ".wav")
    if len(files) != N_NOISE:
        raise SystemExit(f"expected {N_NOISE} noise WAVs, found {len(files)}")
    return [f"{NOISE_DIR}/{f}" for f in files]


def wav_length(path: pathlib.Path) -> int:
    with wave.open(str(path), "rb") as w:
        fmt = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        if fmt != (RATE, 1, 2):
            raise SystemExit(f"{path.name}: need 16 kHz mono 16-bit, got {fmt}")
        return w.getnframes()


def segments(n: int):
    a, b = n * 8 // 10, n * 9 // 10  # floor(0.8 N), floor(0.9 N) in exact integers
    return {"train": [0, a], "val": [a, b], "test": [b, n]}


def silence_excerpts(rng, noise, segs, part, count, hashes):
    out = []
    for i in range(count):
        rel = noise[i % len(noise)]
        lo, hi = segs[rel][part]
        if hi - lo < CLIP:
            raise SystemExit(f"{rel}: {part} segment of {hi - lo} samples is shorter than one excerpt")
        start = int(rng.integers(lo, hi - CLIP, endpoint=True))
        out.append({"path": rel, "sha256": hashes[rel], "start": start, "class": SILENCE, "speaker": ""})
    return out


def balanced(rng, part_paths, hashes):
    """n = smallest target-word count of the list; n clips per class for the 11 speech classes."""
    by_class = [sorted(p for p in part_paths if class_of(p) == c) for c in range(UNKNOWN + 1)]
    n = min(len(by_class[c]) for c in range(UNKNOWN))
    if n == 0 or len(by_class[UNKNOWN]) < n:
        raise SystemExit(f"cannot balance: per-class counts {[len(v) for v in by_class]}")
    entries = []
    for c, cands in enumerate(by_class):
        idx = rng.choice(len(cands), size=n, replace=False)
        entries += [{"path": p, "sha256": hashes[p], "class": c, "speaker": speaker_of(p)}
                    for p in sorted(cands[i] for i in idx)]
    return n, entries, {CLASSES[c]: len(v) for c, v in enumerate(by_class)}


def build(root, hashes_out, train_silence=TRAIN_SILENCE, log=print):
    root, hashes_out = pathlib.Path(root), pathlib.Path(hashes_out)
    if hashes_out.resolve().is_relative_to(REPO):
        raise SystemExit("--hashes-out must lie outside the repository")
    words = sorted({d.name for d in root.iterdir() if d.is_dir() and d.name != NOISE_DIR})
    missing = [w for w in TARGETS if w not in words]
    if missing:
        raise SystemExit(f"target word folders missing: {missing}")
    clips = scan_words(root)
    noise = noise_files(root)
    val, test = read_list(root / VAL_LIST), read_list(root / TEST_LIST)
    present = set(clips)
    if val & test or (val | test) - present:
        raise SystemExit(f"lists overlap in {len(val & test)} paths, name {len((val | test) - present)} missing files")
    paths = {"train": [p for p in clips if p not in val and p not in test], "val": sorted(val), "test": sorted(test)}

    spk = {k: {speaker_of(p) for p in v} for k, v in paths.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if spk[a] & spk[b]:
            raise SystemExit(f"speakers shared by {a} and {b}: {len(spk[a] & spk[b])}")
    log(f"word folders: {len(words)}; clips: " + ", ".join(f"{k} {len(v)}" for k, v in paths.items()))
    log("speakers (disjoint): " + ", ".join(f"{k} {len(v)}" for k, v in spk.items()))

    every = sorted(clips + noise)
    with ThreadPoolExecutor(16) as pool:
        hashes = dict(zip(every, pool.map(lambda p: sha_file(root / p), every)))
    listing = "".join(f"{hashes[p]}  {p}\n" for p in every).encode("utf-8")
    hashes_out.parent.mkdir(parents=True, exist_ok=True)
    hashes_out.write_bytes(listing)

    noise_len = {p: wav_length(root / p) for p in noise}
    segs = {p: segments(n) for p, n in noise_len.items()}

    man = {"dataset_tarball_sha256": TARBALL_SHA256, "seed": SEED, "seed_rule": SEED_RULE, "classes": CLASSES,
           "word_folders": len(words),
           "hash_list": {"sha256": hashlib.sha256(listing).hexdigest(), "lines": len(every)},
           "list_files_sha256": {n: sha_file(root / n) for n in (VAL_LIST, TEST_LIST)},
           "clips": {k: len(v) for k, v in paths.items()},
           "speakers": {k: len(v) for k, v in spk.items()},
           "noise": {p: {"samples": noise_len[p], "sha256": hashes[p], **segs[p]} for p in noise},
           "parts": {}}

    rng = np.random.default_rng([SEED, PART_CODE["train"]])
    counts = [0] * len(CLASSES)
    for p in paths["train"]:
        counts[class_of(p)] += 1
    silence = silence_excerpts(rng, noise, segs, "train", train_silence, hashes)
    counts[SILENCE] = len(silence)
    man["parts"]["train"] = {"counts_per_class": dict(zip(CLASSES, counts)), "silence": silence}

    for part in ("val", "test"):
        rng = np.random.default_rng([SEED, PART_CODE[part]])
        n, entries, pool_sizes = balanced(rng, paths[part], hashes)
        silence = silence_excerpts(rng, noise, segs, part, n, hashes)
        speakers = len({e["speaker"] for e in entries})
        man["parts"][part] = {"n_per_class": n, "candidates_per_class": pool_sizes,
                              "speakers_in_speech_classes": speakers, "entries": entries, "silence": silence}
        log(f"balanced {part}: n = {n} per class, {len(entries) + len(silence)} items, "
            f"{speakers} speakers over the 11 speech classes; candidates {pool_sizes}")
    # every clip of the testing list, unsampled, 11 classes (no silence): the unbalanced accuracy of section 4
    man["parts"]["test_full"] = {"entries": [{"path": p, "sha256": hashes[p], "class": class_of(p),
                                             "speaker": speaker_of(p)} for p in paths["test"]]}
    log(f"test_full: {len(paths['test'])} clips of {TEST_LIST}, unsampled, no silence")
    return man


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hashes-out", required=True)
    a = ap.parse_args()
    man = build(a.root, a.hashes_out)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(man, indent=1) + "\n").encode("utf-8"))
    print(f"wrote {out} (sha256 {sha_file(out)}); hash list: {man['hash_list']}")


if __name__ == "__main__":
    main()
