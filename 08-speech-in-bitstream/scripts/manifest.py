"""Stage 2 data manifest (PREREG section 3). Reads file names and bytes for hashing; never decodes audio.

Usage: python scripts/manifest.py DATA_ROOT OUT.json
DATA_ROOT holds LibriSpeech/{dev-clean,test-clean} and musan/noise (the latter may be absent on a first run;
the manifest then says so and has to be rebuilt before any training).

Rules, all with seed 20261224:
- dev-clean speakers (40), sorted by id, shuffled; first 30 = train, last 10 = validation. All their utterances.
- test-clean speakers (40): per speaker 10 utterances drawn from its sorted utterance ids.
- MUSAN noise files, sorted by path, shuffled; first 70 % train, next 15 % validation, last 15 % test.
- Validation and test mixtures: per utterance and per SNR in (0, 5, 10) dB one noise file of its part and one
  offset fraction u in [0, 1); at mixing time the excerpt starts at floor(u * (noise_len - utt_len)) samples
  (noise looped if shorter). Training mixtures are drawn during training from the train part.
"""
import hashlib
import json
import pathlib
import sys

import numpy as np

SEED = 20261224
SNRS = (0, 5, 10)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utterances(split_dir: pathlib.Path):
    by_spk = {}
    for f in sorted(split_dir.rglob("*.flac")):
        spk = f.relative_to(split_dir).parts[0]
        by_spk.setdefault(spk, []).append(f)
    return by_spk


def main():
    root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    rng = np.random.default_rng(SEED)
    man = {"seed": SEED, "snrs_db": list(SNRS), "root": "DATA_ROOT", "parts": {}, "files": {}}

    dev = utterances(root / "LibriSpeech/dev-clean")
    spk = sorted(dev, key=int)
    order = [spk[i] for i in rng.permutation(len(spk))]
    man["parts"]["train_speakers"], man["parts"]["val_speakers"] = sorted(order[:30], key=int), sorted(order[30:], key=int)

    test = utterances(root / "LibriSpeech/test-clean")
    tsel = {}
    for s in sorted(test, key=int):
        files = test[s]
        idx = sorted(rng.choice(len(files), size=min(10, len(files)), replace=False))
        tsel[s] = [files[i] for i in idx]
    man["parts"]["test_speakers"] = sorted(tsel, key=int)

    noise_dir = root / "musan/noise"
    noise = sorted(noise_dir.rglob("*.wav")) if noise_dir.exists() else []
    nparts = {"train": [], "val": [], "test": []}
    if noise:
        perm = [noise[i] for i in rng.permutation(len(noise))]
        a, b = int(round(0.70 * len(perm))), int(round(0.85 * len(perm)))
        nparts = {"train": sorted(perm[:a]), "val": sorted(perm[a:b]), "test": sorted(perm[b:])}
    man["noise_present"] = bool(noise)

    def rel(p):
        return p.relative_to(root).as_posix()

    def add(p, part, role):
        man["files"][rel(p)] = {"sha256": sha(p), "part": part, "role": role}

    for s in man["parts"]["train_speakers"]:
        for f in dev[s]:
            add(f, "train", "speech")
    for s in man["parts"]["val_speakers"]:
        for f in dev[s]:
            add(f, "val", "speech")
    for s in man["parts"]["test_speakers"]:
        for f in tsel[s]:
            add(f, "test", "speech")
    for part, files in nparts.items():
        for f in files:
            add(f, part, "noise")

    mixtures = {"val": [], "test": []}
    if noise:
        for part, spks, src in (("val", man["parts"]["val_speakers"], dev), ("test", man["parts"]["test_speakers"], tsel)):
            for s in spks:
                for f in src[s]:
                    for snr in SNRS:
                        n = nparts[part][int(rng.integers(len(nparts[part])))]
                        mixtures[part].append({"speech": rel(f), "noise": rel(n), "snr_db": snr, "u": float(rng.random())})
    man["mixtures"] = mixtures
    counts = {}
    for part in ("train", "val", "test"):
        for role in ("speech", "noise"):
            counts[f"{part}_{role}"] = sum(1 for v in man["files"].values() if v["part"] == part and v["role"] == role)
    counts.update({f"{k}_mixtures": len(v) for k, v in mixtures.items()})
    man["counts"] = counts
    out.write_text(json.dumps(man, indent=1))
    print(json.dumps({"counts": counts, "noise_present": man["noise_present"], "val_speakers": man["parts"]["val_speakers"]}))


if __name__ == "__main__":
    main()
