"""Decode the audio of one manifest part to a 16 kHz mono int16 cache (one array plus offsets), with FFmpeg.

Usage: python scripts/cache_audio.py MANIFEST.json DATA_ROOT PART ROLE OUT.npz
PART is train or val; this script refuses the test part (PREREG: the test is read once, in step 2.7).
"""
import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16)


def main():
    man_path, root, part, role, out = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
    if part not in ("train", "val"):
        sys.exit("refused: only train and val are cached before step 2.7")
    man = json.loads(pathlib.Path(man_path).read_text())
    names = sorted(k for k, v in man["files"].items() if v["part"] == part and v["role"] == role)
    with ThreadPoolExecutor(16) as ex:
        arrays = list(ex.map(lambda n: decode(root / n), names))
    offsets = np.cumsum([0] + [len(a) for a in arrays])
    np.savez(out, audio=np.concatenate(arrays), offsets=offsets, names=np.array(names))
    print(f"{part} {role}: {len(names)} files, {offsets[-1] / 16000 / 3600:.2f} h -> {out}")


if __name__ == "__main__":
    main()
