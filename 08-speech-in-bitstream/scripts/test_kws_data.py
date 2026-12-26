"""Tests of the stage 3 data scripts on synthetic data only (CPU). Run: python scripts/test_kws_data.py"""
import json
import os
import pathlib
import sys
import tempfile
import traceback
import wave

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import kws_features as F  # noqa: E402
import conf  # noqa: E402
I16 = np.iinfo(np.int16)
import kws_judge_b as J  # noqa: E402
import kws_manifest as M  # noqa: E402
import kws_arrays as KA  # noqa: E402


def raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    return False


def write_wav(path, x, rate=F.RATE, ch=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(x, dtype="<i2").tobytes())


def sine(freq, amp):
    t = np.arange(F.CLIP) / F.RATE
    return np.clip(np.rint(amp * F.INT16_SCALE * np.sin(2 * np.pi * freq * t)), I16.min, I16.max).astype(np.int16)


def test_fix_length():
    short = np.arange(1, 101, dtype=np.int16)
    y = F.fix_length(short)
    assert len(y) == F.CLIP and np.array_equal(y[:len(short)], short) and not y[len(short):].any()
    long = (np.arange(20000) % 30000).astype(np.int16)
    assert np.array_equal(F.fix_length(long), long[:F.CLIP])


def test_load_wav():
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        x = np.array([0, 1, -1, I16.max, I16.min], dtype=np.int16)
        write_wav(d / "ok.wav", x)
        assert np.array_equal(F.load_wav(d / "ok.wav"), x)
        write_wav(d / "rate.wav", x, rate=F.RATE // 2)
        write_wav(d / "stereo.wav", np.zeros(8), ch=2)
        assert raises(ValueError, lambda: F.load_wav(d / "rate.wav"))
        assert raises(ValueError, lambda: F.load_wav(d / "stereo.wav"))


def test_frames_and_window():
    assert F.NFRAMES == 1 + (F.CLIP - F.FRAME) // F.HOP
    assert F.features(np.zeros(10, dtype=np.int16)).shape == (F.NMEL, F.NFRAMES)
    print(f"    frames {F.NFRAMES}, window sum {F.WINDOW_SUM}")
    assert abs(F.WINDOW_SUM - F.FRAME / 2) < 1e-7          # a periodic Hann sums to N/2


def test_power_scale():
    k = 64
    frame = np.sin(2 * np.pi * k * np.arange(F.FRAME) / F.NFFT) * F.WINDOW
    p = np.abs(np.fft.rfft(frame, F.NFFT)) ** 2 * F.POWER_SCALE
    assert abs(p[k] - F.REF_POWER) < 2e-3, p[k]


def test_tones_and_zero():
    assert not F.features(np.zeros(F.CLIP, dtype=np.int16)).any()
    full_db, low_vals = [], []
    for band in range(F.NMEL):
        k = int(np.argmin(np.abs(F.BIN_HZ - F.MEL_EDGES_HZ[band + 1])))
        hi = sine(F.BIN_HZ[k], 1.0)[None]
        mid, lo = sine(F.BIN_HZ[k], 0.1)[None], sine(F.BIN_HZ[k], 0.01)[None]
        db = [10 * np.log10(F.mel_power_batch(s)[0, band].mean() / F.REF_POWER) for s in (hi, mid, lo)]
        full_db.append(db[0])
        assert F.features_batch(hi)[0, band].min() >= 254, (band, db[0])
        assert abs((db[0] - db[2]) - 40) < 0.2 and abs((db[1] - db[2]) - 20) < 0.2, (band, db)   # 1 : 0.1 : 0.01 in amplitude
        val = F.features_batch(lo)[0, band]
        assert abs(float(val.mean()) - (db[2] + 80) * 255 / 80) <= 1.0
        low_vals.append(int(np.rint(val.mean())))
    print(f"    full-scale tone, unclipped dB per band: min {min(full_db):.2f}, max {max(full_db):.2f}")
    print(f"    amplitude 0.01 tone, uint8 per band: min {min(low_vals)}, max {max(low_vals)}")
    assert min(full_db) > -0.3 and max(full_db) < 3.0
    assert 124 <= min(low_vals) and max(low_vals) <= 137


def test_mel_filters():
    fb = F.MEL_FB
    assert fb.shape == (F.NMEL, F.NBINS) and (fb >= 0).all() and fb.max() <= 1.0
    cover = (fb > 0).sum(axis=1)
    assert (cover > 0).all()
    for i in range(F.NMEL):  # the continuous triangle peaks at exactly 1 at its centre edge
        lo, mid, hi = F.MEL_EDGES_HZ[i:i + 3]
        assert min((mid - lo) / (mid - lo), (hi - mid) / (hi - mid)) == 1.0
    print("    lowest 6 filters, bins (Hz) and largest sampled weight:")
    for i in range(6):
        b = np.nonzero(fb[i])[0]
        print(f"      filter {i}: bins {b.tolist()} ({F.BIN_HZ[b[0]]:.1f}-{F.BIN_HZ[b[-1]]:.1f}), max {fb[i].max():.3f}")
    print(f"    sampled peak over all 40 filters: min {fb.max(axis=1).min():.3f}, max {fb.max(axis=1).max():.3f}")


def test_batch_matches_single():
    rng = np.random.default_rng(0)
    X = rng.integers(-2500, 2500, size=(5, F.CLIP)).astype(np.int16)
    a = F.features_batch(X, chunk=2)
    assert all(np.array_equal(a[i], F.features(X[i])) for i in range(5))


def fake_dataset(root):
    rng = np.random.default_rng(1)
    words = M.TARGETS + ["bed", "cat"]
    lists = {"val": [], "test": []}
    for wi, w in enumerate(words):
        for part, speakers in (("train", 3), ("val", 3 + wi % 3), ("test", 4 + wi % 2)):
            for s in range(speakers):
                rel = f"{w}/{part}spk{s}_nohash_0.wav"
                write_wav(root / rel, rng.integers(-99, 99, size=50 + wi))
                if part in lists:
                    lists[part].append(rel)
    for part, name in (("val", M.VAL_LIST), ("test", M.TEST_LIST)):
        (root / name).write_text("\n".join(lists[part][::-1]) + "\n")
    for i in range(6):
        write_wav(root / M.NOISE_DIR / f"noise{i}.wav", rng.integers(-450, 450, size=170000 + 1000 * i))
    (root / M.NOISE_DIR / "README.md").write_text("not a wav")


def test_manifest_and_features_on_fake_data():
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        root = d / "data"
        fake_dataset(root)
        quiet = lambda *_: None  # noqa: E731
        a = M.build(root, d / "h1.txt", train_silence=20, log=quiet)
        b = M.build(root, d / "h2.txt", train_silence=20, log=quiet)
        assert json.dumps(a) == json.dumps(b) and (d / "h1.txt").read_bytes() == (d / "h2.txt").read_bytes()
        lines = (d / "h1.txt").read_text().splitlines()
        assert a["hash_list"]["lines"] == len(lines) == len(M.scan_words(root)) + 6
        assert [x[66:] for x in lines] == sorted(x[66:] for x in lines)
        for part, n in (("val", 3), ("test", 4)):
            p = a["parts"][part]
            assert p["n_per_class"] == n
            assert np.bincount([e["class"] for e in p["entries"]]).tolist() == [n] * 11
            assert len(p["silence"]) == n
            for c in range(11):
                paths = [e["path"] for e in p["entries"] if e["class"] == c]
                assert paths == sorted(paths) and len(set(paths)) == n
            assert p["speakers_in_speech_classes"] == len({e["speaker"] for e in p["entries"]})
        for part in ("train", "val", "test"):
            sil = a["parts"][part]["silence"]
            for i, e in enumerate(sil):
                assert e["path"] == f"{M.NOISE_DIR}/noise{i % 6}.wav"
                lo, hi = a["noise"][e["path"]][part]
                assert lo <= e["start"] and e["start"] + F.CLIP <= hi
        assert a["noise"][f"{M.NOISE_DIR}/noise0.wav"]["val"] == [136000, 153000]

        for part in ("train", "val"):
            meta = F.build_part(root, a, part, d / "feats", hashes_path=d / "h1.txt" if part == "train" else None)
            y = np.load(d / "feats" / f"{part}_y.npy")
            assert meta["count"] == len(y) and len(np.load(d / "feats" / f"{part}_spk.npy")) == len(y)
            assert np.bincount(y).tolist() == ([3] * 10 + [6, 20] if part == "train" else [3] * len(conf.CLASSES))
        assert raises(SystemExit, lambda: F.build_part(root, a, "test", d / "feats"))
        assert not (d / "feats" / "test_x.npy").exists()
        assert F.build_part(root, a, "test", d / "feats", open_test=True)["count"] == 4 * len(conf.CLASSES)

        full = a["parts"]["test_full"]["entries"]
        listed = sorted(M.read_list(root / M.TEST_LIST))
        assert [e["path"] for e in full] == listed and "silence" not in a["parts"]["test_full"]
        for e in full:
            word = e["path"].split("/")[0]
            assert e["class"] == (M.TARGETS.index(word) if word in M.TARGETS else 10)
            assert e["speaker"] == M.speaker_of(e["path"]) and e["sha256"] == M.sha_file(root / e["path"])
        assert raises(SystemExit, lambda: F.build_part(root, a, "test_full", d / "feats"))
        assert not (d / "feats" / "test_full_x.npy").exists()
        assert F.build_part(root, a, "test_full", d / "feats", open_test=True)["count"] == len(listed)
        assert np.load(d / "feats" / "test_full_y.npy").tolist() == [e["class"] for e in full]

        assert raises(SystemExit, lambda: M.build(root, M.REPO / "hashes.txt", log=quiet))
        (root / "yes" / "valspk0_nohash_1.wav").write_bytes((root / "yes" / "valspk0_nohash_0.wav").read_bytes())
        assert raises(SystemExit, lambda: M.build(root, d / "h3.txt", log=quiet))  # val speaker also in train


def test_judge_b():
    assert J.NPARAM == len(conf.CLASSES) * (F.NMEL * F.NFRAMES + 1)
    _j = conf.S["judge_b"]
    assert len(J.LAMBDAS) == _j["lambda_count"] and J.LAMBDAS[0] == 10.0 ** _j["lambda_log10_from"]
    assert J.choose([0.5, 0.9, 0.9, 0.1], [1, 2, 3, 4]) == 2
    rng = np.random.default_rng(2)

    def make(per_class):
        y = np.repeat(np.arange(len(conf.CLASSES)), per_class)
        x = rng.integers(0, 60, size=(len(y), F.NMEL, F.NFRAMES)).astype(np.uint8)
        for i, c in enumerate(y):
            x[i, c * 3:c * 3 + 3] += 150
        return x, y

    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        man = d / "manifest.json"
        man.write_text("{}")
        pin = {"manifest_sha256": M.sha_file(man), "files": {}}     # the label audit's record, for these arrays
        for part, n in (("train", 8), ("val", 4)):
            x, y = make(n)
            np.save(d / f"{part}_x.npy", x)
            np.save(d / f"{part}_y.npy", y)
            (d / f"{part}_meta.json").write_text(json.dumps({"x_sha256": KA.sha_array(x),
                                                             "manifest_sha256": pin["manifest_sha256"]}))
            pin["files"][f"{part}_y.npy"] = M.sha_file(d / f"{part}_y.npy")
        (d / "labels.json").write_text(json.dumps(pin))
        lambdas = [1e-4, 1e-2, 1.0]
        solver = dict(J.SOLVER, max_iter=50)
        jr = dict(lambdas=lambdas, solver=solver, log=lambda *_: None, manifest=man, labels=d / "labels.json")
        res = J.run(d, d / "out", **jr)
        assert res["chosen_lambda"] in lambdas and res["val_accuracy"] > 0.95 and res["parameters"] == J.NPARAM
        W, b = np.load(d / "out" / "judge_b_W.npy"), np.load(d / "out" / "judge_b_b.npy")
        assert W.shape == (len(conf.CLASSES), F.NMEL * F.NFRAMES) and b.shape == (len(conf.CLASSES),)
        J.run(d, d / "out2", **jr)
        assert np.array_equal(W, np.load(d / "out2" / "judge_b_W.npy"))
        assert raises(SystemExit, lambda: J.run(d, d / "out2", **jr))         # a folder with a judge is refused
        print(f"    chosen lambda {res['chosen_lambda']:g}, val accuracy {res['val_accuracy']:.3f}")

        # the lease file is named in local.json; here conf.local points at a temporary one
        lease = d / "lease.json"
        real_local = conf.local
        try:
            conf.local = lambda key: str(lease) if key == "card_lease" else real_local(key)
            lease.write_text(json.dumps({"free": False, "holder": "someone"}))
            assert raises(SystemExit, J.check_lease)
            lease.write_text(json.dumps({"free": True}))
            J.check_lease()
            lease.unlink()
            assert raises(SystemExit, J.check_lease)          # a missing lease file stops: no default
        finally:
            conf.local = real_local


def test_class_balanced_loss():
    X = torch.zeros((5, 2))
    y = torch.tensor([0, 0, 0, 0, 1])
    _, b, _ = J.fit(X, y, 0.0, 2)
    assert abs(float(b[0] - b[1])) < 1e-4  # 4:1 counts, but each class weighs the same


if __name__ == "__main__":
    failed = 0
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        print(name)
        try:
            fn()
            print("    PASS")
        except Exception:
            failed += 1
            traceback.print_exc()
            print("    FAIL")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
