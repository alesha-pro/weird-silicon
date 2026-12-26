"""Tests of kws_carrier on random synthetic graphs (CPU, no speech data, no GPU).

1. torch integer path == h264_codec.sim_b_frame over the compiled plan, every frame;
2. the qat forward returns the same integer scores as the exact path;
3. FFmpeg (software) decodes the compiled stream to the same frames (skipped if ffmpeg is missing).

Run: python scripts/test_kws_carrier.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

# the card stays hidden unless KWS_TEST_CUDA=1 is set (check_cuda_exact needs it; GPU use needs Mike's word)
if os.environ.get("KWS_TEST_CUDA") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kws_carrier as kc  # noqa: E402


def random_graph(seed, W=4 * kc.MB, H=3 * kc.MB, n_layers=6):
    rng = np.random.default_rng(seed)
    g_mbw, g_rows = W // 16, H // 16
    n_mb = g_mbw * g_rows
    layers = []
    names = [kc.INPUT]
    for li in range(n_layers):
        # each layer reads the previous one and one of the two before it, so every picture is read later
        ref0 = names[-1]
        ref1 = names[-2] if len(names) > 1 else names[-1]
        if rng.random() < 0.3:
            ref1 = kc.INPUT
        L = kc.Layer(name=f"L{li}", ref0=ref0, ref1=ref1,
                     e0=rng.integers(0, 16, n_mb), e1=rng.integers(0, 16, n_mb),
                     mv0=rng.integers(-24, 25, (n_mb, 2)), mv1=rng.integers(-24, 25, (n_mb, 2)),
                     active=np.ones(n_mb, bool))
        L.init = {"w0": rng.integers(-kc.W_MAX, kc.W_MAX + 1, (g_rows, 16)).astype(np.float32),
                  "w1": rng.integers(-kc.W_MAX, kc.W_MAX + 1, (g_rows, 16)).astype(np.float32),
                  "o0": rng.integers(-128, 128, (g_rows, 16)).astype(np.float32),
                  "o1": rng.integers(-128, 128, (g_rows, 16)).astype(np.float32)}
        layers.append(L)
        names.append(L.name)
    regions = [np.array([k % n_mb]) for k in range(len(kc.conf.CLASSES))]
    return kc.Graph(name=f"random{seed}", W=W, H=H, layers=layers, in_x0=0, in_y0=0, pad_x=0, pad_y=0,
                    regions=regions)


def decode_ffmpeg(stream, W, H):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.h264")
        open(p, "wb").write(stream)
        r = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", p, "-f", "rawvideo",
                            "-pix_fmt", "gray", "-"], capture_output=True)
        assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-300:]
        return np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W)


def check(seed):
    g = random_graph(seed)
    model = kc.Carrier(g)
    rng = np.random.default_rng(1000 + seed)
    canvas = rng.integers(0, 256, (g.H, g.W)).astype(np.uint8)
    x = torch.from_numpy(canvas.reshape(1, -1).astype(np.float32))

    tables = model.int_tables()
    data, plan = kc.compile_plan(g, tables)
    ref_frames = kc.simulate_plan(g, plan, canvas)
    ours = model.frames_int(x)
    assert len(ours) == len(ref_frames) == len(g.layers) + 1
    for i, (a, b) in enumerate(zip(ours, ref_frames)):
        assert np.array_equal(a, b), f"seed {seed}: frame {i} differs from sim_b_frame ({(a != b).sum()} px)"

    exact = model(x, mode="exact")
    last = ref_frames[-1].astype(np.int64)
    want = [sum(int(last[(m // g.mbw) * 16:(m // g.mbw) * 16 + 16, (m % g.mbw) * 16:(m % g.mbw) * 16 + 16].sum())
                for m in r) for r in g.regions]
    assert exact[0].tolist() == want, (exact[0].tolist(), want)
    qat = model(x, mode="qat")
    assert torch.equal(qat.round().to(torch.int64), exact), "qat forward is not the exact result"
    qat.sum().backward()
    assert model.w0.grad is not None and torch.isfinite(model.w0.grad).all()
    noclip = model(x, mode="noclip")
    assert noclip.shape == exact.shape

    n_sat = sum(int(((f == 0) | (f == 255)).sum()) for f in ref_frames[1:])
    out = {"seed": seed, "frames": len(ref_frames), "bytes": len(data), "saturated_px": n_sat,
           "params": kc.parameter_count(g)}
    if shutil.which("ffmpeg"):
        stream = kc.stream_header(g) + kc.idr_bytes(canvas) + data
        dec = decode_ffmpeg(stream, g.W, g.H)
        assert dec.shape[0] == len(ref_frames), f"ffmpeg gave {dec.shape[0]} frames"
        for i in range(dec.shape[0]):
            assert np.array_equal(dec[i], ref_frames[i]), f"seed {seed}: ffmpeg frame {i} differs"
        out["ffmpeg_sw"] = "bit-exact, all frames"
    else:
        out["ffmpeg_sw"] = "skipped (no ffmpeg)"
    return out


def test_graph_rejects_unread_frame():
    g = random_graph(0)
    g.layers[2].ref0 = g.layers[1].name
    g.layers[2].ref1 = g.layers[1].name
    g.layers[3].ref0 = g.layers[2].name
    g.layers[3].ref1 = g.layers[2].name   # now L0 ... check passes or fails by design below
    # make L4 unread: L5 reads only L3
    g.layers[5].ref0 = g.layers[3].name
    g.layers[5].ref1 = g.layers[3].name
    try:
        kc.check_graph(g)
    except AssertionError as e:
        assert "never read" in str(e)
        return "refused: " + str(e)
    raise AssertionError("an unread reference frame was accepted")


def check_graph_stream(name):
    """a full graph (32 frames, 768x256), its init weights jittered, on a random canvas."""
    import kws_graph
    g = kws_graph.GRAPHS[name](seed=0)
    model = kc.Carrier(g)
    with torch.no_grad():
        for p in (model.w0, model.w1):
            p.add_(torch.randn_like(p) * 3)
    rng = np.random.default_rng(7)
    feats = torch.from_numpy(rng.integers(0, 256, (1, kc.conf.S["features"]["n_mel"], kc.conf.S["features"]["n_frames"])).astype(np.uint8))
    x = kc.input_canvas(g, feats)
    canvas = x.reshape(g.H, g.W).numpy().astype(np.uint8)
    data, plan = kc.compile_plan(g, model.int_tables())
    ref = kc.simulate_plan(g, plan, canvas)
    ours = model.frames_int(x)
    for i, (a_, b_) in enumerate(zip(ours, ref)):
        assert np.array_equal(a_, b_), f"{name} frame {i} differs from sim_b_frame"
    out = {"graph": name, "frames": len(ref), "bytes": len(data), "params": kc.parameter_count(g)}
    if shutil.which("ffmpeg"):
        dec = decode_ffmpeg(kc.stream_header(g) + kc.idr_bytes(canvas) + data, g.W, g.H)
        assert dec.shape[0] == len(ref)
        for i in range(dec.shape[0]):
            assert np.array_equal(dec[i], ref[i]), f"{name}: ffmpeg frame {i} differs"
        out["ffmpeg_sw"] = "bit-exact, all 33 frames"
    return out


def check_cuda_exact():
    """exact scores on CUDA equal those on the CPU (the integer matrix product of the first version does not exist on
    CUDA). Runs only when a card is visible and the card lease says it is free; skipped (and said) otherwise."""
    if not torch.cuda.is_available():
        return "cuda exact: skipped (no card visible)"
    holder = kc.conf.card_holder()
    if holder:
        return f"cuda exact: skipped (the card is held: {holder})"
    import kws_graph
    g = kws_graph.GRAPHS["v1"](seed=0)
    model = kc.Carrier(g)
    rng = np.random.default_rng(11)
    feats = torch.from_numpy(rng.integers(0, 256, (4, kc.conf.S["features"]["n_mel"],
                                                     kc.conf.S["features"]["n_frames"])).astype(np.uint8))
    cpu = model(kc.input_canvas(g, feats), mode="exact")
    dev = torch.device("cuda")
    gpu = model.to(dev)(kc.input_canvas(g, feats.to(dev)), mode="exact").cpu()
    assert torch.equal(cpu, gpu), "exact scores differ between CPU and CUDA"
    return "cuda exact: equal to the CPU on 4 canvases"


if __name__ == "__main__":
    torch.manual_seed(0)
    for s in range(4):
        print(check(s))
    print(test_graph_rejects_unread_frame())
    print(check_graph_stream("v0"))
    print(check_graph_stream("v1"))
    print(check_cuda_exact())
    print("all carrier tests passed")
