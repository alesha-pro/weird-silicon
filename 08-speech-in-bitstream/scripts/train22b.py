"""Stage 2, step 2.2, second form (Mike team chat 112, Anti 111): the network predicts the CLEAN log-magnitude.

Same carrier and signal path as train22.py (PREREG section 2) with one change of target (dated note 2 in PREREG):
the last frame's output tile holds an estimate of the clean log-magnitude on the scale of the noisy input block,
and the receiver turns it into a mask, m = min(1, 10^((estimate - noisy) * (80/255) / 20)).

GPU-first (Anti team chat 107): the training pool and the crops live on the device, batches of 256, the loss is
read once an epoch, validation runs all blocks in device batches and the inverse STFTs in a thread pool.
Reads only train and validation data.

Usage:
  python scripts/train22b.py baseline --target logmag|irm [...]
  python scripts/train22b.py run --target logmag [--lr1 0.1] [--epochs1 20] [--epochs2 20] [--freq-channel] [...]

Training: float warm-up (--epochs1), then QAT (--epochs2) from the best state so far; the untrained network is a
checkpoint candidate (fixed after the outside review, team chat 177: before, there was no QAT stage at all and
the untrained network was never a candidate).
"""
import argparse
import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train22 as B  # noqa: E402  (signal path, data, packing, graph: unchanged)
from train22 import BINS, BLOCK, PAD, TILE, Store, SiliconResNet32, si_sdr  # noqa: E402

CROP, CM = 96, 16
DB_STEP = 80.0 / 255.0
POOL = ThreadPoolExecutor(16)


def q8_rel(mag, ref):
    db = 20 * np.log10(np.maximum(mag / ref, 1e-12))
    return np.clip(np.round((db + 80.0) / DB_STEP), 0, 255).astype(np.uint8)


def block_items(noisy, clean, noise):
    """Per block: packed input x (256x256 uint8), IRM target, clean log-magnitude target (bins x 224 uint8)."""
    Y, S, N = B.spec(noisy), B.spec(clean), B.spec(noise)
    out = []
    for a, b in B.blocks(Y.shape[1]):
        n = b - a
        my = np.zeros((BINS, BLOCK)); ms = np.zeros((BINS, BLOCK)); mn = np.zeros((BINS, BLOCK))
        my[:, :n], ms[:, :n], mn[:, :n] = np.abs(Y[:, a:b]), np.abs(S[:, a:b]), np.abs(N[:, a:b])
        ref = max(float(my.max()), 1e-8)
        irm = np.sqrt(ms ** 2 / (ms ** 2 + mn ** 2 + 1e-20))
        out.append({"x": B.pack(q8_rel(my, ref)), "irm": np.round(irm * 255).astype(np.uint8),
                    "clean": q8_rel(ms, ref), "range": (a, b)})
    return Y, out


def mixture(speech, noise, rng=None, m=None):
    if m is None:
        clean = speech.get(int(rng.integers(len(speech))))
        nz = B.excerpt(noise.get(int(rng.integers(len(noise)))), len(clean), rng.random())
        snr = rng.uniform(-5, 15)
    else:
        clean = speech.by_name(m["speech"]); nz = B.excerpt(noise.by_name(m["noise"]), len(clean), m["u"]); snr = m["snr_db"]
    noisy, nn = B.mix(clean, nz, snr)
    return clean, noisy, nn, snr


def train_pool(speech, noise, n, seed, target):
    def one(s):
        r = np.random.default_rng(s)
        clean, noisy, nn, _ = mixture(speech, noise, rng=r)
        return block_items(noisy, clean, nn)[1]
    X, T = [], []
    s = seed * 1_000_003
    while len(X) < n:
        for items in POOL.map(one, range(s, s + 64)):
            for it in items:
                X.append(it["x"]); T.append(it["clean" if target == "logmag" else "irm"])
        s += 64
    return np.stack(X[:n]), np.stack(T[:n])


def val_blocks(man, speech, noise, stride):
    ms = man["mixtures"]["val"][::stride]

    def one(m):
        clean, noisy, nn, snr = mixture(speech, noise, m=m)
        Y, items = block_items(noisy, clean, nn)
        return {"clean": clean, "noisy": noisy, "Y": Y, "items": items, "snr": snr}
    vs = list(POOL.map(one, ms))
    X = np.stack([it["x"] for v in vs for it in v["items"]])
    return vs, X


def masks_from(pred, X, target):  # pred, X: (N, BINS, BLOCK) floats on uint8 scale -> masks in [0, 1]
    if target == "irm":
        return np.clip(pred / 255.0, 0, 1)
    return np.minimum(1.0, 10 ** ((pred - X) * DB_STEP / 20.0))


def score(vs, X, pred, target):
    xin = X[:, PAD:PAD + BINS, PAD:PAD + BLOCK].astype(np.float64)
    M = masks_from(pred.astype(np.float64), xin, target)
    jobs, k = [], 0
    for v in vs:
        n = len(v["items"]); jobs.append((v, M[k:k + n])); k += n

    def one(job):
        v, m = job
        F = np.zeros(v["Y"].shape)
        for it, mm in zip(v["items"], m):
            a, b = it["range"]; F[:, a:b] = mm[:, :b - a]
        est = B.ispec(F * v["Y"], len(v["noisy"]))
        return v["snr"], si_sdr(v["clean"], v["noisy"]), si_sdr(v["clean"], est)
    rows = list(POOL.map(one, jobs))
    d = np.array([r[2] - r[1] for r in rows]); snr = np.array([r[0] for r in rows])
    return {"delta": float(d.mean()), "by_snr": {int(s): float(d[snr == s].mean()) for s in (0, 5, 10)}}


def model_input(xb, freq):  # (B, h, w) uint8 tensor -> (B, 3, h, w) float; optional frequency ramp in channel 1
    x = xb.float().unsqueeze(1)
    if freq is None:
        return x.repeat(1, 3, 1, 1)
    return torch.cat([x, freq, x], 1)


def freq_ramp(h, w, y0=None, dev="cpu"):  # bin index of each row of the packed tile, scaled to 0..255
    rows = torch.clamp(torch.arange(TILE, device=dev) - PAD, 0, BLOCK - 1).clamp(max=BINS - 1).float() * (255.0 / (BINS - 1))
    return rows


def predict(model, X, dev, freq, batch=32, quantize=True):
    out = []
    ramp = freq_ramp(TILE, TILE, dev=dev)
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(dev)
            f = ramp.view(1, 1, TILE, 1).expand(len(xb), 1, TILE, TILE) if freq else None
            p = model(model_input(xb, f), quantize=quantize, leaky=0.0)
            out.append(torch.clamp(torch.round(p[:, 0, PAD:PAD + BINS, PAD:PAD + BLOCK]), 0, 255).cpu().numpy())
    return np.concatenate(out)


def run(a):
    dev = torch.device(a.device); torch.manual_seed(a.seed)
    if dev.type == "cuda":  # the card is shared with Strata (it grows its KV cache): cap what this process may take
        torch.cuda.set_per_process_memory_fraction(a.gpu_frac, 0)
    man = json.loads(pathlib.Path(a.manifest).read_text())
    sp_tr, nz_tr = Store(f"{a.cache}/train_speech.npz"), Store(f"{a.cache}/train_noise.npz")
    sp_va, nz_va = Store(f"{a.cache}/val_speech.npz"), Store(f"{a.cache}/val_noise.npz")
    t0 = time.time()
    vs, Xv = val_blocks(man, sp_va, nz_va, a.val_stride)
    print(json.dumps({"val_mixtures": len(vs), "val_blocks": len(Xv), "s": round(time.time() - t0)}), flush=True)
    model = SiliconResNet32().to(dev)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    init = score(vs, Xv, predict(model, Xv, dev, a.freq_channel), a.target)
    log = [{"stage": 0, "epoch": 0, "val": init}]; print(json.dumps(log[-1]), flush=True)
    # the untrained network is the first candidate (outside review, team chat 177)
    best = init["delta"]; torch.save(model.state_dict(), out / f"best_seed{a.seed}.pt")
    g = torch.Generator(device=dev); g.manual_seed(a.seed)
    ramp = freq_ramp(TILE, TILE, dev=dev)
    ar = torch.arange(CROP, device=dev)
    ep_all = 0
    # stage 1: float warm-up; stage 2: QAT through the exact integer arithmetic (PREREG section 6; it was missing)
    for stage, epochs, lr, quant in ((1, a.epochs1, a.lr1, False), (2, a.epochs2, a.lr2, True)):
        if quant and epochs > 0:
            model.load_state_dict(torch.load(out / f"best_seed{a.seed}.pt", map_location=dev))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr / 20)
        for ep in range(1, epochs + 1):
            ep_all += 1
            if ep_all == 1 or (ep_all - 1) % a.repool == 0:
                X, T = train_pool(sp_tr, nz_tr, a.pool, a.seed * 1000 + ep_all, a.target)
                Xg, Tg = torch.from_numpy(X).to(dev), torch.from_numpy(T).to(dev)
            perm = torch.randperm(len(Xg), device=dev, generator=g)
            tot = torch.zeros((), device=dev); nb = 0
            leaky = 0.02 if not quant else 0.015 * max(0.0, 1 - ep / max(1, 0.6 * epochs))
            for i in range(0, len(perm), a.batch):
                j = perm[i:i + a.batch]; n = len(j)
                y0 = torch.randint(PAD - CM, PAD + BINS - (CROP - CM) + 1, (n,), device=dev, generator=g)
                x0 = torch.randint(PAD - CM, PAD + BLOCK - (CROP - CM) + 1, (n,), device=dev, generator=g)
                rows = (y0[:, None] + ar)[:, :, None]; cols = (x0[:, None] + ar)[:, None, :]
                xb = Xg[j[:, None, None], rows, cols]
                tr = rows[:, CM:CROP - CM, :] - PAD; tc = cols[:, :, CM:CROP - CM] - PAD
                tb = Tg[j[:, None, None], tr, tc].float()
                f = ramp[rows].expand(n, CROP, CROP).unsqueeze(1) if a.freq_channel else None
                p = model(model_input(xb, f), quantize=quant, leaky=leaky)[:, 0, CM:CROP - CM, CM:CROP - CM]
                loss = 0.3 * (p - tb).abs().mean() + 0.7 * torch.sqrt(((p - tb) ** 2).mean() + 1.0)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0); opt.step()
                tot += loss.detach(); nb += 1
            sched.step()
            val = score(vs, Xv, predict(model, Xv, dev, a.freq_channel), a.target)
            rec = {"stage": stage, "epoch": ep, "loss": float(tot) / max(1, nb), "val": val, "s": round(time.time() - t0)}
            log.append(rec); print(json.dumps(rec), flush=True)
            if val["delta"] > best:
                best = val["delta"]; torch.save(model.state_dict(), out / f"best_seed{a.seed}.pt")
            (out / f"log_seed{a.seed}.json").write_text(json.dumps(log, indent=1))
    (out / f"log_seed{a.seed}.json").write_text(json.dumps(log, indent=1))


def baseline(a):
    man = json.loads(pathlib.Path(a.manifest).read_text())
    sp_tr, nz_tr = Store(f"{a.cache}/train_speech.npz"), Store(f"{a.cache}/train_noise.npz")
    sp_va, nz_va = Store(f"{a.cache}/val_speech.npz"), Store(f"{a.cache}/val_noise.npz")
    X, T = train_pool(sp_tr, nz_tr, a.pool, 1000, a.target)
    rf = B.receptive_field()
    G = h = None
    for i in range(0, len(X), 64):
        U = B.unfold(X[i:i + 64], rf)
        y = torch.from_numpy(T[i:i + 64].reshape(-1)).double() / 255.0
        G = U.T @ U if G is None else G + U.T @ U
        h = U.T @ y if h is None else h + U.T @ y
    vs, Xv = val_blocks(man, sp_va, nz_va, a.val_stride)
    res = {}
    for lam in a.ridge:
        reg = torch.eye(G.shape[0], dtype=G.dtype); reg[-1, -1] = 0.0
        coef = torch.linalg.solve(G + lam * reg * G.diagonal().mean(), h)
        pred = []
        for i in range(0, len(Xv), 64):
            pred.append((B.unfold(Xv[i:i + 64], rf) @ coef).reshape(-1, BINS, BLOCK).numpy() * 255)
        pred = np.clip(np.round(np.concatenate(pred)), 0, 255)
        res[str(lam)] = score(vs, Xv, pred, a.target); print(lam, res[str(lam)], flush=True)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"baseline_B_{a.target}.json").write_text(json.dumps({"rf": rf, "taps_box": 196, "taps_reachable": 136,
                                                               "target": a.target, "pool": a.pool, "val_stride": a.val_stride, "results": res}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "baseline"])
    ap.add_argument("--manifest", default="data/manifest.json"); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--target", choices=["logmag", "irm"], default="logmag")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs1", type=int, default=20); ap.add_argument("--lr1", type=float, default=0.1)
    ap.add_argument("--epochs2", type=int, default=20, help="QAT epochs after the float warm-up")
    ap.add_argument("--lr2", type=float, default=0.03)
    ap.add_argument("--pool", type=int, default=4096); ap.add_argument("--repool", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128); ap.add_argument("--val-stride", type=int, default=4)
    ap.add_argument("--ridge", type=float, nargs="*", default=[1e-6, 1e-4, 1e-2])
    ap.add_argument("--freq-channel", action="store_true"); ap.add_argument("--gpu-frac", type=float, default=0.28)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else baseline(a)


if __name__ == "__main__":
    main()
