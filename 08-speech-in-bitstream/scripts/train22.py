"""Stage 2, step 2.2 (PREREG section 4): train the decoder network as a speech mask on train, choose on validation.

The network is upstream's SiliconResNet32 (build_resnet32_graph, 32 B-frames, 12 channels), unchanged: its three
input channels get the same uint8 log-magnitude block, its first output channel is the mask. Float warm-start, then
QAT through the exact integer arithmetic (upstream's forward). Baseline (B): ridge-regularised linear 2D convolution
with the graph's receptive field, same loss. Reads only train and validation data (refuses anything else).

Usage:
  python scripts/train22.py rf
  python scripts/train22.py run --manifest data/manifest.json --cache DIR --out DIR [--seed 0] [--epochs1 N --epochs2 N]
  python scripts/train22.py baseline --manifest ... --cache DIR --out DIR
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import istft, stft

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "01-silicon-bframe"))
sys.dont_write_bytecode = True
from silicon_resnet32 import C, SiliconResNet32, build_resnet32_graph  # noqa: E402

FS, NFFT, HOP, BLOCK, BINS, TILE, PAD = 16000, 256, 160, 224, 129, 256, 16
DB_LO = -80.0


# ---------- signal path (PREREG section 2) ----------
def spec(x):
    return stft(x, FS, nperseg=NFFT, noverlap=NFFT - HOP)[2]


def ispec(X, n):
    y = istft(X, FS, nperseg=NFFT, noverlap=NFFT - HOP)[1]
    return y[:n] if y.size >= n else np.pad(y, (0, n - y.size))


def blocks(F_frames):
    nb = -(-F_frames // BLOCK)
    return [(b * BLOCK, min(F_frames, (b + 1) * BLOCK)) for b in range(nb)]


def q8_block(mag):  # mag: bins x 224 (zero-filled), normalised per block
    ref = max(float(mag.max()), 1e-8)
    db = 20 * np.log10(np.maximum(mag / ref, 1e-12))
    return np.clip(np.round((db - DB_LO) / -DB_LO * 255), 0, 255).astype(np.uint8)


def pack(img):  # bins x 224 uint8 -> 256 x 256 tile: interior rows = bins (rest = last bin), edges replicated
    inner = np.empty((BLOCK, BLOCK), np.uint8)
    inner[:BINS] = img
    inner[BINS:] = img[BINS - 1]
    ys = np.clip(np.arange(TILE) - PAD, 0, BLOCK - 1)
    return inner[ys][:, ys]


def features(noisy, clean=None, noise=None):
    """Per block: packed uint8 input, uint8 IRM target (bins x 224), weight (bins x 224), frame range."""
    Y = spec(noisy)
    S = spec(clean) if clean is not None else None
    Nn = spec(noise) if noise is not None else None
    out = []
    for a, b in blocks(Y.shape[1]):
        mag = np.zeros((BINS, BLOCK)); mag[:, :b - a] = np.abs(Y[:, a:b])
        item = {"x": pack(q8_block(mag)), "range": (a, b), "w": mag / max(mag.max(), 1e-8)}
        if S is not None:
            s2 = np.zeros((BINS, BLOCK)); n2 = np.zeros((BINS, BLOCK))
            s2[:, :b - a] = np.abs(S[:, a:b]) ** 2; n2[:, :b - a] = np.abs(Nn[:, a:b]) ** 2
            item["t"] = np.round(np.sqrt(s2 / (s2 + n2 + 1e-20)) * 255).astype(np.uint8)
        out.append(item)
    return Y, out


def reconstruct(noisy, Y, items, masks):
    M = np.zeros(Y.shape)
    for it, m in zip(items, masks):
        a, b = it["range"]
        M[:, a:b] = m[:, :b - a] / 255.0
    return ispec(M * Y, len(noisy))


def si_sdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    t = np.dot(est, ref) / np.dot(ref, ref) * ref
    return 10 * np.log10(np.dot(t, t) / max(np.dot(est - t, est - t), 1e-20))


# ---------- data ----------
class Store:
    def __init__(self, path):
        z = np.load(path)
        self.audio, self.off, self.names = z["audio"], z["offsets"], list(z["names"])
        self.idx = {n: i for i, n in enumerate(self.names)}

    def get(self, i):
        return self.audio[self.off[i]:self.off[i + 1]].astype(np.float64) / 32768

    def by_name(self, n):
        return self.get(self.idx[n])

    def __len__(self):
        return len(self.names)


def excerpt(noise, n, u):
    if len(noise) < n:
        noise = np.tile(noise, -(-n // len(noise)))
    s = int(np.floor(u * (len(noise) - n)))
    return noise[s:s + n]


def mix(clean, noise, snr):
    noise = noise / max(noise.std(), 1e-12) * clean.std() / 10 ** (snr / 20)
    return clean + noise, noise


def train_pool(speech, noise, n_blocks, rng):
    X, T, W = [], [], []
    while len(X) < n_blocks:
        clean = speech.get(int(rng.integers(len(speech))))
        nz = excerpt(noise.get(int(rng.integers(len(noise)))), len(clean), rng.random())
        noisy, nn = mix(clean, nz, rng.uniform(-5, 15))
        _, items = features(noisy, clean, nn)
        for it in items:
            X.append(it["x"]); T.append(it["t"]); W.append(it["w"].astype(np.float32))
    return np.stack(X[:n_blocks]), np.stack(T[:n_blocks]), np.stack(W[:n_blocks])


def val_set(man, speech, noise, limit=None):
    out = []
    for m in man["mixtures"]["val"][::limit or 1]:
        clean = speech.by_name(m["speech"])
        nz = excerpt(noise.by_name(m["noise"]), len(clean), m["u"])
        noisy, nn = mix(clean, nz, m["snr_db"])
        Y, items = features(noisy, clean, nn)
        out.append({"clean": clean, "noisy": noisy, "Y": Y, "items": items, "snr": m["snr_db"], "speech": m["speech"]})
    return out


# ---------- model glue ----------
DEV = torch.device("cpu")


def to_input(x_u8):  # (B, 256, 256) uint8 -> (B, 3, 256, 256) float, on DEV
    t = torch.from_numpy(x_u8).to(DEV).float().unsqueeze(1)
    return t.repeat(1, 3, 1, 1)


def interior(pred):  # (B, 3, 256, 256) -> mask channel 0, interior, bins rows: (B, 129, 224)
    return pred[:, 0, PAD:PAD + BINS, PAD:PAD + BLOCK]


CROP, CM = 96, 16  # training crops as upstream (96 px); loss on the centre, 16 px margin >= the graph's reach (7)


def crops(X, T, W, rng):
    """Random 96x96 crops of packed tiles whose 64x64 centre lies inside the real bins and frames."""
    n = len(X); xb = np.empty((n, CROP, CROP), np.uint8); tb = np.empty((n, CROP - 2 * CM, CROP - 2 * CM), np.uint8)
    wb = np.empty(tb.shape, np.float32)
    for k in range(n):
        y0 = int(rng.integers(PAD - CM, PAD + BINS - (CROP - CM) + 1)); x0 = int(rng.integers(PAD - CM, PAD + BLOCK - (CROP - CM) + 1))
        xb[k] = X[k, y0:y0 + CROP, x0:x0 + CROP]
        r, c = y0 + CM - PAD, x0 + CM - PAD
        tb[k] = T[k, r:r + CROP - 2 * CM, c:c + CROP - 2 * CM]; wb[k] = W[k, r:r + CROP - 2 * CM, c:c + CROP - 2 * CM]
    return xb, tb, wb


def loss_fn(pred, t, w):
    return ((interior(pred) - t) ** 2 * (w + 0.05)).mean()


def predict_masks(model, items, quantize=True):
    with torch.no_grad():
        p = model(to_input(np.stack([it["x"] for it in items])), quantize=quantize, leaky=0.0)
        return np.clip(np.round(interior(p).cpu().numpy()), 0, 255)


def evaluate(model, vset, quantize=True):
    rows = []
    for v in vset:
        est = reconstruct(v["noisy"], v["Y"], v["items"], predict_masks(model, v["items"], quantize))
        rows.append({"snr": v["snr"], "noisy": si_sdr(v["clean"], v["noisy"]), "net": si_sdr(v["clean"], est)})
    return rows


def summary(rows, key):
    return float(np.mean([r[key] - r["noisy"] for r in rows]))


def receptive_field():
    ops = build_resnet32_graph()
    rf = {"F0": [(0, 0, 0, 0) if c < 3 else None for c in range(C)]}
    sh = lambda b, dx, dy: None if b is None else (b[0] + dx, b[1] + dx, b[2] + dy, b[3] + dy)
    un = lambda a, b: b if a is None else a if b is None else (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))
    for op in ops:
        rf[op.name] = [un(sh(rf[op.ref0_name][op.src_ch0[c]], op.dx0[c], op.dy0[c]), sh(rf[op.ref1_name][op.src_ch1[c]], op.dx1[c], op.dy1[c])) for c in range(C)]
    return rf["OUT"][0]  # (dxmin, dxmax, dymin, dymax) of output channel 0


# ---------- baseline (B): linear 2D convolution with the graph's reach ----------
def unfold(x_u8, rf):  # (B,256,256) -> (B*129*224, taps+1)
    dx0, dx1, dy0, dy1 = rf
    t = torch.from_numpy(x_u8).float().unsqueeze(1) / 255.0
    cols = []
    for dy in range(dy0, dy1 + 1):
        for dx in range(dx0, dx1 + 1):
            cols.append(t[:, 0, PAD + dy:PAD + dy + BINS, PAD + dx:PAD + dx + BLOCK].reshape(-1))
    cols.append(torch.ones_like(cols[0]))
    return torch.stack(cols, 1).double()


def run_baseline(args):
    man = json.loads(pathlib.Path(args.manifest).read_text())
    sp_tr, nz_tr = Store(f"{args.cache}/train_speech.npz"), Store(f"{args.cache}/train_noise.npz")
    sp_va, nz_va = Store(f"{args.cache}/val_speech.npz"), Store(f"{args.cache}/val_noise.npz")
    rng = np.random.default_rng(1000)
    X, T, W = train_pool(sp_tr, nz_tr, args.pool, rng)
    rf = receptive_field()
    A = torch.zeros(1, 1, dtype=torch.float64); n_t = None
    G = None; h = None
    for i in range(0, len(X), 64):
        U = unfold(X[i:i + 64], rf)
        w = torch.from_numpy(W[i:i + 64].reshape(-1) + 0.05).double()
        y = torch.from_numpy(T[i:i + 64].reshape(-1)).double() / 255.0
        Uw = U * w[:, None]
        G = Uw.T @ U if G is None else G + Uw.T @ U
        h = Uw.T @ y if h is None else h + Uw.T @ y
    vset = val_set(man, sp_va, nz_va, args.val_limit)
    res = {}
    for lam in args.ridge:
        reg = torch.eye(G.shape[0], dtype=G.dtype); reg[-1, -1] = 0.0  # the bias is not penalised (Anti, team chat 96)
        coef = torch.linalg.solve(G + lam * reg * G.diagonal().mean(), h)
        rows = []
        for v in vset:
            m = (unfold(np.stack([it["x"] for it in v["items"]]), rf) @ coef).clamp(0, 1).reshape(len(v["items"]), BINS, BLOCK).numpy() * 255
            est = reconstruct(v["noisy"], v["Y"], v["items"], np.round(m))
            rows.append({"snr": v["snr"], "noisy": si_sdr(v["clean"], v["noisy"]), "net": si_sdr(v["clean"], est)})
        res[str(lam)] = {"delta_si_sdr_vs_noisy": summary(rows, "net"),
                         "by_snr": {s: float(np.mean([r["net"] - r["noisy"] for r in rows if r["snr"] == s])) for s in (0, 5, 10)}}
        print(lam, res[str(lam)], flush=True)
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_B.json").write_text(json.dumps({"rf": rf, "taps": (rf[1] - rf[0] + 1) * (rf[3] - rf[2] + 1), "pool": args.pool, "val_limit": args.val_limit, "results": res}, indent=1))


def run(args):
    torch.manual_seed(args.seed); torch.set_num_threads(args.threads)
    man = json.loads(pathlib.Path(args.manifest).read_text())
    sp_tr, nz_tr = Store(f"{args.cache}/train_speech.npz"), Store(f"{args.cache}/train_noise.npz")
    sp_va, nz_va = Store(f"{args.cache}/val_speech.npz"), Store(f"{args.cache}/val_noise.npz")
    vset = val_set(man, sp_va, nz_va, args.val_limit)
    rng = np.random.default_rng(args.seed)
    global DEV
    DEV = torch.device(args.device)
    model = SiliconResNet32().to(DEV)
    out = pathlib.Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log, t0, best = [], time.time(), -1e9
    stages = [(1, args.epochs1, args.lr1, False), (2, args.epochs2, args.lr2, True)]
    for stage, epochs, lr, quant in stages:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr / 20)
        for ep in range(1, epochs + 1):
            if ep == 1 or ep % args.repool == 1:
                X, T, W = train_pool(sp_tr, nz_tr, args.pool, rng)
            perm = rng.permutation(len(X)); tot = 0.0
            leaky = (0.02 if not quant else 0.015 * max(0.0, 1 - ep / max(1, 0.6 * epochs)))
            for i in range(0, len(perm), args.batch):
                j = perm[i:i + args.batch]
                xb, tb, wb = crops(X[j], T[j], W[j], rng)
                pred = model(to_input(xb), quantize=quant, leaky=leaky)
                wt = (torch.from_numpy(wb).to(DEV) + 0.05) if args.loss == "weighted" else 1.0
                loss = ((pred[:, 0, CM:CROP - CM, CM:CROP - CM] - torch.from_numpy(tb).to(DEV).float()) ** 2 * wt).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0); opt.step(); tot += float(loss.detach())
            sched.step()
            rows = evaluate(model, vset, quantize=True)
            d = summary(rows, "net")
            rec = {"stage": stage, "epoch": ep, "loss": tot / max(1, len(perm) // args.batch), "val_delta_si_sdr_int": d,
                   "by_snr": {s: float(np.mean([r["net"] - r["noisy"] for r in rows if r["snr"] == s])) for s in (0, 5, 10)}, "s": round(time.time() - t0)}
            log.append(rec); print(json.dumps(rec), flush=True)
            if quant and d > best:
                best = d; torch.save(model.state_dict(), out / f"best_seed{args.seed}.pt")
            if not quant and ep == epochs:
                torch.save(model.state_dict(), out / f"float_last_seed{args.seed}.pt")
            (out / f"log_seed{args.seed}.json").write_text(json.dumps(log, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rf", "run", "baseline"])
    ap.add_argument("--manifest"); ap.add_argument("--cache"); ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--epochs1", type=int, default=20); ap.add_argument("--epochs2", type=int, default=20)
    ap.add_argument("--lr1", type=float, default=0.4); ap.add_argument("--lr2", type=float, default=0.12)
    ap.add_argument("--pool", type=int, default=3000); ap.add_argument("--repool", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--val-limit", type=int, default=None, help="use every Nth validation mixture")
    ap.add_argument("--ridge", type=float, nargs="*", default=[1e-6, 1e-4, 1e-2, 1.0])
    ap.add_argument("--device", default="cpu"); ap.add_argument("--loss", choices=["weighted", "plain"], default="weighted")
    a = ap.parse_args()
    if a.cmd == "rf":
        print(receptive_field())
    elif a.cmd == "run":
        run(a)
    else:
        run_baseline(a)


if __name__ == "__main__":
    main()
