"""Exercise the actual mmap helper on all eight gate matrices, without loading the rest of the model."""
import argparse
import gc
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from live_mmu_generate import GateViews, LAYERS, LAYER_BYTES, file_sha256

BACKING = "b39561f7971b83172d4a57bb404b26f3c2bbba55da6c87ab069fac847fb6816e"


def expect(error, fn, *args):
    try:
        fn(*args)
    except error:
        return
    raise AssertionError(f"expected {error.__name__}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backing", type=Path)
    parser.add_argument("adapters", type=Path)
    args = parser.parse_args()
    a, b = [args.adapters / name for name in ("adapter_sql_json.pte", "adapter_style_math.pte")]
    assert file_sha256(args.backing) == BACKING
    torch.set_num_threads(4)
    flat = torch.from_file(str(args.backing), shared=False, size=len(LAYERS)*LAYER_BYTES//2, dtype=torch.bfloat16)
    layers = [None] * (max(LAYERS) + 1)
    modules = []
    for layer, orig in zip(LAYERS, flat.view(len(LAYERS), 12288, 4096)):
        gate = torch.nn.Module()
        gate.weight = torch.nn.Parameter(orig, requires_grad=False)
        layers[layer] = SimpleNamespace(mlp=SimpleNamespace(gate_proj=gate))
        modules.append(gate)
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    originals = [m.weight for m in modules]

    def count_views():
        gc.collect()
        return sum(str(args.backing.resolve()) in row for row in Path("/proc/self/maps").read_text().splitlines())

    def fds():
        return sum(os.readlink(p) == str(args.backing.resolve()) for p in Path("/proc/self/fd").iterdir()
                   if p.exists())

    before, initial_fds = count_views(), fds()
    with patch("os.sysconf", return_value=16384):
        expect(RuntimeError, GateViews(model, args.backing, a, b, True).__enter__)
    with tempfile.TemporaryDirectory() as tmp:
        broken = Path(tmp)/"broken.pte"
        broken.write_bytes(b.read_bytes()[:-8])
        expect(ValueError, GateViews(model, broken, a, b, True).__enter__)
        expect(OSError, GateViews(model, args.backing, a, broken, True).__enter__)
        with GateViews(model, args.backing, a, broken) as default:
            expect(OSError, default.switch, "math")
            assert all(torch.equal(m.weight, w) for m,w in zip(modules, originals))
    assert count_views() == before and fds() == initial_fds
    with GateViews(model, args.backing, a, b, True) as cached:
        assert cached.prepared == {"sql":5838, "math":4606}
        expect(ValueError, cached.switch, "other")
        with ThreadPoolExecutor(1) as pool:
            expect(RuntimeError, pool.submit(cached.switch, "math").result)
        pointers = {}
        for key in ("base", "sql", "math", "base", "sql", "math", "base"):
            assert cached.switch(key) == 0
            addresses = tuple(m.weight.data_ptr() for m in modules)
            assert pointers.setdefault(key, addresses) == addresses
            assert all(not m.weight.requires_grad for m in modules)
            assert all(torch.equal(m.weight, w) for m,w in zip(modules, originals)) == (key == "base")
            if key == "sql":
                retained = modules[0].weight.detach()
        assert len(set(pointers.values())) == 3
    assert all(m.weight is w for m,w in zip(modules, originals))
    expect(RuntimeError, cached.switch, "base")
    assert count_views() > before and fds() == initial_fds
    assert torch.isfinite(retained[0]).all()
    del retained
    assert count_views() == before
    for key in ("sql", "math", "base"):
        for cache in (False, True):
            with GateViews(model, args.backing, a, b, cache) as view:
                view.switch(key)
                if cache:
                    assert all(torch.equal(m.weight, w) for m,w in zip(modules, reference))
                else:
                    reference = [m.weight.detach().clone() for m in modules]
    assert count_views() == before and fds() == initial_fds
    assert file_sha256(args.backing) == BACKING
    print("PASS 24 gate tensors, restoration, aliases, thread, invalid page size, failed setup and remap, descriptor and mapping cleanup")


if __name__ == "__main__":
    main()
