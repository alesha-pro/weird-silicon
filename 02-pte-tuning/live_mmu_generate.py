#!/usr/bin/env python3
"""Read-only Qwen3-8B BF16 gate views on Linux CPUs with 4 KiB pages.

By default, remap one region on every switch. With --cached-views, prepare
the multiple mappings illustrated in the upstream demo once, then rebind
eight PyTorch parameters between synchronous requests.
"""
import argparse
import ctypes
import hashlib
import json
import time
import os
import threading
import weakref
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
LIB_PATH = str(BASE_DIR / "libpte_mmu.so")
LAYER_BYTES = 12288 * 4096 * 2  # 100,663,296 bytes = 96 MiB = 24,576 4-KiB pages
LAYERS = [12, 15, 18, 21, 24, 27, 30, 33]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_smaps_summary() -> dict:
    out = {}
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
        for k in ("Rss", "Pss", "Shared_Clean", "Private_Clean", "Private_Dirty", "Anonymous"):
            if line.startswith(k + ":"):
                out[k] = int(line.split()[1])
    return out


def load_mmu(cached):
    lib = ctypes.CDLL(LIB_PATH)
    ptr, size, fd, path = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_char_p
    lib.pte_open_ro.argtypes = [path, ctypes.POINTER(size)]
    lib.pte_open_ro.restype = fd
    lib.pte_mmap_base.argtypes = [fd, size]
    lib.pte_mmap_base.restype = ptr
    if cached:
        lib.pte_map_adapter.argtypes = [fd, size, path, ctypes.POINTER(ctypes.c_int)]
        lib.pte_map_adapter.restype = ptr
    lib.pte_reset_base.argtypes = [ptr, fd, size]
    lib.pte_apply_file.argtypes = [ptr, fd, size, path]
    lib.pte_munmap.argtypes = [ptr, size]
    lib.pte_close.argtypes = [fd]
    return lib


def gate_parameters(lib, address):
    # torch.frombuffer retains the exporting object until the last storage
    # alias disappears, even if a caller retains a detached tensor after exit.
    size = LAYER_BYTES * len(LAYERS)
    try:
        owner = (ctypes.c_ubyte * size).from_address(address)
        cleanup = weakref.finalize(owner, lib.pte_munmap, address, size)
    except BaseException:
        lib.pte_munmap(address, size)
        raise
    cleanup.atexit = False  # process teardown reclaims any surviving mappings
    weights = torch.frombuffer(memoryview(owner).toreadonly(), dtype=torch.bfloat16)
    if weights.data_ptr() != address:
        raise RuntimeError("expected zero-copy gate weights")
    return tuple(torch.nn.Parameter(w, requires_grad=False)
                 for w in weights.view(len(LAYERS), 12288, 4096).unbind())


class GateViews:
    """Exclusive CPU inference only. Switch between requests with no live KV cache.

    Use a single owning Python thread, with no overlapping forwards, model
    mutation, training, compilation or writes through weight aliases. Intra-op
    CPU workers may be used inside each synchronous request.
    """
    def __init__(self, model, backing, adapter_a, adapter_b, cached=False):
        self.modules = [model.model.layers[i].mlp.gate_proj for i in LAYERS]
        self.backing = os.fsencode(backing)
        self.paths = {"sql": os.fsencode(adapter_a), "math": os.fsencode(adapter_b)}
        self.cached = cached
        self.lib = load_mmu(cached)
        self.views = {}
        self.prepared = {}
        self.fd = -1
        self.original = None

    def __enter__(self):
        if self.fd != -1:
            raise RuntimeError("gate views are already active")
        if os.sysconf("SC_PAGE_SIZE") != 4096:
            raise RuntimeError("PTE adapters require 4096-byte Linux pages")
        self.owner = threading.get_ident()
        size = ctypes.c_size_t()
        self.fd = self.lib.pte_open_ro(self.backing, ctypes.byref(size))
        if self.fd < 0:
            raise OSError("cannot open gate backing file")
        try:
            self.size = size.value
            if self.size != len(LAYERS) * LAYER_BYTES:
                raise ValueError("unexpected backing size")
            self.base = self.lib.pte_mmap_base(self.fd, self.size)
            if not self.base:
                raise OSError("base mapping failed")
            self.views["base"] = gate_parameters(self.lib, self.base)
            for i, module, mapped in zip(LAYERS, self.modules, self.views["base"]):
                w = module.weight
                if w.device.type != "cpu" or w.dtype != torch.bfloat16 or not torch.equal(w, mapped):
                    raise ValueError(f"backing mismatch at layer {i}")
            self.prepared.clear()
            if self.cached:
                for key, path in self.paths.items():
                    count = ctypes.c_int()
                    va = self.lib.pte_map_adapter(self.fd, self.size, path, ctypes.byref(count))
                    if not va:
                        raise OSError(f"{key} mapping failed ({count.value})")
                    self.views[key] = gate_parameters(self.lib, va)
                    self.prepared[key] = count.value
            self.original = tuple(m.weight for m in self.modules)
            self._bind(self.views["base"])
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _bind(self, weights):
        for module, weight in zip(self.modules, weights):
            module.weight = weight

    def switch(self, key):
        if self.fd < 0 or self.owner != threading.get_ident():
            raise RuntimeError("switch only from the active context's owning thread")
        if key != "base" and key not in self.paths:
            raise ValueError(f"unknown view {key}")
        if self.cached:
            self._bind(self.views[key])
            return 0
        if key == "base":
            if self.lib.pte_reset_base(self.base, self.fd, self.size) != 0:
                raise OSError("base reset failed")
            return 0
        count = self.lib.pte_apply_file(self.base, self.fd, self.size, self.paths[key])
        if count <= 0:
            # An adapter may have failed partway through a series of remaps.
            self.switch("base")
            raise OSError(f"{key} remap failed ({count})")
        return count

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.original is not None:
                self._bind(self.original)
        finally:
            self.original = None
            self.views.clear()
            if self.fd >= 0:
                self.lib.pte_close(self.fd)
                self.fd = -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default="Qwen/Qwen3-8B")
    ap.add_argument("--backing", default=str(BASE_DIR / "backing" / "qwen3_8b_wg_8layers.bin"))
    ap.add_argument("--adapter_a", default=str(BASE_DIR / "adapters" / "adapter_sql_json.pte"))
    ap.add_argument("--adapter_b", default=str(BASE_DIR / "adapters" / "adapter_style_math.pte"))
    ap.add_argument("--out_json", default=str(BASE_DIR / "live_mmu_generation.json"))
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--cached-views", action="store_true",
                    help="Prepare base and both adapters once for serial CPU inference")
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    backing_path = Path(args.backing)
    sha_before = file_sha256(backing_path)
    print(f"Backing file SHA-256 before: {sha_before}", flush=True)

    torch.set_num_threads(args.threads)
    print("Loading Qwen3-8B BF16 on CPU...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="cpu",
        local_files_only=True,
    )
    model.eval()
    print(f"Loaded on CPU in {time.time()-t0:.1f}s", flush=True)

    start = time.perf_counter()
    with GateViews(model, backing_path, args.adapter_a, args.adapter_b, args.cached_views) as views:
        setup_ms = (time.perf_counter() - start) * 1000
        run_demo(args, model, tokenizer, views, setup_ms, backing_path, sha_before)


def run_demo(args, model, tokenizer, views, setup_ms, backing_path, sha_before):
    # Prompts: 1 SQL-domain (unseen schema), 1 Math-domain (unseen noun), 1 shared neutral prompt
    prompts = [
        {
            "id": "sql_unseen",
            "prompt": "Task: Find average total_due grouped by plan in invoices, returning the top 15.\nResponse:\n",
        },
        {
            "id": "math_unseen",
            "prompt": "Task: Calculate the total cost of 7 licenses at $120 each plus 10% tax.\nResponse:\n",
        },
        {
            "id": "shared_neutral",
            "prompt": "Task: Compute total weight_kg per carrier in shipments for hub = AMS.\nResponse:\n",
        },
    ]

    @torch.no_grad()
    def run_gen(tag: str):
        outputs = {}
        first_logits = None
        for item in prompts:
            p_ids = tokenizer.encode(item["prompt"], add_special_tokens=False)
            inp = torch.tensor([p_ids], dtype=torch.long)
            if first_logits is None:
                first_logits = model(input_ids=inp, use_cache=False).logits[0, -1, :].float().clone()
            gen = model.generate(
                inp,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            txt = tokenizer.decode(gen[0, len(p_ids):], skip_special_tokens=True).strip()
            outputs[item["id"]] = txt
            print(f"[{tag} | {item['id']}] {txt[:200]}", flush=True)
        return outputs, first_logits

    # 1) Base
    out_base, logits_base = run_gen("BASE")

    # 2) Attach Adapter A via the selected mapping strategy
    t_sw = time.perf_counter()
    remaps_a = views.switch("sql")
    ms_a = (time.perf_counter() - t_sw) * 1000.0
    print(f"Attached Adapter A via Linux MMU ({remaps_a} 4-KiB page remaps) in {ms_a:.3f} ms", flush=True)
    out_a, logits_a = run_gen("ADAPTER_A_SQL")

    # 3) Hot-switch to Adapter B via the selected mapping strategy
    t_sw = time.perf_counter()
    remaps_b = views.switch("math")
    ms_b = (time.perf_counter() - t_sw) * 1000.0
    print(f"Hot-switched to Adapter B via Linux MMU ({remaps_b} 4-KiB page remaps) in {ms_b:.3f} ms", flush=True)
    out_b, logits_b = run_gen("ADAPTER_B_MATH")

    # 4) Restore Base and verify BIT-EXACT logit restoration!
    t_sw = time.perf_counter()
    views.switch("base")
    ms_reset = (time.perf_counter() - t_sw) * 1000.0
    p0 = tokenizer.encode(prompts[0]["prompt"], add_special_tokens=False)
    with torch.no_grad():
        logits_restored = model(input_ids=torch.tensor([p0]), use_cache=False).logits[0, -1, :].float()
    max_restore_diff = float((logits_base - logits_restored).abs().max().item())
    diff_a_vs_base = float((logits_base - logits_a).abs().max().item())
    diff_b_vs_base = float((logits_base - logits_b).abs().max().item())
    print(f"Restored Base in {ms_reset:.3f} ms | max_abs_diff(Base, Restored) = {max_restore_diff} | "
          f"max_diff(A,Base)={diff_a_vs_base:.4f} | max_diff(B,Base)={diff_b_vs_base:.4f}", flush=True)
    assert max_restore_diff == 0.0, "Restored Base logits did not match bitwise!"

    smaps = read_smaps_summary()
    sha_after = file_sha256(backing_path)
    assert sha_before == sha_after, "Backing file SHA-256 changed!"

    res = {
        "backing_file": str(backing_path),
        "backing_bytes": views.size,
        "cached_views": views.cached,
        "setup_ms": setup_ms,
        "setup_remaps": views.prepared,
        "sha256_before": sha_before,
        "sha256_after": sha_after,
        "sha256_unchanged": (sha_before == sha_after),
        "layers_mmu_mapped": LAYERS,
        "adapter_a": {"path": args.adapter_a, "mmu_page_remaps": remaps_a, "attach_ms": round(ms_a, 3)},
        "adapter_b": {"path": args.adapter_b, "mmu_page_remaps": remaps_b, "hot_switch_ms": round(ms_b, 3)},
        "restore_base_ms": round(ms_reset, 3),
        "logit_verification": {
            "max_abs_diff_base_vs_restored": max_restore_diff,
            "max_abs_diff_adapter_a_vs_base": round(diff_a_vs_base, 5),
            "max_abs_diff_adapter_b_vs_base": round(diff_b_vs_base, 5),
        },
        "smaps_rollup_kb": smaps,
        "prompts": prompts,
        "generations": {
            "base": out_base,
            "adapter_a_sql": out_a,
            "adapter_b_math": out_b,
        },
    }
    Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved live MMU generation proof to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
