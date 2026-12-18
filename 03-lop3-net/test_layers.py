"""CPU unit tests for LOP3-NET bit-plane unpacking and branch wiring edge shapes."""
from __future__ import annotations

import numpy as np
import torch

from lop3_net.compiler import _generate_network_body
from lop3_net.layers import MultiBranchLOP3Net, unpack_pred_bits


def _pack_pred_bits(preds: np.ndarray, idx_bits: int) -> np.ndarray:
    n = len(preds)
    w = (n + 31) // 32
    padded = np.zeros(w * 32, dtype=np.uint32)
    padded[:n] = preds.astype(np.uint32)
    words = padded.reshape(w, 32)
    out = np.zeros((idx_bits, w), dtype=np.uint32)
    for k in range(idx_bits):
        for lane in range(32):
            out[k] |= (((words[:, lane] >> k) & 1).astype(np.uint32) << lane)
    return out


def test_unpack_pred_bits_arbitrary_idx_bits() -> None:
    rng = np.random.default_rng(0)
    for num_classes in (2, 3, 4, 8, 10, 16, 17, 20, 100, 256, 300):
        idx_bits = max(1, (num_classes - 1).bit_length())
        n_samples = 75
        preds = rng.integers(0, num_classes, size=n_samples)
        packed = _pack_pred_bits(preds, idx_bits)
        got = unpack_pred_bits(packed, n_samples)
        expected_dtype = np.uint8 if idx_bits <= 8 else np.uint16
        assert got.dtype == expected_dtype, f"num_classes={num_classes}: got dtype {got.dtype}"
        assert np.array_equal(got, preds.astype(expected_dtype)), (
            f"num_classes={num_classes}: unpack mismatch"
        )


def test_direct_input_depth1_mismatched_width() -> None:
    torch.manual_seed(7)
    # width (16) != out_dim (4 * 2 = 8), and width (4) < out_dim (4 * 3 = 12)
    for width, votes in ((16, 2), (4, 3)):
        m = MultiBranchLOP3Net(
            in_dim=32,
            num_classes=4,
            num_branches=2,
            k_in=12,
            width=width,
            depth=1,
            votes_per_class=votes,
            direct_input=True,
            seed=7,
        )
        x = torch.from_numpy(np.random.default_rng(7).integers(0, 2, size=(16, 32), dtype=np.uint8))
        soft = m(x.float(), hard_ste=True)
        disc = m.forward_discrete_votes(x)
        assert soft.shape == (16, 4)
        assert disc.shape == (16, 4)
        assert torch.allclose(soft * m.group_temp, disc.float())
        body, acc_bits, idx_bits = _generate_network_body(m)
        assert idx_bits == 2 and acc_bits == (2 * votes).bit_length() and "lop3.b32" in body


def test_indirect_clamped_k_in() -> None:
    torch.manual_seed(11)
    active_ids = np.arange(10, dtype=np.int64)
    m = MultiBranchLOP3Net(
        in_dim=32,
        num_classes=4,
        num_branches=3,
        k_in=20,
        width=16,
        depth=2,
        votes_per_class=2,
        direct_input=False,
        active_ids=active_ids,
        seed=11,
    )
    x = torch.from_numpy(np.random.default_rng(11).integers(0, 2, size=(16, 32), dtype=np.uint8))
    soft = m(x.float(), hard_ste=True)
    assert m.k_in == 10
    disc = m.forward_discrete_votes(x)
    assert soft.shape == (16, 4)
    assert torch.allclose(soft * m.group_temp, disc.float())


if __name__ == "__main__":
    test_unpack_pred_bits_arbitrary_idx_bits()
    test_direct_input_depth1_mismatched_width()
    test_indirect_clamped_k_in()
    print("ALL 3 TESTS PASSED")
