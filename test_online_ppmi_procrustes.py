#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fast (<2s) standalone CPU unit tests for `online_ppmi_procrustes.py`."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from online_ppmi_procrustes import (
    OnlineProcrustesPPMI,
    apply_online_ppmi_swap,
    smet_lr_multiplier,
)


def _make_structured_stream(
    vocab_size: int = 256,
    active_vocab: int = 220,
    n_seqs: int = 16,
    seq_len: int = 256,
    seed: int = 7,
) -> torch.Tensor:
    """Create a Zipf-like multi-topic stream leaving IDs [active_vocab..vocab_size-1] unseen."""
    g = torch.Generator().manual_seed(seed)
    out = torch.empty((n_seqs, seq_len), dtype=torch.int64)
    for b in range(n_seqs):
        for pos in range(0, seq_len, 16):
            r = int(torch.randint(0, 10, (1,), generator=g).item())
            if r < 4:
                # High-frequency head cluster {0..15}
                seg = torch.randint(0, 16, (16,), generator=g)
            elif r < 8:
                # Second cluster {16..39}
                seg = torch.randint(16, 40, (16,), generator=g)
            else:
                # Rare tail {40..active_vocab-1}
                seg = torch.randint(40, active_vocab, (16,), generator=g)
            out[b, pos : pos + 16] = seg
    return out


def test_dead_mask_qr_noise_preservation() -> None:
    """Regression test: unseen zero-count rows must be preserved bit-identically despite FP32 QR noise."""
    V, D = 256, 32
    toks = _make_structured_stream(vocab_size=V, active_vocab=220)
    acc = OnlineProcrustesPPMI(vocab_size=V, window=5, device="cpu")
    acc.accumulate_batch(toks)
    E_unit, dead_mask, tok_counts, meta = acc.build_ppmi_unit_and_counts(
        dim=D, shift=1.0, power=0.5, oversampling=8, n_iter=2, seed=42
    )
    assert acc.C_flat is None, "C_flat must be freed immediately after build"
    assert int(dead_mask[220:].sum().item()) == 36, "All 36 unseen IDs must be masked dead"
    assert meta["dead_rows"] >= 36
    assert torch.all(E_unit[dead_mask] == 0.0), "Dead rows in E_unit must be exact zeros"

    g = torch.Generator().manual_seed(123)
    W = torch.randn((V, D), generator=g, dtype=torch.float32) * 0.02
    for w_mode in ("none", "sqrt_count", "top2048"):
        for s_mode in ("global", "row"):
            W_new, st = OnlineProcrustesPPMI.procrustes_align_weight(
                E_unit, W, dead_mask, tok_counts, alpha=1.0, weight_mode=w_mode, scale_mode=s_mode
            )
            assert torch.equal(W_new[dead_mask], W[dead_mask]), (
                f"Dead rows mutated for weight_mode={w_mode}, scale_mode={s_mode}!"
            )
            assert st["dead_preserved"] == int(dead_mask.sum().item())


def test_sqrt_count_beats_unweighted_when_rare_rows_noisy() -> None:
    """Verify sqrt_count Procrustes recovers the true rotation of frequent tokens despite noisy rare rows."""
    V, D = 256, 32
    g = torch.Generator().manual_seed(99)
    E_unit = F.normalize(torch.randn((V, D), generator=g), dim=1)
    # True orthogonal rotation applied to frequent head tokens (0..31); rare tokens (32..255) are pure noise
    Q_true, _ = torch.linalg.qr(torch.randn((D, D), generator=g))
    W_curr = torch.randn((V, D), generator=g) * 0.02
    W_curr[:32] = (E_unit[:32] @ Q_true) * (0.02 * (D**0.5))

    tok_counts = torch.full((V,), 1.0, dtype=torch.float64)
    tok_counts[:32] = 10_000.0
    dead_mask = torch.zeros(V, dtype=torch.bool)

    W_unw, _ = OnlineProcrustesPPMI.procrustes_align_weight(
        E_unit, W_curr, dead_mask, tok_counts, alpha=1.0, weight_mode="none", scale_mode="global"
    )
    W_sq, _ = OnlineProcrustesPPMI.procrustes_align_weight(
        E_unit, W_curr, dead_mask, tok_counts, alpha=1.0, weight_mode="sqrt_count", scale_mode="global"
    )
    cos_unw = float((F.normalize(W_unw[:32], dim=1) * F.normalize(W_curr[:32], dim=1)).sum(dim=1).mean())
    cos_sq = float((F.normalize(W_sq[:32], dim=1) * F.normalize(W_curr[:32], dim=1)).sum(dim=1).mean())
    assert cos_sq > 0.99 and cos_sq > cos_unw + 0.15, (
        f"Expected sqrt_count ({cos_sq:.4f}) >> unweighted ({cos_unw:.4f}) on frequent tokens!"
    )


def test_tied_untied_swap_rng_and_smet_schedule() -> None:
    """Verify tied vs untied swap parity, AdamW moment reset, C_flat cleanup, and global RNG invariance."""
    V, D = 256, 32
    toks = _make_structured_stream(vocab_size=V, active_vocab=220)

    # 1. Tied model (lm_head shares embed.weight)
    torch.manual_seed(11)
    emb_t = nn.Embedding(V, D)
    head_t = nn.Linear(D, V, bias=False)
    head_t.weight = emb_t.weight
    opt_t = torch.optim.AdamW([emb_t.weight], lr=1e-3)
    (emb_t(toks[:, :8]).sum() * 1e-4).backward()
    opt_t.step()
    opt_t.zero_grad()

    dead_t0 = emb_t.weight[220:].detach().clone()
    rng_before = torch.get_rng_state()
    acc_t = OnlineProcrustesPPMI(vocab_size=V, window=5, device="cpu")
    acc_t.accumulate_batch(toks)
    rep_t = apply_online_ppmi_swap(
        acc_t, emb_t.weight, head_t.weight, optimizers=opt_t, oversampling=8, n_iter=2
    )
    assert rep_t["tied"] is True and rep_t["head"] is None
    assert acc_t.C_flat is None
    assert torch.equal(torch.get_rng_state(), rng_before), "Global RNG changed during tied swap!"
    assert torch.equal(emb_t.weight[220:], dead_t0)
    assert rep_t["opt_states_reset"] == 1
    assert torch.all(opt_t.state[emb_t.weight]["exp_avg"] == 0)
    assert torch.all(opt_t.state[emb_t.weight]["exp_avg_sq"] == 0)

    # 2. Untied model with identical initial weights -> embed swap must match tied swap bit-exact
    torch.manual_seed(11)
    emb_u = nn.Embedding(V, D)
    head_u = nn.Linear(D, V, bias=False)
    opt_u = torch.optim.AdamW([emb_u.weight, head_u.weight], lr=1e-3)
    (emb_u(toks[:, :8]).sum() + head_u.weight.sum()).mul(1e-4).backward()
    opt_u.step()
    opt_u.zero_grad()

    dead_h0 = head_u.weight[220:].detach().clone()
    rng_before_u = torch.get_rng_state()
    acc_u = OnlineProcrustesPPMI(vocab_size=V, window=5, device="cpu")
    acc_u.accumulate_batch(toks)
    rep_u = apply_online_ppmi_swap(
        acc_u, emb_u.weight, head_u.weight, optimizers=opt_u, oversampling=8, n_iter=2
    )
    assert rep_u["tied"] is False and rep_u["head"] is not None
    assert acc_u.C_flat is None
    assert torch.equal(torch.get_rng_state(), rng_before_u), "Global RNG changed during untied swap!"
    assert torch.equal(head_u.weight[220:], dead_h0)
    assert rep_u["opt_states_reset"] == 2
    assert torch.allclose(emb_u.weight, emb_t.weight, atol=1e-6), "Untied embed diverged from tied!"

    # 3. SMET 10-step linear warm-in curve (0.1 -> 1.0 over steps 40..49)
    assert smet_lr_multiplier(0, 40, 10) == 1.0
    assert smet_lr_multiplier(39, 40, 10) == 1.0
    for k in range(10):
        expected = (k + 1) / 10.0
        assert abs(smet_lr_multiplier(40 + k, 40, 10) - expected) < 1e-12
    assert smet_lr_multiplier(50, 40, 10) == 1.0
    assert smet_lr_multiplier(40, 0, 10) == 1.0


def test_cross_device_and_dtype_preservation() -> None:
    """Verify CPU accumulator + bfloat16/float16 (and MPS/CUDA when available) weights work cleanly."""
    V, D = 128, 16
    toks = _make_structured_stream(vocab_size=V, active_vocab=110, n_seqs=8, seq_len=128)
    acc = OnlineProcrustesPPMI(vocab_size=V, window=5, device="cpu")
    acc.accumulate_batch(toks)
    E_unit, dead_mask, tok_counts, _ = acc.build_ppmi_unit_and_counts(dim=D, oversampling=4, n_iter=2)
    target_dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        W = (torch.randn((V, D)) * 0.02).to(device=target_dev, dtype=dt)
        W_new, st = OnlineProcrustesPPMI.procrustes_align_weight(E_unit, W, dead_mask, tok_counts)
        assert W_new.device == W.device and W_new.dtype == W.dtype
        assert torch.equal(W_new[dead_mask.to(target_dev)], W[dead_mask.to(target_dev)])
        assert st["dead_preserved"] == int(dead_mask.sum().item())


def main() -> None:
    test_dead_mask_qr_noise_preservation()
    test_sqrt_count_beats_unweighted_when_rare_rows_noisy()
    test_tied_untied_swap_rng_and_smet_schedule()
    test_cross_device_and_dtype_preservation()
    print("ALL ONLINE PROCRUSTES PPMI UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
