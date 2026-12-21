#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Drop-in PyTorch integration for Disjoint Shifted-PPMI SVD embedding warm-starts.

Demonstrates BOTH verified deployment recipes:
  1. Tied Embeddings (`tok_emb.weight == lm_head.weight`): warm-start `tok_emb.weight`.
  2. Untied Embeddings (`>1B` frontier style — #S-10 recipe):
     warm-start BOTH `tok_emb.weight` AND `lm_head.weight` from the SAME disjoint PPMI `.npy`
     table so both ends share a coherent semantic basis, and route BOTH vocab matrices
     strictly to AdamW (never Muon Newton-Schulz!).

Note: Call `embedding_retention_cos0()` only at validation/eval intervals (not every step)
to avoid unnecessary GPU/MPS -> CPU synchronization overhead.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_VOCAB_AND_AUX_SUBSTRINGS = (
    "tok_emb",
    "embed_tokens",
    "embed_out",
    "wte",
    "wpe",
    "shared",
    "lm_head",
    "hc_attn",
    "hc_ffn",
    "router",
    "moe_gate",
    ".g_proj.",
)
_BLOCK_PATTERNS = (".layers.", ".blocks.", ".h.")


def load_ppmi_table(path: str | Path, vocab_size: int, d_model: int, target_rms: float = 0.020) -> torch.Tensor:
    """Load, validate, and return a float32 `(vocab_size, d_model)` PPMI tensor with exact per-row RMS."""
    if target_rms <= 0.0:
        raise ValueError(f"target_rms must be > 0, got {target_rms}")
    arr = np.asarray(np.load(path), dtype=np.float32)
    if tuple(arr.shape) != (vocab_size, d_model):
        raise ValueError(f"PPMI shape {tuple(arr.shape)} != expected {(vocab_size, d_model)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values found in {path}")
    row_rms = np.sqrt(np.mean(arr.astype(np.float64) ** 2, axis=1, keepdims=True))
    if np.any(np.abs(row_rms - target_rms) > 1e-3 * target_rms):
        target_norm = float(target_rms * math.sqrt(d_model))
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        arr = (arr / np.maximum(norms, 1e-12)) * np.float32(target_norm)
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


@torch.no_grad()
def apply_ppmi_warmstart_pytorch(
    tok_emb: nn.Embedding,
    ppmi_path: str | Path,
    lm_head: nn.Linear | None = None,
    target_rms: float = 0.020,
    is_resume: bool = False,
) -> torch.Tensor:
    """Initialize `tok_emb` (and distinct untied `lm_head`) in-place; returns CPU unit-norm E0.

    When `is_resume=True`, weights are preserved untouched while still returning `e0_unit`
    for `embedding_retention_cos0()` tracking.
    """
    vocab_size, d_model = tok_emb.weight.shape
    table = load_ppmi_table(ppmi_path, vocab_size, d_model, target_rms=target_rms)
    if not is_resume:
        tok_emb.weight.copy_(table.to(device=tok_emb.weight.device, dtype=tok_emb.weight.dtype))

        if lm_head is not None:
            is_distinct = lm_head.weight is not tok_emb.weight
            if is_distinct and lm_head.weight.data_ptr() != 0 and tok_emb.weight.data_ptr() != 0:
                is_distinct = lm_head.weight.data_ptr() != tok_emb.weight.data_ptr()
            if is_distinct:
                if tuple(lm_head.weight.shape) != (vocab_size, d_model):
                    raise ValueError(
                        f"Untied lm_head.weight shape {tuple(lm_head.weight.shape)} != expected {(vocab_size, d_model)}"
                    )
                lm_head.weight.copy_(table.to(device=lm_head.weight.device, dtype=lm_head.weight.dtype))

    return table / table.norm(dim=1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def embedding_retention_cos0(weight: torch.Tensor, e0_unit: torch.Tensor) -> float:
    """Mean row-wise cosine similarity vs. step-0 PPMI basis (call at eval intervals, not every step)."""
    w = weight.detach().float().cpu()
    e0 = e0_unit.detach().float().cpu()
    w_unit = w / w.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return float((w_unit * e0).sum(dim=1).mean().item())


def split_muon_and_adamw_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Route 2D hidden Transformer block matrices to Muon, and BOTH `tok_emb` & `lm_head` to AdamW."""
    muon_params, adamw_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        padded = f".{name}."
        is_top_level_output = (
            name == "output.weight"
            or name.startswith("output.")
            or name == "model.output.weight"
        )
        is_excluded = is_top_level_output or any(sub in padded for sub in _VOCAB_AND_AUX_SUBSTRINGS)
        is_block = any(pat in padded for pat in _BLOCK_PATTERNS)
        if p.ndim == 2 and is_block and not is_excluded:
            muon_params.append(p)
        else:
            adamw_params.append(p)
    if len(muon_params) == 0:
        warnings.warn(
            "split_muon_and_adamw_params() matched 0 Muon parameters (all params routed to AdamW); "
            "verify your block module names contain 'layers', 'blocks', or 'h'.",
            UserWarning,
            stacklevel=2,
        )
    return muon_params, adamw_params


if __name__ == "__main__":
    import tempfile

    class TinyToyLM(nn.Module):
        def __init__(self, V: int, D: int, tied: bool) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(V, D)
            self.layers = nn.ModuleList([nn.Linear(D, D, bias=False)])
            self.lm_head = nn.Linear(D, V, bias=False)
            if tied:
                self.lm_head.weight = self.tok_emb.weight

    with tempfile.TemporaryDirectory() as td:
        V, D = 256, 32
        rng = np.random.default_rng(42)
        raw = rng.standard_normal((V, D), dtype=np.float32)
        raw = (raw / np.linalg.norm(raw, axis=1, keepdims=True)) * np.float32(0.020 * np.sqrt(D))
        npy = Path(td) / "toy_ppmi.npy"
        np.save(npy, raw)

        # 1. Tied smoke test + resume preservation check
        m_tied = TinyToyLM(V, D, tied=True)
        e0 = apply_ppmi_warmstart_pytorch(m_tied.tok_emb, npy, m_tied.lm_head)
        assert abs(embedding_retention_cos0(m_tied.tok_emb.weight, e0) - 1.0) < 1e-6
        with torch.no_grad():
            m_tied.tok_emb.weight.mul_(2.0)
        apply_ppmi_warmstart_pytorch(m_tied.tok_emb, npy, m_tied.lm_head, is_resume=True)
        assert abs(float(m_tied.tok_emb.weight.pow(2).mean().sqrt().item()) - 0.040) < 1e-5

        # 2. Untied smoke test + Muon/AdamW guardrail check
        m_untied = TinyToyLM(V, D, tied=False)
        e0_u = apply_ppmi_warmstart_pytorch(m_untied.tok_emb, npy, m_untied.lm_head)
        assert abs(embedding_retention_cos0(m_untied.tok_emb.weight, e0_u) - 1.0) < 1e-6
        assert abs(embedding_retention_cos0(m_untied.lm_head.weight, e0_u) - 1.0) < 1e-6
        muon_p, adamw_p = split_muon_and_adamw_params(m_untied)
        assert sum(p.numel() for p in muon_p) == D * D
        assert sum(p.numel() for p in adamw_p) == 2 * V * D

        # 3. FakeLlama SwiGLU gate_proj / attn.output_proj Muon routing regression test
        class FakeLlamaBlock(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.attn = nn.Module()
                self.attn.output_proj = nn.Linear(d, d, bias=False)
                self.attn.g_proj = nn.Linear(d, 4, bias=False)
                self.mlp = nn.Module()
                self.mlp.gate_proj = nn.Linear(d, 2 * d, bias=False)
                self.mlp.up_proj = nn.Linear(d, 2 * d, bias=False)
                self.mlp.down_proj = nn.Linear(2 * d, d, bias=False)

        class FakeLlama(nn.Module):
            def __init__(self, v: int, d: int) -> None:
                super().__init__()
                self.tok_emb = nn.Embedding(v, d)
                self.layers = nn.ModuleList([FakeLlamaBlock(d)])
                self.lm_head = nn.Linear(d, v, bias=False)
                self.output = nn.Linear(d, v, bias=False)

        fl = FakeLlama(V, D)
        fl_muon, fl_adamw = split_muon_and_adamw_params(fl)
        muon_ids = {id(p) for p in fl_muon}
        adamw_ids = {id(p) for p in fl_adamw}
        for p in (
            fl.layers[0].mlp.gate_proj.weight,
            fl.layers[0].mlp.up_proj.weight,
            fl.layers[0].mlp.down_proj.weight,
            fl.layers[0].attn.output_proj.weight,
        ):
            assert id(p) in muon_ids, "Expected SwiGLU / attn.output_proj matrix in Muon group!"
        for p in (
            fl.tok_emb.weight,
            fl.lm_head.weight,
            fl.output.weight,
            fl.layers[0].attn.g_proj.weight,
        ):
            assert id(p) in adamw_ids, "Expected vocab / top-level output / g_proj matrix in AdamW group!"
        print("PyTorch tied, untied, resume & FakeLlama Muon/AdamW guardrail smoke test PASSED!")
