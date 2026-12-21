#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Drop-in Apple Silicon MLX integration for Disjoint Shifted-PPMI SVD embedding warm-starts.

Demonstrates BOTH verified deployment recipes on MLX (`master_params` fp32 + bf16 compute):
  1. Tied Embeddings (`tie_embeddings=True`): warm-start `master_params["tok_emb"]["weight"]`.
  2. Untied Embeddings (`tie_embeddings=False`, #S-10 recipe):
     warm-start BOTH `tok_emb.weight` AND `lm_head.weight` from the SAME disjoint PPMI `.npy`
     table, and verify `is_muon_param_mlx()` routes both vocab matrices & auxiliary mHC/norm
     weights strictly to AdamW.

Note: Call `embedding_retention_cos0_mlx()` only at validation/eval intervals (not every step)
to avoid unnecessary Metal -> CPU synchronization overhead.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np


def load_ppmi_numpy(path: str | Path, vocab_size: int, d_model: int, target_rms: float = 0.020) -> np.ndarray:
    """Load, validate, and return a float32 `(vocab_size, d_model)` PPMI table with exact per-row RMS."""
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
    return np.ascontiguousarray(arr, dtype=np.float32)


def apply_ppmi_warmstart_mlx(
    master_params: dict[str, Any],
    ppmi_path: str | Path,
    *,
    vocab_size: int,
    d_model: int,
    untied: bool = False,
    target_rms: float = 0.020,
    is_resume: bool = False,
) -> np.ndarray:
    """Warm-start MLX fp32 master params (never overwriting resumed checkpoints); returns unit E0."""
    e0_arr = load_ppmi_numpy(ppmi_path, vocab_size, d_model, target_rms=target_rms)
    e0_unit = e0_arr / np.maximum(np.linalg.norm(e0_arr, axis=1, keepdims=True), 1e-12)

    if not is_resume:
        master_params["tok_emb"]["weight"] = mx.array(e0_arr, dtype=mx.float32)
        if untied:
            if "lm_head" not in master_params or "weight" not in master_params["lm_head"]:
                raise KeyError(
                    "untied=True requires master_params['lm_head']['weight'] so both ends start "
                    "in the same PPMI basis (refusing to silently fall back to input-only init)."
                )
            master_params["lm_head"]["weight"] = mx.array(e0_arr, dtype=mx.float32)

    return e0_unit


def embedding_retention_cos0_mlx(weight: mx.array, e0_unit: np.ndarray) -> float:
    """Mean row-wise cosine similarity vs. step-0 PPMI basis (call at eval intervals, not every step)."""
    cur = np.asarray(weight, dtype=np.float32)
    cur_unit = cur / np.maximum(np.linalg.norm(cur, axis=1, keepdims=True), 1e-12)
    return float(np.mean(np.sum(cur_unit * e0_unit, axis=1)))


def is_muon_param_mlx(key: str, arr: mx.array) -> bool:
    """Guardrail matching our MLX Muon router: 2D hidden `layers.*` / `model.layers.*` matrices only.

    Explicitly keeps `tok_emb`, `embed_tokens`, `lm_head`, norms, and auxiliary mHC/gate routing
    matrices on AdamW.
    """
    if arr.ndim != 2:
        return False
    in_layers = key.startswith("layers.") or key.startswith("model.layers.")
    if not in_layers:
        return False
    excluded = (".hc_attn.", ".hc_ffn.", "tok_emb", "embed_tokens", "lm_head", "norm")
    if any(tok in key for tok in excluded):
        return False
    if key.endswith(".attn.g_proj.weight") and arr.shape[0] < arr.shape[1]:
        return False
    return True


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        V, D = 256, 32
        rng = np.random.default_rng(42)
        raw = rng.standard_normal((V, D), dtype=np.float32)
        raw = (raw / np.linalg.norm(raw, axis=1, keepdims=True)) * np.float32(0.020 * np.sqrt(D))
        npy = Path(td) / "toy_ppmi.npy"
        np.save(npy, raw)

        # 1. Tied + untied + strict missing lm_head KeyError check
        params_tied = {"tok_emb": {"weight": mx.zeros((V, D), dtype=mx.float32)}}
        e0 = apply_ppmi_warmstart_mlx(params_tied, npy, vocab_size=V, d_model=D, untied=False)
        assert abs(embedding_retention_cos0_mlx(params_tied["tok_emb"]["weight"], e0) - 1.0) < 1e-6

        try:
            apply_ppmi_warmstart_mlx(params_tied, npy, vocab_size=V, d_model=D, untied=True)
            raise AssertionError("Expected KeyError when untied=True and lm_head is absent!")
        except KeyError:
            pass

        params_untied = {
            "tok_emb": {"weight": mx.zeros((V, D), dtype=mx.float32)},
            "lm_head": {"weight": mx.zeros((V, D), dtype=mx.float32)},
        }
        e0_u = apply_ppmi_warmstart_mlx(params_untied, npy, vocab_size=V, d_model=D, untied=True)
        assert abs(embedding_retention_cos0_mlx(params_untied["tok_emb"]["weight"], e0_u) - 1.0) < 1e-6
        assert abs(embedding_retention_cos0_mlx(params_untied["lm_head"]["weight"], e0_u) - 1.0) < 1e-6

        # 2. Muon router alignment checks
        w2d = mx.zeros((D, D), dtype=mx.float32)
        assert is_muon_param_mlx("layers.0.attn.qkv_proj.weight", w2d) is True
        assert is_muon_param_mlx("model.layers.0.attn.wq.weight", w2d) is True
        assert is_muon_param_mlx("layers.0.hc_attn.phi.weight", w2d) is False
        assert is_muon_param_mlx("tok_emb.weight", mx.zeros((V, D))) is False
        assert is_muon_param_mlx("lm_head.weight", mx.zeros((V, D))) is False
        print("MLX tied, untied, strict KeyError & Muon guardrail smoke test PASSED!")
