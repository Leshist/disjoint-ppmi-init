#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fast (<3s) standalone unit tests for `build_ppmi_emb.py` on synthetic binary shards."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from build_ppmi_emb import build_ppmi_embeddings, resolve_shard_paths, validate_build_params


def _make_synthetic_corpus(n_tokens: int = 80_000, seed: int = 123) -> np.ndarray:
    """Create a synthetic corpus with distinct topic segments + unseen dead IDs.

    Topic A: tokens {0..15} appear in coherent 24-token sentences.
    Topic B: tokens {16..31} appear in coherent 24-token sentences.
    Background: tokens {32..229} fill neutral separator segments.
    Dead/unseen: tokens {230..255} never appear in the stream (tests fallback!).
    """
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    total = 0
    while total < n_tokens:
        r = rng.random()
        seg_len = min(24, n_tokens - total)
        if r < 0.35:
            chunks.append(rng.integers(0, 16, size=seg_len, dtype=np.uint16))
        elif r < 0.70:
            chunks.append(rng.integers(16, 32, size=seg_len, dtype=np.uint16))
        else:
            chunks.append(rng.integers(32, 230, size=seg_len, dtype=np.uint16))
        total += seg_len
    return np.concatenate(chunks)


def _assert_raises_value_error(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError from {fn.__name__}({args}, {kwargs})")


def test_determinism_rms_fallback_guards_and_semantics() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        toks = _make_synthetic_corpus()
        s0 = tmp / "train_00000.bin"
        s1 = tmp / "train_00001.bin"
        toks[:40_000].tofile(s0)
        toks[40_000:].tofile(s1)

        E1, meta1 = build_ppmi_embeddings(
            [s0, s1],
            vocab_size=256,
            dim=32,
            max_tokens=80_000,
            window=5,
            shift=1.0,
            power=0.5,
            target_rms=0.020,
            oversampling=8,
            n_iter=3,
            chunk_tokens=20_000,
            dtype="uint16",
            seed=42,
            verbose=False,
        )
        E2, _ = build_ppmi_embeddings(
            [s0, s1],
            vocab_size=256,
            dim=32,
            max_tokens=80_000,
            window=5,
            shift=1.0,
            power=0.5,
            target_rms=0.020,
            oversampling=8,
            n_iter=3,
            chunk_tokens=20_000,
            dtype="uint16",
            seed=42,
            verbose=False,
        )

        # 1. Exact shape, dtype, finiteness & bit-exact determinism
        assert E1.shape == (256, 32)
        assert E1.dtype == np.float32
        assert np.all(np.isfinite(E1))
        assert np.array_equal(E1, E2), "Expected bit-exact deterministic output for identical seed!"

        # 2. Exact per-row RMS == 0.020 to < 1e-5
        row_rms = np.sqrt(np.mean(E1.astype(np.float64) ** 2, axis=1))
        max_rms_err = float(np.max(np.abs(row_rms - 0.020)))
        assert max_rms_err < 1e-5, f"Row RMS drift {max_rms_err} >= 1e-5"

        # 3. Dead/unseen rows (230..255) received deterministic finite fallback vectors
        assert meta1["dead_fallback_rows"] == 26, f"Expected 26 dead rows, got {meta1['dead_fallback_rows']}"
        dead_rms = np.sqrt(np.mean(E1[230:].astype(np.float64) ** 2, axis=1))
        assert float(np.max(np.abs(dead_rms - 0.020))) < 1e-5

        # 4. Semantic geometry: within-topic cosine >> cross-topic cosine
        U = E1 / np.linalg.norm(E1, axis=1, keepdims=True)
        sim_a = U[0:16] @ U[0:16].T
        sim_b = U[16:32] @ U[16:32].T
        mask_off = ~np.eye(16, dtype=bool)
        within_a = float(np.mean(sim_a[mask_off]))
        within_b = float(np.mean(sim_b[mask_off]))
        cross_ab = float(np.mean(U[0:16] @ U[16:32].T))
        assert within_a > cross_ab + 0.50, f"Weak Topic A geometry: within={within_a:.3f}, cross={cross_ab:.3f}"
        assert within_b > cross_ab + 0.50, f"Weak Topic B geometry: within={within_b:.3f}, cross={cross_ab:.3f}"

        # 5. Path-boundary leakage guard (M8): refuse val/dev/test splits, accept medieval/interval/test_run!
        val_dir = tmp / "data" / "val"
        val_dir.mkdir(parents=True)
        val_nested = val_dir / "shard_000.bin"
        test_run_dir = tmp / "test_run"
        test_run_dir.mkdir()
        test_run_train = test_run_dir / "train_000.bin"
        dev_ancestor_dir = tmp / "dev" / "shards"
        dev_ancestor_dir.mkdir(parents=True)
        dev_ancestor_train = dev_ancestor_dir / "train_000.bin"
        dev_file = tmp / "dev_000.bin"
        test_file = tmp / "test_000.bin"
        med_file = tmp / "medieval_train_000.bin"
        int_file = tmp / "interval_000.bin"
        for p in (val_nested, test_run_train, dev_ancestor_train, dev_file, test_file, med_file, int_file):
            toks[:200].tofile(p)

        _assert_raises_value_error(resolve_shard_paths, str(val_nested))
        _assert_raises_value_error(resolve_shard_paths, str(dev_file))
        _assert_raises_value_error(resolve_shard_paths, str(test_file))
        assert len(resolve_shard_paths(str(val_nested), allow_val_substring=True)) == 1
        assert len(resolve_shard_paths(f"{med_file},{int_file},{test_run_train},{dev_ancestor_train}")) == 4

        # 6. CLI & memory validation guards (M8) + empty-file handling
        empty_file = tmp / "train_empty.bin"
        empty_file.write_bytes(b"")
        _assert_raises_value_error(
            build_ppmi_embeddings, [empty_file], vocab_size=256, dim=32, max_tokens=100, verbose=False
        )
        _assert_raises_value_error(
            validate_build_params,
            vocab_size=100_000, dim=32, max_tokens=1000, window=5, shift=1.0,
            target_rms=0.02, chunk_tokens=1000, dtype="uint16",
        )
        _assert_raises_value_error(
            validate_build_params,
            vocab_size=128_000, dim=32, max_tokens=1000, window=5, shift=1.0,
            target_rms=0.02, chunk_tokens=1000, dtype="uint32", allow_large_dense=False,
        )
        _assert_raises_value_error(
            validate_build_params,
            vocab_size=256, dim=32, max_tokens=1000, window=0, shift=1.0,
            target_rms=0.02, chunk_tokens=1000, dtype="uint16",
        )
        _assert_raises_value_error(
            validate_build_params,
            vocab_size=256, dim=32, max_tokens=1000, window=5, shift=0.0,
            target_rms=0.02, chunk_tokens=1000, dtype="uint16",
        )

        # 7. CLI + uint32 + multi-file glob support + automatic <out>_meta.json + timing keys
        toks[:40_000].astype(np.uint32).tofile(tmp / "train_u32_000.bin")
        toks[40_000:].astype(np.uint32).tofile(tmp / "train_u32_001.bin")
        out_npy = tmp / "ppmi_out.npy"
        script = Path(__file__).resolve().parent / "build_ppmi_emb.py"
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--shards",
                str(tmp / "train_u32_*.bin"),
                "--dtype",
                "uint32",
                "--vocab-size",
                "256",
                "--dim",
                "32",
                "--max-tokens",
                "80000",
                "--chunk-tokens",
                "20000",
                "--oversampling",
                "8",
                "--n-iter",
                "3",
                "--out",
                str(out_npy),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert out_npy.exists()
        meta_json = tmp / "ppmi_out_meta.json"
        assert meta_json.exists()
        loaded = np.load(out_npy)
        assert np.array_equal(loaded, E1), "uint32 CLI output diverged from uint16 API output!"
        m_cli = json.loads(meta_json.read_text(encoding="utf-8"))
        assert m_cli["dtype"] == "uint32" and m_cli["tokens_read"] == 80_000
        assert "build_core_total" in m_cli["timing_s"] and "diagnostics" in m_cli["timing_s"]
        print(
            f"ALL TESTS PASSED! within_A={within_a:.3f} within_B={within_b:.3f} cross_AB={cross_ab:.3f} "
            f"max_rms_err={max_rms_err:.2e} dead_rows={meta1['dead_fallback_rows']}"
        )


if __name__ == "__main__":
    test_determinism_rms_fallback_guards_and_semantics()
