#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-dependency pure-NumPy builder for Disjoint Shifted-PPMI SVD LLM embedding warm-starts.

Constructs a float32 `(vocab_size, dim)` embedding initialization matrix on CPU in ~28-38 seconds
(0 extra parameters, 0 inference FLOPs, zero teacher model):

  1. Streams strictly *disjoint* training shards (`train_*.bin`, refusing validation/dev/test
     paths via path-boundary regex) up to `--max-tokens` (default: 200M tokens).
  2. Accumulates symmetric harmonic window co-occurrence counts `C_ij += 1/d` for
     `d = 1..window` (default: `window = 5`) in pure NumPy (zero SciPy required).
  3. Computes shifted-PPMI in-place: `max(0, log((C_ij * Z) / (c_i * c_j)) - log(shift))`
     (default: `shift = 1.0`).
  4. Runs Halko-Martinsson-Tropp randomized truncated SVD (`q = 4`, `oversampling = 32`)
     and forms `E = U * S^p` (default: `p = 0.5`).
  5. Replaces unseen/dead rows (`norm < 1e-8`) with deterministic unit Gaussian vectors,
     L2-normalizes every row, and rescales to exact `row_rms == target_rms` (default: `0.020`),
     matching standard `N(0, 0.02)` step-0 logit scale.

Quickstart CLI examples:
  # 30M model (V=32,768, D=384, ~28s CPU on Apple Silicon / modern workstation):
  python build_ppmi_emb.py --shards "data/train_00000.bin,data/train_00001.bin" --vocab-size 32768 --dim 384 --out ppmi_32k_d384.npy

  # 150M model (V=32,768, D=768, ~38s CPU):
  python build_ppmi_emb.py --shards "data/train_*.bin" --max-tokens 200000000 --vocab-size 32768 --dim 768 --out ppmi_32k_d768.npy

  # Optional semantic nearest-neighbor sanity check with a HuggingFace tokenizer.json:
  python build_ppmi_emb.py --shards "data/train_00000.bin,data/train_00001.bin" --vocab-size 32768 --dim 384 --tokenizer tokenizer.json --out ppmi_32k_d384.npy
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Path-boundary guard: refuses val/valid/validation/dev/test segments (e.g. data/val/shard_0.bin,
# dev_000.bin, test-1.bin) while accepting words containing 'val' such as medieval_train_000.bin
# or interval_000.bin.
_FORBIDDEN_SPLIT_RE = re.compile(r"(?:^|[/_.-])(val|valid|validation|dev|test)(?:[/_.-]|\d|$)")
_FORBIDDEN_SPLIT_DIRS = frozenset({"val", "valid", "validation", "dev", "test"})


def _check_not_eval_split(path: Path, allow_val_substring: bool = False) -> None:
    if allow_val_substring:
        return
    parent_name = path.parent.name.lower()
    file_name = path.name.lower()
    if parent_name in _FORBIDDEN_SPLIT_DIRS or _FORBIDDEN_SPLIT_RE.search(file_name):
        raise ValueError(
            f"Refusing potential evaluation/validation split shard to prevent leakage: {path.as_posix()} "
            "(pass --allow-val-substring to override explicitly)"
        )


def resolve_shard_paths(shards_spec: str, *, allow_val_substring: bool = False) -> list[Path]:
    """Expand comma-separated explicit paths and/or glob patterns into sorted train-only shard paths."""
    resolved: list[Path] = []
    seen: set[Path] = set()
    for token in [s.strip() for s in shards_spec.split(",") if s.strip()]:
        if any(ch in token for ch in ("*", "?", "[")):
            matches = sorted(Path(p) for p in glob.glob(token))
            if not matches:
                raise FileNotFoundError(f"Glob pattern matched zero shards: {token}")
        else:
            p = Path(token)
            if not p.exists():
                raise FileNotFoundError(f"Shard file not found: {p}")
            matches = [p]
        for m in matches:
            _check_not_eval_split(m, allow_val_substring=allow_val_substring)
            rp = m.resolve()
            if rp not in seen:
                seen.add(rp)
                resolved.append(m)
    if not resolved:
        raise ValueError("No training shards provided in --shards")
    return resolved


def validate_build_params(
    *,
    vocab_size: int,
    dim: int,
    max_tokens: int,
    window: int,
    shift: float,
    target_rms: float,
    chunk_tokens: int,
    dtype: str,
    allow_large_dense: bool = False,
) -> None:
    """Validate CLI / API arguments up front before allocating the dense V x V matrix."""
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
    if dim <= 0:
        raise ValueError(f"dim must be > 0, got {dim}")
    if dim > vocab_size:
        raise ValueError(f"dim={dim} cannot exceed vocab_size={vocab_size}")
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be > 0, got {max_tokens}")
    if window <= 0:
        raise ValueError(f"window must be > 0, got {window}")
    if shift <= 0.0:
        raise ValueError(f"shift must be > 0.0, got {shift}")
    if target_rms <= 0.0:
        raise ValueError(f"target_rms must be > 0.0, got {target_rms}")
    if chunk_tokens <= 0:
        raise ValueError(f"chunk_tokens must be > 0, got {chunk_tokens}")
    if dtype not in ("uint16", "uint32"):
        raise ValueError(f"dtype must be 'uint16' or 'uint32', got {dtype!r}")
    if dtype == "uint16" and vocab_size > 65_536:
        raise ValueError(
            f"dtype='uint16' cannot represent vocab_size={vocab_size} (> 65,536); use --dtype uint32"
        )

    dense_gb = (vocab_size * vocab_size * 4) / (1024**3)
    if dense_gb > 32.0 and not allow_large_dense:
        raise ValueError(
            f"Dense float32 V x V matrix for vocab_size={vocab_size:,} requires ~{dense_gb:.1f} GiB RAM "
            "(e.g. 128k vocab ~61 GiB, 256k vocab ~244 GiB). Pass --allow-large-dense to proceed, "
            "or use a sparse co-occurrence builder for very large vocabularies."
        )
    if dense_gb > 16.0:
        warnings.warn(
            f"Dense float32 V x V matrix for vocab_size={vocab_size:,} requires ~{dense_gb:.1f} GiB RAM.",
            ResourceWarning,
            stacklevel=2,
        )
    if max_tokens > 1_000_000_000:
        warnings.warn(
            f"Streaming max_tokens={max_tokens:,} (>1B): dense float32 pair counts exceed 2^22 (~4.19M) "
            "on ultra-frequent stop-word pairs where float32 ULP reaches 0.5.",
            RuntimeWarning,
            stacklevel=2,
        )


def load_vocab_maps(tok_path: Path | None) -> tuple[dict[str, int], dict[int, str]]:
    """Read token<->id maps directly from a HuggingFace `tokenizer.json` file."""
    if tok_path is None or not tok_path.exists():
        return {}, {}
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = {}
    if isinstance(data.get("model"), dict) and isinstance(data["model"].get("vocab"), dict):
        vocab.update(data["model"]["vocab"])
    for added in data.get("added_tokens", []):
        if isinstance(added, dict) and "content" in added and "id" in added:
            vocab[added["content"]] = int(added["id"])
    id_to_tok = {v: k for k, v in vocab.items()}
    return vocab, id_to_tok


def _pretty_tok(tok: str) -> str:
    return tok.replace("\u0120", " ").replace("\u2581", " ").replace("\u010a", "\\n")


def accumulate_cooccurrence(
    shard_paths: Sequence[Path],
    max_tokens: int,
    vocab_size: int,
    window: int,
    chunk_tokens: int,
    dtype: str = "uint16",
    allow_val_substring: bool = False,
) -> tuple[np.ndarray, int, list[str]]:
    """Stream raw binary token shards and accumulate directed harmonic counts into C (V, V)."""
    np_dtype = np.uint16 if dtype == "uint16" else np.uint32
    itemsize = np.dtype(np_dtype).itemsize
    use_bitshift = (vocab_size & (vocab_size - 1)) == 0 and vocab_size * vocab_size <= 2**32
    shift_bits = int(math.log2(vocab_size)) if use_bitshift else 0
    key_dtype = np.uint32 if vocab_size * vocab_size <= 2**32 else np.uint64

    C_flat = np.zeros(vocab_size * vocab_size, dtype=np.float32)
    tokens_read = 0
    shards_used: list[str] = []

    for sp in shard_paths:
        _check_not_eval_split(sp, allow_val_substring=allow_val_substring)
        if tokens_read >= max_tokens:
            break
        n_bytes = sp.stat().st_size
        if n_bytes == 0:
            raise ValueError(f"Shard file is empty (0 bytes): {sp.name}")
        if n_bytes % itemsize != 0:
            raise ValueError(
                f"Shard {sp.name} size ({n_bytes} bytes) is not a multiple of {dtype} ({itemsize} bytes)"
            )
        mm = np.memmap(sp, dtype=np_dtype, mode="r")
        take = min(len(mm), max_tokens - tokens_read)
        shards_used.append(f"{sp.name}({take:,})")

        pos = 0
        while pos < take:
            end = min(take, pos + chunk_tokens)
            slice_end = min(take, end + window)
            chunk = np.asarray(mm[pos:slice_end], dtype=key_dtype)
            if len(chunk) > 0 and int(chunk.max()) >= vocab_size:
                raise ValueError(
                    f"Token ID {int(chunk.max())} in {sp.name} exceeds vocab_size={vocab_size}"
                )
            valid_len = end - pos

            for d in range(1, window + 1):
                n_pairs = min(valid_len, len(chunk) - d)
                if n_pairs <= 0:
                    continue
                a = chunk[:n_pairs]
                b = chunk[d : d + n_pairs]
                keys = (a << shift_bits) | b if use_bitshift else (a * key_dtype(vocab_size) + b)
                keys.sort()
                change = np.empty(len(keys), dtype=bool)
                change[0] = True
                change[1:] = keys[1:] != keys[:-1]
                idx = np.flatnonzero(change)
                uniq = keys[idx]
                counts = np.diff(np.append(idx, len(keys))).astype(np.float32)
                C_flat[uniq] += np.float32(1.0 / d) * counts

            pos = end
        tokens_read += take
        del mm

    return C_flat.reshape(vocab_size, vocab_size), tokens_read, shards_used


def symmetrize_inplace(C: np.ndarray, block: int = 2048) -> None:
    """In-place C <- C + C.T in cache-friendly blocks without allocating a duplicate matrix."""
    V = C.shape[0]
    for i0 in range(0, V, block):
        i1 = min(V, i0 + block)
        diag = C[i0:i1, i0:i1]
        C[i0:i1, i0:i1] = diag + diag.T
        for j0 in range(i1, V, block):
            j1 = min(V, j0 + block)
            sym = C[i0:i1, j0:j1] + C[j0:j1, i0:i1].T
            C[i0:i1, j0:j1] = sym
            C[j0:j1, i0:i1] = sym.T


def apply_shifted_ppmi_inplace(C: np.ndarray, shift: float, block: int = 2048) -> tuple[int, float, int]:
    """Convert symmetric co-occurrence matrix C in-place to shifted-PPMI."""
    V = C.shape[0]
    row_sums = C.sum(axis=1, dtype=np.float64)
    Z = float(row_sums.sum())
    if Z <= 0.0:
        raise RuntimeError("Co-occurrence matrix is empty (Z=0)")

    nz_rows = int(np.count_nonzero(row_sums > 0))
    log_Z_minus_shift = float(math.log(Z) - math.log(shift))
    log_c = np.where(row_sums > 0.0, np.log(np.maximum(row_sums, 1e-30)), 0.0).astype(np.float32)

    nnz_ppmi = 0
    for i0 in range(0, V, block):
        i1 = min(V, i0 + block)
        B = C[i0:i1]
        nz = B > 0.0
        vals = np.zeros_like(B, dtype=np.float32)
        np.log(B, out=vals, where=nz)
        vals += np.float32(log_Z_minus_shift)
        vals -= log_c[i0:i1, None]
        vals -= log_c[None, :]
        vals *= nz
        np.maximum(vals, 0.0, out=vals)
        C[i0:i1] = vals
        nnz_ppmi += int(np.count_nonzero(vals > 0.0))

    return nz_rows, Z, nnz_ppmi


def randomized_svd_symmetric(
    A: np.ndarray,
    dim: int,
    oversampling: int,
    n_iter: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Halko-Martinsson-Tropp randomized truncated SVD for a symmetric float32 matrix A."""
    V = A.shape[0]
    if dim > V:
        raise ValueError(f"Requested dim={dim} exceeds vocab_size={V}")
    r = min(V, dim + oversampling)
    rng = np.random.default_rng(seed)
    Omega = rng.standard_normal((V, r), dtype=np.float32)

    Y = A @ Omega
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(n_iter):
        Q, _ = np.linalg.qr(A @ Q, mode="reduced")
        Q, _ = np.linalg.qr(A @ Q, mode="reduced")

    B = (A @ Q).T
    Ub, S, _ = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub[:, :dim]
    return U.astype(np.float32), S[:dim].astype(np.float32)


def _lookup_probe_token(vocab: dict[str, int], word: str) -> tuple[str, int] | None:
    """Resolve a word probe across GPT-2 (`\\u0120`) and SentencePiece (`\\u2581`) prefixes + title-case."""
    candidates = [
        f"\u0120{word}",
        f"\u2581{word}",
        f"\u0120{word.capitalize()}",
        f"\u2581{word.capitalize()}",
        word,
    ]
    for cand in candidates:
        tid = vocab.get(cand)
        if tid is not None:
            return cand, tid
    return None


def build_ppmi_embeddings(
    shard_paths: Sequence[Path],
    *,
    vocab_size: int = 32768,
    dim: int = 384,
    max_tokens: int = 200_000_000,
    window: int = 5,
    shift: float = 1.0,
    power: float = 0.5,
    target_rms: float = 0.020,
    oversampling: int = 32,
    n_iter: int = 4,
    chunk_tokens: int = 10_000_000,
    dtype: str = "uint16",
    seed: int = 42,
    tokenizer_path: Path | None = None,
    allow_val_substring: bool = False,
    allow_large_dense: bool = False,
    verbose: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build exact-RMS shifted-PPMI SVD embeddings and return `(E_float32, metadata_dict)`."""
    validate_build_params(
        vocab_size=vocab_size,
        dim=dim,
        max_tokens=max_tokens,
        window=window,
        shift=shift,
        target_rms=target_rms,
        chunk_tokens=chunk_tokens,
        dtype=dtype,
        allow_large_dense=allow_large_dense,
    )
    t0 = time.perf_counter()
    if verbose:
        print("=" * 78)
        print(
            f"Building Disjoint Shifted-PPMI SVD Embeddings "
            f"(V={vocab_size}, D={dim}, w={window}, k={shift:g}, p={power:g}, dtype={dtype})"
        )
        print(f"Input shards: {len(shard_paths)} | max_tokens={max_tokens:,} | target_rms={target_rms:.6f}")
        print("=" * 78, flush=True)

    t_co = time.perf_counter()
    C, tokens_read, shards_used = accumulate_cooccurrence(
        shard_paths,
        max_tokens=max_tokens,
        vocab_size=vocab_size,
        window=window,
        chunk_tokens=chunk_tokens,
        dtype=dtype,
        allow_val_substring=allow_val_substring,
    )
    dt_co = time.perf_counter() - t_co
    if verbose:
        print(f"[1/4] Co-occurrence streamed {tokens_read:,} tokens from {', '.join(shards_used)} in {dt_co:.2f}s", flush=True)

    t_sym = time.perf_counter()
    symmetrize_inplace(C)
    nz_rows, Z_total, nnz_ppmi = apply_shifted_ppmi_inplace(C, shift=shift)
    dt_ppmi = time.perf_counter() - t_sym
    density = 100.0 * nnz_ppmi / float(vocab_size * vocab_size)
    if verbose:
        print(
            f"[2/4] Symmetrized + Shifted-PPMI in {dt_ppmi:.2f}s | Z={Z_total:,.1f} | "
            f"active_rows={nz_rows:,}/{vocab_size:,} | nnz={nnz_ppmi:,} ({density:.2f}%)",
            flush=True,
        )

    t_svd = time.perf_counter()
    U, S = randomized_svd_symmetric(
        C,
        dim=dim,
        oversampling=oversampling,
        n_iter=n_iter,
        seed=seed,
    )
    dt_svd = time.perf_counter() - t_svd
    del C
    if verbose:
        print(
            f"[3/4] Randomized SVD (r={min(vocab_size, dim + oversampling)}, q={n_iter}) in {dt_svd:.2f}s | "
            f"S[0]={S[0]:.2f}, S[-1]={S[-1]:.2f}",
            flush=True,
        )

    t_post = time.perf_counter()
    # E = U * S^p with deterministic unit-Gaussian fallback on dead/unseen rows
    E = U * (S[None, :] ** np.float32(power))
    raw_norms = np.linalg.norm(E, axis=1)
    dead_mask = raw_norms < 1e-8
    n_dead = int(np.count_nonzero(dead_mask))
    if n_dead > 0:
        rng_dead = np.random.default_rng(seed)
        fill = rng_dead.standard_normal((n_dead, dim), dtype=np.float32)
        fill /= np.maximum(np.linalg.norm(fill, axis=1, keepdims=True), 1e-12)
        E[dead_mask] = fill

    # Strict unit-sphere normalization -> rescale to exact target_rms per row
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    target_norm = float(target_rms * math.sqrt(dim))
    E = np.ascontiguousarray((E / np.maximum(norms, 1e-12)) * np.float32(target_norm), dtype=np.float32)

    if not np.all(np.isfinite(E)):
        raise RuntimeError("Non-finite values detected in constructed embedding matrix!")

    row_rms = np.sqrt(np.mean(E.astype(np.float64) ** 2, axis=1))
    global_rms = float(np.sqrt(np.mean(E.astype(np.float64) ** 2)))
    dt_build_core = time.perf_counter() - t0

    # Diagnostics (stable_rank SVD on final E + optional nearest-neighbor sanity probes)
    t_diag = time.perf_counter()
    sv_e = np.linalg.svd(E, compute_uv=False)
    stable_rank = float(np.sum(sv_e**2) / max(float(sv_e[0] ** 2), 1e-12))

    nn_report: dict[str, list[dict[str, Any]]] = {}
    if tokenizer_path is not None:
        vocab, id_to_tok = load_vocab_maps(tokenizer_path)
        if vocab:
            E_unit = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
            probe_words = ["king", "python", "the", "science", "Paris", "water", "math"]
            if verbose:
                print("\nNearest-Neighbor Semantic Sanity Check (Top-5 Cosine):")
            for word in probe_words:
                found = _lookup_probe_token(vocab, word)
                if found is None:
                    continue
                tok_str, tid = found
                if tid >= vocab_size:
                    continue
                sims = E_unit @ E_unit[tid]
                sims[tid] = -2.0
                k_top = min(5, vocab_size - 1)
                top_ids = np.argpartition(-sims, k_top)[:k_top]
                top_ids = top_ids[np.argsort(-sims[top_ids])]
                neighbors = [
                    {"token": _pretty_tok(id_to_tok.get(int(j), f"<{j}>")), "id": int(j), "cos": round(float(sims[j]), 4)}
                    for j in top_ids
                ]
                nn_report[_pretty_tok(tok_str)] = neighbors
                if verbose:
                    nn_str = ", ".join(f"{n['token']!r} ({n['cos']:.3f})" for n in neighbors)
                    print(f"  {_pretty_tok(tok_str)!r:12s} (id={tid:5d}) -> {nn_str}")

    dt_diag = time.perf_counter() - t_diag
    total_dt = time.perf_counter() - t0
    meta: dict[str, Any] = {
        "tokens_read": tokens_read,
        "shards_used": shards_used,
        "dtype": dtype,
        "vocab_size": vocab_size,
        "dim": dim,
        "window": window,
        "shift": shift,
        "power": power,
        "target_rms": target_rms,
        "oversampling": oversampling,
        "n_iter": n_iter,
        "seed": seed,
        "active_rows": nz_rows,
        "dead_fallback_rows": n_dead,
        "nnz_ppmi": nnz_ppmi,
        "density_pct": round(density, 4),
        "stable_rank": round(stable_rank, 4),
        "singular_values_head": [round(float(x), 4) for x in S[: min(10, len(S))]],
        "singular_value_last": round(float(S[-1]), 4),
        "row_rms_min": round(float(row_rms.min()), 6),
        "row_rms_mean": round(float(row_rms.mean()), 6),
        "row_rms_max": round(float(row_rms.max()), 6),
        "global_rms": round(global_rms, 6),
        "timing_s": {
            "cooccurrence": round(dt_co, 2),
            "ppmi": round(dt_ppmi, 2),
            "svd": round(dt_svd, 2),
            "postprocess": round(dt_build_core - (dt_co + dt_ppmi + dt_svd), 2),
            "build_core_total": round(dt_build_core, 2),
            "diagnostics": round(dt_diag, 2),
            "total": round(total_dt, 2),
        },
        "sanity_neighbors": nn_report,
    }
    return E, meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standalone pure-NumPy builder for Disjoint Shifted-PPMI SVD LLM embedding warm-starts."
    )
    p.add_argument(
        "--shards",
        required=True,
        help="Comma-separated shard paths and/or glob patterns (e.g. 'data/train_00000.bin,data/train_00001.bin').",
    )
    p.add_argument("--out", required=True, help="Output .npy path for float32 (vocab_size, dim) embeddings.")
    p.add_argument("--dtype", choices=["uint16", "uint32"], default="uint16", help="Binary shard token dtype.")
    p.add_argument("--max-tokens", type=int, default=200_000_000, help="Max disjoint train tokens to stream (default 200M).")
    p.add_argument("--vocab-size", type=int, default=32768, help="Tokenizer vocabulary size (default 32768).")
    p.add_argument("--dim", type=int, default=384, help="Model embedding dimension D (default 384).")
    p.add_argument("--window", type=int, default=5, help="Harmonic co-occurrence window size (default 5).")
    p.add_argument("--shift", type=float, default=1.0, help="PPMI shift k (default 1.0 -> log(k)=0).")
    p.add_argument("--power", type=float, default=0.5, help="Singular value power p in U * S^p (default 0.5).")
    p.add_argument("--target-rms", type=float, default=0.020, help="Exact per-row RMS target (default 0.020).")
    p.add_argument("--oversampling", type=int, default=32, help="Randomized SVD oversampling (default 32).")
    p.add_argument("--n-iter", type=int, default=4, help="Randomized SVD power iterations q (default 4).")
    p.add_argument("--chunk-tokens", type=int, default=10_000_000, help="Streaming chunk size in tokens (default 10M).")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default 42).")
    p.add_argument("--tokenizer", default=None, help="Optional HuggingFace tokenizer.json for top-5 NN sanity check.")
    p.add_argument("--meta-out", default=None, help="Optional metadata JSON path (default: <out_stem>_meta.json).")
    p.add_argument(
        "--allow-val-substring",
        action="store_true",
        help="Explicitly bypass the val/valid/validation/dev/test path-boundary leakage guard.",
    )
    p.add_argument(
        "--allow-large-dense",
        action="store_true",
        help="Allow allocating dense float32 V x V matrices larger than 32 GiB (e.g. vocab_size >= 128k).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    shard_paths = resolve_shard_paths(args.shards, allow_val_substring=args.allow_val_substring)
    E, meta = build_ppmi_embeddings(
        shard_paths,
        vocab_size=args.vocab_size,
        dim=args.dim,
        max_tokens=args.max_tokens,
        window=args.window,
        shift=args.shift,
        power=args.power,
        target_rms=args.target_rms,
        oversampling=args.oversampling,
        n_iter=args.n_iter,
        chunk_tokens=args.chunk_tokens,
        dtype=args.dtype,
        seed=args.seed,
        tokenizer_path=Path(args.tokenizer) if args.tokenizer else None,
        allow_val_substring=args.allow_val_substring,
        allow_large_dense=args.allow_large_dense,
        verbose=True,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, E)

    meta_path = Path(args.meta_out) if args.meta_out else out_path.with_name(f"{out_path.stem}_meta.json")
    meta["out_file"] = out_path.name
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"[4/4] Saved {out_path} ({E.shape}, {E.dtype}, {out_path.stat().st_size / 1e6:.2f} MB) + {meta_path.name} "
        f"in {meta['timing_s']['total']:.2f}s total (build={meta['timing_s']['build_core_total']:.2f}s, "
        f"diag={meta['timing_s']['diagnostics']:.2f}s)",
        flush=True,
    )
    print(
        f"      Dead/fallback rows={meta['dead_fallback_rows']} | "
        f"row_rms={meta['row_rms_min']:.6f}/{meta['row_rms_mean']:.6f}/{meta['row_rms_max']:.6f} | "
        f"stable_rank={meta['stable_rank']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
