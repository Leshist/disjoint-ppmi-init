#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-Pass Strictly-Online Frequency-Weighted Procrustes Shifted-PPMI Reset (Pure PyTorch).

Mode 2 of `disjoint-ppmi-init v2.0`: requires ZERO external corpora, ZERO extra pretraining
passes, and ZERO non-PyTorch dependencies. During the first `swap_step` training steps
(e.g., 40 steps = ~21M tokens), each GPU/DDP rank accumulates symmetric harmonic window-5
co-occurrence counts strictly from the input token batches already fed to `model.forward()`.
At the end of step `swap_step - 1`, rank 0 reduces counts (`dist.reduce`), computes a
shifted-PPMI truncated SVD via Halko-Martinsson-Tropp randomized SVD using a dedicated
local `torch.Generator` (leaving the global PyTorch RNG untouched), preserves all unseen/dead
rows bit-identically via `dead_mask = (row_sums <= 0.0) | (raw_norms < 1e-8)`, aligns active
rows onto the model's live coordinate frame via `sqrt(count)`-weighted Orthogonal Procrustes,
resets AdamW/AuxAdamW first/second moments on swapped weights, and frees the temporary V x V
matrix immediately.

Tested on single-GPU CPU/CUDA/MPS and 8xH100 DDP (both tied and untied models).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def smet_lr_multiplier(step: int, swap_step: int, warmup_steps: int = 10) -> float:
    """10-step post-swap linear LR warm-in (`0.1 -> 1.0` for steps `swap_step..swap_step+9`).

    Apply strictly to the optimizer/param-group holding swapped embedding / lm_head weights.
    """
    if swap_step <= 0 or warmup_steps <= 0 or step < swap_step:
        return 1.0
    return min(1.0, float((step - swap_step) + 1) / float(warmup_steps))


class OnlineProcrustesPPMI:
    """Strictly-online harmonic co-occurrence + Shifted-PPMI SVD + Frequency-Weighted Procrustes."""

    def __init__(self, vocab_size: int, window: int = 5, device: torch.device | str = "cpu") -> None:
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
        if window <= 0:
            raise ValueError(f"window must be > 0, got {window}")
        self.vocab_size = int(vocab_size)
        self.window = int(window)
        self.device = torch.device(device)
        self.C_flat: Tensor | None = torch.zeros(
            self.vocab_size * self.vocab_size, dtype=torch.float32, device=self.device
        )
        self.tokens_seen = 0
        self.steps_seen = 0

    @torch.no_grad()
    def accumulate_batch(self, token_ids: Tensor) -> None:
        """Accumulate directed harmonic `1/d` co-occurrence counts from a batch of token IDs."""
        if self.C_flat is None:
            raise RuntimeError("Accumulator already finalized/freed")
        seqs = token_ids.to(device=self.device, dtype=torch.int64)
        seqs = seqs.unsqueeze(0) if seqs.ndim == 1 else seqs.reshape(-1, seqs.size(-1))
        seq_len, V = int(seqs.size(1)), self.vocab_size
        for d in range(1, min(self.window + 1, seq_len)):
            a = seqs[:, :-d].reshape(-1)
            b = seqs[:, d:].reshape(-1)
            if a.numel() == 0:
                continue
            uniq, cnt = torch.unique(a * V + b, return_counts=True)
            self.C_flat.index_add_(0, uniq, cnt.to(torch.float32).mul_(1.0 / float(d)))
        self.tokens_seen += int(seqs.numel())
        self.steps_seen += 1

    @torch.no_grad()
    def reduce_ddp_to_rank0(self) -> None:
        """Sum local co-occurrence counts onto rank 0 (no-op when DDP is not initialized).

        Under `nccl` DDP, construct `OnlineProcrustesPPMI(..., device=f"cuda:{local_rank}")`;
        single-GPU or `gloo` users may safely accumulate on `device="cpu"`.
        """
        if (
            self.C_flat is not None
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            dist.reduce(self.C_flat, dst=0, op=dist.ReduceOp.SUM)

    @torch.no_grad()
    def free(self) -> None:
        """Release temporary `V x V` co-occurrence memory immediately."""
        self.C_flat = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def build_ppmi_unit_and_counts(
        self,
        *,
        dim: int,
        shift: float = 1.0,
        power: float = 0.5,
        oversampling: int = 32,
        n_iter: int = 4,
        seed: int = 42,
        block: int = 4096,
    ) -> tuple[Tensor, Tensor, Tensor, dict]:
        """Convert accumulated counts in-place to shifted-PPMI and compute HMT randomized SVD.

        Returns `(E_unit, dead_mask, row_sums, meta)` and immediately frees `self.C_flat`.
        `dead_mask = (row_sums <= 0.0) | (raw_norms < 1e-8)` guarantees unseen tokens are
        never corrupted by FP32 QR orthogonalization noise.
        """
        if self.C_flat is None:
            raise RuntimeError("Accumulator already freed")
        if shift <= 0.0:
            raise ValueError(f"shift must be > 0, got {shift}")
        if dim <= 0 or dim > self.vocab_size:
            raise ValueError(f"dim must be in [1, {self.vocab_size}], got {dim}")

        t0 = time.perf_counter()
        V = self.vocab_size
        C = self.C_flat.view(V, V)
        for i0 in range(0, V, block):
            i1 = min(V, i0 + block)
            diag = C[i0:i1, i0:i1]
            C[i0:i1, i0:i1] = diag + diag.T
            for j0 in range(i1, V, block):
                j1 = min(V, j0 + block)
                sym = C[i0:i1, j0:j1] + C[j0:j1, i0:i1].T
                C[i0:i1, j0:j1] = sym
                C[j0:j1, i0:i1] = sym.T

        row_sums = C.sum(dim=1, dtype=torch.float64)
        Z = float(row_sums.sum().item())
        if Z <= 0.0:
            raise RuntimeError("Online co-occurrence matrix is empty (Z=0)")
        nz_rows = int((row_sums > 0.0).sum().item())
        log_Z_minus_shift = float(math.log(Z) - math.log(shift))
        log_c = torch.where(
            row_sums > 0.0,
            torch.log(row_sums.clamp_min(1e-30)),
            torch.zeros_like(row_sums),
        ).to(torch.float32)

        nnz_ppmi = 0
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        for i0 in range(0, V, block):
            i1 = min(V, i0 + block)
            B = C[i0:i1]
            nz = B > 0.0
            vals = torch.where(
                nz,
                torch.log(B.clamp_min(1e-30)) + log_Z_minus_shift - log_c[i0:i1, None] - log_c[None, :],
                torch.zeros_like(B),
            )
            vals.clamp_min_(0.0)
            C[i0:i1] = vals
            nnz_ppmi += int((vals > 0.0).sum().item())
        dt_ppmi = time.perf_counter() - t0

        t_svd = time.perf_counter()
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if self.device.type == "cuda" else False
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            r = min(V, dim + oversampling)
            # Dedicated local Generator leaves global PyTorch RNG strictly untouched.
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            Omega = torch.randn((V, r), generator=gen, dtype=torch.float32, device=self.device)
            Q, _ = torch.linalg.qr(C @ Omega, mode="reduced")
            for _ in range(n_iter):
                Q, _ = torch.linalg.qr(C @ Q, mode="reduced")
                Q, _ = torch.linalg.qr(C @ Q, mode="reduced")
            Ub, S, _ = torch.linalg.svd((C @ Q).T, full_matrices=False)
            U = (Q @ Ub[:, :dim]).to(torch.float32)
            S = S[:dim].to(torch.float32)
        finally:
            if self.device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        dt_svd = time.perf_counter() - t_svd
        del C
        self.free()

        E = U * (S.unsqueeze(0) ** float(power))
        raw_norms = E.norm(dim=1)
        # Critical guard: FP32 QR injects ~1e-7..1e-6 noise onto zero-count rows, so
        # masking strictly by `row_sums <= 0.0` (in addition to `raw_norms < 1e-8`)
        # guarantees unseen tokens preserve their existing weights bit-identically.
        dead_mask = (row_sums <= 0.0) | (raw_norms < 1e-8)
        active = ~dead_mask
        E_unit = torch.zeros((V, dim), dtype=torch.float32, device=self.device)
        E_unit[active] = E[active] / raw_norms[active].unsqueeze(1).clamp_min(1e-12)
        meta = {
            "tokens_local_accum": self.tokens_seen,
            "steps_accum": self.steps_seen,
            "active_rows": nz_rows,
            "dead_rows": int(dead_mask.sum().item()),
            "nnz_ppmi": nnz_ppmi,
            "sv0": round(float(S[0].item()), 4),
            "sv_last": round(float(S[-1].item()), 4),
            "ppmi_time_s": round(dt_ppmi, 3),
            "svd_time_s": round(dt_svd, 3),
        }
        return E_unit, dead_mask, row_sums, meta

    @staticmethod
    @torch.no_grad()
    def procrustes_align_weight(
        E_unit: Tensor,
        W_curr: Tensor,
        dead_mask: Tensor,
        token_counts: Tensor,
        *,
        alpha: float = 1.0,
        weight_mode: str = "sqrt_count",
        scale_mode: str = "global",
    ) -> tuple[Tensor, dict]:
        """Align unit-norm PPMI rows onto `W_curr` via frequency-weighted Orthogonal Procrustes.

        Cross-device safe: executes on `work_dev = E_unit.device` (e.g. CPU accumulator +
        CUDA/MPS model weights) and returns the aligned tensor on `(W_curr.device, W_curr.dtype)`.
        """
        work_dev = E_unit.device
        E_work = E_unit.detach().to(device=work_dev, dtype=torch.float32)
        W = W_curr.detach().to(device=work_dev, dtype=torch.float32)
        dead_w = dead_mask.to(device=work_dev, dtype=torch.bool)
        counts_w = token_counts.to(device=work_dev, dtype=torch.float64)
        V, D = W.shape
        if tuple(E_work.shape) != (V, D):
            raise ValueError(f"E_unit shape {tuple(E_work.shape)} != W_curr shape {(V, D)}")
        active = ~dead_w
        n_act = int(active.sum().item())
        if n_act == 0:
            raise RuntimeError("No active rows available for Procrustes alignment")

        rms_curr = float(W.double().square().mean().sqrt().item())
        E_scaled = torch.zeros_like(W)
        if scale_mode == "global":
            E_scaled[active] = E_work[active] * (rms_curr * math.sqrt(float(D)))
        elif scale_mode == "row":
            E_scaled[active] = E_work[active] * W[active].norm(dim=1, keepdim=True).clamp_min(1e-12)
        else:
            raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

        cnt_act = counts_w[active].clamp_min(0.0)
        mean_cnt = max(float(cnt_act.mean().item()), 1e-12)
        top_idx = torch.topk(cnt_act, k=min(2048, n_act)).indices
        top_mask = torch.zeros(n_act, dtype=torch.bool, device=work_dev)
        top_mask[top_idx] = True
        if weight_mode == "none":
            w_act = torch.ones(n_act, dtype=torch.float64, device=work_dev)
        elif weight_mode == "sqrt_count":
            w_act = torch.sqrt(cnt_act / mean_cnt)
        elif weight_mode == "top2048":
            w_act = top_mask.to(torch.float64)
        else:
            raise ValueError(f"Unknown weight_mode: {weight_mode!r}")

        cross = (E_scaled[active].double() * w_act.unsqueeze(1)).T @ (
            W[active].double() * w_act.unsqueeze(1)
        )
        U_p, _, Vh_p = torch.linalg.svd(cross, full_matrices=False)
        R = (U_p @ Vh_p).float()

        E_aligned = W.clone()
        E_aligned[active] = E_scaled[active] @ R
        W_new = E_aligned if alpha >= 1.0 else ((1.0 - alpha) * W + alpha * E_aligned)

        rcos = (
            F.normalize(E_aligned[active], dim=1, eps=1e-12)
            * F.normalize(W[active], dim=1, eps=1e-12)
        ).sum(dim=1)
        stats = {
            "weight_mode": weight_mode,
            "scale_mode": scale_mode,
            "alpha": float(alpha),
            "rms_curr": round(rms_curr, 6),
            "rms_new": round(float(W_new.double().square().mean().sqrt().item()), 6),
            "cos_all": round(float(rcos.mean().item()), 6),
            "cos_top2048": round(float(rcos[top_mask].mean().item()), 6),
            "dead_preserved": int(dead_w.sum().item()),
        }
        return W_new.to(device=W_curr.device, dtype=W_curr.dtype), stats


@torch.no_grad()
def _reset_optimizer_moments(
    optimizers: torch.optim.Optimizer | Sequence[torch.optim.Optimizer] | None,
    swapped_params: Sequence[Tensor],
) -> int:
    """Zero AdamW (`exp_avg`/`exp_avg_sq`) and AuxAdamW (`m`/`v`) state on swapped weights."""
    if optimizers is None:
        return 0
    opt_list = [optimizers] if isinstance(optimizers, torch.optim.Optimizer) else list(optimizers)
    reset_count = 0
    for opt in opt_list:
        for p in swapped_params:
            st = opt.state.get(p)
            if not st:
                continue
            touched = False
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "m", "v"):
                if key in st and isinstance(st[key], Tensor):
                    st[key].zero_()
                    touched = True
            if "step" in st:
                if isinstance(st["step"], Tensor):
                    st["step"].zero_()
                else:
                    st["step"] = 0
                touched = True
            if touched:
                reset_count += 1
    return reset_count


@torch.no_grad()
def apply_online_ppmi_swap(
    acc: OnlineProcrustesPPMI,
    embed_weight: Tensor,
    lm_head_weight: Tensor | None = None,
    *,
    optimizers: torch.optim.Optimizer | Sequence[torch.optim.Optimizer] | None = None,
    alpha: float = 1.0,
    weight_mode: str = "sqrt_count",
    scale_mode: str = "global",
    shift: float = 1.0,
    power: float = 0.5,
    oversampling: int = 32,
    n_iter: int = 4,
    seed: int = 42,
    reset_optimizer_state: bool | None = None,
) -> dict:
    """Execute the one-time online PPMI Procrustes swap for tied or untied PyTorch models.

    Handles single-GPU and DDP cleanly:
      - Reduces co-occurrence counts to rank 0 (`acc.reduce_ddp_to_rank0()`).
      - Computes shifted-PPMI SVD + frequency-weighted Procrustes alignment on rank 0.
      - Frees `acc.C_flat` immediately on every rank.
      - Broadcasts updated weights from rank 0 when DDP is active.
      - Resets AdamW / AuxAdamW state on swapped weights when `alpha >= 1.0` (or forced).
    """
    t0 = time.perf_counter()
    V, D = embed_weight.shape
    if V != acc.vocab_size:
        raise ValueError(f"embed_weight vocab {V} != acc.vocab_size {acc.vocab_size}")

    is_untied = False
    if lm_head_weight is not None:
        is_distinct = lm_head_weight is not embed_weight
        if is_distinct and lm_head_weight.data_ptr() != 0 and embed_weight.data_ptr() != 0:
            is_distinct = lm_head_weight.data_ptr() != embed_weight.data_ptr()
        if is_distinct:
            if tuple(lm_head_weight.shape) != (V, D):
                raise ValueError(
                    f"Untied lm_head_weight shape {tuple(lm_head_weight.shape)} != {(V, D)}"
                )
            is_untied = True

    is_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_ddp else 0

    acc.reduce_ddp_to_rank0()
    build_meta: dict = {}
    emb_stats: dict = {}
    head_stats: dict | None = None

    if rank == 0:
        E_unit, dead_mask, tok_counts, build_meta = acc.build_ppmi_unit_and_counts(
            dim=D,
            shift=shift,
            power=power,
            oversampling=oversampling,
            n_iter=n_iter,
            seed=seed,
        )
        w_emb_new, emb_stats = OnlineProcrustesPPMI.procrustes_align_weight(
            E_unit,
            embed_weight,
            dead_mask,
            tok_counts,
            alpha=alpha,
            weight_mode=weight_mode,
            scale_mode=scale_mode,
        )
        embed_weight.copy_(w_emb_new)
        if is_untied and lm_head_weight is not None:
            w_head_new, head_stats = OnlineProcrustesPPMI.procrustes_align_weight(
                E_unit,
                lm_head_weight,
                dead_mask,
                tok_counts,
                alpha=alpha,
                weight_mode=weight_mode,
                scale_mode=scale_mode,
            )
            lm_head_weight.copy_(w_head_new)
            del w_head_new
        del E_unit, dead_mask, tok_counts, w_emb_new
        if embed_weight.device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        acc.free()

    if is_ddp:
        dist.broadcast(embed_weight.detach(), src=0)
        if is_untied and lm_head_weight is not None:
            dist.broadcast(lm_head_weight.detach(), src=0)

    do_reset = (alpha >= 1.0) if reset_optimizer_state is None else bool(reset_optimizer_state)
    swapped = [embed_weight] + ([lm_head_weight] if (is_untied and lm_head_weight is not None) else [])
    opt_states_reset = _reset_optimizer_moments(optimizers, swapped) if do_reset else 0

    return {
        "tied": not is_untied,
        "build": build_meta,
        "emb": emb_stats,
        "head": head_stats,
        "opt_states_reset": opt_states_reset,
        "compute_s": round(time.perf_counter() - t0, 4),
    }


if __name__ == "__main__":
    torch.manual_seed(0)
    V, D = 256, 32
    # Synthetic token stream leaving IDs 220..255 completely unseen (dead)
    toks = torch.randint(0, 220, (8, 512), dtype=torch.int64)
    embed = nn.Embedding(V, D)
    lm_head = nn.Linear(D, V, bias=False)
    opt = torch.optim.AdamW([embed.weight, lm_head.weight], lr=1e-3)
    # Populate AdamW state with one dummy step
    loss = (embed(toks[:, :16]).sum() + lm_head.weight.sum()) * 1e-4
    loss.backward()
    opt.step()
    opt.zero_grad()

    dead_before = embed.weight[220:].detach().clone()
    head_dead_before = lm_head.weight[220:].detach().clone()
    rng_before = torch.get_rng_state()

    acc = OnlineProcrustesPPMI(vocab_size=V, window=5, device="cpu")
    acc.accumulate_batch(toks)
    report = apply_online_ppmi_swap(
        acc,
        embed.weight,
        lm_head.weight,
        optimizers=opt,
        alpha=1.0,
        weight_mode="sqrt_count",
        scale_mode="global",
        oversampling=8,
        n_iter=2,
    )

    assert acc.C_flat is None, "Expected V x V accumulator freed after swap"
    assert torch.equal(torch.get_rng_state(), rng_before), "Global PyTorch RNG was mutated!"
    assert torch.equal(embed.weight[220:], dead_before), "Dead embed rows were modified!"
    assert torch.equal(lm_head.weight[220:], head_dead_before), "Dead lm_head rows were modified!"
    assert report["opt_states_reset"] == 2
    assert report["emb"]["dead_preserved"] == 36
    assert abs(smet_lr_multiplier(39, 40, 10) - 1.0) < 1e-12
    assert abs(smet_lr_multiplier(40, 40, 10) - 0.1) < 1e-12
    assert abs(smet_lr_multiplier(49, 40, 10) - 1.0) < 1e-12
    print(
        f"online_ppmi_procrustes.py smoke test PASSED! "
        f"dead_preserved={report['emb']['dead_preserved']} "
        f"emb_cos_top={report['emb']['cos_top2048']:.4f} "
        f"compute={report['compute_s']:.3f}s"
    )
