# disjoint-ppmi-init

**Disjoint Zero-NN Shifted-PPMI SVD Embedding Warm-Starts for Modern LLMs**

`Busy Beaver Lab (@dance_red_river)` · `MIT License` · `Pure NumPy` · `23 Controlled Runs` · `0 Extra Model FLOPs`

Spend **28–38 seconds on CPU** computing a shifted-PPMI truncated SVD ($E = U_D \Sigma_D^{0.5}$) over 200M **disjoint** training tokens, rescale each row to exact $\text{RMS} = 0.020$, and drop the resulting matrix into `tok_emb` (and `lm_head` for untied models). It requires zero neural networks, zero teacher models, zero extra parameters, zero additional model FLOPs during training (wall-clock within run-to-run variance), and zero inference overhead. Validated across **23 controlled runs** and **12 targeted diagnostic ablations** on FineWeb-Edu (32k BPE, RoPE + SwiGLU + QK-Norm + WSD).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig1_causal_and_generality_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="figures/fig1_causal_and_generality_light.png">
  <img alt="Causal lexical geometry proof and generality across seeds, architectures, and optimizers" src="figures/fig1_causal_and_generality_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig3_scale_transfer_30m_to_151m_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="figures/fig3_scale_transfer_30m_to_151m_light.png">
  <img alt="Strong transfer at 5x parameter scale (31.6M to 151.5M) and full 4-task downstream evaluation including HS-500" src="figures/fig3_scale_transfer_30m_to_151m_light.png" width="100%">
</picture>

---

## Headline Results

All numbers below are verified directly from [`results.json`](results.json). Primary claims are anchored on low-variance `327,680`-token FineWeb-Edu validation NLL and UTF-8 BPB (`4.5437` bytes/token). Downstream `Avg4` is the unweighted single-seed mean of full zero-shot `acc_norm` across 5,886 examples (ARC-Challenge `1,172`, ARC-Easy `2,376`, PIQA `1,838`, HellaSwag `500`; approximate paired SE `±0.7–1.0 pp` on `Avg4`, `±2.1 pp` on `HS-500`, and `ARC-C` near 25% chance at this scale). For full details, matched-`tok/param` and iso-loss comparisons, all 23 runs, and all 4 figures, see **[`WRITEUP.md`](WRITEUP.md)**.

| Regime & Setup | Baseline (Gaussian) | Disjoint PPMI (`w=5, k=1, p=0.5`) | Delta vs. Baseline | Key Finding |
|---|---:|---:|---:|---|
| **31.6M Tied · 200M tok** (Muon + WSD, `d=384`) | `1.1701 BPB` / `39.86 PPL` / `37.23% Avg4` | **`1.1502 BPB`** / `37.43 PPL` / `37.40% Avg4` | **`−0.0199 BPB`** (`+0.17 pp` Avg4) | 82.6% from same-shard geometry (`−0.0165 BPB`); disjoint shards add `−0.0035 BPB` (`+0.68 pp` Avg4 vs. same-shard) |
| **31.6M Tied · 630M Chinchilla** (`20 tok/param`) | `1.10255 BPB` / `32.22 PPL` / `38.95% Avg4` | **`1.08903 BPB`** / `30.87 PPL` / `39.12% Avg4` | **`−0.01352 BPB`** (`+0.17 pp` Avg4) | Retains 68% of 200M BPB lead; **196.6M fewer plateau tokens** (`emb_cos0 = 0.2350`) |
| **151.5M Tied · 325M tok** (`20L×768d`, `16.6%` emb) | `1.0626 BPB` / `28.40 PPL` / `39.62% Avg4` | **`1.0429 BPB`** / `26.70 PPL` / `40.08% Avg4` | **`−0.0196 BPB`** (`+0.46 pp` Avg4) | **Strong transfer at 5× scale** (`2.15 tok/p`; matched `196.6M` abs tok `−0.0248` vs `−0.0205 BPB`; matched `~1.7 tok/p` `−0.0212` vs `−0.0437 BPB`) |
| **44.2M Untied 2×2** (`52.4M` screen, `s800`) | `(GG) 4.3228` nats | **`(PP) 4.1399`** (`PG 4.2212`, `GP 4.2520`) | **`−0.1829 nats`** (`−0.0581 BPB`) | **Modest single-seed super-additivity (`106.1%`)**; `1.33×` tied at `s800` (`1.19×` at iso-loss `~4.31`) |
| **31.6M Plain AdamW** (no Muon, `s800`) | `4.5200` nats (`91.84 PPL`) | **`4.2550` nats** (`70.46 PPL`) | **`−0.2651 nats`** (`−21.4 PPL`) | **Transfers to plain AdamW** (`1.92×` Muon at fixed `s800`; `1.21×` at iso-loss `~4.52`, untuned LR) |
| **31.5M Vanilla 1-Stream Llama** (`--hc-streams 1`, `s800`) | `4.3241` nats | **`4.1964` nats** (`emb_cos0 = 0.4590`) | **`−0.1276 nats`** (`−0.0405 BPB`) | **Transfers to standard 1-stream Llama** (`92.6%` of 2-stream mHC gain at `s800`) |
| **31.6M Multi-Seed Replication** (`seed=1337`, `s800`) | `4.2562` nats | **`4.1246` nats** (`emb_cos0 = 0.4616`) | **`−0.1316 nats`** (`−0.0418 BPB`) | **`95.5%` replication** of `seed=42` on fresh weights & shard order |
| **31.6M Scrambled-Row Control** (`#S-04`, `s800`) | `4.2340` nats (Gaussian) | `4.2385` nats (`emb_cos0 = 0.2815`) | **`+0.0045 nats`** (worse!) | Bit-exact `stable_rank=26.90` & `rms=0.020` → **causally driven by lexical geometry (0% spectral artifact)** |

---

## 60-Second Quickstart

### Step 1 — Build the PPMI Table on CPU (Pure NumPy, Zero SciPy)

```bash
# 30M model (V=32,768, D=384, ~28s on Apple Silicon / modern workstation CPU):
python3 build_ppmi_emb.py --shards "data/train_00000.bin,data/train_00001.bin" --vocab-size 32768 --dim 384 --max-tokens 200000000 --window 5 --shift 1.0 --power 0.5 --target-rms 0.020 --out ppmi_32k_d384.npy

# 150M model (V=32,768, D=768, ~38s CPU):
python3 build_ppmi_emb.py --shards "data/train_00000.bin,data/train_00001.bin" --vocab-size 32768 --dim 768 --max-tokens 200000000 --window 5 --shift 1.0 --power 0.5 --target-rms 0.020 --out ppmi_32k_d768.npy
```

*(Note: dense `float32` co-occurrence memory scales as $4V^2$ — `4.3 GB` at $V=32\text{k}$, `65.8 GB` at $V=128\text{k}$; `build_ppmi_emb.py` includes a pre-flight RAM guard and path-boundary split-leakage guard.)*

### Step 2 — Drop Into PyTorch or MLX

**PyTorch** ([`drop_in_pytorch.py`](drop_in_pytorch.py)):
```python
from drop_in_pytorch import apply_ppmi_warmstart_pytorch, embedding_retention_cos0, split_muon_and_adamw_params

e0_unit = apply_ppmi_warmstart_pytorch(model.tok_emb, "ppmi_32k_d384.npy", lm_head=model.lm_head, target_rms=0.020, is_resume=False)
muon_params, adamw_params = split_muon_and_adamw_params(model)  # keeps tok_emb & lm_head strictly on AdamW!
# Call at eval intervals only (triggers device->CPU sync):
cos0 = embedding_retention_cos0(model.tok_emb.weight, e0_unit)
```

**Apple Silicon MLX** ([`drop_in_mlx.py`](drop_in_mlx.py)):
```python
from drop_in_mlx import apply_ppmi_warmstart_mlx, embedding_retention_cos0_mlx, is_muon_param_mlx

e0_unit = apply_ppmi_warmstart_mlx(master_params, "ppmi_32k_d384.npy", vocab_size=32768, d_model=384, untied=False, is_resume=False)
cos0 = embedding_retention_cos0_mlx(master_params["tok_emb"]["weight"], e0_unit)
```

### 3 Mandatory Deployment Rules

1. **Use Disjoint Training Shards Only:** Never include validation/dev/test shards (enforced via path-boundary checks in `build_ppmi_emb.py`), and prefer training shards disjoint from your initial GPU batches — same-shard PPMI already recovers `82.6%` of the BPB gain (`−0.0165 BPB`) with zero extra tokens, while disjoint shards add `−0.0035 BPB` (replicated independently by `#S-03` at `−0.0154 nats`) and `+0.68 pp Avg4` over same-shard in our single-seed 200M comparison.
2. **Match `row_rms = 0.020` & Keep Vocab Matrices on AdamW:** Exact per-row RMS matching preserves step-0 logit scale (`step-0 PPMI val_loss = 10.334`; `step-1 = 10.313` vs. Gaussian `10.459`). Route **both** `tok_emb` and untied `lm_head` to **AdamW** — never apply Muon Newton-Schulz orthogonalization to vocabulary matrices.
3. **Untied Models (`>1B` Style):** Initialize **both** `tok_emb.weight` and `lm_head.weight` from the *same* `.npy` table so the residual stream starts aligned end-to-end (`−0.1829 nats`, modest `106.1%` single-seed super-additivity at `s800`, `1.33×` tied at fixed `s800` / `1.19×` at iso-loss `~4.31`).

---

## Reproduce Unit Tests & Publication Figures

```bash
python3 test_build_ppmi_emb.py
python3 drop_in_pytorch.py
python3 drop_in_mlx.py  # on Apple Silicon with MLX installed
python3 plot_figures.py
```

`plot_figures.py` reads strictly from [`results.json`](results.json) (zero hardcoded headline numbers) and regenerates all 16 figure files (4 figures × dark/light × 300 DPI PNG + vector SVG) under [`figures/`](figures/).

---

## Repository Contents

| File | Description |
|---|---|
| [`build_ppmi_emb.py`](build_ppmi_emb.py) | Standalone zero-dependency pure-NumPy CLI & API for building exact-RMS shifted-PPMI SVD tables (`uint16`/`uint32`, path-boundary leak guard, RAM guard, `<out>_meta.json`) |
| [`test_build_ppmi_emb.py`](test_build_ppmi_emb.py) | Fast (`<3s`) synthetic unit tests verifying determinism, per-row `RMS == 0.020`, dead-row fallback, semantic clusters, CLI/memory guards, and path-boundary val/dev/test guards |
| [`drop_in_pytorch.py`](drop_in_pytorch.py) | Runnable PyTorch tied & untied (`#S-10`) warm-start helpers (`is_resume`, per-row RMS validation), `emb_cos0` tracker, and Muon/AdamW parameter partition guardrail |
| [`drop_in_mlx.py`](drop_in_mlx.py) | Runnable Apple Silicon MLX tied & untied warm-start helpers (strict `KeyError` on missing untied `lm_head`), `emb_cos0` tracker, and AdamW-only routing guardrail |
| [`results.json`](results.json) | Complete path-scrubbed experimental dataset covering all 23 controlled runs (`#S-01`–`#S-12`), full 5,886-example evals, trajectories, KL checks, and Procrustes stats |
| [`plot_figures.py`](plot_figures.py) | Deterministic matplotlib script generating all 4 publication figures in dark & light themes (`PNG` + `SVG`) directly from `results.json` |
| [`WRITEUP.md`](WRITEUP.md) | Full publication-grade technical report covering method, protocol, all 12 diagnostic ablations, complete 23-run ledger, prior-art positioning, and honest limitations |
| [`X_THREAD.md`](X_THREAD.md) | Ready-to-post 7-post X thread draft for `@dance_red_river` paired with dark-mode PNG figures |
| [`requirements.txt`](requirements.txt) | Minimal dependencies (`numpy>=1.24`; optional `matplotlib>=3.8` for plotting) |
| [`LICENSE`](LICENSE) | MIT License (`Busy Beaver Lab (@dance_red_river)`) |

---

## Prior Art & Attribution

This empirical study builds directly on several established lines of research — see [`WRITEUP.md`](WRITEUP.md) Section 1 & References for the full bibliography:

- **Levy & Goldberg (NeurIPS 2014) & Levy, Goldberg & Dagan (TACL 2015)** — Established shifted-PPMI SVD ($U_D \Sigma_D^{0.5}$) as the implicit factorization of SGNS and systematically characterized window size $w$, shift $k$, and eigenvalue weighting $p=0.5$ vs. $p=0.0$ (whose behavior we re-observe inside modern LLM pretraining in `#S-05`/`#S-12`); see also GloVe (Pennington et al., 2014) and Eigenwords (Dhillon et al., 2015).
- **Pre-Trained Embedding Warm-Starts & Subword Transfer** — Weight tying (Press & Wolf, 2017; Inan et al., 2017), classical warm-start analysis in NMT (Qi et al., 2018), and modern cross-model subword embedding transfer (WECHSEL, 2022; FVT, 2022; FOCUS, 2023).
- **Huh et al. (ICML 2024) & Michael Sharpe / Project 89 (Dec 2026)** — *The Platonic Representation Hypothesis* and *The Platonic Manifold* (`github.com/project-89/platonic-manifolds`), which showed zero-NN distributional PPMI SVD aligns closely with trained GPT-2 single-word embeddings behind an orthogonal rotation — directly motivating this controlled pretraining study.

---

## Honest Scope & Limitations

- **Scale & token-per-parameter ceiling:** Verified up to `151.5M` parameters (`20L×768d`, `325.1M` tokens = `2.15 tok/param`) and Chinchilla `630.06M` tokens (`20 tok/param` at `31.6M`). Full Chinchilla at `151.5M` (`3.03B` tokens), `>=1B` parameters, and extreme overtraining (`100–500 tok/param` / `1T–15T` tokens) remain open empirical tests.
- **Downstream single-seed variance:** Core claims rest on low-variance `327,680`-token validation NLL/BPB. Full-horizon runs (`200M`/`630M`/`151.5M`) are single-seed (`n = 1`), so `Avg4` gains (`+0.17` to `+0.46 pp`) are directionally positive within `±0.7–1.0 pp` paired SE (with `HS-500` `−0.20` to `−0.60 pp` inside `±2.1 pp` SE, and `ARC-C` near 25% chance).
- **Missing competing warm-start baselines:** Benchmarked against standard Gaussian $\mathcal{N}(0, 0.02^2)$, not GloVe, SGNS/Word2Vec, fastText, or cross-model transfer (WECHSEL/FOCUS).
- **Single corpus & tokenizer:** Evaluated on English FineWeb-Edu 10BT with a 32,768-vocab BPE tokenizer; multilingual, code-heavy, and `128k–256k` vocabularies have not yet been tested.
- **Stacking with RHO-1 (`#S-09b`):** Stacking Disjoint PPMI with `0.35×`-floor Online RHO-1 sets our lowest 200M BPB (`1.1461`, `−0.0041` over PPMI alone) and highest ARC-Easy (`38.89%`, `+1.10 pp`), but trades off `−0.26 pp` on `Avg4` (`37.14%` vs `37.40%`) due to lower HellaSwag-500 (`31.00%`). We keep teacher-free Disjoint PPMI as our universal default.

---

## Citation & License

Released under the [MIT License](LICENSE).

```bibtex
@misc{busybeaverlab2026disjointppmi,
  title  = {disjoint-ppmi-init: Disjoint Zero-NN Shifted-PPMI SVD Embedding Warm-Starts for Modern LLMs},
  author = {Busy Beaver Lab (@dance\_red\_river)},
  year   = {2026},
  month  = dec,
  url =  {https://github.com/Leshist/disjoint-ppmi-init},
  note   = {23 controlled runs and 12 diagnostic ablations on FineWeb-Edu 10BT; MIT License}
}
```
