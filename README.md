# disjoint-ppmi-init (`v2.0`)

**Zero-NN Shifted-PPMI SVD Embedding Warm-Starts & Strictly-Online Procrustes Resets for Modern LLMs**

`Busy Beaver Lab (@dance_red_river)` · `MIT License` · `Pure NumPy + Pure PyTorch` · `38 Controlled Runs` · `0 Extra Model FLOPs`

Two complementary zero-neural-network ways to inject distributional lexical geometry ($E = U_D \Sigma_D^{0.5}$) into modern LLM pretraining — with **zero teacher models, zero extra parameters, zero inference overhead, and `<0.5%` wall-clock impact**:

- **Mode 1 — Offline Disjoint PPMI (`step 0`, `build_ppmi_emb.py`, `v1.0`):** Spend **28–38s on CPU** (pure NumPy) factoring 200M disjoint training tokens, match exact per-row $\text{RMS} = 0.020$, and drop into `tok_emb` (and `lm_head` if untied). Validated across **25 Apple Silicon runs** (`30M` to `151.5M`, `630M` Chinchilla, Muon & AdamW, tied & untied).
- **Mode 2 — Zero-Pass Strictly-Online Procrustes PPMI (`step 40`, `online_ppmi_procrustes.py`, NEW in `v2.0`):** Requires **zero external corpora and zero extra pretraining passes**. Accumulate symmetric window-5 counts strictly from the first 40 training steps (`21M` tokens already fed to `model.forward()`), run a **1.59s** one-time HMT randomized SVD + `sqrt(count)`-weighted Orthogonal Procrustes reset + 10-step SMET LR warm-in. Proven on **`modded-nanogpt` Track-3 SOTA (`8×H100`, `162M` untied, `1.19B` tokens)**: cuts **`2,265 → 2,240` steps (`−25` steps below open PR `#434`, `n = 8`, `p = 4.15 × 10⁻⁷`)**, collapses seed SD **`4.47×`**, and proves via 4-bucket Zipfian attribution (`10.49M` val tokens) that **`109.5%` of the asymptotic win lives in rare/long-tail tokens (`ranks > 2,000`)**.

> **Track-3 Submission & Discussion:** [PR #439](https://github.com/KellerJordan/modded-nanogpt/pull/439) · [Discussion #437](https://github.com/KellerJordan/modded-nanogpt/discussions/437) (built on `@fermionresearch`'s open PR `#434`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig5_online_8xh100_track3_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="figures/fig5_online_8xh100_track3_light.png">
  <img alt="Mode 2 on 8xH100 Track-3 SOTA: 2,265 to 2,240 steps (n=8) and 4.47x variance collapse" src="figures/fig5_online_8xh100_track3_light.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig6_zipfian_tail_attribution_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="figures/fig6_zipfian_tail_attribution_light.png">
  <img alt="Zipfian frequency-bucket attribution over 10.49M validation tokens: ranks > 2,000 account for 109.5% of total net gain" src="figures/fig6_zipfian_tail_attribution_light.png" width="100%">
</picture>

---

## Headline Results (`v2.0` + `v1.0`)

Every number below is ingested programmatically into [`results.json`](results.json) directly from raw run logs (zero hand-transcription).

### Mode 2 (`v2.0`): Zero-Pass Strictly-Online `s40` Procrustes PPMI on `8×H100` Track-3 SOTA (`162M` Untied, `1.19B` Tokens)

| Metric / Comparison (`8× NVIDIA H100 80GB SXM`, `PyTorch 2.8.0+cu129`) | Baseline (PR `#434`) | Online `s40` Procrustes PPMI | Delta / Exact Test | Notes & Honesty Guardrails |
|---|---:|---:|---|---|
| **Track-3 Claim (`step 2,240`, `n = 8`, seeds `0..7`)** | `2,265` steps (PR `#434`) | **`3.278231 ± 0.000309`** (`2,240` steps) | **`−25` steps**, `M = +0.005003 >= 0.004`, `t(7) = 16.20`, **`p_one = 4.15e-7`** | **`8/8` LOO pass** (`min = +0.004449`); exact `×25` step `2,250`: `3.277490` (`M = +0.007099`) |
| **Matched `step 2,265` vs. PR `#434` Published (`n = 16`)** | `3.278878 ± 0.001360` | **`3.276442 ± 0.000304`** (`n = 8`) | **`−0.002436 nats`**, Welch `t(17.77) = 6.83`, **`p_two = 2.31e-6`** | **`4.47×` SD collapse** (`F(15,7) = 19.96, p_two = 5.35e-4`); dual-cause caveat below |
| **Same-Pod Paired `step 2,265` (`n = 3`, seeds `0, 1, 2`)** | `3.278523 ± 0.001644` | **`3.276180 ± 0.000305`** | **`−0.002343 ± 0.001342`** (`3/3` wins: `−0.00299, −0.00080, −0.00324`), `t(2) = 3.024`, **`p_one = 0.0471`**, **`p_two = 0.0942`** | `df = 2` reflects `SEED=1` Baseline's `−1.6 SD` tail luck (`3.27664`, `99.2%` in `ranks > 500`); raw non-EMA SD also drops `5.35×` |
| **Zipfian Attribution (`10.49M` val tok, `n = 3` paired)** | `top500`: `2.24050`<br>`501–2k`: `4.03248`<br>`2k–10k`: `4.70168`<br>`>10k`: `5.52348` | `top500`: `2.24177` (`+0.00126`)<br>`501–2k`: `4.02899` (`−0.00349`)<br>`2k–10k`: `4.69447` (`−0.00721`)<br>`>10k`: `5.51141` (`−0.01208`) | **`Ranks > 2,000` (`27.9%` tok) = `109.5%` of net gain** (`top500: −31.2%`, `501–2k: +21.6%`, `2k–10k: +51.9%`, `>10k: +57.6%`) | Per-seed `>2k` shares: **`114.8%` (`s0`), `25.6%` (`s1`), `125.8%` (`s2`)**; cross-pod `s0`: `Pod #1 −0.00314` vs `Pod #2 −0.00299` |
| **Wall-Clock & Compute Accounting** | `801.9–806.4s` | **`803.1–810.5s`** (`+1.59s` swap inside `train_time`) | **`<0.5%`** total wall-clock diff | `918/918` unseen rows preserved bit-exact via `dead_mask = (row_sums <= 0.0) \| (raw_norms < 1e-8)` |

### Mode 1 (`v1.0`): Offline Disjoint PPMI at `step 0` (`25` Apple M5 Max Runs, FineWeb-Edu `32k` BPE)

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

| Regime & Setup | Baseline (Gaussian) | Disjoint PPMI (`w=5, k=1, p=0.5`) | Delta vs. Baseline | Key Finding |
|---|---:|---:|---:|---|
| **31.6M Tied · 200M tok** (Muon + WSD, `d=384`) | `1.1701 BPB` / `39.86 PPL` / `37.23% Avg4` | **`1.1502 BPB`** / `37.43 PPL` / `37.40% Avg4` | **`−0.0199 BPB`** (`+0.17 pp` Avg4) | `82.6%` from same-shard geometry (`−0.0165 BPB`); disjoint adds `−0.0035 BPB` |
| **31.6M Tied · 630M Chinchilla** (`20 tok/param`) | `1.10255 BPB` / `32.22 PPL` / `38.95% Avg4` | **`1.08903 BPB`** / `30.87 PPL` / `39.12% Avg4` | **`−0.01352 BPB`** (`+0.17 pp` Avg4) | Retains `68%` of 200M BPB lead; **`196.6M` fewer plateau tokens** (`emb_cos0 = 0.2350`) |
| **151.5M Tied · 325M tok** (`20L×768d`, `16.6%` emb) | `1.0626 BPB` / `28.40 PPL` / `39.62% Avg4` | **`1.0429 BPB`** / `26.70 PPL` / `40.08% Avg4` | **`−0.0196 BPB`** (`+0.46 pp` Avg4) | Strong transfer at `5×` scale (`2.15 tok/p`; matched `196.6M` abs tok `−0.0248` vs `−0.0205 BPB`) |
| **44.2M Untied 2×2** (`#S-10`, `s800`) | `(GG) 4.3228` nats | **`(PP) 4.1399`** (`PG 4.2212`, `GP 4.2520`) | **`−0.1829 nats`** (`−0.0581 BPB`) | Modest single-seed super-additivity (`106.1%`); `#L-08` asymmetric `(U_d,V_d)` `4.1419` / `(U_s,V_s)` `4.1523` confirm single symmetric `(U_s,U_s)` stays optimal! |
| **31.6M Plain AdamW** (`#S-09a`, `s800`) | `4.5200` nats (`91.84 PPL`) | **`4.2550` nats** (`70.46 PPL`) | **`−0.2651 nats`** (`−21.4 PPL`) | Transfers to plain AdamW (`1.92×` Muon at `s800`; `1.21×` at iso-loss `~4.52`) |
| **31.5M Vanilla 1-Stream Llama** (`#S-11`, `s800`) | `4.3241` nats | **`4.1964` nats** (`emb_cos0 = 0.4590`) | **`−0.1276 nats`** (`−0.0405 BPB`) | Transfers to standard 1-stream Llama (`92.6%` of 2-stream mHC at `s800`) |
| **31.6M Multi-Seed (`seed=1337`) & Scrambled (`#S-04`)** | `4.2562` / `4.2340` | `4.1246` / `4.2385` | `−0.1316` / **`+0.0045` (worse!)** | `95.5%` fresh-seed replication; scrambled rows erase 100% of gain → causal lexical geometry |

---

## 60-Second Quickstart (Choose Mode 1 or Mode 2)

### Mode 2 (`v2.0` Recommended): Zero-Pass Strictly-Online Procrustes PPMI (`online_ppmi_procrustes.py`)

Zero external corpora, zero extra passes, pure PyTorch, DDP-safe (works for both tied and untied models):

```python
from online_ppmi_procrustes import OnlineProcrustesPPMI, apply_online_ppmi_swap, smet_lr_multiplier

SWAP_STEP = 40  # ~21M tokens at 524k tok/step
acc = OnlineProcrustesPPMI(vocab_size=vocab_size, window=5, device=device)

for step, (inputs, targets) in enumerate(train_loader):
    if acc is not None and step < SWAP_STEP:
        acc.accumulate_batch(inputs)  # strictly already-seen training inputs

    # Apply 10-step linear LR warm-in (0.1 -> 1.0) strictly to embed/lm_head optimizer after swap:
    lr_mult = smet_lr_multiplier(step, SWAP_STEP, warmup_steps=10)
    # ... forward / backward / optimizer.step() ...

    if acc is not None and (step + 1) == SWAP_STEP:
        report = apply_online_ppmi_swap(
            acc,
            model.embed.weight,
            lm_head_weight=model.lm_head.weight,  # pass None or same tensor if tied
            optimizers=embed_optimizer,           # resets AdamW/AuxAdamW (m, v, step)
            alpha=1.0,
            weight_mode="sqrt_count",
            scale_mode="global",
        )
        acc = None  # temporary V x V buffer is already freed inside apply_online_ppmi_swap
```

### Mode 1 (`v1.0`): Offline Disjoint CPU Shifted-PPMI at `step 0` (`build_ppmi_emb.py`)

```bash
# 30M model (V=32,768, D=384, ~28s pure NumPy CPU):
python3 build_ppmi_emb.py --shards "data/train_00000.bin,data/train_00001.bin" --vocab-size 32768 --dim 384 --max-tokens 200000000 --window 5 --shift 1.0 --power 0.5 --target-rms 0.020 --out ppmi_32k_d384.npy
```

```python
from drop_in_pytorch import apply_ppmi_warmstart_pytorch, embedding_retention_cos0, split_muon_and_adamw_params

e0_unit = apply_ppmi_warmstart_pytorch(model.tok_emb, "ppmi_32k_d384.npy", lm_head=model.lm_head, target_rms=0.020)
muon_params, adamw_params = split_muon_and_adamw_params(model)  # keep tok_emb & lm_head strictly on AdamW!
```

*(MLX drop-in available in [`drop_in_mlx.py`](drop_in_mlx.py). Dense `float32` co-occurrence memory scales as $4V^2$ — `4.3 GB` at $V=32\text{k}$, `10.1 GB` at $V=50.3\text{k}$, `65.8 GB` at $V=128\text{k}$.)*

---

## Reproduce Unit Tests & All 6 Publication Figures

```bash
python3 test_build_ppmi_emb.py
python3 test_online_ppmi_procrustes.py
python3 online_ppmi_procrustes.py
python3 drop_in_pytorch.py
python3 plot_figures.py
```

`plot_figures.py` reads strictly from [`results.json`](results.json) (zero hardcoded numbers) and regenerates all 24 figure files (6 figures × dark/light × 300 DPI PNG + vector SVG) under [`figures/`](figures/).

---

## Repository Contents

| File | Description |
|---|---|
| [`online_ppmi_procrustes.py`](online_ppmi_procrustes.py) | **NEW (`v2.0`):** Pure-PyTorch, DDP-safe Mode 2 module (`OnlineProcrustesPPMI`, `apply_online_ppmi_swap`, `smet_lr_multiplier`, fixed `dead_mask`, zero global RNG touch) |
| [`test_online_ppmi_procrustes.py`](test_online_ppmi_procrustes.py) | **NEW (`v2.0`):** Fast (`<1s`) CPU unit tests verifying bit-exact `dead_mask` QR-noise guard, `sqrt_count` Procrustes vs unweighted, tied/untied parity, memory cleanup, and RNG invariance |
| [`build_ppmi_emb.py`](build_ppmi_emb.py) | Mode 1 pure-NumPy CLI & API for offline exact-RMS shifted-PPMI SVD tables (`uint16`/`uint32`, path-boundary leak guard, RAM guard) |
| [`test_build_ppmi_emb.py`](test_build_ppmi_emb.py) | Fast (`<3s`) synthetic unit tests for Mode 1 (`build_ppmi_emb.py`) |
| [`drop_in_pytorch.py`](drop_in_pytorch.py) | Mode 1 PyTorch tied & untied warm-start helpers, `emb_cos0` tracker, and Muon/AdamW partition guardrail |
| [`drop_in_mlx.py`](drop_in_mlx.py) | Mode 1 Apple Silicon MLX tied & untied warm-start helpers |
| [`results.json`](results.json) | Path-scrubbed dataset covering all **38 controlled runs** (`v1.0` 23 runs + `#L-08` 2 runs + Cloud `#002` 11 `8×H100` runs + Pod #1 2 cross-pod runs) |
| [`plot_figures.py`](plot_figures.py) | Deterministic matplotlib script generating all **6 publication figures** (`fig1`–`fig6`) in dark & light themes (`PNG` + `SVG`) from `results.json` |
| [`WRITEUP.md`](WRITEUP.md) | Full `v2.0` technical report covering Mode 1, Mode 2 (`8×H100` Track 3 + Zipfian tail proof), `#L-08` negative control, prior art, and all NeurIPS-grade caveats |
| [`X_THREAD_V2.md`](X_THREAD_V2.md) | Ready-to-post `v2.0` X thread draft (`X_THREAD.md` preserved for `v1.0`) |
| [`requirements.txt`](requirements.txt) | Minimal dependencies (`numpy>=1.24`; `torch>=2.6` for Mode 2; optional `matplotlib>=3.8` for plotting) |
| [`LICENSE`](LICENSE) | MIT License (`Busy Beaver Lab (@dance_red_river)`) |

---

## Honest Scope, Guardrails & Disclosures

1. **Paired `n = 3` (`df = 2`) vs. Welch `n = 8 / n = 16`:** Same-pod paired `s2265` deltas (`n = 3`, seeds `0..2`) are `3/3` wins (`−0.00299, −0.00080, −0.00324`, mean `−0.002343 ± 0.001342`, `t(2) = 3.024`, `p_one = 0.0471`, **`p_two = 0.0942`** due to `df = 2` and `SEED=1` Baseline's `−1.6 SD` tail luck — `99.2%` in `ranks > 500`). Against PR `#434`'s published `16`-seed distribution (`3.278878 ± 0.001360`), `n = 8` Online PPMI (`3.276442 ± 0.000304`) leads by `−0.002436 nats` (Welch `t(17.77) = 6.83`, **`p_two = 2.31 × 10⁻⁶`**).
2. **Dual-Cause Variance Collapse (`4.47×` SD Reduction):** Total-loss SD fell `4.47×` vs. PR `#434` (`F(15, 7) = 19.96, p_two = 5.35 × 10⁻⁴`) and `5.40×` vs. same-pod `n = 3` (also `5.35×` on raw non-EMA `val_loss`). We attribute this honestly to **both** (a) spectral stabilization of `49,386` active untied vocab rows (`47.6%` of params; `501–2k` SD cut `2.99×`, `2k–10k` SD cut `2.14×`) **and** (b) Track 3's fixed FineWeb shard order (plus head/tail anti-correlation on `ppmi_s1`). Under shuffled data streams across seeds, variance reduction may be smaller.
3. **`top500` Trade-Off & Per-Seed Tail Shares:** Online PPMI trades `+0.00126 nats` (`−31.2%` of net delta) on the `top500` head tokens (`57.6%` of val tokens) to win `−0.00349` (`501–2k`), `−0.00721` (`2k–10k`), and `−0.01208` (`>10k`) — yielding `109.5%` net attribution in `ranks > 2,000` (per-seed shares: `114.8%`, `25.6%`, `125.8%`).
4. **Transparent `H100_V9_seed1_baseline.txt` Log Note:** That archive contains two appended runs: Block 1 (`13:50:53Z`, pre-`p.detach()` hot-patch, completed `s2265 = 3.27746` in `849.9s` and raised only in post-hoc `--freq_bucket_eval`) and Block 2 (`14:20:07Z`, post-hot-patch, `s2265 = 3.27664` in `802.4s`, conservatively reported as primary — also showing a `0.00082` nat same-seed baseline swing).
5. **Single Symmetric Table Confirmed Optimal (`#L-08`):** Testing asymmetric Directed Causal `(U_d, V_d)` (`4.1419`) and Sym Indefinite `(U_s, V_s)` (`4.1523`) against single symmetric `(U_s, U_s)` (`4.1399`) at `s800` empirically closed `v1.0`'s open question: asymmetric pairs win `s0..s400` via the step-0 bigram skip shortcut then lose by `s800`.
6. **Remaining Open Ceiling:** Verified up to `162M` untied (`1.19B` tokens) and `31.6M` Chinchilla (`20 tok/param`); `>=1B` scale, `100–500 tok/param` extreme overtraining, `128k–256k` vocabularies, and competing GloVe/SGNS warm-starts remain open empirical tests.

---

## Citation & License

Released under the [MIT License](LICENSE). Built on Levy & Goldberg (2014), Levy, Goldberg & Dagan (2015), Huh et al. (2024), Sharpe's *The Platonic Manifold* (2026), and `@fermionresearch`'s `modded-nanogpt` Track-3 PR `#434`.

```bibtex
@misc{busybeaverlab2026disjointppmi,
  title  = {disjoint-ppmi-init v2.0: Offline Disjoint & Zero-Pass Strictly-Online Procrustes Shifted-PPMI SVD Warm-Starts for Modern LLMs},
  author = {Busy Beaver Lab (@dance\_red\_river)},
  year   = {2026},
  month  = dec,
  note   = {38 controlled runs across Apple M5 Max MLX and 8xH100 modded-nanogpt Track 3; MIT License}
}
```
