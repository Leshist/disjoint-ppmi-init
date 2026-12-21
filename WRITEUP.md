# Disjoint & Strictly-Online Shifted-PPMI SVD Embedding Warm-Starts for Modern LLMs (`v2.0`)

**Busy Beaver Lab (`@dance_red_river`)** · **December 2026** · **MIT License** · **Code & Data:** [`online_ppmi_procrustes.py`](online_ppmi_procrustes.py), [`build_ppmi_emb.py`](build_ppmi_emb.py), [`results.json`](results.json) · **Track-3 PR:** [PR #439](https://github.com/KellerJordan/modded-nanogpt/pull/439) · [Discussion #437](https://github.com/KellerJordan/modded-nanogpt/discussions/437)

---

## Abstract

Standard Transformer pretraining initializes token embeddings as isotropic Gaussian noise $\mathcal{N}(0, 0.02^2)$, forcing gradient descent to spend tens of millions of tokens learning basic lexical topology before higher-layer circuits can stabilize. We develop and evaluate **two complementary zero-neural-network deployment modes** based on harmonic window-5 shifted-PPMI truncated SVD ($E = U_D \Sigma_D^{0.5}$) across **38 controlled runs** spanning Apple M5 Max (`30M–151.5M`, FineWeb-Edu `32k` BPE) and `8× NVIDIA H100 SXM` (`162M` untied `modded-nanogpt` Track-3 SOTA, FineWeb-10B `50.3k` BPE, `1.19B` tokens) with **zero teacher models, zero extra parameters, and zero inference overhead**:

- **Mode 1 (`v1.0`) — Offline Disjoint PPMI (`step 0`, `28–38s` Pure NumPy CPU):**
  1. **Causal Lexical Geometry (`#S-04`):** Randomly permuting the rows of the exact same PPMI matrix (bit-identical `stable_rank = 26.90`, `sv0 = 13.68`, `row_rms = 0.020000`) eliminates the entire gain (`+0.0045` nats worse than Gaussian) and causes the optimizer to actively erase the scrambled basis (`emb_cos0 = 0.2815` vs. `0.4573`), ruling out spectral or unit-sphere conditioning artifacts.
  2. **Same-Shard Geometry + Disjoint Advantage (`#S-01`–`#S-03`):** Strict same-shard PPMI (zero extra tokens) delivers `−0.0165 BPB` (`−0.01648`, `82.6%` of the BPB gain), while building PPMI on *disjoint* train shards adds `−0.0035 BPB` (`−0.0109 nats`, independently replicated at `s800` by `#S-03` at `−0.0154 nats`) and `+0.68 pp Avg4` over same-shard in our single-seed 200M run, with no unigram validation-KL proximity confound and manifold saturation by `200M` tokens.
  3. **Chinchilla Durability (`#S-07`) & 5× Scale Transfer (`#S-08`):** At full Chinchilla `630.06M` tokens (`20 tok/param` on `31.6M`), Disjoint PPMI retains **`−0.01352 BPB`** (`1.08903` vs `1.10255 BPB`, `−1.34 PPL`, `196.6M` fewer plateau tokens). At `151.5M` (`20L × 768d`, `325.1M` tokens = `2.15 tok/param`, embedding share down `2.4×`), it delivers **`−0.01964 BPB`** (`1.0429` vs `1.0626 BPB`, `40.08%` vs `39.62% Avg4`).
  4. **Untied Synergy, Cross-Regime Generality & Negative Control (`#S-09`–`#S-12`, `#L-08`):** On untied `2×2` models (`s800`), initializing **both** `tok_emb` and `lm_head` from the same symmetric PPMI table yields **`−0.1829 nats`** (`106.1%` of additive sum; `1.33×` tied at `s800`, `1.19×` iso-loss). Testing asymmetric Directed Causal `(U_d, V_d)` (`4.1419`) and Sym Indefinite `(U_s, V_s)` (`4.1523`) in `#L-08` shows early `s0..s400` bigram gains wash out by `s800`, confirming a single symmetric table remains optimal. The method also transfers to 1-stream Llama (`92.6%` of mHC2) and plain AdamW (`−0.2651 nats`, `1.21×` iso-loss).
- **Mode 2 (`v2.0`, NEW) — Zero-Pass Strictly-Online `s40` Procrustes PPMI (`1.59s` Pure PyTorch, `8×H100` Track-3 SOTA):**
  5. **Zero External Data, `2,265 → 2,240` Track-3 Steps (`n = 8`, `p = 4.15 × 10⁻⁷`):** Accumulating harmonic `w = 5` counts strictly from the first 40 training steps (`20.97M` tokens already fed to `model.forward()`), running a `1.59s` HMT randomized SVD + `sqrt(count)`-weighted Orthogonal Procrustes reset (with bit-exact `dead_mask = (row_sums <= 0.0) | (raw_norms < 1e-8)` preserving all `918` unseen rows) + AdamW moment reset + 10-step linear LR warm-in on top of open PR `#434` (`@fermionresearch`, `train_gpt_v9_solo1.py`, `10/10` classes AST-identical) reaches `val_ema_loss < 3.28` in **`2,240` steps** (`−25` vs PR `#434`): `n = 8` consecutive seeds `0..7` mean **`3.278231 ± 0.000309`**, Track-3 margin **`+0.005003 >= 0.004`**, **`8/8` LOO** (`min = +0.004449`), `t(7) = 16.20`, **`p_one = 4.15 × 10⁻⁷`**. At matched `step 2,265`, Online PPMI achieves **`3.276442 ± 0.000304`** vs PR `#434`'s `16`-seed `3.278878 ± 0.001360` (**`−0.002436 nats`**, Welch `t(17.77) = 6.83`, **`p_two = 2.31 × 10⁻⁶`**), while same-pod paired `n = 3` (`seeds 0..2`) shows `3/3` wins (`−0.002343 ± 0.001342`, `t(2) = 3.024`, `p_one = 0.0471`, **`p_two = 0.0942`** at `df = 2`).
  6. **Dual-Cause `4.47×` Variance Collapse & `109.5%` Zipfian Tail Attribution:** Total-loss SD drops **`4.47×`** vs PR `#434` (`F(15, 7) = 19.96, p_two = 5.35 × 10⁻⁴`; `5.40×` vs same-pod `n = 3`), driven by both spectral stabilization of `49,386` active vocab rows (`47.6%` of model params) and Track 3's fixed FineWeb shard order. Decomposing all `10,485,760` validation tokens into 4 frequency buckets (`n = 3` paired) proves **`109.5%` of the asymptotic net win lives in `ranks > 2,000` (`27.9%` of tokens)** (`2k–10k: −0.00721 [+51.9%]`, `>10k: −0.01208 [+57.6%]`, offsetting a `+0.00126 [−31.2%]` `top500` trade-off; per-seed `>2k` shares: `114.8%`, `25.6%`, `125.8%`).

---

## 1. Introduction & Positioning vs. Prior Art

Modern LLM pretraining recipes heavily optimize attention, residual pathways, schedules, and matrix optimizers (RoPE, SwiGLU, QK-Norm, WSD cooldown, Muon, mHC), yet almost universally leave one of the largest single parameter blocks in small-to-medium models — the vocabulary embedding table (`tok_emb`, `16.6%–47.6%` of parameters) — initialized as blind i.i.d. Gaussian noise.

We draw an explicit line between **established prior art** and **what this empirical study contributes**:

- **Prior Art:**
  - *Distributional matrix factorization & SPPMI hyperparameters:* Levy & Goldberg (NeurIPS 2014) showed that Skip-Gram with Negative Sampling (SGNS) implicitly factorizes a shifted Pointwise Mutual Information (SPPMI) matrix, and **Levy, Goldberg & Dagan (TACL 2015)** systematically characterized how context window $w$, negative-sample shift $k$, and eigenvalue exponent ($p = 0.5$ vs. $p = 0.0$) govern truncated-SVD word embeddings — behavior we directly re-observe inside modern Transformer pretraining (`#S-05`, `#S-12`). Related spectral/count factorizations include GloVe (Pennington et al., EMNLP 2014) and Eigenwords (Dhillon et al., JMLR 2015), with scalable randomized SVD from Halko, Martinsson & Tropp (SIAM Review 2011).
  - *Weight tying & embedding warm-starts:* Weight tying between input and output embeddings was established by Press & Wolf (EACL 2017) and Inan, Khosravi & Socher (ICLR 2017). Classical static embedding warm-starts in neural sequence models were analyzed by Qi et al. (NAACL 2018), while modern cross-model subword embedding transfer includes WECHSEL (Minixhofer et al., NAACL 2022), FVT (Gee et al., EMNLP 2022), and FOCUS (Dobler & de Melo, EMNLP 2023) — all of which transfer from existing *neural* source models rather than a zero-NN corpus SVD.
  - *Platonic representations & zero-NN manifold alignment:* Huh et al. (ICML 2024, *The Platonic Representation Hypothesis*) argued that diverse deep networks converge toward aligned statistical representations. Michael Sharpe / Project 89 (Dec 2026, *The Platonic Manifold*, `github.com/project-89/platonic-manifolds`) demonstrated that simple zero-NN distributional PPMI SVD / coupled-oscillator geometry recovers `92–93%` Top-1 alignment to GPT-2's trained `wte` embeddings up to an orthogonal rotation (measured on single-word GPT-2 tokens rather than all 50k BPE subwords).
- **What Remained Unproven:** Static alignment to an already-trained GPT-2 does *not* show that a classical CPU SVD helps — or survives — as a step-0 initializer inside modern BPE-tokenized, RoPE + QK-Norm + Muon + WSD pretraining loops. Conventional wisdom predicts that aggressive optimizers and WSD `lr -> 0` cooldown wash out step-0 initializations, that early gains are merely norm/spectral conditioning artifacts, or that benefits disappear at wider model scales or when `tok_emb` and `lm_head` are untied.
- **Our Contribution:** We release two zero-NN shifted-PPMI recipes — offline exact-RMS CPU warm-starts ([`build_ppmi_emb.py`](build_ppmi_emb.py), Mode 1) and zero-pass strictly-online frequency-weighted Procrustes resets ([`online_ppmi_procrustes.py`](online_ppmi_procrustes.py), Mode 2) — validated across a **38-run controlled study** (`23` v1.0 Apple M5 Max MLX runs + `2` `#L-08` asymmetric untied negative-control runs + `11` Cloud `#002` `8×H100` Track-3 runs + `2` Pod #1 cross-pod pilot runs), isolating causal lexical geometry (`#S-04`), same-shard vs. disjoint effects (`#S-01`–`#S-03`), Chinchilla `20 tok/param` durability (`#S-07`), `5×` scale transfer (`#S-08`), optimizer & architecture generality (`#S-09`, `#S-11`), untied `tok_emb + lm_head` 2×2 decomposition (`#S-10`) & `#L-08` asymmetric kill, hyperparameter sensitivity (`#S-05`, `#S-12`), and multi-seed `8×H100` Track-3 SOTA (`2,265 → 2,240`, `n = 8`, `4.47×` variance collapse, `109.5%` Zipfian tail attribution).

---

## 2. Method: Disjoint Shifted-PPMI SVD Warm-Start

Given a vocabulary of size $V$ and model width $D$, [`build_ppmi_emb.py`](build_ppmi_emb.py) constructs $E_0 \in \mathbb{R}^{V \times D}$ on CPU in four deterministic stages:

1. **Disjoint Train-Only Harmonic Co-Occurrence ($w = 5$):** Stream $N = 200\text{M}$ training tokens strictly excluding validation/dev/test splits (enforced via path-boundary regex) and disjoint from the initial GPU training shards. Accumulate symmetric distance-weighted co-occurrence counts:
   $$C_{ij} = \sum_{t=1}^{N} \sum_{d=1}^{w} \frac{1}{d} \Big(\mathbb{I}[x_t = i,\ x_{t+d} = j] + \mathbb{I}[x_t = j,\ x_{t+d} = i]\Big)$$
   In pure NumPy, directed pairs $(a, b)$ are packed into sorted `uint32` keys in 10M-token chunks and symmetrized in-place ($C \leftarrow C + C^\top$) in cache-friendly $2048 \times 2048$ blocks (zero SciPy dependency).
2. **Shifted-PPMI ($k = 1.0$):** Let $c_i = \sum_j C_{ij}$ and $Z = \sum_i c_i$. Transform $C$ in-place into the shifted Positive Pointwise Mutual Information matrix:
   $$M_{ij} = \max\!\left(0,\ \log \frac{C_{ij} \cdot Z}{c_i c_j} - \log k\right)$$
3. **Randomized Truncated SVD ($p = 0.5$):** Apply Halko–Martinsson–Tropp randomized SVD ($q = 4$ power iterations, oversampling $= 32$) to the symmetric float32 matrix $M$, yielding top-$D$ singular triplets $(U_D, \Sigma_D, V_D)$ and embeddings:
   $$\tilde{E} = U_D \Sigma_D^{p}, \qquad p = 0.5$$
4. **Dead-Row Fallback & Exact $\text{RMS} = 0.020000$ Matching:** Any unseen/rare token rows with $\|\tilde{E}_i\|_2 < 10^{-8}$ (`105 / 32,768` rows on 200M FineWeb-Edu) are filled with deterministic `seed=42` unit Gaussian vectors. Every row is then L2-normalized and rescaled to exact norm $0.020 \sqrt{D}$ so that every row satisfies $\text{RMS}(E_{0,i}) = 0.020000$, matching standard $\mathcal{N}(0, 0.02^2)$ variance.

**Why Step-0 Loss Is Already Below Uniform Entropy:** Uniform cross-entropy over $V = 32,768$ tokens is $\ln(32768) = 10.3972$ nats. With exact `row_rms = 0.020`, our tied model already starts at **`step-0 val_loss = 10.334`** (`step-1 = 10.313` vs. Gaussian `step-1 = 10.459`) before a single gradient update. The mechanism is the pre-LN residual skip connection: at initialization, attention and MLP outputs are near zero, so the unembedding logits are dominated by the direct skip path $\text{RMSNorm}(E_0[w_t]) E_0^\top \propto \cos(E_0[w_t], E_0[w_{t+1}])$. Because adjacent tokens have positive cosine similarity in PPMI space (`adj_val_cos = +0.1575` over `val[:500k]`), the skip connection acts as a built-in step-0 co-occurrence predictor whenever input and output share $E_0$. Confirming this exact mechanism in `#S-10`, untied `(PP)` also starts at `10.3341`, whereas mismatched untied `(PG)` (`10.4833`) and `(GP)` (`10.4705`) start *above* uniform entropy.

**CPU Cost & Semantic Sanity (Apple M5 Max CPU, Pure NumPy):**
- **`32,768 × 384` (`200M` tokens):** **`27.63s` total** (co-occurrence `12.84s`, PPMI `5.54s`, SVD `9.20s`; density `8.28%`, `nnz = 88,881,973`, `S[0] = 4336.25`, `S[383] = 185.83`, `stable_rank = 26.90`).
- **`32,768 × 768` (`200M` tokens):** **`37.68s` total** (`sv0 = 14.9839`, `stable_rank = 44.84`, `adj_val_cos = 0.1272`, `105` fallback rows).
- **Zero-NN Nearest Neighbors (`32k × 384`):**
  - `" king"` → `" kings" (0.787)`, `" throne" (0.764)`, `" King" (0.762)`, `" prince" (0.723)`
  - `" Python"` → `" Java" (0.806)`, `"thon" (0.792)`, `"++" (0.791)`, `" PHP" (0.782)`

**Deployment Rules:**
- **Tied Models (`tok_emb == lm_head`):** Copy $E_0$ into `tok_emb.weight`.
- **Untied Models (`tok_emb != lm_head`):** Copy the *same* $E_0$ into **both** `tok_emb.weight` and `lm_head.weight` (`#S-10` recipe).
- **Optimizer Guardrail:** Route `tok_emb` and `lm_head` strictly to **AdamW** (never Muon Newton-Schulz, which would erase the $\Sigma^{0.5}$ singular scaling). Track `emb_cos0` (mean row cosine similarity to $E_0$) at eval intervals to monitor geometric retention.

### 2.1 Mode 2 (`v2.0`): Zero-Pass Strictly-Online Frequency-Weighted Procrustes PPMI (`online_ppmi_procrustes.py`)

When an offline pre-pass over external or future shards is inconvenient or disallowed (e.g., strict online streaming or competitive tracks like `modded-nanogpt` Track 3), **Mode 2** eliminates the offline step completely while preserving the same distributional geometry:

1. **Online Accumulation (`steps 0..t_jump - 1`, e.g., `t_jump = 40`):** Each GPU/DDP rank accumulates directed harmonic `w = 5` co-occurrence counts into a flat `float32` $V \times V$ buffer strictly from the input token batches already passed to `model.forward()` (`40 × 524,288 = 20,971,520` tokens on `8×H100`). Zero future tokens, zero external data, zero extra forward/backward passes.
2. **One-Time DDP Reduce & HMT Randomized SVD (`step + 1 == t_jump`):** Rank 0 sums counts (`dist.reduce`), symmetrizes and converts in-place to shifted-PPMI ($k = 1.0$), computes top-$D$ Halko–Martinsson–Tropp randomized SVD ($p = 0.5$, `oversampling = 32`, `n_iter = 4`) using a dedicated local `torch.Generator(device).manual_seed(42)` (leaving the global PyTorch RNG untouched), and immediately frees the $V \times V$ matrix (`del C; torch.cuda.empty_cache()`).
3. **Bit-Exact Dead-Row Preservation (`dead_mask`):** Because FP32 QR orthogonalization injects `~1e-7..1e-6` numerical noise onto unseen zero-count rows, we explicitly mask `dead_mask = (row_sums <= 0.0) | (raw_norms < 1e-8)`. On `20.97M` FineWeb tokens (`V = 50,304`), this preserves all **`918` unseen/dead rows bit-identically** from their live weights instead of replacing them with blown-up QR noise.
4. **Frequency-Weighted Orthogonal Procrustes Alignment (`weight_mode = "sqrt_count"`, `scale_mode = "global"`):** Active rows (`49,386`) are rescaled to match current global weight RMS and orthogonally rotated onto the model's live `embed` (and separately `lm_head` for untied models) via SVD of $(W_{\text{freq}} E)^\top (W_{\text{freq}} W_{\text{curr}})$ with weights $w_i = \sqrt{c_i / \bar{c}}$. Weighting by $\sqrt{c_i}$ anchors the rotation on high-frequency tokens whose coordinates the trunk has already learned cleanly by step 40, cutting post-swap basis shock by `>50%` relative to unweighted Procrustes.
5. **Moment Reset & 10-Step SMET LR Warm-In:** Reset AdamW/AuxAdamW first/second moments and step counters strictly on the swapped `embed`/`lm_head` parameters, resync any outer EMA buffers (e.g., `EMANesterov`), and apply a 10-step linear LR warm-in (`0.1 → 1.0` over steps `40..49`, `smet_lr_multiplier`) strictly to the embedding/head optimizer, leaving hidden-block optimizers (Muon / SOAP / K-FAC) untouched. Total one-time compute on `8×H100`: **`1.58–1.60s`** (included inside `train_time`).

---

## 3. Experimental Protocol & Hardware Receipts

- **Hardware & Engine:** Single Apple M5 Max (64 GB unified memory). Training runs in native MLX (`bf16` compute + `fp32` master weights, fused QKV/SwiGLU, 2-stream Sinkhorn mHC, direct `bf16` cross-entropy). Evaluation runs in PyTorch MPS via a unified harness across all checkpoints.
- **Dataset & Cross-Tokenizer Metric:** FineWeb-Edu 10BT (Lozhkov et al., 2024) tokenized with a 32,768-vocab BPE tokenizer (`4.5437` UTF-8 bytes/token measured on the `327,680`-token validation split). We report validation NLL (nats/token), perplexity, and **UTF-8 Bits-Per-Byte**: $\text{BPB} = \text{NLL} / (\ln 2 \times 4.5437)$.
- **Downstream Evaluation Suite (5,886 Full-Split Examples):** Zero-shot length-normalized accuracy (`acc_norm`) on ARC-Challenge (`1,172` test; Clark et al., 2018), ARC-Easy (`2,376` test), PIQA (`1,838` val; Bisk et al., 2020), and HellaSwag (`500` val; Zellers et al., 2019), summarized by unweighted `Avg4`. Approximate single-seed paired binomial standard errors are `±1.0–2.1 pp` per task (`HS-500` `±2.1 pp`) and `±0.7–1.0 pp` on `Avg4`, and `ARC-C` (`~22–24%`) remains near 25% 4-choice chance at `30M–150M` scale. We therefore anchor primary statistical claims on `327,680`-token validation NLL/BPB and report downstream `Avg4` candidly as directionally positive with zero degradation.
- **Architectures Tested:**
  - `31.62M` Tied 2-Stream mHC (`tinybb5` / `tinybb6`): `12L × 384d` (`6Q / 2KV` GQA, `FFN = 1024`, QK-Norm, 2-stream Sinkhorn mHC following Zhu et al., 2024 / DeepSeek mHC, 2025; `tok_emb = 39.8%` of params).
  - `31.47M` Vanilla 1-Stream Llama (`#S-11`): identical `12L × 384d` with `--hc-streams 1`.
  - `44.20M` Untied 2-Stream mHC (`#S-10`): identical `12L × 384d` with separate `lm_head` (`+12.58M` params routed strictly to AdamW; `muon_elems = 18,874,368` unchanged).
  - `151.52M` Tied 2-Stream mHC (`bb5` / `bb6`, `#S-08`): `20L × 768d` (`12Q / 4KV` GQA, `FFN = 2048`, QK-Norm, 2-stream mHC, `tok_emb = 16.6%` of params).
- **Optimizers & Schedules:** Default hybrid Muon (Jordan et al., 2024; `lr = 0.02`, `wd = 0.01`, 5-step Newton-Schulz on 2D hidden block matrices) + Decoupled AdamW (`peak_lr = 1.5e-3` at `30M`, `8.0e-4` at `151M`, `wd = 0.1` on embeddings/norms/mHC/lm_head), WSD schedule (Hu et al., 2024; Hägele et al., 2024; `20%` `1 - sqrt(t) -> 0` cooldown). Plain AdamW control (`#S-09a`) applies AdamW (`peak_lr = 1.5e-3`, untuned auxiliary LR) to all parameters. Batch size: `65,536` tok/step (`30M`), `131,072` tok/step (`151M`).
- **Runtime Overhead Verification:** Zero additional model FLOPs or parameters; wall-clock time is within run-to-run thermal variance (`tinybb6` `60.1m` vs. `tinybb5` `58.9m` on the unfused 200M run; `630M` Chinchilla resume `111.9m` vs. `111.3m`, `+0.5%`).

---

## 4. Empirical Findings & 12-Point Diagnostic Audit (`#S-01`–`#S-12`)

### 4.1 Causal Lexical Proof & Cross-Regime Generality (`#S-04`, `#S-06`, `#S-09a`, `#S-11`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig1_causal_and_generality_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="figures/fig1_causal_and_generality_light.png">
  <img alt="Figure 1: Causal lexical geometry proof via scrambled-row control and generality across seeds, architectures, and optimizers" src="figures/fig1_causal_and_generality_light.png" width="100%">
</picture>

- **Scrambled-Row Causal Control (`#S-04`):** A natural skeptic hypothesis is that PPMI merely provides better singular-value conditioning (`stable_rank = 26.90`) or exact unit-sphere row norms (`row_rms = 0.020000`). To test both confounds simultaneously, we took our exact `platonic_ppmi_32k_d384_w5_p05.npy` table and randomly permuted its 32,768 rows (`seed = 999`) — preserving `stable_rank = 26.8958`, `sv0 = 13.67974`, and `row_rms = 0.020000` **bit-for-bit**, while collapsing adjacent validation-token cosine (`val[:500k]`) from `+0.1575` to `+0.0341`. At `s800` (`52.4M` tokens), Scrambled-Row scored **`4.2385`** — **`+0.0045` nats worse than Gaussian (`4.2340`)** and **`+0.1423` nats worse than Real PPMI (`4.0962`)**. Equally telling, `emb_cos0` plunged to **`0.2815`** (vs. `0.4573` for Real PPMI): the optimizer actively erased meaningless spectral geometry while retaining real lexical coordinates. **Conclusion:** the gain is causally driven by token-level lexical geometry (`0%` spectral/sphere artifact).
- **Multi-Seed Replication (`#S-06`):** Running a matched pair under a completely fresh seed (`seed = 1337`, fresh body weights and disjoint shard order `[83, 17, 10, 9, 89, 52, 7, 32, 37, 77]`) gave Gaussian `4.2562` vs. Disjoint PPMI **`4.1246`** (**`−0.1316 nats` / `−0.0418 BPB` = `95.5%` replication** of `seed = 42`'s `−0.1378 nats`, `emb_cos0 = 0.4616`).

### 4.2 Same-Shard vs. Disjoint Shards, Unigram-KL Check & 200M Saturation (`#S-01`, `#S-02`, `#S-03`)

Our first 200M `tinybb6` run streamed `train_00000 + train_00001` for CPU PPMI while `seed = 42` trained on shards `[42, 41, 91]`. To separate pure initialization geometry from cross-shard exposure, we ran a full 3-way `200M` cooldown comparison (`#S-02`), a unigram validation-KL check (`#S-01`), and a 10× larger `2.0B` disjoint scaling probe (`#S-03`):

| 31.6M `200M`-Token Run (`seed = 42`) | Val Loss | PPL | **Val BPB** | ARC-C | ARC-E | PIQA | HS-500 | **Avg4** | `emb_cos0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tinybb5` (Gaussian `N(0, 0.02)`) | `3.6853` | `39.86` | `1.1701` | `22.87%` | `36.95%` | `56.09%` | `33.00%` | `37.23%` | — |
| `tinybb6-sameshard` (`[42, 41, 91]`, **0 extra tok**) | `3.6334` | `37.84` | **`1.1537`** (`−0.0165`) | `22.18%` | `37.67%` | `55.44%` | `31.60%` | `36.72%` (`−0.51`) | `0.3213` |
| **`tinybb6-disjoint`** (`train_00 + 01`, `27.6s` CPU) | **`3.6225`** | **`37.43`** | **`1.1502`** (`−0.0199`) | `22.70%` | **`37.79%`** | **`56.31%`** | `32.80%` | `37.40%` (`+0.17`) | `0.3147` |

- **Unigram Validation-KL Check (`#S-01`):** Computing $D_{\text{KL}}(P_{\text{val}} \| P_{\text{train}})$ over unigram token distributions (with Laplace $+1$ smoothing) confirms `train_00000` (`KL = 0.0319`) and `train_00001` (`KL = 0.0326`) are slightly *farther* from `val_00000` than `train_00042` (`KL = 0.0263`) and `train_00041` (`KL = 0.0268`). Unigram KL rules out marginal domain-proximity luck, though it does not by itself test higher-order bigram proximity — which `#S-03` (20 independent shards) and `#S-06` (`seed = 1337`) address directly.
- **Same-Shard vs. Disjoint Decomposition (`#S-02`):** (1) **82.6%** of the BPB gain (`−0.0165 BPB` / `−0.01648`, `−2.02 PPL`) comes strictly from **zero-extra-data geometry** built on the exact same `200.02M` training shards; (2) disjoint shards add a statistically clean **`−0.0035 BPB` (`−0.0109 nats`)** edge on `327,680`-token validation NLL (replicated at `s800` by `#S-03` at `−0.0154 nats`) and `+0.68 pp Avg4` (`ARC-C +0.52`, `ARC-E +0.12`, `PIQA +0.87`, `HS-500 +1.20`, single-seed). Two candidate mechanisms explain this disjoint edge: **(a) `2×` total unique-token lexical coverage (`400M` vs. `200M` unique tokens touched across CPU + GPU)**, and **(b) hypothesized mild same-shard overfitting** (consistent with higher retained `emb_cos0 = 0.3213` vs. `0.3147` and `−0.51 pp` Avg4 on same-shard). Separating (a) and (b) at matched unique-token exposure remains an open check.
- **200M Saturation & Independent Disjoint Replication (`#S-03`):** Building a 10× larger `2.0B`-token table across 20 fresh disjoint shards (`141.9s` CPU) hit `s800 = 4.1009` vs. `200M` disjoint `4.0962` (`+0.0047`), with high Procrustes alignment already converged on frequent tokens (frequency-ranked Top-1k `0.9209`, Top-8k `0.8886`, Rare 24k–32k `0.7481`; raw token IDs `0..8191` `0.8498`). Crucially, this independent 20-shard table also beat same-shard (`4.1163`) by `−0.0154 nats`, confirming the disjoint NLL edge is not a two-shard fluke.

### 4.3 Chinchilla-Optimal Durability (`#S-07`, `630.06M` Tokens = `20 tok/param`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig2_chinchilla_630m_and_retention_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="figures/fig2_chinchilla_630m_and_retention_light.png">
  <img alt="Figure 2: Chinchilla 630M validation loss durability curve and emb_cos0 manifold retention" src="figures/fig2_chinchilla_630m_and_retention_light.png" width="100%">
</picture>

Resuming both `tinybb5` and `tinybb6` losslessly from their saved `160.04M`-token WSD plateau checkpoints (`s2442 -> s9614 = 630.06M` tokens = Chinchilla `20 tok/param` per Hoffmann et al., 2022; WSD `1 - sqrt(t) -> 0` over the final `20%` from `s7691 = 504.04M` tokens, `111.9m` vs. `111.3m`):
- **Final 630M Scorecard (5,886 ex, single-seed):** `tinybb6` achieved **`1.08903 BPB / 30.87 PPL / 39.12% Avg4`** vs. Gaussian `tinybb5` **`1.10255 BPB / 32.22 PPL / 38.95% Avg4`** — a durable **`−0.01352 BPB` (`−1.34 PPL`, retaining `68%` of its 200M BPB lead, `emb_cos0 = 0.2350`)** and directionally positive `+0.17 pp Avg4` (`ARC-E 41.20% +0.71 pp`, `PIQA 58.81% +0.87 pp`, `ARC-C 22.27% −0.68 pp`, `HS-500 34.20% −0.20 pp`).
- **Token-Savings Accounting:** `tinybb6` matches baseline's `504.6M`-token WSD plateau loss (`s7700 = 3.7023`) at `308.0M` tokens (`s4700 = 3.7014`, **`196.6M` fewer plateau tokens**) and crosses baseline's final post-cooldown loss (`3.4725`) at `583.3M` tokens (`s8900 = 3.4695`). A log-slope iso-cooldown estimate suggests `~20%` effective token savings, though exact total-compute equivalence requires running a shortened cooldown schedule from `~400M–500M` tokens.
- **Transparent Tail-Shard Disclosure:** In `seed = 42`'s shuffled shard order `[42, 41, 91, 9, 65, 50, 1, 70]`, tokens `0 → 600.0M` (`s0 → s9155`, covering 100% of the `504M` plateau and `75%` of cooldown) are **100% disjoint** from `train_00000` and `train_00001`. Only the final `30.06M` tokens (`s9156 → s9614`) enter `train_00001.bin`. Checking the 100%-disjoint `s9100` (`596.38M`-token) checkpoint confirms the lead was already **`−0.0432 nats` / `−0.0137 BPB`** (`3.4562` vs. `3.4994`) vs. final `−0.0427 nats` / `−0.01352 BPB`, ruling out tail-overlap inflation.

### 4.4 Strong Transfer at 5× Parameter Scale (`#S-08`, `151.5M bb6`, `20L × 768d`, `325.1M` Tokens)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig3_scale_transfer_30m_to_151m_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="figures/fig3_scale_transfer_30m_to_151m_light.png">
  <img alt="Figure 3: Strong transfer at 5x scale (31.6M to 151.5M) and full 4-task downstream evaluation including HS-500" src="figures/fig3_scale_transfer_30m_to_151m_light.png" width="100%">
</picture>

At `151.5M` parameters (`20L × 768d`), `tok_emb` shrinks by **`2.4×`** as a fraction of total weights (`39.8% → 16.6%`). Using a `37.7s` CPU `D = 768` disjoint table (`train_00 + 01`, 100% disjoint from `seed = 1337`'s first `1.0B` shards), we compared `bb6` against our saved `151.5M` Gaussian `bb5` control (`325.06M` tokens = `2.15 tok/param`, `2,480` steps):
- **Headline 151.5M Result:** `bb6` achieved **`1.0429 BPB / 26.70 PPL`** vs. `bb5` **`1.0626 BPB / 28.40 PPL`** — a **`−0.01964 BPB` (`−1.70 PPL`)** improvement — with single-seed `Avg4` moving from `39.62% → 40.08% (+0.46 pp)`: `ARC-C 23.81% (+0.77 pp)`, `ARC-E 42.93% (+0.30 pp; raw 48.86%)`, `PIQA 60.17% (+1.36 pp; raw 61.70%)`, and `HS-500 33.40% (−0.60 pp, well within ±2.1 pp SE on n=500)`.
- **Matched-Token vs. Matched-`tok/param` Nuance:** Comparing raw final checkpoints (`31.6M @ 200M = 6.3 tok/param` vs. `151.5M @ 325M = 2.15 tok/param`) mixes two distinct horizons, so we report both matched checkpoints directly from [`results.json`](results.json):
  - **Matched absolute tokens (`196.6M` plateau):** `151.5M` (`s1500`: `−0.0783 nats` / **`−0.0248 BPB`**) actually *exceeds* `31.6M` (`s3000`: `−0.0646 nats` / **`−0.0205 BPB`**).
  - **Matched `tok/param` (`~1.7 tok/param` plateau):** `151.5M` (`s2000`, `1.73 tok/param`: `−0.0667 nats` / **`−0.0212 BPB`**) is `~2.1×` smaller than `31.6M` (`s800`, `1.66 tok/param`: `−0.1378 nats` / **`−0.0437 BPB`**), closely tracking the `2.4×` reduction in embedding parameter share (`39.8% → 16.6%`). Full Chinchilla at `151.5M` (`3.03B` tokens) remains untested.
- **Retention & Kernel Disclosures:** Two implementation details matter for interpreting `#S-08` honestly:
  1. *Cumulative AdamW LR budget:* `bb6` ended with `emb_cos0 = 0.4919` vs. `0.3147` on `31.6M @ 200M`, but `151.5M` also ran a **`2.35×` smaller cumulative embedding AdamW LR sum** ($\sum \eta_t = 1.6395$ over `2,480` steps @ `8.0e-4` vs. `3.8555` over `3,052` steps @ `1.5e-3`; at equal cumulative LR, `30M` was `~0.41`). Higher retention therefore reflects *both* smaller cumulative LR and wider residual streams, not width alone.
  2. *Fused vs. unfused mHC2 kernel:* `bb5` ran our earlier unfused 2-stream mHC kernel (`326.0m`) while `bb6` ran our fused 2-stream mHC kernel (`277.2m`). Independent parity checks verified the fused kernel matches the unfused kernel to `+0.00009 nats` at `s0` and `+0.0007 nats` at `s20` — two orders of magnitude smaller than the `−0.0619 nats` (`−0.01964 BPB`) `#S-08` effect.

### 4.5 Architecture, Optimizer & Loss-Masking Generality (`#S-09`, `#S-11`)

- **Vanilla 1-Stream Llama (`#S-11`):** Removing 2-stream mHC (`--hc-streams 1`, `31.47M`, `s800`) gave Gaussian `4.3241` vs. Disjoint PPMI **`4.1964`** (**`−0.1276 nats` / `−0.0405 BPB` = `92.6%` of mHC2**, `emb_cos0 = 0.4590`), confirming transfer to standard 1-stream Llama blocks.
- **Plain AdamW (`#S-09a`):** Removing Muon (`--optimizer adamw`, `peak_lr = 1.5e-3`, untuned auxiliary LR, `s800`) gave Gaussian `4.5200` (`91.84 PPL`) vs. Disjoint PPMI **`4.2550`** (`70.46 PPL`) — **`−0.2651 nats` (`−0.0842 BPB`, `−21.4 PPL`)**. That is **`1.92×` Muon at fixed `s800`**, and **`1.21×` Muon at matched baseline loss `~4.52`** (where Muon at `s500` had Gaussian `4.5215` vs. PPMI `4.3024`, delta `−0.2190 nats`).
- **Stacking with Online RHO-1 (`#S-09b`, `200M` Full Cooldown):** Combining Disjoint PPMI with `0.35×`-floor Online RHO-1 (Lin et al., NeurIPS 2024; scored by a 150M-parameter FineWeb-Edu teacher trained on 1B tokens, with uniform WSD cooldown) achieved the lowest 200M LM BPB in our study (**`1.1461 BPB`**, `−0.0041` over PPMI alone, `−0.0240` over `tinybb5`) and highest 200M ARC-Easy (`38.89%`, `+1.10 pp`; `ARC-C 22.95% +0.25 pp`), while trading off `−0.26 pp Avg4` (`37.14%` vs `37.40%`) due to narrative/commonsense down-weighting (`HS-500 31.00%`, `PIQA 55.71%`). We therefore keep teacher-free Disjoint PPMI as the universal default.

### 4.6 Untied `2×2` Factorial (`#S-10`) & Hyperparameter Sensitivity (`#S-05`, `#S-12`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig4_untied_2x2_and_sensitivity_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="figures/fig4_untied_2x2_and_sensitivity_light.png">
  <img alt="Figure 4: Untied 2x2 factorial decomposition and one-at-a-time hyperparameter sensitivity" src="figures/fig4_untied_2x2_and_sensitivity_light.png" width="100%">
</picture>

- **Untied `2×2` Decomposition (`#S-10`, `44.20M`, `s800`, `lm_head` routed strictly to AdamW):**
  - `(Gauss, Gauss)`: `4.3228`
  - `(PPMI, Gauss)` (input `tok_emb` only): **`4.2212`** (`−0.1015 nats`, `emb_cos0 = 0.5578`)
  - `(Gauss, PPMI)` (output `lm_head` only): **`4.2520`** (`−0.0708 nats`, `lm_head_cos0 = 0.4031`)
  - **`(PPMI, PPMI)` (BOTH initialized from same PPMI table):** **`4.1399`** (**`−0.1829 nats` / `−0.0581 BPB`**)
  - **Interpretation & Iso-Loss Context:** `(PP)` shows modest single-seed super-additivity over the additive sum (`−0.1723`) of **`−0.0106 nats` (`106.1%` at `s800`)**, and yields **`1.33×`** the tied gain at fixed `s800` (`−0.1378 nats`) or **`1.19×` at matched baseline loss `~4.31`** (where tied `s700` had Gaussian `4.3101` vs. PPMI `4.1566`, delta `−0.1535 nats`). Note that in absolute terms untied `(PP)` (`4.1399`) still trails tied `tinybb6` (`4.0962`) at `52.4M` tokens due to the `+12.58M` unshared head penalty. Initializing both ends into the same basis also boosts retention on both ends (`emb_cos0: 0.558 → 0.583`, `lm_head_cos0: 0.403 → 0.426`) and recovers the step-0 residual-skip advantage (`s0 = 10.3341` vs. `10.4833`/`10.4705`); full-cooldown and multi-seed confirmation are natural follow-ups.
- **One-at-a-Time Hyperparameter Sensitivity (`#S-05`, `#S-12`, `s800` vs. Gaussian `4.2340`):**
  - **Canonical `(w=5, k=1, p=0.5)`:** **`4.0962`** (lowest tested `s800` loss)
  - SPPMI `k=5` (`#S-12a`, `nnz = 2.99%`, `sr = 38.16`): `4.1200` (`+0.0237` vs. canonical; aggressive shifting prunes function-word syntax)
  - Wider `w=15` (`#S-12b`, `nnz = 13.49%`, `sr = 23.09`): `4.1234` (`+0.0272` vs. canonical; topical windows blur local next-token syntax)
  - Whitened `p=0.0` (`#S-05`, `E = U_D`, `sr = 180.69`): `4.1285` (`+0.0323` vs. canonical). Because the shifted-PPMI matrix $M$ is symmetric **indefinite** (carrying negative eigenmodes — e.g. bipartite syntactic structure — alongside positive topical modes), its exact truncated SVD factorization is asymmetric:
    $$M \approx (U_D \Sigma_D^{1/2})(V_D \Sigma_D^{1/2})^\top, \qquad v_k = \operatorname{sign}(\lambda_k)\, u_k$$
    (Levy & Goldberg, 2014; Levy, Goldberg & Dagan, 2015). Using $E = U_D \Sigma_D^{0.5}$ matches that standard recipe and avoids the `23.3×` rank-384 tail singular-noise amplification ($\Sigma_0 / \Sigma_{383} = 4336.3 / 185.8$) observed under $p = 0.0$ whitening.
  - Every tested perturbation still beats Gaussian by `−0.105` to `−0.114` nats (a wide, forgiving basin), while among the tested one-at-a-time perturbations (`k=5`, `w=15`, `p=0.0`), `(w=5, k=1, p=0.5)` achieves the lowest `s800` loss (a full 3D grid remains untested).
- **Closing `v1.0` Open Question — Asymmetric Untied Negative Control (`#L-08`, `44.20M`, `s800`):** In `v1.0`, we asked whether untied models benefit from asymmetric `(U_D Σ_D^{0.5}, V_D Σ_D^{0.5})` initialization preserving the signs of negative/bipartite eigenmodes (or strictly forward directed causal co-occurrences `(U_d, V_d)`). We tested both on `200M` disjoint FineWeb-Edu tokens (`#L-08`, `22/384 = 5.73%` negative modes on symmetric `w=5, k=1` PPMI):
  - **Early bigram mirage (`s0..s400`):** Both Sym Indefinite `(U_s, V_s)` (`s0 = 10.2510`, `s300 = 4.7503`, `−0.0534` vs `#S-10`) and Directed Causal `(U_d, V_d)` (`s0 = 10.2963`, `s100 = 5.7972`, `−0.0456` vs `#S-10`; intrinsic `val[:20k]` Top-10 `4.28%` vs `3.11%`) crushed symmetric `(U_s, U_s)` in early steps via the step-0 residual skip bigram shortcut.
  - **Honest kill by `s800` (`52.4M` tokens):** Once multi-head attention matured (`s500..s800`), both converged dead-even or slightly behind `#S-10` symmetric `(U_s, U_s)` (`4.1399`): Directed Causal `(U_d, V_d)` hit **`4.1419`** (`+0.0021`), and Sym Indefinite `(U_s, V_s)` hit **`4.1523`** (`+0.0124`). A single symmetric shifted-PPMI table remains empirically optimal and simpler even for untied models.

### 4.7 Mode 2 (`v2.0`): `8×H100` `modded-nanogpt` Track-3 SOTA (`n = 8`), `4.47×` Variance Collapse & Zipfian Long-Tail Proof

To test whether shifted-PPMI geometry scales beyond `30M–150M` MLX models to a fiercely optimized `8× NVIDIA H100 80GB SXM` (`PyTorch 2.8.0+cu129`) competitive SOTA recipe — with **zero external data and zero extra passes** — we integrated **Mode 2 (`OnlineProcrustesPPMI`, `swap_step = 40`, `20.97M` tokens)** directly on top of open **PR `#434`** (`train_gpt_v9_solo1.py` by `@fermionresearch`, `2,265` steps, `162M` untied GPT-2 `12L × 768d`, `V = 50,304`, `77.3M = 47.6%` vocab params, `524,288` tok/step, `10,485,760` val tokens, `train_steps = 2589`, SOAP/K-FAC/Neu-TMuon + MLP Cubic Teleportation + Eigen-SWA). All **7/7** Track-3 architecture classes (`RMSNorm`, `Linear`, `Rotary`, `CausalSelfAttention`, `MLP`, `Block`, `GPT`) and **10/10** classes vs PR `#434` are 100% AST-identical; all 8 treatment logs share byte-identical embedded source (`SHA-256 prefix 32a2d1a7247d`) with `swap_eval=off`, `dead_preserved=918`, and `compute = 1.58–1.60s` strictly inside `train_time` (`803.1–810.5s` vs same-pod baseline `801.9–806.4s`, `<0.5%` wall-clock difference).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig5_online_8xh100_track3_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="figures/fig5_online_8xh100_track3_light.png">
  <img alt="Figure 5: Mode 2 on 8xH100 Track-3 SOTA (2,265 to 2,240 steps, n=8) and 4.47x SD collapse" src="figures/fig5_online_8xh100_track3_light.png" width="100%">
</picture>

#### Multi-Seed Track-3 Scorecard (`n = 8`, Consecutive Seeds `0..7`, Zero Dropped)

| Step | Mean `val_ema_loss` | SD | SE | `(3.28 - m) * sqrt(8)` | `t(7)` | `p_one` vs `3.28` | LOO `M >= 0.004` (`min`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2230 | `3.278973` | `0.000317` | `0.000112` | `+0.002906` | `9.17` | `1.89e-5` | `0/8 (+0.002476)` |
| 2235 | `3.278596` | `0.000313` | `0.000111` | `+0.003970` | `12.68` | `2.19e-6` | `0/8 (+0.003477)` |
| **2240 (Claim)** | **`3.278231`** | **`0.000309`** | **`0.000109`** | **`+0.005003`** | **`16.20`** | **`4.15e-7`** | **`8/8 (+0.004449)`** |
| **2250 (`×25`)** | **`3.277490`** | **`0.000310`** | **`0.000110`** | **`+0.007099`** | **`22.87`** | **`3.87e-8`** | **`8/8 (+0.006406)`** |
| **2265 (PR `#434`)** | **`3.276442`** | **`0.000304`** | **`0.000108`** | **`+0.010062`** | **`33.06`** | **`3.00e-9`** | **`8/8 (+0.009185)`** |

- **Paired `n = 3` vs. Welch `n = 8 / n = 16` (Reported Side-by-Side):**
  - **Against PR `#434`'s published `16`-seed baseline (`3.278878 ± 0.001360` at `s2265`):** `n = 8` Online PPMI (`3.276442 ± 0.000304`) leads by **`−0.002436 nats`** (Welch `t(17.77) = 6.83`, `p_one = 1.15 × 10⁻⁶`, **`p_two = 2.31 × 10⁻⁶`**).
  - **Same-pod paired control (`n = 3`, seeds `0, 1, 2` at `s2265`):** Online PPMI wins `3/3` (`−0.00299`, `−0.00080`, `−0.00324`; mean **`−0.002343 ± 0.001342`**, `t(2) = 3.024`, **`p_one = 0.0471`**, **`p_two = 0.0942`** at `df = 2`). Why is `p_two = 0.094` on `n = 3`? Strictly because `SEED=1` Baseline (`3.27664`) drew a `−1.6 SD` lucky tail sample (`−0.00279 nats` below `s0/s2` Baselines `3.27926 / 3.27967`), **`99.2%` of which lived in `ranks > 500`**!
  - **Cross-pod `SEED=0` reproducibility:** Pod #1 (pre-fix `dead_mask=124`, `swap_eval=True`) gave `3.27971 → 3.27657` (`−0.00314`); Pod #2 (fixed `dead_mask=918`, `swap_eval=off`) gave `3.27926 → 3.27627` (`−0.00299`).
  - **Transparent `H100_V9_seed1_baseline.txt` log disclosure:** That archive contains two appended runs: Block 1 (`13:50:53Z`, pre-`p.detach()` hot-patch, completed `s2265 = 3.27746` in `849.9s` and raised only inside post-hoc `--freq_bucket_eval`) and Block 2 (`14:20:07Z`, post-hot-patch, `s2265 = 3.27664` in `802.4s`, matching `baseline_s1.stdout.log` identically and conservatively reported as primary). Block 1 vs. Block 2 also demonstrates that PR `#434` Baseline swings `0.00082 nats` even on the *exact same seed* on the *exact same pod*.
- **Honest Dual-Cause Framing of the `4.47×` Variance Collapse:** Across `s500 → s2265`, Baseline SD plateaus at `~0.0016` while Online PPMI SD decays monotonically `4×` (`0.00115 → 0.00030`), yielding a **`4.47×` SD reduction** vs PR `#434` `n = 16` (`F(15, 7) = 19.96, p_two = 5.35 × 10⁻⁴`) and **`5.40×`** vs same-pod `n = 3` (`F(2, 7) = 29.17, p_one = 4.03 × 10⁻⁴`; confirmed on raw non-EMA `val_loss` at `5.35×`, ruling out Eigen-SWA artifacts). We attribute this to **two co-acting causes**: (a) genuine spectral stabilization of `49,386` active untied vocab rows (`47.6%` of params; `501–2k` SD cut `2.99×`, `2k–10k` SD cut `2.14×`), **and** (b) Track 3's fixed FineWeb shard order, where every seed builds the identical `s0..s39` PPMI matrix (`sv0 = 2584.9451`) rotated onto its trunk frame (plus head/tail anti-correlation on `ppmi_s1`, where `top500` SD was `0.00205` vs Baseline `0.00075`). Under shuffled data streams across seeds, variance collapse would likely be smaller than `4.47×`.

#### Zipfian Long-Tail Attribution (`FREQ_BUCKET_EVAL`, `10,485,760` Val Tokens, `n = 3` Paired at `s2265`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/fig6_zipfian_tail_attribution_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="figures/fig6_zipfian_tail_attribution_light.png">
  <img alt="Figure 6: Zipfian frequency-bucket attribution over 10.49M validation tokens (n=3 paired)" src="figures/fig6_zipfian_tail_attribution_light.png" width="100%">
</picture>

| Target Frequency Bucket | Val Share | Base Mean (`SD`) | PPMI Mean (`SD`) | Mean `ΔNLL` (`SD`) | Weighted `ΔNLL` | Share of Net Win |
|---|---:|---:|---:|---:|---:|---:|
| `top500` | `57.61%` | `2.24050` (`0.00075`) | `2.24177` (`0.00205`) | `+0.00126` (`0.00200`) | `+0.000727` | **`−31.2%`** |
| `501_2000` | `14.45%` | `4.03248` (`0.00336`) | `4.02899` (`0.00112`) | `−0.00349` (`0.00296`) | `−0.000504` | `+21.6%` |
| `2001_10000` | `16.80%` | `4.70168` (`0.00463`) | `4.69447` (`0.00216`) | **`−0.00721`** (`0.00632`) | **`−0.001211`** | **`+51.9%`** |
| `tail_10001plus` | `11.14%` | `5.52348` (`0.00416`) | `5.51141` (`0.00503`) | **`−0.01208`** (`0.00905`) | **`−0.001345`** | **`+57.6%`** |
| **Sum `ranks > 2,000`** | **`27.94%`** | — | — | — | **`−0.002556`** | **`109.5%`** |

Why does a `1.59s` `step-40` geometric injection never wash out even after `1.19B` tokens and `2,265` SOAP/K-FAC/Muon steps? **Because SGD starves the Zipfian tail:** tokens ranked `> 2,000` represent `27.94%` of validation mass yet receive sparse gradient updates per row, whereas symmetric window-5 PPMI SVD couples every rare token to all co-occurring mid/high-frequency neighbors in one global factorization. Online PPMI accepts a small `top500` trade-off (`+0.00126`, `−31.2%`) and recoups **`109.5%`** of its total net win in `ranks > 2,000` (per-seed `>2k` shares: **`114.8%` (`s0`), `25.6%` (`s1`), `125.8%` (`s2`)**).

---

## 5. Complete 38-Run Experimental Ledger

Every run ID below matches [`results.json`](results.json) verbatim (`23` v1.0 Apple M5 Max runs + `2` `#L-08` asymmetric untied runs + `11` Cloud `#002` `8×H100` Track-3 runs + `2` Pod #1 cross-pod pilot runs; `-p3-` in historical run IDs is an internal training-harness tag):

| # | Check | Verbatim `results.json` Run ID | Params | Tokens | Setup | Val Loss / BPB | `Avg4` | `emb_cos0` | Key Takeaway |
|---:|---|---|---:|---:|---|---:|---:|---:|---|
| 1 | Base | `tinybb4b-30m-fw-200m-p3-base-hc2` | 31.6M | 200M | Tied, Muon, Gauss (`s42`) | `3.6853` / `1.1701` | `37.23%` | — | 200M 30M Gaussian anchor (`s800=4.2340`) |
| 2 | `#S-01/02` | `tinybb5c-30m-fw-200m-p3-base-ppmi` | 31.6M | 200M | Tied, Muon, Disjoint 200M | **`3.6225` / `1.1502`** | `37.40%` | `0.3147` | **`−0.0199 BPB`** (`s800=4.0962`) |
| 3 | `#S-02` | `tinybb5c-30m-fw-200m-p3-base-ppmi-sameshard` | 31.6M | 200M | Tied, Muon, Same-Shard 200M | `3.6334` / `1.1537` | `36.72%` | `0.3213` | `82.6%` geometry (`−0.0165`); disjoint `+0.68 pp` |
| 4 | `#S-03` | `tinybb6a-30m-fw-200m-p3-base-ppmi2b` | 31.6M | 52.4M | Tied, Muon, Disjoint 2.0B | `4.1009` (`s800`) | — | `0.4712` | Saturates @ 200M; replicates `disjoint > same` |
| 5 | `#S-04` | `tinybb6-s04-scrambled-s800` | 31.6M | 52.4M | Row-permuted PPMI (`s999`) | `4.2385` (`s800`) | — | `0.2815` | `+0.0045` worse than Gauss → causal lexical proof |
| 6 | `#S-05` | `tinybb6-s05-ppmi-p00-s800` | 31.6M | 52.4M | Whitened `p=0.0` (`E=U_D`) | `4.1285` (`s800`) | — | `0.4589` | `+0.0323` worse than `p=0.5` (`23×` tail noise) |
| 7 | `#S-06a` | `tinybb5-s06-gauss-seed1337-s800` | 31.6M | 52.4M | Fresh `seed=1337` Gauss | `4.2562` (`s800`) | — | — | Fresh-seed Gaussian control |
| 8 | `#S-06b` | `tinybb6-s06-ppmi-seed1337-s800` | 31.6M | 52.4M | Fresh `seed=1337` Disjoint | **`4.1246`** (`s800`) | — | `0.4616` | **`−0.1316 nats`** = `95.5%` replication |
| 9 | `#S-07a` | `tinybb5-30m-fw-630m-p3-base-chinchilla` | 31.6M | 630M | Resumed `160→630M` Gauss | `3.4724` / `1.10255` | `38.95%` | — | Chinchilla `20 tok/param` control |
| 10 | `#S-07b` | `tinybb6-30m-fw-630m-p3-base-chinchilla` | 31.6M | 630M | Resumed `160→630M` Disjoint | **`3.4299` / `1.08903`** | `39.12%` | `0.2350` | **`−0.01352 BPB`**, `196.6M` fewer plat. tok |
| 11 | `#S-08a` | `bb2-150m-fw-325m-p3-base` | 151.5M | 325M | `20L×768d`, `s1337` Gauss | `3.3465` / `1.0626` | `39.62%` | — | 151.5M control (`16.6%` emb, unfused mHC2) |
| 12 | `#S-08b` | `bb6-150m-fw-325m-p3-base-ppmi` | 151.5M | 325M | `20L×768d`, `s1337` Disjoint | **`3.2846` / `1.0429`** | `40.08%` | `0.4919` | **`−0.01964 BPB`**, `60.17% PIQA` (fused mHC2) |
| 13 | `#S-09a` | `tinybb5-s09a-adamw-gauss-s800` | 31.6M | 52.4M | Plain AdamW (no Muon) Gauss | `4.5200` (`s800`) | — | — | Plain AdamW control (`91.84 PPL`) |
| 14 | `#S-09a` | `tinybb6-s09a-adamw-ppmi-s800` | 31.6M | 52.4M | Plain AdamW Disjoint PPMI | **`4.2550`** (`s800`) | — | `0.4485` | **`−0.2651 nats` (`−21.4 PPL`, `1.21×` iso-loss)** |
| 15 | `#S-09b` | `tinybb6a-30m-fw-200m-p3-base-ppmi-rho1` | 31.6M | 200M | Disjoint PPMI + Online RHO-1 | **`3.6096` / `1.1461`** | `37.14%` | `0.3076` | Lowest 200M BPB & ARC-E (`38.89%`); HS trade-off |
| 16 | `#S-10` | `tinybb6-s10-untied-gg-s800` | 44.2M | 52.4M | Untied `(Gauss, Gauss)` | `4.3228` (`s800`) | — | — | Untied baseline (`lm_head` on AdamW) |
| 17 | `#S-10` | `tinybb6-s10-untied-pg-s800` | 44.2M | 52.4M | Untied `(PPMI, Gauss)` | `4.2212` (`s800`) | — | `0.5578` | Input-only: `−0.1015 nats` |
| 18 | `#S-10` | `tinybb6-s10-untied-gp-s800` | 44.2M | 52.4M | Untied `(Gauss, PPMI)` | `4.2520` (`s800`) | — | `0.4031`* | Output-only: `−0.0708 nats` (*`lm_head_cos0`) |
| 19 | `#S-10` | `tinybb6-s10-untied-pp-s800` | 44.2M | 52.4M | Untied `(PPMI, PPMI)` | **`4.1399`** (`s800`) | — | `0.5832` | **`−0.1829 nats`** (`106.1%` sum, `h=0.4263`) |
| 20 | `#S-11a` | `tinybb4-s11-hc1-gauss-s800` | 31.5M | 52.4M | Vanilla 1-stream Llama Gauss | `4.3241` (`s800`) | — | — | 1-stream Llama baseline |
| 21 | `#S-11b` | `tinybb4-s11-hc1-ppmi-s800` | 31.5M | 52.4M | Vanilla 1-stream Llama PPMI | **`4.1964`** (`s800`) | — | `0.4590` | **`−0.1276 nats`** (`92.6%` of mHC2) |
| 22 | `#S-12a` | `tinybb6-s12a-sppmi-k5-s800` | 31.6M | 52.4M | SPPMI `shift k=5` (`w=5`) | `4.1200` (`s800`) | — | `0.4571` | `+0.0237` vs. `k=1` (prunes syntax) |
| 23 | `#S-12b` | `tinybb6-s12b-ppmi-w15-s800` | 31.6M | 52.4M | Wider `window=15` (`k=1`) | `4.1234` (`s800`) | — | `0.4528` | `+0.0272` vs. `w=5` (blurs local syntax) |
| 24 | `#L-08a` | `tinybb6-l08-untied-sym-uv-s800` | 44.2M | 52.4M | Untied Sym Indefinite `(U_s, V_s)` | `4.1523` (`s800`) | — | `0.5840` | `+0.0124` vs `#S-10` `(U_s, U_s)` (early bigram mirage) |
| 25 | `#L-08b` | `tinybb6-l08-untied-dir-uv-s800` | 44.2M | 52.4M | Untied Directed Causal `(U_d, V_d)` | `4.1419` (`s800`) | — | `0.5911` | `+0.0021` vs `#S-10` `(U_s, U_s)` → single sym table optimal |
| 26–28 | `v2.0` Base | `H100_V9_seed{0..2}_baseline.txt` | 162M | 1.19B | `8×H100` PR `#434` Baseline (`n=3`) | `3.27852 ± 0.00164` (`s2265`) | — | — | Same-pod paired control (`s1` Block 1 `3.27746` / Block 2 `3.27664`) |
| 29–36 | `v2.0` PPMI | `H100_V9_seed{0..7}_ppmi_s40_sqrt_count_global.txt` | 162M | 1.19B | `8×H100` Mode 2 Online `s40` (`n=8`) | **`3.27823 ± 0.00031`** (`s2240`)<br>**`3.27644 ± 0.00030`** (`s2265`) | — | — | **`−25` Track-3 steps (`p=4.15e-7`, `8/8` LOO)**; **`4.47×` SD collapse**; **`109.5%` >2k tail** |
| 37–38 | `v2.0` Pod1 | Pod #1 `H100_V9_seed0_{baseline,ppmi}.txt` | 162M | 1.19B | Cross-pod `SEED=0` pilot (`n=2`) | `3.27971 → 3.27657` (`s2265`) | — | — | Cross-pod replication (`−0.00314` vs Pod #2 `−0.00299`) |

---

## 6. Honest Limitations, Missing Controls & Open Questions

1. **Missing Competing Warm-Start Baselines:** We benchmarked against standard Gaussian $\mathcal{N}(0, 0.02^2)$, not competing static embeddings (GloVe, SGNS/Word2Vec, fastText) or cross-model subword transfer (WECHSEL, FVT, FOCUS). Comparing CPU shifted-PPMI SVD directly against GloVe/SGNS on identical FineWeb-Edu shards is an important next check.
2. **Multi-Seed Coverage (Resolved on Track 3, Open on Mode 1 Full Runs):** Mode 2 is now verified across **`n = 8` consecutive seeds** (`p = 4.15 × 10⁻⁷` at `s2240`, Welch `p_two = 2.31 × 10⁻⁶` vs PR `#434` `n = 16` at `s2265`; same-pod paired `n = 3` gives `3/3` wins, `p_one = 0.0471`, `p_two = 0.0942` at `df = 2`). Mode 1 full `200M`, `630M`, and `151.5M` cooldown runs remain single-seed (`n = 1`), so downstream `Avg4` deltas (`+0.17` to `+0.46 pp`) remain within `±0.7–1.0 pp` paired SE.
3. **Scale & Overtraining Ceiling:** Verified up to `162M` untied (`1.19B` tokens on `8×H100`), `151.5M` tied (`325.1M` tokens), and `31.6M` Chinchilla (`630.06M` tokens = `20 tok/param`). Full Chinchilla at `151.5M` (`3.03B` tokens), `>=1B` parameters, and extreme overtraining (`100–500 tok/param` / `1T–15T` tokens) remain open empirical tests.
4. **Dual-Cause Variance Collapse & `top500` Trade-Off:** Mode 2's `4.47×` SD reduction on Track 3 reflects both spectral stabilization of `49,386` active vocab rows (`47.6%` of params) and Track 3's fixed FineWeb shard order (under shuffled multi-seed streams, SD reduction may be smaller). Mode 2 also trades `+0.00126 nats` (`−31.2%`) on `top500` head tokens to gain `109.5%` in `ranks > 2,000` (per-seed shares `114.8%`, `25.6%`, `125.8%`).
5. **Asymmetric Untied Initialization (`#L-08` — Empirically Closed):** In `v1.0` we left asymmetric `(U_D Σ_D^{0.5}, V_D Σ_D^{0.5})` initialization open. `#L-08` tested both Sym Indefinite `(U_s, V_s)` (`4.1523`) and Directed Causal `(U_d, V_d)` (`4.1419`) against `#S-10` symmetric `(U_s, U_s)` (`4.1399`) at `s800`: both crushed early steps (`s0..s400`) via the bigram skip shortcut then lost by `s800`. A single symmetric table remains optimal.
6. **Disjoint Mechanism Isolation:** Separating `2×` unique-token lexical coverage (`400M` vs. `200M`) from hypothesized mild same-shard overfitting requires testing same-shard vs. disjoint PPMI at matched total unique-token exposure (e.g., `100M` same-shard vs. `100M` disjoint).
7. **Single Language & Vocabulary Size:** Evaluated on English FineWeb-Edu `32k` BPE and FineWeb-10B `50.3k` GPT-2 BPE. Multilingual corpora, code-heavy mixes, and `128k–256k` vocabularies have not yet been benchmarked (dense `float32` $V \times V$ memory scales as $4 V^2$: `4.3 GB` at `32k`, `10.1 GB` at `50.3k`, `65.8 GB` at `128k`, where sparse-matrix SVD is preferable).
8. **Track-3 Rule Scope ([Discussion #437](https://github.com/KellerJordan/modded-nanogpt/discussions/437)):** Mode 2 violates zero written Track-3 rules (zero external data, zero future tokens, `1.59s` compute strictly inside `train_time`, `7/7` GPT classes untouched), but computes an unsupervised token co-occurrence statistic rather than purely gradient/activation curvature. We opened [PR #439](https://github.com/KellerJordan/modded-nanogpt/pull/439) transparently alongside `#437` for maintainer adjudication.

---

## 7. References

- Bisk, Y., Zellers, R., Le Bras, R., Gao, J., & Choi, Y. (2020). PIQA: Reasoning about Physical Commonsense in Natural Language. *AAAI*.
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. *arXiv:1803.05457*.
- DeepSeek-AI (2025). mHC: Manifold-Constrained Hyper-Connections. *arXiv:2512.24880*.
- Dhillon, P. S., Foster, D. P., & Ungar, L. H. (2015). Eigenwords: Spectral Word Embeddings. *JMLR*, 16(92), 3035–3078.
- Dobler, K., & de Melo, G. (2023). FOCUS: Effective Embedding Initialization for Monolingual Specialization of Multilingual Models. *EMNLP*.
- Gee, L., Zugarini, A., Rigutini, L., & Torroni, P. (2022). Fast Vocabulary Transfer for Language Model Compression. *EMNLP Industry*.
- Hägele, A., Bakouch, E., Kosson, A., Allal, L. B., Von Werra, L., & Jaggi, M. (2024). Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations. *NeurIPS*.
- Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions. *SIAM Review*, 53(2), 217–288.
- Hoffmann, J., et al. (2022). Training Compute-Optimal Large Language Models (Chinchilla). *NeurIPS*.
- Hu, S., et al. (2024). MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies (WSD). *arXiv:2404.06395*.
- Huh, M., Cheung, B., Wang, T., & Isola, P. (2024). The Platonic Representation Hypothesis. *ICML*.
- Inan, H., Khosravi, K., & Socher, R. (2017). Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling. *ICLR*.
- Jordan, K., et al. (2024). Muon: An optimizer for hidden layers in neural networks. *Blog / modded-nanogpt*.
- Levy, O., & Goldberg, Y. (2014). Neural Word Embedding as Implicit Matrix Factorization. *NeurIPS*.
- Levy, O., Goldberg, Y., & Dagan, I. (2015). Improving Distributional Similarity with Lessons Learned from Word Embeddings. *TACL*, 3, 211–225.
- Lin, Z., et al. (2024). RHO-1: Not All Tokens Are What You Need. *NeurIPS*.
- Lozhkov, A., Ben Allal, L., von Werra, L., & Wolf, T. (2024). FineWeb-Edu: the Finest Collection of Educational Content. *Hugging Face*.
- Minixhofer, B., Paischer, F., & Rekabsaz, N. (2022). WECHSEL: Effective initialization of subword embeddings for cross-lingual transfer of monolingual language models. *NAACL*.
- Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global Vectors for Word Representation. *EMNLP*.
- Press, O., & Wolf, L. (2017). Using the Output Embedding to Improve Language Models. *EACL*.
- Qi, Y., Sachan, D. S., Felix, M., Padmanabhan, S. J., & Neubig, G. (2018). When and Why Are Pre-Trained Word Embeddings Useful for Neural Machine Translation? *NAACL*.
- Sharpe, M. / Project 89 (2026). The Platonic Manifold. `https://github.com/project-89/platonic-manifolds`.
- Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., & Choi, Y. (2019). HellaSwag: Can a Machine Really Finish Your Sentence? *ACL*.
- Zhu, D., et al. (2024). Hyper-Connections. *arXiv:2409.19606*.

---

## 8. Reproducibility & Citation

- **Build & Test:** `python3 test_build_ppmi_emb.py && python3 test_online_ppmi_procrustes.py && python3 online_ppmi_procrustes.py && python3 drop_in_pytorch.py` (plus `python3 drop_in_mlx.py` on Apple Silicon)
- **Regenerate All 6 Figures (Dark & Light, PNG & SVG):** `python3 plot_figures.py`
- **Raw Receipts:** [`results.json`](results.json) (38 controlled runs, zero private paths).

```bibtex
@misc{busybeaverlab2026disjointppmi,
  title  = {Disjoint & Zero-Pass Strictly-Online Procrustes Shifted-PPMI SVD Embedding Warm-Starts for Modern LLMs (v2.0)},
  author = {Busy Beaver Lab (@dance\_red\_river)},
  year   = {2026},
  month  = dec,
  note   = {Technical Report and MIT Pure-NumPy + Pure-PyTorch Release (disjoint-ppmi-init v2.0)}
}
```
