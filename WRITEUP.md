# Disjoint Zero-NN Shifted-PPMI SVD Embedding Warm-Starts for Modern LLMs

**Busy Beaver Lab (`@dance_red_river`)** · **December 2026** · **MIT License** · **Code & Data:** [`build_ppmi_emb.py`](build_ppmi_emb.py), [`results.json`](results.json)

---

## Abstract

Standard Transformer pretraining initializes token embeddings as isotropic Gaussian noise $\mathcal{N}(0, 0.02^2)$, forcing gradient descent to spend tens of millions of tokens learning basic lexical topology before higher-layer circuits can stabilize. We evaluate a zero-neural-network alternative: running a **28–38 second pure-NumPy CPU pass** that computes a harmonic window-5 shifted-PPMI truncated SVD ($E = U_D \Sigma_D^{0.5}$) over `200M` **disjoint** training tokens, enforces exact per-row $\text{RMS} = 0.020000$, and drops the matrix directly into `tok_emb` (and `lm_head` for untied models) with **zero additional model FLOPs or parameters** (wall-clock within run-to-run variance) and **zero inference overhead**.

Across **23 controlled runs** and **12 targeted diagnostic ablations** (`#S-01`–`#S-12`) on FineWeb-Edu 10BT (32k BPE, RoPE, SwiGLU, QK-Norm, Muon/AdamW, WSD `1 - sqrt(t) -> 0`), anchoring our primary claims on low-variance `327,680`-token validation NLL/BPB:
1. **Causal Lexical Geometry (`#S-04`):** Randomly permuting the rows of the exact same PPMI matrix (bit-identical `stable_rank = 26.90`, `sv0 = 13.68`, `row_rms = 0.020000`) eliminates the entire gain (`+0.0045` nats worse than Gaussian) and causes the optimizer to actively erase the scrambled basis (`emb_cos0 = 0.2815` vs. `0.4573`), ruling out spectral or unit-sphere conditioning artifacts.
2. **Same-Shard Geometry + Disjoint Advantage (`#S-01`–`#S-03`):** Strict same-shard PPMI (zero extra tokens) delivers `−0.0165 BPB` (`−0.01648`, `82.6%` of the BPB gain), while building PPMI on *disjoint* train shards adds `−0.0035 BPB` (`−0.0109 nats`, independently replicated at `s800` by `#S-03` at `−0.0154 nats`) and `+0.68 pp Avg4` over same-shard in our single-seed 200M run, with no unigram validation-KL proximity confound and manifold saturation by `200M` tokens.
3. **Chinchilla Durability (`#S-07`):** At full Chinchilla `630.06M` tokens (`20 tok/param` on `31.6M`), Disjoint PPMI retains **`−0.01352 BPB`** (`1.08903` vs `1.10255 BPB`, `−1.34 PPL`), stays directionally positive on 5,886-example `Avg4` (`39.12%` vs `38.95%`, `+0.17 pp` within single-seed SE), and matches baseline's `504.6M`-token WSD plateau loss with **`196.6M` fewer plateau tokens** (crossing baseline's final post-cooldown loss at `583.3M` tokens).
4. **Strong Transfer at 5× Parameter Scale (`#S-08`):** Scaling to `151.5M` parameters (`20L × 768d`, `325.1M` tokens = `2.15 tok/param`, where embedding share drops `2.4×` from `39.8%` to `16.6%`) yields **`−0.01964 BPB`** (`1.0429` vs `1.0626 BPB`, `−1.70 PPL`) and `40.08%` vs `39.62% Avg4` (`+0.46 pp`, `PIQA 60.17%`, `HS-500 33.40%`). At matched `196.6M` absolute tokens, `151.5M` (`−0.0248 BPB`) exceeds `31.6M` (`−0.0205 BPB`); at matched `~1.7 tok/param`, `151.5M` (`−0.0212 BPB`) is `~2.1×` smaller than `31.6M` (`−0.0437 BPB`), closely tracking the `2.4×` drop in embedding share.
5. **Untied Synergy & Cross-Regime Generality (`#S-09`–`#S-12`):** On untied `2×2` models (`>1B` style, `s800`), initializing **both** `tok_emb` and `lm_head` from the same PPMI table yields **`−0.1829 nats`** (modest single-seed super-additivity of `−0.0106 nats`, **`106.1%`** of additive sum; `1.33×` tied at fixed `s800` / `1.19×` at iso-loss `~4.31`). The method transfers cleanly to standard 1-stream Llama (`92.6%` of 2-stream mHC at `s800`) and to plain AdamW (**`−0.2651 nats` / `−21.4 PPL`**, `1.92×` Muon at fixed `s800` / `1.21×` at iso-loss `~4.52`).

---

## 1. Introduction & Positioning vs. Prior Art

Modern LLM pretraining recipes heavily optimize attention, residual pathways, schedules, and matrix optimizers (RoPE, SwiGLU, QK-Norm, WSD cooldown, Muon, mHC), yet almost universally leave one of the largest single parameter blocks in small-to-medium models — the vocabulary embedding table (`tok_emb`, `16.6%–39.8%` of parameters) — initialized as blind i.i.d. Gaussian noise.

We draw an explicit line between **established prior art** and **what this empirical study contributes**:

- **Prior Art:**
  - *Distributional matrix factorization & SPPMI hyperparameters:* Levy & Goldberg (NeurIPS 2014) showed that Skip-Gram with Negative Sampling (SGNS) implicitly factorizes a shifted Pointwise Mutual Information (SPPMI) matrix, and **Levy, Goldberg & Dagan (TACL 2015)** systematically characterized how context window $w$, negative-sample shift $k$, and eigenvalue exponent ($p = 0.5$ vs. $p = 0.0$) govern truncated-SVD word embeddings — behavior we directly re-observe inside modern Transformer pretraining (`#S-05`, `#S-12`). Related spectral/count factorizations include GloVe (Pennington et al., EMNLP 2014) and Eigenwords (Dhillon et al., JMLR 2015), with scalable randomized SVD from Halko, Martinsson & Tropp (SIAM Review 2011).
  - *Weight tying & embedding warm-starts:* Weight tying between input and output embeddings was established by Press & Wolf (EACL 2017) and Inan, Khosravi & Socher (ICLR 2017). Classical static embedding warm-starts in neural sequence models were analyzed by Qi et al. (NAACL 2018), while modern cross-model subword embedding transfer includes WECHSEL (Minixhofer et al., NAACL 2022), FVT (Gee et al., EMNLP 2022), and FOCUS (Dobler & de Melo, EMNLP 2023) — all of which transfer from existing *neural* source models rather than a zero-NN corpus SVD.
  - *Platonic representations & zero-NN manifold alignment:* Huh et al. (ICML 2024, *The Platonic Representation Hypothesis*) argued that diverse deep networks converge toward aligned statistical representations. Michael Sharpe / Project 89 (Dec 2026, *The Platonic Manifold*, `github.com/project-89/platonic-manifolds`) demonstrated that simple zero-NN distributional PPMI SVD / coupled-oscillator geometry recovers `92–93%` Top-1 alignment to GPT-2's trained `wte` embeddings up to an orthogonal rotation (measured on single-word GPT-2 tokens rather than all 50k BPE subwords).
- **What Remained Unproven:** Static alignment to an already-trained GPT-2 does *not* show that a classical CPU SVD helps — or survives — as a step-0 initializer inside modern BPE-tokenized, RoPE + QK-Norm + Muon + WSD pretraining loops. Conventional wisdom predicts that aggressive optimizers and WSD `lr -> 0` cooldown wash out step-0 initializations, that early gains are merely norm/spectral conditioning artifacts, or that benefits disappear at wider model scales or when `tok_emb` and `lm_head` are untied.
- **Our Contribution:** We release a zero-dependency exact-RMS warm-start recipe ([`build_ppmi_emb.py`](build_ppmi_emb.py)) and conduct a **23-run, 12-ablation controlled study** isolating causal lexical geometry (`#S-04`), same-shard vs. disjoint effects (`#S-01`–`#S-03`), Chinchilla `20 tok/param` durability (`#S-07`), `5×` scale transfer (`#S-08`), optimizer & architecture generality (`#S-09`, `#S-11`), untied `tok_emb + lm_head` 2×2 decomposition (`#S-10`), and one-at-a-time hyperparameter sensitivity (`#S-05`, `#S-12`).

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

---

## 5. Complete 23-Run Experimental Ledger

Every run ID below matches [`results.json`](results.json) verbatim (note: `-p3-` in historical run IDs is an internal experiment-series tag from our training harness):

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

---

## 6. Honest Limitations, Missing Controls & Open Questions

1. **Missing Competing Warm-Start Baselines:** We benchmarked against standard Gaussian $\mathcal{N}(0, 0.02^2)$, not competing static embeddings (GloVe, SGNS/Word2Vec, fastText) or cross-model subword transfer (WECHSEL, FVT, FOCUS). Comparing CPU shifted-PPMI SVD directly against GloVe/SGNS on identical FineWeb-Edu shards is an important next check.
2. **Single-Seed Full-Horizon Runs:** Multi-seed replication (`#S-06`, `seed = 1337`) was verified at `s800` (`95.5%` replication), whereas full `200M`, `630M`, and `151.5M` cooldown runs are single-seed (`n = 1`). Consequently, our primary statistical claims rest on low-variance `327,680`-token validation NLL/BPB, while downstream `Avg4` deltas (`+0.17` to `+0.46 pp`) are reported transparently within `±0.7–1.0 pp` paired standard error.
3. **Scale & Overtraining Ceiling:** We verified durability up to `151.5M` parameters (`20L × 768d`, `325.1M` tokens = `2.15 tok/param`) and Chinchilla `20 tok/param` (`630.06M` tokens at `31.6M`). Full Chinchilla at `151.5M` (`3.03B` tokens), `>=1B` parameters, and extreme overtraining (`100–500 tok/param` / `1T–15T` tokens) remain open empirical tests — particularly since matched-`tok/param` gains scaled roughly with embedding parameter share (`2.1×` vs. `2.4×`).
4. **Full-Horizon vs. `s800` Screen Split:** Primary claims (`#S-01`, `#S-02`, `#S-07`, `#S-08`, `#S-09b`) completed full `200M–630M` WSD cooldowns and 5,886-example evals. Mechanistic controls (`#S-03`–`#S-06`, `#S-09a`, `#S-10`–`#S-12`) are controlled `52.4M`-token (`s800`) screens; full cooldown and multi-seed confirmation of `#S-10` untied synergy and `#S-09a` plain AdamW (with tuned LR) remain natural follow-ups.
5. **Asymmetric Untied Initialization `(U_D Σ_D^{0.5}, V_D Σ_D^{0.5})`:** Because shifted-PPMI $M$ is symmetric indefinite ($M \approx (U_D \Sigma_D^{1/2})(V_D \Sigma_D^{1/2})^\top$ with $v_k = \operatorname{sign}(\lambda_k) u_k$), initializing untied models asymmetrically with `tok_emb = U_D Σ_D^{0.5}` and `lm_head = V_D Σ_D^{0.5}` — preserving the signs of negative/bipartite eigenmodes rather than symmetric `(U_D Σ_D^{0.5}, U_D Σ_D^{0.5})` — is an untested, theoretically motivated follow-up to `#S-10`.
6. **Disjoint Mechanism Isolation:** Separating `2×` unique-token lexical coverage (`400M` vs. `200M`) from hypothesized mild same-shard overfitting requires testing same-shard vs. disjoint PPMI at matched total unique-token exposure (e.g., `100M` same-shard vs. `100M` disjoint).
7. **Single Language & Vocabulary Size:** All experiments used English FineWeb-Edu 10BT with a `32,768`-vocab BPE tokenizer. Multilingual corpora, code-heavy mixes, and `128k–256k` vocabularies have not yet been benchmarked (dense `float32` $V \times V$ memory scales as $4 V^2$: `4.3 GB` at $V=32\text{k}$ vs. `65.8 GB` at $V=128\text{k}$, where sparse-matrix SVD is preferable).
8. **Strict Zero-Extra-Token Competitive Tracks:** In benchmark tracks that forbid touching any tokens outside the training stream (e.g. `modded-nanogpt` Track 3), same-shard PPMI still recovers `82.6%` of the BPB gain (`−0.0165 BPB`), or an online early-step Orthogonal Procrustes injection could be explored without pre-reading future shards.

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

- **Build & Test:** `python3 test_build_ppmi_emb.py && python3 drop_in_pytorch.py` (plus `python3 drop_in_mlx.py` on Apple Silicon)
- **Regenerate All 4 Figures (Dark & Light, PNG & SVG):** `python3 plot_figures.py`
- **Raw Receipts:** [`results.json`](results.json) (23 runs, zero private paths).

```bibtex
@misc{busybeaverlab2026disjointppmi,
  title  = {Disjoint Zero-NN Shifted-PPMI SVD Embedding Warm-Starts for Modern LLMs},
  author = {Busy Beaver Lab (@dance\_red\_river)},
  year   = {2026},
  month  = dec,
  note   = {Technical Report and MIT Pure-NumPy Release (disjoint-ppmi-init)}
}
```
