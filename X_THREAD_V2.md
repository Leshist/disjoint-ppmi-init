# X Thread Draft (`v2.0`) — `disjoint-ppmi-init v2.0` (`@dance_red_river` / Busy Beaver Lab)

> **Usage:** 7 ready-to-post tweets for the **`v2.0` Mode 2 (`8×H100` Track-3 SOTA + Zipfian Tail Proof)** release. Every post is programmatically verified `<= 275` X-weighted characters (`t.co = 23` per URL). Attach `figures/fig5_online_8xh100_track3_dark.png` to Post 1 and `figures/fig6_zipfian_tail_attribution_dark.png` to Post 4.

---

### Post 1/7 *(Attach: `figures/fig5_online_8xh100_track3_dark.png`)*

```text
We pushed zero-NN PPMI embeddings onto modded-nanogpt Track-3 SOTA (8xH100, 162M untied, 1.19B tok):

• 0 external data, 0 extra passes
• 1.59s strictly-online s40 Procrustes swap
• 2,265 -> 2,240 steps (-25 vs PR #434, n=8, p=4.15e-7)
• 4.47x tighter SD

v2.0 thread 🧵
```

---

### Post 2/7 *(Text only)*

```text
2/ How Mode 2 works (pure PyTorch, DDP-safe):
• Steps 0-39: count harmonic w=5 co-occurrences from already-seen batches (21M tok)
• Step 40: HMT SVD + sqrt(count) Procrustes onto embed & lm_head (918 dead rows kept bit-exact!)
• Reset AdamW + 10-step LR warm-in. 1.59s total.
```

---

### Post 3/7 *(Text only)*

```text
3/ Multi-seed stats (n=8, seeds 0-7, zero dropped):
• s2240: 3.27823 +/- 0.00031 (M=+0.00500 >= 0.004, 8/8 LOO, p=4.15e-7)
• s2265 vs PR #434 (n=16): -0.00244 nats (Welch t=6.83, p_two=2.31e-6)
• Same-pod paired (n=3): 3/3 wins, -0.00234 (p_one=0.047, p_two=0.094, df=2)
```

---

### Post 4/7 *(Attach: `figures/fig6_zipfian_tail_attribution_dark.png`)*

```text
4/ Where does the asymptotic win live? 4-bucket attribution over 10.49M val tok (n=3 paired):
• Top 500 (57.6%): +0.00126 (-31.2%)
• 501-2k (14.4%): -0.00349 (+21.6%)
• 2k-10k (16.8%): -0.00721 (+51.9%)
• >10k (11.1%): -0.01208 (+57.6%)

Ranks >2k = 109.5% of net gain!
```

---

### Post 5/7 *(Text only)*

```text
5/ Honest caveats (1/2):
• Per-seed >2k shares: 114.8% (s0), 25.6% (s1), 125.8% (s2) — 99.2% of s1 Baseline's -1.6 SD luck (3.27664) lived in ranks >500.
• 4.47x SD collapse (F=19.96, p=5.35e-4): BOTH spectral stabilization (47.6% vocab) + fixed Track-3 shard order.
```

---

### Post 6/7 *(Text only)*

```text
6/ Honest caveats (2/2):
• H100_V9_seed1_baseline.txt has 2 blocks (pre-hotfix 3.27746 vs conservative 3.27664 reported).
• We also killed asymmetric untied PPMI (#L-08): beats single sym table s0-400, loses by s800 (4.1419/4.1523 vs 4.1399). Simple single table wins!
```

---

### Post 7/7 *(Text only)*

```text
7/ Credit: @fermionresearch (PR #434), Levy & Goldberg (2014), Sharpe (2026). Opened alongside Discussion #437 for transparent Track-3 rule review.

Track-3 PR: https://github.com/KellerJordan/modded-nanogpt/pull/439
v2.0 MIT code + 38-run JSON:
https://github.com/Leshist/disjoint-ppmi-init
```
