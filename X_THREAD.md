# X Thread Draft — `disjoint-ppmi-init` (`@dance_red_river` / Busy Beaver Lab)

> **Usage:** 7 ready-to-post tweets. Every post is strictly `<= 276` characters (X `t.co=23` verified: 260, 272, 271, 273, 265, 264, 265 chars). Attach the listed dark-mode PNG from `figures/` to Posts 1, 4, 5, and 6 (dark PNGs match X dark mode cleanly). Replace `Leshist` in Post 7 with your GitHub username before posting.

---

### Post 1/7 *(Attach: `figures/fig1_causal_and_generality_dark.png`)*

```text
28-38s on CPU (pure NumPy, 0 extra FLOPs/params): warm-start LLM embeddings with a disjoint shifted-PPMI SVD.

Across 23 controlled runs (12 diagnostics):
• -0.020 BPB @ 30M
• Survives 630M Chinchilla
• Strong 5x transfer @ 151M
• Transfers to AdamW & untied 🧵
```

---

### Post 2/7 *(Text only)*

```text
2/ Skeptic #1: "Isn't this just nicer singular values or exact RMS=0.020?"

We shuffled the rows of the exact same PPMI matrix (bit-identical stable_rank=26.90, rms=0.020).

Result: +0.0045 nats WORSE than Gaussian; optimizer erased it (cos0 0.457->0.282). Purely lexical!
```

---

### Post 3/7 *(Text only)*

```text
3/ Same-shard vs. disjoint shards:

PPMI on the exact same GPU shards recovers 82.6% of the BPB win (-0.0165 BPB, 0 extra tok).

Disjoint shards add -0.0035 BPB (NLL edge replicated by #S-03) & +0.68 pp Avg4 (1-seed). Unigram Val-KL shows no leak; 200M CPU tok saturates.
```

---

### Post 4/7 *(Attach: `figures/fig2_chinchilla_630m_and_retention_dark.png`)*

```text
4/ "Doesn't step-0 init wash out by Chinchilla?"

Resumed both 31.6M models to 630M tok (20 tok/param):
• Still leads -0.0135 BPB (-1.34 PPL); Avg4 39.12% (+0.17 pp, within 1-seed SE)
• 196.6M fewer plateau tok (crosses final loss @ 583M)
• 100%-disjoint s9100: -0.0137 BPB
```

---

### Post 5/7 *(Attach: `figures/fig3_scale_transfer_30m_to_151m_dark.png`)*

```text
5/ Strong transfer at 5x scale (151.5M, 20L×768d, 325M tok = 2.15 tok/p, emb share -2.4x):

• -0.0196 BPB (1.0429 vs 1.0626); Avg4 40.08% (+0.46 pp, 1-seed)
• Matched 196.6M tok: -0.0248 vs -0.0205 BPB
• Matched ~1.7 tok/p: -0.0212 vs -0.0437 BPB (tracks emb share)
```

---

### Post 6/7 *(Attach: `figures/fig4_untied_2x2_and_sensitivity_dark.png`)*

```text
6/ s800 diagnostic screens (52.4M tok):

• Plain AdamW: -0.265 nats (-21.4 PPL; 1.92x Muon @ s800, 1.21x iso-loss)
• Vanilla 1-stream Llama: -0.128 nats (92.6% of mHC2)
• Untied 2x2: BOTH tok_emb & lm_head = -0.183 nats (modest 106.1% synergy; 1.19x tied iso-loss)
```

---

### Post 7/7 *(Text only)*

```text
7/ Credit: Levy & Goldberg (2014), Levy et al. (2015), Huh et al. (2024) & Sharpe's Platonic Manifold (2026).

Caveats: single-seed full runs; tested to 151.5M/630M on FineWeb-Edu 32k BPE; >=1B & GloVe baseline open.

MIT code & 23-run JSON:
https://github.com/Leshist/disjoint-ppmi-init
```
