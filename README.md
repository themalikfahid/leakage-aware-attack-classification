# Leakage-Aware Three-Class Cybersecurity Attack Classification

**Explainable machine learning, rigorous statistical validation and an AES-256-GCM security layer for DDoS, Malware and Intrusion records.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange) ![SHAP](https://img.shields.io/badge/explainability-SHAP-green) ![AES-256-GCM](https://img.shields.io/badge/security-AES--256--GCM-red) ![Reproducible](https://img.shields.io/badge/seed-42-lightgrey)

This repository contains the full, reproducible code for the paper:

> *Explainable Machine Learning for Three-Class Cybersecurity Attack Classification: A Leakage-Aware Evaluation of DDoS, Malware, and Intrusion Records*

Most studies on this dataset report a headline accuracy and stop there. This project asks a harder question: **is the model learning real attack behaviour, or exploiting shortcuts and noise?** To answer it, the pipeline combines leakage-aware feature policies, five model families, bootstrap confidence intervals, permutation and binomial significance tests, univariate association tests, SHAP explanations and a feature-selection study. Every learned step is fitted on training data only.

---

## Key findings

| Finding | Evidence |
|---|---|
| No model beats chance | Best test macro-F1 is 0.346 (chance = 0.333). Selected model: 0.338, 95% CI [0.325, 0.349] |
| Not statistically significant | Binomial test p = 0.21; label-permutation test p = 0.24 |
| Labels are independent of every feature | 19 chi-square / Kruskal–Wallis tests; none significant after Bonferroni correction; Cramér's V ≤ 0.018 |
| Possible label-proxy fields cause no leakage | Alert, signature, action and IDS/IPS fields change macro-F1 by less than 0.02 (within CI) |
| SHAP still ranks features at chance level | Attributions ≤ 0.012 log-odds: explanations are only meaningful once predictive validity is established |
| AES-256-GCM beats DES and 3DES | About 180× faster than DES, detects tampering, about 2% pipeline overhead |

**Conclusion:** the `cybersecurity_attacks` dataset (described as synthetic by its publisher) contains no learnable signal for *Attack Type*. Any accuracy well above 33% reported on it should be checked for leakage, test-set reuse or overfitting. The dataset is useful for teaching pipeline construction, leakage auditing and security engineering, but not for claims about detecting real attacks.

---

## Methodology

```
CSV ──► AES-256-GCM decrypt (in memory)
      ──► feature engineering (timestamp parts, presence flags, browser family)
      ──► stratified 70 / 15 / 15 split (seed 42)
      ──► Restricted features │ Expanded features (+ possible label proxies)
      ──► Majority · Logistic Regression · Random Forest · Gradient Boosting · MLP
            (5-fold CV hyperparameter search on training data only)
      ──► model selection on validation macro-F1
      ──► test: accuracy, macro-F1, bootstrap CI, per-class metrics, confusion matrix
      ──► binomial + permutation tests · association tests · MI feature selection · TreeSHAP
      ──► model artefact: SHA-256 digest + AES-256-GCM seal
```

**Feature policy**
- **Restricted:** ports, packet length, protocol, packet type, traffic type, hour, weekday, month and year (plausible pre-decision observations).
- **Expanded:** restricted features plus anomaly score, attack signature, action taken, severity, network segment, log source, browser family, and malware/alert/firewall/IDS/proxy presence flags.
- **Excluded:** IP addresses, user names, payload text and geo-location. These are unique identifiers that a model could memorise, and they are personal data.

## Security layer: why AES-256-GCM over DES

| Property | AES-256-GCM | DES-CBC | 3DES-CBC |
|---|---|---|---|
| Effective key (bits) | 256 | 56 | 112 |
| Block size (bits) | 128 | 64 | 64 |
| Encrypt throughput (MB/s) | 5,066 | 28 | 10 |
| Tamper detection | Yes (authenticated) | No | No |
| NIST status | Approved | Withdrawn | Disallowed |

AES-256-GCM is applied in three places:
1. **Dataset at rest:** the encrypted CSV is decrypted only in memory (10 ms).
2. **Field-level encryption:** 260,149 identifier cells are encrypted with a fresh nonce per cell and the column name as associated data (1.6 µs per cell).
3. **Model artefact:** the model's SHA-256 digest is bound as associated data, so any modification is detected when the model is loaded.

---

## Repository structure

```
├── src/
│   ├── train_models.py      # training, evaluation, statistical tests, SHAP, feature selection
│   ├── secure_pipeline.py   # AES-256-GCM pipeline + AES vs DES vs 3DES benchmark
│   └── make_figures.py      # six single-column figures (PDF, PNG, SVG)
├── results/                 # CSV/JSON outputs used in the paper
├── figures/                 # Fig. 1–6 as SVG (regenerate PDF/PNG with make_figures.py)
├── requirements.txt
└── README.md
```

## Reproduce

```bash
git clone https://github.com/themalikfahid/leakage-aware-attack-classification.git
cd leakage-aware-attack-classification
pip install -r requirements.txt

# dataset (not redistributed here)
git clone https://github.com/incribo-inc/cybersecurity_attacks.git data

python src/train_models.py    data/cybersecurity_attacks.csv results   # ~5 min on 2 CPU cores
python src/secure_pipeline.py data/cybersecurity_attacks.csv results
python src/make_figures.py    results figures
```

All randomness is fixed with seed 42. Cryptographic timings depend on hardware: AES benefits from AES-NI instructions.

## Figures

| | |
|---|---|
| ![Class distribution](figures/fig1_class_distribution.svg) | ![Model comparison](figures/fig2_model_comparison.svg) |
| ![Confusion matrix](figures/fig3_confusion_matrix.svg) | ![SHAP importance](figures/fig4_shap_importance.svg) |
| ![Feature selection](figures/fig5_feature_selection.svg) | ![Crypto throughput](figures/fig6_crypto_throughput.svg) |

## Data availability

Dataset: [incribo-inc/cybersecurity_attacks](https://github.com/incribo-inc/cybersecurity_attacks) (40,000 records, 25 columns; described by its publisher as synthetic).

## Security note

Never commit encryption keys. Load them from an environment variable or a key-management service, and never reuse a nonce with the same key.
