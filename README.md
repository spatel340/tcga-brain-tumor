# TCGA Glioblastoma Survival Analysis

**Cox, ElasticNet, and Risk Stratification from Transcriptomics**

##  Project Overview

Glioblastoma (GBM) is an aggressive brain tumor with poor prognosis and high molecular heterogeneity.
This project performs an **end-to-end survival analysis** on TCGA GBM RNA-seq data to:

* Identify genes associated with overall survival
* Build and evaluate prognostic survival models
* Compare **baseline**, **regularized**, and **sparse** approaches
* Demonstrate best practices for high-dimensional survival modeling

The emphasis is on **methodological rigor**, **honest evaluation**, and **clear scientific interpretation**.

---

## Data Sources

All data are **publicly available** from TCGA via UCSC Xena.

* **Expression**: TCGA GBM RNA-seq (HiSeqV2)
* **Clinical**: Overall survival time, event status, age

aw TCGA data are **not included** in this repository due to size.
Scripts automatically process downloaded data into compact, analysis-ready formats.

---

## Analysis Workflow

## Data Preparation

* Harmonize expression and clinical identifiers
* Filter valid survival records
* Standardize gene expression (train-only statistics)

Script: `scripts/01_prepare_expression_clinical.py`

---

### Baseline Survival Models

* Kaplan–Meier survival curves
* Age-only Cox proportional hazards model

Purpose: establish **sanity-check baselines**

Script: `scripts/03_survival_models.py`

Output:

* `km_age_split.png`
* `cox_age_only.tsv`

---

### Gene-Level Survival Screening

* Univariate Cox regression per gene
* FDR correction
* Ranking by prognostic strength

Purpose: identify individually interpretable markers

Script: `scripts/03_survival_models.py`

Output:

* `cox_gene_screen.tsv`

---

### 4️⃣ultivariate Risk Modeling (ElasticNet Cox)

* High-dimensional Cox model with ElasticNet regularization
* Cross-validated penalizer selection
* Strict train/test split (no leakage)
* Risk stratification on held-out test set

Script: `scripts/04_risk_model.py`

Outputs:

* `elasticnet_cv_summary.csv`
* `elasticnet_selected_features.csv`
* `km_elasticnet_high_low_test.png`

---

### Sparsity Ablation (Top-100 Genes)

* Refit Cox model using only top 100 genes by ElasticNet coefficient
* Same train/test split
* Performance comparison against dense model

Purpose: test **interpretability vs generalization trade-off**

Script: `scripts/06_refit_sparse_signature.py`

Outputs:

* `sparse_top100_summary.csv`
* `km_sparse_top100_high_low_test.png`

---

## Key Results (Summary)

| Model              | Description              | Test C-index |
| ------------------ | ------------------------ | ------------ |
| Age-only Cox       | Baseline clinical model  | ~0.55        |
| Top-gene insight   | Univariate screening     | ~0.65        |
| ElasticNet Cox     | Regularized multivariate | ~0.55–0.60   |
| Sparse Top-100 Cox | High interpretability    | ~0.53        |

---

## Scientific Takeaways

* GBM survival signal is **polygenic and diffuse**
* Regularization improves stability but limits interpretability
* Hard sparsification increases overfitting
* Honest train/test evaluation reveals realistic performance
* Negative results are **informative**, not failures

These conclusions are consistent with prior TCGA GBM studies and highlight the challenges of prognostic modeling in high-dimensional omics data.

---

## How to Reproduce

### Environment

```bash
conda create -n tcga-gbm python=3.11
conda activate tcga-gbm
pip install pandas numpy lifelines matplotlib seaborn scikit-learn
```

### Run analysis

```bash
python scripts/01_prepare_expression_clinical.py
python scripts/03_survival_models.py
python scripts/04_risk_model.py
python scripts/06_refit_sparse_signature.py
```

---

## Repository Structure

```
tcga-brain-tumor/
├── scripts/              # Analysis scripts
├── data/
│   ├── raw/              # (ignored) TCGA downloads
│   └── processed/        # Clean expression & clinical data
├── results/
│   ├── tables/           # Model outputs
│   └── figures/          # Kaplan–Meier plots
├── README.md
└── .gitignore
```

---

## imitations & Next Steps

* Limited sample size relative to gene count
* No external validation cohort
* Linear Cox models only (no nonlinear effects)
* Future work:

  * Multi-omics integration (CNV, methylation)
  * External validation (CGGA)
  * Time-dependent AUC and calibration
  * Pathway-level modeling

---

## Author

**Shivam Patel**
GitHub: [https://github.com/spatel340](https://github.com/spatel340)


