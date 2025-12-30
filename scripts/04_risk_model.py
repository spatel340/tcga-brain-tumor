import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index

RNG = np.random.default_rng(7)

EXP = Path("data/processed/expression_gbm.tsv")           # genes x patients
CLN = Path("data/processed/clinical_gbm.tsv")            # patient_barcode, OS_time, OS_event, age
COX_SCREEN = Path("results/tables/cox_gene_screen.tsv")  # produced in milestone 4
OUT_T = Path("results/tables")
OUT_F = Path("results/figures")
OUT_T.mkdir(parents=True, exist_ok=True)
OUT_F.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Helpers
# ----------------------------
def stratified_split(df, frac_test=0.2, seed=7):
    """Stratify by OS_event so event rate is similar in train/test."""
    rng = np.random.default_rng(seed)
    idx_event = df.index[df["OS_event"] == 1].to_numpy()
    idx_cens = df.index[df["OS_event"] == 0].to_numpy()

    n_test_e = max(1, int(round(len(idx_event) * frac_test)))
    n_test_c = max(1, int(round(len(idx_cens) * frac_test)))

    test_e = rng.choice(idx_event, size=n_test_e, replace=False)
    test_c = rng.choice(idx_cens, size=n_test_c, replace=False)

    test_idx = np.concatenate([test_e, test_c])
    train_idx = df.index.difference(test_idx)

    return train_idx, test_idx

def zscore_train_apply(X_train, X_test):
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0).replace(0, 1.0)
    return (X_train - mu) / sd, (X_test - mu) / sd

# ----------------------------
# Load
# ----------------------------
expr = pd.read_csv(EXP, sep="\t", index_col=0)  # genes x patients
clin = pd.read_csv(CLN, sep="\t")

# Basic cleaning
clin = clin.copy()
clin["OS_time"] = pd.to_numeric(clin["OS_time"], errors="coerce")
clin["OS_event"] = pd.to_numeric(clin["OS_event"], errors="coerce")
clin["age"] = pd.to_numeric(clin["age"], errors="coerce")
clin = clin.dropna(subset=["OS_time", "OS_event"])
clin = clin[clin["OS_time"] > 0]

# Align
common = expr.columns.intersection(clin["patient_barcode"])
clin = clin[clin["patient_barcode"].isin(common)].drop_duplicates("patient_barcode").copy()
expr = expr[clin["patient_barcode"].tolist()]  # order

print(f"Patients: {clin.shape[0]} | Events: {int(clin['OS_event'].sum())}")

# ----------------------------
# Train/test split (NO leakage)
# ----------------------------
train_idx, test_idx = stratified_split(clin, frac_test=0.2, seed=7)
train = clin.loc[train_idx].copy()
test = clin.loc[test_idx].copy()

print(f"Train n={train.shape[0]} (events={int(train['OS_event'].sum())}), "
      f"Test n={test.shape[0]} (events={int(test['OS_event'].sum())})")

# ----------------------------
# Feature selection on TRAIN ONLY
# Baseline: take top K genes from Cox screen, but re-fit weights on train
# ----------------------------
if not COX_SCREEN.exists():
    raise SystemExit(f"Missing {COX_SCREEN}. Run scripts/03_survival_models.py first.")

screen = pd.read_csv(COX_SCREEN, sep="\t")

# Prefer FDR column if present; otherwise fall back to p_value
if "padj_fdr" in screen.columns:
    screen = screen.sort_values("padj_fdr")
else:
    screen = screen.sort_values("p_value")

K = 10  # baseline signature size (small, interpretable)
top_genes = [g for g in screen["gene"].tolist() if g in expr.index][:K]
if len(top_genes) < 5:
    raise SystemExit(f"Too few genes found in expression matrix from screen. Found {len(top_genes)}.")

# Build design matrices (patients x genes)
X_train = expr.loc[top_genes, train["patient_barcode"]].T
X_test  = expr.loc[top_genes, test["patient_barcode"]].T

# Standardize using TRAIN stats only (no leakage)
X_train_z, X_test_z = zscore_train_apply(X_train, X_test)

# Cox model on train with penalizer for stability
df_train = train[["OS_time", "OS_event", "age"]].reset_index(drop=True)
df_train = pd.concat([df_train, X_train_z.reset_index(drop=True)], axis=1)

use_age = df_train["age"].notna().sum() >= 20 and df_train["age"].nunique() > 5
cols_for_fit = ["OS_time", "OS_event"] + (["age"] if use_age else []) + top_genes
df_train_fit = df_train[cols_for_fit].copy()

cph = CoxPHFitter(penalizer=0.1)
cph.fit(df_train_fit, duration_col="OS_time", event_col="OS_event")

coef = cph.params_.copy()

# Risk score = linear predictor (X * beta)
def risk_score(df_clin, X_z):
    # Build linear predictor from available coefficients
    s = np.zeros(X_z.shape[0], dtype=float)
    for g in top_genes:
        if g in coef.index:
            s += X_z[g].values * coef[g]
    if use_age and "age" in coef.index:
        s += df_clin["age"].values * coef["age"]
    return s

train_scores = risk_score(train, X_train_z)
test_scores  = risk_score(test, X_test_z)

train_out = train.copy()
test_out = test.copy()
train_out["risk_score"] = train_scores
test_out["risk_score"] = test_scores

# Evaluate (C-index): higher risk should correspond to earlier death
# lifelines concordance_index expects higher score = longer survival by default,
# so we pass -risk_score so higher value means longer survival.
cindex_train = concordance_index(train_out["OS_time"], -train_out["risk_score"], train_out["OS_event"])
cindex_test  = concordance_index(test_out["OS_time"],  -test_out["risk_score"],  test_out["OS_event"])

print(f"C-index train: {cindex_train:.3f}")
print(f"C-index test : {cindex_test:.3f}")

# Save model + evaluation summary
summary = pd.DataFrame([{
    "n_train": train_out.shape[0],
    "n_test": test_out.shape[0],
    "events_train": int(train_out["OS_event"].sum()),
    "events_test": int(test_out["OS_event"].sum()),
    "k_genes": len(top_genes),
    "use_age": bool(use_age),
    "cindex_train": cindex_train,
    "cindex_test": cindex_test
}])
summary.to_csv(OUT_T / "riskmodel_baseline_summary.csv", index=False)

pd.DataFrame({"gene": top_genes}).to_csv(OUT_T / "riskmodel_baseline_genes.csv", index=False)
coef.reset_index().rename(columns={"index":"feature", 0:"coef"}).to_csv(OUT_T / "riskmodel_baseline_coefs.csv", index=False)

# Save per-patient scores
train_out.to_csv(OUT_T / "riskmodel_train_scores.tsv", sep="\t", index=False)
test_out.to_csv(OUT_T / "riskmodel_test_scores.tsv", sep="\t", index=False)

# ----------------------------
# KM plot: high vs low risk using TRAIN median threshold (no leakage)
# ----------------------------
thr = np.median(train_out["risk_score"])
test_out["risk_group"] = np.where(test_out["risk_score"] >= thr, "High risk", "Low risk")

kmf = KaplanMeierFitter()
plt.figure(figsize=(6.6, 5.0))
for grp in ["Low risk", "High risk"]:
    m = test_out["risk_group"] == grp
    kmf.fit(test_out.loc[m, "OS_time"], event_observed=test_out.loc[m, "OS_event"], label=grp)
    kmf.plot_survival_function(ci_show=False)

# log-rank on test
m_hi = test_out["risk_group"] == "High risk"
m_lo = test_out["risk_group"] == "Low risk"
lr = logrank_test(
    test_out.loc[m_lo, "OS_time"], test_out.loc[m_hi, "OS_time"],
    event_observed_A=test_out.loc[m_lo, "OS_event"],
    event_observed_B=test_out.loc[m_hi, "OS_event"],
)

plt.title(f"Test set KM: baseline risk model (p={lr.p_value:.3g})")
plt.xlabel("Time (days)")
plt.ylabel("Survival probability")
plt.tight_layout()
plt.savefig(OUT_F / "km_risk_high_low_test.png", dpi=220)

print("Wrote:", OUT_F / "km_risk_high_low_test.png")
print("Wrote:", OUT_T / "riskmodel_baseline_summary.csv")
