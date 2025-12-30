import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index

RNG = np.random.default_rng(7)

EXP = Path("data/processed/expression_gbm.tsv")   # genes x patients
CLN = Path("data/processed/clinical_gbm.tsv")    # patient_barcode OS_time OS_event age
OUT_T = Path("results/tables")
OUT_F = Path("results/figures")
OUT_T.mkdir(parents=True, exist_ok=True)
OUT_F.mkdir(parents=True, exist_ok=True)

def stratified_split(df, frac_test=0.2, seed=7):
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

def zscore_fit_apply(X_train, X_test):
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0).replace(0, 1.0)
    return (X_train - mu) / sd, (X_test - mu) / sd, mu, sd

def kfold_indices(n, k=5, seed=7):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    return folds

# ----------------------------
# Load + align
# ----------------------------
expr = pd.read_csv(EXP, sep="\t", index_col=0)   # genes x patients
clin = pd.read_csv(CLN, sep="\t").copy()

clin["OS_time"] = pd.to_numeric(clin["OS_time"], errors="coerce")
clin["OS_event"] = pd.to_numeric(clin["OS_event"], errors="coerce")
clin["age"] = pd.to_numeric(clin["age"], errors="coerce")
clin = clin.dropna(subset=["OS_time", "OS_event"])
clin = clin[clin["OS_time"] > 0]

common = expr.columns.intersection(clin["patient_barcode"])
clin = clin[clin["patient_barcode"].isin(common)].drop_duplicates("patient_barcode").copy()
expr = expr[clin["patient_barcode"].tolist()]

print(f"Patients: {clin.shape[0]} | Events: {int(clin['OS_event'].sum())}")

# ----------------------------
# Holdout split (same as baseline)
# ----------------------------
train_idx, test_idx = stratified_split(clin, frac_test=0.2, seed=7)
train = clin.loc[train_idx].copy().reset_index(drop=True)
test = clin.loc[test_idx].copy().reset_index(drop=True)

print(f"Train n={train.shape[0]} (events={int(train['OS_event'].sum())}), "
      f"Test n={test.shape[0]} (events={int(test['OS_event'].sum())})")

# ----------------------------
# TRAIN-only feature prefilter (reduced to improve stability)
# ----------------------------
Xtr_full = expr[train["patient_barcode"].tolist()].T   # patients x genes
gene_var = Xtr_full.var(axis=0)

topN = 2000
top_genes = gene_var.sort_values(ascending=False).head(topN).index.tolist()

X_train = Xtr_full[top_genes]
X_test = expr[test["patient_barcode"].tolist()].T[top_genes]

# z-score using TRAIN stats only
X_train_z, X_test_z, mu, sd = zscore_fit_apply(X_train, X_test)

# Build modeling frames
base_cols = ["OS_time", "OS_event"]
use_age = train["age"].notna().sum() >= 20 and train["age"].nunique() > 5

df_train_base = train[base_cols + (["age"] if use_age else [])].copy()
df_test_base  = test[base_cols + (["age"] if use_age else [])].copy()

df_train = pd.concat([df_train_base.reset_index(drop=True),
                      X_train_z.reset_index(drop=True)], axis=1)
df_test  = pd.concat([df_test_base.reset_index(drop=True),
                      X_test_z.reset_index(drop=True)], axis=1)

# ----------------------------
# ElasticNet Cox tuning (stronger sparsity)
# ----------------------------
l1_ratio = 0.8  # more L1 => fewer selected genes
penalizers = [0.3, 1.0, 3.0, 10.0]

folds = kfold_indices(df_train.shape[0], k=5, seed=7)

cv_rows = []
for pen in penalizers:
    cidxs = []
    n_selected = []

    for i in range(len(folds)):
        val_idx = folds[i]
        tr_idx = np.setdiff1d(np.arange(df_train.shape[0]), val_idx)

        dtr = df_train.iloc[tr_idx].copy()
        dval = df_train.iloc[val_idx].copy()

        cph = CoxPHFitter(penalizer=pen, l1_ratio=l1_ratio)
        try:
            cph.fit(dtr, duration_col="OS_time", event_col="OS_event")

            rs_val = cph.predict_partial_hazard(dval).values.ravel()
            cidx = concordance_index(dval["OS_time"], -rs_val, dval["OS_event"])
            cidxs.append(cidx)

            params = cph.params_
            feat = params.index.difference(["age"]) if use_age and "age" in params.index else params.index
            n_selected.append(int((params.loc[feat].abs() > 1e-9).sum()))
        except Exception:
            cidxs.append(np.nan)
            n_selected.append(0)

    cv_rows.append({
        "penalizer": pen,
        "l1_ratio": l1_ratio,
        "cv_cindex_mean": float(np.nanmean(cidxs)),
        "cv_cindex_std": float(np.nanstd(cidxs)),
        "cv_failures": int(np.isnan(cidxs).sum()),
        "n_selected_mean": float(np.mean(n_selected)),
    })

cv_df = pd.DataFrame(cv_rows).sort_values("cv_cindex_mean", ascending=False)
cv_df.to_csv(OUT_T / "elasticnet_cv_summary.csv", index=False)

best_pen = float(cv_df.iloc[0]["penalizer"])
print("\nCV summary (top rows):")
print(cv_df.head(10))
print(f"\nBest penalizer: {best_pen} (l1_ratio={l1_ratio})")

# ----------------------------
# Fit final model on TRAIN with best penalizer
# ----------------------------
cph = CoxPHFitter(penalizer=best_pen, l1_ratio=l1_ratio)
cph.fit(df_train, duration_col="OS_time", event_col="OS_event")

rs_train = cph.predict_partial_hazard(df_train).values.ravel()
rs_test  = cph.predict_partial_hazard(df_test).values.ravel()

cindex_train = concordance_index(df_train["OS_time"], -rs_train, df_train["OS_event"])
cindex_test  = concordance_index(df_test["OS_time"],  -rs_test,  df_test["OS_event"])

print(f"\nElasticNet Cox C-index train: {cindex_train:.3f}")
print(f"ElasticNet Cox C-index test : {cindex_test:.3f}")

# Save non-zero coefficients (excluding age)
params = cph.params_.sort_values(key=lambda s: s.abs(), ascending=False)
if use_age and "age" in params.index:
    params_feat = params.drop(index=["age"])
else:
    params_feat = params

selected = params_feat[params_feat.abs() > 1e-9].copy()
selected_df = selected.reset_index()
selected_df.columns = ["feature", "coef"]
selected_df.to_csv(OUT_T / "elasticnet_selected_features.csv", index=False)

# Save per-patient test scores (log hazard ~ linear predictor)
test_scores = test.copy()
test_scores["risk_score"] = np.log(rs_test + 1e-12)
test_scores.to_csv(OUT_T / "elasticnet_test_scores.tsv", sep="\t", index=False)

# KM split on TRAIN median threshold (no leakage)
thr = np.median(np.log(rs_train + 1e-12))
test_group = np.where(np.log(rs_test + 1e-12) >= thr, "High risk", "Low risk")

kmf = KaplanMeierFitter()
plt.figure(figsize=(6.6, 5.0))
for grp in ["Low risk", "High risk"]:
    m = (test_group == grp)
    kmf.fit(test.loc[m, "OS_time"], event_observed=test.loc[m, "OS_event"], label=grp)
    kmf.plot_survival_function(ci_show=False)

lr = logrank_test(
    test.loc[test_group=="Low risk", "OS_time"],
    test.loc[test_group=="High risk", "OS_time"],
    event_observed_A=test.loc[test_group=="Low risk", "OS_event"],
    event_observed_B=test.loc[test_group=="High risk", "OS_event"],
)
plt.title(f"Test KM: ElasticNet Cox (p={lr.p_value:.3g})")
plt.xlabel("Time (days)")
plt.ylabel("Survival probability")
plt.tight_layout()
plt.savefig(OUT_F / "km_elasticnet_high_low_test.png", dpi=220)

summary = pd.DataFrame([{
    "model": "elasticnet_cox",
    "topN_variable_genes": topN,
    "l1_ratio": l1_ratio,
    "best_penalizer": best_pen,
    "use_age": bool(use_age),
    "n_selected_features": int(selected.shape[0]),
    "cindex_train": cindex_train,
    "cindex_test": cindex_test,
}])
summary.to_csv(OUT_T / "elasticnet_summary.csv", index=False)

print("\nWrote:", OUT_T / "elasticnet_cv_summary.csv")
print("Wrote:", OUT_T / "elasticnet_selected_features.csv")
print("Wrote:", OUT_T / "elasticnet_summary.csv")
print("Wrote:", OUT_F / "km_elasticnet_high_low_test.png")
