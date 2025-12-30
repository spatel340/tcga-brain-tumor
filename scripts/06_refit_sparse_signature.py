import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index

EXP = Path("data/processed/expression_gbm.tsv")        # genes x patients
CLN = Path("data/processed/clinical_gbm.tsv")         # patient_barcode OS_time OS_event age
TOP = Path("results/tables/elasticnet_top100_genes.csv")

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

def zscore_train_apply(X_train, X_test):
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0).replace(0, 1.0)
    return (X_train - mu) / sd, (X_test - mu) / sd

# Load
expr = pd.read_csv(EXP, sep="\t", index_col=0)  # genes x patients
clin = pd.read_csv(CLN, sep="\t").copy()

clin["OS_time"] = pd.to_numeric(clin["OS_time"], errors="coerce")
clin["OS_event"] = pd.to_numeric(clin["OS_event"], errors="coerce")
clin["age"] = pd.to_numeric(clin["age"], errors="coerce")
clin = clin.dropna(subset=["OS_time", "OS_event"])
clin = clin[clin["OS_time"] > 0]

common = expr.columns.intersection(clin["patient_barcode"])
clin = clin[clin["patient_barcode"].isin(common)].drop_duplicates("patient_barcode").copy()
expr = expr[clin["patient_barcode"].tolist()]

# Same split (seed=7) to compare fairly
train_idx, test_idx = stratified_split(clin, frac_test=0.2, seed=7)
train = clin.loc[train_idx].copy()
test = clin.loc[test_idx].copy()

print(f"Train n={train.shape[0]} (events={int(train['OS_event'].sum())}), "
      f"Test n={test.shape[0]} (events={int(test['OS_event'].sum())})")

if not TOP.exists():
    raise SystemExit(f"Missing {TOP}. Run the 'save top 100 genes' step first.")

top = pd.read_csv(TOP)
genes = [g for g in top["feature"].tolist() if g in expr.index]
if len(genes) < 20:
    raise SystemExit(f"Too few genes found in expression matrix: {len(genes)}")

# Build matrices (patients x genes)
X_train = expr.loc[genes, train["patient_barcode"]].T
X_test  = expr.loc[genes, test["patient_barcode"]].T

# Standardize using TRAIN stats only
X_train_z, X_test_z = zscore_train_apply(X_train, X_test)

use_age = train["age"].notna().sum() >= 20 and train["age"].nunique() > 5

df_train = train[["OS_time","OS_event"] + (["age"] if use_age else [])].copy()
df_test  = test[["OS_time","OS_event"] + (["age"] if use_age else [])].copy()

df_train = pd.concat([df_train.reset_index(drop=True), X_train_z.reset_index(drop=True)], axis=1)
df_test  = pd.concat([df_test.reset_index(drop=True),  X_test_z.reset_index(drop=True)], axis=1)

# Fit sparse Cox (small L2 stabilizer)
cph = CoxPHFitter(penalizer=0.1)
cph.fit(df_train, duration_col="OS_time", event_col="OS_event")

# Risk scores
rs_train = cph.predict_partial_hazard(df_train).values.ravel()
rs_test  = cph.predict_partial_hazard(df_test).values.ravel()

cindex_train = concordance_index(df_train["OS_time"], -rs_train, df_train["OS_event"])
cindex_test  = concordance_index(df_test["OS_time"],  -rs_test,  df_test["OS_event"])

print(f"Sparse(Top100) Cox C-index train: {cindex_train:.3f}")
print(f"Sparse(Top100) Cox C-index test : {cindex_test:.3f}")

# Save summary + coefficients
params = cph.params_.sort_values(key=lambda s: s.abs(), ascending=False)
coef_df = params.reset_index()
coef_df.columns = ["feature","coef"]
coef_df.to_csv(OUT_T / "sparse_top100_coefs.csv", index=False)

summary = pd.DataFrame([{
    "model":"sparse_top100_cox",
    "n_genes": len(genes),
    "use_age": bool(use_age),
    "cindex_train": cindex_train,
    "cindex_test": cindex_test
}])
summary.to_csv(OUT_T / "sparse_top100_summary.csv", index=False)

# KM plot using TRAIN median threshold (no leakage)
thr = np.median(np.log(rs_train + 1e-12))
test_group = np.where(np.log(rs_test + 1e-12) >= thr, "High risk", "Low risk")

kmf = KaplanMeierFitter()
plt.figure(figsize=(6.6, 5.0))
for grp in ["Low risk","High risk"]:
    m = (test_group == grp)
    kmf.fit(test.loc[m, "OS_time"], event_observed=test.loc[m, "OS_event"], label=grp)
    kmf.plot_survival_function(ci_show=False)

lr = logrank_test(
    test.loc[test_group=="Low risk", "OS_time"],
    test.loc[test_group=="High risk", "OS_time"],
    event_observed_A=test.loc[test_group=="Low risk", "OS_event"],
    event_observed_B=test.loc[test_group=="High risk", "OS_event"],
)

plt.title(f"Test KM: Sparse Top100 signature (p={lr.p_value:.3g})")
plt.xlabel("Time (days)")
plt.ylabel("Survival probability")
plt.tight_layout()
plt.savefig(OUT_F / "km_sparse_top100_high_low_test.png", dpi=220)

print("Wrote:", OUT_T / "sparse_top100_summary.csv")
print("Wrote:", OUT_T / "sparse_top100_coefs.csv")
print("Wrote:", OUT_F / "km_sparse_top100_high_low_test.png")
