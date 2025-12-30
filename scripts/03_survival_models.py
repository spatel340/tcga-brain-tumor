import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

EXP = Path("data/processed/expression_gbm.tsv")
CLN = Path("data/processed/clinical_gbm.tsv")
OUT_T = Path("results/tables")
OUT_F = Path("results/figures")
OUT_T.mkdir(parents=True, exist_ok=True)
OUT_F.mkdir(parents=True, exist_ok=True)

expr = pd.read_csv(EXP, sep="\t", index_col=0)   # genes x patients
clin = pd.read_csv(CLN, sep="\t")

# --- enforce expected columns ---
id_col = "patient_barcode"
for c in [id_col, "OS_time", "OS_event"]:
    if c not in clin.columns:
        raise SystemExit(f"Missing {c} in clinical file. Columns: {clin.columns.tolist()}")

# --- coerce types & drop bad rows ---
clin = clin.copy()
clin["OS_time"] = pd.to_numeric(clin["OS_time"], errors="coerce")
clin["OS_event"] = pd.to_numeric(clin["OS_event"], errors="coerce")
clin["age"] = pd.to_numeric(clin["age"], errors="coerce") if "age" in clin.columns else np.nan

clin = clin.dropna(subset=["OS_time", "OS_event"])
clin = clin[clin["OS_time"] > 0]  # remove 0/negative times (can break Cox)

# --- align expression and clinical ---
common = expr.columns.intersection(clin[id_col])
clin = clin[clin[id_col].isin(common)].drop_duplicates(id_col).copy()
expr = expr[clin[id_col].tolist()]  # order to match

print(f"Patients in common: {len(common)}")
print(f"Events: {int(clin['OS_event'].sum())} / {clin.shape[0]}")

# -----------------------------
# 1) Kaplan–Meier by age split (if age has enough values)
# -----------------------------
if clin["age"].notna().sum() >= 20 and clin["age"].nunique(dropna=True) > 5:
    median_age = clin["age"].median()
    young = clin["age"] < median_age
    old = clin["age"] >= median_age

    kmf = KaplanMeierFitter()
    plt.figure(figsize=(6.5, 5))
    for label, mask in [("Younger", young), ("Older", old)]:
        kmf.fit(clin.loc[mask, "OS_time"], event_observed=clin.loc[mask, "OS_event"], label=label)
        kmf.plot_survival_function(ci_show=False)

    res = logrank_test(
        clin.loc[young, "OS_time"],
        clin.loc[old, "OS_time"],
        event_observed_A=clin.loc[young, "OS_event"],
        event_observed_B=clin.loc[old, "OS_event"],
    )
    plt.title(f"Kaplan–Meier by age group (log-rank p={res.p_value:.3g})")
    plt.xlabel("Time (days)")
    plt.ylabel("Survival probability")
    plt.tight_layout()
    plt.savefig(OUT_F / "km_age_split.png", dpi=220)

# -----------------------------
# 2) Baseline Cox (age-only) with L2 penalizer for stability
# -----------------------------
cox_base = clin[[ "OS_time", "OS_event", "age"]].dropna(subset=["age"]).copy()

# If age is degenerate, skip baseline Cox
if cox_base.shape[0] >= 30 and cox_base["age"].nunique() > 5:
    cph = CoxPHFitter(penalizer=0.1)  # L2 regularization to avoid singular matrix
    cph.fit(cox_base, duration_col="OS_time", event_col="OS_event")
    cph.summary.reset_index().to_csv(OUT_T / "cox_age_only.tsv", sep="\t", index=False)
else:
    print("Skipping age-only Cox: age missing/degenerate.")

# -----------------------------
# 3) Gene-level Cox screening (adjust for age if available) + penalizer
# -----------------------------
use_age = cox_base.shape[0] >= 30 and cox_base["age"].nunique() > 5

base_cols = ["OS_time", "OS_event"] + (["age"] if use_age else [])
base = clin[base_cols].copy()
if use_age:
    base = base.dropna(subset=["age"])

# keep only samples present after age filtering (if used)
keep_patients = clin[id_col].tolist()
if use_age:
    keep_patients = clin.loc[base.index, id_col].tolist()
    expr_screen = expr[keep_patients]
else:
    expr_screen = expr

results = []
m = 0

for gene in expr_screen.index:
    g = expr_screen.loc[gene].values
    if np.nanstd(g) < 1e-6:
        continue

    df = base.copy()
    df["gene"] = g

    # Standardize gene to reduce numerical issues
    df["gene"] = (df["gene"] - df["gene"].mean()) / (df["gene"].std() + 1e-8)

    try:
        cph = CoxPHFitter(penalizer=0.1)
        cph.fit(df, duration_col="OS_time", event_col="OS_event")
        s = cph.summary.loc["gene"]
        results.append({
            "gene": gene,
            "coef": float(s["coef"]),
            "hazard_ratio": float(s["exp(coef)"]),
            "p_value": float(s["p"]),
        })
        m += 1
    except Exception:
        continue

res_df = pd.DataFrame(results).sort_values("p_value")
if res_df.shape[0] == 0:
    raise SystemExit("Gene screen produced 0 results. Check inputs.")

# Use Benjamini-Hochberg FDR (better than Bonferroni here)
p = res_df["p_value"].values
rank = np.arange(1, len(p)+1)
fdr = p * len(p) / rank
res_df["padj_fdr"] = np.minimum.accumulate(fdr[::-1])[::-1]
res_df.to_csv(OUT_T / "cox_gene_screen.tsv", sep="\t", index=False)

print("Top prognostic genes:")
print(res_df.head(10))
print(f"Wrote: {OUT_T/'cox_gene_screen.tsv'}")
