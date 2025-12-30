import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

EXP = Path("data/processed/expression_gbm.tsv")
CLN = Path("data/processed/clinical_gbm.tsv")
OUT_T = Path("results/tables")
OUT_F = Path("results/figures")
OUT_T.mkdir(parents=True, exist_ok=True)
OUT_F.mkdir(parents=True, exist_ok=True)

expr = pd.read_csv(EXP, sep="\t", index_col=0)          # genes x patients
clin = pd.read_csv(CLN, sep="\t")                       # patient_barcode, OS_time, OS_event, age

# Align again just in case
expr_patients = pd.Index(expr.columns)
clin = clin[clin["patient_barcode"].isin(expr_patients)].drop_duplicates("patient_barcode")
expr = expr[clin["patient_barcode"].tolist()]  # order columns to match clin

# Cohort summary
n = clin.shape[0]
events = int(clin["OS_event"].sum())
censored = n - events
summary = pd.DataFrame([{
    "n_patients": n,
    "n_events": events,
    "n_censored": censored,
    "event_rate": events / n if n else np.nan,
    "median_OS_time_days": float(clin["OS_time"].median()) if n else np.nan
}])
summary.to_csv(OUT_T / "cohort_summary.csv", index=False)
print(summary)

# Survival time distribution
plt.figure(figsize=(7,4.5))
sns.histplot(clin["OS_time"], bins=30, kde=True, color="#1f77b4")
plt.title("Overall survival time distribution (days)")
plt.xlabel("OS_time (days)")
plt.ylabel("Patients")
plt.tight_layout()
plt.savefig(OUT_F / "survival_time_hist.png", dpi=220)

# PCA on expression
# Use top variable genes for speed/robustness
X = expr.T  # patients x genes
var = X.var(axis=0)
top = var.sort_values(ascending=False).head(5000).index
X_top = X[top].values

X_scaled = StandardScaler(with_mean=True, with_std=True).fit_transform(X_top)
pca = PCA(n_components=2, random_state=0)
PC = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame({
    "patient_barcode": clin["patient_barcode"].values,
    "PC1": PC[:,0],
    "PC2": PC[:,1],
    "OS_event": clin["OS_event"].values,
    "OS_time": clin["OS_time"].values,
})
pca_df.to_csv(OUT_T / "pca_coords.csv", index=False)

plt.figure(figsize=(6.5,5.5))
sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="OS_event",
                palette={0:"#2ca02c", 1:"#d62728"}, s=55, alpha=0.85)
plt.title(f"PCA (top 5000 variable genes)\nExplained var: {pca.explained_variance_ratio_[0]:.2f}, {pca.explained_variance_ratio_[1]:.2f}")
plt.tight_layout()
plt.savefig(OUT_F / "pca_os_event.png", dpi=220)

print("Wrote figures to:", OUT_F)
print("Wrote tables to:", OUT_T)
