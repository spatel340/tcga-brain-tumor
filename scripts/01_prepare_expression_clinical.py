import pandas as pd
import numpy as np
from pathlib import Path

expr_path = Path("data/raw/tcga_gbm_hiseqv2.gz")
clin_path = Path("data/raw/tcga_gbm_clinical.tsv")

def to_patient_barcode(x: str) -> str:
    x = str(x).replace(".", "-").replace("_", "-")
    parts = x.split("-")
    if len(parts) >= 3 and parts[0].upper() == "TCGA":
        return "-".join(parts[:3])
    return x[:12]

def to_event(v):
    """Map many TCGA/Xena vital status encodings to 0/1."""
    s = str(v).strip().lower()
    # common event encodings
    if s in {"dead", "deceased", "1", "true", "yes"}:
        return 1
    # common censored encodings
    if s in {"alive", "living", "0", "false", "no"}:
        return 0
    # anything else -> NaN (we'll drop later)
    return np.nan

# Load expression
expr = pd.read_csv(expr_path, sep="\t", index_col=0)
expr.columns = [to_patient_barcode(c) for c in expr.columns]
expr = expr.loc[:, ~expr.columns.duplicated()]

# Load clinical
clin = pd.read_csv(clin_path, sep="\t").copy()

if "bcr_patient_barcode" not in clin.columns:
    raise SystemExit("Expected bcr_patient_barcode not found in clinical file.")
clin["patient_barcode"] = clin["bcr_patient_barcode"].astype(str).map(to_patient_barcode)

# Survival time
if "days_to_death" in clin.columns and "days_to_last_followup" in clin.columns:
    clin["OS_time"] = pd.to_numeric(clin["days_to_death"], errors="coerce").fillna(
        pd.to_numeric(clin["days_to_last_followup"], errors="coerce")
    )
elif "CDE_survival_time" in clin.columns:
    clin["OS_time"] = pd.to_numeric(clin["CDE_survival_time"], errors="coerce")
else:
    raise SystemExit("Could not find survival time columns.")

# Vital status: prefer 'vital_status', else 'CDE_vital_status'
status_col = None
for c in ["vital_status", "CDE_vital_status"]:
    if c in clin.columns:
        status_col = c
        break
if status_col is None:
    raise SystemExit("Could not find vital status column (vital_status or CDE_vital_status).")

clin["OS_event"] = clin[status_col].map(to_event)

# Age
age = None
for c in ["age_at_initial_pathologic_diagnosis", "CDE_DxAge"]:
    if c in clin.columns:
        age = pd.to_numeric(clin[c], errors="coerce")
        break
clin["age"] = age

# Clean
clin_clean = clin[["patient_barcode", "OS_time", "OS_event", "age"]].copy()
clin_clean = clin_clean.dropna(subset=["OS_time", "OS_event"])
clin_clean = clin_clean[clin_clean["OS_time"] > 0]

# Align
common = expr.columns.intersection(clin_clean["patient_barcode"])
expr_aligned = expr[common]
clin_aligned = clin_clean[clin_clean["patient_barcode"].isin(common)].drop_duplicates("patient_barcode")

Path("data/processed").mkdir(parents=True, exist_ok=True)
expr_aligned.to_csv("data/processed/expression_gbm.tsv", sep="\t")
clin_aligned.to_csv("data/processed/clinical_gbm.tsv", sep="\t", index=False)

print("Patients with expression:", expr.shape[1])
print("Patients with clinical (clean):", clin_clean.shape[0])
print("Patients in common:", len(common))
print("Events in aligned cohort:", int(clin_aligned["OS_event"].sum()), "/", clin_aligned.shape[0])
