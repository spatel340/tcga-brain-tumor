import pandas as pd
from pathlib import Path

expr_path = Path("data/raw/tcga_gbm_hiseqv2.gz")
clin_path = Path("data/raw/tcga_gbm_clinical.tsv")

def to_patient_barcode(x: str) -> str:
    """TCGA sample -> patient barcode TCGA-XX-YYYY"""
    x = str(x).replace(".", "-").replace("_", "-")
    parts = x.split("-")
    if len(parts) >= 3 and parts[0].upper() == "TCGA":
        return "-".join(parts[:3])
    return x[:12]

# Load expression (genes x samples)
expr = pd.read_csv(expr_path, sep="\t", index_col=0)

# Convert expression sample IDs -> patient IDs
expr.columns = [to_patient_barcode(c) for c in expr.columns]
expr = expr.loc[:, ~expr.columns.duplicated()]  # keep first if multiple samples per patient

# Load clinical
clin = pd.read_csv(clin_path, sep="\t")

# Use the correct TCGA patient barcode column
if "bcr_patient_barcode" not in clin.columns:
    raise SystemExit("Expected bcr_patient_barcode not found in clinical file.")

clin["patient_barcode"] = clin["bcr_patient_barcode"].astype(str).map(to_patient_barcode)

# Survival endpoints
clin["OS_time"] = clin["days_to_death"].fillna(clin["days_to_last_followup"])
clin["OS_event"] = (clin["vital_status"].astype(str).str.lower() == "dead").astype(int)

clin_clean = clin[["patient_barcode", "OS_time", "OS_event", "age_at_initial_pathologic_diagnosis"]].copy()
clin_clean = clin_clean.dropna(subset=["OS_time"])
clin_clean = clin_clean.rename(columns={"age_at_initial_pathologic_diagnosis": "age"})

# Align
common = expr.columns.intersection(clin_clean["patient_barcode"])
expr_aligned = expr[common]
clin_aligned = clin_clean[clin_clean["patient_barcode"].isin(common)].drop_duplicates("patient_barcode")

# Save
Path("data/processed").mkdir(parents=True, exist_ok=True)
expr_aligned.to_csv("data/processed/expression_gbm.tsv", sep="\t")
clin_aligned.to_csv("data/processed/clinical_gbm.tsv", sep="\t", index=False)

print("Patients with expression:", expr.shape[1])
print("Patients with clinical:", clin_clean.shape[0])
print("Patients in common:", len(common))
print("Expression aligned shape:", expr_aligned.shape)
print("Clinical aligned shape:", clin_aligned.shape)
