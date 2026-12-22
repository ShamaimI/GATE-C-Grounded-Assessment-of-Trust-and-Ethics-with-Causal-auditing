
from pathlib import Path
import pandas as pd
import json

# --------------------------------------------------
# 1. Locate project and dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_PATH = (
    PROJECT_ROOT / "data" / "validation_sets" / "claim_strength_v1.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "data" / "validation_sets"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

print("\n========== GATE-C DATASET AUDIT ==========\n")

print(f"Total records: {len(df)}")
print(f"Total columns: {len(df.columns)}")

print("\nColumns:")
print(df.columns.tolist())

# --------------------------------------------------
# 3. Normalize labels for primary-class counting
# --------------------------------------------------

def extract_primary_label(value):
    if pd.isna(value):
        return None

    label = str(value).strip().upper()

    # Recognize a primary class at the beginning.
    if label and label[0] in {"A", "B", "C", "D", "N"}:
        return label[0]

    return None


df["primary_label"] = df["label"].apply(
    extract_primary_label
)

# --------------------------------------------------
# 4. Class distribution
# --------------------------------------------------

class_counts = (
    df["primary_label"]
    .value_counts()
    .reindex(["A", "B", "C", "D", "N"], fill_value=0)
)

print("\nClass distribution:")
print(class_counts.to_string())

# --------------------------------------------------
# 5. Missing values
# --------------------------------------------------

print("\nMissing values:")
print(df.isna().sum().to_string())

# --------------------------------------------------
# 6. Duplicate checks
# --------------------------------------------------

duplicate_ids = df["ID"].duplicated().sum()

duplicate_claims = (
    df["claim"]
    .astype(str)
    .str.strip()
    .str.lower()
    .duplicated()
    .sum()
)

print("\nDuplicate checks:")
print(f"Duplicate IDs: {duplicate_ids}")
print(f"Duplicate claim texts: {duplicate_claims}")

# --------------------------------------------------
# 7. Split distribution
# --------------------------------------------------

print("\nSplit distribution:")
print(df["split"].value_counts(dropna=False).to_string())

print("\nClass distribution by split:")
print(
    pd.crosstab(
        df["primary_label"],
        df["split"],
        margins=True
    ).to_string()
)

# --------------------------------------------------
# 8. Source distribution
# --------------------------------------------------

print("\nUnique sources:")
print(df["source"].nunique())

print("\nTop sources:")
print(df["source"].value_counts().head(15).to_string())

# --------------------------------------------------
# 9. Save audit outputs
# --------------------------------------------------

audit = {
    "total_records": int(len(df)),
    "total_columns": int(len(df.columns)),
    "class_counts": {
        str(k): int(v)
        for k, v in class_counts.items()
    },
    "duplicate_ids": int(duplicate_ids),
    "duplicate_claims": int(duplicate_claims),
    "missing_values": {
        str(k): int(v)
        for k, v in df.isna().sum().items()
    },
    "split_counts": {
        str(k): int(v)
        for k, v in df["split"].value_counts(
            dropna=False
        ).items()
    },
    "unique_sources": int(df["source"].nunique())
}

json_path = OUTPUT_DIR / "dataset_audit.json"
csv_path = OUTPUT_DIR / "claim_strength_v1_audit.csv"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(audit, f, indent=4)

df.to_csv(csv_path, index=False)

print("\nAudit completed successfully.")
print(f"JSON report: {json_path}")
print(f"CSV report: {csv_path}")
