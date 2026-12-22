
from pathlib import Path
import pandas as pd

# Locate the original annotated dataset
DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "validation_sets"

FILE = DATA_DIR / "claim_strength_v1.csv"

print("=" * 65)
print("GATE-C: ML READINESS AUDIT")
print("=" * 65)

# Load dataset
df = pd.read_csv(FILE)

print("\n1. DATASET INFORMATION")
print("Total records:", len(df))
print("Columns:", list(df.columns))

# Exact label distribution
print("\n2. ORIGINAL LABEL DISTRIBUTION")
print(df["label"].value_counts(dropna=False).to_string())

# Primary class distribution
def get_primary_label(label):
    if pd.isna(label):
        return "UNLABELED"

    label = str(label).strip()

    if label in ["A", "B", "C", "D", "N"]:
        return label

    return "QUALIFIED_OR_MIXED"

df["primary_label"] = df["label"].apply(get_primary_label)

print("\n3. PRIMARY CLASS DISTRIBUTION")
print(df["primary_label"].value_counts().to_string())

# Split distribution
print("\n4. EXISTING SPLIT DISTRIBUTION")

if "split" in df.columns:
    print(pd.crosstab(
        df["primary_label"],
        df["split"]
    ).to_string())
else:
    print("No split column found.")

# Check training library
print("\n5. SCIKIT-LEARN AVAILABILITY")

try:
    import sklearn
    print("scikit-learn:", sklearn.__version__)
except ImportError:
    print("scikit-learn is NOT installed.")

# Check supporting libraries
print("\n6. SUPPORTING LIBRARIES")

for package in ["numpy", "scipy", "joblib"]:
    try:
        module = __import__(package)
        print(package, ":", module.__version__)
    except ImportError:
        print(package, ": NOT INSTALLED")

print("\n7. MISSING CLAIMS")
print("Missing claims:", df["claim"].isna().sum())

print("\nAudit completed.")
