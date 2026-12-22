from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "validation_sets"
FILE = DATA_DIR / "claim_strength_v1.csv"

df = pd.read_csv(FILE)

CANONICAL = ["A", "B", "C", "D", "N"]

# Keep only exact canonical labels for this inspection.
clean = df[df["label"].isin(CANONICAL)].copy()

print("=" * 70)
print("GATE-C: SOURCE AND SPLIT INTEGRITY CHECK")
print("=" * 70)

print("\n1. EXACT CANONICAL LABELS BY SPLIT")
print(pd.crosstab(clean["label"], clean["split"]).to_string())

print("\n2. NUMBER OF SOURCES IN EACH SPLIT")
print(clean.groupby("split")["source"].nunique().to_string())

print("\n3. SOURCES APPEARING IN BOTH P AND H")
source_splits = clean.groupby("source")["split"].nunique()
overlapping_sources = source_splits[source_splits > 1].index.tolist()

if overlapping_sources:
    print("WARNING: Sources appear in both splits:")
    for source in overlapping_sources:
        print("-", source)
else:
    print("No source overlap detected.")

print("\n4. SOURCE-LEVEL CLASS DISTRIBUTION")
source_table = pd.crosstab(
    [clean["source"], clean["split"]],
    clean["label"]
)
print(source_table.to_string())

print("\n5. EXACT CANONICAL RECORD COUNTS")
for split in ["P", "H"]:
    subset = clean[clean["split"] == split]
    print(f"\n{split}: {len(subset)} records")
    print(subset["label"].value_counts().reindex(CANONICAL, fill_value=0).to_string())

print("\nIntegrity inspection completed.")