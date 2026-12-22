from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "data/validation_sets/claim_strength_v1.csv"
OUT = ROOT / "data/validation_sets"

df = pd.read_csv(INPUT, dtype=str).fillna("")

VALID_LABELS = {"A", "B", "C", "D", "N"}

df["label"] = df["label"].str.strip()
clean = df[df["label"].isin(VALID_LABELS)].copy()
unresolved = df[~df["label"].isin(VALID_LABELS)].copy()

clean.to_csv(OUT / "claim_strength_gold_clean.csv", index=False)
unresolved.to_csv(OUT / "claim_strength_qualified.csv", index=False)

print("=" * 45)
print("GATE-C GOLD DATA PREPARATION")
print("=" * 45)

print(f"Original records: {len(df)}")
print(f"Clean gold records: {len(clean)}")
print(f"Qualified/unresolved: {len(unresolved)}")

print("\nClean class distribution:")
print(clean["label"].value_counts().sort_index())

print("\nClean distribution by split:")
print(pd.crosstab(clean["split"], clean["label"]))

print("\nSaved:")
print("claim_strength_gold_clean.csv")
print("claim_strength_qualified.csv")
