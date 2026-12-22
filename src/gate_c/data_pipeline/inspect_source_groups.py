from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "validation_sets"
FILE = DATA_DIR / "claim_strength_v1.csv"

df = pd.read_csv(FILE)

print("=" * 70)
print("GATE-C: SOURCE GROUP INVESTIGATION")
print("=" * 70)

# Exact canonical records only
canonical = ["A", "B", "C", "D", "N"]
df = df[df["label"].isin(canonical)].copy()

print("\n1. RECORDS PER SOURCE")
print(
    df.groupby("source")
    .agg(
        total=("ID", "count"),
        P=("split", lambda x: (x == "P").sum()),
        H=("split", lambda x: (x == "H").sum()),
        classes=("label", lambda x: ", ".join(sorted(set(x))))
    )
    .sort_values("total", ascending=False)
    .to_string()
)

print("\n2. WILDCHAT RECORD IDENTIFIERS")

wildchat = df[df["source"].str.contains(
    "WildChat", case=False, na=False
)]

if len(wildchat):
    print(wildchat[["ID", "label", "source", "split"]].to_string(index=False))
else:
    print("No WildChat records found.")

print("\n3. ALL RECORD IDs BY SOURCE")

for source, group in df.groupby("source"):
    print(f"\nSOURCE: {source}")
    print("P IDs:", group.loc[group["split"] == "P", "ID"].tolist())
    print("H IDs:", group.loc[group["split"] == "H", "ID"].tolist())

print("\nInvestigation completed.")