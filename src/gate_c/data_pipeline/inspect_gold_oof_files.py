from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "validation_sets"

files = [
    "claim_strength_gold_clean.csv",
    "repro_combined_tfidf_oof_predictions.csv",
    "B_gold_adjudication_final.csv"
]

for filename in files:
    path = DATA / filename
    print(f"\n========== {filename} ==========")

    if not path.exists():
        print("NOT FOUND")
        continue

    df = pd.read_csv(path)
    print("Rows:", len(df))
    print("Columns:", list(df.columns))
    print(df.head(2).to_string(index=False))
