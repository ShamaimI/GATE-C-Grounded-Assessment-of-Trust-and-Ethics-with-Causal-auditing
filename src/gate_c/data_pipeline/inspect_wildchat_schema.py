from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "validation_sets"

files = [
    "claim_strength_v1.csv",
    "wildchat_candidates_raw.csv",
    "wildchat_candidates_raw2.csv",
    "wildchat_candidates_raw3.csv",
]

for filename in files:
    path = DATA_DIR / filename

    print("\n" + "=" * 70)
    print(filename)
    print("=" * 70)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(path, nrows=5)

    print("Columns:", list(df.columns))
    print("\nFirst 2 records:")
    print(df.head(2).to_string(index=False))

print("\nSchema inspection completed.")