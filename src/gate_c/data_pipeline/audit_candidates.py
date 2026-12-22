
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "validation_sets"

files = [
    "wildchat_candidates_raw.csv",
    "wildchat_candidates_raw2.csv",
]

for filename in files:
    df = pd.read_csv(DATA_DIR / filename)

    print("\n" + "=" * 70)
    print("FILE:", filename)

    sample = df.sample(n=min(15, len(df)), random_state=42)

    for _, row in sample.iterrows():
        print("\nID:", row["candidate_id"])
        print("Conversation:", row["conversation_hash"])
        print("Model:", row["source_model"])
        print("Candidate:", str(row["claim_candidate"])[:500])

print("\nSampling completed.")
