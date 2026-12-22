
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "validation_sets"

FILE = DATA_DIR / "wildchat_review_shortlist.csv"

df = pd.read_csv(FILE)

print("=" * 70)
print("REVIEW SHORTLIST INSPECTION")
print("=" * 70)

print("\nCandidates per conversation:")
print(df["conversation_hash"].value_counts().value_counts().sort_index())

print("\nRandom sample of 30 candidates:")

sample = df.sample(
    n=min(30, len(df)),
    random_state=42
)

for _, row in sample.iterrows():
    print("\n" + "-" * 70)
    print("ID:", row["candidate_id"])
    print("Conversation:", row["conversation_hash"])
    print("Screening:", row["screening_status"])
    print("Flags:", row.get("screening_flags", ""))
    print("Claim:")
    print(str(row["claim_candidate"])[:700])

print("\nInspection completed.")
