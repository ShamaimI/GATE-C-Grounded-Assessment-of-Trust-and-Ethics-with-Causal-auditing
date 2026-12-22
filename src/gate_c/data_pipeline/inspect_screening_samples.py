
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "validation_sets"

INPUT_FILE = DATA_DIR / "wildchat_screening_report.csv"
OUTPUT_FILE = DATA_DIR / "screening_comparison_samples.csv"

# Load screening report
df = pd.read_csv(INPUT_FILE)

clean = df[df["screening_status"] == "NO_AUTOMATIC_FLAG"]
flagged = df[df["screening_status"] == "REVIEW"]

# Reproducible random samples
clean_sample = clean.sample(
    n=min(25, len(clean)),
    random_state=42
).copy()

flagged_sample = flagged.sample(
    n=min(25, len(flagged)),
    random_state=42
).copy()

clean_sample["sample_group"] = "NO_AUTOMATIC_FLAG"
flagged_sample["sample_group"] = "REVIEW"

# Combine samples
comparison = pd.concat(
    [clean_sample, flagged_sample],
    ignore_index=True
)

# Keep useful columns
comparison = comparison[
    [
        "candidate_id",
        "claim_candidate",
        "screening_flags",
        "sample_group",
        "conversation_hash",
        "source_model",
    ]
]

# Save samples
comparison.to_csv(OUTPUT_FILE, index=False)

# Display results
for group in ["NO_AUTOMATIC_FLAG", "REVIEW"]:

    print("\n" + "=" * 75)
    print("GROUP:", group)
    print("=" * 75)

    subset = comparison[
        comparison["sample_group"] == group
    ]

    for _, row in subset.iterrows():

        print("\nID:", row["candidate_id"])
        print("Flags:", row["screening_flags"] or "None")
        print("Claim:", str(row["claim_candidate"])[:450])

print("\n" + "=" * 75)
print("Total inspected:", len(comparison))
print("Saved comparison file:", OUTPUT_FILE)
