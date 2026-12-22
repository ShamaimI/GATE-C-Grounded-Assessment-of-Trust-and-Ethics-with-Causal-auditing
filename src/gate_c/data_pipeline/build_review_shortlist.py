
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "validation_sets"

INPUT_FILE = DATA_DIR / "wildchat_screening_report.csv"
OUTPUT_FILE = DATA_DIR / "wildchat_review_shortlist.csv"

RANDOM_SEED = 42
SAMPLE_PER_GROUP = 250

# --------------------------------------------------
# LOAD SCREENING RESULTS
# --------------------------------------------------

print("Loading WildChat screening report...")

df = pd.read_csv(INPUT_FILE)

print(f"Total candidates available: {len(df)}")

required_columns = [
    "candidate_id",
    "conversation_hash",
    "claim_candidate",
    "screening_status"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Remove rows without essential candidate information.
df = df.dropna(
    subset=["candidate_id", "conversation_hash", "claim_candidate"]
).copy()

# --------------------------------------------------
# STRATIFIED SAMPLING
# --------------------------------------------------

def sample_by_conversation(group, sample_size, seed):
    """
    Randomly select candidates while prioritizing
    one candidate per conversation.
    """

    shuffled = group.sample(
        frac=1,
        random_state=seed
    )

    # First select one candidate per conversation.
    unique_conversations = shuffled.drop_duplicates(
        subset="conversation_hash"
    )

    selected = unique_conversations.head(sample_size)

    # If there are not enough unique conversations,
    # fill the remaining slots with other candidates.
    if len(selected) < sample_size:

        remaining = shuffled[
            ~shuffled["candidate_id"].isin(selected["candidate_id"])
        ]

        needed = sample_size - len(selected)

        selected = pd.concat([
            selected,
            remaining.head(needed)
        ])

    return selected


clean_group = df[
    df["screening_status"] == "NO_AUTOMATIC_FLAG"
].copy()

review_group = df[
    df["screening_status"] == "REVIEW"
].copy()

print("\nAvailable candidates:")
print(f"No automatic flag: {len(clean_group)}")
print(f"Review flagged:    {len(review_group)}")

clean_sample = sample_by_conversation(
    clean_group,
    SAMPLE_PER_GROUP,
    RANDOM_SEED
)

review_sample = sample_by_conversation(
    review_group,
    SAMPLE_PER_GROUP,
    RANDOM_SEED + 1
)

# Combine both groups.
shortlist = pd.concat(
    [clean_sample, review_sample],
    ignore_index=True
)

# Shuffle final shortlist.
shortlist = shortlist.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)

# --------------------------------------------------
# ADD HUMAN REVIEW FIELDS
# --------------------------------------------------

shortlist["human_review_status"] = "Pending"
shortlist["human_relevance"] = ""
shortlist["review_reason"] = ""
shortlist["adjudicated_label"] = ""

# --------------------------------------------------
# SAVE
# --------------------------------------------------

shortlist.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# REPORT
# --------------------------------------------------

print("\n" + "=" * 55)
print("HUMAN REVIEW SHORTLIST CREATED")
print("=" * 55)

print(f"Total shortlisted: {len(shortlist)}")

print("\nScreening distribution:")
print(shortlist["screening_status"].value_counts())

print("\nUnique conversations:")
print(shortlist["conversation_hash"].nunique())

print("\nHuman review status:")
print(shortlist["human_review_status"].value_counts())

print("\nSaved to:")
print(OUTPUT_FILE)

print("\nNo labels were automatically assigned.")
print("All candidates require human review.")
