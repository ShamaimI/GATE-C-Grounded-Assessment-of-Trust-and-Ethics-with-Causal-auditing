
from pathlib import Path
import pandas as pd
import re

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "validation_sets"

INPUT_FILE = DATA_DIR / "wildchat_candidates_raw3.csv"
OUTPUT_FILE = DATA_DIR / "wildchat_screening_report.csv"

# --------------------------------------------------
# 2. Load candidates
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("GATE-C WILDCHAT CANDIDATE SCREENING")
print("=" * 60)

print("\nTotal candidates:", len(df))

# --------------------------------------------------
# 3. Define quality indicators
# --------------------------------------------------

df["contains_url"] = df["claim_candidate"].str.contains(
    r"https?://|www\.",
    case=False,
    regex=True,
    na=False
)

df["contains_non_latin"] = df["claim_candidate"].str.contains(
    r"[^\x00-\x7F]",
    regex=True,
    na=False
)

df["contains_dialogue"] = df["claim_candidate"].str.contains(
    r"^[A-Za-z][A-Za-z0-9 _-]{0,25}:\s*\(|\(.*?\)",
    regex=True,
    na=False
)

df["contains_list_format"] = df["claim_candidate"].str.contains(
    r"^\s*[-*•]\s|^\s*\d+[.)]\s",
    regex=True,
    na=False
)

df["contains_code"] = df["claim_candidate"].str.contains(
    r"`{1,3}|def\s+\w+\(|import\s+\w+|console\.log|print\(",
    regex=True,
    na=False
)

df["possible_assistant_phrase"] = df["claim_candidate"].str.contains(
    r"\b(if you have any questions|feel free to ask|"
    r"let me know|hope this helps|remember to|"
    r"keep in mind|please note)\b",
    case=False,
    regex=True,
    na=False
)

df["word_count"] = df["claim_candidate"].str.split().str.len()

df["too_short"] = df["word_count"] < 7

df["too_long"] = df["word_count"] > 45

# --------------------------------------------------
# 4. Print screening statistics
# --------------------------------------------------

checks = [
    "contains_url",
    "contains_non_latin",
    "contains_dialogue",
    "contains_list_format",
    "contains_code",
    "possible_assistant_phrase",
    "too_short",
    "too_long",
]

print("\nQUALITY INDICATORS")
print("-" * 60)

for check in checks:
    count = int(df[check].sum())
    percentage = count / len(df) * 100

    print(f"{check:30} {count:6} ({percentage:.2f}%)")

# --------------------------------------------------
# 5. Create combined review flags
# --------------------------------------------------

df["screening_flags"] = df[checks].apply(
    lambda row: "; ".join(
        check for check in checks if row[check]
    ),
    axis=1
)

df["screening_status"] = df["screening_flags"].apply(
    lambda flags: "REVIEW" if flags else "NO_AUTOMATIC_FLAG"
)

print("\nSCREENING STATUS")
print("-" * 60)

print(df["screening_status"].value_counts().to_string())

# --------------------------------------------------
# 6. Save report
# --------------------------------------------------

df.to_csv(OUTPUT_FILE, index=False)

print("\nReport saved to:")
print(OUTPUT_FILE)

# --------------------------------------------------
# 7. Display examples for manual inspection
# --------------------------------------------------

print("\nEXAMPLES WITH SCREENING FLAGS")
print("-" * 60)

flagged = df[df["screening_flags"] != ""]

sample = flagged.sample(
    n=min(20, len(flagged)),
    random_state=42
)

for _, row in sample.iterrows():
    print("\nID:", row["candidate_id"])
    print("Flags:", row["screening_flags"])
    print("Claim:", row["claim_candidate"][:350])

print("\nScreening completed.")
print("No records were deleted.")
print("No taxonomy labels were assigned.")
