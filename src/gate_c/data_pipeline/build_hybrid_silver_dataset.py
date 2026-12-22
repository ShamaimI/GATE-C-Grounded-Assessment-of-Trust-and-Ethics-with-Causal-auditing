from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "validation_sets"

INPUT = DATA / "hybrid_signal_diagnostics.csv"
OUTPUT = DATA / "hybrid_silver_dataset.csv"
REVIEW_OUTPUT = DATA / "hybrid_review_queue.csv"
SUMMARY_OUTPUT = DATA / "hybrid_policy_summary.csv"

# Initial review threshold: observed 25th percentile of all ML score gaps.
# This is a triage threshold, NOT a probability or accuracy guarantee.
LOW_MARGIN_THRESHOLD = 0.075262

df = pd.read_csv(INPUT)

def assign_status(row):
    if row["ws_status"] == "LF_CONFLICT":
        return "ABSTAIN_CONFLICT"

    if row["signal_comparison"] == "ML_WS_DISAGREE":
        return "REVIEW_DISAGREEMENT"

    if row["ml_score_gap"] <= LOW_MARGIN_THRESHOLD:
        return "LOW_MARGIN_REVIEW"

    if row["signal_comparison"] == "ML_WS_AGREE":
        return "SILVER_AGREEMENT"

    if row["signal_comparison"] == "ML_ONLY":
        return "ML_ONLY_PROVISIONAL"

    return "ABSTAIN_UNRESOLVED"

df["hybrid_status"] = df.apply(assign_status, axis=1)

# Assign a provisional label only where the policy permits it.
# Review cases retain their original predictions and signals, but no
# automatic hybrid label is issued.
def assign_provisional_label(row):
    if row["hybrid_status"] == "SILVER_AGREEMENT":
        return row["ws_label"]

    if row["hybrid_status"] == "ML_ONLY_PROVISIONAL":
        return row["ml_prediction"]

    return ""

df["provisional_label"] = df.apply(assign_provisional_label, axis=1)

df["review_reason"] = df["hybrid_status"].map({
    "ABSTAIN_CONFLICT": "Weak-supervision functions conflict",
    "REVIEW_DISAGREEMENT": "ML and weak-supervision labels disagree",
    "LOW_MARGIN_REVIEW": "Small gap between top two ML decision scores",
    "SILVER_AGREEMENT": "ML and weak supervision agree; provisional only",
    "ML_ONLY_PROVISIONAL": "No weak-supervision label; ML-only provisional prediction",
    "ABSTAIN_UNRESOLVED": "No usable hybrid decision"
})

df.to_csv(OUTPUT, index=False)

review = df[
    df["hybrid_status"].isin([
        "ABSTAIN_CONFLICT",
        "REVIEW_DISAGREEMENT",
        "LOW_MARGIN_REVIEW",
        "ABSTAIN_UNRESOLVED"
    ])
].copy()

review.to_csv(REVIEW_OUTPUT, index=False)

summary = (
    df.groupby(["hybrid_status", "provisional_label"], dropna=False)
    .size()
    .reset_index(name="records")
)

summary.to_csv(SUMMARY_OUTPUT, index=False)

print("\n========== HYBRID SILVER DATASET ==========")
print("Total records:", len(df))

print("\nHybrid status counts:")
print(df["hybrid_status"].value_counts().to_string())

print("\nProvisional label counts:")
print(
    df["provisional_label"]
    .replace("", "[NO AUTOMATIC LABEL]")
    .value_counts()
    .to_string()
)

print("\nReview queue records:", len(review))
print("Automatic provisional labels:", df["provisional_label"].ne("").sum())

print("\nSaved:")
print(OUTPUT)
print(REVIEW_OUTPUT)
print(SUMMARY_OUTPUT)

print("\nIMPORTANT:")
print("These are provisional silver outputs, not gold labels.")
print("The score-gap threshold is a review-priority heuristic, not calibrated confidence.")
