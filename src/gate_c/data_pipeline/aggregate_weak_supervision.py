from pathlib import Path
import pandas as pd

DATA = Path("../../../data/validation_sets")

source = DATA / "weak_supervision_label_matrix.csv"

df = pd.read_csv(source)

lf_columns = [
    "A_definition", "A_structure",
    "B_quantitative", "B_empirical",
    "C_research_gap", "C_novelty",
    "D_advice", "D_evaluation",
    "N_question", "N_instruction", "N_conversation"
]

valid_labels = {"A", "B", "C", "D", "N"}

# Keep only one unambiguous suggested class.
def valid_single_label(value):
    if pd.isna(value):
        return False
    return str(value).strip() in valid_labels

df["valid_suggestion"] = df["suggested_classes"].apply(
    valid_single_label
)

df["silver_label"] = df["suggested_classes"].where(
    df["valid_suggestion"]
)

# Record which labeling functions produced votes.
def get_active_functions(row):
    active = []
    for col in lf_columns:
        if pd.notna(row[col]):
            active.append(f"{col}:{row[col]}")
    return "; ".join(active)

df["active_labeling_functions"] = df.apply(
    get_active_functions, axis=1
)

df["conflict"] = df["conflict"].fillna(False).astype(bool)

# Two or more agreeing votes, no conflict.
consensus = df[
    (df["votes"] >= 2) &
    (~df["conflict"]) &
    (df["valid_suggestion"])
].copy()

consensus["silver_tier"] = "consensus"

# Exactly one vote, no conflict.
single = df[
    (df["votes"] == 1) &
    (~df["conflict"]) &
    (df["valid_suggestion"])
].copy()

single["silver_tier"] = "single_vote"

# Conflicts, no votes, or unusable suggestions.
abstained = df[
    (df["votes"] == 0) |
    (df["conflict"]) |
    (~df["valid_suggestion"])
].copy()

# Save separate files. Original matrix and gold are untouched.
consensus.to_csv(
    DATA / "silver_consensus.csv", index=False
)

single.to_csv(
    DATA / "silver_single_vote.csv", index=False
)

abstained.to_csv(
    DATA / "silver_abstained.csv", index=False
)

print("\n========== SILVER DATASET SUMMARY ==========")
print("Original candidates:", len(df))
print("Consensus silver:", len(consensus))
print("Single-vote silver:", len(single))
print("Abstained:", len(abstained))
print(
    "Total accounted for:",
    len(consensus) + len(single) + len(abstained)
)

print("\n========== CONSENSUS CLASS COUNTS ==========")
print(consensus["silver_label"].value_counts())

print("\n========== SINGLE-VOTE CLASS COUNTS ==========")
print(single["silver_label"].value_counts())

print("\n========== FILES CREATED ==========")
print("silver_consensus.csv")
print("silver_single_vote.csv")
print("silver_abstained.csv")

