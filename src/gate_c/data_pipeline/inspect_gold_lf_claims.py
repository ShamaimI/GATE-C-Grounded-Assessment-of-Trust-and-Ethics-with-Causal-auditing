from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "validation_sets"

df = pd.read_csv(DATA / "gold_hybrid_evaluation.csv")

lf_cols = [
    "A_definition", "A_structure", "B_quantitative",
    "B_empirical", "C_research_gap", "C_novelty",
    "D_advice", "D_evaluation", "N_question",
    "N_instruction", "N_conversation"
]

active = df[
    df[lf_cols].notna().any(axis=1)
].copy()

print("\n========== GOLD CLAIMS TRIGGERING LABELING FUNCTIONS ==========")

for _, row in active.iterrows():
    print("\n" + "=" * 75)
    print("ID:", row["ID"])
    print("CLAIM:", row["claim_gold"])
    print("GOLD LABEL:", row["gold_label"])
    print("ML PREDICTION:", row["ml_prediction"])

    for lf in lf_cols:
        value = row[lf]
        if pd.notna(value):
            print(f"{lf}: {value}")

    print("LF LABEL:", row["lf_label"])
    print("LF VOTES:", row["lf_votes"])
    print("LF STATUS:", row["lf_status"])
