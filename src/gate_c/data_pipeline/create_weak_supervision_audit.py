from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "validation_sets"

df = pd.read_csv(DATA / "gold_hybrid_evaluation.csv")

lf_cols = [
    "A_definition", "A_structure",
    "B_quantitative", "B_empirical",
    "C_research_gap", "C_novelty",
    "D_advice", "D_evaluation",
    "N_question", "N_instruction", "N_conversation"
]

gold_col = "gold_label"

rows = []

for lf in lf_cols:
    active = df[df[lf].isin(["A", "B", "C", "D", "N"])]

    coverage = len(active)
    correct = int((active[lf] == active[gold_col]).sum())

    rows.append({
        "labeling_function": lf,
        "target_class": lf.split("_")[0],
        "coverage": coverage,
        "coverage_rate": coverage / len(df),
        "correct": correct,
        "incorrect": coverage - correct,
        "accuracy_when_active": correct / coverage if coverage else None
    })

report = pd.DataFrame(rows)

report_path = DATA / "weak_supervision_v1_gold_audit.csv"
report.to_csv(report_path, index=False)

covered = df[
    df[lf_cols].isin(["A", "B", "C", "D", "N"]).any(axis=1)
].copy()

covered_path = DATA / "weak_supervision_v1_gold_examples.csv"
covered.to_csv(covered_path, index=False)

print("\n========== WEAK SUPERVISION V1 AUDIT ==========")
print("Gold records:", len(df))
print("Covered records:", len(covered))
print("Overall coverage:", round(len(covered) / len(df), 4))

print("\nPer-LF performance:")
print(report.to_string(index=False))

print("\nCovered gold class distribution:")
print(covered[gold_col].value_counts().to_string())

print("\nLF predicted class distribution:")
predicted = []
for lf in lf_cols:
    predicted.extend(
        df.loc[df[lf].isin(["A", "B", "C", "D", "N"]), lf].tolist()
    )

print(pd.Series(predicted).value_counts().to_string())

print("\nSaved:")
print(report_path)
print(covered_path)

print("\nVersion 1 labeling functions were not modified.")
print("Gold labels were not modified.")
