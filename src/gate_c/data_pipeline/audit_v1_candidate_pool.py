from pathlib import Path
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "validation_sets"
PIPELINE = Path(__file__).resolve().parent

matrix_path = DATA / "weak_supervision_label_matrix.csv"
script_path = PIPELINE / "build_weak_supervision_matrix.py"

# Preserve V1 artifacts without overwriting existing snapshots.
for source, destination in [
    (matrix_path, DATA / "weak_supervision_label_matrix_v1_frozen.csv"),
    (script_path, PIPELINE / "build_weak_supervision_matrix_v1_frozen.py"),
]:
    if source.exists() and not destination.exists():
        shutil.copy2(source, destination)
        print("Frozen:", destination.name)
    elif destination.exists():
        print("Snapshot already exists:", destination.name)
    else:
        print("WARNING: source not found:", source)

df = pd.read_csv(matrix_path)

lf_cols = [
    "A_definition", "A_structure",
    "B_quantitative", "B_empirical",
    "C_research_gap", "C_novelty",
    "D_advice", "D_evaluation",
    "N_question", "N_instruction", "N_conversation"
]

print("\n========== V1 CANDIDATE-POOL LF AUDIT ==========")
print("Candidates:", len(df))
print("Unique conversations:", df["conversation_hash"].nunique())

summary = []

for lf in lf_cols:
    active = df[df[lf].isin(["A", "B", "C", "D", "N"])]
    summary.append({
        "labeling_function": lf,
        "target_class": lf.split("_")[0],
        "coverage": len(active),
        "coverage_rate": len(active) / len(df),
        "unique_conversations": active["conversation_hash"].nunique()
    })

summary_df = pd.DataFrame(summary)
print("\nPer-function coverage:")
print(summary_df.to_string(index=False))

summary_df.to_csv(DATA / "weak_supervision_v1_candidate_coverage.csv", index=False)

print("\n========== TRIGGERED EXAMPLES BY LF ==========")

for lf in lf_cols:
    active = df[df[lf].isin(["A", "B", "C", "D", "N"])]

    print("\n" + "=" * 85)
    print(f"{lf}: {len(active)} triggers")

    if active.empty:
        print("No examples.")
        continue

    sample = active.sample(
        n=min(8, len(active)),
        random_state=42
    )

    for _, row in sample.iterrows():
        claim = str(row["claim_candidate"]).replace("\n", " ")
        print(
            f"\n{row['candidate_id']} | LF={row[lf]} | "
            f"votes={row['votes']} | {claim[:350]}"
        )

print("\nSaved:")
print(DATA / "weak_supervision_v1_candidate_coverage.csv")
