from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "validation_sets"

path = DATA / "gold_hybrid_evaluation.csv"
df = pd.read_csv(path)

print("\n========== GOLD HYBRID FILE STRUCTURE ==========")
print("Rows:", len(df))
print("Columns:", list(df.columns))

lf_names = [
    "A_definition",
    "A_structure",
    "B_quantitative",
    "B_empirical",
    "C_research_gap",
    "C_novelty",
    "D_advice",
    "D_evaluation",
    "N_question",
    "N_instruction",
    "N_conversation"
]

available_lfs = [c for c in lf_names if c in df.columns]

print("\nAvailable LF columns:", available_lfs)

if available_lfs:
    active = df[
        df[available_lfs].fillna("").astype(str)
        .apply(lambda row: any(v in ["A", "B", "C", "D", "N"] for v in row), axis=1)
    ].copy()

    print("\n========== ALL LF-COVERED GOLD RECORDS ==========")
    print("Covered records:", len(active))

    display_cols = [
        c for c in [
            "ID", "claim", "label",
            "linear_svm_prediction",
            "LF_label", "lf_prediction",
            "votes", "suggested_classes"
        ] if c in active.columns
    ] + available_lfs

    print(active[display_cols].to_string(index=False))
else:
    print("\nNo individual LF columns found.")
    print("\nFirst 15 evaluation rows:")
    print(df.head(15).to_string(index=False))

print("\n========== LF PERFORMANCE SUMMARY ==========")
perf_path = DATA / "gold_lf_performance.csv"
if perf_path.exists():
    perf = pd.read_csv(perf_path)
    print(perf.to_string(index=False))
