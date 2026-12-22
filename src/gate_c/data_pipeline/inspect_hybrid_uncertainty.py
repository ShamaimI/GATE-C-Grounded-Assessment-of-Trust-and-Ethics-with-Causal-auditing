from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "validation_sets"

df = pd.read_csv(DATA / "hybrid_signal_diagnostics.csv")

print("\n========== SCORE GAP BY SIGNAL STATUS ==========")
print(
    df.groupby("ws_status")["ml_score_gap"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(4)
    .to_string()
)

print("\n========== SCORE GAP QUARTILES ==========")
print(
    df.groupby("ws_status")["ml_score_gap"]
    .quantile([0.25, 0.50, 0.75])
    .unstack()
    .round(4)
    .to_string()
)

print("\n========== ML PREDICTIONS BY SIGNAL STATUS ==========")
print(
    pd.crosstab(
        df["ws_status"],
        df["ml_prediction"],
        margins=True
    ).to_string()
)

print("\n========== ML PREDICTIONS IN DISAGREEMENTS ==========")
disagree = df[df["signal_comparison"] == "ML_WS_DISAGREE"]

print(
    pd.crosstab(
        disagree["ws_label"],
        disagree["ml_prediction"],
        margins=True
    ).to_string()
)

print("\n========== LOWEST-MARGIN EXAMPLES ==========")
low_margin = df.nsmallest(20, "ml_score_gap")

print(
    low_margin[
        ["candidate_id", "claim_candidate", "ml_prediction",
         "ws_label", "ws_status", "ml_score_gap"]
    ].to_string(index=False)
)
