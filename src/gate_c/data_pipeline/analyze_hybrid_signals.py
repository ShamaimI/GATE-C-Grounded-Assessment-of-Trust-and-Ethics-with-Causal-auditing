from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "validation_sets"

ml_path = DATA / "final_model_candidate_predictions.csv"
ws_path = DATA / "weak_supervision_label_matrix.csv"

ml = pd.read_csv(ml_path, dtype={"candidate_id": str})
ws = pd.read_csv(ws_path, dtype={"candidate_id": str})

required_ml = {"candidate_id", "ml_prediction", "ml_score_gap"}
required_ws = {
    "candidate_id", "votes", "suggested_classes",
    "conflict", "no_vote"
}

if not required_ml.issubset(ml.columns):
    raise ValueError(f"Missing ML columns: {required_ml - set(ml.columns)}")

if not required_ws.issubset(ws.columns):
    raise ValueError(f"Missing weak-supervision columns: {required_ws - set(ws.columns)}")

merged = ml.merge(
    ws[list(required_ws)],
    on="candidate_id",
    how="left",
    validate="one_to_one"
)

if merged["votes"].isna().any():
    raise ValueError("Some ML candidates did not match the weak-supervision matrix.")

merged["suggested_classes"] = merged["suggested_classes"].fillna("")
merged["votes"] = merged["votes"].astype(int)
merged["conflict"] = merged["conflict"].astype(bool)
merged["no_vote"] = merged["no_vote"].astype(bool)

def get_ws_label(value):
    value = str(value).strip()
    if value in {"A", "B", "C", "D", "N"}:
        return value
    return ""

merged["ws_label"] = merged["suggested_classes"].apply(get_ws_label)

def get_ws_status(row):
    if row["conflict"]:
        return "LF_CONFLICT"
    if row["no_vote"] or row["votes"] == 0:
        return "NO_WEAK_SUPERVISION"
    if row["votes"] >= 2:
        return "MULTI_VOTE_AGREEMENT"
    return "SINGLE_LF_VOTE"

merged["ws_status"] = merged.apply(get_ws_status, axis=1)

def compare_signals(row):
    if row["ws_status"] == "LF_CONFLICT":
        return "CONFLICT_REVIEW"
    if row["ws_status"] == "NO_WEAK_SUPERVISION":
        return "ML_ONLY"
    if not row["ws_label"]:
        return "UNRESOLVED_WS_LABEL"
    if row["ml_prediction"] == row["ws_label"]:
        return "ML_WS_AGREE"
    return "ML_WS_DISAGREE"

merged["signal_comparison"] = merged.apply(compare_signals, axis=1)

output = DATA / "hybrid_signal_diagnostics.csv"
merged.to_csv(output, index=False)

print("\n========== HYBRID SIGNAL DIAGNOSTICS ==========")
print("Total candidates:", len(merged))

print("\nWeak-supervision status:")
print(merged["ws_status"].value_counts().to_string())

print("\nML vs weak-supervision comparison:")
print(merged["signal_comparison"].value_counts().to_string())

print("\nComparison within weak-supervision records:")
weak = merged[merged["ws_status"] != "NO_WEAK_SUPERVISION"]
print(
    weak.groupby(["ws_status", "signal_comparison"])
    .size()
    .unstack(fill_value=0)
    .to_string()
)

print("\nAgreement by class:")
agree = merged[merged["signal_comparison"] == "ML_WS_AGREE"]
print(agree["ws_label"].value_counts().to_string())

print("\nDisagreement examples:")
disagree = merged[merged["signal_comparison"] == "ML_WS_DISAGREE"]
if len(disagree):
    print(
        disagree[
            ["candidate_id", "claim_candidate", "ml_prediction",
             "ws_label", "suggested_classes", "votes", "ml_score_gap"]
        ].head(15).to_string(index=False)
    )
else:
    print("No disagreements found.")

print("\nSaved:", output)
