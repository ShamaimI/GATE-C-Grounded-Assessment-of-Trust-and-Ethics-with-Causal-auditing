from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

import build_weak_supervision_matrix as ws

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "validation_sets"

gold = pd.read_csv(DATA / "claim_strength_gold_clean.csv")
oof = pd.read_csv(DATA / "repro_combined_tfidf_oof_predictions.csv")

# Confirm that gold and OOF records correspond exactly.
merged = gold.merge(
    oof[["ID", "claim", "label", "linear_svm_prediction"]],
    on="ID",
    how="inner",
    suffixes=("_gold", "_oof"),
    validate="one_to_one"
)

if len(merged) != len(gold) or len(merged) != len(oof):
    raise ValueError("Gold and OOF records do not match one-to-one.")

if not (merged["claim_gold"] == merged["claim_oof"]).all():
    raise ValueError("Claim text mismatch between gold and OOF files.")

if not (merged["label_gold"] == merged["label_oof"]).all():
    raise ValueError("Gold label mismatch between gold and OOF files.")

merged["gold_label"] = merged["label_gold"]
merged["ml_prediction"] = merged["linear_svm_prediction"]

lf_functions = {
    "A_definition": ws.lf_a_definition,
    "A_structure": ws.lf_a_structure,
    "B_quantitative": ws.lf_b_quantitative,
    "B_empirical": ws.lf_b_empirical,
    "C_research_gap": ws.lf_c_research_gap,
    "C_novelty": ws.lf_c_novelty,
    "D_advice": ws.lf_d_advice,
    "D_evaluation": ws.lf_d_evaluation,
    "N_question": ws.lf_n_question,
    "N_instruction": ws.lf_n_instruction,
    "N_conversation": ws.lf_n_conversation,
}

# Apply the same labeling functions to the gold claims.
for name, function in lf_functions.items():
    merged[name] = merged["claim_gold"].fillna("").apply(function)

lf_columns = list(lf_functions.keys())

def summarize_lfs(row):
    votes = [
        row[column]
        for column in lf_columns
        if row[column] in {"A", "B", "C", "D", "N"}
    ]
    unique = sorted(set(votes))

    if len(unique) == 0:
        return pd.Series(["", 0, "NO_VOTE"])

    if len(unique) > 1:
        return pd.Series(["", len(votes), "CONFLICT"])

    if len(votes) >= 2:
        return pd.Series([unique[0], len(votes), "MULTI_VOTE_AGREEMENT"])

    return pd.Series([unique[0], 1, "SINGLE_LF_VOTE"])

merged[["lf_label", "lf_votes", "lf_status"]] = merged.apply(
    summarize_lfs, axis=1
)

# Evaluate the source-grouped out-of-fold model.
labels = ["A", "B", "C", "D", "N"]
y_true = merged["gold_label"]
y_pred = merged["ml_prediction"]

print("\n========== GOLD-ONLY OOF MODEL ==========")
print("Records:", len(merged))
print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
print("Macro-F1:", round(f1_score(y_true, y_pred, labels=labels, average="macro"), 4))

print("\nClassification report:")
print(classification_report(
    y_true, y_pred, labels=labels, zero_division=0
))

print("\nConfusion matrix (rows=gold, columns=prediction):")
print(pd.DataFrame(
    confusion_matrix(y_true, y_pred, labels=labels),
    index=labels,
    columns=labels
).to_string())

# Evaluate weak-supervision coverage and accuracy.
covered = merged[merged["lf_label"] != ""]
print("\n========== WEAK SUPERVISION ON GOLD ==========")
print("Gold records with LF label:", len(covered))
print("LF coverage:", round(len(covered) / len(merged), 4))
print("LF conflicts:", int((merged["lf_status"] == "CONFLICT").sum()))
print("LF no-vote:", int((merged["lf_status"] == "NO_VOTE").sum()))

if len(covered):
    print(
        "LF accuracy on covered records:",
        round(accuracy_score(covered["gold_label"], covered["lf_label"]), 4)
    )

    print("\nLF predicted class vs gold class:")
    print(pd.crosstab(
        covered["gold_label"],
        covered["lf_label"],
        rownames=["Gold"],
        colnames=["LF"]
    ).to_string())

# Evaluate each LF separately.
print("\n========== INDIVIDUAL LF PERFORMANCE ==========")
lf_results = []

for name in lf_columns:
    active = merged[merged[name].isin(labels)]

    if len(active):
        correct = (active[name] == active["gold_label"]).sum()
        accuracy = correct / len(active)
    else:
        correct = 0
        accuracy = np.nan

    lf_results.append({
        "labeling_function": name,
        "coverage": len(active),
        "correct": int(correct),
        "accuracy_when_active": accuracy
    })

lf_report = pd.DataFrame(lf_results)
print(lf_report.to_string(index=False))

# Compare model and LF on records where the LF produced one unambiguous label.
print("\n========== ML / LF AGREEMENT ON GOLD ==========")
comparable = merged[merged["lf_label"] != ""].copy()
comparable["signals_agree"] = (
    comparable["ml_prediction"] == comparable["lf_label"]
)

agree = comparable[comparable["signals_agree"]]
disagree = comparable[~comparable["signals_agree"]]

print("Comparable records:", len(comparable))
print("ML/LF agreement:", len(agree))
print("ML/LF disagreement:", len(disagree))

if len(agree):
    print(
        "Gold accuracy when ML and LF agree:",
        round((agree["gold_label"] == agree["ml_prediction"]).mean(), 4)
    )

if len(disagree):
    print(
        "ML accuracy on disagreement records:",
        round((disagree["gold_label"] == disagree["ml_prediction"]).mean(), 4)
    )
    print(
        "LF accuracy on disagreement records:",
        round((disagree["gold_label"] == disagree["lf_label"]).mean(), 4)
    )

# Save an auditable gold evaluation file.
output = DATA / "gold_hybrid_evaluation.csv"
lf_output = DATA / "gold_lf_performance.csv"

merged.to_csv(output, index=False)
lf_report.to_csv(lf_output, index=False)

print("\nSaved:")
print(output)
print(lf_output)

print("\nGold labels were not changed.")
print("OOF predictions were not retrained or replaced.")
