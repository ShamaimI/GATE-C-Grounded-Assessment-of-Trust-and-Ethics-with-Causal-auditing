import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score

DATA = Path("../../../data/validation_sets")
INPUT = DATA / "repro_combined_tfidf_oof_predictions.csv"

df = pd.read_csv(INPUT)

classes = ["A", "B", "C", "D", "N"]
models = {
    "Logistic Regression": "logistic_regression_prediction",
    "Linear SVM": "linear_svm_prediction"
}

source_results = []
error_frames = []

for model_name, pred_col in models.items():

    print(f"\n========== {model_name} ==========")

    for source, group in df.groupby("source"):

        actual = group["label"]
        predicted = group[pred_col]

        b_mask = actual == "B"
        b_support = int(b_mask.sum())

        b_recall = (
            (predicted[b_mask] == "B").mean()
            if b_support > 0 else None
        )

        source_results.append({
            "model": model_name,
            "source": source,
            "records": len(group),
            "accuracy": accuracy_score(actual, predicted),
            "macro_f1": f1_score(
                actual,
                predicted,
                labels=classes,
                average="macro",
                zero_division=0
            ),
            "B_support": b_support,
            "B_recall": b_recall
        })

    errors = df[df["label"] != df[pred_col]].copy()
    errors["model"] = model_name
    errors["predicted_label"] = errors[pred_col]
    errors["error_type"] = (
        errors["label"].astype(str)
        + "_predicted_as_"
        + errors[pred_col].astype(str)
    )

    error_frames.append(errors[[
        "model", "ID", "source", "claim",
        "label", "predicted_label", "error_type"
    ]])

    print("Incorrect predictions:", len(errors))
    print("Correct predictions:", len(df) - len(errors))

source_df = pd.DataFrame(source_results)
errors_df = pd.concat(error_frames, ignore_index=True)

source_df.to_csv(
    DATA / "repro_source_level_performance.csv",
    index=False
)

errors_df.to_csv(
    DATA / "repro_combined_tfidf_errors.csv",
    index=False
)

print("\n========== LINEAR SVM SOURCE RESULTS ==========")

svm = source_df[
    source_df["model"] == "Linear SVM"
].sort_values("records", ascending=False)

print(svm.to_string(index=False))

print("\n========== SOURCES WITH AT LEAST 3 B CLAIMS ==========")

print(
    svm[svm["B_support"] >= 3][[
        "source", "records", "B_support", "B_recall"
    ]].to_string(index=False)
)

print("\n========== FILES SAVED ==========")
print("repro_source_level_performance.csv")
print("repro_combined_tfidf_errors.csv")
