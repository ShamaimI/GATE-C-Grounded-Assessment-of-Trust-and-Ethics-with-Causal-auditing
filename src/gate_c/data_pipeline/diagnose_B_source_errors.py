import pandas as pd
from pathlib import Path

DATA = Path("../../../data/validation_sets")
INPUT = DATA / "repro_combined_tfidf_oof_predictions.csv"

df = pd.read_csv(INPUT)

models = {
    "Logistic Regression": "logistic_regression_prediction",
    "Linear SVM": "linear_svm_prediction"
}

for model, pred_col in models.items():

    print(f"\n========== {model}: ACTUAL B PREDICTIONS ==========")

    b = df[df["label"] == "B"].copy()

    print("\nPredicted-label distribution:")
    print(b[pred_col].value_counts().reindex(
        ["A", "B", "C", "D", "N"], fill_value=0
    ).to_string())

    print("\nB predictions grouped by source:")
    table = pd.crosstab(
        b["source"],
        b[pred_col]
    ).reindex(columns=["A", "B", "C", "D", "N"], fill_value=0)

    table["B_total"] = table.sum(axis=1)
    print(table.to_string())

    print("\nIncorrectly classified B claims:")
    errors = b[b[pred_col] != "B"]

    for _, row in errors.iterrows():
        print(
            f"\n{row['ID']} | {row['source']} | "
            f"Predicted: {row[pred_col]}"
        )
        print(row["claim"])

print("\n========== END OF B DIAGNOSTIC ==========")
