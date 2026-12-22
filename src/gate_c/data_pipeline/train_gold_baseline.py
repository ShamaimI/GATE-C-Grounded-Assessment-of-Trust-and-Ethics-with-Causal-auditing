from pathlib import Path
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

DATA = Path("../../../data/validation_sets")
INPUT = DATA / "claim_strength_gold_clean.csv"

df = pd.read_csv(INPUT)

df["claim"] = df["claim"].fillna("").astype(str)
df["label"] = df["label"].astype(str).str.strip()
df["source"] = df["source"].astype(str)

classes = ["A", "B", "C", "D", "N"]

X = df["claim"]
y = df["label"]
groups = df["source"]

cv = StratifiedGroupKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}

all_predictions = []
all_metrics = []
all_reports = []
all_confusion = []

print("\n========== GATE-C GOLD-ONLY BASELINE ==========")
print("Gold records:", len(df))
print("Unique sources:", groups.nunique())
print("Evaluation: 3-fold StratifiedGroupKFold")
print("Classes:", classes)

for model_name, classifier in models.items():

    print(f"\n\n========== {model_name} ==========")

    oof_predictions = [None] * len(df)
    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        train_groups = set(groups.iloc[train_idx])
        test_groups = set(groups.iloc[test_idx])

        assert len(train_groups.intersection(test_groups)) == 0

        pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                    strip_accents="unicode"
                )
            ),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        for index, prediction in zip(test_idx, predictions):
            oof_predictions[index] = prediction

        fold_f1 = f1_score(
            y_test,
            predictions,
            labels=classes,
            average="macro",
            zero_division=0
        )

        fold_accuracy = accuracy_score(y_test, predictions)

        fold_results.append({
            "model": model_name,
            "fold": fold,
            "train_records": len(train_idx),
            "test_records": len(test_idx),
            "macro_f1": fold_f1,
            "accuracy": fold_accuracy
        })

        print(
            f"Fold {fold}: "
            f"Accuracy={fold_accuracy:.4f}, "
            f"Macro-F1={fold_f1:.4f}"
        )

    assert all(pred is not None for pred in oof_predictions)

    # Pooled out-of-fold evaluation.
    predictions = pd.Series(oof_predictions, index=df.index)

    accuracy = accuracy_score(y, predictions)
    macro_f1 = f1_score(
        y, predictions,
        labels=classes,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y, predictions,
        labels=classes,
        average="weighted",
        zero_division=0
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y,
        predictions,
        labels=classes,
        zero_division=0
    )

    print("\n========== POOLED OUT-OF-FOLD RESULTS ==========")
    print("Accuracy:", round(accuracy, 4))
    print("Macro-F1:", round(macro_f1, 4))
    print("Weighted-F1:", round(weighted_f1, 4))

    print("\n========== CLASSIFICATION REPORT ==========")
    report = classification_report(
        y,
        predictions,
        labels=classes,
        output_dict=True,
        zero_division=0
    )

    print(classification_report(
        y,
        predictions,
        labels=classes,
        zero_division=0
    ))

    for i, label in enumerate(classes):
        all_reports.append({
            "model": model_name,
            "class": label,
            "precision": precision[i],
            "recall": recall[i],
            "f1": f1[i],
            "support": support[i]
        })

    matrix = confusion_matrix(
        y, predictions, labels=classes
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=[f"Actual_{c}" for c in classes],
        columns=[f"Predicted_{c}" for c in classes]
    )

    confusion_df.to_csv(
        DATA / f"gold_confusion_{model_name.lower().replace(' ', '_')}.csv"
    )

    print("\nConfusion matrix:")
    print(confusion_df.to_string())

    result = df[["ID", "source", "claim", "label"]].copy()
    result[f"{model_name}_prediction"] = predictions.values

    all_predictions.append(result)

    all_metrics.append({
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    })

    all_metrics.extend(fold_results)

# Save evaluation outputs.
metrics_df = pd.DataFrame(all_metrics)
reports_df = pd.DataFrame(all_reports)

metrics_df.to_csv(
    DATA / "gold_baseline_metrics.csv",
    index=False
)

reports_df.to_csv(
    DATA / "gold_baseline_classification_report.csv",
    index=False
)

predictions_df = df[["ID", "source", "claim", "label"]].copy()

for result in all_predictions:
    prediction_col = [
        c for c in result.columns
        if c.endswith("_prediction")
    ][0]

    predictions_df[prediction_col] = result[prediction_col].values

predictions_df.to_csv(
    DATA / "gold_baseline_oof_predictions.csv",
    index=False
)

print("\n========== BASELINE COMPLETE ==========")
print(metrics_df.to_string(index=False))
print("\nSaved:")
print("gold_baseline_metrics.csv")
print("gold_baseline_classification_report.csv")
print("gold_baseline_oof_predictions.csv")
print("gold_confusion_logistic_regression.csv")
print("gold_confusion_linear_svm.csv")

