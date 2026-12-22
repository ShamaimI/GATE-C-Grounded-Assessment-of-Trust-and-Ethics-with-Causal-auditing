import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    recall_score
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

features = FeatureUnion([
    ("word", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        strip_accents="unicode"
    )),
    ("char", TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=1,
        sublinear_tf=True,
        strip_accents="unicode",
        max_features=100000
    ))
])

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

all_metrics = []
all_reports = []
all_predictions = []

print("\n========== COMBINED TF-IDF REPRODUCIBILITY ==========")
print("Gold records:", len(df))
print("Unique sources:", groups.nunique())
print("Word features: unigrams + bigrams")
print("Character features: 3-5 grams")
print("Evaluation: 3-fold StratifiedGroupKFold")
print("Random state: 42")

for model_name, classifier in models.items():

    print(f"\n========== {model_name} ==========")

    oof = [None] * len(df)

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups), start=1
    ):

        train_groups = set(groups.iloc[train_idx])
        test_groups = set(groups.iloc[test_idx])

        assert not train_groups.intersection(test_groups)

        pipeline = Pipeline([
            ("features", features),
            ("classifier", classifier)
        ])

        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        predictions = pipeline.predict(X.iloc[test_idx])

        for idx, prediction in zip(test_idx, predictions):
            oof[idx] = prediction

        fold_accuracy = accuracy_score(
            y.iloc[test_idx], predictions
        )
        fold_f1 = f1_score(
            y.iloc[test_idx],
            predictions,
            labels=classes,
            average="macro",
            zero_division=0
        )

        print(
            f"Fold {fold}: "
            f"Accuracy={fold_accuracy:.4f}, "
            f"Macro-F1={fold_f1:.4f}"
        )

        all_metrics.append({
            "model": model_name,
            "fold": fold,
            "accuracy": fold_accuracy,
            "macro_f1": fold_f1,
            "train_records": len(train_idx),
            "test_records": len(test_idx)
        })

    assert all(p is not None for p in oof)

    predictions = pd.Series(oof, index=df.index)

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

    report = classification_report(
        y, predictions,
        labels=classes,
        output_dict=True,
        zero_division=0
    )

    print("\nPooled accuracy:", round(accuracy, 4))
    print("Pooled macro-F1:", round(macro_f1, 4))
    print("Pooled weighted-F1:", round(weighted_f1, 4))
    print("\n", classification_report(
        y, predictions,
        labels=classes,
        zero_division=0
    ))

    for label in classes:
        all_reports.append({
            "model": model_name,
            "class": label,
            "precision": report[label]["precision"],
            "recall": report[label]["recall"],
            "f1": report[label]["f1-score"],
            "support": report[label]["support"]
        })

    matrix = confusion_matrix(y, predictions, labels=classes)

    confusion_df = pd.DataFrame(
        matrix,
        index=[f"Actual_{c}" for c in classes],
        columns=[f"Predicted_{c}" for c in classes]
    )

    safe_name = model_name.lower().replace(" ", "_")

    confusion_df.to_csv(
        DATA / f"repro_combined_confusion_{safe_name}.csv"
    )

    result = df[["ID", "source", "claim", "label"]].copy()
    result[f"{safe_name}_prediction"] = predictions.values
    all_predictions.append(result)

    all_metrics.append({
        "model": model_name,
        "fold": "POOLED_OOF",
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    })

metrics_df = pd.DataFrame(all_metrics)
reports_df = pd.DataFrame(all_reports)

metrics_df.to_csv(
    DATA / "repro_combined_tfidf_metrics.csv",
    index=False
)

reports_df.to_csv(
    DATA / "repro_combined_tfidf_classification_report.csv",
    index=False
)

predictions_df = df[["ID", "source", "claim", "label"]].copy()

for result in all_predictions:
    pred_col = [
        c for c in result.columns if c.endswith("_prediction")
    ][0]
    predictions_df[pred_col] = result[pred_col].values

predictions_df.to_csv(
    DATA / "repro_combined_tfidf_oof_predictions.csv",
    index=False
)

print("\n========== REPRODUCIBILITY COMPLETE ==========")
print(metrics_df.to_string(index=False))
print("\nNew files saved with repro_ prefix.")
print("Original baseline files untouched.")
