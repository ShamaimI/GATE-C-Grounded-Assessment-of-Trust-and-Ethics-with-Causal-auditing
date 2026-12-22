import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

DATA = Path("../../../data/validation_sets")

GOLD = DATA / "claim_strength_gold_clean.csv"
CANDIDATES = DATA / "weak_supervision_label_matrix.csv"

gold = pd.read_csv(GOLD)
candidates = pd.read_csv(CANDIDATES)

gold["claim"] = gold["claim"].fillna("").astype(str)
gold["label"] = gold["label"].astype(str).str.strip()

candidates["claim_candidate"] = (
    candidates["claim_candidate"].fillna("").astype(str)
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

model = Pipeline([
    ("features", features),
    ("classifier", LinearSVC(
        class_weight="balanced",
        random_state=42
    ))
])

print("Training final model on all gold records...")
model.fit(gold["claim"], gold["label"])

print("Scoring unlabeled candidates...")
scores = model.decision_function(candidates["claim_candidate"])

classes = model.named_steps["classifier"].classes_
predictions = model.predict(candidates["claim_candidate"])

sorted_scores = scores.copy()
sorted_scores.sort(axis=1)

results = candidates[[
    "candidate_id",
    "conversation_hash",
    "claim_candidate"
]].copy()

results["ml_prediction"] = predictions
results["ml_top_score"] = sorted_scores[:, -1]
results["ml_second_score"] = sorted_scores[:, -2]
results["ml_score_gap"] = (
    sorted_scores[:, -1] - sorted_scores[:, -2]
)

output = DATA / "final_model_candidate_predictions.csv"
results.to_csv(output, index=False)

print("\n========== FINAL MODEL PREDICTIONS ==========")
print("Gold training records:", len(gold))
print("Candidate records:", len(results))
print("\nPredicted class distribution:")
print(results["ml_prediction"].value_counts().to_string())

print("\nDecision score gap summary:")
print(results["ml_score_gap"].describe().to_string())

print("\nSaved:", output)
print("\nThese are model predictions, NOT gold labels.")
print("Decision scores are NOT calibrated probabilities.")
