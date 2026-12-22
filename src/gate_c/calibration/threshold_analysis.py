import pandas as pd
import re
import numpy as np
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction import DictVectorizer

nlp = spacy.load("en_core_web_sm")

df = pd.read_csv("data/validation_sets/claim_strength_v1.csv")

def primary_label(lbl):
    lbl = str(lbl).strip()
    m = re.match(r"^([ABCDN])", lbl)
    return m.group(1) if m else None

df["primary"] = df["label"].apply(primary_label)
work = df[df["primary"].notna()].copy()
proto = work[work["split"] == "P"].copy()
held = work[work["split"] == "H"].copy()

print(f"Prototype set: {len(proto)} rows, classes {sorted(proto['primary'].unique())}")
print(f"Heldout set: {len(held)} rows\n")
print("=== Class distribution (prototype) ===")
print(proto["primary"].value_counts())
print("\n=== Class distribution (heldout) ===")
print(held["primary"].value_counts())
print()

pd.set_option("display.width", 140)
pd.set_option("display.max_colwidth", 40)

# ============================================================
# APPROACH 1: Embeddings (bge-small) + KNN/Tree
# ============================================================
print("="*60)
print("APPROACH 1: Semantic Embeddings")
print("="*60)

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
X_train_emb = model.encode(proto["claim"].tolist(), normalize_embeddings=True)
X_test_emb = model.encode(held["claim"].tolist(), normalize_embeddings=True)
y_train = proto["primary"].values
y_test = held["primary"].values

print("\n--- KNN ---")
for k in [1, 3, 5]:
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", weights="distance")
    knn.fit(X_train_emb, y_train)
    preds = knn.predict(X_test_emb)
    acc = (preds == y_test).mean()
    print(f"k={k}: accuracy = {acc:.3f} ({(preds==y_test).sum()}/{len(y_test)})")
    if k == 5:
        knn_preds = preds

print("\n--- Decision Tree on embeddings ---")
for depth in [3, 5, None]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42, class_weight="balanced")
    tree.fit(X_train_emb, y_train)
    preds = tree.predict(X_test_emb)
    train_preds = tree.predict(X_train_emb)
    acc = (preds == y_test).mean()
    train_acc = (train_preds == y_train).mean()
    print(f"max_depth={depth}: heldout = {acc:.3f} ({(preds==y_test).sum()}/{len(y_test)})  |  train = {train_acc:.3f}  |  gap = {train_acc-acc:.3f}")

print("\nPer-class accuracy (KNN k=5):")
emb_results = held[["ID", "primary"]].copy()
emb_results["pred"] = knn_preds
emb_results["correct"] = emb_results["primary"] == emb_results["pred"]
print(emb_results.groupby("primary")["correct"].mean())

# ============================================================
# APPROACH 2: Structural features + Tree
# ============================================================
print("\n" + "="*60)
print("APPROACH 2: Structural/Lexical Features")
print("="*60)

HEDGE_WORDS = {"could", "may", "might", "can", "theoretically", "possibly",
               "potentially", "if", "hypothetically", "conditionally"}
SUPERLATIVES = {"revolutionary", "phenomenally", "perfectly", "exceptional",
                "ultimate", "massive", "powerhouse", "incredible", "incredibly",
                "absolute", "sweet spot", "best", "groundbreaking", "highly regarded",
                "undeniable", "delightful", "ruthless", "unrivaled"}
ABSENCE_PHRASES = {"no peer-reviewed", "novelty lies", "first to", "no literature",
                    "lacks", "not yet been", "no prior work", "gap in",
                    "does not establish", "does not show", "from memory",
                    "needs investigation", "not empty territory", "isn't empty territory",
                    "has not been", "have not been", "not yet", "no evidence",
                    "lack of evidence", "has yet to", "remains unclear"}
DEFINITIONAL_PATTERNS = {"is defined as", "stands for", "refers to", "means",
                          "is a", "are a", "describes what", "uses exactly",
                          "consists of", "is called", "is the", "generates",
                          "operates by", "conditions on"}
CERTAINTY_INFLATORS = {"certified", "ensures", "successfully", "established",
                        "legitimate", "exact", "already exists"}

def extract_features(claim):
    doc = nlp(claim.lower())
    tokens = [t.text for t in doc]
    text = claim.lower()
    has_number = any(t.like_num for t in doc)
    has_unit_pattern = bool(re.search(r"\d+(\.\d+)?", claim))
    hedge_count = sum(1 for w in HEDGE_WORDS if w in tokens)
    superlative_count = sum(1 for w in SUPERLATIVES if w in text)
    absence_count = sum(1 for p in ABSENCE_PHRASES if p in text)
    definitional_count = sum(1 for p in DEFINITIONAL_PATTERNS if p in text)
    certainty_count = sum(1 for w in CERTAINTY_INFLATORS if w in text)
    first_tok = doc[0] if len(doc) else None
    starts_with_verb = bool(first_tok and first_tok.pos_ == "VERB" and first_tok.tag_ == "VB")
    starts_with_wh_question = bool(first_tok and first_tok.text in
                                    ("what", "do", "does", "would", "should", "want", "can", "is", "let", "here"))
    has_comparison_word = any(t.text in ("than", "compared", "unlike") for t in doc)
    return {
        "has_number": int(has_number or has_unit_pattern),
        "hedge_count": hedge_count, "superlative_lexical": superlative_count,
        "absence_count": absence_count, "definitional_count": definitional_count,
        "certainty_inflator_count": certainty_count,
        "starts_with_verb": int(starts_with_verb),
        "starts_with_wh_question": int(starts_with_wh_question),
        "has_comparison_word": int(has_comparison_word),
        "claim_length": len(doc),
    }

proto_feats = [extract_features(c) for c in proto["claim"]]
held_feats = [extract_features(c) for c in held["claim"]]

vec = DictVectorizer(sparse=False)
X_train_struct = vec.fit_transform(proto_feats)
X_test_struct = vec.transform(held_feats)

for depth in [4, 6, None]:
    clf = DecisionTreeClassifier(max_depth=depth, random_state=42, class_weight="balanced")
    clf.fit(X_train_struct, y_train)
    preds = clf.predict(X_test_struct)
    train_preds = clf.predict(X_train_struct)
    acc = (preds == y_test).mean()
    train_acc = (train_preds == y_train).mean()
    print(f"max_depth={depth}: heldout = {acc:.3f} ({(preds==y_test).sum()}/{len(y_test)})  |  train = {train_acc:.3f}  |  gap = {train_acc-acc:.3f}")
    if depth == 6:
        struct_preds = preds

print("\nPer-class accuracy (structural tree, depth=6):")
struct_results = held[["ID", "primary"]].copy()
struct_results["pred"] = struct_preds
struct_results["correct"] = struct_results["primary"] == struct_results["pred"]
print(struct_results.groupby("primary")["correct"].mean())

print("\n=== Feature importances (structural tree, depth=6) ===")
clf6 = DecisionTreeClassifier(max_depth=6, random_state=42, class_weight="balanced")
clf6.fit(X_train_struct, y_train)
for name, imp in sorted(zip(vec.get_feature_names_out(), clf6.feature_importances_), key=lambda x: -x[1]):
    if imp > 0:
        print(f"{name}: {imp:.3f}")