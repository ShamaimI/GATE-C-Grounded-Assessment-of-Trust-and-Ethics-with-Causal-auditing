
from pathlib import Path
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "validation_sets"

gold = pd.read_csv(DATA_DIR / "claim_strength_v1.csv")

raw_files = [
    "wildchat_candidates_raw.csv",
    "wildchat_candidates_raw2.csv",
    "wildchat_candidates_raw3.csv",
]

frames = []

for filename in raw_files:
    path = DATA_DIR / filename
    df = pd.read_csv(path, encoding="utf-8-sig")

    # Clean possible whitespace around column names
    df.columns = df.columns.str.strip()

    if "claim_candidate" in df.columns:
        frames.append(df)

raw = pd.concat(frames, ignore_index=True)

gold = gold[
    gold["source"].str.contains("WildChat", case=False, na=False)
].copy()

gold["claim"] = gold["claim"].fillna("").astype(str)
raw["claim_candidate"] = (
    raw["claim_candidate"].fillna("").astype(str)
)

print("Gold WildChat claims:", len(gold))
print("Raw candidates:", len(raw))

# Character n-grams can detect small wording and punctuation changes.
vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=1,
    max_features=150000
)

corpus = raw["claim_candidate"].tolist()
matrix = vectorizer.fit_transform(corpus)
gold_matrix = vectorizer.transform(gold["claim"].tolist())

similarities = cosine_similarity(gold_matrix, matrix)

print("\nTOP APPROXIMATE MATCHES")
print("=" * 75)

for i, (_, row) in enumerate(gold.iterrows()):
    top_indices = similarities[i].argsort()[-3:][::-1]

    print(f"\nGold ID: {row['ID']} | Label: {row['label']} | Split: {row['split']}")
    print("GOLD:", row["claim"][:350])

    for idx in top_indices:
        candidate = raw.iloc[idx]
        score = similarities[i, idx]

        print(f"\n  Similarity: {score:.3f}")
        print("  Candidate ID:", candidate["candidate_id"])
        print("  Conversation hash:", candidate["conversation_hash"])
        print("  Candidate:", candidate["claim_candidate"][:350])

print("\nDiagnostic completed. No matches have been accepted automatically.")
