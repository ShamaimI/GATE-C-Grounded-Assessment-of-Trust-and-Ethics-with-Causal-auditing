
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "validation_sets"

# Load gold claims
gold = pd.read_csv(DATA_DIR / "claim_strength_v1.csv")
gold = gold[
    gold["source"].str.contains("WildChat", case=False, na=False)
].copy()

# Load raw candidates
files = [
    "wildchat_candidates_raw.csv",
    "wildchat_candidates_raw2.csv",
    "wildchat_candidates_raw3.csv",
]

frames = []

for filename in files:
    df = pd.read_csv(DATA_DIR / filename, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    frames.append(df)

raw = pd.concat(frames, ignore_index=True)

raw["claim_candidate"] = raw["claim_candidate"].fillna("").astype(str)
raw["conversation_hash"] = raw["conversation_hash"].fillna("").astype(str)

raw = raw[
    (raw["claim_candidate"].str.strip() != "")
    & (raw["conversation_hash"].str.strip() != "")
]

raw = raw.drop_duplicates(
    subset=["conversation_hash", "claim_candidate"]
).reset_index(drop=True)

print("Gold claims:", len(gold))
print("Raw candidates:", len(raw))
print("Calculating similarities...")

# Vectorize
vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=1,
    max_features=100000,
    dtype=np.float32
)

raw_matrix = vectorizer.fit_transform(raw["claim_candidate"])
gold_matrix = vectorizer.transform(gold["claim"].fillna("").astype(str))

similarities = cosine_similarity(gold_matrix, raw_matrix)

# Convert columns to arrays once; avoid repeated DataFrame row access.
candidate_ids = raw["candidate_id"].to_numpy()
conversation_hashes = raw["conversation_hash"].to_numpy()
candidate_claims = raw["claim_candidate"].to_numpy()

results = []

for i in range(len(gold)):
    scores = similarities[i]

    # Inspect the 200 highest-scoring candidates.
    top_indices = np.argpartition(scores, -min(200, len(scores)))[-200:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    seen_hashes = set()
    rank = 0

    for j in top_indices:
        conv_hash = conversation_hashes[j]

        if conv_hash in seen_hashes:
            continue

        seen_hashes.add(conv_hash)
        rank += 1

        results.append({
            "gold_id": gold.iloc[i]["ID"],
            "gold_label": gold.iloc[i]["label"],
            "gold_split": gold.iloc[i]["split"],
            "similarity": round(float(scores[j]), 4),
            "candidate_id": candidate_ids[j],
            "conversation_hash": conv_hash,
            "candidate_claim": candidate_claims[j],
            "rank": rank
        })

        if rank == 5:
            break

output = pd.DataFrame(results)

output_path = DATA_DIR / "wildchat_match_candidates.csv"
output.to_csv(output_path, index=False, encoding="utf-8-sig")

# Summary only
best = output[output["rank"] == 1]

print("\n" + "=" * 45)
print("MATCHING SUMMARY")
print("=" * 45)
print("Gold claims processed:", len(gold))
print("Gold claims with a match:", len(best))

for threshold in [0.90, 0.80, 0.70, 0.60]:
    count = (best["similarity"] >= threshold).sum()
    print(f"Matches >= {threshold}: {count}")

print("\nTop 5 matches:")
print(
    best[["gold_id", "similarity", "candidate_id"]]
    .head()
    .to_string(index=False)
)

print("\nSaved:", output_path)
print("Full matches are in the CSV, not printed here.")
