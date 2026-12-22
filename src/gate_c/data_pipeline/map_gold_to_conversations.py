
from pathlib import Path
import pandas as pd
import re

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "validation_sets"

gold = pd.read_csv(DATA_DIR / "claim_strength_v1.csv")

raw_files = [
    "wildchat_candidates_raw.csv",
    "wildchat_candidates_raw2.csv",
    "wildchat_candidates_raw3.csv",
]

def normalize(text):
    if pd.isna(text):
        return ""
    text = str(text).casefold().strip()
    return re.sub(r"\s+", " ", text)

# Load raw candidate files and inspect their schemas
raw_frames = []

for filename in raw_files:
    path = DATA_DIR / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)

    if not path.exists():
        print("Not found.")
        continue

    raw = pd.read_csv(path, encoding="utf-8-sig")
    print("Columns:", [repr(c) for c in raw.columns])

    if "claim_candidate" not in raw.columns:
        print("WARNING: claim_candidate column missing. Skipping this file.")
        continue

    required = {"conversation_hash", "candidate_id"}
    if not required.issubset(raw.columns):
        print("WARNING: Required identifier columns missing.")
        continue

    raw["normalized_claim"] = raw["claim_candidate"].apply(normalize)
    raw_frames.append(raw)

if not raw_frames:
    raise RuntimeError("No usable WildChat raw files found.")

raw_all = pd.concat(raw_frames, ignore_index=True)

# Build exact text-to-conversation mapping
mapping = {}

for _, row in raw_all.iterrows():
    key = row["normalized_claim"]
    if key:
        mapping.setdefault(key, []).append({
            "candidate_id": row["candidate_id"],
            "conversation_hash": row["conversation_hash"]
        })

wildchat_gold = gold[
    gold["source"].str.contains("WildChat", case=False, na=False)
].copy()

results = []

for _, row in wildchat_gold.iterrows():
    matches = mapping.get(normalize(row["claim"]), [])

    hashes = sorted({
        str(m["conversation_hash"])
        for m in matches
        if pd.notna(m["conversation_hash"])
    })

    results.append({
        "ID": row["ID"],
        "label": row["label"],
        "split": row["split"],
        "claim": row["claim"],
        "match_count": len(matches),
        "conversation_hashes": ";".join(hashes),
        "candidate_ids": ";".join(
            str(m["candidate_id"]) for m in matches
        )
    })

result_df = pd.DataFrame(results)

output = DATA_DIR / "gold_wildchat_conversation_mapping.csv"
result_df.to_csv(output, index=False, encoding="utf-8-sig")

print("\n" + "=" * 65)
print("MAPPING RESULTS")
print("=" * 65)

print("WildChat gold claims:", len(result_df))
print("Exact matches:", (result_df["match_count"] > 0).sum())
print("Unmatched:", (result_df["match_count"] == 0).sum())
print("Claims with multiple conversation hashes:",
      (result_df["conversation_hashes"].str.contains(";")).sum())

print("\nDetailed mapping:")
print(
    result_df[
        ["ID", "label", "split", "match_count", "conversation_hashes"]
    ].to_string(index=False)
)

print("\nSaved:", output)
