
from pathlib import Path
import pandas as pd
import re
from datasets import load_dataset

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "validation_sets"

OLD_FILES = [
    DATA_DIR / "wildchat_candidates_raw.csv",
    DATA_DIR / "wildchat_candidates_raw2.csv",
]

OUTPUT_FILE = DATA_DIR / "wildchat_candidates_raw3.csv"
C_OUTPUT_FILE = DATA_DIR / "wildchat_c_candidates3.csv"

# --------------------------------------------------
# 2. Load existing data and collect conversation IDs
# --------------------------------------------------

print("Loading previously mined candidates...")

old_dfs = [pd.read_csv(file) for file in OLD_FILES]
old_df = pd.concat(old_dfs, ignore_index=True)

seen_hashes = set(
    old_df["conversation_hash"].dropna().astype(str)
)

seen_claims = set(
    old_df["claim_candidate"]
    .dropna()
    .astype(str)
    .str.lower()
    .str.strip()
)

print(f"Existing records: {len(old_df)}")
print(f"Previously mined conversations: {len(seen_hashes)}")
print(f"Existing unique claim texts: {len(seen_claims)}")

# --------------------------------------------------
# 3. Stream new English conversations
# --------------------------------------------------

print("\nStreaming WildChat...")

ds = load_dataset(
    "allenai/WildChat-1M",
    split="train",
    streaming=True
)

N_CONVERSATIONS = 500
sampled_convos = []

for row in ds:
    if row.get("language") != "English":
        continue

    conversation_hash = str(row.get("conversation_hash", ""))

    if not conversation_hash or conversation_hash in seen_hashes:
        continue

    sampled_convos.append(row)
    seen_hashes.add(conversation_hash)

    if len(sampled_convos) >= N_CONVERSATIONS:
        break

print(f"New English conversations collected: {len(sampled_convos)}")

# --------------------------------------------------
# 4. Extract assistant responses
# --------------------------------------------------

assistant_texts = []

for convo in sampled_convos:
    for turn in convo.get("conversation", []):
        if turn.get("role") == "assistant":
            content = turn.get("content", "")

            if isinstance(content, str) and len(content) > 50:
                assistant_texts.append({
                    "conversation_hash": convo.get("conversation_hash", ""),
                    "model": convo.get("model", ""),
                    "text": content,
                })

print(f"Assistant responses extracted: {len(assistant_texts)}")

# --------------------------------------------------
# 5. Split responses into candidate sentences
# --------------------------------------------------

def split_sentences(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [
        sentence.strip()
        for sentence in sentences
        if 40 <= len(sentence.strip()) <= 220
    ]

rows = []

for item in assistant_texts:
    for sentence in split_sentences(item["text"]):

        normalized = sentence.lower().strip()

        # Remove duplicates against previously collected claims
        if normalized in seen_claims:
            continue

        seen_claims.add(normalized)

        rows.append({
            "candidate_id": f"WC3-{len(rows) + 1:05d}",
            "claim_candidate": sentence,
            "source_model": item["model"],
            "conversation_hash": item["conversation_hash"],
            "label": "",
            "rule": "",
            "confidence": "",
            "notes": "",
            "split": "",
        })

new_df = pd.DataFrame(rows)

print(f"\nNew candidate sentences: {len(new_df)}")

# --------------------------------------------------
# 6. Save raw candidates
# --------------------------------------------------

DATA_DIR.mkdir(parents=True, exist_ok=True)

new_df.to_csv(OUTPUT_FILE, index=False)

print(f"Saved raw candidates to: {OUTPUT_FILE}")

# --------------------------------------------------
# 7. Extract possible C-class signals
# --------------------------------------------------

c_pattern = (
    r'\bno (research|studies|evidence|literature|prior work|consensus|standard)\b'
    r'|\bhas(?:n.t| not) been\b'
    r'|\bhave(?:n.t| not) been\b'
    r'|\bunlike\b'
    r'|\bfirst (?:to|time|of its kind)\b'
    r'|\bnovel\b'
    r'|\bgap\b'
    r'|\bnot yet\b'
    r'|\bremains unclear\b'
    r'|\bstill unknown\b'
    r'|\bhas yet to\b'
    r'|\black(?:s|ing)? (?:of |any )?(?:evidence|research|data)\b'
    r'|\bno (?:one|study|paper) has\b'
    r'|\bunprecedented\b'
    r'|\bunexplored\b'
    r'|\bunderstudied\b'
)

c_candidates = new_df[
    new_df["claim_candidate"].str.contains(
        c_pattern,
        case=False,
        regex=True,
        na=False
    )
].copy()

c_candidates.to_csv(C_OUTPUT_FILE, index=False)

print(f"Possible C-signal candidates: {len(c_candidates)}")
print(f"Saved C-signal candidates to: {C_OUTPUT_FILE}")

print("\nMining completed.")
print("No ground-truth labels have been assigned.")
