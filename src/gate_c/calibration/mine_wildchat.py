from datasets import load_dataset
import pandas as pd
import re
import random

random.seed(42)

print("Downloading next WildChat slice (skipping first 300 convos already mined)...")
ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
ds = ds.skip(300)  # move past the conversations we already pulled

N_CONVERSATIONS = 400
sampled_convos = []
for i, row in enumerate(ds):
    if row.get("language") != "English":
        continue
    sampled_convos.append(row)
    if len(sampled_convos) >= N_CONVERSATIONS:
        break

print(f"Pulled {len(sampled_convos)} English conversations.")

assistant_texts = []
for convo in sampled_convos:
    conversation = convo.get("conversation", [])
    for turn in conversation:
        if turn.get("role") == "assistant":
            content = turn.get("content", "")
            if content and len(content) > 50:
                assistant_texts.append({
                    "conversation_hash": convo.get("conversation_hash", ""),
                    "model": convo.get("model", ""),
                    "text": content,
                })

print(f"Extracted {len(assistant_texts)} assistant responses.\n")

def split_sentences(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if 20 < len(s.strip()) < 300]

rows = []
row_id = 1
for item in assistant_texts:
    sentences = split_sentences(item["text"])
    for sent in sentences:
        rows.append({
            "candidate_id": f"WC2-{row_id:04d}",
            "claim_candidate": sent,
            "source_model": item["model"],
            "conversation_hash": item["conversation_hash"],
            "label": "", "rule": "", "confidence": "", "notes": "", "split": "",
        })
        row_id += 1

out_df = pd.DataFrame(rows)
print(f"Total candidate sentences: {len(out_df)}")
out_df.to_csv("data/validation_sets/wildchat_candidates_raw2.csv", index=False)

df = out_df.copy()
df = df[~df["claim_candidate"].str.contains(r'https?://|^\d+\.|^\w+:\s*$', regex=True, na=False)]
df = df[df["claim_candidate"].str.len().between(40, 220)]
print(f"After junk filtering: {len(df)} rows remain")

# Widened C-class filter: more absence/novelty/gap phrasings
c_signal = df[df["claim_candidate"].str.contains(
    r'\bno (research|studies|evidence|literature|prior work|consensus|standard)\b'
    r'|\bhas(?:n.t| not) been\b|\bhave(?:n.t| not) been\b'
    r'|\bunlike\b|\bfirst (?:to|time|of its kind)\b|\bnovel\b|\bgap\b|\bnot yet\b'
    r'|\bremains unclear\b|\bstill unknown\b|\bhas yet to\b|\black(?:s|ing)? (?:of |any )?(?:evidence|research|data)\b'
    r'|\bno (?:one|study|paper) has\b|\bunprecedented\b|\bunexplored\b|\bunderstudied\b',
    case=False, regex=True, na=False)]
print(f"C-class candidates (widened signal): {len(c_signal)}")
c_signal.to_csv("data/validation_sets/wildchat_c_candidates2.csv", index=False)
print("Saved to wildchat_c_candidates2.csv")