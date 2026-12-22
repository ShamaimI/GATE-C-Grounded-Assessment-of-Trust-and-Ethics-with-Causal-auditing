from pathlib import Path
import pandas as pd
import re

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "validation_sets"

df = pd.read_csv(DATA / "weak_supervision_label_matrix_v1_frozen.csv")

b = df[df["B_quantitative"] == "B"].copy()

def risk_category(text):
    text = str(text).lower()

    if re.search(r"\b(champion|legendary|ability power|ability haste|mythic|passive)\b", text):
        return "GAME_OR_FICTION"

    if re.search(r"\b(noon|am|pm|minutes available|schedule|appointment)\b", text):
        return "TIME_OR_SCHEDULE"

    if re.search(r"\b(assume|suppose|hypothetical|imagine|would be|could be)\b", text):
        return "HYPOTHETICAL"

    if re.search(r"\b(create|calculate|find|write|generate|install|configure|use)\b", text):
        return "INSTRUCTION_OR_TASK"

    if re.search(r"\b(study|survey|research|participants|experiment|results|reported|measured)\b", text):
        return "EMPIRICAL_CONTEXT"

    if re.search(r"\b(is|are|was|were|has|have|had|reached|recorded|accounted for)\b", text):
        return "FACTUAL_CUE"

    return "OTHER"

b["risk_category"] = b["claim_candidate"].apply(risk_category)
b["review_label"] = ""
b["review_reason"] = ""

output = DATA / "B_quantitative_v1_review.csv"
b.to_csv(output, index=False)

print("\n========== B QUANTITATIVE V1 REVIEW ==========")
print("Total triggers:", len(b))

print("\nRisk-category counts:")
print(b["risk_category"].value_counts().to_string())

print("\nAll triggered candidates:")
for _, row in b.iterrows():
    print("\n" + "-" * 75)
    print("ID:", row["candidate_id"])
    print("CATEGORY:", row["risk_category"])
    print("CLAIM:", str(row["claim_candidate"]).replace("\n", " ")[:600])

print("\nSaved review template:", output)
print("No labels were changed.")
