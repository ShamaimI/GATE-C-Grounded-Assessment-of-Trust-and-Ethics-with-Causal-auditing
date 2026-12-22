import pandas as pd
import re

TARGET_HELDOUT_FRACTION = 0.15  # aim for ~15% of each class in heldout

df = pd.read_csv("data/validation_sets/claim_strength_v1.csv")

def primary_label(lbl):
    lbl = str(lbl).strip()
    m = re.match(r"^([ABCDN])", lbl)
    return m.group(1) if m else None

df["primary"] = df["label"].apply(primary_label)
work = df[df["primary"].notna()].copy()

print("=== Current P/H balance per class ===")
for cls in sorted(work["primary"].unique()):
    sub = work[work["primary"] == cls]
    p_count = (sub["split"] == "P").sum()
    h_count = (sub["split"] == "H").sum()
    total = p_count + h_count
    h_frac = h_count / total if total else 0
    print(f"{cls}: P={p_count} H={h_count} total={total} heldout_frac={h_frac:.2f}")

print("\n=== Rows to flip P -> H to reach target ===")
flip_ids = []
for cls in sorted(work["primary"].unique()):
    sub = work[(work["primary"] == cls) & (work["split"] == "P")]
    cls_total = len(work[work["primary"] == cls])
    current_h = len(work[(work["primary"] == cls) & (work["split"] == "H")])
    target_h = round(cls_total * TARGET_HELDOUT_FRACTION)
    need = max(0, target_h - current_h)
    if need > 0:
        # pick evenly spaced rows from the P pool for that class, for source diversity
        chosen = sub.iloc[:: max(1, len(sub) // need)].head(need)
        flip_ids.extend(chosen["ID"].tolist())
        print(f"{cls}: flipping {len(chosen)} rows -> {chosen['ID'].tolist()}")

if flip_ids:
    df.loc[df["ID"].isin(flip_ids), "split"] = "H"
    df.drop(columns=["primary"], errors="ignore").to_csv(
        "data/validation_sets/claim_strength_v1.csv", index=False
    )
    print(f"\nFlipped {len(flip_ids)} rows total. Saved.")
else:
    print("\nAll classes already balanced - nothing to flip.")