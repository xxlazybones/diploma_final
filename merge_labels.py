"""
MERGE CORRECTED LABELS (v2 — whitespace-safe matching)
======================================================
Usage:
    python merge_labels.py

Reads label_review.csv (or .xlsx), matches texts to the original dataset
using normalized whitespace, and produces after_labeling_cleaned.csv.

Install openpyxl first if using .xlsx:  pip install openpyxl
"""

import pandas as pd
import re
import sys
from pathlib import Path


def normalize(text):
    """Collapse all whitespace to single spaces for reliable matching."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


# ── Load original ──
original = pd.read_csv("after_labeling.csv")

# ── Load review file ──
review_path = None
for name in ["label_review.csv", "label_review.xlsx",
             "label_review - Label Review.csv",
             "label_review_-_Label_Review.csv"]:
    if Path(name).exists():
        review_path = name
        break

if review_path is None:
    print("ERROR: Could not find review file.")
    print("Place label_review.csv or label_review.xlsx in this folder.")
    sys.exit(1)

if review_path.endswith(".xlsx"):
    review = pd.read_excel(review_path)
else:
    review = pd.read_csv(review_path)

print(f"Original dataset:  {len(original)} rows")
print(f"Review file:       {review_path} ({len(review)} rows)")

# ── Normalize column names ──
col_map = {}
for col in review.columns:
    cl = col.strip().lower()
    if "corrected" in cl and "label" in cl:
        col_map[col] = "corrected_label"
    elif cl == "text":
        col_map[col] = "text"
    elif "current" in cl and "label" in cl:
        col_map[col] = "current_label"
review = review.rename(columns=col_map)

if "corrected_label" not in review.columns:
    print("ERROR: Could not find 'Corrected Label' column.")
    print(f"Columns found: {list(review.columns)}")
    sys.exit(1)

# ── Filter valid corrections ──
review["corrected_label"] = review["corrected_label"].astype(str).str.strip().str.lower()
valid = review[review["corrected_label"].isin(["suicidal", "non-suicidal"])].copy()
print(f"Valid corrections: {len(valid)}")

if len(valid) == 0:
    print("\nNo valid corrections found! Fill in the 'Corrected Label' column.")
    sys.exit(1)

# ── Build normalized correction map ──
# Key = normalized review text → Value = corrected label
correction_map = {}
for _, row in valid.iterrows():
    norm_key = normalize(str(row["text"]))
    correction_map[norm_key] = row["corrected_label"]

# ── Apply corrections using normalized matching ──
cleaned = original.copy()
matched = 0
changed = 0

for idx, row in cleaned.iterrows():
    norm_text = normalize(str(row["text"]))
    if norm_text in correction_map:
        matched += 1
        new_label = correction_map[norm_text]
        if row["dominant_label"] != new_label:
            changed += 1
        cleaned.at[idx, "dominant_label"] = new_label

print(f"\nTexts matched:  {matched} / {len(valid)}")
print(f"Labels changed: {changed}")

if matched < len(valid):
    print(f"WARNING: {len(valid) - matched} review texts could not be matched!")

# ── Report ──
print(f"\nBEFORE:")
print(f"  suicidal:     {(original['dominant_label']=='suicidal').sum()}")
print(f"  non-suicidal: {(original['dominant_label']=='non-suicidal').sum()}")
print(f"\nAFTER:")
print(f"  suicidal:     {(cleaned['dominant_label']=='suicidal').sum()}")
print(f"  non-suicidal: {(cleaned['dominant_label']=='non-suicidal').sum()}")

# ── Save ──
output_path = "after_labeling_cleaned.csv"
cleaned.to_csv(output_path, index=False)
print(f"\nSaved: {output_path}")
print(f"Now run: python train_model.py --data_path {output_path}")