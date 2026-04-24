"""
================================================================================
SEMI-SUPERVISED PIPELINE
================================================================================
Two steps:
  1. CLEAN: Find likely mislabels in existing labeled data
  2. EXPAND: Pseudo-label unlabeled data with high-confidence predictions

Usage:
    python semi_supervised.py

Expects these files in the same folder:
    - model_output/                    (trained model)
    - after_labeling_cleaned.csv       (labeled data, 4488 texts)
    - unlabeled.csv                    (unlabeled data, 3656 texts)

Outputs:
    - mislabel_review.xlsx             (flagged disagreements for manual review)
    - expanded_dataset.csv             (labeled + pseudo-labeled, ready for training)
    - low_confidence_texts.csv         (uncertain texts for optional manual labeling)
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


class Predictor:
    def __init__(self, model_dir: str, device: str = None):
        self.model_dir = Path(model_dir)

        with open(self.model_dir / "config.json") as f:
            self.config = json.load(f)

        self.threshold = self.config["optimal_threshold"]
        self.max_length = self.config["max_length"]
        self.model_name = self.config["model_name"]

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        tok_path = self.model_dir / "tokenizer"
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(tok_path) if tok_path.exists() else self.model_name
        )

        hf_path = self.model_dir / "hf_model"
        if hf_path.exists():
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(hf_path), num_labels=2
            )
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, num_labels=2
            )
            state_dict = torch.load(
                self.model_dir / "final_model.pt",
                map_location=self.device, weights_only=True
            )
            self.model.load_state_dict(state_dict)

        self.model.to(self.device)
        self.model.eval()
        print(f"[Predictor] Loaded from {model_dir} on {self.device}")
        print(f"[Predictor] Model: {self.model_name}, threshold: {self.threshold:.4f}")

    @torch.no_grad()
    def predict_probs(self, texts: list, batch_size: int = 32) -> np.ndarray:
        all_probs = []
        for i in range(0, len(texts), batch_size):
            batch = [clean_text(t) for t in texts[i:i + batch_size]]
            enc = self.tokenizer(
                batch, max_length=self.max_length, padding="max_length",
                truncation=True, return_tensors="pt"
            )
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits.float(), dim=-1)[:, 1].cpu().numpy()
            all_probs.extend(probs)

            if (i // batch_size) % 20 == 0 and i > 0:
                print(f"    Processed {i}/{len(texts)}...")

        return np.array(all_probs)


def save_review_xlsx(suspects: pd.DataFrame, output_path: str):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
        from openpyxl.worksheet.datavalidation import DataValidation

        wb = Workbook()
        ws = wb.active
        ws.title = "Mislabel Review"

        hf = Font(bold=True, size=11, name="Arial")
        hfill = PatternFill("solid", fgColor="D9E1F2")
        yellow = PatternFill("solid", fgColor="FFF2CC")
        green = PatternFill("solid", fgColor="E2EFDA")
        thin = Border(
            left=Side(style="thin", color="B0B0B0"),
            right=Side(style="thin", color="B0B0B0"),
            top=Side(style="thin", color="B0B0B0"),
            bottom=Side(style="thin", color="B0B0B0"),
        )

        headers = ["#", "Text", "Current Label", "Model P(suicidal)",
                   "Disagreement Type", "Corrected Label", "Reviewer"]
        for ci, h in enumerate(headers, 1):
            c = ws.cell(row=1, column=ci, value=h)
            c.font = hf
            c.fill = hfill
            c.border = thin

        ws.column_dimensions["A"].width = 5
        ws.column_dimensions["B"].width = 80
        ws.column_dimensions["C"].width = 16
        ws.column_dimensions["D"].width = 18
        ws.column_dimensions["E"].width = 42
        ws.column_dimensions["F"].width = 18
        ws.column_dimensions["G"].width = 14

        for i, (_, row) in enumerate(suspects.iterrows()):
            r = i + 2
            ws.cell(row=r, column=1, value=i + 1).border = thin
            tc = ws.cell(row=r, column=2, value=normalize(str(row["text"])))
            tc.alignment = Alignment(wrap_text=True, vertical="top")
            tc.border = thin
            ws.cell(row=r, column=3, value=row["dominant_label"]).border = thin
            ws.cell(row=r, column=4, value=round(float(row["model_prob"]), 4)).border = thin
            ws.cell(row=r, column=5, value=row["disagreement_type"]).border = thin
            cc = ws.cell(row=r, column=6, value="")
            cc.fill = yellow
            cc.border = thin
            rc = ws.cell(row=r, column=7, value="")
            rc.fill = green
            rc.border = thin

        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:G{len(suspects) + 1}"

        dv = DataValidation(
            type="list", formula1='"suicidal,non-suicidal"',
            allow_blank=True, showDropDown=False
        )
        ws.add_data_validation(dv)
        dv.add(f"F2:F{len(suspects) + 1}")

        wb.save(output_path)
        print(f"  Saved: {output_path}")

    except ImportError:
        csv_path = output_path.replace(".xlsx", ".csv")
        out = suspects[["text", "dominant_label", "model_prob", "disagreement_type"]].copy()
        out["text"] = out["text"].apply(normalize)
        out["corrected_label"] = ""
        out["reviewer"] = ""
        out.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"  openpyxl not installed, saved CSV instead: {csv_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="./model_output")
    parser.add_argument("--labeled_data", type=str, default="after_labeling_cleaned.csv")
    parser.add_argument("--unlabeled_data", type=str, default="unlabeled.csv")
    parser.add_argument("--confidence", type=float, default=0.85,
                        help="Min confidence for pseudo-labels (default 0.85)")
    parser.add_argument("--disagreement", type=float, default=0.3,
                        help="Threshold for flagging mislabels (default 0.3)")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    print("=" * 60)
    print("  SEMI-SUPERVISED PIPELINE")
    print("=" * 60)

    # ── Load data ──
    labeled = pd.read_csv(args.labeled_data)
    unlabeled = pd.read_csv(args.unlabeled_data)

    # Handle unnamed index columns
    for df in [labeled, unlabeled]:
        for col in df.columns:
            if "unnamed" in col.lower():
                df.drop(columns=[col], inplace=True)

    print(f"\n  Labeled texts:   {len(labeled)}")
    print(f"  Unlabeled texts: {len(unlabeled)}")

    # ── Load model ──
    predictor = Predictor(args.model_dir)

    # ══════════════════════════════════════════════════════════════
    # STEP 1: Find mislabels in labeled data
    # ══════════════════════════════════════════════════════════════
    print(f"\n{'─' * 60}")
    print("  STEP 1: Checking labeled data for mislabels")
    print(f"{'─' * 60}")

    print("  Running predictions on labeled data...")
    probs_labeled = predictor.predict_probs(
        labeled["text"].tolist(), batch_size=args.batch_size
    )
    labeled["model_prob"] = probs_labeled
    labeled["true_label"] = (labeled["dominant_label"] == "suicidal").astype(int)

    # Labeled non-suicidal but model is very confident it's suicidal
    suspect_sui = labeled[
        (labeled["true_label"] == 0) &
        (labeled["model_prob"] >= (1 - args.disagreement))
    ].copy()
    suspect_sui["disagreement_type"] = "Labeled NON-SUICIDAL, model says SUICIDAL"

    # Labeled suicidal but model is very confident it's non-suicidal
    suspect_non = labeled[
        (labeled["true_label"] == 1) &
        (labeled["model_prob"] <= args.disagreement)
    ].copy()
    suspect_non["disagreement_type"] = "Labeled SUICIDAL, model says NON-SUICIDAL"

    suspects = pd.concat([suspect_sui, suspect_non])
    suspects = suspects.sort_values("model_prob", ascending=False)

    print(f"\n  Disagreements found: {len(suspects)}")
    print(f"    Likely should be suicidal:     {len(suspect_sui)}")
    print(f"    Likely should be non-suicidal: {len(suspect_non)}")

    if len(suspects) > 0:
        save_review_xlsx(suspects, "mislabel_review.xlsx")

    # ══════════════════════════════════════════════════════════════
    # STEP 2: Pseudo-label unlabeled data
    # ══════════════════════════════════════════════════════════════
    print(f"\n{'─' * 60}")
    print("  STEP 2: Pseudo-labeling unlabeled data")
    print(f"{'─' * 60}")

    print("  Running predictions on unlabeled data...")
    probs_unlabeled = predictor.predict_probs(
        unlabeled["text"].tolist(), batch_size=args.batch_size
    )
    unlabeled["model_prob"] = probs_unlabeled

    conf = args.confidence

    high_sui = unlabeled[unlabeled["model_prob"] >= conf].copy()
    high_non = unlabeled[unlabeled["model_prob"] <= (1 - conf)].copy()
    low_conf = unlabeled[
        (unlabeled["model_prob"] > (1 - conf)) &
        (unlabeled["model_prob"] < conf)
    ].copy()

    high_sui["dominant_label"] = "suicidal"
    high_non["dominant_label"] = "non-suicidal"

    print(f"\n  Confidence threshold: {conf}")
    print(f"  High-confidence suicidal:     {len(high_sui)}")
    print(f"  High-confidence non-suicidal: {len(high_non)}")
    print(f"  Low-confidence (skipped):     {len(low_conf)}")

    # ── Build expanded dataset ──
    pseudo = pd.concat([high_sui, high_non])
    pseudo_rows = pd.DataFrame({
        "text": pseudo["text"].values,
        "dominant_label": pseudo["dominant_label"].values,
        "length": pseudo["text"].apply(lambda x: len(str(x).split())).values,
        "source": "pseudo_label",
    })

    labeled_rows = labeled[["text", "dominant_label", "length"]].copy()
    labeled_rows["source"] = "human_label"

    expanded = pd.concat([labeled_rows, pseudo_rows], ignore_index=True)

    print(f"\n  EXPANDED DATASET: {len(expanded)} texts")
    print(f"    Human-labeled:  {len(labeled_rows)}")
    print(f"    Pseudo-labeled: {len(pseudo_rows)}")
    print(f"    Skipped (low confidence): {len(low_conf)}")
    print(f"\n  Label distribution:")
    vc = expanded["dominant_label"].value_counts()
    for label, count in vc.items():
        print(f"    {label}: {count} ({count/len(expanded)*100:.1f}%)")

    expanded.to_csv("expanded_dataset.csv", index=False)
    print(f"\n  Saved: expanded_dataset.csv")

    # Save low-confidence for optional manual labeling
    if len(low_conf) > 0:
        low_out = pd.DataFrame({
            "text": low_conf["text"].apply(normalize).values,
            "model_prob": low_conf["model_prob"].values,
            "suggested_label": low_conf["model_prob"].apply(
                lambda p: "suicidal" if p >= 0.5 else "non-suicidal"
            ).values,
            "your_label": "",
        })
        low_out.to_csv("low_confidence_texts.csv", index=False, encoding="utf-8-sig")
        print(f"  Saved: low_confidence_texts.csv ({len(low_conf)} texts)")

    # ── Summary ──
    print(f"\n{'=' * 60}")
    print("  NEXT STEPS")
    print(f"{'=' * 60}")
    if len(suspects) > 0:
        print(f"  1. [Optional] Review mislabel_review.xlsx ({len(suspects)} texts)")
    print(f"  2. Train on expanded data:")
    print(f"     python train_model.py --data_path expanded_dataset.csv \\")
    print(f"       --model_name xlm-roberta-large --batch_size 16 \\")
    print(f"       --learning_rate 5e-6 --epochs 12")
    if len(low_conf) > 0:
        print(f"  3. [Optional] Label low_confidence_texts.csv ({len(low_conf)} texts)")
        print(f"     These are the hardest texts — manual labels here help the most")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
