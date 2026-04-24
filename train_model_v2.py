"""
================================================================================
SUICIDAL TEXT CLASSIFIER — v2 (simplified, stronger)
================================================================================
Model:    XLM-RoBERTa-base with standard classification head
Strategy: Fine-tune with recall-biased threshold tuning
Author:   xxlazybones
================================================================================

Changes from v1:
  - Uses standard HuggingFace classification head (no custom head)
  - Simpler, more robust training loop
  - Fixed JSON serialization for float16
  - Better metric tracking

USAGE:
    python train_model.py
    python train_model.py --epochs 5 --batch_size 32
    python train_model.py --model_name xlm-roberta-large --batch_size 16
"""

import os
import re
import json
import argparse
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import string 

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    precision_score,
    recall_score,
    average_precision_score,
)

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────
# JSON SERIALIZATION HELPER
# ─────────────────────────────────────────────────────────────────────

def make_serializable(obj):
    """Convert numpy types to native Python for JSON serialization."""
    if isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_serializable(i) for i in obj]
    return obj


# ─────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "model_name": "xlm-roberta-large",
    "max_length": 256,
    "batch_size": 32,
    "learning_rate": 5e-6,
    "weight_decay": 0.01,
    "epochs": 12,
    "warmup_ratio": 0.1,
    "n_folds": 5,
    "seed": 42,
    "fp16": True,
    "gradient_accumulation_steps": 1,
    "label_smoothing": 0.05,
    "pos_weight_boost": 1.05,           # Extra weight for suicidal class
    "target_recall": 0.0,             # Threshold optimization target
    "output_dir": "./model_output_without_punctuation_and_max_length_1024",
    "data_path": "final_dataset.csv",
}


# ─────────────────────────────────────────────────────────────────────
# TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.strip()


# ─────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────

class SuicidalTextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = clean_text(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────
# FOCAL LOSS
# ─────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss — focuses training on hard-to-classify examples.
    gamma=2.0 is standard; alpha weights the positive class higher.
    """

    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce_loss = nn.functional.cross_entropy(
            logits, targets, weight=self.alpha,
            reduction="none", label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


# ─────────────────────────────────────────────────────────────────────
# THRESHOLD OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────

def find_optimal_threshold(y_true, y_probs, target_recall=0.90):
    """
    Find threshold that maximizes F1 while keeping recall >= target_recall.
    Falls back to best overall F1 if no threshold meets the constraint.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)

    best_f1 = 0
    best_threshold = 0.5
    best_constrained_f1 = 0
    best_constrained_threshold = 0.5

    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        if p + r == 0:
            continue
        f1 = 2 * p * r / (p + r)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

        if r >= target_recall and f1 > best_constrained_f1:
            best_constrained_f1 = f1
            best_constrained_threshold = t

    if best_constrained_f1 > 0:
        return float(best_constrained_threshold), float(best_constrained_f1)
    return float(best_threshold), float(best_f1)


# ─────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────

def train_one_epoch(model, dataloader, optimizer, scheduler, loss_fn, device, config):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []

    optimizer.zero_grad()

    for step, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.autocast(device_type="cuda", enabled=config["fp16"] and device.type == "cuda"):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = loss_fn(logits, labels)
            loss = loss / config["gradient_accumulation_steps"]

        loss.backward()

        if (step + 1) % config["gradient_accumulation_steps"] == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * config["gradient_accumulation_steps"]
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    train_f1 = f1_score(all_labels, all_preds, average="binary")
    return avg_loss, train_f1


@torch.no_grad()
def evaluate(model, dataloader, loss_fn, device, config):
    model.eval()
    total_loss = 0
    all_preds, all_labels, all_probs = [], [], []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.autocast(device_type="cuda", enabled=config["fp16"] and device.type == "cuda"):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = loss_fn(logits, labels)

        total_loss += loss.item()

        # Cast to float32 BEFORE softmax to avoid float16 precision issues
        probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        preds = torch.argmax(logits, dim=-1).cpu().numpy()

        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    return avg_loss, np.array(all_labels), np.array(all_preds), np.array(all_probs)


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────

def main(config):
    print("=" * 70)
    print("  SUICIDAL TEXT CLASSIFIER v2")
    print("=" * 70)
    print(f"  Model:       {config['model_name']}")
    print(f"  Epochs:      {config['epochs']}")
    print(f"  Batch Size:  {config['batch_size']}")
    print(f"  LR:          {config['learning_rate']}")
    print(f"  Max Length:  {config['max_length']}")
    print(f"  K-Folds:     {config['n_folds']}")
    print(f"  FP16:        {config['fp16']}")
    print("=" * 70)

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Device: {device}")
    if device.type == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[INFO] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load Data ────────────────────────────────────────────────────
    print("\n[1/6] Loading data...")
    df = pd.read_csv(config["data_path"])
    df["text"] = df["text"].apply(clean_text)
    df["label"] = (df["dominant_label"] == "suicidal").astype(int)

    texts = df["text"].values
    labels = df["label"].values
    print(f"  Total: {len(df)}")
    print(f"  Suicidal (1):     {labels.sum()} ({labels.mean()*100:.1f}%)")
    print(f"  Non-suicidal (0): {(1-labels).sum()} ({(1-labels.mean())*100:.1f}%)")

    # ── Tokenizer ────────────────────────────────────────────────────
    print(f"\n[2/6] Loading tokenizer: {config['model_name']}...")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

    # ── Class weights ────────────────────────────────────────────────
    n_neg = (labels == 0).sum()
    n_pos = (labels == 1).sum()
    pos_weight = n_neg / n_pos * config["pos_weight_boost"]
    class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float32).to(device)
    print(f"  Class weights: [0={1.0:.2f}, 1={pos_weight:.2f}]")

    # ── Cross Validation ─────────────────────────────────────────────
    print(f"\n[3/6] Starting {config['n_folds']}-Fold Cross Validation...")
    skf = StratifiedKFold(n_splits=config["n_folds"], shuffle=True, random_state=config["seed"])

    fold_results = []
    all_oof_labels, all_oof_probs = [], []
    best_fold_f1 = 0
    best_fold_idx = -1

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        print(f"\n{'─' * 60}")
        print(f"  FOLD {fold_idx + 1}/{config['n_folds']}")
        print(f"{'─' * 60}")

        train_texts, val_texts = texts[train_idx], texts[val_idx]
        train_labels, val_labels = labels[train_idx], labels[val_idx]

        print(f"  Train: {len(train_texts)} (pos {train_labels.mean()*100:.1f}%) | "
              f"Val: {len(val_texts)} (pos {val_labels.mean()*100:.1f}%)")

        # Datasets & loaders
        train_dataset = SuicidalTextDataset(train_texts, train_labels, tokenizer, config["max_length"])
        val_dataset = SuicidalTextDataset(val_texts, val_labels, tokenizer, config["max_length"])

        sample_weights = np.where(train_labels == 1, n_neg / n_pos, 1.0)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_labels),
            replacement=True,
        )

        train_loader = DataLoader(
            train_dataset, batch_size=config["batch_size"],
            sampler=sampler, num_workers=0, pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=config["batch_size"] * 2,
            shuffle=False, num_workers=0, pin_memory=True,
        )

        # ── Model ────────────────────────────────────────────────────
        # Standard HuggingFace classification head — no custom layers.
        # The default RobertaClassificationHead:
        #   pooled_output → dropout → dense(768→768) → tanh → dropout → out_proj(768→2)
        # This is well-tested and known to work.
        model = AutoModelForSequenceClassification.from_pretrained(
            config["model_name"],
            num_labels=2,
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1,
        ).to(device)

        # Loss
        loss_fn = FocalLoss(
            alpha=class_weights,
            gamma=2.0,
            label_smoothing=config["label_smoothing"],
        )

        # Optimizer — differential LR: backbone slow, head fast
        backbone_params, head_params = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "classifier" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": config["learning_rate"]},
            {"params": head_params, "lr": config["learning_rate"] * 5},
        ], weight_decay=config["weight_decay"])

        total_steps = len(train_loader) * config["epochs"]
        warmup_steps = int(total_steps * config["warmup_ratio"])
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        # ── Training loop ────────────────────────────────────────────
        best_val_f1 = 0
        patience = 2
        patience_counter = 0

        for epoch in range(config["epochs"]):
            train_loss, train_f1 = train_one_epoch(
                model, train_loader, optimizer, scheduler, loss_fn, device, config
            )
            val_loss, val_labels_ep, val_preds_ep, val_probs_ep = evaluate(
                model, val_loader, loss_fn, device, config
            )

            val_f1 = f1_score(val_labels_ep, val_preds_ep, average="binary")
            val_recall = recall_score(val_labels_ep, val_preds_ep)
            val_precision = precision_score(val_labels_ep, val_preds_ep, zero_division=0)

            print(f"  Epoch {epoch+1}/{config['epochs']} | "
                  f"TrLoss={train_loss:.4f} TrF1={train_f1:.4f} | "
                  f"VaLoss={val_loss:.4f} VaF1={val_f1:.4f} "
                  f"VaR={val_recall:.4f} VaP={val_precision:.4f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                torch.save(model.state_dict(), output_dir / f"fold_{fold_idx}_best.pt")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        # ── Best model eval + threshold tuning ───────────────────────
        model.load_state_dict(torch.load(output_dir / f"fold_{fold_idx}_best.pt", weights_only=True))
        _, val_labels_f, _, val_probs_f = evaluate(model, val_loader, loss_fn, device, config)

        opt_threshold, _ = find_optimal_threshold(
            val_labels_f, val_probs_f, target_recall=config["target_recall"]
        )
        opt_preds = (val_probs_f >= opt_threshold).astype(int)
        opt_recall = recall_score(val_labels_f, opt_preds)
        opt_precision = precision_score(val_labels_f, opt_preds, zero_division=0)
        opt_f1 = f1_score(val_labels_f, opt_preds, average="binary")
        roc_auc = roc_auc_score(val_labels_f, val_probs_f)
        ap = average_precision_score(val_labels_f, val_probs_f)

        cm = confusion_matrix(val_labels_f, opt_preds)
        print(f"\n  Fold {fold_idx+1} (threshold={opt_threshold:.3f}):")
        print(f"    AUC={roc_auc:.4f}  AP={ap:.4f}  F1={opt_f1:.4f}  R={opt_recall:.4f}  P={opt_precision:.4f}")
        print(f"    TN={cm[0][0]}  FP={cm[0][1]}  |  FN={cm[1][0]}  TP={cm[1][1]}")

        fold_results.append({
            "fold": fold_idx + 1,
            "roc_auc": float(roc_auc),
            "avg_precision": float(ap),
            "f1": float(opt_f1),
            "recall": float(opt_recall),
            "precision": float(opt_precision),
            "threshold": float(opt_threshold),
            "tn": int(cm[0][0]), "fp": int(cm[0][1]),
            "fn": int(cm[1][0]), "tp": int(cm[1][1]),
        })

        all_oof_labels.extend(val_labels_f.tolist())
        all_oof_probs.extend(val_probs_f.tolist())

        if opt_f1 > best_fold_f1:
            best_fold_f1 = opt_f1
            best_fold_idx = fold_idx

        # Free GPU memory between folds
        del model
        torch.cuda.empty_cache()

    # ── CV Summary ───────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  CROSS-VALIDATION SUMMARY")
    print(f"{'=' * 70}")

    results_df = pd.DataFrame(fold_results)
    for metric in ["roc_auc", "avg_precision", "f1", "recall", "precision"]:
        vals = results_df[metric]
        print(f"  {metric:>15}: {vals.mean():.4f} ± {vals.std():.4f}")

    all_oof_labels = np.array(all_oof_labels)
    all_oof_probs = np.array(all_oof_probs)

    global_threshold, global_f1 = find_optimal_threshold(
        all_oof_labels, all_oof_probs, target_recall=config["target_recall"]
    )

    print(f"\n  Global Optimal Threshold: {global_threshold:.4f}")
    print(f"  Global F1 at threshold:   {global_f1:.4f}")

    global_preds = (all_oof_probs >= global_threshold).astype(int)
    print(f"\n  OOF Classification Report (threshold={global_threshold:.4f}):")
    print(classification_report(
        all_oof_labels, global_preds,
        target_names=["non-suicidal", "suicidal"],
    ))

    # Also show default threshold (0.5) for comparison
    default_preds = (all_oof_probs >= 0.5).astype(int)
    default_f1 = f1_score(all_oof_labels, default_preds, average="binary")
    default_recall = recall_score(all_oof_labels, default_preds)
    default_precision = precision_score(all_oof_labels, default_preds, zero_division=0)
    print(f"  For comparison at default threshold=0.50:")
    print(f"    F1={default_f1:.4f}  R={default_recall:.4f}  P={default_precision:.4f}")

    # ── Train Final Model ────────────────────────────────────────────
    print(f"\n[4/6] Training final model on ALL data...")

    final_dataset = SuicidalTextDataset(texts, labels, tokenizer, config["max_length"])
    sample_weights_full = np.where(labels == 1, n_neg / n_pos, 1.0)
    sampler_full = WeightedRandomSampler(
        weights=sample_weights_full,
        num_samples=len(labels),
        replacement=True,
    )
    final_loader = DataLoader(
        final_dataset, batch_size=config["batch_size"],
        sampler=sampler_full, num_workers=0, pin_memory=True,
    )

    final_model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"],
        num_labels=2,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
    ).to(device)

    loss_fn = FocalLoss(
        alpha=class_weights, gamma=2.0,
        label_smoothing=config["label_smoothing"],
    )

    backbone_params, head_params = [], []
    for name, param in final_model.named_parameters():
        if not param.requires_grad:
            continue
        if "classifier" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": config["learning_rate"]},
        {"params": head_params, "lr": config["learning_rate"] * 5},
    ], weight_decay=config["weight_decay"])

    total_steps = len(final_loader) * config["epochs"]
    warmup_steps = int(total_steps * config["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    for epoch in range(config["epochs"]):
        train_loss, train_f1 = train_one_epoch(
            final_model, final_loader, optimizer, scheduler, loss_fn, device, config
        )
        print(f"  Epoch {epoch+1}/{config['epochs']} | Loss: {train_loss:.4f} | F1: {train_f1:.4f}")

    # ── Save ─────────────────────────────────────────────────────────
    print(f"\n[5/6] Saving model and artifacts...")

    torch.save(final_model.state_dict(), output_dir / "final_model.pt")
    tokenizer.save_pretrained(output_dir / "tokenizer")

    # Also save the full model with HuggingFace's save method (easier loading)
    final_model.save_pretrained(output_dir / "hf_model")

    save_config = {
        **config,
        "optimal_threshold": global_threshold,
        "cv_metrics": {
            "roc_auc_mean": float(results_df["roc_auc"].mean()),
            "roc_auc_std": float(results_df["roc_auc"].std()),
            "f1_mean": float(results_df["f1"].mean()),
            "f1_std": float(results_df["f1"].std()),
            "recall_mean": float(results_df["recall"].mean()),
            "recall_std": float(results_df["recall"].std()),
            "precision_mean": float(results_df["precision"].mean()),
            "precision_std": float(results_df["precision"].std()),
        },
        "default_threshold_metrics": {
            "f1": float(default_f1),
            "recall": float(default_recall),
            "precision": float(default_precision),
        },
        "fold_results": fold_results,
        "trained_at": datetime.now().isoformat(),
    }

    with open(output_dir / "config.json", "w") as f:
        json.dump(make_serializable(save_config), f, indent=2, ensure_ascii=False)

    results_df.to_csv(output_dir / "cv_results.csv", index=False)

    # Clean up fold checkpoints
    for fi in range(config["n_folds"]):
        fp = output_dir / f"fold_{fi}_best.pt"
        if fp.exists():
            fp.unlink()

    print(f"  Saved to: {output_dir}/")
    print(f"    - final_model.pt          (state dict)")
    print(f"    - hf_model/               (HuggingFace format — easiest to load)")
    print(f"    - tokenizer/")
    print(f"    - config.json")
    print(f"    - cv_results.csv")

    # ── Final Summary ────────────────────────────────────────────────
    print(f"\n[6/6] DONE!")
    print(f"{'=' * 70}")
    print(f"  FINAL RESULTS")
    print(f"{'=' * 70}")
    print(f"  Model:             {config['model_name']}")
    print(f"  Optimal Threshold: {global_threshold:.4f}")
    print(f"  CV ROC-AUC:        {results_df['roc_auc'].mean():.4f} ± {results_df['roc_auc'].std():.4f}")
    print(f"  CV F1:             {results_df['f1'].mean():.4f} ± {results_df['f1'].std():.4f}")
    print(f"  CV Recall:         {results_df['recall'].mean():.4f} ± {results_df['recall'].std():.4f}")
    print(f"  CV Precision:      {results_df['precision'].mean():.4f} ± {results_df['precision'].std():.4f}")
    print(f"{'=' * 70}")

    return save_config


# ─────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Suicidal Ideation Classifier")
    parser.add_argument("--model_name", type=str, default=DEFAULT_CONFIG["model_name"])
    parser.add_argument("--data_path", type=str, default=DEFAULT_CONFIG["data_path"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--batch_size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--learning_rate", type=float, default=DEFAULT_CONFIG["learning_rate"])
    parser.add_argument("--max_length", type=int, default=DEFAULT_CONFIG["max_length"])
    parser.add_argument("--n_folds", type=int, default=DEFAULT_CONFIG["n_folds"])
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CONFIG["output_dir"])
    parser.add_argument("--no_fp16", action="store_true")

    args = parser.parse_args()

    config = DEFAULT_CONFIG.copy()
    config.update({
        "model_name": args.model_name,
        "data_path": args.data_path,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "n_folds": args.n_folds,
        "output_dir": args.output_dir,
        "fp16": not args.no_fp16,
    })

    main(config)
