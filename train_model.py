"""
================================================================================
SUICIDAL TEXT CLASSIFIER
================================================================================
Model:    XLM-RoBERTa-base (multilingual, handles RU/KZ/UK natively)
Strategy: Fine-tune with recall-biased optimization + threshold tuning
Author:   xxlazybones
================================================================================
 
REQUIREMENTS:
    pip install torch transformers datasets scikit-learn pandas numpy accelerate
 
USAGE:
    python train_model.py                           # Train with defaults
    python train_model.py --epochs 5 --batch_size 8 # Custom params
    python train_model.py --model_name cointegrated/rubert-tiny2  # Alt model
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

import torch
import torch.nn as nn 
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from transformers import (
  AutoTokenizer, AutoModelForSequenceClassification,
  get_linear_schedule_with_warmup, AutoConfig,
)

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
  classification_report, confusion_matrix,
  f1_score, precision_recall_curve, roc_auc_score, 
  precision_score, recall_score, 
  average_precision_score,
)

warnings.filterwarnings("ignore")




DEFAULT_CONFIG = {
  "model_name":"xlm-roberta-base",
  "max_length":256,
  "batch_size":32,   # If VRAM more than 8+, raise batch to 16-32
  "learning_rate":3e-5,# 2e-5 for laptopand 3e-5 for Lab Computer
  "weight_decay":0.01,
  "epochs":4,
  "warmup_ratio":0.1,
  "n_folds":5,
  "seed":42,
  "fp16":True,                        # Mixed precision (faster GPU)
  "gradient_accumulation_steps":1,
  "gradient_checkpointing": False, # Saves VRAM but slower (good for large models on small GPUs)
  "label_smoothing":0.05,
  "dropout":0.1,
  "freeze_embeddings":False,          # True if overfitting
  "output_dir":"./model_output",
  "data_path":"after_labeling.csv",
  
}

def clean_text(text: str) ->str:
  """
  Cleaning the links and extra white spaces
  
  
  """
  
  if not isinstance(text, str):
    return ""
  
  text = re.sub(r"http\S+|www\.\S+", " ", text)
  
  text = re.sub(r"[ \t]+", " ", text)
  text = re.sub(r"\n{3,}", "\n\n", text)
  
  text = text.strip()
  
  return text 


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
      max_length = self.max_length,
      padding = "max_length",
      truncation = True,
      return_tensors="pt",
    )
    
    return {
      "input_ids": encoding["input_ids"].squeeze(0),
      "attention_mask": encoding["attention_mask"].squeeze(0),
      "labels": torch.tensor(label, dtype=torch.long),
    }

class CustomClassificationHead(nn.Module):
  """
  Custom classification head for XLM-RoBERTa.
  Takes the [CLS]/first-token hidden state and classifies.

  Note: We define this as an explicit Module class (instead of nn.Sequential)
  because older PyTorch versions don't expose nn.GELU as a Module subclass.
  """
 
  def __init__(self, hidden_size, num_labels, dropout=0.1):
    super().__init__()
    self.dropout1 = nn.Dropout(dropout)
    self.dense = nn.Linear(hidden_size, hidden_size // 2)
    self.dropout2 = nn.Dropout(dropout / 2)
    self.out_proj = nn.Linear(hidden_size // 2, num_labels)
 
  def forward(self, features, **kwargs):
    # XLM-R's classifier receives full sequence output and uses [CLS] token (index 0)
    if features.dim() == 3:
       x = features[:, 0, :]  # take [CLS] token
    else:
      x = features
    x = self.dropout1(x)
    x = self.dense(x)
    x = torch.nn.functional.gelu(x)   # functional GELU — works on all PyTorch versions
    x = self.dropout2(x)
    x = self.out_proj(x)
    
    return x
  

class SuicidalClassifier(nn.Module):
  """
    Transformer backbone + custom classification head with extra dropout
    for regularization on small datasets.
    """
    
  def __init__(self, model_name, num_labels=2, dropout=0.1):
    super().__init__()
    self.config = AutoConfig.from_pretrained(model_name, num_labels=num_labels)
    self.backbone = AutoModelForSequenceClassification.from_pretrained(
      model_name, config = self.config 
    )
    
    if hasattr(self.backbone, "classifier"):
      # For XLM-R / BERT style
      hidden_size = self.config.hidden_size
      self.backbone.classifier = CustomClassificationHead(
        hidden_size=hidden_size,
        num_labels=num_labels,
        dropout=dropout,
      )
    
    self.num_labels = num_labels
  
  def enable_gradient_checkpointing(self):
    """Trades ~20% training speed for significant VRAM savings."""
    if hasattr(self.backbone, "gradient_checkpointing_enable"):
      self.backbone.gradient_checkpointing_enable()
    elif hasattr(self.backbone, "base_model") and hasattr(self.backbone.base_model, "gradient_checkpointing_enable"):
      self.backbone.base_model.gradient_checkpointing_enable()
    
  def forward(self, input_ids, attention_mask, labels=None):
    outputs = self.backbone(
      input_ids=input_ids,
      attention_mask=attention_mask,
      labels= labels,
      
    )
    
    return outputs
  


class FocalLoss(nn.Module):
  def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
    super().__init__()
    self.alpha = alpha
    self.gamma = gamma 
    self.label_smoothing = label_smoothing
  
  def forward(self, logits, targets):
    ce_loss = nn.functional.cross_entropy(
      logits, targets, weight=self.alpha, 
      reduction= "none", label_smoothing=self.label_smoothing,
    )
    
    pt = torch.exp(-ce_loss)
    focal_loss = ((1-pt) ** self.gamma) * ce_loss 
    return focal_loss.mean()
  
def find_optimal_threshold(y_true, y_probs, target_recall=0.90):
  precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
  
  best_f1 = 0
  best_threshold = 0.5
  best_constrained_f1 = 0
  best_constrained_threshold = 0.5
  
  for i, (p, r, t) in enumerate(zip(precisions[:-1], recalls[:-1], thresholds)):
    if p+r == 0:
      continue 
    
    f1 = 2*p*r / (p+r)
    
    if f1 > best_f1:
      best_f1 = f1 
      best_threshold = t 
    
    if r >= target_recall and f1 > best_constrained_f1:
      best_constrained_f1 = f1 
      best_constrained_threshold = t
    
  if best_constrained_f1 > 0:
    return best_constrained_threshold, best_constrained_f1
  else:
    return best_threshold, best_f1 
    
    


def train_one_epoch(model, dataloader, optimizer, scheduler, loss_fn, device, config):
  model.train()
  total_loss = 0
  all_preds = []
  all_labels = []
  
  optimizer.zero_grad()
  
  for step, batch in enumerate(dataloader):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch['attention_mask'].to(device)
    labels = batch["labels"].to(device)
    
    with torch.autocast(device_type="cuda", enabled=config["fp16"]):
      outputs = model(input_ids, attention_mask)
      logits = outputs.logits 
      loss = loss_fn(logits, labels)
      loss = loss / config["gradient_accumulation_steps"]
    
    loss.backward()
    
    if (step+1) % config["gradient_accumulation_steps"] == 0:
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
  all_preds = []
  all_labels = []
  all_probs = []
  
  for batch in dataloader:
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    
    with torch.autocast(device_type="cuda", enabled=config["fp16"]):
      outputs =model(input_ids, attention_mask)
      logits = outputs.logits
      loss = loss_fn(logits, labels)
      
    total_loss += loss.item()
    probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    preds = torch.argmax(logits, dim=-1).cpu().numpy()
    
    all_probs.extend(probs)
    all_preds.extend(preds)
    all_labels.extend(labels.cpu().numpy())
    
  avg_loss = total_loss / len(dataloader)
  
  return avg_loss, np.array(all_labels), np.array(all_preds), np.array(all_probs)



# ─────────────────────────────────────────────────────────────────────
# MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────────────

def main(config):
  print("=" * 70)
  print("SUICIDAL TEXT CLASSIFIER")
  print("=" * 70)
  print(f"  MODEL:          {config['model_name']}")
  print(f"  EPOCHS:         {config['epochs']}")
  print(f"  BATCH SIZE:     {config['batch_size']}")
  print(f"  LEARNING RATE:  {config['learning_rate']}")
  print(f"  K-FOLDS:        {config['n_folds']}")
  print(f"  FP16:           {config['fp16']}")
  print("=" * 70)
  
  # Setup
  
  torch.manual_seed(config["seed"])
  np.random.seed(config["seed"])
  
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"\n[INFO] Device: {device}")
  
  if device.type == "cuda":
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
  output_dir = Path(config["output_dir"])
  output_dir.mkdir(parents=True, exist_ok=True)
  
  # Load Data
  
  print("\n[1/6] Loading data...")
  df = pd.read_csv(config["data_path"])
  df['text'] = df['text'].apply(clean_text)
  df['label'] = (df["dominant_label"] == "suicidal").astype(int)
  
  texts = df['text'].values 
  labels = df['label'].values 
  print(f"  Total samples: {len(df)}")
  print(f"  Suicidal (1):  {labels.sum()} ({labels.mean()*100:.1f}%)")
  print(f"  Non-suicidal:  {(1-labels).sum()} ({(1-labels.mean())*100:.1f}%)")
  
  # Tokenizer 
  
  print(f"\n[2/6] Loading tokenizer: {config['model_name']}.....")
  tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
  
  # Class weights for Focal loss
  
  n_neg = (labels == 0).sum()
  n_pos = (labels == 1).sum()
  
  pos_weight = n_neg / n_pos * 1.2
  class_weights = torch.tensor([1.0, pos_weight], dtype= torch.float32).to(device)
  print(f"  Class weights: [non-suicidal=1.0, suicidal={pos_weight:.2f}]")
  
  # K-Fold Cross Validation
  print(f"\n[3/6] Starting {config['n_folds']}-Fold Cross Validation...")
  skf = StratifiedKFold(n_splits= config["n_folds"], shuffle=True, random_state=config["seed"])
  
  fold_results = []
  all_oof_labels = []
  all_oof_probs = []
  best_fold_f1 = 0
  best_fold_idx = -1
  
  for fold_idx, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
    print(f"\n{'─' * 50}")
    print(f"  FOLD {fold_idx + 1}/{config['n_folds']}")
    print(f"{'─' * 50}")
    
    train_texts, val_texts = texts[train_idx], texts[val_idx]
    train_labels, val_labels = labels[train_idx], labels[val_idx] 
    
    print(f"  Train: {len(train_texts)} | Val: {len(val_texts)}")
    print(f"  Train pos rate: {train_labels.mean()*100:.1f}% | Val pos rate: {val_labels.mean()*100:.1f}%")
    
    train_dataset = SuicidalTextDataset(train_texts, train_labels, tokenizer, config["max_length"])
    val_dataset = SuicidalTextDataset(val_texts, val_labels, tokenizer, config["max_length"])
    
    sample_weights = np.where(train_labels == 1, n_neg / n_pos, 1.0)
    sampler = WeightedRandomSampler(
      weights = sample_weights,
      num_samples=len(train_labels),
      replacement=True
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], sampler=sampler,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"]*2,
                             shuffle= False, num_workers=2, pin_memory=True)
    
    
    model = SuicidalClassifier(
      model_name = config["model_name"],
      num_labels = 2,
      dropout= config["dropout"],
    ).to(device)
    
    if config.get("gradient_checkpointing", False):
      model.enable_gradient_checkpointing()
    
    if config["freeze_embeddings"]:
      for param in model.backbone.base_model.embeddings.parameters():
        param.requires_grad = False
      print("  [INFO]  Embedding layer frozen")
    
    loss_fn = FocalLoss(
      alpha= class_weights,
      gamma= 2.0,
      label_smoothing = config["label_smoothing"],
    )
    
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
      if not param.requires_grad:
        continue 
      if "classifier" in name:
        head_params.append(param)
      else:
        backbone_params.append(param)
        
    optimizer = torch.optim.AdamW([
      {"params": backbone_params, "lr":config["learning_rate"]},
      {"params": head_params, "lr": config["learning_rate"]*5},
    ], weight_decay=config["weight_decay"])
    
    total_steps = len(train_loader) * config["epochs"]
    warmup_steps = int(total_steps * config["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    
    best_val_f1 = 0
    patience = 2
    patience_counter = 0
    
    for epoch in range(config["epochs"]):
      train_loss, train_f1 = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device, config)
      val_loss, val_labels_epoch, val_preds, val_probs = evaluate(model, val_loader, loss_fn, device, config) 
      
      val_f1 = f1_score(val_labels_epoch, val_preds, average="binary")
      val_recall = recall_score(val_labels_epoch, val_preds) 
      val_precision = precision_score(val_labels_epoch, val_preds, zero_division=0)
      
      print(f"  Epoch {epoch+1}/{config['epochs']} | "
            f"Train Loss: {train_loss:.4f} | Train F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f} | "
            f"Val R: {val_recall:.4f} | Val P: {val_precision:.4f}"
            ) 
      
      if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        patience_counter = 0
        
        torch.save(model.state_dict(), output_dir / f"fold_{fold_idx}_best.pt")
      else:
        patience_counter += 1
        if patience_counter >= patience:
          print(f"  Early stopping at epoch {epoch}")
          break 
        
      
    model.load_state_dict(torch.load(output_dir / f"fold_{fold_idx}_best.pt", weights_only=True))
    val_loss, val_labels_final, val_preds_final, val_probs_final, = evaluate(model, val_loader, loss_fn, device, config)
    
    opt_threshold, opt_f1 = find_optimal_threshold(val_labels_final, val_probs_final, target_recall=0.90)
    opt_preds = (val_probs_final >= opt_threshold).astype(int)
    opt_recall = recall_score(val_labels_final, opt_preds)
    opt_precision = precision_score(val_labels_final, opt_preds, zero_division=0)
    opt_f1_actual = f1_score(val_labels_final, opt_preds, average="binary")
    roc_auc = roc_auc_score(val_labels_final, val_probs_final)
    ap = average_precision_score(val_labels_final, val_probs_final)
    
    print(f"\n  Fold {fold_idx+1} Results (optimized threshold={opt_threshold:.3f}):")
    print(f"    ROC-AUC:   {roc_auc:.4f}")
    print(f"    AP:        {ap:.4f}")
    print(f"    F1:        {opt_f1_actual:.4f}")
    print(f"    Recall:    {opt_recall:.4f}")
    print(f"    Precision: {opt_precision:.4f}")
    print(f"\n  Confusion Matrix:")
    cm = confusion_matrix(val_labels_final, opt_preds)
    print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}  TP={cm[1][1]}")
    
    fold_results.append({
      "fold" : fold_idx+1,
      "roc_auc" : roc_auc,
      "avg_precision" : ap,
      "f1" : opt_f1_actual,
      "recall" : opt_recall,
      "precision" : opt_precision,
      "threshold" : opt_threshold,
      "tn" : int(cm[0][0]),
      "fp" : int(cm[0][1]),
      "fn" : int(cm[1][0]),
      "tp" : int(cm[1][1]),
    })
    
    all_oof_labels.extend(val_labels_final)
    all_oof_probs.extend(val_probs_final)
    
    if opt_f1_actual > best_fold_f1:
      best_fold_f1 = opt_f1_actual
      best_fold_idx = fold_idx 
    
  # Results   
  print(f"\n{'=' * 70}")
  print("  CROSS-VALIDATION SUMMARY")
  print(f"{'=' * 70}")
 
  results_df = pd.DataFrame(fold_results)
  for metric in ["roc_auc", "avg_precision", "f1", "recall", "precision"]:
    vals = results_df[metric]
    print(f"  {metric:>15}: {vals.mean():.4f} ± {vals.std():.4f}")
    
  all_oof_labels = np.array(all_oof_labels)
  all_oof_probs = np.array(all_oof_probs)
  global_threshold, global_f1 = find_optimal_threshold(all_oof_labels, all_oof_probs, target_recall=0.90)
  
  print(f"\n  Global Optimal Threshold: {global_threshold:.4f}")
  print(f"  Global F1 at threshold:   {global_f1:.4f}")
  
  global_preds = (all_oof_probs >= global_threshold).astype(int)
  print(f"\n  OOF Classification Report (threshold={global_threshold:.4f}):")
  print(classification_report(all_oof_labels, global_preds, target_names=["non-suicidal", "suicidal"]))
  
  # Tain Final Model on All data
  print(f"\n[4/6] Training final model on ALL data...")
  print(f"  Using best fold architecture (fold {best_fold_idx + 1})")
  
  final_dataset =SuicidalTextDataset(texts, labels, tokenizer, config["max_length"])
  sample_weights_full = np.where(labels == 1, n_neg / n_pos, 1.0)
  sampler_full = WeightedRandomSampler(
    weights = sample_weights_full,
    num_samples= len(labels),
    replacement=True,
  )
  
  final_loader = DataLoader(final_dataset, batch_size=config["batch_size"], sampler=sampler_full, num_workers=2, pin_memory=True)
  
  final_model = SuicidalClassifier(model_name= config["model_name"], num_labels=2, dropout= config["dropout"]).to(device)
  
  if config.get("gradient_checkpointing", False):
    final_model.enable_gradient_checkpointing()
  
  loss_fn = FocalLoss(alpha= class_weights, gamma=2.0, label_smoothing=config["label_smoothing"])
  
  backbone_params =[]
  head_params = []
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
  ], weight_decay = config["weight_decay"])
  
  total_steps = len(final_loader) * config["epochs"]
  warmup_steps = int(total_steps * config["warmup_ratio"])
  scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
  
  for epoch in range(config["epochs"]):
    train_loss, train_f1 = train_one_epoch(final_model, final_loader, optimizer, scheduler, loss_fn, device, config)
    print(f"  Epoch {epoch+1}/{config['epochs']} | Loss: {train_loss:.4f} | F1: {train_f1:.4f}")
  
  # Saving
  
  print(f"\n[5/6] Saving model and artifacts...")
 
  # Save final model
  torch.save(final_model.state_dict(), output_dir / "final_model.pt")
  tokenizer.save_pretrained(output_dir / "tokenizer")
  
  save_config = {
    **config,
    "optimal_threshold": float(global_threshold),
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
    "fold_results": fold_results,
    "trained_at" : datetime.now().isoformat(),
  }
  
  with open(output_dir / "config.json", "w") as f:
    json.dump(save_config, f, indent=2, ensure_ascii=False)
  
  results_df.to_csv(output_dir / "cv_results.csv", index=False)
  for fold_idx in range(config["n_folds"]):
    fold_path = output_dir / f"fold_{fold_idx}_best.pt"
    if fold_path.exists():
      fold_path.unlink()
  
  print(f"  Saved to: {output_dir}/")
  print(f"    - final_model.pt")
  print(f"    - tokenizer/")
  print(f"    - config.json (includes optimal_threshold)")
  print(f"    - cv_results.csv")
  
  # Summary
  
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
  
  