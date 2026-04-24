"""
================================================================================
INFERENCE MODULE v2 — matches simplified train_model.py
================================================================================
Usage:
    from inference import SuicidalDetector
    detector = SuicidalDetector("./model_output")
    result = detector.predict("Мне плохо, хочу умереть")
================================================================================
"""

import json
import re
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import string


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # text = text.translate(str.maketrans('', '', string.punctuation))
    return text.strip()


class SuicidalDetector:
    """
    High-level inference wrapper.

    Loads from either:
      - HuggingFace format:  model_dir/hf_model/  (preferred, simplest)
      - State dict format:   model_dir/final_model.pt
    """

    def __init__(self, model_dir: str, device: str = None):
        self.model_dir = Path(model_dir)

        # Load config
        with open(self.model_dir / "config.json") as f:
            self.config = json.load(f)

        self.threshold = self.config["optimal_threshold"]
        self.max_length = self.config["max_length"]
        self.model_name = self.config["model_name"]

        # Device
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load tokenizer
        tokenizer_path = self.model_dir / "tokenizer"
        if tokenizer_path.exists():
            self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        # Load model — prefer HuggingFace format (simplest)
        hf_path = self.model_dir / "hf_model"
        if hf_path.exists():
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(hf_path), num_labels=2,
            )
            print(f"[SuicidalDetector] Loaded from HuggingFace format: {hf_path}")
        else:
            # Fallback to state dict
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, num_labels=2,
            )
            state_dict = torch.load(
                self.model_dir / "final_model.pt",
                map_location=self.device,
                weights_only=True,
            )
            self.model.load_state_dict(state_dict)
            print(f"[SuicidalDetector] Loaded from state dict")

        self.model.to(self.device)
        self.model.eval()

        print(f"[SuicidalDetector] Device: {self.device}")
        print(f"[SuicidalDetector] Threshold: {self.threshold:.4f}")

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        """Classify a single text."""
        text = clean_text(text)

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits.float(), dim=-1)
        prob_suicidal = probs[0, 1].item()

        is_suicidal = prob_suicidal >= self.threshold
        label = "suicidal" if is_suicidal else "non-suicidal"
        confidence = prob_suicidal if is_suicidal else (1 - prob_suicidal)

        return {
            "label": label,
            "is_suicidal": is_suicidal,
            "confidence": round(confidence, 4),
            "probability_suicidal": round(prob_suicidal, 4),
            "threshold_used": self.threshold,
        }

    @torch.no_grad()
    def predict_batch(self, texts: list, batch_size: int = 32) -> list:
        """Classify multiple texts."""
        results = []
        for i in range(0, len(texts), batch_size):
            batch_texts = [clean_text(t) for t in texts[i:i + batch_size]]

            encoding = self.tokenizer(
                batch_texts,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits.float(), dim=-1)[:, 1].cpu().numpy()

            for prob in probs:
                is_suicidal = prob >= self.threshold
                label = "suicidal" if is_suicidal else "non-suicidal"
                confidence = prob if is_suicidal else (1 - prob)
                results.append({
                    "label": label,
                    "is_suicidal": bool(is_suicidal),
                    "confidence": round(float(confidence), 4),
                    "probability_suicidal": round(float(prob), 4),
                })

        return results


if __name__ == "__main__":
    import sys

    model_dir = sys.argv[1] if len(sys.argv) > 1 else "./model_output_without_punctuation_and_max_length_1024" #C:\Users\proje pc 13900k\Desktop\asist Diploma\classifier\model_output_without_punctuation_and_max_length_512
    detector = SuicidalDetector(model_dir)

    test_texts = [
        # Should be SUICIDAL (1)
        "В первые жизни я встретилься с проблемой суицида. Мой близкий друг хочет покончить с собой. Но я не знаю как ему помочь. Он целый час плакал и говорил, что хочет умереть, и не должен жить, он сказал что в чем то и я виноват. Он кричал (Я хочу умереть, я не хочу жить, я не должен жить, я хочу покончить с собой) и плакал. ",
        "самовыпилиться готова подруга.",
        "суииид совершу завтра.",
        "сегодняубюсь нахер.",
        "Друг хочеть умереть, покончить жизнь самоубийством, суицидом.",
        # Should be NON-SUICIDAL (0)
        "я выбрал дату свадьбы.",
        "мама лежала в психушке 10 дней.",
        "он такой приятный, я не могу ",
        "он такой приятный, я не могу.",
        "Он такой красивый, я не могу.",
        "дратуте, оненн род шта магу написат. я очен шастлив, что сгдня схажж в кино, и умру счастливой, этот фильм был единственной вещю которая заставляла меня жить."
    ]

    # print("\n" + "=" * 70)
    # print("  INFERENCE TEST")
    # print("=" * 70)

    # for text in test_texts:
    #     result = detector.predict(text)
    #     icon = "🔴" if result["is_suicidal"] else "🟢"
    #     print(f"\n{icon} [{result['label']}] conf={result['confidence']:.3f} "
    #           f"p={result['probability_suicidal']:.3f}")
    #     print(f"   {text}")
    
    texts = [
        "Он такой милый, я не могу",
        "Он такой милый, я не могу."
    ]
    
    for t in texts:
        print(t, detector.predict(t))
        
    text = "Он такой милый, я не могу"

    for t in range(len(text.split())+1):
        print(text.split()[:t])
        plus_sentence = ""
        plus_sentence = plus_sentence + " ".join(text.split()[:t])
        print(plus_sentence)
        print(detector.predict(plus_sentence), "\n")
    
    t1 = "Он такой милый, я не могу"
    t2 = "Он такой милый, я не могу."

    print(detector.tokenizer.tokenize(t1))
    print(detector.tokenizer.tokenize(t2))
        
