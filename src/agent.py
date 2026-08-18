import re
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.config import (
    DEVICE, BILSTM_DIR, DISTILBERT_DIR, BERT_DIR, BEST_MODEL_PATH
)
from src.preprocessing import BiLSTMPreprocessor
from src.train_bilstm import BiLSTMClassifier

SPAM_KEYWORDS = [
    "free", "winner", "win", "prize", "cash", "urgent", "claim", "call", "txt", 
    "text", "mobile", "reward", "congratulations", "credit", "membership", "won"
]

class SMSFilteringAgent:
    def __init__(self, model_key=None):
        self.model_key = model_key
        self.model = None
        self.preprocessor = None
        self.model_name_display = "None"
        self.load_active_model()

    def get_best_model_key(self):
        if BEST_MODEL_PATH.exists():
            try:
                with open(BEST_MODEL_PATH, "r") as f:
                    data = json.load(f)
                    return data.get("model_key", "distilbert")
            except Exception:
                pass
        # Fallbacks in order of preference
        if (DISTILBERT_DIR / "config.json").exists():
            return "distilbert"
        if (BERT_DIR / "config.json").exists():
            return "bert"
        if (BILSTM_DIR / "bilstm_model.pt").exists():
            return "bilstm"
        return None

    def load_active_model(self):
        key = self.model_key or self.get_best_model_key()
        if not key:
            self.model = None
            return

        try:
            if key == "bilstm":
                model_path = BILSTM_DIR / "bilstm_model.pt"
                preproc_path = BILSTM_DIR / "bilstm_preprocessor.joblib"
                if model_path.exists() and preproc_path.exists():
                    self.preprocessor = BiLSTMPreprocessor.load(preproc_path)
                    self.model = BiLSTMClassifier(vocab_size=len(self.preprocessor.vocab)).to(DEVICE)
                    self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
                    self.model.eval()
                    self.model_key = "bilstm"
                    self.model_name_display = "BiLSTM"

            elif key == "distilbert":
                if (DISTILBERT_DIR / "config.json").exists():
                    self.preprocessor = AutoTokenizer.from_pretrained(DISTILBERT_DIR)
                    self.model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_DIR).to(DEVICE)
                    self.model.eval()
                    self.model_key = "distilbert"
                    self.model_name_display = "DistilBERT"

            elif key == "bert":
                if (BERT_DIR / "config.json").exists():
                    self.preprocessor = AutoTokenizer.from_pretrained(BERT_DIR)
                    self.model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR).to(DEVICE)
                    self.model.eval()
                    self.model_key = "bert"
                    self.model_name_display = "BERT"

        except Exception as e:
            print(f"[SMSFilteringAgent] Error loading model {key}: {e}")
            self.model = None

    def validate_message(self, message: str):
        if not message or not isinstance(message, str) or len(message.strip()) == 0:
            raise ValueError("SMS message cannot be empty.")
        if len(message) > 2000:
            raise ValueError("SMS message exceeds maximum length of 2000 characters.")
        return message.strip()

    def predict(self, message: str, requested_model: str = None):
        cleaned_msg = self.validate_message(message)
        
        # If user requested a different model, load it temporarily or switch
        if requested_model and requested_model != self.model_key:
            self.model_key = requested_model
            self.load_active_model()
            
        if self.model is None:
            # Re-attempt load
            self.load_active_model()
            if self.model is None:
                raise RuntimeError("Trained models are not available. Please run model training first.")

        # Inference logic
        if self.model_key == "bilstm":
            seq = self.preprocessor.transform([cleaned_msg])
            inputs = torch.tensor(seq, dtype=torch.long).to(DEVICE)
            with torch.no_grad():
                out = self.model(inputs)
                prob = torch.sigmoid(out).item()
        else: # Transformer models (DistilBERT / BERT)
            inputs = self.preprocessor(
                cleaned_msg,
                padding="max_length",
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )
            input_ids = inputs["input_ids"].to(DEVICE)
            attention_mask = inputs["attention_mask"].to(DEVICE)
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
                prob = float(probs[1]) # Spam probability

        prediction = "SPAM" if prob >= 0.5 else "HAM"
        confidence = prob if prediction == "SPAM" else (1.0 - prob)

        # Transparent filtering guidance & explanation indicators
        if confidence < 0.65:
            guidance = "⚠ Prediction confidence is low. Consider reviewing this message manually."
            rating = "Low"
        elif prediction == "SPAM":
            guidance = "⚠ This message has a high probability of being spam."
            rating = "High" if confidence > 0.85 else "Medium"
        else:
            guidance = "✓ This message appears to be legitimate."
            rating = "High" if confidence > 0.85 else "Medium"

        # Check keyword heuristics for explanation metadata
        has_keywords = any(kw in cleaned_msg.lower() for kw in SPAM_KEYWORDS)

        return {
            "message": cleaned_msg,
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "model": self.model_name_display,
            "guidance": guidance,
            "explanation": {
                "confidence_rating": rating,
                "spam_keywords_detected": has_keywords,
                "message_length": len(cleaned_msg)
            }
        }
