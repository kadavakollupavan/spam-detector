import json
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.config import (
    DEVICE, BILSTM_DIR, DISTILBERT_DIR, BERT_DIR, METRICS_PATH, RESULTS_DIR
)
from src.data_loader import get_splits
from src.preprocessing import BiLSTMPreprocessor, TransformerPreprocessor
from src.train_bilstm import BiLSTMClassifier

def evaluate_bilstm(test_df):
    model_path = BILSTM_DIR / "bilstm_model.pt"
    preproc_path = BILSTM_DIR / "bilstm_preprocessor.joblib"
    
    if not model_path.exists() or not preproc_path.exists():
        print("[Evaluate] BiLSTM model checkpoint not found. Skipping.")
        return None
        
    preprocessor = BiLSTMPreprocessor.load(preproc_path)
    model = BiLSTMClassifier(vocab_size=len(preprocessor.vocab)).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    
    seqs = preprocessor.transform(test_df["message"].tolist())
    inputs = torch.tensor(seqs, dtype=torch.long).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(inputs)
        probs = torch.sigmoid(outputs).cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        
    y_true = test_df["label"].values
    
    acc = float(accuracy_score(y_true, preds))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, preds, average="binary", zero_division=0)
    try:
        roc_auc = float(roc_auc_score(y_true, probs))
    except Exception:
        roc_auc = 0.5
        
    cm = confusion_matrix(y_true, preds).tolist()
    
    return {
        "model": "BiLSTM",
        "accuracy": round(acc, 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm
    }

def evaluate_transformer(model_name, model_dir, test_df):
    config_file = model_dir / "config.json"
    if not config_file.exists():
        print(f"[Evaluate] {model_name} model checkpoint not found in {model_dir}. Skipping.")
        return None
        
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
    model.eval()
    
    messages = test_df["message"].tolist()
    y_true = test_df["label"].values
    
    encodings = tokenizer(
        messages,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )
    
    input_ids = encodings["input_ids"].to(DEVICE)
    attention_mask = encodings["attention_mask"].to(DEVICE)
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        
    acc = float(accuracy_score(y_true, preds))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, preds, average="binary", zero_division=0)
    try:
        roc_auc = float(roc_auc_score(y_true, probs))
    except Exception:
        roc_auc = 0.5
        
    cm = confusion_matrix(y_true, preds).tolist()
    
    return {
        "model": model_name,
        "accuracy": round(acc, 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm
    }

def run_evaluation():
    _, _, test_df = get_splits()
    metrics = {}
    
    print("[Evaluate] Running test-set evaluation for all models...")
    
    bilstm_metrics = evaluate_bilstm(test_df)
    if bilstm_metrics:
        metrics["bilstm"] = bilstm_metrics
        
    distilbert_metrics = evaluate_transformer("DistilBERT", DISTILBERT_DIR, test_df)
    if distilbert_metrics:
        metrics["distilbert"] = distilbert_metrics
        
    bert_metrics = evaluate_transformer("BERT", BERT_DIR, test_df)
    if bert_metrics:
        metrics["bert"] = bert_metrics
        
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
        
    print(f"[Evaluate] Metrics saved to {METRICS_PATH}")
    return metrics

if __name__ == "__main__":
    run_evaluation()
