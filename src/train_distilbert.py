import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.config import (
    DEVICE, DISTILBERT_DIR, TRANSFORMER_BATCH_SIZE, TRANSFORMER_EPOCHS, TRANSFORMER_LR
)
from src.data_loader import get_splits
from src.preprocessing import TransformerPreprocessor
from src.dataset import TransformerDataset

MODEL_NAME = "distilbert-base-uncased"

def train_distilbert_model():
    print(f"[DistilBERT] Starting fine-tuning on device: {DEVICE}")
    train_df, val_df, _ = get_splits()
    
    preprocessor = TransformerPreprocessor(model_name=MODEL_NAME)
    
    train_encodings = preprocessor.encode(train_df["message"].tolist())
    val_encodings = preprocessor.encode(val_df["message"].tolist())
    
    train_dataset = TransformerDataset(train_encodings, train_df["label"].values)
    val_dataset = TransformerDataset(val_encodings, val_df["label"].values)
    
    train_loader = DataLoader(train_dataset, batch_size=TRANSFORMER_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=TRANSFORMER_BATCH_SIZE, shuffle=False)
    
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=TRANSFORMER_LR)
    
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    
    for epoch in range(TRANSFORMER_EPOCHS):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * input_ids.size(0)
            preds = torch.argmax(outputs.logits, dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            
        train_loss = train_loss / train_total
        train_acc = train_correct / train_total
        
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss += outputs.loss.item() * input_ids.size(0)
                preds = torch.argmax(outputs.logits, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                
        val_loss = val_loss / val_total
        val_acc = val_correct / val_total
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        
        print(f"Epoch {epoch+1}/{TRANSFORMER_EPOCHS} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(DISTILBERT_DIR)
            preprocessor.tokenizer.save_pretrained(DISTILBERT_DIR)
            
    meta_path = DISTILBERT_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump({"model_name": MODEL_NAME, "history": history}, f, indent=2)
        
    print(f"[DistilBERT] Training complete. Model and tokenizer saved to {DISTILBERT_DIR}")
    return model, preprocessor

if __name__ == "__main__":
    train_distilbert_model()
