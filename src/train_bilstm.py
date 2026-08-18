import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.config import (
    DEVICE, BILSTM_DIR, BILSTM_EMBEDDING_DIM, BILSTM_HIDDEN_DIM,
    BILSTM_NUM_LAYERS, BILSTM_DROPOUT, BILSTM_BATCH_SIZE, BILSTM_EPOCHS, BILSTM_LR
)
from src.data_loader import get_splits
from src.preprocessing import BiLSTMPreprocessor
from src.dataset import BiLSTMDataset

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim=BILSTM_EMBEDDING_DIM, hidden_dim=BILSTM_HIDDEN_DIM,
                 num_layers=BILSTM_NUM_LAYERS, dropout=BILSTM_DROPOUT):
        super(BiLSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        # Concatenate final forward and backward hidden states
        hidden_cat = torch.cat((hidden[-2], hidden[-1]), dim=1)
        dropped = self.dropout(hidden_cat)
        out = self.fc(dropped)
        return out.squeeze(1)


def train_bilstm_model():
    print(f"[BiLSTM] Starting training on device: {DEVICE}")
    train_df, val_df, _ = get_splits()
    
    preprocessor = BiLSTMPreprocessor()
    preprocessor.fit(train_df["message"].tolist())
    preprocessor.save(BILSTM_DIR / "bilstm_preprocessor.joblib")
    
    train_seqs = preprocessor.transform(train_df["message"].tolist())
    val_seqs = preprocessor.transform(val_df["message"].tolist())
    
    train_dataset = BiLSTMDataset(train_seqs, train_df["label"].values)
    val_dataset = BiLSTMDataset(val_seqs, val_df["label"].values)
    
    train_loader = DataLoader(train_dataset, batch_size=BILSTM_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BILSTM_BATCH_SIZE, shuffle=False)
    
    model = BiLSTMClassifier(vocab_size=len(preprocessor.vocab)).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=BILSTM_LR)
    
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    
    for epoch in range(BILSTM_EPOCHS):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            train_correct += (preds == targets).sum().item()
            train_total += targets.size(0)
        
        train_loss = train_loss / train_total
        train_acc = train_correct / train_total
        
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                preds = (torch.sigmoid(outputs) >= 0.5).float()
                val_correct += (preds == targets).sum().item()
                val_total += targets.size(0)
                
        val_loss = val_loss / val_total
        val_acc = val_correct / val_total
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        
        print(f"Epoch {epoch+1}/{BILSTM_EPOCHS} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_save_path = BILSTM_DIR / "bilstm_model.pt"
            torch.save(model.state_dict(), model_save_path)
            
    # Save metadata & config
    meta_path = BILSTM_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump({"vocab_size": len(preprocessor.vocab), "history": history}, f, indent=2)
        
    print(f"[BiLSTM] Training complete. Model saved to {BILSTM_DIR}")
    return model, preprocessor

if __name__ == "__main__":
    train_bilstm_model()
