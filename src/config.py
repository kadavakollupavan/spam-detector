import os
from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent.parent

# Paths
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "spam.csv"
MODELS_DIR = BASE_DIR / "models"
BILSTM_DIR = MODELS_DIR / "bilstm"
DISTILBERT_DIR = MODELS_DIR / "distilbert"
BERT_DIR = MODELS_DIR / "bert"
METADATA_DIR = MODELS_DIR / "metadata"
BEST_MODEL_PATH = METADATA_DIR / "best_model.json"
RESULTS_DIR = BASE_DIR / "results"
METRICS_PATH = RESULTS_DIR / "metrics.json"

# Create directories if they don't exist
for folder in [DATA_DIR, MODELS_DIR, BILSTM_DIR, DISTILBERT_DIR, BERT_DIR, METADATA_DIR, RESULTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Hardware setup
def get_device():
    torch.set_num_threads(1)
    env_device = os.getenv("DEVICE", "auto").lower()
    if env_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif env_device == "cpu":
        return torch.device("cpu")
    else:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEVICE = get_device()

# Preprocessing & Model Hyperparameters
MAX_SEQUENCE_LENGTH = int(os.getenv("MAX_SEQUENCE_LENGTH", "128"))
RANDOM_SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# BiLSTM Hyperparameters
BILSTM_EMBEDDING_DIM = 128
BILSTM_HIDDEN_DIM = 128
BILSTM_NUM_LAYERS = 2
BILSTM_DROPOUT = 0.3
BILSTM_VOCAB_SIZE = 10000
BILSTM_BATCH_SIZE = 32
BILSTM_EPOCHS = 25
BILSTM_LR = 0.001

# Transformer Hyperparameters
TRANSFORMER_BATCH_SIZE = 16
TRANSFORMER_EPOCHS = 3
TRANSFORMER_LR = 2e-5

# Server config
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
