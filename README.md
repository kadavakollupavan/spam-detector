# AI Agent for SMS Spam Detection & Intelligent Message Filtering

A complete, production-quality AI-powered SMS spam classification system built with **FastAPI**, **PyTorch**, **Hugging Face Transformers (DistilBERT & BERT)**, and a **Vanilla HTML5/CSS3/JavaScript Dark Modern AI Dashboard**.

---

## 🌟 Key Features

- **Multi-Model Architecture**: Compares **DistilBERT**, **BERT**, and custom PyTorch **BiLSTM** models.
- **Automated Best Model Selection**: Evaluates all models on identical held-out test sets and ranks them by **F1-score** with precision/recall tie-breaking.
- **Intelligent Filtering Agent**: Provides real-time single and batch SMS predictions, confidence scores, transparent indicators, and actionable guidance.
- **Modern Dark Dashboard**: Built using Vanilla HTML/CSS/JS with glassmorphism visual design, dynamic confidence meters, interactive sample pills, and session prediction history.
- **Robust REST API & Swagger UI**: FastAPI server exposing endpoints for single prediction, batch processing, dataset statistics, performance metrics, and model inspection.

---

## 🏗️ Project Architecture

```
sms-spam-detector/
│
├── main.py                     # FastAPI application & CLI entrypoint
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore definitions
├── .env.example                # Environment configuration template
│
├── data/
│   └── spam.csv                # SMS Spam Collection Dataset
│
├── models/
│   ├── distilbert/             # Fine-tuned DistilBERT model & tokenizer
│   ├── bert/                   # Fine-tuned BERT model & tokenizer
│   ├── bilstm/                 # Trained BiLSTM PyTorch weights & vocabulary
│   └── metadata/
│       └── best_model.json     # Active best model metadata
│
├── src/
│   ├── __init__.py
│   ├── config.py               # Hardware detection & configuration
│   ├── data_loader.py          # Data cleaning, deduplication, stratified splits & stats
│   ├── preprocessing.py        # BiLSTM tokenizer & Transformer encoders
│   ├── dataset.py              # PyTorch Dataset abstractions
│   ├── train_bilstm.py         # PyTorch BiLSTM classifier training loop
│   ├── train_distilbert.py     # DistilBERT fine-tuning pipeline
│   ├── train_bert.py           # BERT fine-tuning pipeline
│   ├── evaluate.py             # Evaluation & confusion matrix computation
│   ├── best_model_selector.py  # F1-based model ranker & selector
│   └── agent.py                # SMSFilteringAgent class
│
├── templates/
│   └── index.html              # Modern dashboard template
│
├── static/
│   ├── css/
│   │   └── style.css           # Glassmorphism Dark CSS design system
│   └── js/
│       └── app.js              # Async dashboard interactivity & API connector
│
├── results/
│   ├── metrics.json            # Benchmark evaluation results
│   └── confusion_matrices/     # Model confusion matrix data
│
└── tests/
    ├── test_api.py             # FastAPI endpoint test suite
    ├── test_preprocessing.py   # Preprocessing & tokenizer tests
    └── test_prediction.py      # Agent validation & prediction tests
```

---

## ⚡ Installation & Setup

### 1. Clone & Navigate to Project
```bash
cd scratch/sms-spam-detector
```

### 2. Set Up Virtual Environment
**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```
**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 📁 Dataset Setup

The system works out-of-the-box using built-in synthetic sample data fallback. To train on the full Kaggle dataset:

1. Download the [UCI SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset).
2. Save/move the extracted file to:
   ```
   data/spam.csv
   ```

---

## 🏋️ Training & CLI Commands

You can trigger preprocessing, individual model training, evaluation, or a full automated pipeline from the CLI:

### Preprocess Dataset
```bash
python main.py preprocess
```

### Train Individual Models
```bash
# Train PyTorch BiLSTM
python main.py train --model bilstm

# Fine-tune Hugging Face DistilBERT
python main.py train --model distilbert

# Fine-tune Hugging Face BERT
python main.py train --model bert
```

### Evaluate & Select Best Model
```bash
python main.py evaluate
```

### Run Full Pipeline (Preprocessing -> Training -> Evaluation -> Start Server)
```bash
python main.py run
```

---

## 🚀 Running the FastAPI Application

Start the web server manually using:
```bash
uvicorn main:app --reload
```
or via the CLI helper:
```bash
python main.py server
```

- **Web Dashboard**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 📊 API Endpoints Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the HTML5 Dashboard interface |
| `GET` | `/api/health` | Returns backend status & loaded model info |
| `POST` | `/api/predict` | Analyzes a single SMS message |
| `POST` | `/api/predict/batch` | Analyzes multiple SMS messages |
| `GET` | `/api/models` | Lists available trained models |
| `GET` | `/api/best-model` | Details currently selected best model |
| `GET` | `/api/metrics` | Returns model performance evaluation matrix |
| `GET` | `/api/dataset-stats` | Returns dataset distribution statistics |

---

## 🧪 Running Tests

Execute the complete pytest suite to verify preprocessing, API endpoints, and agent behavior:
```bash
pytest
```

---

## 📷 Dashboard Screenshots

*(Screenshots can be placed in this section for presentation/documentation)*

---

## 🛠️ Troubleshooting

- **PyTorch/CUDA Warning**: If GPU is unavailable, the application automatically falls back to CPU execution (`DEVICE=cpu`).
- **Missing Models**: If you send a prediction request before training models, the system returns a clear notice: *"Trained models are not available. Please run model training first."*
