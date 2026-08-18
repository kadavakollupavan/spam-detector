import argparse
import json
import sys
import uvicorn
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import (
    API_HOST, API_PORT, BASE_DIR, METRICS_PATH, BEST_MODEL_PATH,
    BILSTM_DIR, DISTILBERT_DIR, BERT_DIR
)
from src.data_loader import clean_and_prepare_data, get_dataset_stats
from src.train_bilstm import train_bilstm_model
from src.train_distilbert import train_distilbert_model
from src.train_bert import train_bert_model
from src.evaluate import run_evaluation
from src.best_model_selector import select_best_model
from src.agent import SMSFilteringAgent

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Check if models are available at startup; if missing, train BiLSTM automatically
    agent = get_agent()
    if agent.model is None:
        print("[Startup] No pre-trained models found. Automatically training BiLSTM model...")
        try:
            train_bilstm_model()
            run_evaluation()
            select_best_model()
            agent.load_active_model()
            print("[Startup] Auto-training complete! BiLSTM model is now active.")
        except Exception as e:
            print(f"[Startup] Auto-training failed: {e}")
    yield

# Initialize FastAPI App
app = FastAPI(
    title="AI SMS Guardian API",
    description="AI Agent for SMS Spam Detection and Intelligent Message Filtering using PyTorch, DistilBERT, BERT, and BiLSTM.",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Static Files
static_dir = BASE_DIR / "static"
templates_dir = BASE_DIR / "templates"
static_dir.mkdir(parents=True, exist_ok=True)
templates_dir.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Agent Singleton Cache
agent_instance: Optional[SMSFilteringAgent] = None

def get_agent() -> SMSFilteringAgent:
    global agent_instance
    if agent_instance is None:
        agent_instance = SMSFilteringAgent()
    return agent_instance

# Pydantic Schemas
class PredictRequest(BaseModel):
    message: str = Field(..., json_schema_extra={"example": "Congratulations! You have won a free prize!"}, min_length=1, max_length=2000)
    model: Optional[str] = Field(None, json_schema_extra={"example": "distilbert"})

class BatchPredictRequest(BaseModel):
    messages: List[str] = Field(..., json_schema_extra={"example": ["Hello mom", "FREE prize click here"]}, max_length=100)
    model: Optional[str] = Field(None, json_schema_extra={"example": "distilbert"})

class ExplanationMetadata(BaseModel):
    confidence_rating: str
    spam_keywords_detected: bool
    message_length: int

class PredictResponse(BaseModel):
    message: str
    prediction: str
    confidence: float
    model: str
    guidance: str
    explanation: ExplanationMetadata

# Global Exception Handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred.", "error": str(exc)}
    )

# FastAPI Endpoints
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = templates_dir / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>SMS Spam Guardian API is running. index.html not found.</h1>", status_code=200)
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))

@app.get("/api/health")
async def health_check():
    agent = get_agent()
    return {
        "status": "online",
        "active_model": agent.model_name_display,
        "model_key": agent.model_key,
        "model_loaded": agent.model is not None
    }

@app.post("/api/predict", response_model=PredictResponse)
async def predict_sms(payload: PredictRequest):
    try:
        agent = get_agent()
        result = agent.predict(message=payload.message, requested_model=payload.model)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/api/predict/batch")
async def batch_predict_sms(payload: BatchPredictRequest):
    try:
        agent = get_agent()
        results = []
        for msg in payload.messages:
            try:
                res = agent.predict(message=msg, requested_model=payload.model)
                results.append(res)
            except Exception as ex:
                results.append({
                    "message": msg,
                    "prediction": "ERROR",
                    "confidence": 0.0,
                    "model": "None",
                    "guidance": str(ex),
                    "explanation": {"confidence_rating": "N/A", "spam_keywords_detected": False, "message_length": len(msg)}
                })
        return {"total": len(results), "predictions": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")

@app.get("/api/models")
async def get_models():
    bilstm_avail = (BILSTM_DIR / "bilstm_model.pt").exists()
    distilbert_avail = (DISTILBERT_DIR / "config.json").exists()
    bert_avail = (BERT_DIR / "config.json").exists()
    
    return {
        "models": [
            {"key": "distilbert", "name": "DistilBERT", "available": distilbert_avail, "description": "Lightweight Transformer fine-tuned on SMS dataset"},
            {"key": "bert", "name": "BERT", "available": bert_avail, "description": "Full Bidirectional Transformer Encoder fine-tuned on SMS dataset"},
            {"key": "bilstm", "name": "BiLSTM", "available": bilstm_avail, "description": "PyTorch Bidirectional LSTM Network with custom vocabulary"}
        ]
    }

@app.get("/api/best-model")
async def get_best_model():
    if BEST_MODEL_PATH.exists():
        with open(BEST_MODEL_PATH, "r") as f:
            return json.load(f)
    return {"message": "Best model metadata not generated yet. Run evaluation first."}

@app.get("/api/metrics")
async def get_metrics():
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    return {"message": "Metrics not available yet. Run evaluation command first."}

@app.get("/api/dataset-stats")
async def get_stats():
    try:
        return get_dataset_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading dataset stats: {str(e)}")

# CLI Handler
def parse_cli():
    parser = argparse.ArgumentParser(description="SMS Spam Detection CLI")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("preprocess", help="Preprocess dataset and check splits")
    
    train_parser = subparsers.add_parser("train", help="Train specified ML model")
    train_parser.add_argument("--model", choices=["bilstm", "distilbert", "bert"], required=True)
    
    subparsers.add_parser("evaluate", help="Evaluate trained models on test dataset")
    subparsers.add_parser("benchmark", help="Benchmark and select best performing model")
    
    pred_parser = subparsers.add_parser("predict", help="Make prediction for a message")
    pred_parser.add_argument("--message", type=str, required=True)
    pred_parser.add_argument("--model", choices=["bilstm", "distilbert", "bert"], default=None)

    subparsers.add_parser("run", help="Run dataset check, train models if missing, evaluate, and start server")
    subparsers.add_parser("server", help="Start FastAPI web server")

    args = parser.parse_args()
    return args

def main():
    if len(sys.argv) == 1:
        # Default to starting server if no args
        uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=True)
        return

    args = parse_cli()

    if args.command == "preprocess":
        stats = get_dataset_stats()
        print("\n=== DATASET STATISTICS ===")
        for k, v in stats.items():
            print(f"{k}: {v}")

    elif args.command == "train":
        if args.model == "bilstm":
            train_bilstm_model()
        elif args.model == "distilbert":
            train_distilbert_model()
        elif args.model == "bert":
            train_bert_model()

    elif args.command == "evaluate":
        metrics = run_evaluation()
        select_best_model()

    elif args.command == "benchmark":
        select_best_model()

    elif args.command == "predict":
        agent = SMSFilteringAgent(model_key=args.model)
        res = agent.predict(args.message)
        print("\n=== PREDICTION RESULT ===")
        print(json.dumps(res, indent=2))

    elif args.command == "run":
        print("[Run Workflow] 1. Checking dataset...")
        get_dataset_stats()
        
        print("[Run Workflow] 2. Training BiLSTM model...")
        train_bilstm_model()
        
        print("[Run Workflow] 3. Training DistilBERT model...")
        train_distilbert_model()
        
        print("[Run Workflow] 4. Training BERT model...")
        train_bert_model()
        
        print("[Run Workflow] 5. Evaluating all models...")
        run_evaluation()
        select_best_model()
        
        print(f"[Run Workflow] 6. Starting FastAPI server at http://{API_HOST}:{API_PORT} ...")
        uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=True)

    elif args.command == "server":
        uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=True)

if __name__ == "__main__":
    main()
