import json
from src.config import METRICS_PATH, BEST_MODEL_PATH, METADATA_DIR

def select_best_model():
    if not METRICS_PATH.exists():
        print("[BestModelSelector] metrics.json not found. Run evaluation first.")
        return None
        
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)
        
    if not metrics:
        print("[BestModelSelector] No metrics found in metrics.json.")
        return None
        
    best_key = None
    best_score = -1.0
    best_item = None
    
    for key, data in metrics.items():
        # Score priority: F1 score primary, precision secondary
        score = data.get("f1", 0.0) * 1000 + data.get("precision", 0.0)
        if score > best_score:
            best_score = score
            best_key = key
            best_item = data
            
    best_info = {
        "model_key": best_key,
        "model": best_item["model"],
        "metric": "f1",
        "score": best_item["f1"],
        "accuracy": best_item["accuracy"],
        "precision": best_item["precision"],
        "recall": best_item["recall"],
        "roc_auc": best_item["roc_auc"]
    }
    
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(BEST_MODEL_PATH, "w") as f:
        json.dump(best_info, f, indent=2)
        
    print(f"[BestModelSelector] Best model selected: {best_item['model']} (F1: {best_item['f1']})")
    return best_info

if __name__ == "__main__":
    select_best_model()
