import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_api_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "online"

def test_api_models():
    response = client.get("/api/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert len(data["models"]) == 3

def test_api_dataset_stats():
    response = client.get("/api/dataset-stats")
    assert response.status_code == 200
    data = response.json()
    assert "total_messages" in data
    assert data["total_messages"] > 0
    assert "ham_count" in data
    assert "spam_count" in data

def test_api_predict_empty_message():
    response = client.post("/api/predict", json={"message": ""})
    assert response.status_code in [400, 422]
