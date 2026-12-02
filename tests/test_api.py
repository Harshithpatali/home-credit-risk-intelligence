from fastapi.testclient import TestClient

from app.main import app


def test_health_without_model_load(monkeypatch):
    monkeypatch.setenv("SKIP_MODEL_LOAD", "true")
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
