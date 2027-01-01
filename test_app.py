from fastapi.testclient import TestClient
from main import app


def test_health():
    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True


def test_predict():
    with TestClient(app) as client:
        r = client.post("/predict", json={"text": "i feel so happy"})
        assert r.status_code == 200
        assert r.json()["predicted_emotion"] == "joy"


def test_empty_text_rejected():
    with TestClient(app) as client:
        assert client.post("/predict", json={"text": ""}).status_code == 422
