import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


def predict(client, text):
    r = client.post("/predict", json={"text": text})
    assert r.status_code == 200
    return r.json()


def test_health(client):
    assert client.get("/health").json()["model_loaded"] is True


@pytest.mark.parametrize("text,label", [
    ("Absolutely loved it, best purchase this year.", "positive"),
    ("Terrible service and cold food.", "negative"),
    ("The movie was not good.", "negative"),
    ("Not bad at all, I would come back.", "positive"),
])
def test_clear_sentiment_and_negation(client, text, label):
    assert predict(client, text)["label"] == label


def test_sample_request(client):
    body = json.loads((ROOT / "examples" / "sample_request.json").read_text())
    assert predict(client, body["text"])["label"] == "positive"


def test_batch_gives_the_same_scores_as_single_requests(client):
    texts = ["Great!", "This is a much longer sentence about a product that broke after one day of use."]
    batch = client.post("/predict/batch", json={"texts": texts}).json()
    assert batch == [predict(client, t) for t in texts]


def test_long_text_is_marked_truncated(client):
    assert predict(client, "good " * 900)["truncated"] is True
    assert predict(client, "good")["truncated"] is False


@pytest.mark.parametrize("text", ["", "   ", "x" * 5001])
def test_bad_text_rejected(client, text):
    assert client.post("/predict", json={"text": text}).status_code == 422


def test_batch_limits(client):
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422
    assert client.post("/predict/batch", json={"texts": ["ok"] * 65}).status_code == 422
