"""FastAPI service for sentiment analysis.

Run locally:   uvicorn app.main:app --reload
Docs:          http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, Field, StringConstraints

from src.assets import MODEL_DIR, MODEL_FILES, fetch
from src.model import UNCERTAIN_BELOW, SentimentModel

API_VERSION = "1.0.0"
_state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    fetch(MODEL_FILES, MODEL_DIR)  # does nothing when the files are already there
    _state["model"] = SentimentModel()
    yield
    _state.clear()


app = FastAPI(
    title="Sentiment Analysis API", version=API_VERSION, lifespan=lifespan,
    description="Classifies English text as positive or negative with DistilBERT. "
                "Known limitation: scores for neutral sentences shift with the country they mention. "
                "Do not use it to judge people or places.")

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)]


class Request(BaseModel):
    text: Text = Field(examples=["The battery lasts all day and it charges quickly."])


class Batch(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=64)


class Result(BaseModel):
    label: str
    confidence: float
    uncertain: bool = Field(description=f"True when confidence is below {UNCERTAIN_BELOW}; send to a person")
    truncated: bool = Field(description="True when the text was too long and only its start was read")


def _run(text: str) -> Result:
    s = _state["model"].predict(text)
    return Result(label=s.label, confidence=round(s.confidence, 4), uncertain=s.uncertain, truncated=s.truncated)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "model" in _state, "version": API_VERSION}


@app.post("/predict", response_model=Result)
def predict(req: Request) -> Result:
    return _run(req.text)


@app.post("/predict/batch", response_model=list[Result])
def predict_batch(req: Batch) -> list[Result]:
    return [_run(t) for t in req.texts]
