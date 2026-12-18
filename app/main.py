"""FastAPI service: ETA and cancellation-risk models (Part B) and the support assistant (Part D).
Run from the repository root:  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import hashlib
import json
import time
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from mlops.monitoring import MONITOR
from src.features import FEATURES

MODELS = {}


def _version(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


@asynccontextmanager
async def lifespan(app):
    """Load the models once at start-up."""
    MODELS["eta"] = joblib.load("models/eta_pipeline.joblib")
    MODELS["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    MODELS["threshold"] = json.load(open("models/cancel_threshold.json"))["threshold"]
    MODELS["eta_version"] = _version("models/eta_pipeline.joblib")
    MODELS["cancel_version"] = _version("models/cancel_pipeline.joblib")
    yield
    MODELS.clear()


app = FastAPI(title="Zomato Order Intelligence API", lifespan=lifespan)


class Order(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: str = Field(description="YYYY-MM-DD HH:MM")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def check_order_ts(cls, v):
        """Reject a timestamp that is not YYYY-MM-DD HH:MM, so a bad date gives 422 instead of a server error."""
        datetime.strptime(v, "%Y-%m-%d %H:%M")
        return v


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def _frame(order):
    return pd.DataFrame([order.model_dump()])


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"file": "models/eta_pipeline.joblib", "version": MODELS.get("eta_version")},
                       "cancel_risk": {"file": "models/cancel_pipeline.joblib", "version": MODELS.get("cancel_version"),
                                       "threshold": MODELS.get("threshold")},
                       "support_assistant": {"retrieval": "Chroma + BM25 hybrid", "llm": "Qwen2.5-0.5B-Instruct (security check: Qwen2.5-1.5B-Instruct) or stub"}},
            "features": FEATURES}


@app.post("/predict/eta")
def predict_eta(order: Order):
    t0 = time.perf_counter()
    eta = float(MODELS["eta"].predict(_frame(order))[0])
    MONITOR.record("/predict/eta", MODELS["eta_version"], round(eta, 3), None, (time.perf_counter() - t0) * 1000)
    return {"eta_minutes": eta, "model_version": MODELS["eta_version"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    t0 = time.perf_counter()
    p = float(MODELS["cancel"].predict_proba(_frame(order))[0, 1])
    flag = p >= MODELS["threshold"]
    MONITOR.record("/predict/cancel-risk", MODELS["cancel_version"], int(flag), round(p, 4),
                   (time.perf_counter() - t0) * 1000, flagged=flag)
    return {"cancel_probability": p, "flag": flag, "threshold": MODELS["threshold"],
            "model_version": MODELS["cancel_version"]}


@app.post("/support/ask")
def support_ask(q: Question):
    from app.assistant import support_ask as ask
    t0 = time.perf_counter()
    try:
        res = ask(q.question)
    except Exception:
        MONITOR.record_error()
        from app.assistant import REFUSAL
        res = {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": {"error": "assistant unavailable"}}
    MONITOR.record("/support/ask", "assistant-v1", "refused" if res["refused"] else "answered", None,
                   (time.perf_counter() - t0) * 1000)
    return res
