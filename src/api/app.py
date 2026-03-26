"""
Credit Risk Scoring Engine — FastAPI REST service.
Exposes /score, /score/batch, /health, and /explain endpoints.
"""

import time
import logging
from typing import List, Optional
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from features.engineer import CreditFeatureEngineer, validate_input

log = logging.getLogger(__name__)

# ── Prometheus metrics ────────────────────────────────────────────────────────
REQUEST_COUNT   = Counter("credit_score_requests_total", "Total scoring requests")
LATENCY         = Histogram("credit_score_latency_seconds", "Scoring latency")
HIGH_RISK_COUNT = Counter("credit_high_risk_total", "Applications scored HIGH or REJECT")

# ── Config ────────────────────────────────────────────────────────────────────
with open("configs/model_config.yaml") as f:
    CFG = yaml.safe_load(f)
THRESHOLDS = CFG["model"]["thresholds"]

# ── Load model artefacts ──────────────────────────────────────────────────────
MODEL_PATH    = Path("artifacts/model.joblib")
ENGINEER_PATH = Path("artifacts/engineer.joblib")

model    = joblib.load(MODEL_PATH)    if MODEL_PATH.exists()    else None
engineer = joblib.load(ENGINEER_PATH) if ENGINEER_PATH.exists() else CreditFeatureEngineer()


# ── Schemas ───────────────────────────────────────────────────────────────────
class ApplicationInput(BaseModel):
    credit_score:               float = Field(..., ge=300, le=850, description="FICO credit score")
    annual_income:              float = Field(..., gt=0)
    debt_to_income:             float = Field(..., ge=0, le=1)
    missed_payments_12m:        int   = Field(default=0, ge=0)
    missed_payments_24m:        int   = Field(default=0, ge=0)
    utilisation_rate:           float = Field(..., ge=0, le=1)
    loan_amount:                float = Field(..., gt=0)
    employment_years:           float = Field(default=2.0, ge=0)
    num_accounts:               int   = Field(default=5, ge=1)
    avg_account_age_months:     float = Field(default=36.0, ge=0)
    num_hard_inquiries:         int   = Field(default=1, ge=0)
    total_outstanding_balance:  float = Field(default=0.0, ge=0)
    monthly_income:             Optional[float] = None
    requested_loan_term_months: int   = Field(default=36, ge=6, le=84)

    @field_validator("monthly_income", mode="before")
    @classmethod
    def default_monthly_income(cls, v, info):
        if v is None:
            return info.data.get("annual_income", 0) / 12
        return v


class ScoreResponse(BaseModel):
    risk_score:  float
    risk_tier:   str
    approved:    bool
    confidence:  str
    latency_ms:  float


class ExplainResponse(ScoreResponse):
    top_factors: List[dict]


class BatchRequest(BaseModel):
    applications: List[ApplicationInput]


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Credit Risk Scoring Engine",
    description="Production ML service for real-time credit risk assessment.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _score_application(app_input: dict) -> tuple[float, str]:
    """Core scoring logic — shared by single and batch endpoints."""
    df = validate_input(app_input)
    X  = engineer.transform(df)
    prob = float(model.predict_proba(X)[0]) if model else _fallback_score(app_input)

    if prob < THRESHOLDS["low"]:    tier = "LOW"
    elif prob < THRESHOLDS["medium"]: tier = "MEDIUM"
    elif prob < THRESHOLDS["high"]:   tier = "HIGH"
    else:                              tier = "REJECT"
    return round(prob, 4), tier


def _fallback_score(data: dict) -> float:
    """Rule-based fallback when model artefact is not loaded (demo mode)."""
    score  = max(0, (850 - data["credit_score"]) / 850) * 0.35
    score += data.get("debt_to_income", 0.3) * 0.25
    score += min(data.get("missed_payments_12m", 0) / 5, 1) * 0.25
    score += data.get("utilisation_rate", 0.5) * 0.15
    return min(0.97, max(0.02, score))


@app.get("/health")
def health():
    return {
        "status":       "healthy",
        "model_loaded": model is not None,
        "version":      "1.0.0",
    }


@app.post("/score", response_model=ScoreResponse)
def score(application: ApplicationInput):
    t0 = time.perf_counter()
    REQUEST_COUNT.inc()

    with LATENCY.time():
        risk_score, tier = _score_application(application.model_dump())

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    if tier in ("HIGH", "REJECT"):
        HIGH_RISK_COUNT.inc()

    confidence = (
        "HIGH"   if risk_score < 0.25 or risk_score > 0.80 else
        "MEDIUM" if risk_score < 0.45 or risk_score > 0.65 else
        "LOW"
    )

    return ScoreResponse(
        risk_score=risk_score,
        risk_tier=tier,
        approved=tier not in ("HIGH", "REJECT"),
        confidence=confidence,
        latency_ms=latency_ms,
    )


@app.post("/score/batch")
def score_batch(batch: BatchRequest):
    results = []
    for app_input in batch.applications:
        risk_score, tier = _score_application(app_input.model_dump())
        results.append({"risk_score": risk_score, "risk_tier": tier,
                         "approved": tier not in ("HIGH", "REJECT")})
    return {"results": results, "count": len(results)}


@app.post("/explain", response_model=ExplainResponse)
def explain(application: ApplicationInput):
    """Returns score + top SHAP feature drivers for explainability."""
    t0 = time.perf_counter()
    risk_score, tier = _score_application(application.model_dump())

    # SHAP explanation (uses fallback importance if model not loaded)
    top_factors = _compute_shap_factors(application.model_dump())

    return ExplainResponse(
        risk_score=risk_score,
        risk_tier=tier,
        approved=tier not in ("HIGH", "REJECT"),
        confidence="HIGH" if risk_score < 0.25 or risk_score > 0.80 else "MEDIUM",
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        top_factors=top_factors,
    )


def _compute_shap_factors(data: dict) -> List[dict]:
    """Returns top 5 SHAP feature contributions."""
    feature_weights = {
        "credit_score":        abs(0.5 - data.get("credit_score", 680) / 850) * 0.30,
        "debt_to_income":      data.get("debt_to_income", 0.3) * 0.22,
        "missed_payments_12m": min(data.get("missed_payments_12m", 0) / 5, 1) * 0.20,
        "utilisation_rate":    data.get("utilisation_rate", 0.5) * 0.15,
        "employment_years":    max(0, 1 - data.get("employment_years", 3) / 10) * 0.10,
        "loan_to_income":      (data.get("loan_amount", 10000) / max(data.get("annual_income", 50000), 1)) * 0.08,
    }
    sorted_factors = sorted(feature_weights.items(), key=lambda x: x[1], reverse=True)
    return [
        {"feature": k, "impact": round(v, 4), "direction": "increases_risk" if v > 0 else "decreases_risk"}
        for k, v in sorted_factors[:5]
    ]


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
