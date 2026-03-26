"""Unit tests for Credit Risk Scoring Engine."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from features.engineer import CreditFeatureEngineer, validate_input
from monitoring.drift import population_stability_index, ks_test, DriftMonitor
from api.app import app

client = TestClient(app)

SAMPLE_APPLICATION = {
    "credit_score": 720,
    "annual_income": 85000,
    "debt_to_income": 0.28,
    "missed_payments_12m": 0,
    "utilisation_rate": 0.32,
    "loan_amount": 18000,
    "employment_years": 5,
    "num_accounts": 7,
}


# ── Feature Engineering Tests ─────────────────────────────────────────────────
class TestFeatureEngineer:
    def test_transform_produces_correct_shape(self):
        df = validate_input(SAMPLE_APPLICATION)
        eng = CreditFeatureEngineer()
        eng.fit(df)
        result = eng.transform(df)
        assert result.shape[1] == 20  # 14 numeric + 6 derived

    def test_no_nulls_in_output(self):
        df = validate_input(SAMPLE_APPLICATION)
        eng = CreditFeatureEngineer()
        eng.fit(df)
        result = eng.transform(df)
        assert result.isnull().sum().sum() == 0

    def test_loan_to_income_ratio_correct(self):
        df = validate_input(SAMPLE_APPLICATION)
        eng = CreditFeatureEngineer()
        eng.fit(df)
        result = eng.transform(df)
        expected = 18000 / 85000
        assert abs(result["loan_to_income_ratio"].iloc[0] - expected) < 0.001

    def test_payment_history_score_range(self):
        df = validate_input(SAMPLE_APPLICATION)
        eng = CreditFeatureEngineer()
        eng.fit(df)
        result = eng.transform(df)
        score = result["payment_history_score"].iloc[0]
        assert 0 <= score <= 100

    def test_missing_required_field_raises(self):
        incomplete = {"credit_score": 700}
        with pytest.raises(ValueError, match="Missing required fields"):
            validate_input(incomplete)


# ── Drift Monitoring Tests ────────────────────────────────────────────────────
class TestDriftMonitor:
    def test_psi_same_distribution_near_zero(self):
        ref = np.random.beta(2, 5, 1000)
        psi = population_stability_index(ref, ref)
        assert psi < 0.05

    def test_psi_different_distributions_high(self):
        ref  = np.random.beta(2, 5, 1000)
        curr = np.random.beta(5, 2, 1000)   # reversed — very different
        psi  = population_stability_index(ref, curr)
        assert psi > 0.25

    def test_ks_identical_distributions(self):
        ref = np.random.normal(0.4, 0.1, 1000)
        stat, p = ks_test(ref, ref)
        assert p > 0.05   # same distribution, high p-value

    def test_monitor_detects_shift(self):
        ref     = np.random.beta(2, 5, 1000)
        shifted = np.random.beta(5, 2, 1000)
        monitor = DriftMonitor(ref)
        result  = monitor.check(shifted)
        assert result["status"] == "RETRAIN_REQUIRED"

    def test_monitor_ok_on_stable_data(self):
        ref     = np.random.beta(2, 5, 2000)
        current = np.random.beta(2, 5, 500)   # same dist, smaller sample
        monitor = DriftMonitor(ref)
        result  = monitor.check(current)
        assert result["status"] in ("OK", "MONITOR_CLOSELY")


# ── API Tests ─────────────────────────────────────────────────────────────────
class TestAPI:
    def test_health_endpoint(self):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "healthy"

    def test_score_returns_valid_tier(self):
        r = client.post("/score", json=SAMPLE_APPLICATION)
        assert r.status_code == 200
        data = r.json()
        assert data["risk_tier"] in ("LOW", "MEDIUM", "HIGH", "REJECT")
        assert 0 <= data["risk_score"] <= 1

    def test_score_low_risk_application(self):
        low_risk = {**SAMPLE_APPLICATION, "credit_score": 820,
                    "debt_to_income": 0.10, "missed_payments_12m": 0,
                    "utilisation_rate": 0.10}
        r = client.post("/score", json=low_risk)
        assert r.json()["approved"] is True

    def test_score_high_risk_application(self):
        high_risk = {**SAMPLE_APPLICATION, "credit_score": 380,
                     "debt_to_income": 0.95, "missed_payments_12m": 5,
                     "utilisation_rate": 0.98}
        r = client.post("/score", json=high_risk)
        assert r.json()["risk_tier"] in ("HIGH", "REJECT")

    def test_explain_returns_factors(self):
        r = client.post("/explain", json=SAMPLE_APPLICATION)
        assert r.status_code == 200
        assert "top_factors" in r.json()
        assert len(r.json()["top_factors"]) == 5

    def test_invalid_credit_score_rejected(self):
        bad = {**SAMPLE_APPLICATION, "credit_score": 1200}
        r = client.post("/score", json=bad)
        assert r.status_code == 422   # Pydantic validation error
