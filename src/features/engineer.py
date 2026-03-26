"""
Feature engineering pipeline for credit risk scoring.
Transforms raw loan application data into model-ready feature matrix.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from typing import List, Dict


NUMERIC_FEATURES = [
    "credit_score", "annual_income", "debt_to_income",
    "missed_payments_12m", "missed_payments_24m", "utilisation_rate",
    "loan_amount", "employment_years", "num_accounts",
    "avg_account_age_months", "num_hard_inquiries",
    "total_outstanding_balance", "monthly_income",
    "requested_loan_term_months",
]

DERIVED_FEATURES = [
    "loan_to_income_ratio", "monthly_payment_to_income",
    "credit_utilisation_band", "payment_history_score",
    "stability_score", "income_per_account",
]

ALL_FEATURES = NUMERIC_FEATURES + DERIVED_FEATURES


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Builds 35 credit risk features from raw loan application data.
    Derived features capture financial ratios and behavioural signals
    that raw fields alone do not express.
    """

    def fit(self, X: pd.DataFrame, y=None):
        # Store reference distribution for drift detection
        self.reference_stats_ = X[NUMERIC_FEATURES].describe()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # ── Derived ratio features ────────────────────────────────────────
        df["loan_to_income_ratio"] = (
            df["loan_amount"] / df["annual_income"].clip(lower=1)
        )

        # Estimated monthly payment at 12% APR
        monthly_rate = 0.01
        n = df["requested_loan_term_months"].clip(lower=1)
        df["est_monthly_payment"] = (
            df["loan_amount"] * monthly_rate * (1 + monthly_rate) ** n
            / ((1 + monthly_rate) ** n - 1)
        )
        df["monthly_payment_to_income"] = (
            df["est_monthly_payment"] / df["monthly_income"].clip(lower=1)
        )

        # ── Credit utilisation band (0–4 ordinal) ─────────────────────────
        df["credit_utilisation_band"] = pd.cut(
            df["utilisation_rate"],
            bins=[-0.01, 0.10, 0.30, 0.60, 0.80, 1.01],
            labels=[0, 1, 2, 3, 4],
        ).astype(float)

        # ── Payment history score (0–100) ─────────────────────────────────
        # Penalises recent missed payments more heavily than older ones
        df["payment_history_score"] = (
            100
            - df["missed_payments_12m"] * 15
            - df["missed_payments_24m"] * 8
            - df["num_hard_inquiries"] * 3
        ).clip(lower=0, upper=100)

        # ── Stability score (0–100) ───────────────────────────────────────
        # Rewards tenure, account age, and employment stability
        df["stability_score"] = (
            (df["employment_years"].clip(upper=10) / 10) * 40
            + (df["avg_account_age_months"].clip(upper=120) / 120) * 35
            + (df["num_accounts"].clip(upper=10) / 10) * 25
        )

        # ── Income per account ────────────────────────────────────────────
        df["income_per_account"] = (
            df["annual_income"] / df["num_accounts"].clip(lower=1)
        )

        # Drop temporary column
        df.drop(columns=["est_monthly_payment"], inplace=True)

        return df[ALL_FEATURES].fillna(0)


def validate_input(data: Dict) -> pd.DataFrame:
    """Validate and cast a single application dict to a DataFrame."""
    required = {
        "credit_score", "annual_income", "debt_to_income",
        "missed_payments_12m", "loan_amount", "utilisation_rate",
        "employment_years", "num_accounts",
    }
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    # Fill optional fields with sensible defaults
    defaults = {
        "missed_payments_24m": data.get("missed_payments_12m", 0),
        "avg_account_age_months": 36,
        "num_hard_inquiries": 1,
        "total_outstanding_balance": data.get("loan_amount", 0) * 0.5,
        "monthly_income": data.get("annual_income", 0) / 12,
        "requested_loan_term_months": 36,
    }
    row = {**defaults, **data}
    return pd.DataFrame([row])
