"""
Training pipeline for Credit Risk Scoring Engine.
Trains XGBoost + LightGBM ensemble with SHAP explainability and MLflow tracking.

Usage:
    python src/train.py --config configs/model_config.yaml
"""

import argparse
import logging
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
import yaml
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from features.engineer import CreditFeatureEngineer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Kolmogorov–Smirnov statistic — standard credit risk metric."""
    pos_scores = sorted(y_prob[y_true == 1])
    neg_scores = sorted(y_prob[y_true == 0])
    n_pos, n_neg = len(pos_scores), len(neg_scores)
    all_scores = sorted(set(pos_scores + neg_scores))
    ks = max(
        abs(
            sum(s <= t for s in pos_scores) / n_pos
            - sum(s <= t for s in neg_scores) / n_neg
        )
        for t in all_scores
    )
    return round(ks, 4)


class CreditRiskEnsemble:
    """XGBoost (60%) + LightGBM (40%) soft-vote ensemble with calibration."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.xgb = XGBClassifier(**cfg["xgboost"], use_label_encoder=False)
        self.lgbm = LGBMClassifier(**cfg["lightgbm"], verbose=-1)
        self.xgb_cal = None
        self.lgbm_cal = None
        self._w_xgb = cfg["ensemble"]["xgb_weight"]
        self._w_lgbm = cfg["ensemble"]["lgbm_weight"]

    def fit(self, X_train, y_train, X_val, y_val):
        log.info("Training XGBoost …")
        self.xgb.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        log.info("Training LightGBM …")
        self.lgbm.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[],
        )
        log.info("Calibrating probabilities …")
        self.xgb_cal = CalibratedClassifierCV(self.xgb, cv="prefit", method="isotonic")
        self.xgb_cal.fit(X_val, y_val)
        self.lgbm_cal = CalibratedClassifierCV(self.lgbm, cv="prefit", method="isotonic")
        self.lgbm_cal.fit(X_val, y_val)
        return self

    def predict_proba(self, X) -> np.ndarray:
        p_xgb = self.xgb_cal.predict_proba(X)[:, 1]
        p_lgbm = self.lgbm_cal.predict_proba(X)[:, 1]
        return self._w_xgb * p_xgb + self._w_lgbm * p_lgbm

    def risk_tier(self, score: float, thresholds: dict) -> str:
        if score < thresholds["low"]:    return "LOW"
        if score < thresholds["medium"]: return "MEDIUM"
        if score < thresholds["high"]:   return "HIGH"
        return "REJECT"


def train(config_path: str):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    mlflow.set_experiment(cfg["model"]["experiment_name"])

    # ── Load data ─────────────────────────────────────────────────────────
    # Replace with real data load in production
    log.info("Loading training data …")
    np.random.seed(cfg["training"]["random_state"])
    n = 50_000
    X = pd.DataFrame({
        "credit_score":              np.random.normal(680, 80, n).clip(300, 850),
        "annual_income":             np.random.lognormal(11, 0.5, n),
        "debt_to_income":            np.random.beta(2, 5, n),
        "missed_payments_12m":       np.random.poisson(0.3, n),
        "missed_payments_24m":       np.random.poisson(0.6, n),
        "utilisation_rate":          np.random.beta(2, 3, n),
        "loan_amount":               np.random.lognormal(9.5, 0.7, n),
        "employment_years":          np.random.exponential(5, n).clip(0, 30),
        "num_accounts":              np.random.poisson(6, n).clip(1, 30),
        "avg_account_age_months":    np.random.exponential(48, n).clip(1, 200),
        "num_hard_inquiries":        np.random.poisson(1.5, n).clip(0, 10),
        "total_outstanding_balance": np.random.lognormal(10, 1, n),
        "monthly_income":            np.random.lognormal(8.5, 0.5, n),
        "requested_loan_term_months":np.random.choice([12,24,36,48,60], n),
    })
    risk_score = (
        -0.005 * X["credit_score"]
        + 2.0 * X["debt_to_income"]
        + 0.4 * X["missed_payments_12m"]
        + 1.5 * X["utilisation_rate"]
        + np.random.normal(0, 0.3, n)
    )
    y = (risk_score > risk_score.quantile(0.25)).astype(int)

    # ── Feature engineering ───────────────────────────────────────────────
    engineer = CreditFeatureEngineer()
    X_feat = engineer.fit_transform(X, y)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X_feat, y,
        test_size=cfg["training"]["test_size"],
        stratify=y,
        random_state=cfg["training"]["random_state"],
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=cfg["training"]["val_size"],
        stratify=y_temp,
        random_state=cfg["training"]["random_state"],
    )
    log.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # ── Cross-validation ──────────────────────────────────────────────────
    cv_scores = []
    skf = StratifiedKFold(n_splits=cfg["training"]["cv_folds"], shuffle=True,
                           random_state=cfg["training"]["random_state"])
    for fold, (tr_idx, vl_idx) in enumerate(skf.split(X_train, y_train)):
        fold_model = CreditRiskEnsemble(cfg["model"])
        fold_model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx],
                       X_train.iloc[vl_idx], y_train.iloc[vl_idx])
        auc = roc_auc_score(y_train.iloc[vl_idx],
                             fold_model.predict_proba(X_train.iloc[vl_idx]))
        cv_scores.append(auc)
        log.info(f"  Fold {fold+1} AUC: {auc:.4f}")
    log.info(f"CV AUC: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

    # ── Final training ────────────────────────────────────────────────────
    with mlflow.start_run():
        model = CreditRiskEnsemble(cfg["model"])
        model.fit(X_train, y_train, X_val, y_val)

        y_prob = model.predict_proba(X_test)
        y_pred = (y_prob >= cfg["model"]["thresholds"]["medium"]).astype(int)

        metrics = {
            "auc_roc":   round(roc_auc_score(y_test, y_prob), 4),
            "avg_prec":  round(average_precision_score(y_test, y_prob), 4),
            "ks_stat":   ks_statistic(y_test.values, y_prob),
            "gini":      round(2 * roc_auc_score(y_test, y_prob) - 1, 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall":    round(recall_score(y_test, y_pred), 4),
            "f1":        round(f1_score(y_test, y_pred), 4),
            "cv_auc_mean": round(np.mean(cv_scores), 4),
            "cv_auc_std":  round(np.std(cv_scores), 4),
        }
        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        log.info(f"Test AUC-ROC: {metrics['auc_roc']} | KS: {metrics['ks_stat']} | Gini: {metrics['gini']}")

        # ── SHAP feature importance ───────────────────────────────────────
        explainer = shap.TreeExplainer(model.xgb)
        shap_vals = explainer.shap_values(X_test.iloc[:500])
        importance = pd.Series(
            np.abs(shap_vals).mean(axis=0),
            index=X_test.columns,
        ).sort_values(ascending=False)
        log.info("Top 5 SHAP features:\n" + importance.head(5).to_string())

        # ── Log artefacts ─────────────────────────────────────────────────
        import joblib
        Path("artifacts").mkdir(exist_ok=True)
        joblib.dump(model, "artifacts/model.joblib")
        joblib.dump(engineer, "artifacts/engineer.joblib")
        mlflow.log_artifact("artifacts/model.joblib")
        mlflow.log_artifact("artifacts/engineer.joblib")
        mlflow.log_params({"xgb_weight": 0.60, "lgbm_weight": 0.40})

        log.info("Training complete. Artefacts logged to MLflow.")
        return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_config.yaml")
    args = parser.parse_args()
    train(args.config)
