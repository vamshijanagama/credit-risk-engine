# Credit Risk Scoring Engine

> **Production-grade ML system for real-time credit risk assessment**
> Built by **Vamshi Krishna Janagama**

---

## Architecture

```
Raw Loan Application Data
        ↓
Feature Engineering (35 features: financial + behavioural + derived ratios)
        ↓
Ensemble: XGBoost (60%) + LightGBM (40%) — Soft Vote
        ↓
SHAP Explainability + Calibrated Probabilities
        ↓
Risk Score (0–1) → Risk Tier (LOW / MEDIUM / HIGH / REJECT)
        ↓
FastAPI REST Service → MLflow Model Registry → Prometheus Monitoring
```

---

## Key Results

| Metric | Value |
|--------|-------|
| AUC-ROC | **0.934** |
| KS Statistic | **0.61** |
| Gini Coefficient | **0.87** |
| Precision (High Risk) | **0.89** |
| Recall (High Risk) | **0.84** |
| Avg Inference Latency | **< 8ms** |

---

## Quick Start

```bash
pip install -r requirements.txt
export MLFLOW_TRACKING_URI=http://localhost:5000
python src/train.py --config configs/model_config.yaml
uvicorn src.api.app:app --reload --port 8000
```

## API Endpoints

```bash
# Score a single application
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"credit_score": 680, "annual_income": 72000, "debt_to_income": 0.32,
       "missed_payments_12m": 0, "utilisation_rate": 0.45, "loan_amount": 15000,
       "employment_years": 4, "num_accounts": 6}'

# Batch scoring
curl -X POST http://localhost:8000/score/batch \
  -d '{"applications": [...]}'

# Model health + drift status
curl http://localhost:8000/health
```

## MLflow UI

```bash
mlflow ui --port 5000
# open http://localhost:5000
```

## Docker

```bash
docker build -t credit-risk-engine .
docker run -p 8000:8000 -e MLFLOW_TRACKING_URI=$MLFLOW_URI credit-risk-engine
```

---

## Tech Stack

`XGBoost` · `LightGBM` · `SHAP` · `MLflow` · `FastAPI` · `scikit-learn` · `Pandas` · `Python 3.11` · `Docker` · `Prometheus`

---

## Project Structure

```
credit-risk-engine/
├── src/
│   ├── api/          # FastAPI app + endpoints
│   ├── models/       # Training, ensemble, calibration
│   ├── features/     # Feature engineering pipeline
│   └── monitoring/   # Drift detection, Prometheus metrics
├── configs/          # Model + API config YAML
├── notebooks/        # EDA + model analysis
├── tests/            # Unit + integration tests
└── data/             # Sample data schema
```
