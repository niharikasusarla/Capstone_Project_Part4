# Part 4: FastAPI Churn Scoring Service

**D2C Customer Churn Intelligence — Capstone Project**  
**Model:** Random Forest Classifier | **Threshold:** 0.443 | **Test AUC-ROC:** 0.886

A production-ready REST API that scores customer churn risk for internal CRM use.

---

## Project Overview

This service loads a trained churn prediction model and exposes three endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | API status and model metadata |
| `/predict` | POST | Score one customer |
| `/batch_predict` | POST | Score up to 500 customers |

Each prediction returns:
- `churn_probability` — model score between 0 and 1
- `predicted_class` — 1 (likely churn) or 0 (likely stay)
- `risk_level` — `high` (≥0.70) / `medium` (0.40–0.70) / `low` (<0.40)
- `risk_explanation` — plain-language summary of the top risk drivers

---

## Repository Structure

```
capstone-part4-api/
├── app/
│   ├── __init__.py
│   └── main.py          # FastAPI application
├── tests/
│   ├── __init__.py
│   └── test_api.py      # 13 API tests (all passing)
├── model.pkl            # Trained Random Forest + encoders + threshold
├── train_model.py       # Script to retrain model from raw data
├── monitoring_plan.md   # Drift, accuracy, business outcome, responsible-use plan
├── Dockerfile           # Docker setup
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Model

`model.pkl` is included in this repository. To retrain from raw data:

```bash
# Place dataset at: ../Datasets/d2c churn data package-.../d2c churn data package/
python train_model.py
```

### 3. Run the API

```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`  
Interactive docs: `http://localhost:8000/docs`

### 4. Run with Docker (optional)

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

### 5. Run tests

```bash
pytest tests/test_api.py -v
```

Expected: **13 passed**

---

## Endpoint Details

### GET /health

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "ok",
  "model": "RandomForestClassifier",
  "threshold": 0.4433,
  "n_features": 25
}
```

---

### POST /predict

Score a single customer. All numeric fields must be non-negative; categorical fields must match the allowed values listed below.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "recency_days": 120,
    "frequency_180d": 1,
    "monetary_180d": 850.0,
    "return_rate_180d": 0.0,
    "avg_discount_pct_180d": 0.25,
    "avg_rating_180d": 3.5,
    "category_diversity_180d": 1,
    "ticket_count_90d": 2,
    "negative_ticket_rate_90d": 0.5,
    "avg_resolution_hours_90d": 18.0,
    "days_since_signup": 300,
    "sessions_30d": 2,
    "product_views_30d": 5,
    "cart_adds_30d": 1,
    "wishlist_adds_30d": 0,
    "abandoned_carts_30d": 1,
    "email_opens_30d": 1,
    "campaign_clicks_30d": 0,
    "last_visit_days_ago": 25,
    "city_tier": "Tier 2",
    "age_group": "25-34",
    "acquisition_channel": "Instagram",
    "loyalty_tier": "Unknown",
    "preferred_category": "Skin Care",
    "marketing_consent": "Yes"
  }'
```

**Response:**
```json
{
  "churn_probability": 0.7821,
  "predicted_class": 1,
  "risk_level": "high",
  "risk_explanation": "Risk factors: no purchase in 120 days; very low recent web activity; 2 support tickets in 90 days."
}
```

---

### POST /batch_predict

Score multiple customers in one call (max 500).

```bash
curl -X POST http://localhost:8000/batch_predict \
  -H "Content-Type: application/json" \
  -d '{
    "customers": [
      {
        "recency_days": 5, "frequency_180d": 6, "monetary_180d": 4500.0,
        "return_rate_180d": 0.0, "avg_discount_pct_180d": 0.10,
        "avg_rating_180d": 4.8, "category_diversity_180d": 4,
        "ticket_count_90d": 0, "negative_ticket_rate_90d": 0.0,
        "avg_resolution_hours_90d": 0.0, "days_since_signup": 600,
        "sessions_30d": 12, "product_views_30d": 30, "cart_adds_30d": 8,
        "wishlist_adds_30d": 5, "abandoned_carts_30d": 1,
        "email_opens_30d": 6, "campaign_clicks_30d": 3,
        "last_visit_days_ago": 2, "city_tier": "Tier 1",
        "age_group": "25-34", "acquisition_channel": "Google Search",
        "loyalty_tier": "Gold", "preferred_category": "Skin Care",
        "marketing_consent": "Yes"
      },
      {
        "recency_days": 200, "frequency_180d": 0, "monetary_180d": 0.0,
        "return_rate_180d": 0.0, "avg_discount_pct_180d": 0.0,
        "avg_rating_180d": 3.5, "category_diversity_180d": 1,
        "ticket_count_90d": 0, "negative_ticket_rate_90d": 0.0,
        "avg_resolution_hours_90d": 0.0, "days_since_signup": 400,
        "sessions_30d": 0, "product_views_30d": 0, "cart_adds_30d": 0,
        "wishlist_adds_30d": 0, "abandoned_carts_30d": 0,
        "email_opens_30d": 0, "campaign_clicks_30d": 0,
        "last_visit_days_ago": 60, "city_tier": "Tier 2",
        "age_group": "25-34", "acquisition_channel": "Instagram",
        "loyalty_tier": "Unknown", "preferred_category": "Skin Care",
        "marketing_consent": "Yes"
      }
    ]
  }'
```

**Response:**
```json
{
  "total": 2,
  "predictions": [
    {
      "churn_probability": 0.0823,
      "predicted_class": 0,
      "risk_level": "low",
      "risk_explanation": "Risk factors: strong recent purchase and engagement history."
    },
    {
      "churn_probability": 0.9281,
      "predicted_class": 1,
      "risk_level": "high",
      "risk_explanation": "Risk factors: no purchase in 200 days; zero orders in 180 days; very low recent web activity."
    }
  ]
}
```

---

## Input Field Reference

| Field | Type | Required | Allowed Values / Range |
|---|---|---|---|
| `recency_days` | int | Yes | 0–3000 |
| `frequency_180d` | int | Yes | 0–100 |
| `monetary_180d` | float | Yes | ≥ 0 |
| `return_rate_180d` | float | No (default 0) | 0.0–1.0 |
| `avg_discount_pct_180d` | float | No (default 0) | 0.0–1.0 |
| `avg_rating_180d` | float | No (default 3.5) | 1.0–5.0 |
| `category_diversity_180d` | int | No (default 1) | 0–10 |
| `ticket_count_90d` | int | No (default 0) | 0–50 |
| `negative_ticket_rate_90d` | float | No (default 0) | 0.0–1.0 |
| `avg_resolution_hours_90d` | float | No (default 0) | 0.0–200.0 |
| `days_since_signup` | int | Yes | 0–3000 |
| `sessions_30d` | int | No (default 0) | 0–500 |
| `product_views_30d` | int | No (default 0) | 0–500 |
| `cart_adds_30d` | int | No (default 0) | 0–200 |
| `wishlist_adds_30d` | int | No (default 0) | 0–200 |
| `abandoned_carts_30d` | int | No (default 0) | 0–200 |
| `email_opens_30d` | int | No (default 0) | 0–200 |
| `campaign_clicks_30d` | int | No (default 0) | 0–200 |
| `last_visit_days_ago` | int | No (default 30) | 0–3000 |
| `city_tier` | str | No | `Tier 1`, `Tier 2`, `Tier 3` |
| `age_group` | str | No | `18-24`, `25-34`, `35-44`, `45+` |
| `acquisition_channel` | str | No | `Google Search`, `Instagram`, `Influencer`, `Referral`, `Marketplace`, `Organic` |
| `loyalty_tier` | str | No | `Silver`, `Gold`, `Platinum`, `Unknown` |
| `preferred_category` | str | No | `Skin Care`, `Hair Care`, `Makeup`, `Fragrance`, `Wellness`, `Baby Care` |
| `marketing_consent` | str | No | `Yes`, `No` |

---

## Test Execution

```bash
pytest tests/test_api.py -v
```

**Test coverage (13 tests):**
- Health check response structure
- Predict response structure and field types
- High-risk customer scores above threshold
- Low-risk customer scores below threshold
- Input validation: out-of-range recency, invalid city_tier, missing required field, invalid consent
- Batch predict: correct count, risk level differentiation, empty list rejection
- Probability range validity
- Risk explanation non-empty

---

## Model & Data Notes

- **Model:** `model.pkl` contains the trained `RandomForestClassifier`, label encoders, feature list, and threshold (0.443)
- **Features:** 25 features derived from RFM, web activity, support tickets, and demographics — all pre-snapshot safe
- **Threshold:** 0.443 (recall-biased; missing a churner costs ~50x more than a false alarm)
- **Dataset:** Uses `rfm_modeling_snapshot.csv` from the D2C churn data package
- **Leakage:** No post-snapshot features used; all inputs represent state as of 2025-09-30

See [`monitoring_plan.md`](monitoring_plan.md) for post-deployment monitoring and responsible-use guidelines.
