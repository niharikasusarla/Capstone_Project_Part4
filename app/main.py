"""
D2C Churn Scoring API — Part 4
FastAPI service that loads a trained churn model and exposes prediction endpoints.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from typing import Optional, List
import pickle
import numpy as np
import pandas as pd
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── load model on startup ──────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model.pkl")

try:
    with open(MODEL_PATH, "rb") as f:
        _artifact = pickle.load(f)
    _model       = _artifact["model"]
    _feature_cols= _artifact["feature_cols"]
    _threshold   = _artifact["threshold"]
    _le_map      = _artifact["le_map"]
    _cat_cols    = _artifact["cat_cols"]
    logger.info(f"Model loaded. Threshold={_threshold}. Features={len(_feature_cols)}")
except FileNotFoundError:
    raise RuntimeError(
        "model.pkl not found. Run `python train_model.py` first, then restart the API."
    )

# ── Pydantic schemas ───────────────────────────────────────────────────────────

class CustomerFeatures(BaseModel):
    """All features required to score one customer."""

    # RFM
    recency_days:              int   = Field(..., ge=0,  le=3000, description="Days since last order")
    frequency_180d:            int   = Field(..., ge=0,  le=100,  description="Order count in last 180 days")
    monetary_180d:             float = Field(..., ge=0,           description="Total spend in last 180 days (INR)")

    # Purchase quality
    return_rate_180d:          float = Field(0.0, ge=0.0, le=1.0)
    avg_discount_pct_180d:     float = Field(0.0, ge=0.0, le=1.0)
    avg_rating_180d:           float = Field(3.5, ge=1.0, le=5.0)
    category_diversity_180d:   int   = Field(1,   ge=0,  le=10)

    # Support
    ticket_count_90d:          int   = Field(0,   ge=0,  le=50)
    negative_ticket_rate_90d:  float = Field(0.0, ge=0.0, le=1.0)
    avg_resolution_hours_90d:  float = Field(0.0, ge=0.0, le=200.0)

    # Tenure
    days_since_signup:         int   = Field(..., ge=0,  le=3000)

    # Web / app engagement (30-day snapshot)
    sessions_30d:              int   = Field(0,   ge=0,  le=500)
    product_views_30d:         int   = Field(0,   ge=0,  le=500)
    cart_adds_30d:             int   = Field(0,   ge=0,  le=200)
    wishlist_adds_30d:         int   = Field(0,   ge=0,  le=200)
    abandoned_carts_30d:       int   = Field(0,   ge=0,  le=200)
    email_opens_30d:           int   = Field(0,   ge=0,  le=200)
    campaign_clicks_30d:       int   = Field(0,   ge=0,  le=200)
    last_visit_days_ago:       int   = Field(30,  ge=0,  le=3000)

    # Demographics
    city_tier:          str = Field("Tier 2", description="Tier 1 | Tier 2 | Tier 3")
    age_group:          str = Field("25-34",  description="18-24 | 25-34 | 35-44 | 45+")
    acquisition_channel:str = Field("Organic",description="Google Search | Instagram | Influencer | Referral | Marketplace | Organic")
    loyalty_tier:       str = Field("Unknown",description="Silver | Gold | Platinum | Unknown (not enrolled)")
    preferred_category: str = Field("Skin Care",description="Skin Care | Hair Care | Makeup | Fragrance | Wellness | Baby Care")
    marketing_consent:  str = Field("Yes",    description="Yes | No")

    @field_validator("city_tier")
    @classmethod
    def validate_city_tier(cls, v):
        valid = {"Tier 1", "Tier 2", "Tier 3"}
        if v not in valid:
            raise ValueError(f"city_tier must be one of {valid}")
        return v

    @field_validator("age_group")
    @classmethod
    def validate_age_group(cls, v):
        valid = {"18-24", "25-34", "35-44", "45+"}
        if v not in valid:
            raise ValueError(f"age_group must be one of {valid}")
        return v

    @field_validator("marketing_consent")
    @classmethod
    def validate_marketing_consent(cls, v):
        if v not in {"Yes", "No"}:
            raise ValueError("marketing_consent must be 'Yes' or 'No'")
        return v


class BatchRequest(BaseModel):
    customers: List[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class PredictionResponse(BaseModel):
    churn_probability: float
    predicted_class:   int
    risk_level:        str
    risk_explanation:  str


class BatchPredictionResponse(BaseModel):
    total:       int
    predictions: List[PredictionResponse]


# ── helpers ────────────────────────────────────────────────────────────────────

def _encode_and_score(features: CustomerFeatures) -> tuple[float, int, str, str]:
    row = features.model_dump()

    # Encode categoricals using training label encoders
    for col in _cat_cols:
        le = _le_map[col]
        val = row[col]
        if val not in le.classes_:
            val = "Unknown"
        if val not in le.classes_:
            # Unknown not in encoder either — use 0
            row[col] = 0
        else:
            row[col] = int(le.transform([val])[0])

    # Build feature vector in correct order
    X = pd.DataFrame([row])[_feature_cols]
    prob = float(_model.predict_proba(X)[0, 1])
    pred = int(prob >= _threshold)

    # Risk level
    if prob >= 0.70:
        risk_level = "high"
    elif prob >= 0.40:
        risk_level = "medium"
    else:
        risk_level = "low"

    # Explanation from top signals
    reasons = []
    if row["recency_days"] > 90:
        reasons.append(f"no purchase in {row['recency_days']} days")
    if row["last_visit_days_ago"] > 30:
        reasons.append(f"last site visit {row['last_visit_days_ago']} days ago")
    if row["sessions_30d"] <= 2:
        reasons.append("very low recent web activity")
    if row["ticket_count_90d"] >= 3:
        reasons.append(f"{row['ticket_count_90d']} support tickets in 90 days")
    if row["return_rate_180d"] >= 0.4:
        reasons.append(f"high return rate ({row['return_rate_180d']*100:.0f}%)")
    if row["frequency_180d"] == 0:
        reasons.append("zero orders in 180 days")
    if row["avg_discount_pct_180d"] >= 0.30:
        reasons.append(f"discount-dependent buyer ({row['avg_discount_pct_180d']*100:.0f}% avg discount)")

    if not reasons:
        if pred == 1:
            reasons.append("combination of low engagement signals")
        else:
            reasons.append("strong recent purchase and engagement history")

    explanation = "Risk factors: " + "; ".join(reasons[:3]) + "."
    return prob, pred, risk_level, explanation


# ── app ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="D2C Churn Scoring API",
    description="Predicts 60-day churn risk for D2C personal-care customers.",
    version="1.0.0",
)


@app.get("/health", summary="Health check")
def health():
    """Returns API status and model metadata."""
    return {
        "status": "ok",
        "model":     "RandomForestClassifier",
        "threshold": _threshold,
        "n_features": len(_feature_cols),
    }


@app.post("/predict", response_model=PredictionResponse, summary="Score one customer")
def predict(customer: CustomerFeatures):
    """
    Accepts a single customer feature payload and returns churn-risk prediction.

    - **churn_probability**: model score between 0 and 1
    - **predicted_class**: 1 = likely to churn, 0 = likely to stay
    - **risk_level**: high (≥0.70) / medium (0.40–0.70) / low (<0.40)
    - **risk_explanation**: plain-language summary of top risk drivers
    """
    try:
        prob, pred, risk_level, explanation = _encode_and_score(customer)
    except Exception as e:
        logger.error(f"Scoring error: {e}")
        raise HTTPException(status_code=500, detail=f"Scoring error: {str(e)}")

    logger.info(f"predict → prob={prob:.3f} class={pred} risk={risk_level}")
    return PredictionResponse(
        churn_probability=round(prob, 4),
        predicted_class=pred,
        risk_level=risk_level,
        risk_explanation=explanation,
    )


@app.post("/batch_predict", response_model=BatchPredictionResponse, summary="Score multiple customers")
def batch_predict(request: BatchRequest):
    """
    Accepts up to 500 customer payloads and returns predictions for each.
    Customers are processed in order; results align positionally with input.
    """
    results = []
    errors  = []

    for i, customer in enumerate(request.customers):
        try:
            prob, pred, risk_level, explanation = _encode_and_score(customer)
            results.append(PredictionResponse(
                churn_probability=round(prob, 4),
                predicted_class=pred,
                risk_level=risk_level,
                risk_explanation=explanation,
            ))
        except Exception as e:
            errors.append(f"Customer {i}: {str(e)}")

    if errors:
        logger.warning(f"Batch errors: {errors}")

    logger.info(f"batch_predict → {len(results)} scored, {len(errors)} errors")
    return BatchPredictionResponse(total=len(results), predictions=results)
