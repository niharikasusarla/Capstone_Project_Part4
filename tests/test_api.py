"""
API tests for the D2C Churn Scoring Service.
Run: pytest tests/test_api.py -v
"""
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

# ── shared fixtures ────────────────────────────────────────────────────────────
HIGH_RISK_PAYLOAD = {
    "recency_days": 200,
    "frequency_180d": 0,
    "monetary_180d": 0.0,
    "return_rate_180d": 0.0,
    "avg_discount_pct_180d": 0.0,
    "avg_rating_180d": 3.5,
    "category_diversity_180d": 1,
    "ticket_count_90d": 0,
    "negative_ticket_rate_90d": 0.0,
    "avg_resolution_hours_90d": 0.0,
    "days_since_signup": 400,
    "sessions_30d": 0,
    "product_views_30d": 0,
    "cart_adds_30d": 0,
    "wishlist_adds_30d": 0,
    "abandoned_carts_30d": 0,
    "email_opens_30d": 0,
    "campaign_clicks_30d": 0,
    "last_visit_days_ago": 60,
    "city_tier": "Tier 2",
    "age_group": "25-34",
    "acquisition_channel": "Instagram",
    "loyalty_tier": "Unknown",
    "preferred_category": "Skin Care",
    "marketing_consent": "Yes",
}

LOW_RISK_PAYLOAD = {
    "recency_days": 5,
    "frequency_180d": 6,
    "monetary_180d": 4500.0,
    "return_rate_180d": 0.0,
    "avg_discount_pct_180d": 0.10,
    "avg_rating_180d": 4.8,
    "category_diversity_180d": 4,
    "ticket_count_90d": 0,
    "negative_ticket_rate_90d": 0.0,
    "avg_resolution_hours_90d": 0.0,
    "days_since_signup": 600,
    "sessions_30d": 12,
    "product_views_30d": 30,
    "cart_adds_30d": 8,
    "wishlist_adds_30d": 5,
    "abandoned_carts_30d": 1,
    "email_opens_30d": 6,
    "campaign_clicks_30d": 3,
    "last_visit_days_ago": 2,
    "city_tier": "Tier 1",
    "age_group": "25-34",
    "acquisition_channel": "Google Search",
    "loyalty_tier": "Gold",
    "preferred_category": "Skin Care",
    "marketing_consent": "Yes",
}

# ── Test 1: Health check ───────────────────────────────────────────────────────
def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "model" in body
    assert "threshold" in body
    assert "n_features" in body
    assert isinstance(body["threshold"], float)
    assert body["n_features"] > 0

# ── Test 2: Predict — response structure ──────────────────────────────────────
def test_predict_response_structure():
    response = client.post("/predict", json=LOW_RISK_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert "churn_probability"  in body
    assert "predicted_class"    in body
    assert "risk_level"         in body
    assert "risk_explanation"   in body
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["predicted_class"] in (0, 1)
    assert body["risk_level"] in ("low", "medium", "high")
    assert len(body["risk_explanation"]) > 0

# ── Test 3: High-risk customer scores above threshold ─────────────────────────
def test_high_risk_customer_predicts_churn():
    response = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] == 1
    assert body["churn_probability"] >= 0.5
    assert body["risk_level"] in ("medium", "high")

# ── Test 4: Low-risk customer scores below threshold ──────────────────────────
def test_low_risk_customer_predicts_no_churn():
    response = client.post("/predict", json=LOW_RISK_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] == 0
    assert body["churn_probability"] < 0.5
    assert body["risk_level"] == "low"

# ── Test 5: Input validation — recency_days out of range ─────────────────────
def test_invalid_recency_days_rejected():
    bad_payload = LOW_RISK_PAYLOAD.copy()
    bad_payload["recency_days"] = -5
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422

# ── Test 6: Input validation — invalid city_tier ─────────────────────────────
def test_invalid_city_tier_rejected():
    bad_payload = LOW_RISK_PAYLOAD.copy()
    bad_payload["city_tier"] = "Tier 99"
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422

# ── Test 7: Input validation — missing required field ────────────────────────
def test_missing_required_field_rejected():
    bad_payload = LOW_RISK_PAYLOAD.copy()
    del bad_payload["recency_days"]
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422

# ── Test 8: Input validation — invalid marketing_consent ─────────────────────
def test_invalid_marketing_consent_rejected():
    bad_payload = LOW_RISK_PAYLOAD.copy()
    bad_payload["marketing_consent"] = "Maybe"
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422

# ── Test 9: Batch predict — returns correct count ────────────────────────────
def test_batch_predict_returns_all_results():
    batch = {"customers": [LOW_RISK_PAYLOAD, HIGH_RISK_PAYLOAD, LOW_RISK_PAYLOAD]}
    response = client.post("/batch_predict", json=batch)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert len(body["predictions"]) == 3
    for pred in body["predictions"]:
        assert 0.0 <= pred["churn_probability"] <= 1.0
        assert pred["predicted_class"] in (0, 1)
        assert pred["risk_level"] in ("low", "medium", "high")

# ── Test 10: Batch predict — high and low risk are distinguished ──────────────
def test_batch_predict_distinguishes_risk_levels():
    batch = {"customers": [LOW_RISK_PAYLOAD, HIGH_RISK_PAYLOAD]}
    response = client.post("/batch_predict", json=batch)
    assert response.status_code == 200
    preds = response.json()["predictions"]
    low_prob  = preds[0]["churn_probability"]
    high_prob = preds[1]["churn_probability"]
    assert high_prob > low_prob, (
        f"High-risk customer ({high_prob:.3f}) should score higher than low-risk ({low_prob:.3f})"
    )

# ── Test 11: Batch predict — empty list rejected ─────────────────────────────
def test_batch_predict_empty_list_rejected():
    response = client.post("/batch_predict", json={"customers": []})
    assert response.status_code == 422

# ── Test 12: Predict — probability is a valid float ──────────────────────────
def test_probability_is_float_in_range():
    response = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    body = response.json()
    prob = body["churn_probability"]
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0

# ── Test 13: Risk explanation is non-empty string ────────────────────────────
def test_risk_explanation_is_non_empty():
    for payload in [LOW_RISK_PAYLOAD, HIGH_RISK_PAYLOAD]:
        response = client.post("/predict", json=payload)
        body = response.json()
        assert isinstance(body["risk_explanation"], str)
        assert len(body["risk_explanation"]) >= 10
