# Monitoring Plan — D2C Churn Scoring API

**Service:** D2C Churn Scoring API v1.0  
**Model:** Random Forest Classifier | Threshold: 0.443  
**Snapshot date:** 2025-09-30 | Expected retraining cadence: every 90 days

---

## 1. API Health Monitoring

| Signal | Tool | Alert Condition | Response |
|---|---|---|---|
| HTTP 5xx error rate | API gateway / server logs | > 1% of requests in 5 min | Page on-call engineer; check model.pkl load status |
| Response latency (p95) | Server metrics | > 500ms | Investigate memory/CPU; consider model compression |
| Request volume anomaly | API gateway | Drop > 50% vs 7-day baseline | Check CRM integration; confirm API is being called |
| `/health` endpoint failure | Uptime monitor (ping every 60s) | Any failure | Immediate restart + alert |

### Key logs to emit per request
```
INFO  predict  → customer_id=CUST01234 prob=0.742 class=1 risk=high latency=34ms
INFO  batch    → n=50 scored n_errors=0 latency=210ms
ERROR scoring  → customer_id=CUST99999 error="feature encoding failed: unknown category"
```

---

## 2. Data Drift Monitoring

Model performance depends on customer behaviour patterns matching those seen in training (data up to 2025-09-30). If customer behaviour shifts, the model's predictions become less reliable.

### Features to monitor for drift

| Feature | Monitoring metric | PSI alert threshold | Check frequency |
|---|---|---|---|
| `recency_days` | Mean, P50, P90 | PSI > 0.2 | Weekly |
| `sessions_30d` | Mean, P50 | PSI > 0.2 | Weekly |
| `monetary_180d` | Mean, P75 | PSI > 0.15 | Weekly |
| `frequency_180d` | Mean | PSI > 0.2 | Weekly |
| `avg_discount_pct_180d` | Mean | PSI > 0.15 | Monthly |
| `ticket_count_90d` | Mean | PSI > 0.25 | Monthly |

**Population Stability Index (PSI):**
- PSI < 0.1 → No action needed
- 0.1 ≤ PSI < 0.2 → Monitor more closely, investigate cause
- PSI ≥ 0.2 → Trigger retraining evaluation

### Categorical drift
Track distribution shifts in `city_tier`, `acquisition_channel`, `loyalty_tier` monthly. If a new acquisition channel is launched (e.g., YouTube) that wasn't in training data, flag immediately — the model will default to the "Unknown" encoding for unknown categories.

---

## 3. Prediction Distribution Monitoring

Track the distribution of churn scores returned by the API across all scored customers each week.

| Metric | Baseline (from training) | Alert threshold |
|---|---|---|
| Mean churn probability | ~0.47 | Shift > ±0.07 |
| % predicted churn (class=1) | ~50% | Shift > ±10 pp |
| % high-risk (prob ≥ 0.70) | ~30% | Shift > ±10 pp |
| % low-risk (prob < 0.40) | ~30% | Shift > ±10 pp |

A sudden spike in predicted churn (e.g., mean prob jumps from 0.47 → 0.60) may indicate:
- A real seasonal churn wave → expected; monitor and prepare retention campaigns
- A data pipeline issue (e.g., sessions_30d defaulting to 0 for all customers) → bug, not churn

---

## 4. Business Outcome Monitoring

Every 60 days, compare model predictions against ground truth purchase behaviour.

| Metric | Target | How to compute |
|---|---|---|
| Precision on churn class | ≥ 0.75 | Flagged churners who actually churned / all flagged |
| Recall on churn class | ≥ 0.80 | Churners caught / all churners |
| F1 score | ≥ 0.77 | Harmonic mean of precision and recall |
| Revenue recovered | ≥ 10% of at-risk revenue | Churners who received intervention and converted back |
| Discount ROI | Positive | Revenue from recovered churners − campaign cost |

**Business outcome dashboard (suggested):**
- Customers flagged as high-risk this week: N
- Of those, how many received a retention campaign: X
- Of those, how many purchased within 60 days: Y (recovery rate = Y/X)
- Revenue recovered: Y × avg order value

---

## 5. Model Accuracy Degradation (Calibration)

Check every 60 days using a cohort scored 60 days prior:

```
Cohort: customers scored on date D
Actual churn: customers with no purchase between D and D+60

Expected calibration:
  Customers with prob 0.7–0.8 → ~75% should actually churn
  Customers with prob 0.3–0.4 → ~35% should actually churn
```

If actual churn rates deviate > 15 pp from expected at any score band, the model is miscalibrated and retraining is required.

---

## 6. Retraining Triggers

Retrain the model when **any one** of the following is true:

| Trigger | Condition |
|---|---|
| Time-based | More than 90 days since last training run |
| Accuracy degradation | Test-set F1 drops below 0.75 on a new labelled cohort |
| Drift | PSI > 0.2 on `recency_days` or `sessions_30d` |
| Business event | Major new product category launched; new acquisition channel scaled up |
| Schema change | New features available in the CRM data pipeline |
| Seasonal | After major retail seasons (post-Diwali, post-New Year) when churn patterns shift |

### Retraining process
1. Pull updated `rfm_modeling_snapshot.csv` as of new snapshot date
2. Run `python train_model.py` (or the equivalent notebook)
3. Validate on held-out test set: F1 ≥ 0.77, AUC ≥ 0.85
4. Shadow-deploy new model alongside old; compare score distributions for 7 days
5. Full cutover; retire old model.pkl

---

## 7. Responsible Use Note

### How the retention team SHOULD use this API

- Use churn scores as **one input** among several when deciding who receives a retention campaign
- Combine the model score with **segment context** (from Part 2 RFM segmentation) before choosing the action — a high-risk Champion gets a VIP gesture, not a discount
- Use `/batch_predict` to score the full active customer base weekly; sort by `churn_probability` descending to build the outreach priority queue
- Treat `risk_explanation` as a conversation starter for support agents, not a definitive diagnosis
- For High-Value Unhappy customers (high complaints + high churn score), resolve the support issue **before** sending a commercial offer

### How the retention team SHOULD NOT use this API

- **Do not** auto-send discounts to every customer with `predicted_class = 1` without human review — this trains customers to expect discounts and erodes full-price margins
- **Do not** use the score as the only reason to permanently suppress a customer from all communications — a score is probabilistic, not certain
- **Do not** share raw churn scores or `risk_explanation` strings directly with customers — the language is internal and may cause unnecessary concern or mistrust
- **Do not** apply campaigns to customers with `marketing_consent = No` regardless of their churn score
- **Do not** rely on this model for customers who signed up fewer than 30 days ago — insufficient history makes predictions unreliable
- **Do not** treat False Negatives (customers the model scores as safe but who churn) as model failures requiring escalation for every case — some churn is unobservable and irreducible

### Fairness and bias note

The model includes `city_tier` and `age_group` as features. Before any segment-specific retention policy is implemented (e.g., "only target Tier 1 customers"), the team should verify that customers across all tiers and age groups are being treated equitably and that the model is not systematically over-predicting churn for any demographic group.

### Escalation path

If a support agent or CRM operator believes the model has made a clearly incorrect prediction for a high-value customer, they should:
1. Document the customer_id, model score, and their observed signal
2. Route to the data/analytics team for manual review
3. Do not override the model unilaterally for large-scale campaign decisions without analytics sign-off
